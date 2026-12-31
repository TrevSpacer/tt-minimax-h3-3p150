# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Scalable N-tenant fair round-robin & batch-priority card task scheduler (stdlib only)."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hmac
import sqlite3
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import statistics
import struct
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request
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
PASSIVE_RELEASE_GRACE_S = 15.0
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
VALID_MODEL_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
CANVAS_DIM_RE = re.compile(r"\((\d+)x(\d+)\)")
LEADING_DIM_RE = re.compile(r"^(\d+)x(\d+)\b")
DURATION_FRAMES_RE = re.compile(r"\((\d+)\s+frames")
TIER_STEPS_RE = re.compile(r"\((\d+)\s*st\b")
LOCAL_FLUX3_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
LOCAL_IMAGE_PORT = 8199
MAX_RECIPE_ETA_KEYS = 256
REF_TIER_SMALL_MAX = 4
ETA_VIDEO_FIXED_OVERHEAD_S = 12.0
ETA_SHORT_FRAME_MIN_F = 60
ETA_LONG_FRAME_THRESHOLD = 141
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
TIER_DEFAULT_STEPS: dict[str, int] = {
    "fast48_pristine": 10,
    "smart12_cinema": 12,
    "sub90_cinema_v3": 10,
    "sub90_exact_action": 10,
    "fast_guided_12": 12,
    "cinema_16_extreme": 16,
    "fast_daily_unguided": 10,
    "ref2va_5f_lookdev": 10,
    "final_16_full": 16,
    "draft": 10,
    "default": 10,
    "option_a": 12,
    "final": 16,
    "balanced": 12,
    "preview": 6,
}
REF_INPUT_KEY_RE = re.compile(r"^(?:ref_(?:images|videos|audios)\.)?ref_(?:image|video|audio)_\d+$")
ARCHIVE_RECIPE_SEED_LIMIT = 200
SWITCH_DEDUP_WINDOW_S = 30.0
SCHEDULER_CLIENT_TIMEOUT_S = 5.0
TT_REFCNT_PATH = Path("/sys/module/tenstorrent/refcnt")
DEFAULT_REFCNT_TIMEOUT_S = 30.0
DEFAULT_REFCNT_POLL_S = 0.5
DEFAULT_STACK_LOCK_PATH = Path.home() / "h3_3card" / "h3_stack.lock"
STACK_LOCK_FILE_MODE = 0o644
LOCK_TMP_HEX_CHARS = 8
LORA_NONE_LABELS = frozenset({"", "none", "none (main model)"})
STACK_SERVICE_UNITS: dict[str, str] = {
    "h3image": "h6-card-h3family.service",
    "flux3": "h6-card-fast.service",
}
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


def parse_trusted_ips(raw: str | None) -> frozenset[str]:
    """Parse comma-separated trusted operator LAN IP addresses from an env string."""
    if not isinstance(raw, str) or not raw.strip():
        return frozenset()
    out: set[str] = set()
    for part in raw.split(","):
        ip = part.strip()
        if ip:
            out.add(ip)
    return frozenset(out)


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


def resolve_caller_attribution(
    *,
    uid: int | None,
    my_uid: int,
    tenant_uids: dict[int, str],
    owner_token_valid: bool = False,
    client_ip: str | None = None,
    trusted_ips: frozenset[str] = frozenset(),
    hdr_tenant: str | None = None,
    hdr_source: str | None = None,
    default_local_source: str = "video-api",
    default_remote_source: str = "lan-client",
) -> tuple[str, str]:
    """Resolve (tenant, source) safely; untrusted callers cannot spoof another tenant or inherit OPERATOR."""
    base_tenant = resolve_tenant(uid, my_uid=my_uid, tenant_uids=tenant_uids)
    trusted_lan = bool(client_ip and str(client_ip).strip() in trusted_ips)
    trusted = (uid is not None and uid == my_uid) or bool(owner_token_valid) or trusted_lan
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
            source = "studio-lan" if trusted_lan else default_remote_source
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
    """Extract (width, height, frames) from a ComfyUI node input dict, honoring Custom/Auto/size_preset."""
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
    preset_is_auto = False
    canv = inputs.get("canvas") or inputs.get("size_preset") or inputs.get("resolution_preset") or inputs.get("size")
    if isinstance(canv, str):
        canv_s = canv.strip()
        canv_lo = canv_s.lower()
        if canv_lo.startswith("auto"):
            preset_is_auto = True
        elif canv_lo.startswith("custom"):
            cw = _pos_int(inputs.get("custom_width")) or _pos_int(inputs.get("width"))
            ch = _pos_int(inputs.get("custom_height")) or _pos_int(inputs.get("height"))
            if cw is not None and ch is not None:
                w, h = cw, ch
        else:
            m_d = CANVAS_DIM_RE.search(canv_s) or LEADING_DIM_RE.match(canv_s)
            if m_d:
                w, h = int(m_d.group(1)), int(m_d.group(2))
            elif re.match(r"^\d+x\d+$", canv_s):
                w_s, h_s = canv_s.split("x", 1)
                w, h = int(w_s), int(h_s)
    if w is None and not preset_is_auto:
        iw, ih = _pos_int(inputs.get("width")), _pos_int(inputs.get("height"))
        if iw is not None and ih is not None:
            w, h = iw, ih
    return w, h, frames


def _is_local_flux3_url(raw_url: Any) -> bool:
    if not isinstance(raw_url, str) or not raw_url.strip():
        return True
    try:
        parsed = urllib.parse.urlparse(raw_url.strip())
        host = (parsed.hostname or "").strip().lower()
        port = parsed.port
    except ValueError:
        return True
    if not host:
        return True
    local_env = os.environ.get("H3_LOCAL_IMAGE_HOST", "").strip().lower()
    if host in LOCAL_FLUX3_HOSTS or (local_env and host == local_env):
        return port in (None, LOCAL_IMAGE_PORT)
    return False


def _resolve_graph_node(cls: str, inputs: dict[str, Any]) -> tuple[str, int, bool, str | None] | None:
    spec = GRAPH_NODE_SPECS.get(cls)
    if spec is None:
        return None
    model = spec.model
    mode_def = spec.mode_default
    delegated = spec.delegates_to is not None
    if cls == "TTMiniMaxH3GenerateRemote":
        raw_m = inputs.get("mode")
        m_tokens = str(raw_m or "").strip().split()
        m_tok0 = m_tokens[0].lower() if m_tokens else ""
        if m_tok0 == "video_usdu":
            model = "tt_usdu_video"
            mode_def = "video_usdu"
            delegated = False
        elif m_tok0 == "seedvr2_7b":
            model = "seedvr2_7b"
            mode_def = "seedvr2_7b"
            delegated = True
    if spec.delegates_to == "dynamic:batch_backend":
        raw_b = inputs.get("backend")
        tokens = str(raw_b or "").strip().split()
        tok0 = tokens[0].lower().replace("-", "_") if tokens else ""
        if tok0 == "tt_usdu_video":
            model = "tt_usdu_video"
            mode_def = "video_usdu"
            delegated = False
        else:
            model = "seedvr2_7b"
            mode_def = "seedvr2_7b"
            delegated = True
    elif spec.delegates_to == "dynamic:flux3_url":
        if _is_local_flux3_url(inputs.get("server_url")):
            delegated = True
        else:
            model = f"{model}_remote"
            delegated = False
    return model, spec.priority, delegated, mode_def


@dataclass(frozen=True)
class _MatchedGraphNode:
    priority: int
    neg_order: int
    cls: str
    model: str
    inputs: dict[str, Any]
    delegated: bool
    mode_default: str | None


def classify_graph(graph: Any) -> dict[str, Any]:
    """Classify a ComfyUI prompt graph using GRAPH_NODE_SPECS into canonical model, primary node & delegation flag."""
    if not isinstance(graph, dict):
        return {"model": None, "primary_cls": None, "primary_inputs": {}, "mode_default": None, "delegated": False, "models": []}
    matched: list[_MatchedGraphNode] = []
    for idx, node in enumerate(graph.values()):
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
        res = _resolve_graph_node(cls, inputs)
        if res is not None:
            model, prio, deleg, mode_def = res
            matched.append(_MatchedGraphNode(prio, -idx, cls, model, inputs, deleg, mode_def))
    if not matched:
        return {"model": None, "primary_cls": None, "primary_inputs": {}, "mode_default": None, "delegated": False, "models": []}
    non_deleg = [m for m in matched if not m.delegated]
    all_delegated = len(non_deleg) == 0
    # When a graph mixes delegating + local execution nodes (e.g. MASTER H3-Image -> H3 Video),
    # attribute the :8188 prompt to the highest-priority local execution node so :8199 tracks the image side.
    pool = matched if all_delegated else non_deleg
    best = max(pool, key=lambda item: (item.priority, item.neg_order))
    models_seen = list(dict.fromkeys(m.model for m in sorted(matched, key=lambda item: (-item.priority, -item.neg_order))))
    return {
        "model": best.model,
        "primary_cls": best.cls,
        "primary_inputs": best.inputs,
        "mode_default": best.mode_default,
        "delegated": all_delegated,
        "models": models_seen,
    }


def validate_model_name(raw: Any, *, required: bool = False) -> str | None:
    """Strictly validate an optional canonical model tag (lowercase [a-z0-9._-], 1..48 chars)."""
    if raw is None:
        if required:
            raise BadSchedulerInputError("model is required")
        return None
    if not isinstance(raw, str):
        raise BadSchedulerInputError(f"Invalid model: expected string, got {type(raw).__name__}")
    s = raw.strip()
    if not s:
        if required:
            raise BadSchedulerInputError("model is required")
        return None
    norm = normalize_model_name(s) or s
    low = norm.lower()
    if not VALID_MODEL_TAG_RE.fullmatch(low):
        raise BadSchedulerInputError(f"Invalid model tag: {raw!r}")
    return low


def _active_lora_tag(inputs: dict[str, Any]) -> str | None:
    """Return stripped LoRA identifier when a real LoRA is active, else None for empty/none/Main Model."""
    raw = inputs.get("lora_name")
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if cleaned.lower() in LORA_NONE_LABELS:
        return None
    return clean_text(cleaned, MAX_RECIPE_TAG_CHARS)


def extract_graph_task_info(graph: Any) -> tuple[str | None, str | None]:
    """Extract (safe_summary, prompt_preview) from a ComfyUI prompt graph."""
    if not isinstance(graph, dict):
        return None, None
    cls_info = classify_graph(graph)
    primary_cls: str | None = cls_info["primary_cls"]
    primary_model: str | None = cls_info["model"]
    primary_inputs: dict[str, Any] = cls_info["primary_inputs"]
    summary_parts: list[str] = []
    prompt_preview: str | None = None

    if primary_cls is not None:
        mode = primary_inputs.get("mode")
        if isinstance(mode, str) and mode.strip():
            summary_parts.append(mode.split()[0].strip())
        elif cls_info.get("mode_default"):
            summary_parts.append(str(cls_info["mode_default"]))
        elif primary_model:
            summary_parts.append(primary_model)
        w, h, frames = _extract_graph_dims_frames(primary_inputs)
        lora_tag = _active_lora_tag(primary_inputs)
        if frames is None or lora_tag is None:
            for node in graph.values():
                if isinstance(node, dict) and str(node.get("class_type") or "") == "TTMiniMaxH3StackLoader":
                    s_in = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
                    if frames is None:
                        _, _, sf = _extract_graph_dims_frames(s_in)
                        if sf is not None:
                            frames = sf
                    if lora_tag is None:
                        lora_tag = _active_lora_tag(s_in)
                    if frames is not None and lora_tag is not None:
                        break
        if frames is not None:
            summary_parts.append(f"{frames}f")
        if w is not None and h is not None:
            summary_parts.append(f"{w}x{h}")
        if lora_tag is not None:
            summary_parts.append(f"lora:{lora_tag}")

    for node in graph.values():
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
        if prompt_preview is None and "negative" not in cls.lower():
            for pkey in ("positive_prompt", "prompt", "text"):
                val = inputs.get(pkey)
                if isinstance(val, str) and val.strip():
                    prompt_preview = clean_text(val, MAX_PROMPT_PREVIEW_CHARS)
                    break

    if summary_parts:
        summary = clean_text(" ".join(dict.fromkeys(summary_parts)), MAX_SUMMARY_CHARS)
    elif primary_model:
        summary = clean_text(primary_model, MAX_SUMMARY_CHARS)
    elif primary_cls:
        summary = clean_text(primary_cls, MAX_SUMMARY_CHARS)
    else:
        classes = [str(n.get("class_type") or "") for n in graph.values() if isinstance(n, dict) and n.get("class_type")]
        summary = clean_text(f"ComfyUI ({classes[0]})" if classes else "ComfyUI workflow", MAX_SUMMARY_CHARS)
    return summary, prompt_preview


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


def _tier_steps_from_label(tier: Any) -> int | None:
    if not isinstance(tier, str) or not tier.strip():
        return None
    m_st = TIER_STEPS_RE.search(tier)
    if m_st:
        return int(m_st.group(1))
    tokens = tier.strip().split()
    tok0 = tokens[0].lower() if tokens else ""
    if tok0 in TIER_DEFAULT_STEPS:
        return TIER_DEFAULT_STEPS[tok0]
    low = tier.strip().lower()
    for k, st_n in TIER_DEFAULT_STEPS.items():
        if k in low:
            return st_n
    return None


def _count_ref_inputs(inputs: dict[str, Any]) -> int:
    cnt = 0
    for k, v in inputs.items():
        if not isinstance(k, str) or not REF_INPUT_KEY_RE.fullmatch(k):
            continue
        if isinstance(v, list) and len(v) >= 2:
            cnt += 1
        elif isinstance(v, str) and v.strip():
            cnt += 1
    return cnt


def recipe_eta_keys(recipe: dict[str, Any] | None) -> tuple[str, str] | None:
    """Return (exact_key, coarse_refs_tier_key) for recipe-based duration lookup."""
    if not isinstance(recipe, dict) or not recipe:
        return None
    model = normalize_model_name(recipe.get("model")) or "unknown"
    mode = str(recipe.get("mode") or "").strip().lower()
    prof = _normalize_profile_tag(recipe.get("profile")) or "default"
    w, h = _pos_int(recipe.get("width")), _pos_int(recipe.get("height"))
    dim = f"{w}x{h}" if (w is not None and h is not None) else "auto"
    frames = _pos_int(recipe.get("frames"))
    fr_s = f"{frames}f" if frames is not None else ""
    steps = _pos_int(recipe.get("steps"))
    st_s = f"{steps}st" if steps is not None else "any"
    raw_refs = recipe.get("refs")
    refs = int(raw_refs) if isinstance(raw_refs, int) and not isinstance(raw_refs, bool) and raw_refs >= 0 else 0
    batch_n = _pos_int(recipe.get("batch_n")) or 1
    refs_tier = "0" if refs == 0 else ("small" if refs <= REF_TIER_SMALL_MAX else "many")
    exact_k = f"exact|{model}|{mode}|{prof}|{dim}|{fr_s}|{st_s}|r{refs}|x{batch_n}"
    coarse_k = f"tier|{model}|{mode}|{prof}|{dim}|{fr_s}|{st_s}|rt_{refs_tier}|x{batch_n}"
    return exact_k, coarse_k


def extract_graph_recipe(graph: Any) -> dict[str, Any]:
    """Extract compact workload recipe (model, mode, profile, width, height, frames, steps, refs) from a ComfyUI graph."""
    if not isinstance(graph, dict):
        return {}
    cls_info = classify_graph(graph)
    recipe: dict[str, Any] = {}
    if cls_info["model"] is not None:
        recipe["model"] = cls_info["model"]
        p_in = cls_info["primary_inputs"]
        mode = p_in.get("mode")
        if isinstance(mode, str) and mode.strip():
            m_toks = mode.strip().split()
            if m_toks:
                recipe["mode"] = clean_text(m_toks[0], MAX_RECIPE_TAG_CHARS)
        elif cls_info.get("mode_default"):
            recipe["mode"] = clean_text(str(cls_info["mode_default"]), MAX_RECIPE_TAG_CHARS)
        p_prof = _normalize_profile_tag(p_in.get("profile"))
        if p_prof is not None:
            recipe["profile"] = p_prof
        w, h, frames = _extract_graph_dims_frames(p_in)
        if frames is not None:
            recipe["frames"] = frames
        if w is not None and h is not None:
            recipe["width"] = w
            recipe["height"] = h
        for sk in ("steps", "steps_override", "num_inference_steps"):
            sv = _pos_int(p_in.get(sk))
            if sv is not None:
                recipe["steps"] = sv
                break
        if "steps" not in recipe:
            t_st = _tier_steps_from_label(p_in.get("tier"))
            if t_st is not None:
                recipe["steps"] = t_st
        p_lora = _active_lora_tag(p_in)
        if p_lora is not None:
            recipe["lora"] = p_lora

    max_ref_node_cnt = 0
    rem_ref_cnt = 0
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
        if cls == "TTMiniMaxH3ProfileSwitch":
            sw_prof = _normalize_profile_tag(inputs.get("profile"))
            if sw_prof is not None:
                recipe["profile"] = sw_prof
        elif cls == "TTMiniMaxH3StackLoader":
            if "frames" not in recipe:
                _, _, sf = _extract_graph_dims_frames(inputs)
                if sf is not None:
                    recipe["frames"] = sf
            if "profile" not in recipe:
                s_prof = _normalize_profile_tag(inputs.get("profile"))
                if s_prof is not None:
                    recipe["profile"] = s_prof
            if "lora" not in recipe:
                s_lora = _active_lora_tag(inputs)
                if s_lora is not None:
                    recipe["lora"] = s_lora
        elif cls == "TTMiniMaxH3VideoUltimateUpscale":
            if "profile" not in recipe:
                u_prof = _normalize_profile_tag(inputs.get("profile"))
                if u_prof is not None:
                    recipe["profile"] = u_prof
        elif cls == "TTMiniMaxH3CinemaSampler":
            if "steps" not in recipe:
                for sk in ("steps_override", "steps"):
                    sv = _pos_int(inputs.get(sk))
                    if sv is not None:
                        recipe["steps"] = sv
                        break
            tier = inputs.get("tier")
            if isinstance(tier, str) and tier.strip():
                t_toks = tier.strip().split()
                if "tier" not in recipe and t_toks:
                    recipe["tier"] = clean_text(t_toks[0], MAX_RECIPE_TAG_CHARS)
                if "steps" not in recipe:
                    t_st = _tier_steps_from_label(tier)
                    if t_st is not None:
                        recipe["steps"] = t_st
        elif cls == "MiniMaxH3ReferenceToVideo":
            max_ref_node_cnt = max(max_ref_node_cnt, _count_ref_inputs(inputs))
        elif cls == "TTMiniMaxH3GenerateRemote":
            rem_ref_cnt = max(rem_ref_cnt, _count_ref_inputs(inputs))
            if "steps" not in recipe:
                t_st = _tier_steps_from_label(inputs.get("tier"))
                if t_st is not None:
                    recipe["steps"] = t_st

    eff_refs = max(max_ref_node_cnt, rem_ref_cnt)
    if eff_refs > 0 and "refs" not in recipe:
        recipe["refs"] = eff_refs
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
    if _active_lora_tag(inputs) is None:
        skip = skip | {"lora_name", "lora_scale"}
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
    model: str | None = None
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
    paused_since_ms: int | None = None
    total_paused_ms: int = 0
    observed_card_hold: bool = False
    observed_lock_reason: str | None = None
    card_release_mono: float | None = None
    card_release_ms: int | None = None
    peak_temp_c: float | None = None
    peak_power_w: float | None = None
    hottest_card: str | None = None
    hot_warn: bool = False
    hot_crit: bool = False
    max_temp_spread_c: float | None = None
    card_temps: dict[str, float] = field(default_factory=dict)
    start_edac: tuple[int, int] | None = None

    def merge_hw_sample(self, hw: dict[str, Any] | None) -> None:
        if not isinstance(hw, dict):
            return
        mt = hw.get("max_temp_c")
        if isinstance(mt, (int, float)) and not isinstance(mt, bool) and math.isfinite(float(mt)):
            mt_f = float(mt)
            if self.peak_temp_c is None or mt_f > self.peak_temp_c:
                self.peak_temp_c = mt_f
                if hw.get("hottest_card"):
                    self.hottest_card = str(hw["hottest_card"])
            if mt_f >= CARD_TEMP_WARN_C:
                self.hot_warn = True
            if mt_f >= CARD_TEMP_CRIT_C:
                self.hot_crit = True
        pw = hw.get("total_power_w")
        if isinstance(pw, (int, float)) and not isinstance(pw, bool) and math.isfinite(float(pw)):
            pw_f = float(pw)
            if self.peak_power_w is None or pw_f > self.peak_power_w:
                self.peak_power_w = pw_f
        sp = hw.get("temp_spread_c")
        if isinstance(sp, (int, float)) and not isinstance(sp, bool) and math.isfinite(float(sp)):
            sp_f = float(sp)
            if self.max_temp_spread_c is None or sp_f > self.max_temp_spread_c:
                self.max_temp_spread_c = sp_f
        cm = hw.get("card_temps")
        if isinstance(cm, dict):
            for cdev, cv in cm.items():
                if isinstance(cv, (int, float)) and not isinstance(cv, bool) and math.isfinite(float(cv)):
                    cvf = round(float(cv), ROUND_S_DIGITS)
                    k = str(cdev)
                    if k not in self.card_temps or cvf > self.card_temps[k]:
                        self.card_temps[k] = cvf

    def build_hw_metrics(self, end_edac: tuple[int, int] | None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.peak_temp_c is not None:
            out["peak_temp_c"] = round(self.peak_temp_c, ROUND_S_DIGITS)
            out["hot_warn"] = bool(self.hot_warn)
            out["hot_crit"] = bool(self.hot_crit)
        if self.peak_power_w is not None:
            out["peak_power_w"] = round(self.peak_power_w, ROUND_S_DIGITS)
        if self.hottest_card:
            out["hottest_card"] = self.hottest_card
        if self.max_temp_spread_c is not None:
            out["temp_spread_c"] = round(self.max_temp_spread_c, ROUND_S_DIGITS)
        if self.card_temps:
            out["card_temps"] = dict(self.card_temps)
        if self.start_edac is not None and end_edac is not None:
            out["edac_ce_delta"] = max(0, int(end_edac[0]) - int(self.start_edac[0]))
            out["edac_ue_delta"] = max(0, int(end_edac[1]) - int(self.start_edac[1]))
        return out

    def to_dict(self, now_mono: float) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "tenant": self.tenant,
            "batch_id": self.batch_id,
            "source": self.source or "external-ai",
            "model": self.model,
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
        edac_sampler: Callable[[], tuple[int, int] | None] | None = read_edac_counts,
        state_path: Path | None = None,
    ) -> None:
        self._kind = str(kind)
        self._clock = clock
        self._wall_ms = wall_ms_fn if wall_ms_fn is not None else (lambda: int(time.time() * MS_PER_SEC))
        self._telemetry = telemetry if telemetry is not None else TelemetryLog(None, wall_ms_fn=self._wall_ms)
        self._default_arm_grace_s = max(0.0, float(arm_grace_s))
        self._default_handoff_grace_s = max(0.0, float(handoff_grace_s))
        self._hw_sampler = hw_sampler
        self._edac_sampler = edac_sampler
        self._lock = threading.RLock()
        self._seq_counter = 0
        self._work_seq: dict[str, int] = {}
        self._work_enqueued_at: dict[str, float] = {}
        self._work_started_at: dict[str, float] = {}
        self._work_meta: dict[str, QueuedWork] = {}
        self._work_recipe: dict[str, dict[str, Any]] = {}
        self._recipe_durations: dict[str, deque[float]] = {}
        self._work_start_hw: dict[str, dict[str, Any]] = {}
        self._work_start_edac: dict[str, tuple[int, int]] = {}
        self._last_finished_mono: float | None = None
        self._rr_order: deque[str] = deque()
        self._last_dispatched_tenant: str | None = None
        self._priority_stack: list[PriorityOrder] = []
        self._active_atomic_group: tuple[str, str] | None = None
        self._hold_until: float = 0.0
        self._hold_mode: str = "non_priority"
        self._hold_reason: str = ""
        self._state_path: Path | None = Path(state_path) if state_path is not None else None
        self._seed_recipe_durations_from_archive()
        self._load_priority_state_locked()

    def _save_priority_state_locked(self) -> None:
        sp = self._state_path
        if sp is None:
            return
        try:
            sp.parent.mkdir(parents=True, exist_ok=True)
            data = [
                {
                    "order_id": o.order_id,
                    "requested_by": o.requested_by,
                    "target_tenant": o.target_tenant,
                    "target_batch": o.target_batch,
                    "mode": o.mode,
                    "cap": o.cap,
                    "started_count": o.started_count,
                    "arm_grace_s": o.arm_grace_s,
                    "handoff_grace_s": o.handoff_grace_s,
                    "created_ms": o.created_ms,
                    "ratio": o.ratio,
                    "burst_used": o.burst_used,
                }
                for o in self._priority_stack
            ]
            tmp = sp.parent / f".{sp.name}.tmp_{os.getpid()}"
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), LOG_FILE_MODE)
            try:
                os.write(fd, json.dumps(data, separators=(",", ":")).encode("utf-8"))
            finally:
                os.close(fd)
            os.replace(tmp, sp)
        except OSError:
            pass

    def _load_priority_state_locked(self) -> None:
        sp = self._state_path
        if sp is None or not sp.is_file() or sp.is_symlink():
            return
        try:
            raw = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, list):
            return
        now = self._clock()
        restored: list[PriorityOrder] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            mode_s = str(item.get("mode") or "cap")
            if mode_s not in VALID_PRIORITY_MODES:
                continue
            try:
                restored.append(
                    PriorityOrder(
                        order_id=str(item.get("order_id") or uuid.uuid4().hex[:10]),
                        requested_by=str(item.get("requested_by") or OPERATOR),
                        target_tenant=item.get("target_tenant"),
                        target_batch=item.get("target_batch"),
                        mode=mode_s,
                        cap=item.get("cap"),
                        started_count=int(item.get("started_count") or 0),
                        created_at=now,
                        last_activity_at=now,
                        arm_grace_s=float(item.get("arm_grace_s", self._default_arm_grace_s)),
                        handoff_grace_s=float(item.get("handoff_grace_s", self._default_handoff_grace_s)),
                        created_ms=int(item.get("created_ms") or self._wall_ms()),
                        ratio=int(item.get("ratio") or DEFAULT_RUSH_RATIO),
                        burst_used=int(item.get("burst_used") or 0),
                    )
                )
            except (TypeError, ValueError):
                continue
        if restored:
            self._priority_stack = restored

    def _seed_recipe_durations_from_archive(self) -> None:
        arch = getattr(self._telemetry, "archive", None)
        if arch is None:
            return
        try:
            samples = arch.recent_recipe_durations(self._kind, limit_rows=ARCHIVE_RECIPE_SEED_LIMIT)
        except Exception:
            return
        if not samples:
            return
        with self._lock:
            for rec, dur_s in samples:
                self._record_recipe_duration_locked(rec, dur_s)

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
                self._work_start_edac,
            ):
                for wid in list(d.keys()):
                    if wid not in live_ids:
                        d.pop(wid, None)

    def _record_recipe_duration_locked(self, recipe: dict[str, Any], render_s: float) -> None:
        if not math.isfinite(render_s) or render_s <= 0.0:
            return
        keys = recipe_eta_keys(recipe)
        if keys is None:
            return
        for k in keys:
            dq = self._recipe_durations.get(k)
            if dq is None:
                if len(self._recipe_durations) >= MAX_RECIPE_ETA_KEYS:
                    self._recipe_durations.pop(next(iter(self._recipe_durations)))
                dq = deque(maxlen=SAME_SETTINGS_RUNS)
                self._recipe_durations[k] = dq
            dq.append(float(render_s))

    @staticmethod
    def _estimate_from_recipe_snap(
        recipe: dict[str, Any] | None,
        dur_snap: dict[str, tuple[float, ...]],
    ) -> float | None:
        keys = recipe_eta_keys(recipe)
        if keys is None:
            return None
        for k in keys:
            vals = dur_snap.get(k)
            if vals:
                return round(float(statistics.median(vals)), ROUND_S_DIGITS)
        # Hierarchical fallback on cache miss:
        #   1) Same (model, mode, dim, frames, batch_n) ignoring steps (prefer matching refs_tier, then 'any' steps, then step-scaled)
        #   2) Frame-scaled same (model, mode, dim) (e.g. 73f cached -> estimate cold 243f)
        #   3) Same (model, *, dim, frames) any-mode, then frame-scaled any-mode
        if not isinstance(recipe, dict):
            return None
        model = normalize_model_name(recipe.get("model")) or "unknown"
        mode = str(recipe.get("mode") or "").strip().lower()
        target_prof = _normalize_profile_tag(recipe.get("profile")) or "default"
        w, h = _pos_int(recipe.get("width")), _pos_int(recipe.get("height"))
        dim = f"{w}x{h}" if (w is not None and h is not None) else "auto"
        target_frames = _pos_int(recipe.get("frames"))
        target_fr_tok = f"{target_frames}f" if (target_frames is not None and target_frames > 0) else ""
        target_steps = _pos_int(recipe.get("steps"))
        st_s = f"{target_steps}st" if target_steps is not None else "any"
        raw_refs = recipe.get("refs")
        refs = int(raw_refs) if isinstance(raw_refs, int) and not isinstance(raw_refs, bool) and raw_refs >= 0 else 0
        refs_tier_tok = "rt_" + ("0" if refs == 0 else ("small" if refs <= REF_TIER_SMALL_MAX else "many"))
        batch_tok = f"x{_pos_int(recipe.get('batch_n')) or 1}"

        def _parse_steps(tok: str) -> int | None:
            return int(tok[:-2]) if tok.endswith("st") and tok[:-2].isdigit() else None

        def _scale_est(ref_med: float, *, ref_f: int | None = None, ref_st: int | None = None) -> float:
            overhead = min(ETA_VIDEO_FIXED_OVERHEAD_S, ref_med * 0.5)
            compute = max(0.0, ref_med - overhead)
            ratio = 1.0
            if target_frames is not None and target_frames > 0 and ref_f is not None and ref_f > 0 and ref_f != target_frames:
                ratio *= float(target_frames) / float(ref_f)
            if target_steps is not None and ref_st is not None and ref_st > 0 and ref_st != target_steps:
                ratio *= float(target_steps) / float(ref_st)
            return round(max(1.0, overhead + compute * ratio), ROUND_S_DIGITS)

        best_same_frame_mode: tuple[tuple[int, int, int, int], float, int | None] | None = None
        best_same_frame_any: tuple[tuple[int, int, int, int], float, int | None] | None = None
        best_scaled_mode: tuple[tuple[int, int, int, int], int, float, int | None] | None = None
        best_scaled_any: tuple[tuple[int, int, int, int], int, float, int | None] | None = None

        for dk, vals in dur_snap.items():
            if not vals or not dk.startswith("tier|"):
                continue
            parts = dk.split("|")
            if len(parts) >= TIER_KEY_V2_PARTS:
                _pfx, dk_model, dk_mode, dk_prof, dk_dim, fr_tok, dk_st_tok, dk_rt, dk_batch = parts[:TIER_KEY_V2_PARTS]
            elif len(parts) >= TIER_KEY_LEGACY_MIN_PARTS:
                _pfx, dk_model, dk_mode, dk_dim, fr_tok, dk_st_tok = parts[:TIER_KEY_LEGACY_MIN_PARTS]
                dk_prof = "default"
                tail = parts[TIER_KEY_LEGACY_MIN_PARTS:]
                dk_rt = tail[0] if len(tail) >= 1 else ""
                dk_batch = tail[1] if len(tail) >= 2 else batch_tok
            else:
                continue
            if dk_model != model or dk_dim != dim or dk_batch != batch_tok:
                continue
            ref_st = _parse_steps(dk_st_tok)
            med_s = float(statistics.median(vals))
            prof_pen = 0 if dk_prof == target_prof else 1

            if fr_tok == target_fr_tok:
                rt_pen = 0 if dk_rt == refs_tier_tok else 1
                if dk_st_tok == st_s:
                    st_pen, st_dist = 0, 0
                elif dk_st_tok == "any" or target_steps is None:
                    st_pen, st_dist = 1, 0
                else:
                    st_pen = 2
                    st_dist = abs((ref_st or 0) - target_steps)
                rank = (prof_pen, rt_pen, st_pen, st_dist)
                if dk_mode == mode:
                    if best_same_frame_mode is None or rank < best_same_frame_mode[0]:
                        best_same_frame_mode = (rank, med_s, ref_st)
                else:
                    if best_same_frame_any is None or rank < best_same_frame_any[0]:
                        best_same_frame_any = (rank, med_s, ref_st)
                continue

            if target_frames is None or target_frames <= 0:
                continue
            if not fr_tok.endswith("f") or not fr_tok[:-1].isdigit():
                continue
            ref_f = int(fr_tok[:-1])
            if ref_f <= 0:
                continue
            st_mismatch = 0 if (st_s == "any" or dk_st_tok == st_s or dk_st_tok == "any") else 1
            short_pen = 1 if (target_frames >= ETA_LONG_FRAME_THRESHOLD and ref_f < ETA_SHORT_FRAME_MIN_F) else 0
            f_rank = (short_pen, prof_pen, st_mismatch, abs(ref_f - target_frames))
            if dk_mode == mode:
                if best_scaled_mode is None or f_rank < best_scaled_mode[0]:
                    best_scaled_mode = (f_rank, ref_f, med_s, ref_st)
            else:
                if best_scaled_any is None or f_rank < best_scaled_any[0]:
                    best_scaled_any = (f_rank, ref_f, med_s, ref_st)

        if best_same_frame_mode is not None:
            _, ref_med, ref_st = best_same_frame_mode
            return _scale_est(ref_med, ref_st=ref_st)
        if best_scaled_mode is not None:
            _, ref_f, ref_med, ref_st = best_scaled_mode
            return _scale_est(ref_med, ref_f=ref_f, ref_st=ref_st)
        if best_same_frame_any is not None:
            _, ref_med, ref_st = best_same_frame_any
            return _scale_est(ref_med, ref_st=ref_st)
        if best_scaled_any is not None:
            _, ref_f, ref_med, ref_st = best_scaled_any
            return _scale_est(ref_med, ref_f=ref_f, ref_st=ref_st)
        return None

    def estimate_for_recipe(self, recipe: dict[str, Any] | None) -> float | None:
        """Estimate duration in seconds for a workload recipe (exact -> tier -> frame-scaled cold video)."""
        with self._lock:
            snap = {k: tuple(dq) for k, dq in self._recipe_durations.items() if dq}
        return self._estimate_from_recipe_snap(recipe, snap)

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

    def _sample_edac_safe(self) -> tuple[int, int] | None:
        if self._edac_sampler is None:
            return None
        try:
            res = self._edac_sampler()
            if isinstance(res, tuple) and len(res) == 2:
                return int(res[0]), int(res[1])
            return None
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
        error: str | None = None,
        stages: dict[str, float] | None = None,
        dram_free_mib: float | None = None,
        delegated: bool = False,
    ) -> None:
        end_hw = self._sample_hw_safe()
        end_edac = self._sample_edac_safe()
        with self._lock:
            now = self._clock()
            meta = self._work_meta.pop(work_id, None)
            enq_at = self._work_enqueued_at.pop(work_id, None)
            st_at = self._work_started_at.pop(work_id, None)
            rec = self._work_recipe.pop(work_id, None) or {}
            if isinstance(recipe, dict) and recipe:
                rec = {**rec, **recipe}
            start_hw = self._work_start_hw.pop(work_id, None)
            start_edac = self._work_start_edac.pop(work_id, None)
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
            st_low = str(status).lower()
            is_ok = st_low in ("success", "done")
            if is_ok and actual_render_s is not None and actual_render_s > 0.0 and rec:
                self._record_recipe_duration_locked(rec, float(actual_render_s))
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
            if not is_ok:
                err_sum = clean_text(error, MAX_ERROR_SUMMARY_CHARS)
                if err_sum:
                    metrics["error_summary"] = err_sum
                metrics["error_category"] = classify_error(status, err_sum)
            st_clean = sanitize_stages(stages)
            if st_clean is not None:
                if "io_s" not in st_clean and actual_render_s is not None and self._kind == "video":
                    rem_io = float(actual_render_s) - sum(st_clean.values())
                    if rem_io > 0.0:
                        st_clean["io_s"] = round(rem_io, ROUND_S_DIGITS)
                metrics["stages"] = st_clean
            if isinstance(dram_free_mib, (int, float)) and not isinstance(dram_free_mib, bool) and math.isfinite(float(dram_free_mib)) and float(dram_free_mib) >= 0.0:
                metrics["dram_free_mib"] = round(float(dram_free_mib), 1)
            hw_samples = [h for h in (start_hw, end_hw) if isinstance(h, dict)]
            if hw_samples:
                t_cands = [(float(h["max_temp_c"]), h.get("hottest_card")) for h in hw_samples if isinstance(h.get("max_temp_c"), (int, float))]
                p_cands = [float(h["total_power_w"]) for h in hw_samples if isinstance(h.get("total_power_w"), (int, float))]
                sp_cands = [float(h["temp_spread_c"]) for h in hw_samples if isinstance(h.get("temp_spread_c"), (int, float))]
                card_peaks: dict[str, float] = {}
                for h in hw_samples:
                    cm = h.get("card_temps")
                    if isinstance(cm, dict):
                        for cdev, cv in cm.items():
                            if isinstance(cv, (int, float)) and not isinstance(cv, bool):
                                cvf = round(float(cv), 1)
                                if str(cdev) not in card_peaks or cvf > card_peaks[str(cdev)]:
                                    card_peaks[str(cdev)] = cvf
                if t_cands:
                    peak_t, hot_c = max(t_cands, key=lambda x: x[0])
                    metrics["peak_temp_c"] = round(peak_t, 1)
                    if hot_c:
                        metrics["hottest_card"] = str(hot_c)
                    metrics["hot_warn"] = peak_t >= CARD_TEMP_WARN_C
                    metrics["hot_crit"] = peak_t >= CARD_TEMP_CRIT_C
                if p_cands:
                    metrics["peak_power_w"] = round(max(p_cands), 1)
                if sp_cands:
                    metrics["temp_spread_c"] = round(max(sp_cands), 1)
                elif len(card_peaks) >= 2:
                    metrics["temp_spread_c"] = round(max(card_peaks.values()) - min(card_peaks.values()), 1)
                if card_peaks:
                    metrics["card_temps"] = card_peaks
            if start_edac is not None and end_edac is not None:
                metrics["edac_ce_delta"] = max(0, int(end_edac[0]) - int(start_edac[0]))
                metrics["edac_ue_delta"] = max(0, int(end_edac[1]) - int(start_edac[1]))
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
            if delegated:
                tgt["delegated"] = True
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
            self._save_priority_state_locked()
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
            if removed:
                self._save_priority_state_locked()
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
            if top.mode == "rush" and any(not top.matches(w) for w in pending):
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
                    self._work_start_edac,
                self._work_start_edac,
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
            start_edac = self._sample_edac_safe()
            if start_hw is not None or start_edac is not None:
                with self._lock:
                    if chosen.work_id in self._work_started_at:
                        if start_hw is not None:
                            self._work_start_hw[chosen.work_id] = start_hw
                        if start_edac is not None:
                            self._work_start_edac[chosen.work_id] = start_edac
        self._emit_events(pending_events)
        return chosen, wake_out

    def note_direct_dispatch(self, item: QueuedWork, *, reason: str = "sync") -> None:
        with self._lock:
            now = self._clock()
            if item.work_id not in self._work_enqueued_at:
                self._work_enqueued_at[item.work_id] = now
            ev = self._record_dispatch_locked(item, now, reason, 1)
        start_hw = self._sample_hw_safe()
        start_edac = self._sample_edac_safe()
        if start_hw is not None or start_edac is not None:
            with self._lock:
                if item.work_id in self._work_started_at:
                    if start_hw is not None:
                        self._work_start_hw[item.work_id] = start_hw
                    if start_edac is not None:
                        self._work_start_edac[item.work_id] = start_edac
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
            recipes_snap = {wid: dict(r) for wid, r in self._work_recipe.items()}
            recipe_dur_snap = {k: tuple(dq) for k, dq in self._recipe_durations.items() if dq}

        def _model_for(wid: str) -> str | None:
            rec_m = recipes_snap.get(wid)
            if isinstance(rec_m, dict) and rec_m.get("model"):
                return normalize_model_name(rec_m.get("model"))
            g = graphs.get(wid)
            if g is not None:
                return classify_graph(g).get("model")
            return None

        def _est(wid: str) -> float | None:
            g = graphs.get(wid)
            if g is not None:
                k = settings_key(g)
                if k in by_key:
                    return by_key[k]
            r_est = self._estimate_from_recipe_snap(recipes_snap.get(wid), recipe_dur_snap)
            if r_est is not None:
                return r_est
            if _model_for(wid) is None:
                return overall_s
            return None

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
                "model": _model_for(r0.work_id),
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

        top_order = stack_snap[-1] if stack_snap else None
        top_has_matches = (
            top_order is not None
            and (any(top_order.matches(w) for w in pending) or any(top_order.matches(r) for r in running))
        )
        top_grace_rem = 0.0
        if top_order is not None and not top_has_matches and top_order.mode != "rush":
            if top_order.started_count == 0:
                top_grace_rem = max(0.0, top_order.arm_grace_s - (now_mono - top_order.created_at))
            elif top_order.cap is None or top_order.started_count < top_order.cap:
                top_grace_rem = max(0.0, top_order.handoff_grace_s - (now_mono - top_order.last_activity_at))

        for item in ordered[:WAITING_DISPLAY_LIMIT]:
            dur = _est(item.work_id)
            item_hold = 0.0
            if hold_rem > 0.0:
                if hold_mode == "all" or (hold_mode == "non_priority" and (top_order is None or not top_order.matches(item))):
                    item_hold = hold_rem
            if top_grace_rem > 0.0 and top_order is not None and not top_order.matches(item):
                item_hold = max(item_hold, top_grace_rem)
            start_s = max(acc_s, item_hold) if acc_s is not None else None
            starts_in = round(start_s, ROUND_S_DIGITS) if start_s is not None else None
            waiting_rows.append(
                {
                    "work_id": item.work_id,
                    "kind": item.kind,
                    "owner": item.tenant,
                    "source": item.source,
                    "model": _model_for(item.work_id),
                    "summary": item.summary,
                    "prompt_preview": item.prompt_preview,
                    "batch_id": item.batch_id,
                    "created_ms": item.created_ms,
                    "starts_in_s": starts_in,
                    "lasts_s": dur,
                }
            )
            if start_s is None or dur is None:
                acc_s = None
            else:
                acc_s = start_s + dur

        # Compute if_sent_now per tenant using atomic snapshot + active hold/grace delay
        tenants_set = list(dict.fromkeys(list(known_tenants) + [w.tenant for w in running] + [w.tenant for w in pending]))
        next_seq = max((w.seq for w in pending), default=0) + 1
        next_prio = max((float(w.priority_num) for w in pending), default=0.0) + 1.0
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
                i_hold = 0.0
                if hold_rem > 0.0:
                    if hold_mode == "all" or (hold_mode == "non_priority" and (top_order is None or not top_order.matches(item))):
                        i_hold = hold_rem
                if top_grace_rem > 0.0 and top_order is not None and not top_order.matches(item):
                    i_hold = max(i_hold, top_grace_rem)
                if sim_acc is not None:
                    sim_acc = max(sim_acc, i_hold)
                if item.work_id == "__synth__":
                    break
                d = _est(item.work_id)
                if sim_acc is None or d is None:
                    sim_acc = None
                    break
                sim_acc += d
            if_sent_now[tn] = round(sim_acc, ROUND_S_DIGITS) if sim_acc is not None else None

        p_stack = [o.to_dict() for o in reversed(stack_snap)]
        if hold_rem > 0.0 and hold_mode == "all":
            paused_count = len(pending)
        elif top_order is not None and top_order.mode != "rush":
            paused_count = sum(1 for w in pending if not top_order.matches(w))
        else:
            paused_count = 0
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
        hw_sampler: Callable[[], dict[str, Any] | None] | None = sample_tt_cards_passive,
        edac_sampler: Callable[[], tuple[int, int] | None] | None = read_edac_counts,
        release_grace_s: float = PASSIVE_RELEASE_GRACE_S,
    ) -> None:
        self._clock = clock
        self._wall_ms = wall_ms_fn if wall_ms_fn is not None else (lambda: int(time.time() * MS_PER_SEC))
        self._telemetry = telemetry if telemetry is not None else TelemetryLog(None, wall_ms_fn=self._wall_ms)
        self._hw_sampler = hw_sampler
        self._edac_sampler = edac_sampler
        self._release_grace_s = max(0.0, float(release_grace_s))
        self._lock = threading.RLock()
        self._tasks: dict[str, ExternalTask] = {}

    def _sample_hw(self) -> dict[str, Any] | None:
        if self._hw_sampler is None:
            return None
        try:
            res = self._hw_sampler()
            return res if isinstance(res, dict) else None
        except Exception:
            return None

    def _sample_edac(self) -> tuple[int, int] | None:
        if self._edac_sampler is None:
            return None
        try:
            res = self._edac_sampler()
            if isinstance(res, tuple) and len(res) == 2:
                return int(res[0]), int(res[1])
            return None
        except Exception:
            return None

    def _expire_locked(self, now: float) -> None:
        dead: list[str] = []
        for tid, t in self._tasks.items():
            if t.state in ("done", "failed"):
                if (now - t.last_heartbeat_mono) > DEFAULT_TASK_HEARTBEAT_TTL_S:
                    dead.append(tid)
            elif (now - t.last_heartbeat_mono) > t.heartbeat_ttl_s:
                dead.append(tid)
                exp_tgt: dict[str, Any] = {
                    "task_id": tid,
                    "kind": "external",
                    "tenant": t.tenant,
                    "batch_id": t.batch_id,
                    "source": t.source,
                    "summary": t.name,
                    "status": "expired",
                    "created_ms": t.registered_ms,
                }
                if t.model:
                    exp_tgt["model"] = t.model
                    exp_tgt["recipe"] = {"model": t.model}
                self._telemetry.record(
                    "external_task_expired",
                    actor="system",
                    target=exp_tgt,
                    detail=f"Heartbeat expired ({t.name})",
                    metrics={
                        "status": "expired",
                        "error_category": "heartbeat_expired",
                        "error_summary": clean_text(f"Heartbeat expired ({t.name})", MAX_ERROR_SUMMARY_CHARS),
                    },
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
        model: str | None = None,
        heartbeat_ttl_s: float = DEFAULT_TASK_HEARTBEAT_TTL_S,
        progress: str = "",
    ) -> dict[str, Any]:
        tid = validate_tag(task_id, "task_id", required=True)
        assert tid is not None
        tn = validate_tag(tenant, "tenant", required=True)
        assert tn is not None
        bid = validate_tag(batch_id, "batch_id")
        clean_model = validate_model_name(model)
        clean_name = str(name or tid).strip()[:MAX_TASK_NAME_CHARS] or tid
        ttl = max(MIN_TASK_HEARTBEAT_TTL_S, min(MAX_TASK_HEARTBEAT_TTL_S, _require_finite_float(heartbeat_ttl_s, "heartbeat_ttl_s")))
        init_hw = self._sample_hw()
        init_edac = self._sample_edac()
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
                model=clean_model,
                state="running",
                progress=str(progress or "")[:MAX_PROGRESS_CHARS],
                heartbeat_ttl_s=ttl,
                registered_ms=now_ms,
                last_heartbeat_mono=now,
                last_heartbeat_ms=now_ms,
                start_edac=init_edac,
            )
            task.merge_hw_sample(init_hw)
            self._tasks[tid] = task
            reg_tgt: dict[str, Any] = {
                "task_id": tid,
                "kind": "external",
                "tenant": tn,
                "batch_id": bid,
                "source": task.source,
                "summary": clean_name,
                "resumable": bool(resumable),
                "created_ms": now_ms,
            }
            if clean_model:
                reg_tgt["model"] = clean_model
            self._telemetry.record(
                "external_task_registered",
                actor=tn,
                target=reg_tgt,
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

    def set_state(
        self,
        task_id: str,
        state: str,
        *,
        progress: str | None = None,
        error: str | None = None,
        stages: dict[str, float] | None = None,
        extra_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tid = validate_tag(task_id, "task_id", required=True)
        assert tid is not None
        st = str(state or "").strip().lower()
        if st not in VALID_TASK_STATES:
            raise BadSchedulerInputError(f"Invalid task state {state!r}")
        fin_hw = self._sample_hw() if st in ("done", "failed") else None
        fin_edac = self._sample_edac() if st in ("done", "failed") else None
        with self._lock:
            now = self._clock()
            now_ms = self._wall_ms()
            self._expire_locked(now)
            t = self._tasks.get(tid)
            if t is None:
                raise SchedulerError(f"Task {tid} is not registered")
            prev = t.state
            if prev == "paused" and st != "paused" and t.paused_since_ms is not None:
                t.total_paused_ms += max(0, now_ms - t.paused_since_ms)
                t.paused_since_ms = None
            elif prev != "paused" and st == "paused":
                t.paused_since_ms = now_ms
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
                active_ms = max(0, (now_ms - t.registered_ms) - t.total_paused_ms) if t.registered_ms else 0
                dur_s = round(active_ms / MS_PER_SEC, ROUND_S_DIGITS) if t.registered_ms else None
                done_metrics: dict[str, Any] = {"status": st}
                if dur_s is not None:
                    done_metrics["render_s"] = dur_s
                if st == "failed":
                    err_sum = clean_text(error or t.progress, MAX_ERROR_SUMMARY_CHARS)
                    if err_sum:
                        done_metrics["error_summary"] = err_sum
                    done_metrics["error_category"] = classify_error(st, err_sum)
                st_clean = sanitize_stages(stages)
                if st_clean is not None:
                    done_metrics["stages"] = st_clean
                t.merge_hw_sample(fin_hw)
                for mk, mv in t.build_hw_metrics(fin_edac).items():
                    done_metrics[mk] = mv
                if isinstance(extra_metrics, dict):
                    for mk in (
                        "peak_temp_c", "peak_power_w", "hot_warn", "hot_crit", "hottest_card",
                        "temp_spread_c", "card_temps", "dram_free_mib", "edac_ce_delta", "edac_ue_delta",
                    ):
                        if mk in extra_metrics and extra_metrics[mk] is not None:
                            done_metrics[mk] = extra_metrics[mk]
                done_tgt: dict[str, Any] = {
                    "task_id": tid,
                    "kind": "external",
                    "tenant": t.tenant,
                    "batch_id": t.batch_id,
                    "source": t.source,
                    "summary": t.name,
                    "status": st,
                    "created_ms": t.registered_ms,
                }
                if t.model:
                    done_tgt["model"] = t.model
                    done_tgt["recipe"] = {"model": t.model}
                self._telemetry.record(
                    "external_task_done",
                    actor=t.tenant,
                    target=done_tgt,
                    detail=t.progress or st,
                    metrics=done_metrics,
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
        hb_hw = self._sample_hw()
        with self._lock:
            now = self._clock()
            now_ms = self._wall_ms()
            self._expire_locked(now)
            t = self._tasks.get(tid)
            if t is None:
                raise SchedulerError(f"Task {tid} is not registered")
            t.last_heartbeat_mono = now
            t.last_heartbeat_ms = now_ms
            t.card_release_mono = None
            t.card_release_ms = None
            t.merge_hw_sample(hb_hw)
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

    def dismiss(self, task_id: str) -> bool:
        """Silently remove an auto-detected placeholder task without writing a duplicate finish event."""
        with self._lock:
            return self._tasks.pop(str(task_id), None) is not None

    def has_explicit_registered(self, *, ignore_prefix: str = "auto-card-") -> bool:
        """Check whether any explicit running task is present without expiring before passive keepalive."""
        with self._lock:
            return any(
                t.state == "running" and not t.task_id.startswith(ignore_prefix)
                for t in self._tasks.values()
            )

    def observe_card_activity(
        self,
        *,
        cards_held: bool,
        lock_reason: str | None = None,
        hw_sample: dict[str, Any] | None = None,
        ignore_prefix: str = "auto-card-",
    ) -> bool:
        """Keep lock/card-holding explicit tasks alive with continuous peaks, and auto-complete cleanly after release grace."""
        reason = str(lock_reason or "").strip() or None
        reason_lo = reason.lower() if reason else ""
        ready_to_finish: list[str] = []
        with self._lock:
            now = self._clock()
            now_ms = self._wall_ms()
            explicit = [
                t for t in self._tasks.values()
                if t.state == "running" and not t.task_id.startswith(ignore_prefix)
            ]
            if not explicit:
                self._expire_locked(now)
                return False

            holder_id: str | None = None
            if cards_held:
                if len(explicit) == 1:
                    holder_id = explicit[0].task_id
                else:
                    matched: list[ExternalTask] = []
                    if reason:
                        matched = [t for t in explicit if t.observed_lock_reason == reason]
                        if not matched:
                            matched = [
                                t for t in explicit
                                if reason_lo in t.task_id.lower()
                                or reason_lo in t.name.lower()
                                or reason_lo in (t.source or "").lower()
                            ]
                    pool = matched if matched else explicit
                    holder_id = max(pool, key=lambda x: x.registered_ms).task_id

            for t in explicit:
                if t.task_id == holder_id:
                    t.merge_hw_sample(hw_sample)
                    t.observed_card_hold = True
                    if reason:
                        t.observed_lock_reason = reason
                    t.card_release_mono = None
                    t.card_release_ms = None
                    t.last_heartbeat_mono = now
                    t.last_heartbeat_ms = now_ms
                elif t.observed_card_hold:
                    if t.card_release_mono is None:
                        t.card_release_mono = now
                        t.card_release_ms = now_ms
                    elif (now - t.card_release_mono) >= self._release_grace_s:
                        ready_to_finish.append(t.task_id)

            self._expire_locked(now)
            if not ready_to_finish:
                return any(
                    t.state == "running" and not t.task_id.startswith(ignore_prefix)
                    for t in self._tasks.values()
                )

        end_edac = self._sample_edac()
        with self._lock:
            now = self._clock()
            now_ms = self._wall_ms()
            for tid in ready_to_finish:
                t = self._tasks.get(tid)
                if t is None or t.state != "running" or t.card_release_mono is None:
                    continue
                if (now - t.card_release_mono) < self._release_grace_s:
                    continue
                t.state = "done"
                if not t.progress:
                    t.progress = "Completed (cards released)"
                fin_ms = t.card_release_ms if t.card_release_ms is not None else now_ms
                active_ms = max(0, (fin_ms - t.registered_ms) - t.total_paused_ms) if t.registered_ms else 0
                dur_s = round(active_ms / MS_PER_SEC, ROUND_S_DIGITS) if t.registered_ms else None
                done_metrics: dict[str, Any] = {"status": "done", **t.build_hw_metrics(end_edac)}
                if dur_s is not None:
                    done_metrics["render_s"] = dur_s
                t.last_heartbeat_mono = now
                t.last_heartbeat_ms = now_ms
                obs_tgt: dict[str, Any] = {
                    "task_id": tid,
                    "kind": "external",
                    "tenant": t.tenant,
                    "batch_id": t.batch_id,
                    "source": t.source,
                    "summary": t.name,
                    "status": "done",
                    "created_ms": t.registered_ms,
                }
                if t.model:
                    obs_tgt["model"] = t.model
                    obs_tgt["recipe"] = {"model": t.model}
                self._telemetry.record(
                    "external_task_done",
                    actor=t.tenant,
                    target=obs_tgt,
                    detail=t.progress,
                    metrics=done_metrics,
                    ts_ms=now_ms,
                )
            return any(
                t.state == "running" and not t.task_id.startswith(ignore_prefix)
                for t in self._tasks.values()
            )

    def has_explicit_running(self, *, ignore_prefix: str = "auto-card-") -> bool:
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            return any(
                t.state == "running" and not t.task_id.startswith(ignore_prefix)
                for t in self._tasks.values()
            )

    def has_running_card_holder(self, *, allow_auto_card_lock: bool = False) -> bool:
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            for t in self._tasks.values():
                if t.state != "running":
                    continue
                if allow_auto_card_lock and t.task_id.startswith("auto-card-") and t.source == "card-lock":
                    continue
                return True
            return False

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            return [t.to_dict(now) for t in self._tasks.values() if t.state in ("running", "paused")]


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


class SchedulerTaskClient:
    """Fail-open stdlib HTTP client for cooperative pause/resume of external AI tasks (e.g. LoRA training)."""

    def __init__(
        self,
        base_url: str,
        *,
        task_id: str,
        name: str,
        tenant: str = OPERATOR,
        source: str = "external-ai",
        model: str | None = None,
        resumable: bool = True,
        heartbeat_ttl_s: float = DEFAULT_TASK_HEARTBEAT_TTL_S,
        owner_token_file: Path = DEFAULT_OWNER_TOKEN_FILE,
        timeout_s: float = SCHEDULER_CLIENT_TIMEOUT_S,
    ) -> None:
        self._base = str(base_url).rstrip("/")
        self._task_id = validate_tag(task_id, "task_id", required=True) or "ext-task"
        self._name = clean_text(name, MAX_TASK_NAME_CHARS) or self._task_id
        self._tenant = validate_tag(tenant, "tenant") or OPERATOR
        self._source = validate_tag(source, "source") or "external-ai"
        self._model = validate_model_name(model)
        self._resumable = bool(resumable)
        self._ttl_s = float(heartbeat_ttl_s)
        self._token_file = Path(owner_token_file)
        self._timeout_s = max(0.1, float(timeout_s))
        self._registered = False

    @property
    def task_id(self) -> str:
        return self._task_id

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        url = f"{self._base}{path}"
        headers = {"Content-Type": "application/json", H3_SOURCE_HEADER: self._source}
        tok = read_owner_token(self._token_file)
        if tok:
            headers[OWNER_TOKEN_HEADER] = tok
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            obj = json.loads(raw) if raw.strip() else {}
            return obj if isinstance(obj, dict) else None
        except urllib.error.HTTPError as exc:
            exc.close()
            return None
        except (OSError, urllib.error.URLError, ValueError):
            return None

    def register(self, *, progress: str = "") -> bool:
        body: dict[str, Any] = {
            "task_id": self._task_id,
            "name": self._name,
            "tenant": self._tenant,
            "source": self._source,
            "resumable": self._resumable,
            "heartbeat_ttl_s": self._ttl_s,
            "progress": clean_text(progress, MAX_PROGRESS_CHARS) or "",
        }
        if self._model:
            body["model"] = self._model
        obj = self._post("/scheduler/tasks/register", body)
        ok = bool(obj and obj.get("ok"))
        if ok:
            self._registered = True
        return ok

    def heartbeat(self, progress: str = "") -> dict[str, Any]:
        if not self._registered:
            return {"ok": False, "action": "continue"}
        obj = self._post(
            f"/scheduler/tasks/{self._task_id}/heartbeat",
            {"progress": clean_text(progress, MAX_PROGRESS_CHARS) or ""},
        )
        if not obj or not obj.get("ok"):
            return {"ok": False, "action": "continue"}
        return obj

    def set_state(
        self,
        state: str,
        *,
        progress: str = "",
        error: str | None = None,
        stages: dict[str, float] | None = None,
    ) -> bool:
        if not self._registered:
            return False
        body: dict[str, Any] = {"state": str(state), "progress": clean_text(progress, MAX_PROGRESS_CHARS) or ""}
        if error:
            body["error"] = clean_text(error, MAX_ERROR_SUMMARY_CHARS)
        st_c = sanitize_stages(stages)
        if st_c:
            body["stages"] = st_c
        obj = self._post(f"/scheduler/tasks/{self._task_id}/state", body)
        return bool(obj and obj.get("ok"))


def read_tt_refcnt(path: Path = TT_REFCNT_PATH) -> int | None:
    """Read /sys/module/tenstorrent/refcnt passively; returns None if module absent."""
    try:
        return int(Path(path).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def wait_tt_refcnt_zero(
    *,
    timeout_s: float = DEFAULT_REFCNT_TIMEOUT_S,
    poll_s: float = DEFAULT_REFCNT_POLL_S,
    refcnt_fn: Callable[[], int | None] = read_tt_refcnt,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """Wait until Tenstorrent kernel refcnt reaches 0 (or module absent). Returns False on timeout."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    step = max(0.01, float(poll_s))
    while True:
        rc = refcnt_fn()
        if rc is None or rc == 0:
            return True
        if time.monotonic() >= deadline:
            return False
        sleep_fn(step)


class CardServiceHandoff:
    """Generic P150 card handoff between an external AI task (e.g. training) and inference services."""

    def __init__(
        self,
        *,
        stack: str = "h3image",
        lock_file: Path = DEFAULT_STACK_LOCK_PATH,
        refcnt_fn: Callable[[], int | None] = read_tt_refcnt,
        run_cmd: Callable[[Sequence[str]], int] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        refcnt_timeout_s: float = DEFAULT_REFCNT_TIMEOUT_S,
        refcnt_poll_s: float = DEFAULT_REFCNT_POLL_S,
    ) -> None:
        self._stack = str(stack if stack in STACK_SERVICE_UNITS else "h3image")
        self._lock_file = Path(lock_file)
        self._refcnt_fn = refcnt_fn
        self._run_cmd = run_cmd if run_cmd is not None else self._default_run_cmd
        self._sleep_fn = sleep_fn
        self._refcnt_timeout_s = float(refcnt_timeout_s)
        self._refcnt_poll_s = float(refcnt_poll_s)
        self._saved_lock_bytes: bytes | None = None

    @staticmethod
    def _default_run_cmd(argv: Sequence[str]) -> int:
        try:
            done = subprocess.run(list(argv), capture_output=True, text=True, timeout=180, check=False)
            return int(done.returncode)
        except (OSError, subprocess.TimeoutExpired):
            return 1

    def _wait_refcnt_zero(self) -> bool:
        return wait_tt_refcnt_zero(
            timeout_s=self._refcnt_timeout_s,
            poll_s=self._refcnt_poll_s,
            refcnt_fn=self._refcnt_fn,
            sleep_fn=self._sleep_fn,
        )

    def _restore_lock_file(self) -> bool:
        """Atomically restore saved stack lock bytes with 0o644 mode via O_EXCL|O_NOFOLLOW, refusing symlinks."""
        if self._saved_lock_bytes is None:
            return True
        parent = self._lock_file.parent
        if parent.is_symlink() or self._lock_file.is_symlink():
            return False
        tmp: Path | None = None
        fd = -1
        try:
            parent.mkdir(parents=True, exist_ok=True)
            if parent.is_symlink() or self._lock_file.is_symlink():
                return False
            tmp = parent / f".{self._lock_file.name}.tmp_{os.getpid()}_{uuid.uuid4().hex[:LOCK_TMP_HEX_CHARS]}"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(str(tmp), flags, STACK_LOCK_FILE_MODE)
            os.fchmod(fd, STACK_LOCK_FILE_MODE)
            with os.fdopen(fd, "wb") as fh:
                fd = -1
                fh.write(self._saved_lock_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            if self._lock_file.is_symlink():
                try:
                    tmp.unlink()
                except OSError:
                    pass
                return False
            os.replace(tmp, self._lock_file)
            return True
        except OSError:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    pass
            return False

    def on_pause_hand_to_inference(self) -> bool:
        """After external AI task closes cards, wait refcnt==0, suspend stack lock, and start inference service."""
        if not self._wait_refcnt_zero():
            return False
        self._saved_lock_bytes = None
        try:
            if self._lock_file.is_file() and not self._lock_file.is_symlink():
                self._saved_lock_bytes = self._lock_file.read_bytes()
                self._lock_file.unlink(missing_ok=True)
        except OSError:
            pass
        unit = STACK_SERVICE_UNITS[self._stack]
        if self._run_cmd(["systemctl", "--user", "start", unit]) != 0:
            if self._restore_lock_file():
                self._saved_lock_bytes = None
            return False
        return True

    def on_resume_reclaim_cards(self) -> bool:
        """Stop inference services, verify refcnt==0, and restore stack lock before external AI task re-opens cards."""
        for unit in STACK_SERVICE_UNITS.values():
            self._run_cmd(["systemctl", "--user", "stop", unit])
        if not self._wait_refcnt_zero():
            return False
        if self._saved_lock_bytes is not None:
            if self._restore_lock_file():
                self._saved_lock_bytes = None
        return True
