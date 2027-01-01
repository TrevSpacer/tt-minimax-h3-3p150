#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_seedvr2_job.py -- Cooperative scheduler-registered SeedVR2 card job runner with persistent checkpoints.

Registers every SeedVR2 card run via POST http://127.0.0.1:8197/scheduler/tasks/register
(SchedulerTaskClient, resumable=True) so /.queue displays 'Pause AI task safely' and auto-hands
the 4x Blackhole P150 cards back to h6-card-h3family.service (CardServiceHandoff) whenever
remote-client or TrevSpacer requests priority or pauses the job, then auto-resumes from the exact
last completed atomic stage checkpoint (prep -> encode -> dit -> decode).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request  # noqa: F401  # retained for test monkeypatch compatibility
import uuid
from typing import Any, Callable, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
H3_3CARD_DIR = Path("./tt_minimax_h3")
for _cand in (TOOLS_DIR, H3_3CARD_DIR):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import h3_core_io as _core_io  # noqa: E402

# ---- Constants (Rule 2a) -------------------------------------------------------------------------
DEFAULT_SCHEDULER_URL = "http://127.0.0.1:8197"
DEFAULT_HANDOFF_STACK = "h3image"
REMOTE_SEEDVR_DIR = "/mnt/host-HDDdata/ColdStore/seedvr"
REMOTE_TTNN_PY = "python3"
REMOTE_TT_METAL_HOME = "./tt_metal_src"
REMOTE_H3_STACK = "./scripts/h3-stack"
REMOTE_READY_FILE = "/tmp/tt_minimax_h3_h6.ready"
REMOTE_COMFY_QUEUE_URL = "http://127.0.0.1:8188/api/queue"
REMOTE_FRIEND_QUEUE_URL = "http://127.0.0.1:8196/api/queue"
REMOTE_GATEWAY_QUEUE_URL = "http://127.0.0.1:8197/queue"
REMOTE_COMFY_QUEUE_URLS = (
    REMOTE_COMFY_QUEUE_URL,
    "http://127.0.0.1:8188/api/queue",
    REMOTE_GATEWAY_QUEUE_URL,
)
REMOTE_IMAGE_HEALTH_URL = "http://127.0.0.1:8199/health"
PREP_WORKERS = 4
PREP_OMP_THREADS = 8
REMOTE_TP4_CACHE_SUBDIR = ".cache/h3_tt_weights"
REMOTE_JIT_SRC_SUBDIR = ".cache/tt-metal-cache"
REMOTE_JIT_DP_SUBDIR = ".cache/h3_seedvr2_dp"

VALID_MODES = ("tp4-resident", "dp", "single")
VALID_BACKENDS = {
    "seedvr2-7b": ("7B", "ckpt/7b/seedvr2_ema_7b.pth"),
    "seedvr2-3b": ("3B", "ckpt/seedvr2_ema_3b.pth"),
}
VALID_WEIGHT_DTYPES = ("bf16", "bfp8_b")
VALID_STAGES = ("prep", "encode", "dit", "decode")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SAFE_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")
VALID_SEEDVR2_MODELS = frozenset({"seedvr2_7b", "seedvr2_3b"})
API_JOB_ID_MAX_CHARS = 48
DEFAULT_TENANT = "operator"
FLUX3_SERVICE_UNIT = "h6-card-fast.service"
FLUX3_HANDOFF_STACK = "flux3"

MAX_CARDS = 4
MIN_CARDS = 1
HOST_CPU_BUDGET = 44
VAE_MAX_OMP_THREADS = 11
INFERENCE_SERVICES = ("h6-card-h3family.service", "h6-card-fast.service")
TID_HEX_CHARS = 6
VAE_ENC_CHUNK = 4
VAE_DEC_CHUNK = 1
VAE_DEC_FIRST_EXTRA = 0
DEFAULT_SEED = 666
RGB_CHANNELS = 3
FRAME_MOD = 4
FRAME_REM = 1
STOP_EXIT_CODE = 4
BAD_SPEC_EXIT_CODE = 2
SPEC_MAX_BYTES = 4 * 1024 * 1024
MAX_JOBS = 1024
DEFAULT_WINDOW_SIZE = 16
DEFAULT_MAX_REMOTE_GIB = 24.0
GIB_BYTES = 1024 ** 3
SEEDVR2_MIN_CGROUP_BYTES = 64 * GIB_BYTES
SEEDVR2_SCOPE_MEM_HIGH = "128G"
SEEDVR2_SCOPE_MEM_MAX = "160G"
HEAVY_WORKER_TAG_PREFIXES = ("encode:", "encode-batch:", "decode:", "decode-batch:", "dit:", "prefetch:", "vae-cache:")
VAE_CACHE_COMPONENT = "seedvr2_vae"
VAE_CACHE_FILENAME = "ema_vae.safetensors"
PREFETCH_PREFIXES = ("qwen3vl_",)
PREFETCH_STOP_GRACE_S = 5.0
DEFAULT_CGROUP_FILE = Path("/proc/self/cgroup")
DEFAULT_CGROUP_ROOT = Path("/sys/fs/cgroup")
CGROUP_V2_PREFIX = "0::"
DECODE_OUT_CAP_FRACTION = 0.5
CLIP_READY_PREFIX = "SEEDVR2_CLIP_READY"
WINDOW_PREP_WORKERS = 2

LOOPBACK_HOSTS = ("127.0.0.1", "localhost")
HEARTBEAT_TTL_S = 120.0
HEARTBEAT_INTERVAL_S = 5.0
PAUSE_POLL_S = 5.0
REFCNT_WAIT_S = 90
RESTORE_WAIT_S = 180
HTTP_PROBE_TIMEOUT_S = 5.0
SUBPROC_POLL_S = 0.5
TERM_GRACE_S = 10.0
WATCHER_JOIN_TIMEOUT_S = 2.0


class SeedVR2JobError(Exception):
    """Domain error for SeedVR2 job validation, checkpointing, or card handoff."""


class SeedVR2CancelledError(SeedVR2JobError):
    """Raised when a SeedVR2 job is cancelled via cancel_event."""


def _reject_symlink(path: Path, label: str) -> None:
    if path.is_symlink() or (path.parent.exists() and path.parent.is_symlink()):
        raise SeedVR2JobError(f"refusing symlink {label}: {path}")


def should_escape_memory_cgroup(
    *,
    cgroup_file: Path = DEFAULT_CGROUP_FILE,
    cgroup_root: Path = DEFAULT_CGROUP_ROOT,
) -> bool:
    """Return True iff any cgroup v2 ancestor limits memory.high or memory.max below SEEDVR2_MIN_CGROUP_BYTES."""
    try:
        raw = cgroup_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    rel = ""
    for ln in raw.splitlines():
        if ln.startswith(CGROUP_V2_PREFIX):
            rel = ln[len(CGROUP_V2_PREFIX) :].strip()
            break
    if not rel:
        return False
    root_res = cgroup_root.resolve()
    cur = (root_res / rel.lstrip("/")).resolve()
    if not cur.is_relative_to(root_res):
        return False
    min_lim: int | None = None
    while True:
        for fname in ("memory.high", "memory.max"):
            p = cur / fname
            try:
                txt = p.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if txt.isdigit():
                val = int(txt)
                if val > 0 and (min_lim is None or val < min_lim):
                    min_lim = val
        if cur == root_res or cur.parent == cur:
            break
        cur = cur.parent
    return min_lim is not None and min_lim < SEEDVR2_MIN_CGROUP_BYTES


def wrap_worker_argv(
    argv: list[str],
    tag: str,
    *,
    escape_cgroup: bool,
    systemd_run_bin: str | None,
) -> list[str]:
    """Run heavy ttnn/compact_carries workers in a transient 128G/160G user scope when parent cgroup is tight."""
    if escape_cgroup and systemd_run_bin and any(tag.startswith(pfx) for pfx in HEAVY_WORKER_TAG_PREFIXES):
        return [
            systemd_run_bin,
            "--user",
            "--scope",
            "--quiet",
            "-p",
            f"MemoryHigh={SEEDVR2_SCOPE_MEM_HIGH}",
            "-p",
            f"MemoryMax={SEEDVR2_SCOPE_MEM_MAX}",
            "--",
            *argv,
        ]
    return argv


def _resolve_weight_cache_root(base_home: Path) -> Path:
    raw = os.environ.get("H3_WEIGHT_CACHE_DIR", "").strip()
    p = Path(os.path.expanduser(raw)) if raw else (base_home / REMOTE_TP4_CACHE_SUBDIR)
    _reject_symlink(p, "H3_WEIGHT_CACHE_DIR")
    return p


def _build_prefetch_argv(
    cache_root: Path,
    wc_script: Path,
    *,
    escape_cgroup: bool,
    systemd_run_bin: str | None,
) -> list[str] | None:
    """Build escaped CLI argv for decode-overlapped NVMe prefetch; returns None fail-closed if tight cgroup cannot escape."""
    if escape_cgroup and not systemd_run_bin:
        return None
    base = [
        sys.executable,
        str(wc_script),
        "--prefetch-dir",
        str(cache_root),
        "--prefixes",
        *PREFETCH_PREFIXES,
    ]
    return wrap_worker_argv(base, "prefetch:qwen3vl", escape_cgroup=escape_cgroup, systemd_run_bin=systemd_run_bin)


class _PrefetchHandle:
    """Idempotent handle around a decode-overlapped h3_weight_cache --prefetch-dir subprocess."""

    def __init__(self, proc: subprocess.Popen[Any]) -> None:
        self._proc = proc
        self._stopped = False

    def stop(self) -> None:
        if self._stopped and self._proc.poll() is not None:
            return
        try:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=PREFETCH_STOP_GRACE_S)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
                except BaseException:
                    self._proc.kill()
                    self._proc.wait()
                    raise
            else:
                self._proc.wait()
        except OSError:
            pass
        finally:
            if self._proc.poll() is not None:
                self._stopped = True


def validate_job_spec(spec: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise SeedVR2JobError("job spec must be a JSON object")
    work_raw = Path(str(spec.get("work_dir") or ""))
    if not str(work_raw) or not work_raw.is_absolute():
        raise SeedVR2JobError(f"work_dir must be an absolute path, got {work_raw!r}")
    _reject_symlink(work_raw, "work_dir")

    mode = str(spec.get("mode") or "tp4-resident")
    if mode not in VALID_MODES:
        raise SeedVR2JobError(f"unsupported mode {mode!r}; expected one of {VALID_MODES}")
    backend = str(spec.get("backend") or "seedvr2-7b")
    if backend not in VALID_BACKENDS:
        raise SeedVR2JobError(f"unsupported backend {backend!r}; expected one of {sorted(VALID_BACKENDS)}")
    if mode == "tp4-resident" and backend != "seedvr2-7b":
        raise SeedVR2JobError("tp4-resident mode requires backend='seedvr2-7b'")

    cards = spec.get("cards", MAX_CARDS)
    if isinstance(cards, bool) or not isinstance(cards, int) or not (MIN_CARDS <= cards <= MAX_CARDS):
        raise SeedVR2JobError(f"cards must be int in [{MIN_CARDS}..{MAX_CARDS}], got {cards!r}")
    weight_dtype = str(spec.get("weight_dtype") or "bf16")
    if weight_dtype not in VALID_WEIGHT_DTYPES:
        raise SeedVR2JobError(f"unsupported weight_dtype {weight_dtype!r}")

    raw_jobs = spec.get("jobs")
    if not isinstance(raw_jobs, list) or not raw_jobs or len(raw_jobs) > MAX_JOBS:
        raise SeedVR2JobError(f"jobs must be a list of 1..{MAX_JOBS} items")
    jobs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_raws: set[str] = set()
    seen_outs: set[str] = set()
    seen_mp4s: set[str] = set()
    for idx, jb in enumerate(raw_jobs):
        if not isinstance(jb, dict):
            raise SeedVR2JobError(f"job {idx} must be a dict")
        jid = str(jb.get("job_id") or f"s{idx:03d}")
        raw_n = str(jb.get("raw_name") or "")
        mp4_n = str(jb.get("mp4_name") or "")
        out_n = str(jb.get("out_name") or "")
        if not SAFE_ID_RE.fullmatch(jid) or not SAFE_ID_RE.fullmatch(raw_n) or not SAFE_ID_RE.fullmatch(out_n):
            raise SeedVR2JobError(f"unsafe job identifier or filename in job {idx}: {jb!r}")
        if mp4_n and not SAFE_ID_RE.fullmatch(mp4_n):
            raise SeedVR2JobError(f"unsafe mp4_name in job {idx}: {mp4_n!r}")
        if jid in seen_ids or raw_n in seen_raws or out_n in seen_outs or (mp4_n and mp4_n in seen_mp4s):
            raise SeedVR2JobError(f"duplicate job identifier or filename in job {idx}: {jid!r}")
        seen_ids.add(jid)
        seen_raws.add(raw_n)
        seen_outs.add(out_n)
        if mp4_n:
            seen_mp4s.add(mp4_n)
        raw_nf = jb.get("frames")
        if isinstance(raw_nf, bool) or not isinstance(raw_nf, int):
            raise SeedVR2JobError(f"job {jid} frames must be int, got {raw_nf!r}")
        nf = int(raw_nf)
        if nf < 1 or (nf % FRAME_MOD) != FRAME_REM:
            raise SeedVR2JobError(f"job {jid} requires frames == 1 (mod 4), got {nf}")
        dims = {}
        for dk in ("src_w", "src_h", "res_w", "res_h"):
            dv = jb.get(dk)
            if isinstance(dv, bool) or not isinstance(dv, int) or dv <= 0:
                raise SeedVR2JobError(f"job {jid} {dk} must be positive int, got {dv!r}")
            dims[dk] = int(dv)
        entry: dict[str, Any] = {
            "job_id": jid,
            "raw_name": raw_n,
            "out_name": out_n,
            "src_w": dims["src_w"],
            "src_h": dims["src_h"],
            "frames": nf,
            "res_w": dims["res_w"],
            "res_h": dims["res_h"],
        }
        if mp4_n:
            entry["mp4_name"] = mp4_n
        if jb.get("orig_frames") is not None:
            raw_of = jb["orig_frames"]
            if isinstance(raw_of, bool) or not isinstance(raw_of, int) or raw_of < 1 or raw_of > nf or (nf - raw_of) >= FRAME_MOD:
                raise SeedVR2JobError(f"job {jid} invalid orig_frames={raw_of!r} for frames={nf}")
            entry["orig_frames"] = int(raw_of)
        jobs.append(entry)
    sched_raw = spec.get("scheduler_url", DEFAULT_SCHEDULER_URL)
    sched_url: str | None = None
    if sched_raw is not None and str(sched_raw).strip():
        parsed = urllib.parse.urlparse(str(sched_raw).strip())
        if parsed.scheme != "http" or parsed.hostname not in LOOPBACK_HOSTS:
            raise SeedVR2JobError(f"scheduler_url must be a loopback http:// URL, got {sched_raw!r}")
        sched_url = str(sched_raw).strip()
    raw_win = spec.get("window_size", DEFAULT_WINDOW_SIZE)
    if isinstance(raw_win, bool) or not isinstance(raw_win, int) or raw_win < 0:
        raise SeedVR2JobError(f"window_size must be non-negative int, got {raw_win!r}")
    raw_cap = spec.get("max_remote_gib", DEFAULT_MAX_REMOTE_GIB)
    if (
        isinstance(raw_cap, bool)
        or not isinstance(raw_cap, (int, float))
        or not math.isfinite(float(raw_cap))
        or float(raw_cap) < 0.0
    ):
        raise SeedVR2JobError(f"max_remote_gib must be finite non-negative number, got {raw_cap!r}")
    raw_tenant = spec.get("tenant")
    if raw_tenant is None:
        tenant = DEFAULT_TENANT
    elif not isinstance(raw_tenant, str) or not SAFE_TAG_RE.fullmatch(raw_tenant.strip()):
        raise SeedVR2JobError(f"invalid tenant tag: {raw_tenant!r}")
    else:
        tenant = raw_tenant.strip()
    raw_model = spec.get("model")
    if raw_model is None:
        model_name = backend.replace("-", "_")
    elif not isinstance(raw_model, str) or raw_model.strip() not in VALID_SEEDVR2_MODELS:
        raise SeedVR2JobError(f"unsupported model {raw_model!r}; expected one of {sorted(VALID_SEEDVR2_MODELS)}")
    else:
        model_name = raw_model.strip()
    raw_api_jid = spec.get("api_job_id")
    api_job_id: str | None = None
    if raw_api_jid is not None and raw_api_jid != "":
        if not isinstance(raw_api_jid, str) or len(raw_api_jid) > API_JOB_ID_MAX_CHARS or not SAFE_ID_RE.fullmatch(raw_api_jid):
            raise SeedVR2JobError(f"invalid api_job_id: {raw_api_jid!r}")
        api_job_id = raw_api_jid
    return {
        "work_dir": str(work_raw),
        "mode": mode,
        "backend": backend,
        "tenant": tenant,
        "model": model_name,
        "api_job_id": api_job_id,
        "cards": int(cards),
        "tp": int(spec.get("tp", 1)),
        "weight_dtype": weight_dtype,
        "oncard_gather": bool(spec.get("oncard_gather", True)),
        "fast_host": bool(spec.get("fast_host", True)),
        "fast_vae": bool(spec.get("fast_vae", True)),
        "minimal_matmul": bool(spec.get("minimal_matmul", True)),
        "gc_intermediates": bool(spec.get("gc_intermediates", False)),
        "window_size": int(raw_win),
        "max_remote_gib": float(raw_cap),
        "seed": int(spec.get("seed", DEFAULT_SEED)),
        "resumable": bool(spec.get("resumable", True)),
        "scheduler_url": sched_url,
        "task_name": str(spec.get("task_name") or f"SeedVR2 {backend} {mode} ({len(jobs)} clips)"),
        "jobs": jobs,
    }


def stage_done_path(work_dir: Path, stage: str, job_id: str) -> Path:
    if stage not in VALID_STAGES or not SAFE_ID_RE.fullmatch(job_id):
        raise SeedVR2JobError(f"invalid checkpoint stage/job_id: {stage!r}/{job_id!r}")
    return work_dir / f"ckpt_{stage}_{job_id}.done"


def write_stage_done(work_dir: Path, stage: str, job_id: str, *, artifact: Path) -> Path:
    marker = stage_done_path(work_dir, stage, job_id)
    _reject_symlink(marker, "checkpoint marker")
    _reject_symlink(artifact, "checkpoint artifact")
    payload = {"stage": stage, "job_id": job_id, "artifact": artifact.name, "size": artifact.stat().st_size, "ts": time.time()}
    _core_io.write_json_atomic(marker, payload, indent=None, fsync=True)
    return marker


def is_stage_done(work_dir: Path, stage: str, job_id: str, *, artifact: Path, expected_bytes: int | None = None) -> bool:
    marker = stage_done_path(work_dir, stage, job_id)
    if marker.is_symlink() or not marker.is_file():
        return False
    if artifact.is_symlink() or not artifact.is_file():
        return False
    sz = artifact.stat().st_size
    if sz <= 0:
        return False
    if expected_bytes is not None and sz != expected_bytes:
        return False
    return True


def _http_get_json(url: str) -> dict[str, Any]:
    try:
        return _core_io.http_get_json_safe(url, timeout_s=HTTP_PROBE_TIMEOUT_S)
    except (OSError, urllib.error.URLError, ValueError):
        return {}


def _default_check_idle() -> bool:
    busy = False
    for q_url in REMOTE_COMFY_QUEUE_URLS:
        q_obj = _http_get_json(q_url)
        # Support both ComfyUI /api/queue (queue_running/queue_pending) and :8197 /queue (now/now_image/waiting/external_tasks)
        wi_raw = q_obj.get("waiting_images")
        wi_busy = (
            bool(wi_raw)
            if isinstance(wi_raw, (list, tuple))
            else (isinstance(wi_raw, (int, float)) and not isinstance(wi_raw, bool) and int(wi_raw) > 0)
        )
        wi_tot = q_obj.get("waiting_images_total")
        wi_tot_busy = isinstance(wi_tot, (int, float)) and not isinstance(wi_tot, bool) and int(wi_tot) > 0
        wt_raw = q_obj.get("waiting_total")
        wt_busy = isinstance(wt_raw, (int, float)) and not isinstance(wt_raw, bool) and int(wt_raw) > 0
        if (
            q_obj.get("queue_running")
            or q_obj.get("queue_pending")
            or q_obj.get("running")
            or q_obj.get("queued")
            or q_obj.get("now")
            or q_obj.get("now_image")
            or q_obj.get("waiting")
            or wt_busy
            or wi_busy
            or wi_tot_busy
            or q_obj.get("external_tasks")
        ):
            busy = True
            break
    if not busy:
        health = _http_get_json(REMOTE_IMAGE_HEALTH_URL)
        busy = bool(health.get("busy"))
    if not busy:
        print("IDLE_CONFIRMED", flush=True)
    return not busy


def _default_wait_refcnt_zero() -> bool:
    for _ in range(REFCNT_WAIT_S):
        try:
            if Path("/sys/module/tenstorrent/refcnt").read_text(encoding="utf-8").strip() == "0":
                return True
        except OSError:
            return True
        time.sleep(1.0)
    return False


def _detect_active_inference_service() -> str:
    for unit in INFERENCE_SERVICES:
        try:
            rc = subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", unit],
                check=False,
                timeout=HTTP_PROBE_TIMEOUT_S,
            ).returncode
            if rc == 0:
                return unit
        except OSError:
            pass
    return INFERENCE_SERVICES[0]


def _default_start_service_and_wait(service_unit: str = INFERENCE_SERVICES[0]) -> bool:
    subprocess.run(["systemctl", "--user", "start", service_unit], check=False, timeout=REFCNT_WAIT_S)
    for _ in range(RESTORE_WAIT_S):
        h = _http_get_json(REMOTE_IMAGE_HEALTH_URL)
        if Path(REMOTE_READY_FILE).is_file() and h.get("ok") is True and not h.get("busy"):
            return True
        time.sleep(1.0)
    return False


def _default_stop_service() -> bool:
    ok = True
    for unit in INFERENCE_SERVICES:
        rc = subprocess.run(["systemctl", "--user", "stop", unit], check=False, timeout=REFCNT_WAIT_S).returncode
        if rc != 0:
            ok = False
    return ok


def _ensure_extra_deps(work: Path) -> Path:
    extra = work / "extra_deps"
    extra.mkdir(parents=True, exist_ok=True)
    for sub, pkgs in (("pydeps", ("einops", "rotary_embedding_torch", "beartype")), ("pydeps2", ("omegaconf", "antlr4", "yaml", "_yaml"))):
        for pkg in pkgs:
            dst = extra / pkg
            src = Path(REMOTE_SEEDVR_DIR) / sub / pkg
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            dst.symlink_to(src)
    return extra


def _prepare_cow_jit_homes(base_home: Path, work_name: str, eff_cards: int) -> Path:
    """Return persistent per-card JIT cache root (c0..c3) seeded ONCE via btrfs CoW reflink."""
    if not SAFE_ID_RE.fullmatch(work_name):
        raise SeedVR2JobError(f"unsafe work directory basename for CoW JIT cache: {work_name!r}")
    jit_root = (base_home / REMOTE_JIT_DP_SUBDIR).resolve()
    _reject_symlink(jit_root, "persistent JIT cache root")
    src_cache = base_home / REMOTE_JIT_SRC_SUBDIR

    def _seed_one(c: int) -> None:
        c_home = jit_root / f"c{c}"
        c_cache = c_home / ".cache"
        c_cache.mkdir(parents=True, exist_ok=True)
        dst_m = c_cache / "tt-metal-cache"
        if src_cache.is_dir() and not dst_m.exists():
            subprocess.run(["cp", "-a", "--reflink=auto", str(src_cache), str(dst_m)], check=False)

    if eff_cards <= 1:
        _seed_one(0)
    else:
        with ThreadPoolExecutor(max_workers=eff_cards) as pool:
            list(pool.map(_seed_one, range(eff_cards)))
    return jit_root


def _unlink_regular(path: Path) -> None:
    if not path.is_symlink() and path.is_file():
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def is_stage_satisfied(work_dir: Path, stage: str, jb: dict[str, Any]) -> bool:
    """Return True if stage is complete OR superseded by a completed downstream stage (GC-safe resume)."""
    jid = jb["job_id"]
    exp_dec = int(jb["frames"]) * int(jb["res_w"]) * int(jb["res_h"]) * RGB_CHANNELS
    if stage == "decode":
        if is_stage_done(work_dir, "decode", jid, artifact=work_dir / jb["out_name"], expected_bytes=exp_dec):
            return True
        dec_m = stage_done_path(work_dir, "decode", jid)
        pulled_m = work_dir / f"ckpt_pulled_{jid}.done"
        return (not dec_m.is_symlink() and dec_m.is_file() and not pulled_m.is_symlink() and pulled_m.is_file())
    if stage == "dit":
        dec_m = stage_done_path(work_dir, "decode", jid)
        return is_stage_done(work_dir, "dit", jid, artifact=work_dir / f"lat_out_{jid}.pt") or (not dec_m.is_symlink() and dec_m.is_file())
    if stage == "encode":
        return is_stage_done(work_dir, "encode", jid, artifact=work_dir / f"lat_in_{jid}.pt") or is_stage_satisfied(work_dir, "dit", jb)
    if stage == "prep":
        return is_stage_done(work_dir, "prep", jid, artifact=work_dir / f"prep_{jid}.pt") or is_stage_satisfied(work_dir, "encode", jb)
    raise SeedVR2JobError(f"unknown stage: {stage!r}")


def _checkpoint_summary(work: Path, jobs: Sequence[dict[str, Any]]) -> str:
    n = len(jobs)
    n_enc = sum(1 for jb in jobs if is_stage_satisfied(work, "encode", jb))
    n_dit = sum(1 for jb in jobs if is_stage_satisfied(work, "dit", jb))
    n_dec = sum(
        1 for jb in jobs
        if (not stage_done_path(work, "decode", jb["job_id"]).is_symlink() and stage_done_path(work, "decode", jb["job_id"]).is_file())
    )
    return f"ckpt enc={n_enc}/{n} dit={n_dit}/{n} dec={n_dec}/{n}"


class _SeedVR2JobRunner:
    """Stateful runner for prep -> encode -> dit -> decode with cooperative pause/resume & checkpoints."""

    def __init__(
        self,
        raw_spec: dict[str, Any],
        *,
        sched_client: Any = None,
        handoff: Any = None,
        run_cmd_fn: Callable[[str, list[str], dict[str, str], str | None], int] | None = None,
        check_idle_fn: Callable[[], bool] = _default_check_idle,
        lock_fn: Callable[[str], bool] | None = None,
        unlock_fn: Callable[[], None] | None = None,
        stop_service_fn: Callable[[], bool] = _default_stop_service,
        start_service_fn: Callable[[], bool] = _default_start_service_and_wait,
        detect_service_fn: Callable[[], str] | None = None,
        wait_refcnt_fn: Callable[[], bool] = _default_wait_refcnt_zero,
        sleep_fn: Callable[[float], None] = time.sleep,
        cancel_event: threading.Event | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_outputs_ready: Callable[[], None] | None = None,
        spawn_prefetch_fn: Callable[[list[str], dict[str, str]], Any] | None = None,
    ) -> None:
        self.spec = validate_job_spec(raw_spec)
        self.work = Path(self.spec["work_dir"])
        self.work.mkdir(parents=True, exist_ok=True)
        self.jobs: list[dict[str, Any]] = self.spec["jobs"]
        self.mode: str = self.spec["mode"]
        self.backend: str = self.spec["backend"]
        self.variant, ckpt_rel = VALID_BACKENDS[self.backend]
        self.ckpt_path = f"{REMOTE_SEEDVR_DIR}/{ckpt_rel}"
        self.pos_emb_path = f"{REMOTE_SEEDVR_DIR}/ckpt/pos_emb.pt"
        self.vae_ckpt = f"{REMOTE_SEEDVR_DIR}/ckpt/ema_vae.pth"
        self.batch_vae_ckpt = self.vae_ckpt
        self.batch_vae_fallback: str | None = None
        self.base_home = Path.home()
        self.cache_root = _resolve_weight_cache_root(self.base_home)
        wc_work = self.work / "h3_weight_cache.py"
        self.wc_script = wc_work if (wc_work.is_file() and not wc_work.is_symlink()) else (TOOLS_DIR / "h3_weight_cache.py")
        self.status_file = self.work / "dit_progress.txt"
        self.stop_file = self.work / "STOP"

        self.py_clip = f"{self.work}/extra_deps:{REMOTE_SEEDVR_DIR}/e2ekit:{REMOTE_SEEDVR_DIR}/s5a:./tt_metal_src:$HOME/ttm-2610:$HOME/ttm-2610/models"
        self.py_tp4 = f"{self.work}:./tt_metal_src:$HOME/ttm-2610"
        self.base_env = dict(os.environ)
        self.base_env["TT_METAL_HOME"] = REMOTE_TT_METAL_HOME
        self.base_env["TT_METAL_LOGGER_LEVEL"] = "WARNING"

        self.sched_client = sched_client
        self.handoff = handoff
        self.run_cmd_fn = run_cmd_fn
        self.check_idle_fn = check_idle_fn
        self.stop_service_fn = stop_service_fn
        self.start_service_fn = start_service_fn
        self.detect_service_fn = detect_service_fn
        self.wait_refcnt_fn = wait_refcnt_fn
        self.sleep_fn = sleep_fn
        self.cancel_event = cancel_event
        self.on_stage = on_stage
        self.on_outputs_ready = on_outputs_ready
        self.spawn_prefetch_fn = spawn_prefetch_fn

        self.escape_cg = False
        self.srun_bin: str | None = None
        if run_cmd_fn is None:
            _ensure_extra_deps(self.work)
            self.escape_cg = should_escape_memory_cgroup()
            self.srun_bin = shutil.which("systemd-run") if self.escape_cg else None
            self.exec_cmd: Callable[[str, list[str], dict[str, str], str | None], int] = self._real_run
        else:
            self.exec_cmd = run_cmd_fn

        if lock_fn is None:
            self.lock_fn: Callable[[str], bool] = lambda reason: subprocess.run([REMOTE_H3_STACK, "lock", reason], check=False).returncode == 0
        else:
            self.lock_fn = lock_fn

        if unlock_fn is None:
            self.unlock_fn: Callable[[], None] = lambda: subprocess.run([REMOTE_H3_STACK, "unlock"], check=False) and None
        else:
            self.unlock_fn = unlock_fn

        self.gc_inter = bool(self.spec["gc_intermediates"])
        self.win_size = int(self.spec["window_size"])
        self.max_dec_bytes = (
            int(float(self.spec["max_remote_gib"]) * DECODE_OUT_CAP_FRACTION * GIB_BYTES)
            if (self.gc_inter and float(self.spec["max_remote_gib"]) > 0.0)
            else 0
        )
        self.windowed_prep = bool(self.gc_inter and self.win_size > 0 and len(self.jobs) > self.win_size)
        self.prior_service_unit = INFERENCE_SERVICES[0]
        self.phase_timings: dict[str, float] = {}
        self.pause_requested = threading.Event()
        self.post_decode = threading.Event()
        self.watcher_stop = threading.Event()
        self.progress_lock = threading.Lock()
        self.progress_text = _checkpoint_summary(self.work, self.jobs)
        self.pause_count = 0
        self.cards_locked = False
        self.cards_handed_to_inf = False
        self.jit_dp_dir: Path | None = None
        self.watcher_thr: threading.Thread | None = None
        self.restore_thr: threading.Thread | None = None
        self.active_prefetch: Any = None
        self.final_state = "failed"
        self.final_err: str | None = None

    def _touch_stop_files(self) -> None:
        self.stop_file.write_text("pause\n", encoding="utf-8")
        for c in range(MAX_CARDS):
            (self.work / f"STOP_c{c}").write_text("pause\n", encoding="utf-8")

    def _clear_stop_files(self) -> None:
        self.stop_file.unlink(missing_ok=True)
        for c in range(MAX_CARDS):
            (self.work / f"STOP_c{c}").unlink(missing_ok=True)

    def _check_cancelled(self, ctx: str) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise SeedVR2CancelledError(f"SeedVR2 job cancelled ({ctx})")

    def _real_run(self, tag: str, argv: list[str], env: dict[str, str], cwd: str | None = None) -> int:
        self._check_cancelled(f"before {tag}")
        eff_argv = wrap_worker_argv(argv, tag, escape_cgroup=self.escape_cg, systemd_run_bin=self.srun_bin)
        proc = subprocess.Popen(eff_argv, env=env, cwd=cwd)
        try:
            while True:
                rc = proc.poll()
                if rc is not None:
                    return int(rc)
                if self.cancel_event is not None and self.cancel_event.is_set():
                    self._touch_stop_files()
                    grace_end = time.monotonic() + TERM_GRACE_S
                    while proc.poll() is None and time.monotonic() < grace_end:
                        self.sleep_fn(SUBPROC_POLL_S)
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=PAUSE_POLL_S)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                    raise SeedVR2CancelledError(f"SeedVR2 job cancelled during {tag}")
                self.sleep_fn(SUBPROC_POLL_S)
        except BaseException:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=PAUSE_POLL_S)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    proc.wait()
                except BaseException:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    proc.wait()
                    raise
            raise

    def _decode_mp4_to_raw(self, jb: dict[str, Any], raw_p: Path, exp_raw_bytes: int) -> None:
        jid = jb["job_id"]
        mp4_p = self.work / jb["mp4_name"]
        _reject_symlink(mp4_p, f"mp4[{jid}]")
        tmp_raw = raw_p.with_name(f".{raw_p.name}.tmp_{os.getpid()}_{jid}")
        _reject_symlink(tmp_raw, f"tmp_raw[{jid}]")
        frame_bytes = int(jb["src_w"]) * int(jb["src_h"]) * RGB_CHANNELS
        orig_f = int(jb.get("orig_frames") or jb["frames"])
        try:
            dec_argv = [
                "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
                "-i", str(mp4_p),
                *(["-frames:v", str(orig_f)] if orig_f < int(jb["frames"]) else []),
                "-f", "rawvideo", "-pix_fmt", "rgb24", str(tmp_raw),
            ]
            dec_rc = self.exec_cmd(f"decode-mp4:{jid}", dec_argv, self.base_env, None)
            if dec_rc != 0 or not tmp_raw.is_file():
                raise SeedVR2JobError(f"mp4 decode failed on {jid} (rc={dec_rc})")
            got_b = tmp_raw.stat().st_size
            if got_b < frame_bytes or (got_b % frame_bytes) != 0:
                raise SeedVR2JobError(f"mp4 decode truncated/misaligned on {jid} ({got_b} B)")
            if got_b > exp_raw_bytes:
                with open(tmp_raw, "r+b") as fh:
                    fh.truncate(exp_raw_bytes)
            elif got_b < exp_raw_bytes:
                pad_cnt = (exp_raw_bytes - got_b) // frame_bytes
                with open(tmp_raw, "r+b") as fh:
                    fh.seek(-frame_bytes, os.SEEK_END)
                    last_fr = fh.read(frame_bytes)
                    fh.seek(0, os.SEEK_END)
                    for _ in range(pad_cnt):
                        fh.write(last_fr)
            if tmp_raw.stat().st_size != exp_raw_bytes:
                raise SeedVR2JobError(f"mp4 decode size mismatch on {jid}")
            os.replace(tmp_raw, raw_p)
        except BaseException:
            tmp_raw.unlink(missing_ok=True)
            raise

    def _prep_one(self, jb: dict[str, Any]) -> None:
        self._check_cancelled("prep")
        jid = jb["job_id"]
        if is_stage_satisfied(self.work, "prep", jb):
            return
        prep_out = self.work / f"prep_{jid}.pt"
        raw_p = self.work / jb["raw_name"]
        _reject_symlink(raw_p, f"raw[{jid}]")
        exp_raw_bytes = int(jb["frames"]) * int(jb["src_w"]) * int(jb["src_h"]) * RGB_CHANNELS
        raw_valid = raw_p.is_file() and raw_p.stat().st_size == exp_raw_bytes
        if jb.get("mp4_name") and not raw_valid:
            self._decode_mp4_to_raw(jb, raw_p, exp_raw_bytes)
        env_p = dict(
            self.base_env,
            PYTHONPATH=self.py_clip,
            OMP_NUM_THREADS=str(PREP_OMP_THREADS),
            MKL_NUM_THREADS=str(PREP_OMP_THREADS),
            OPENBLAS_NUM_THREADS=str(PREP_OMP_THREADS),
        )
        argv_p = [
            REMOTE_TTNN_PY, f"{REMOTE_SEEDVR_DIR}/e2ekit/e2e_clip.py", "prep",
            "--raw", str(raw_p), "--out", str(prep_out),
            "--src-w", str(jb["src_w"]), "--src-h", str(jb["src_h"]),
            "--frames", str(jb["frames"]), "--res-w", str(jb["res_w"]), "--res-h", str(jb["res_h"]),
            "--expect-size", f"{jb['res_w']}x{jb['res_h']}",
        ]
        rc = self.exec_cmd(f"prep:{jid}", argv_p, env_p, None)
        if rc != 0:
            raise SeedVR2JobError(f"prep failed on {jid} (rc={rc})")
        write_stage_done(self.work, "prep", jid, artifact=prep_out)
        if self.gc_inter:
            _unlink_regular(raw_p)
            if jb.get("mp4_name"):
                _unlink_regular(self.work / jb["mp4_name"])

    def _prep_slice(self, slice_jobs: Sequence[dict[str, Any]], workers: int = PREP_WORKERS) -> None:
        todo_s = [jb for jb in slice_jobs if not is_stage_satisfied(self.work, "prep", jb)]
        if not todo_s:
            return
        if len(todo_s) > 1 and self.run_cmd_fn is None:
            with ThreadPoolExecutor(max_workers=min(workers, len(todo_s))) as p_pool:
                list(p_pool.map(self._prep_one, todo_s))
        else:
            for jb in todo_s:
                self._prep_one(jb)

    def _resolve_nvme_vae_ckpt(self, wc: Any) -> None:
        if not (self.spec["fast_vae"] and wc.weight_cache_enabled() and Path(self.vae_ckpt).is_file() and not Path(self.vae_ckpt).is_symlink()):
            return
        try:
            _vcdir, vtp, _vsig, vhit = wc.check_safetensors_ckpt_cache_hit(
                self.vae_ckpt,
                cache_root=self.cache_root,
                component=VAE_CACHE_COMPONENT,
                filename=VAE_CACHE_FILENAME,
            )
            if vhit:
                self.batch_vae_ckpt = str(vtp)
                self.batch_vae_fallback = self.vae_ckpt
                print(f"[seedvr2-job] NVMe VAE safetensors cache HIT: {vtp}", flush=True)
            elif self.wc_script.is_file() and not self.wc_script.is_symlink():
                self._check_cancelled("vae-cache")
                t_vc0 = time.perf_counter()
                conv_argv = [
                    REMOTE_TTNN_PY,
                    str(self.wc_script),
                    "--convert-pth",
                    self.vae_ckpt,
                    "--cache-root",
                    str(self.cache_root),
                    "--component",
                    VAE_CACHE_COMPONENT,
                    "--filename",
                    VAE_CACHE_FILENAME,
                ]
                rc_vc = self.exec_cmd("vae-cache:convert", conv_argv, dict(self.base_env, PYTHONPATH=self.py_tp4), None)
                if rc_vc == 0:
                    _vcdir2, vtp2, _vsig2, vhit2 = wc.check_safetensors_ckpt_cache_hit(
                        self.vae_ckpt,
                        cache_root=self.cache_root,
                        component=VAE_CACHE_COMPONENT,
                        filename=VAE_CACHE_FILENAME,
                    )
                    if vhit2:
                        self.batch_vae_ckpt = str(vtp2)
                        self.batch_vae_fallback = self.vae_ckpt
                        self.phase_timings["vae_cache_convert_s"] = round(time.perf_counter() - t_vc0, 2)
                        print(f"[seedvr2-job] NVMe VAE safetensors cached -> {vtp2} in {self.phase_timings['vae_cache_convert_s']:.2f}s", flush=True)
                else:
                    print(f"[seedvr2-job] WARN: NVMe VAE safetensors convert exited {rc_vc}; using ColdStore .pth", flush=True)
        except SeedVR2CancelledError:
            raise
        except Exception as exc_vc:
            print(f"[seedvr2-job] WARN: NVMe VAE cache probe failed ({exc_vc}); using ColdStore .pth", flush=True)

    def _register_scheduler_and_handoff(self) -> None:
        if self.detect_service_fn is not None:
            self.prior_service_unit = self.detect_service_fn()
        elif self.start_service_fn is _default_start_service_and_wait:
            self.prior_service_unit = _detect_active_inference_service()
        else:
            self.prior_service_unit = INFERENCE_SERVICES[0]

        if self.sched_client is None and self.spec["scheduler_url"]:
            try:
                import h3_queue_scheduler as qsched

                tid = (
                    f"seedvr2-{self.spec['api_job_id']}"
                    if self.spec.get("api_job_id")
                    else f"seedvr2-{os.getpid()}-{int(time.time())}-{uuid.uuid4().hex[:TID_HEX_CHARS]}"
                )
                cli = qsched.SchedulerTaskClient(
                    str(self.spec["scheduler_url"]),
                    task_id=tid,
                    name=self.spec["task_name"],
                    tenant=str(self.spec["tenant"]),
                    source="seedvr2",
                    model=str(self.spec["model"]),
                    resumable=bool(self.spec["resumable"]),
                    heartbeat_ttl_s=HEARTBEAT_TTL_S,
                )
                if cli.register(progress="prep complete; acquiring cards"):
                    self.sched_client = cli
                    print(f"[seedvr2-job] registered task {tid} at {self.spec['scheduler_url']}", flush=True)
                else:
                    print("[seedvr2-job] WARN: scheduler unreachable; continuing without cooperative pause", flush=True)
            except Exception as exc:
                print(f"[seedvr2-job] WARN: scheduler client unavailable ({exc}); continuing", flush=True)
        elif self.sched_client is not None:
            self.sched_client.register(progress="prep complete; acquiring cards")

        if self.handoff is None and self.sched_client is not None:
            try:
                import h3_queue_scheduler as qsched_h

                handoff_stack = FLUX3_HANDOFF_STACK if self.prior_service_unit == FLUX3_SERVICE_UNIT else DEFAULT_HANDOFF_STACK
                self.handoff = qsched_h.CardServiceHandoff(stack=handoff_stack)
            except Exception:
                self.handoff = None

    def _set_progress(self, txt: str) -> None:
        with self.progress_lock:
            self.progress_text = txt
        if self.on_stage is not None:
            try:
                self.on_stage(txt)
            except Exception:
                pass

    def _read_progress(self) -> str:
        with self.progress_lock:
            base_p = self.progress_text
        if self.status_file.is_file() and not self.status_file.is_symlink():
            try:
                live = self.status_file.read_text(encoding="utf-8").strip()
                if live:
                    return f"{base_p} | {live}"
            except OSError:
                pass
        return base_p

    def _poll_scheduler_once(self) -> str:
        if self.sched_client is None:
            return "continue"
        hb = self.sched_client.heartbeat(self._read_progress())
        act = str(hb.get("action") or "continue")
        if act == "pause":
            self.pause_requested.set()
            self._touch_stop_files()
        return act

    def _watcher_loop(self) -> None:
        while not self.watcher_stop.wait(HEARTBEAT_INTERVAL_S):
            if self.post_decode.is_set():
                if self.sched_client is not None:
                    try:
                        self.sched_client.heartbeat("finalizing outputs")
                    except Exception:
                        pass
                continue
            if self.cancel_event is not None and self.cancel_event.is_set():
                self._touch_stop_files()
                return
            if not self.pause_requested.is_set() and not self.cards_handed_to_inf:
                self._poll_scheduler_once()

    def _stop_prefetch(self) -> None:
        h = self.active_prefetch
        if h is not None:
            try:
                h.stop()
            except Exception as exc_pf:
                print(f"[seedvr2-job] WARN: prefetch stop failed: {exc_pf}", flush=True)
            finally:
                proc_attr = getattr(h, "_proc", None)
                if proc_attr is None or proc_attr.poll() is not None:
                    self.active_prefetch = None

    def _start_prefetch(self, wc: Any) -> None:
        if self.active_prefetch is not None:
            return
        if self.spawn_prefetch_fn is None and self.run_cmd_fn is not None:
            return
        if not wc.weight_cache_enabled() or not self.cache_root.is_dir() or self.cache_root.is_symlink():
            return
        if not self.wc_script.is_file() or self.wc_script.is_symlink():
            return
        pf_argv = _build_prefetch_argv(
            self.cache_root,
            self.wc_script,
            escape_cgroup=(self.escape_cg if self.spawn_prefetch_fn is None else False),
            systemd_run_bin=(self.srun_bin if self.spawn_prefetch_fn is None else None),
        )
        if pf_argv is None:
            print("[seedvr2-job] skip decode NVMe prefetch (tight cgroup without systemd-run)", flush=True)
            return
        try:
            if self.spawn_prefetch_fn is not None:
                self.active_prefetch = self.spawn_prefetch_fn(pf_argv, dict(self.base_env))
            else:
                proc = subprocess.Popen(
                    pf_argv,
                    env=dict(self.base_env),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.active_prefetch = _PrefetchHandle(proc)
                print(f"[seedvr2-job] started decode-overlapped NVMe prefetch ({self.cache_root})", flush=True)
        except OSError as exc_pf:
            print(f"[seedvr2-job] WARN: could not start decode NVMe prefetch ({exc_pf})", flush=True)

    def _run_service_restore(self) -> None:
        try:
            if self.start_service_fn is _default_start_service_and_wait:
                self.start_service_fn(self.prior_service_unit)
            else:
                self.start_service_fn()
        except Exception as exc_st:
            print(f"[seedvr2-job] WARN: start_service failed during cleanup: {exc_st}", flush=True)

    def _maybe_pause_and_resume(self) -> None:
        self._check_cancelled("stage boundary")
        if self.sched_client is None:
            return
        if not self.pause_requested.is_set():
            self._poll_scheduler_once()
        if not self.pause_requested.is_set():
            return
        self._stop_prefetch()
        self.wait_refcnt_fn()
        ckpt_txt = f"paused ({_checkpoint_summary(self.work, self.jobs)})"
        print(f"[seedvr2-job] cooperative pause requested -> handing cards to inference ({ckpt_txt})", flush=True)
        self._set_progress(ckpt_txt)
        if self.handoff is not None:
            if not self.handoff.on_pause_hand_to_inference():
                self.start_service_fn(self.prior_service_unit) if self.start_service_fn is _default_start_service_and_wait else self.start_service_fn()
        else:
            self.start_service_fn(self.prior_service_unit) if self.start_service_fn is _default_start_service_and_wait else self.start_service_fn()
        self.cards_handed_to_inf = True
        self.pause_count += 1
        self.sched_client.set_state("paused", progress=ckpt_txt)
        while True:
            self._check_cancelled("paused")
            self.sleep_fn(PAUSE_POLL_S)
            self._check_cancelled("paused")
            hb = self.sched_client.heartbeat(ckpt_txt)
            act = str(hb.get("action") or "wait")
            if act == "resume":
                break
        print("[seedvr2-job] scheduler signalled resume -> reclaiming cards", flush=True)
        self._set_progress("resuming (reclaiming cards)")
        self.cards_handed_to_inf = False
        if self.handoff is not None:
            if not self.handoff.on_resume_reclaim_cards():
                raise SeedVR2JobError("CardServiceHandoff.on_resume_reclaim_cards failed")
        else:
            self.stop_service_fn()
            if not self.wait_refcnt_fn():
                raise SeedVR2JobError("Tenstorrent device refcnt did not reach 0 on resume")
        self._clear_stop_files()
        self.pause_requested.clear()
        self.sched_client.set_state("running", progress=f"resumed ({_checkpoint_summary(self.work, self.jobs)})")

    def _make_card_env(self, card_id: int, omp: int, pythonpath: str) -> tuple[dict[str, str], str | None]:
        env_w = dict(self.base_env, PYTHONPATH=pythonpath, TT_VISIBLE_DEVICES=str(card_id))
        env_w["OMP_NUM_THREADS"] = str(omp)
        env_w["MKL_NUM_THREADS"] = str(omp)
        env_w["OPENBLAS_NUM_THREADS"] = str(omp)
        cwd_w: str | None = None
        if self.jit_dp_dir is not None:
            w_home = self.jit_dp_dir / f"c{card_id}"
            w_home.mkdir(parents=True, exist_ok=True)
            env_w["HOME"] = str(w_home)
            cwd_w = str(w_home)
        return env_w, cwd_w

    def _run_vae_single_worker(self, phase: str, w_idx: int, jb: dict[str, Any], n_par: int, omp: int) -> int:
        jid = jb["job_id"]
        card_id = w_idx % n_par
        env_w, cwd_w = self._make_card_env(card_id, omp, self.py_clip)
        sf_w = str(self.work / f"STOP_c{card_id}") if n_par > 1 else str(self.stop_file)
        fast_vae_script = self.work / "h3_seedvr2_vae_fast.py"
        vae_entry = (
            str(fast_vae_script)
            if (self.spec["fast_vae"] and fast_vae_script.is_file() and not fast_vae_script.is_symlink())
            else f"{REMOTE_SEEDVR_DIR}/e2ekit/e2e_clip.py"
        )
        if phase == "encode":
            out_p = self.work / f"lat_in_{jid}.pt"
            argv_w = [
                REMOTE_TTNN_PY, vae_entry, "encode",
                "--input", str(self.work / f"prep_{jid}.pt"), "--out", str(out_p),
                "--src-w", str(jb["src_w"]), "--src-h", str(jb["src_h"]),
                "--frames", str(jb["frames"]), "--res-w", str(jb["res_w"]), "--res-h", str(jb["res_h"]),
                "--ckpt", self.vae_ckpt, "--cards", "1", "--math-fidelity", "HiFi2",
                "--chunk", str(VAE_ENC_CHUNK), "--stop-file", sf_w,
            ]
            exp_b = None
        else:
            out_p = self.work / jb["out_name"]
            argv_w = [
                REMOTE_TTNN_PY, vae_entry, "decode",
                "--input", str(self.work / f"lat_out_{jid}.pt"), "--out", str(out_p),
                "--src-w", str(jb["src_w"]), "--src-h", str(jb["src_h"]),
                "--frames", str(jb["frames"]), "--res-w", str(jb["res_w"]), "--res-h", str(jb["res_h"]),
                "--ckpt", self.vae_ckpt, "--cards", "1", "--math-fidelity", "HiFi2",
                "--chunk", str(VAE_DEC_CHUNK), "--first-extra", str(VAE_DEC_FIRST_EXTRA),
                "--stop-file", sf_w,
            ]
            exp_b = jb["frames"] * jb["res_w"] * jb["res_h"] * RGB_CHANNELS
        rc = self.exec_cmd(f"{phase}:{jid}", argv_w, env_w, cwd_w)
        meta_p = out_p.with_suffix(".json")
        sidecar_complete = True
        if meta_p.is_file() and not meta_p.is_symlink():
            try:
                meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
                if isinstance(meta_obj, dict) and meta_obj.get("complete") is False:
                    sidecar_complete = False
            except (OSError, ValueError):
                sidecar_complete = False
        if (
            rc == 0
            and sidecar_complete
            and not self.pause_requested.is_set()
            and out_p.is_file()
            and (exp_b is None or out_p.stat().st_size == exp_b)
        ):
            write_stage_done(self.work, phase, jid, artifact=out_p)
            if self.gc_inter:
                _unlink_regular(self.work / (f"prep_{jid}.pt" if phase == "encode" else f"lat_out_{jid}.pt"))
            if phase == "decode":
                print(f"{CLIP_READY_PREFIX} {jid} {out_p.name}", flush=True)
        elif rc == 0 and not self.pause_requested.is_set():
            return BAD_SPEC_EXIT_CODE
        return rc

    def _run_vae_batch_worker(
        self,
        phase: str,
        card_id: int,
        card_jobs: list[dict[str, Any]],
        n_par: int,
        omp: int,
        fast_vae_script: Path,
    ) -> int:
        env_w, cwd_w = self._make_card_env(card_id, omp, self.py_clip)
        sf_w = str(self.work / f"STOP_c{card_id}") if n_par > 1 else str(self.stop_file)
        man_rows = [
            {
                "job_id": jb["job_id"],
                "input": str(self.work / (f"prep_{jb['job_id']}.pt" if phase == "encode" else f"lat_out_{jb['job_id']}.pt")),
                "out": str(self.work / (f"lat_in_{jb['job_id']}.pt" if phase == "encode" else jb["out_name"])),
                "src_w": jb["src_w"], "src_h": jb["src_h"],
                "frames": jb["frames"], "res_w": jb["res_w"], "res_h": jb["res_h"],
            }
            for jb in card_jobs
        ]
        man_p = self.work / f"vae_{phase}_c{card_id}.json"
        _reject_symlink(man_p, f"vae_{phase}_manifest")
        _core_io.write_json_atomic(man_p, man_rows, indent=2, fsync=True)
        subcmd = "encode-batch" if phase == "encode" else "decode-batch"
        argv_w = [
            REMOTE_TTNN_PY, str(fast_vae_script), subcmd,
            "--batch-manifest", str(man_p),
            "--ckpt", self.batch_vae_ckpt,
            *(["--fallback-ckpt", self.batch_vae_fallback] if self.batch_vae_fallback else []),
            "--math-fidelity", "HiFi2",
            "--chunk", str(VAE_ENC_CHUNK if phase == "encode" else VAE_DEC_CHUNK),
            *(["--first-extra", str(VAE_DEC_FIRST_EXTRA)] if phase == "decode" else []),
            *(["--seed", str(self.spec["seed"])] if phase == "encode" else []),
            "--stop-file", sf_w,
            "--done-dir", str(self.work),
            *(["--gc-inputs"] if self.gc_inter else []),
            *(["--max-out-bytes", str(self.max_dec_bytes)] if (phase == "decode" and self.max_dec_bytes > 0) else []),
        ]
        return self.exec_cmd(f"{subcmd}:c{card_id}", argv_w, env_w, cwd_w)

    def _run_vae_phase(self, phase: str, wc: Any) -> None:
        try:
            while True:
                self._check_cancelled(phase)
                todo = [jb for jb in self.jobs if not is_stage_satisfied(self.work, phase, jb)]
                if not todo:
                    return
                if phase == "encode" and self.windowed_prep:
                    cur_batch = todo[:self.win_size]
                    self._prep_slice(cur_batch, workers=WINDOW_PREP_WORKERS)
                else:
                    cur_batch = todo
                self._maybe_pause_and_resume()
                self._set_progress(f"{phase} ({len(self.jobs) - len(todo)}/{len(self.jobs)} done)")
                if phase == "decode":
                    self._start_prefetch(wc)
                n_par = min(self.spec["cards"], len(cur_batch))
                omp = min(VAE_MAX_OMP_THREADS, max(1, HOST_CPU_BUDGET // n_par))
                fast_vae_script = self.work / "h3_seedvr2_vae_fast.py"
                use_persistent_batch = (
                    self.spec["fast_vae"]
                    and fast_vae_script.is_file()
                    and not fast_vae_script.is_symlink()
                    and len(cur_batch) >= self.spec["cards"]
                    and (len(cur_batch) > 1 or self.spec["cards"] == 1)
                )
                if use_persistent_batch:
                    buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_par)]
                    for idx_t, jb_t in enumerate(cur_batch):
                        buckets[idx_t % n_par].append(jb_t)
                    if n_par == 1:
                        rcs = [self._run_vae_batch_worker(phase, 0, buckets[0], n_par, omp, fast_vae_script)]
                    else:
                        with ThreadPoolExecutor(max_workers=n_par) as pool:
                            rcs = list(pool.map(
                                lambda pair: self._run_vae_batch_worker(phase, pair[0], pair[1], n_par, omp, fast_vae_script),
                                enumerate(buckets),
                            ))
                    self.wait_refcnt_fn()
                    if any(r == STOP_EXIT_CODE for r in rcs) or self.pause_requested.is_set():
                        self._maybe_pause_and_resume()
                        continue
                    if any(r != 0 for r in rcs):
                        raise SeedVR2JobError(f"persistent VAE {phase}-batch failed (rcs={rcs})")
                    missing = [jb["job_id"] for jb in cur_batch if not is_stage_satisfied(self.work, phase, jb)]
                    if missing:
                        raise SeedVR2JobError(f"persistent VAE {phase}-batch exited 0 without completing {missing}")
                    continue

                wave = cur_batch[:n_par]
                if n_par == 1:
                    rcs = [self._run_vae_single_worker(phase, 0, wave[0], n_par, omp)]
                else:
                    with ThreadPoolExecutor(max_workers=n_par) as pool:
                        rcs = list(pool.map(
                            lambda pair: self._run_vae_single_worker(phase, pair[0], pair[1], n_par, omp),
                            enumerate(wave),
                        ))
                self.wait_refcnt_fn()
                if self.pause_requested.is_set():
                    self._maybe_pause_and_resume()
                    continue
                if any(r != 0 for r in rcs):
                    raise SeedVR2JobError(f"VAE {phase} failed (rcs={rcs})")
        finally:
            if phase == "decode":
                self._stop_prefetch()

    def _run_dit_tp4_wave(self, todo: list[dict[str, Any]]) -> None:
        manifest_rows = [
            {"job_id": jb["job_id"], "input": str(self.work / f"lat_in_{jb['job_id']}.pt"), "out": str(self.work / f"lat_out_{jb['job_id']}.pt"), "seed": self.spec["seed"]}
            for jb in todo
        ]
        man_p = self.work / "tp4_batch.json"
        _reject_symlink(man_p, "tp4_batch_manifest")
        _core_io.write_json_atomic(man_p, manifest_rows, indent=2, fsync=True)
        env_d = dict(self.base_env, PYTHONPATH=self.py_tp4, TT_VISIBLE_DEVICES="0,1,2,3")
        argv_d = [
            REMOTE_TTNN_PY, str(self.work / "h3_seedvr2_tp4.py"),
            "--ckpt", self.ckpt_path, "--pos-emb", self.pos_emb_path,
            "--extra-path", str(self.work / "extra_deps"),
            "--batch-manifest", str(man_p),
            "--weight-dtype", self.spec["weight_dtype"],
            "--cache-dir", str(self.cache_root),
            "--seed", str(self.spec["seed"]),
            "--stop-file", str(self.stop_file),
            "--status-file", str(self.status_file),
            "--done-dir", str(self.work),
            *(["--gc-inputs"] if self.gc_inter else []),
        ]
        if not self.spec["oncard_gather"]:
            argv_d.append("--no-oncard-gather")
        if not self.spec["minimal_matmul"]:
            argv_d.append("--no-minimal-matmul")
        t_dc0 = time.perf_counter()
        rc = self.exec_cmd("dit:tp4", argv_d, env_d, None)
        t_dc1 = time.perf_counter()
        self.wait_refcnt_fn()
        t_dc2 = time.perf_counter()
        self.phase_timings["dit_cmd_s"] = round(t_dc1 - t_dc0, 2)
        self.phase_timings["dit_refcnt_s"] = round(t_dc2 - t_dc1, 2)
        self.status_file.unlink(missing_ok=True)
        if rc == STOP_EXIT_CODE or self.pause_requested.is_set():
            self._maybe_pause_and_resume()
            return
        if rc != 0:
            raise SeedVR2JobError(f"TP4 resident DiT failed (rc={rc})")
        for jb in todo:
            lo = self.work / f"lat_out_{jb['job_id']}.pt"
            if lo.is_file() and not is_stage_done(self.work, "dit", jb["job_id"], artifact=lo):
                write_stage_done(self.work, "dit", jb["job_id"], artifact=lo)

    def _run_dit_dp_worker(self, w_idx: int, jb: dict[str, Any], n_par: int, omp: int) -> int:
        jid = jb["job_id"]
        card_id = w_idx % n_par
        env_w, cwd_w = self._make_card_env(card_id, omp, self.py_clip)
        out_p = self.work / f"lat_out_{jid}.pt"
        sf_w = str(self.work / f"STOP_c{card_id}") if n_par > 1 else str(self.stop_file)
        argv_w = [
            REMOTE_TTNN_PY, f"{REMOTE_SEEDVR_DIR}/s7b/tools/e2e_dit.py",
            "--variant", self.variant, "--repo", f"{REMOTE_SEEDVR_DIR}/SeedVR",
            "--shim", f"{REMOTE_SEEDVR_DIR}/s7b/shim", "--tools", f"{REMOTE_SEEDVR_DIR}/s7b/tools",
            "--models", f"{REMOTE_SEEDVR_DIR}/s7b/models",
            "--ckpt", self.ckpt_path, "--pos-emb", self.pos_emb_path,
            "--input", str(self.work / f"lat_in_{jid}.pt"), "--out", str(out_p),
            "--tp", str(self.spec["tp"]), "--seed", str(self.spec["seed"]),
            "--ack-host-gather", "--mesh-hoist", "1",
            "--extra-path", str(self.work / "extra_deps"), "--stop-file", sf_w,
        ]
        if self.spec["fast_host"]:
            argv_w.extend(["--host-dtype", "bf16", "--bucket-gather", "direct"])
        rc_w = self.exec_cmd(f"dit:{jid}", argv_w, env_w, cwd_w)
        if rc_w == 0 and out_p.is_file():
            write_stage_done(self.work, "dit", jid, artifact=out_p)
        return rc_w

    def _run_dit_phase(self) -> None:
        while True:
            self._check_cancelled("dit")
            todo = [jb for jb in self.jobs if not is_stage_satisfied(self.work, "dit", jb)]
            if not todo:
                return
            self._maybe_pause_and_resume()
            self._set_progress(f"dit ({len(self.jobs) - len(todo)}/{len(self.jobs)} done)")
            self.status_file.unlink(missing_ok=True)
            if self.mode == "tp4-resident":
                self._run_dit_tp4_wave(todo)
                continue
            n_par = min(self.spec["cards"], len(todo))
            wave = todo[:n_par]
            omp = max(1, HOST_CPU_BUDGET // n_par)
            if n_par == 1:
                rcs = [self._run_dit_dp_worker(0, wave[0], n_par, omp)]
            else:
                with ThreadPoolExecutor(max_workers=n_par) as pool:
                    rcs = list(pool.map(
                        lambda pair: self._run_dit_dp_worker(pair[0], pair[1], n_par, omp),
                        enumerate(wave),
                    ))
            self.wait_refcnt_fn()
            if self.pause_requested.is_set():
                self._maybe_pause_and_resume()
                continue
            if any(r != 0 for r in rcs):
                raise SeedVR2JobError(f"DP DiT failed (rcs={rcs})")

    def _cleanup_after_run(self) -> None:
        self._stop_prefetch()
        if self.cards_locked:
            if not self.cards_handed_to_inf:
                if self.restore_thr is not None:
                    self.restore_thr.join()
                else:
                    try:
                        self.wait_refcnt_fn()
                    except Exception as exc_rc:
                        print(f"[seedvr2-job] WARN: wait_refcnt failed during cleanup: {exc_rc}", flush=True)
                    self._run_service_restore()
            try:
                self.unlock_fn()
            except Exception as exc_ul:
                print(f"[seedvr2-job] WARN: unlock failed during cleanup: {exc_ul}", flush=True)
        self.watcher_stop.set()
        if self.watcher_thr is not None:
            self.watcher_thr.join(timeout=WATCHER_JOIN_TIMEOUT_S)
        if self.sched_client is not None:
            sv_stages: dict[str, float] | None = None
            dit_sv = float(self.phase_timings.get("dit_s") or 0.0)
            vae_sv = float(self.phase_timings.get("encode_s") or 0.0) + float(self.phase_timings.get("decode_s") or 0.0)
            if dit_sv > 0.0 or vae_sv > 0.0:
                sv_stages = {"dit_s": round(dit_sv, 1), "vae_s": round(vae_sv, 1)}
            prog_fin = _checkpoint_summary(self.work, self.jobs)
            if self.final_err:
                prog_fin = f"{self.final_err} ({prog_fin})"
            try:
                self.sched_client.set_state(self.final_state, progress=prog_fin, error=self.final_err, stages=sv_stages)
            except TypeError:
                try:
                    self.sched_client.set_state(self.final_state, progress=prog_fin)
                except Exception:
                    pass
            except Exception as exc_sc:
                print(f"[seedvr2-job] WARN: scheduler set_state failed during cleanup: {exc_sc}", flush=True)

    def run(self) -> dict[str, Any]:
        import h3_weight_cache as wc

        prep_todo_all = [jb for jb in self.jobs if not is_stage_satisfied(self.work, "prep", jb)]
        prep_todo = prep_todo_all[:self.win_size] if self.windowed_prep else prep_todo_all

        t_job_start = time.perf_counter()
        t_prep0 = time.perf_counter()
        self._prep_slice(prep_todo, workers=PREP_WORKERS)
        self.phase_timings["prep_s"] = round(time.perf_counter() - t_prep0, 2)

        self._resolve_nvme_vae_ckpt(wc)

        if not self.check_idle_fn():
            raise SeedVR2JobError("host inference stack is busy (:8188/:8197/:8199); refusing to interrupt active generation")

        self._register_scheduler_and_handoff()

        try:
            if not self.lock_fn(f"h3-upscale-{self.backend}-{self.mode}"):
                raise SeedVR2JobError("failed to acquire h3-stack lock")
            self.cards_locked = True
            self.stop_service_fn()
            if not self.wait_refcnt_fn():
                raise SeedVR2JobError("Tenstorrent device refcnt did not reach 0 after stopping inference service; refusing card collision")
            self._clear_stop_files()

            if self.sched_client is not None and (self.run_cmd_fn is None or self.on_outputs_ready is not None):
                self.watcher_thr = threading.Thread(target=self._watcher_loop, daemon=True)
                self.watcher_thr.start()

            eff_cards = min(self.spec["cards"], len(self.jobs))
            t_jit0 = time.perf_counter()
            if self.run_cmd_fn is None and eff_cards >= 1:
                self.jit_dp_dir = _prepare_cow_jit_homes(self.base_home, self.work.name, eff_cards)
            self.phase_timings["jit_s"] = round(time.perf_counter() - t_jit0, 2)

            t_e0 = time.perf_counter()
            self._run_vae_phase("encode", wc)
            self.phase_timings["encode_s"] = round(time.perf_counter() - t_e0, 2)
            t_d0 = time.perf_counter()
            self._run_dit_phase()
            self.phase_timings["dit_s"] = round(time.perf_counter() - t_d0, 2)
            t_dec0 = time.perf_counter()
            self._run_vae_phase("decode", wc)
            self.phase_timings["decode_s"] = round(time.perf_counter() - t_dec0, 2)
            self.phase_timings["total_card_s"] = round(time.perf_counter() - t_job_start, 2)
            print("SEEDVR2_OUTPUTS_READY", flush=True)
            if self.on_outputs_ready is not None:
                self.post_decode.set()
                if self.cards_locked and not self.cards_handed_to_inf:
                    try:
                        self.wait_refcnt_fn()
                    except Exception as exc_rc:
                        print(f"[seedvr2-job] WARN: wait_refcnt failed before overlap restore: {exc_rc}", flush=True)
                    self.restore_thr = threading.Thread(target=self._run_service_restore, name="sv2-restore", daemon=False)
                    self.restore_thr.start()
                self.on_outputs_ready()
            self.final_state = "done"
            return {
                "ok": True,
                "mode": self.mode,
                "backend": self.backend,
                "clips": len(self.jobs),
                "pause_count": self.pause_count,
                "checkpoint": _checkpoint_summary(self.work, self.jobs),
                "phase_timings": self.phase_timings,
            }
        except Exception as exc:
            self.final_err = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._cleanup_after_run()


def run_seedvr2_job(
    raw_spec: dict[str, Any],
    *,
    sched_client: Any = None,
    handoff: Any = None,
    run_cmd_fn: Callable[[str, list[str], dict[str, str], str | None], int] | None = None,
    check_idle_fn: Callable[[], bool] = _default_check_idle,
    lock_fn: Callable[[str], bool] | None = None,
    unlock_fn: Callable[[], None] | None = None,
    stop_service_fn: Callable[[], bool] = _default_stop_service,
    start_service_fn: Callable[[], bool] = _default_start_service_and_wait,
    detect_service_fn: Callable[[], str] | None = None,
    wait_refcnt_fn: Callable[[], bool] = _default_wait_refcnt_zero,
    sleep_fn: Callable[[float], None] = time.sleep,
    cancel_event: threading.Event | None = None,
    on_stage: Callable[[str], None] | None = None,
    on_outputs_ready: Callable[[], None] | None = None,
    spawn_prefetch_fn: Callable[[list[str], dict[str, str]], Any] | None = None,
) -> dict[str, Any]:
    """Execute prep -> encode -> dit -> decode with scheduler registration, cooperative pause/resume & checkpoints."""
    return _SeedVR2JobRunner(
        raw_spec,
        sched_client=sched_client,
        handoff=handoff,
        run_cmd_fn=run_cmd_fn,
        check_idle_fn=check_idle_fn,
        lock_fn=lock_fn,
        unlock_fn=unlock_fn,
        stop_service_fn=stop_service_fn,
        start_service_fn=start_service_fn,
        detect_service_fn=detect_service_fn,
        wait_refcnt_fn=wait_refcnt_fn,
        sleep_fn=sleep_fn,
        cancel_event=cancel_event,
        on_stage=on_stage,
        on_outputs_ready=on_outputs_ready,
        spawn_prefetch_fn=spawn_prefetch_fn,
    ).run()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cooperative scheduler-registered SeedVR2 card job runner.")
    ap.add_argument("--spec", required=True, help="JSON job spec file")
    a = ap.parse_args(argv)
    spec_p = Path(a.spec)
    try:
        _reject_symlink(spec_p, "job spec")
        if not spec_p.is_file() or spec_p.stat().st_size > SPEC_MAX_BYTES:
            raise SeedVR2JobError(f"invalid or oversized job spec: {spec_p}")
        spec = json.loads(spec_p.read_text(encoding="utf-8"))
        rep = run_seedvr2_job(spec)
    except Exception as exc:
        print(f"h3_seedvr2_job: FAIL: {exc}", file=sys.stderr)
        return BAD_SPEC_EXIT_CODE
    print(json.dumps(rep), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
