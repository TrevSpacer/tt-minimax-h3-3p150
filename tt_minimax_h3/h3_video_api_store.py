#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Async job store, MP4 disk spooling, stack-switch manager, and scheduler coordinator for h3_video_api (stdlib only)."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request
import uuid

_TOOLS_DIR_STR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR_STR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR_STR)
import h3_core_io as _core_io  # noqa: E402
import h3_queue_scheduler as _sched  # noqa: E402
import h3_video_api_client as _vc  # noqa: E402

_API_MOD: Any = None


def _bind_api_module(mod: Any) -> None:
    global _API_MOD
    _API_MOD = mod


def _api_attr(name: str, default: Any = None) -> Any:
    mod = _API_MOD if _API_MOD is not None else sys.modules.get("h3_video_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    if default is not None:
        return default
    raise RuntimeError(f"h3_video_api facade attribute {name!r} is not bound")

JOB_STORE_MAX_RESULT_BYTES = _vc.JOB_STORE_MAX_RESULT_BYTES
execute_generate = _vc.execute_generate
_cancel_comfy_prompt = _vc._cancel_comfy_prompt
ACTIVE_JOBS_STATE_MODE = _vc.ACTIVE_JOBS_STATE_MODE
AUTO_CARD_HEARTBEAT_TTL_S = _vc.AUTO_CARD_HEARTBEAT_TTL_S
AUTO_CARD_TASK_PREFIX = _vc.AUTO_CARD_TASK_PREFIX
BadRequestError = _vc.BadRequestError
COMFY_ERROR_MAX_CHARS = _vc.COMFY_ERROR_MAX_CHARS
DEFAULT_LORA_SCALE = _vc.DEFAULT_LORA_SCALE
DEFAULT_TIER_ESTIMATE_S = _vc.DEFAULT_TIER_ESTIMATE_S
FRIEND_COMFY_QUEUE_TIMEOUT_S = _vc.FRIEND_COMFY_QUEUE_TIMEOUT_S
GatewayConfig = _vc.GatewayConfig
GenerateRequest = _vc.GenerateRequest
HTTP_BAD_GATEWAY = _vc.HTTP_BAD_GATEWAY
HTTP_BAD_REQUEST = _vc.HTTP_BAD_REQUEST
HTTP_CONFLICT = _vc.HTTP_CONFLICT
HTTP_FORBIDDEN = _vc.HTTP_FORBIDDEN
HTTP_GATEWAY_TIMEOUT = _vc.HTTP_GATEWAY_TIMEOUT
HTTP_GONE = _vc.HTTP_GONE
HTTP_INTERNAL_ERROR = _vc.HTTP_INTERNAL_ERROR
HTTP_LOCKED = _vc.HTTP_LOCKED
HTTP_NOT_FOUND = _vc.HTTP_NOT_FOUND
HTTP_OK = _vc.HTTP_OK
HTTP_TOO_MANY_REQUESTS = _vc.HTTP_TOO_MANY_REQUESTS
HTTP_UNPROCESSABLE = _vc.HTTP_UNPROCESSABLE
JOB_ID_HEX_CHARS = _vc.JOB_ID_HEX_CHARS
JOB_REAPER_INTERVAL_S = _vc.JOB_REAPER_INTERVAL_S
JOB_RESULT_TTL_S = _vc.JOB_RESULT_TTL_S
JOB_TTL_S = _vc.JOB_TTL_S
KNOWN_INFERENCE_PROC_NAMES = _vc.KNOWN_INFERENCE_PROC_NAMES
KNOWN_INFERENCE_STACKS = _vc.KNOWN_INFERENCE_STACKS
MAX_STORED_JOBS = _vc.MAX_STORED_JOBS
METRICS_ROUND_DIGITS = _vc.METRICS_ROUND_DIGITS
ORPHAN_TEMP_MIN_AGE_S = _vc.ORPHAN_TEMP_MIN_AGE_S
OWNER_TOKEN_HEADER = _vc.OWNER_TOKEN_HEADER
QualityGateFailedError = _vc.QualityGateFailedError
RESULT_SPOOL_MODE = _vc.RESULT_SPOOL_MODE
RESULT_SPOOL_PREFIX = _vc.RESULT_SPOOL_PREFIX
SAFE_IDEMPOTENCY_KEY_RE = _vc.SAFE_IDEMPOTENCY_KEY_RE
SAFE_JOB_ID_RE = _vc.SAFE_JOB_ID_RE
SAFE_PROMPT_ID_RE = _vc.SAFE_PROMPT_ID_RE
SCHEDULER_HOLD_LEASE_S = _vc.SCHEDULER_HOLD_LEASE_S
SCHEDULER_HTTP_TIMEOUT_S = _vc.SCHEDULER_HTTP_TIMEOUT_S
SCHEDULER_WATCHDOG_POLL_S = _vc.SCHEDULER_WATCHDOG_POLL_S
SSE_KEEPALIVE_S = _vc.SSE_KEEPALIVE_S
STACK_HEALTH_PROBE_TIMEOUT_S = _vc.STACK_HEALTH_PROBE_TIMEOUT_S
STACK_READY_POLL_S = _vc.STACK_READY_POLL_S
STACK_TO_IMAGE_BACKEND = _vc.STACK_TO_IMAGE_BACKEND
STACK_VERIFY_MIN_GRACE_S = _vc.STACK_VERIFY_MIN_GRACE_S
TELEMETRY_DEFAULT_LIMIT = _vc.TELEMETRY_DEFAULT_LIMIT
TELEMETRY_MAX_LIMIT = _vc.TELEMETRY_MAX_LIMIT
TEMP_PREFIX = _vc.TEMP_PREFIX
VALID_STACKS = _vc.VALID_STACKS
WORKER_SHUTDOWN_JOIN_S = _vc.WORKER_SHUTDOWN_JOIN_S
_JobCancelledError = _vc._JobCancelledError
_ServiceShuttingDownError = _vc._ServiceShuttingDownError
_stage_request_inputs = _vc._stage_request_inputs



class _StackSwitchManager:
    """Thread-safe coordinator guarding h3image <-> flux3 switches against active renders, locks, and races."""

    def __init__(self, cfg: GatewayConfig, job_store: _AsyncJobStore) -> None:
        self._cfg = cfg
        self._job_store = job_store
        self._lock = threading.Lock()
        self._switching = False
        self._sync_generate_active = 0
        self._submitting_jobs = 0
        self._last_switch_mono: float | None = None
        self._has_external_card_holder_fn: Callable[..., bool] | None = None

    def set_external_card_holder_fn(self, fn: Callable[..., bool]) -> None:
        self._has_external_card_holder_fn = fn

    def _cooldown_remaining_locked(self, now: float) -> float:
        if self._last_switch_mono is None or self._cfg.stack_switch_cooldown_s <= 0.0:
            return 0.0
        rem = float(self._cfg.stack_switch_cooldown_s) - (now - self._last_switch_mono)
        return round(max(0.0, rem), METRICS_ROUND_DIGITS)

    def try_enter_job_submission(self, submit_fn: Callable[[], tuple[str, dict[str, Any]]]) -> tuple[str, dict[str, Any]]:
        with self._lock:
            if self._switching:
                raise _StackSwitchingConflictError("Stack switch in progress; retry shortly")
            self._submitting_jobs += 1
        try:
            return submit_fn()
        finally:
            with self._lock:
                self._submitting_jobs = max(0, self._submitting_jobs - 1)

    def try_enter_sync_generate(self) -> None:
        with self._lock:
            if self._switching:
                raise _StackSwitchingConflictError("Stack switch in progress; retry shortly")
            self._sync_generate_active += 1

    def leave_sync_generate(self) -> None:
        with self._lock:
            self._sync_generate_active = max(0, self._sync_generate_active - 1)

    def is_switching(self) -> bool:
        with self._lock:
            return bool(self._switching)

    def get_stack_status(self, *, check_comfy: bool = True) -> dict[str, Any]:
        active_stack, image_backend, port_8199_busy, _indet = _api_attr("_probe_image_backend_state")(self._cfg.image_backend_url)
        locked, lock_reason = _api_attr("read_stack_lock_state")(self._cfg.stack_lock_file)
        comfy_busy = False
        if check_comfy:
            try:
                q = _api_attr("_http_get_json")(f"{self._cfg.comfy_url.rstrip('/')}/api/queue", STACK_HEALTH_PROBE_TIMEOUT_S)
                comfy_busy = bool((q.get("queue_running") or []) or (q.get("queue_pending") or []))
            except Exception:
                comfy_busy = False
        now = time.monotonic()
        with self._lock:
            switching = bool(self._switching)
            cooldown_rem = self._cooldown_remaining_locked(now)
            video_busy = (
                self._sync_generate_active > 0
                or self._submitting_jobs > 0
                or self._job_store.has_active_jobs()
            )
        return {
            "ok": True,
            "active_stack": active_stack,
            "image_backend": image_backend,
            "locked": locked,
            "lock_reason": lock_reason,
            "switching": switching,
            "cooldown_remaining_s": cooldown_rem,
            "busy": {
                "comfy_main": comfy_busy,
                "video_api": video_busy,
                "port_8199": port_8199_busy,
            },
        }

    def request_switch(
        self,
        target: Any,
        *,
        owner_token: str | None = None,
        caller_prompt_id: Any = None,
    ) -> tuple[int, dict[str, Any]]:
        if not self._cfg.allow_stack_switch:
            return HTTP_FORBIDDEN, {"ok": False, "error": "Stack switching is disabled (--disable-stack-switch)"}
        if not isinstance(target, str) or target.strip() not in VALID_STACKS:
            return HTTP_BAD_REQUEST, {
                "ok": False,
                "error": f"Invalid stack {target!r}; expected one of {sorted(VALID_STACKS)}",
            }
        target_clean = target.strip()

        clean_pid: str | None = None
        if caller_prompt_id is not None:
            if not isinstance(caller_prompt_id, str) or not SAFE_PROMPT_ID_RE.match(caller_prompt_id.strip()):
                return HTTP_BAD_REQUEST, {"ok": False, "error": "Invalid caller_prompt_id format"}
            clean_pid = caller_prompt_id.strip()

        owner_authed = _api_attr("verify_owner_token")(self._cfg.owner_token_file, owner_token)
        self_exempt = False
        locked = False
        t0 = time.monotonic()

        with self._lock:
            if self._switching:
                return HTTP_CONFLICT, {"ok": False, "error": "Stack switch already in progress"}

        # Fast non-blocking no-op check outside the lock when already healthy on target stack
        pre_stack, pre_backend, _pre_busy, _pre_indet = _api_attr("_probe_image_backend_state")(self._cfg.image_backend_url)
        if self._cfg.ready_file.is_file() and pre_stack == target_clean and pre_backend != "down":
            with self._lock:
                if not self._switching:
                    return HTTP_OK, {
                        "ok": True,
                        "switched": False,
                        "active_stack": target_clean,
                        "image_backend": pre_backend,
                        "elapsed_s": 0.0,
                    }

        # Atomic reservation: check in-memory + file guards and claim _switching=True under lock (zero network I/O under lock)
        with self._lock:
            if self._switching:
                return HTTP_CONFLICT, {"ok": False, "error": "Stack switch already in progress"}

            locked, lock_reason = _api_attr("read_stack_lock_state")(self._cfg.stack_lock_file)
            if locked and not owner_authed:
                return HTTP_LOCKED, {
                    "ok": False,
                    "error": f"Stack locked by operator: {lock_reason}",
                    "locked": True,
                    "lock_reason": lock_reason,
                }

            if not owner_authed:
                rem = self._cooldown_remaining_locked(time.monotonic())
                if rem > 0.0:
                    return HTTP_TOO_MANY_REQUESTS, {
                        "ok": False,
                        "error": f"Stack switch cooldown active; retry after {rem:.1f}s",
                        "retry_after_s": rem,
                    }

            if (
                self._sync_generate_active > 0
                or self._submitting_jobs > 0
                or self._job_store.has_active_jobs()
            ):
                return HTTP_CONFLICT, {"ok": False, "error": "Video API (:8197) has active or queued jobs"}

            self._switching = True

        try:
            ext_fn = self._has_external_card_holder_fn
            if ext_fn is not None:
                try:
                    ext_busy = bool(ext_fn(allow_auto_card_lock=bool(owner_authed and locked)))
                except TypeError:
                    ext_busy = bool(ext_fn())
                if ext_busy:
                    return HTTP_CONFLICT, {
                        "ok": False,
                        "error": "Active external AI card task is currently running; pause or wait for it to finish",
                    }
            active_stack, image_backend, port_8199_busy, probe_indet = _api_attr("_probe_image_backend_state")(
                self._cfg.image_backend_url
            )
            if self._cfg.ready_file.is_file() and active_stack == target_clean and image_backend != "down":
                return HTTP_OK, {
                    "ok": True,
                    "switched": False,
                    "active_stack": target_clean,
                    "image_backend": image_backend,
                    "elapsed_s": 0.0,
                }
            if probe_indet:
                return HTTP_CONFLICT, {
                    "ok": False,
                    "error": "Image backend (:8199) health probe timed out or unresponsive; refusing to interrupt",
                }
            if port_8199_busy:
                return HTTP_CONFLICT, {"ok": False, "error": "Image backend (:8199) is currently busy"}

            try:
                q = _api_attr("_http_get_json")(f"{self._cfg.comfy_url.rstrip('/')}/api/queue", STACK_HEALTH_PROBE_TIMEOUT_S)
            except Exception as exc:
                return HTTP_CONFLICT, {
                    "ok": False,
                    "error": f"Cannot verify Main ComfyUI (:8188) queue is idle: {exc}",
                }

            running = q.get("queue_running") or []
            pending = q.get("queue_pending") or []
            if running or pending:
                if owner_authed and clean_pid and len(pending) == 0 and len(running) == 1:
                    item0 = running[0]
                    run_pid = item0[1] if isinstance(item0, (list, tuple)) and len(item0) >= 2 and isinstance(item0[1], str) else ""
                    if run_pid and hmac.compare_digest(run_pid, clean_pid):
                        self_exempt = True
                if not self_exempt:
                    return HTTP_CONFLICT, {
                        "ok": False,
                        "error": (
                            f"Main ComfyUI (:8188) has active/pending renders "
                            f"(running={len(running)}, pending={len(pending)})"
                        ),
                    }

            pass_force = bool(self_exempt or (owner_authed and locked))
            sw_fn = self._cfg.stack_switch_fn
            with self._lock:
                self._last_switch_mono = time.monotonic()
            if sw_fn is not None:
                ok, msg = sw_fn(target_clean, pass_force, float(self._cfg.stack_switch_timeout_s))
            else:
                ok, msg = _api_attr("_run_stack_script_subprocess")(self._cfg, target_clean, pass_force)
            if not ok:
                code = HTTP_GATEWAY_TIMEOUT if "timed out" in msg.lower() else HTTP_BAD_GATEWAY
                return code, {"ok": False, "error": msg}

            deadline = max(t0 + float(self._cfg.stack_switch_timeout_s), time.monotonic() + STACK_VERIFY_MIN_GRACE_S)
            verified = False
            while True:
                cur_stack, cur_backend, _cur_busy, _cur_indet = _api_attr("_probe_image_backend_state")(self._cfg.image_backend_url)
                if self._cfg.ready_file.is_file() and cur_stack == target_clean and cur_backend != "down":
                    verified = True
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(STACK_READY_POLL_S)
            if not verified:
                return HTTP_GATEWAY_TIMEOUT, {
                    "ok": False,
                    "error": f"Timed out waiting for h6.ready and :8199/health to confirm {target_clean}",
                }

            elapsed = round(time.monotonic() - t0, METRICS_ROUND_DIGITS)
            with self._lock:
                self._last_switch_mono = time.monotonic()
            return HTTP_OK, {
                "ok": True,
                "switched": True,
                "active_stack": target_clean,
                "image_backend": STACK_TO_IMAGE_BACKEND[target_clean],
                "elapsed_s": elapsed,
            }
        finally:
            with self._lock:
                self._switching = False


class _StackSwitchingConflictError(RuntimeError):
    """Raised when /jobs or /generate arrives while a stack switch is in progress (HTTP 409)."""


class _IdempotencyConflictError(RuntimeError):
    """Raised when an Idempotency-Key is reused with a different request payload (HTTP 409)."""


def _request_idempotency_digest(req: GenerateRequest) -> str:
    """Compute a stable 128-bit BLAKE2b digest covering all scalar fields and media payloads of req."""
    h = hashlib.blake2b(digest_size=16)
    scalar_meta = {
        "mode": req.mode,
        "stack_mode": req.stack_mode,
        "profile": req.profile,
        "tier": req.tier,
        "width": req.width,
        "height": req.height,
        "length": req.length,
        "seed": req.seed,
        "positive_prompt": req.positive_prompt,
        "negative_prompt": req.negative_prompt,
        "ref_image_size": req.ref_image_size,
        "steps_override": req.steps_override,
        "cfg_video_override": req.cfg_video_override,
        "eta_override": req.eta_override,
        "cfg_audio_override": req.cfg_audio_override,
        "audio_mode": req.audio_mode,
        "normalize_lufs": req.normalize_lufs,
        "quality_gate": req.quality_gate,
        "max_retries": req.max_retries,
        "reject_on_gate_fail": req.reject_on_gate_fail,
        "shift_video_override": req.shift_video_override,
        "soundscape": req.soundscape,
        "music": req.music,
        "batch_id": req.batch_id,
        "atomic_group": req.atomic_group,
        "tile_w": req.tile_w,
        "tile_h": req.tile_h,
        "tile_padding": req.tile_padding,
        "denoise": req.denoise,
        "usdu_steps": req.usdu_steps,
        "usdu_cfg_video": req.usdu_cfg_video,
        "usdu_shift_video": req.usdu_shift_video,
        "seam_fix": req.seam_fix,
        "seedvr2_fusion": req.seedvr2_fusion,
        "seedvr2_bit_depth": req.seedvr2_bit_depth,
        "seedvr2_grain_sigma": req.seedvr2_grain_sigma,
        "resolution_preset": req.resolution_preset,
        "lora_name": req.lora_name,
        "lora_scale": req.lora_scale,
    }
    h.update(json.dumps(scalar_meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    def _feed_blob(tag: bytes, blob: bytes | None) -> None:
        h.update(tag)
        if blob is None:
            h.update(b"N")
        else:
            h.update(f"B{len(blob)}:".encode("ascii"))
            h.update(blob)

    _feed_blob(b"|sv|", req.source_video)
    _feed_blob(b"|ff|", req.first_frame)
    _feed_blob(b"|lf|", req.last_frame)
    for tag, seq in ((b"|ri|", req.ref_images), (b"|rv|", req.ref_videos), (b"|ra|", req.ref_audios)):
        h.update(tag + f"L{len(seq)}".encode("ascii"))
        for item in seq:
            _feed_blob(b":", item)
    return h.hexdigest()
ACTIVE_JOBS_STATE_MAX_BYTES = 65536


def _active_jobs_state_path(cfg: GatewayConfig) -> Path:
    parent = cfg.ready_file.parent
    if parent.is_dir() and not parent.is_symlink():
        try:
            st = parent.lstat()
            if stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid():
                return parent / f".h3_video_api_active_{os.getuid()}_{cfg.port}.json"
        except OSError:
            pass
    return Path(f"/tmp/h3_video_api_active_{os.getuid()}_{cfg.port}.json")


def _persist_active_prompts(state_path: Path, prompt_ids: list[str]) -> None:
    try:
        _core_io.write_json_atomic(
            state_path,
            {"pid": os.getpid(), "prompt_ids": list(prompt_ids)},
            indent=None,
            separators=(",", ":"),
            mode=ACTIVE_JOBS_STATE_MODE,
            prefix=".h3jobs_",
            fsync=False,
        )
    except OSError:
        pass


def reconcile_orphan_prompts_on_startup(cfg: GatewayConfig) -> list[str]:
    """Cancel any ComfyUI prompt_ids left active by a prior crashed gateway process (O_NOFOLLOW + UID check)."""
    state_path = _active_jobs_state_path(cfg)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    my_uid = os.getuid()
    cancelled: list[str] = []
    verified_own_reg = False
    fd = -1
    try:
        fd = os.open(str(state_path), flags)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != my_uid or st.st_size > ACTIVE_JOBS_STATE_MAX_BYTES:
            return []
        verified_own_reg = True
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            data = json.load(fh)
        if isinstance(data, dict):
            for pid in data.get("prompt_ids") or ():
                pid_s = str(pid or "").strip()
                if pid_s and SAFE_PROMPT_ID_RE.match(pid_s):
                    _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(cfg.comfy_url, pid_s)
                    cancelled.append(pid_s)
    except Exception:
        pass
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if verified_own_reg:
            try:
                state_path.unlink()
            except OSError:
                pass
    return cancelled


def _spool_mp4_to_disk(mp4_bytes: bytes, job_id: str) -> Path:
    """Write completed MP4 payload to an owner-only 0o600 temp file so async job results hold 0 MiB RAM."""
    fd, tmp_name = tempfile.mkstemp(prefix=f"{RESULT_SPOOL_PREFIX}{job_id}_", suffix=".mp4")
    try:
        os.fchmod(fd, RESULT_SPOOL_MODE)
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(mp4_bytes)
            fh.flush()
        return Path(tmp_name)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _unlink_spool_path(p: Path | None) -> None:
    if p is None:
        return
    try:
        if p.is_file():
            p.unlink()
    except OSError:
        pass


def _parse_byte_range_header(range_hdr: str | None, total_size: int) -> tuple[int, int] | None | str:
    """Parse RFC 9110 single byte-Range header -> (start, end) inclusive, None if absent, or 'invalid'."""
    if not range_hdr:
        return None
    s = range_hdr.strip()
    if not s.lower().startswith("bytes="):
        return "invalid"
    spec = s[len("bytes=") :].strip()
    if "," in spec or "-" not in spec or total_size <= 0:
        return "invalid"
    lo_s, hi_s = spec.split("-", 1)
    lo_s, hi_s = lo_s.strip(), hi_s.strip()
    try:
        if lo_s == "":
            suffix_len = int(hi_s)
            if suffix_len <= 0:
                return "invalid"
            start = max(0, total_size - suffix_len)
            end = total_size - 1
        else:
            start = int(lo_s)
            end = (total_size - 1) if hi_s == "" else min(total_size - 1, int(hi_s))
    except ValueError:
        return "invalid"
    if start < 0 or start >= total_size or end < start:
        return "invalid"
    return start, end


class _AsyncJobStore:
    """Bounded thread-safe async job registry with 0o600 disk spooling, SSE events, and Idempotency-Key support."""

    def __init__(self, cfg: GatewayConfig) -> None:
        self._cfg = cfg
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jobs: dict[str, dict[str, Any]] = {}
        self._idempotency_map: dict[str, str] = {}
        self._sync_jobs: dict[str, dict[str, Any]] = {}
        self._terminating_jobs: dict[str, dict[str, Any]] = {}
        self._seedvr2_caller_pids: dict[str, str] = {}
        self._is_stack_switching_fn: Callable[[], bool] = lambda: False
        self._has_external_card_holder_fn: Callable[[], bool] = lambda: False
        self._workers: set[threading.Thread] = set()
        self._state_path = _active_jobs_state_path(cfg)
        self._reaper_stop = threading.Event()
        self._jobs_submitted = 0
        self._jobs_completed = 0
        self._jobs_cancelled = 0
        self._errors_total = 0
        self._completed_wall_sum = 0.0
        self._completed_wall_n = 0
        self._reaper_th = threading.Thread(target=self._reaper_loop, name="h3-job-reaper", daemon=True)
        self._reaper_th.start()

    @staticmethod
    def _clear_result_locked(rec: dict[str, Any]) -> None:
        sp = rec.get("mp4_path")
        rec["mp4_path"] = None
        rec["mp4_size"] = 0
        rec["mp4_bytes"] = None
        if isinstance(sp, Path):
            _unlink_spool_path(sp)

    @staticmethod
    def _result_size_locked(rec: dict[str, Any]) -> int:
        if rec.get("mp4_path") is not None:
            return int(rec.get("mp4_size") or 0)
        buf = rec.get("mp4_bytes")
        return len(buf) if buf is not None else 0

    def _notify_locked(self, rec: dict[str, Any] | None = None) -> None:
        if rec is not None:
            rec["version"] = int(rec.get("version", 0)) + 1
        self._cond.notify_all()

    def is_shutting_down(self) -> bool:
        return self._reaper_stop.is_set()

    def _reaper_loop(self) -> None:
        while not self._reaper_stop.wait(JOB_REAPER_INTERVAL_S):
            try:
                with self._lock:
                    self._prune_locked(time.monotonic())
                    active_prefixes = [
                        f"{TEMP_PREFIX}{jid}_"
                        for jid, rec in self._jobs.items()
                        if rec["status"] in ("queued", "running", "cancelling")
                    ] + [f"{TEMP_PREFIX}{jid}_" for jid in self._terminating_jobs]
                    spool_prefixes = [
                        f"{RESULT_SPOOL_PREFIX}{jid}_"
                        for jid, rec in self._jobs.items()
                        if rec.get("mp4_path") is not None
                        or rec["status"] in ("queued", "running", "cancelling")
                    ] + [f"{RESULT_SPOOL_PREFIX}{jid}_" for jid in self._terminating_jobs]
                    has_sync = bool(self._sync_jobs)
                if not has_sync:
                    _api_attr("sweep_orphan_api_temps")(
                        self._cfg.comfy_input_dir,
                        min_age_s=ORPHAN_TEMP_MIN_AGE_S,
                        comfy_output_dir=self._cfg.comfy_output_dir,
                        skip_prefixes=active_prefixes + spool_prefixes,
                        include_spool_dir=True,
                    )
            except Exception:
                pass

    def _sync_state_file_locked(self) -> None:
        pids: list[str] = []
        for r in self._jobs.values():
            if r["status"] in ("queued", "running", "cancelling") and r.get("prompt_id"):
                pids.append(str(r["prompt_id"]))
        for r in self._terminating_jobs.values():
            if r.get("prompt_id"):
                pids.append(str(r["prompt_id"]))
        for r in self._sync_jobs.values():
            if r.get("prompt_id"):
                pids.append(str(r["prompt_id"]))
        _persist_active_prompts(self._state_path, pids)

    def register_sync_job(self) -> tuple[str, threading.Event, Callable[[str], None]]:
        sid = f"sync_{uuid.uuid4().hex[:JOB_ID_HEX_CHARS]}"
        ev = threading.Event()
        with self._lock:
            self._sync_jobs[sid] = {"cancel_event": ev, "prompt_id": None}

        def _on_pid(pid: str) -> None:
            with self._lock:
                rec = self._sync_jobs.get(sid)
                if rec is not None:
                    rec["prompt_id"] = pid
                    self._sync_state_file_locked()

        return sid, ev, _on_pid

    def cancel_sync_job(self, sid: str) -> None:
        pid_to_cancel: str | None = None
        with self._lock:
            rec = self._sync_jobs.get(sid)
            if rec is not None:
                rec["cancel_event"].set()
                pid_to_cancel = rec.get("prompt_id")
        if pid_to_cancel:
            _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(self._cfg.comfy_url, pid_to_cancel)

    def unregister_sync_job(self, sid: str) -> None:
        with self._lock:
            if sid in self._sync_jobs:
                self._sync_jobs.pop(sid, None)
                self._sync_state_file_locked()
                self._cond.notify_all()

    def close(self) -> None:
        self._reaper_stop.set()
        with self._lock:
            workers = list(self._workers)
            self._cond.notify_all()
        deadline = time.monotonic() + WORKER_SHUTDOWN_JOIN_S
        for th in workers:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            if th.is_alive():
                th.join(timeout=rem)
        with self._lock:
            while self._sync_jobs:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=rem)
            for rec in self._jobs.values():
                self._clear_result_locked(rec)
            self._sync_state_file_locked()

    def record_error(self) -> None:
        with self._lock:
            self._errors_total += 1

    def set_stack_switching_fn(self, fn: Callable[[], bool]) -> None:
        self._is_stack_switching_fn = fn

    def set_external_card_holder_fn(self, fn: Callable[[], bool]) -> None:
        self._has_external_card_holder_fn = fn

    def active_seedvr2_caller_prompt_ids(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._seedvr2_caller_pids.values())

    def pending_external_jobs(self) -> list[dict[str, Any]]:
        """Return active seedvr2_7b async jobs still in pre-registration stages (Queued/Prep/Waiting*)."""
        out: list[dict[str, Any]] = []
        with self._lock:
            for jid, rec in self._jobs.items():
                if not isinstance(rec, dict) or rec.get("mode") != "seedvr2_7b":
                    continue
                st = str(rec.get("status") or "")
                stage = str(rec.get("stage") or "")
                if st not in ("queued", "running"):
                    continue
                if not (stage in ("Queued", "SeedVR2 Prep (CPU)") or stage.startswith("Waiting")):
                    continue
                out.append(
                    {
                        "work_id": f"seedvr2-{jid}",
                        "kind": "external",
                        "owner": str(rec.get("owner") or _sched.OPERATOR),
                        "source": str(rec.get("source") or "seedvr2"),
                        "model": "seedvr2_7b",
                        "summary": str(rec.get("summary") or f"SeedVR2-7B 2K ({stage})"),
                        "stage": stage,
                        "prompt_preview": None,
                        "batch_id": rec.get("batch_id"),
                        "created_ms": rec.get("created_ms"),
                        "starts_in_s": None,
                        "lasts_s": None,
                    }
                )
        return out

    def has_other_running_jobs(self, exclude_job_id: str) -> bool:
        with self._lock:
            if self._sync_jobs or self._terminating_jobs:
                return True
            return any(
                jid != exclude_job_id
                and r["status"] in ("running", "cancelling")
                and not str(r.get("stage") or "").startswith("Waiting")
                for jid, r in self._jobs.items()
            )

    def has_active_jobs(self) -> bool:
        with self._lock:
            self._prune_locked(time.monotonic())
            return (
                bool(self._sync_jobs)
                or bool(self._terminating_jobs)
                or any(r["status"] in ("queued", "running", "cancelling") for r in self._jobs.values())
            )

    def metrics_snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._prune_locked(time.monotonic())
            active = [r for r in self._jobs.values() if r["status"] in ("queued", "running", "cancelling")]
            n_sync = len(self._sync_jobs)
            n_term = len(self._terminating_jobs)
            running = next((r for r in active if r["status"] in ("running", "cancelling")), None)
            if running is not None:
                stage = str(running["stage"])
            elif active:
                stage = "Queued"
            elif n_sync > 0:
                stage = "Sync Generate"
            elif n_term > 0:
                stage = "Cancelling"
            else:
                stage = "idle"
            return {
                "active_jobs": len(active) + n_sync + n_term,
                "active_job_stage": stage,
                "jobs_submitted": int(self._jobs_submitted),
                "jobs_completed": int(self._jobs_completed),
                "jobs_cancelled": int(self._jobs_cancelled),
                "errors_total": int(self._errors_total),
            }

    def _prune_locked(self, now: float) -> None:
        expired = [
            jid
            for jid, rec in self._jobs.items()
            if rec["status"] in ("done", "cancelled", "failed")
            and (now - float(rec.get("finished_at") or rec["created_at"])) > JOB_TTL_S
        ]
        for jid in expired:
            rec_e = self._jobs.pop(jid, None)
            if rec_e is not None:
                self._clear_result_locked(rec_e)
        for rec in self._jobs.values():
            if self._result_size_locked(rec) > 0 and rec.get("finished_at") is not None:
                if (now - float(rec["finished_at"])) > JOB_RESULT_TTL_S:
                    self._clear_result_locked(rec)
        # Enforce global stored MP4 spool/RAM cap (evict oldest completed payloads first)
        held = [
            (float(rec.get("finished_at") or rec["created_at"]), jid)
            for jid, rec in self._jobs.items()
            if self._result_size_locked(rec) > 0
        ]
        total_b = sum(self._result_size_locked(self._jobs[jid]) for _, jid in held)
        if total_b > _api_attr("JOB_STORE_MAX_RESULT_BYTES", JOB_STORE_MAX_RESULT_BYTES):
            held.sort()
            for _, jid in held:
                if total_b <= _api_attr("JOB_STORE_MAX_RESULT_BYTES", JOB_STORE_MAX_RESULT_BYTES):
                    break
                sz = self._result_size_locked(self._jobs[jid])
                if sz > 0:
                    total_b -= sz
                    self._clear_result_locked(self._jobs[jid])
        if len(self._jobs) > MAX_STORED_JOBS:
            done_ids = sorted(
                (jid for jid, rec in self._jobs.items() if rec["status"] in ("done", "cancelled", "failed")),
                key=lambda jid: float(self._jobs[jid]["created_at"]),
            )
            for jid in done_ids[: max(0, len(self._jobs) - MAX_STORED_JOBS)]:
                rec_d = self._jobs.pop(jid, None)
                if rec_d is not None:
                    self._clear_result_locked(rec_d)
        for ik, jid in list(self._idempotency_map.items()):
            if jid not in self._jobs:
                self._idempotency_map.pop(ik, None)

    @staticmethod
    def _is_denoise_stage(stage: str) -> bool:
        low = str(stage or "").strip().lower()
        return "denois" in low or low in ("dit", "sampling")

    @staticmethod
    def _running_eta_locked(r: dict[str, Any], now: float, avg_wall: float) -> float:
        step = int(r["step"])
        mx = max(1, int(r["max_steps"]))
        started_at = float(r.get("started_at") or r["created_at"])
        run_dt = max(0.0, now - started_at)
        denoise_at = r.get("denoise_started_at")
        base_step = int(r.get("denoise_base_step") or 0)
        if (
            _AsyncJobStore._is_denoise_stage(str(r.get("stage") or ""))
            and denoise_at is not None
            and step > base_step
            and mx > 1
            and step < mx
        ):
            denoise_dt = max(0.0, now - float(denoise_at))
            steps_done = float(step - base_step)
            if denoise_dt > 0.0 and steps_done > 0.0:
                return round(max(1.0, (denoise_dt / steps_done) * float(mx - step)), METRICS_ROUND_DIGITS)
        return round(max(1.0, avg_wall - run_dt), METRICS_ROUND_DIGITS)

    def _status_dict_locked(self, job_id: str, r: dict[str, Any], now: float) -> dict[str, Any]:
        elapsed = round(
            (float(r["finished_at"]) if r["finished_at"] is not None else now) - float(r["created_at"]),
            METRICS_ROUND_DIGITS,
        )
        st = str(r["status"])
        q_pos = 0
        if st == "queued":
            queued_sorted = sorted(
                (
                    (float(rec["created_at"]), jid)
                    for jid, rec in self._jobs.items()
                    if rec["status"] == "queued"
                )
            )
            for idx_q, (_ct, jid_q) in enumerate(queued_sorted, 1):
                if jid_q == job_id:
                    q_pos = idx_q
                    break
        avg_wall = (
            (self._completed_wall_sum / self._completed_wall_n)
            if self._completed_wall_n > 0
            else DEFAULT_TIER_ESTIMATE_S
        )
        eta_s: float | None = None
        if st == "queued":
            running_rem = 0.0
            for jid_o, rec_o in self._jobs.items():
                if jid_o != job_id and rec_o["status"] == "running":
                    running_rem += self._running_eta_locked(rec_o, now, avg_wall)
            eta_s = round(max(1.0, running_rem + avg_wall * max(1, q_pos)), METRICS_ROUND_DIGITS)
        elif st == "running":
            eta_s = self._running_eta_locked(r, now, avg_wall)
        return {
            "ok": True,
            "job_id": job_id,
            "status": st,
            "step": int(r["step"]),
            "max_steps": int(r["max_steps"]),
            "stage": str(r["stage"]),
            "attempt": int(r["attempt"]),
            "max_attempts": int(r["max_attempts"]),
            "queue_position": q_pos,
            "eta_s": eta_s,
            "elapsed_s": elapsed,
            "lora_name": str(r.get("lora_name") or ""),
            "lora_scale": float(r.get("lora_scale", DEFAULT_LORA_SCALE)),
            "error": r["error"],
            "metrics": r["metrics"],
        }

    def submit(
        self,
        req: GenerateRequest,
        *,
        idempotency_key: str | None = None,
        owner: str = _sched.OPERATOR,
        source: str | None = None,
        owner_authed: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        now = time.monotonic()
        clean_ikey: str | None = None
        if idempotency_key is not None and str(idempotency_key).strip():
            cand = str(idempotency_key).strip()
            if not SAFE_IDEMPOTENCY_KEY_RE.match(cand):
                raise BadRequestError("Invalid Idempotency-Key header format")
            clean_ikey = cand

        req_digest = _request_idempotency_digest(req) if clean_ikey is not None else None

        with self._lock:
            if self.is_shutting_down():
                raise _ServiceShuttingDownError("Video API gateway is shutting down")
            self._prune_locked(now)
            if clean_ikey is not None:
                existing_jid = self._idempotency_map.get(clean_ikey)
                if existing_jid is not None and existing_jid in self._jobs:
                    existing_rec = self._jobs[existing_jid]
                    prev_dig = str(existing_rec.get("idempotency_digest") or "")
                    if req_digest is not None and prev_dig and not hmac.compare_digest(prev_dig, req_digest):
                        raise _IdempotencyConflictError(
                            "Idempotency-Key was already used with a different request payload"
                        )
                    return existing_jid, self._status_dict_locked(existing_jid, existing_rec, now)
            active = (
                sum(1 for rec in self._jobs.values() if rec["status"] in ("queued", "running", "cancelling"))
                + len(self._terminating_jobs)
            )
            max_act = max(1, int(self._cfg.max_active_jobs))
            if active >= max_act:
                raise RuntimeError(f"Too many active jobs ({active} >= {max_act})")
            job_id = uuid.uuid4().hex[:JOB_ID_HEX_CHARS]

        # Stage input blobs before spawning worker so queued jobs hold 0 MiB of raw media RAM
        staged_paths, staged_names, slim_req = _stage_request_inputs(self._cfg.comfy_input_dir, job_id, req)

        with self._lock:
            if self.is_shutting_down():
                for sp in staged_paths:
                    try:
                        sp.unlink()
                    except OSError:
                        pass
                raise _ServiceShuttingDownError("Video API gateway is shutting down")
            now2 = time.monotonic()
            if clean_ikey is not None:
                existing_jid = self._idempotency_map.get(clean_ikey)
                if existing_jid is not None and existing_jid in self._jobs:
                    for sp in staged_paths:
                        try:
                            sp.unlink()
                        except OSError:
                            pass
                    existing_rec = self._jobs[existing_jid]
                    prev_dig = str(existing_rec.get("idempotency_digest") or "")
                    if req_digest is not None and prev_dig and not hmac.compare_digest(prev_dig, req_digest):
                        raise _IdempotencyConflictError(
                            "Idempotency-Key was already used with a different request payload"
                        )
                    return existing_jid, self._status_dict_locked(existing_jid, existing_rec, now2)
            active = (
                sum(1 for rec in self._jobs.values() if rec["status"] in ("queued", "running", "cancelling"))
                + len(self._terminating_jobs)
            )
            max_act = max(1, int(self._cfg.max_active_jobs))
            if active >= max_act:
                for sp in staged_paths:
                    try:
                        sp.unlink()
                    except OSError:
                        pass
                raise RuntimeError(f"Too many active jobs ({active} >= {max_act})")
            cancel_ev = threading.Event()
            if slim_req.mode == "seedvr2_7b":
                dim_s = (
                    str(slim_req.resolution_preset or "auto_1_5x")
                    if (slim_req.width <= 0 or slim_req.height <= 0)
                    else f"{slim_req.width}x{slim_req.height}"
                )
                job_summary = f"seedvr2_7b {slim_req.length}f {dim_s}"
            else:
                job_summary = f"{slim_req.mode} {slim_req.length}f {slim_req.width}x{slim_req.height}"
            rec: dict[str, Any] = {
                "job_id": job_id,
                "mode": slim_req.mode,
                "owner": owner,
                "source": source or ("friend-ui" if owner == _sched.DEFAULT_FRIEND else "video-api"),
                "summary": job_summary,
                "batch_id": slim_req.batch_id,
                "lora_name": slim_req.lora_name,
                "lora_scale": slim_req.lora_scale,
                "created_ms": int(time.time() * _sched.MS_PER_SEC),
                "status": "queued",
                "step": 0,
                "max_steps": 1,
                "stage": "Queued",
                "attempt": 1,
                "max_attempts": (
                    1
                    if slim_req.mode == "seedvr2_7b"
                    else ((slim_req.max_retries + 1) if slim_req.quality_gate else 1)
                ),
                "prompt_id": None,
                "created_at": now2,
                "started_at": None,
                "denoise_started_at": None,
                "denoise_base_step": 0,
                "finished_at": None,
                "error": None,
                "error_code": None,
                "metrics": None,
                "mp4_bytes": None,
                "mp4_path": None,
                "mp4_size": 0,
                "idempotency_digest": req_digest,
                "version": 1,
                "cancel_event": cancel_ev,
            }
            self._jobs[job_id] = rec
            if slim_req.mode == "seedvr2_7b" and owner_authed and slim_req.caller_prompt_id:
                self._seedvr2_caller_pids[job_id] = slim_req.caller_prompt_id
            if clean_ikey is not None:
                self._idempotency_map[clean_ikey] = job_id
            self._jobs_submitted += 1
            self._notify_locked(rec)
            init_st = self._status_dict_locked(job_id, rec, now2)

        def _worker() -> None:
            def _on_pid(pid: str) -> None:
                should_cancel_pid = False
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r["prompt_id"] = pid
                        self._sync_state_file_locked()
                        self._notify_locked(r)
                    else:
                        trec = self._terminating_jobs.get(job_id)
                        if trec is not None:
                            trec["prompt_id"] = pid
                            self._sync_state_file_locked()
                            should_cancel_pid = bool(trec["cancel_event"].is_set())
                if should_cancel_pid:
                    _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(self._cfg.comfy_url, pid)

            def _on_prog(v: int | None, m: int | None, s: str | None, att: int) -> None:
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is None or r["status"] in ("cancelling", "cancelled", "done", "failed"):
                        return
                    now_p = time.monotonic()
                    is_waiting_stage = s is not None and str(s).startswith("Waiting")
                    if r["status"] == "queued" and not is_waiting_stage:
                        r["status"] = "running"
                        r["started_at"] = now_p
                    att_int = int(att)
                    if att_int != int(r["attempt"]):
                        r["attempt"] = att_int
                        r["step"] = 0
                        r["denoise_started_at"] = None
                        r["denoise_base_step"] = 0
                    if s is not None:
                        s_str = str(s)
                        r["stage"] = s_str
                        if self._is_denoise_stage(s_str):
                            if r["denoise_started_at"] is None:
                                r["denoise_started_at"] = now_p
                                r["denoise_base_step"] = 0
                        else:
                            r["denoise_started_at"] = None
                            r["denoise_base_step"] = 0
                    if m is not None and int(m) > 0:
                        r["max_steps"] = int(m)
                    if v is not None:
                        v_int = int(v)
                        if (
                            v_int > 0
                            and r["denoise_started_at"] is None
                            and self._is_denoise_stage(str(r.get("stage") or ""))
                        ):
                            r["denoise_started_at"] = now_p
                            r["denoise_base_step"] = v_int
                        r["step"] = v_int
                    self._notify_locked(r)

            try:
                exec_kw: dict[str, Any] = {
                    "job_id": job_id,
                    "cancel_event": cancel_ev,
                    "on_prompt_id": _on_pid,
                    "on_progress": _on_prog,
                }
                if owner != _sched.OPERATOR:
                    exec_kw["owner"] = owner
                if source is not None and source != "video-api":
                    exec_kw["source"] = source
                if staged_paths:
                    exec_kw["pre_staged"] = (staged_paths, staged_names)
                if slim_req.mode == "seedvr2_7b":
                    exec_kw["owner_authed"] = owner_authed
                    exec_kw["has_other_running_jobs_fn"] = lambda: self.has_other_running_jobs(job_id)
                    exec_kw["is_stack_switching_fn"] = self._is_stack_switching_fn
                    exec_kw["has_external_card_holder_fn"] = self._has_external_card_holder_fn
                mp4_bytes, metrics = _api_attr("execute_generate", execute_generate)(self._cfg, slim_req, **exec_kw)
                spool_path: Path | None = None
                if not cancel_ev.is_set():
                    spool_path = _spool_mp4_to_disk(mp4_bytes, job_id)
                mp4_len = len(mp4_bytes)
                del mp4_bytes
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is not None:
                        if cancel_ev.is_set():
                            _unlink_spool_path(spool_path)
                            r["status"] = "cancelled"
                            r["stage"] = "Cancelled"
                            self._clear_result_locked(r)
                            self._jobs_cancelled += 1
                        else:
                            r["status"] = "done"
                            r["stage"] = "Complete"
                            r["step"] = max(int(r["step"]), int(r["max_steps"]))
                            r["metrics"] = metrics
                            r["mp4_path"] = spool_path
                            r["mp4_size"] = mp4_len
                            r["mp4_bytes"] = None
                            self._jobs_completed += 1
                            wall_v = float(metrics.get("wall_s") or 0.0)
                            if wall_v > 0.0:
                                self._completed_wall_sum += wall_v
                                self._completed_wall_n += 1
                        r["finished_at"] = time.monotonic()
                        self._prune_locked(r["finished_at"])
                        self._notify_locked(r)
                    else:
                        _unlink_spool_path(spool_path)
            except _JobCancelledError:
                with self._lock:
                    self._jobs_cancelled += 1
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r["status"] = "cancelled"
                        r["stage"] = "Cancelled"
                        self._clear_result_locked(r)
                        r["finished_at"] = time.monotonic()
                        self._notify_locked(r)
            except QualityGateFailedError as exc:
                with self._lock:
                    self._errors_total += 1
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r["status"] = "failed"
                        r["stage"] = "Quality Gate Failed"
                        r["error"] = str(exc)
                        r["error_code"] = HTTP_UNPROCESSABLE
                        r["metrics"] = exc.metrics
                        r["finished_at"] = time.monotonic()
                        self._notify_locked(r)
            except Exception as exc:
                print(f"[h3-video-api] async job {job_id} ERROR: {exc}", flush=True)
                with self._lock:
                    if cancel_ev.is_set():
                        self._jobs_cancelled += 1
                    else:
                        self._errors_total += 1
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r["status"] = "cancelled" if cancel_ev.is_set() else "failed"
                        r["error"] = str(exc)
                        if isinstance(exc, TimeoutError):
                            r["error_code"] = HTTP_GATEWAY_TIMEOUT
                        elif isinstance(exc, BadRequestError):
                            r["error_code"] = HTTP_BAD_REQUEST
                        elif isinstance(getattr(exc, "status_code", None), int):
                            r["error_code"] = int(getattr(exc, "status_code"))
                        else:
                            r["error_code"] = HTTP_INTERNAL_ERROR
                        r["finished_at"] = time.monotonic()
                        self._notify_locked(r)
            finally:
                for sp in staged_paths:
                    try:
                        if sp.is_file():
                            sp.unlink()
                    except OSError:
                        pass
                with self._lock:
                    self._seedvr2_caller_pids.pop(job_id, None)
                    self._terminating_jobs.pop(job_id, None)
                    self._workers.discard(threading.current_thread())
                    self._sync_state_file_locked()
                    self._cond.notify_all()

        th = threading.Thread(target=_worker, name=f"h3-job-{job_id}", daemon=True)
        with self._lock:
            self._workers.add(th)
        th.start()
        return job_id, init_st

    def list_jobs(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            ordered = sorted(self._jobs.items(), key=lambda kv: float(kv[1]["created_at"]), reverse=True)
            return [self._status_dict_locked(jid, rec, now) for jid, rec in ordered]

    def status(self, job_id: str) -> dict[str, Any] | None:
        _ver, st = self.status_with_version(job_id)
        return st

    def status_with_version(self, job_id: str) -> tuple[int, dict[str, Any] | None]:
        if not SAFE_JOB_ID_RE.match(job_id):
            return -1, None
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            r = self._jobs.get(job_id)
            if r is None:
                return -1, None
            return int(r.get("version", 0)), self._status_dict_locked(job_id, r, now)

    def wait_next_event(self, job_id: str, last_version: int, timeout_s: float = SSE_KEEPALIVE_S) -> tuple[int, dict[str, Any] | None]:
        """Block until job version changes, timeout expires (returns same version, None), or job disappears (-1, None)."""
        if not SAFE_JOB_ID_RE.match(job_id):
            return -1, None
        deadline = time.monotonic() + float(timeout_s)
        with self._lock:
            while True:
                r = self._jobs.get(job_id)
                if r is None:
                    return -1, None
                ver = int(r.get("version", 0))
                if ver != last_version:
                    return ver, self._status_dict_locked(job_id, r, time.monotonic())
                if r["status"] in ("done", "failed", "cancelled"):
                    return ver, None
                if self._reaper_stop.is_set():
                    return -1, None
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return ver, None
                self._cond.wait(timeout=rem)

    def delete_job(self, job_id: str) -> tuple[int, dict[str, Any]]:
        if not SAFE_JOB_ID_RE.match(job_id):
            return HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"}
        pid_to_cancel: str | None = None
        with self._lock:
            r = self._jobs.get(job_id)
            if r is None:
                return HTTP_NOT_FOUND, {"ok": False, "error": "job not found"}
            if r["status"] not in ("done", "failed", "cancelled"):
                r["cancel_event"].set()
                pid_to_cancel = r.get("prompt_id")
                self._terminating_jobs[job_id] = {
                    "prompt_id": pid_to_cancel,
                    "cancel_event": r["cancel_event"],
                }
                r["status"] = "cancelled"
                r["stage"] = "Cancelled"
                r["finished_at"] = time.monotonic()
            self._clear_result_locked(r)
            self._jobs.pop(job_id, None)
            for ik, jid in list(self._idempotency_map.items()):
                if jid == job_id:
                    self._idempotency_map.pop(ik, None)
            self._sync_state_file_locked()
            self._cond.notify_all()
        if pid_to_cancel:
            _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(self._cfg.comfy_url, pid_to_cancel)
        return HTTP_OK, {"ok": True, "deleted": True, "job_id": job_id}

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        if not SAFE_JOB_ID_RE.match(job_id):
            return None
        pid_to_cancel: str | None = None
        with self._lock:
            r = self._jobs.get(job_id)
            if r is None:
                return None
            if r["status"] not in ("done", "failed", "cancelled"):
                r["cancel_event"].set()
                pid_to_cancel = r.get("prompt_id")
                if r["status"] in ("queued", "running"):
                    r["status"] = "cancelling"
                    r["stage"] = "Cancelling"
                self._clear_result_locked(r)
                self._notify_locked(r)
        if pid_to_cancel:
            _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(self._cfg.comfy_url, pid_to_cancel)
        return self.status(job_id)

    def cancel_all_active(self) -> int:
        pids: list[str] = []
        cancelled = 0
        with self._lock:
            for r in self._jobs.values():
                if r["status"] not in ("done", "failed", "cancelled"):
                    r["cancel_event"].set()
                    if r.get("prompt_id"):
                        pids.append(str(r["prompt_id"]))
                    if r["status"] in ("queued", "running"):
                        r["status"] = "cancelling"
                        r["stage"] = "Cancelling"
                    self._clear_result_locked(r)
                    self._notify_locked(r)
                    cancelled += 1
            for srec in self._sync_jobs.values():
                srec["cancel_event"].set()
                if srec.get("prompt_id"):
                    pids.append(str(srec["prompt_id"]))
                cancelled += 1
            for trec in self._terminating_jobs.values():
                trec["cancel_event"].set()
                if trec.get("prompt_id"):
                    pids.append(str(trec["prompt_id"]))
            self._sync_state_file_locked()
        for pid in pids:
            _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(self._cfg.comfy_url, pid)
        return cancelled

    def peek_result_info(self, job_id: str) -> tuple[int, Any, int, dict[str, Any]]:
        """Return (status_code, open_binary_fh_or_bytes_or_None, total_size, metrics_or_err) without evicting.

        Opens disk-spooled results atomically under self._lock with O_NOFOLLOW + S_ISREG + UID check
        so concurrent reaper/DELETE/consume unlinks cannot cause TOCTOU FileNotFoundError mid-response.
        """
        if not SAFE_JOB_ID_RE.match(job_id):
            return HTTP_BAD_REQUEST, None, 0, {"ok": False, "error": "invalid job_id"}
        with self._lock:
            self._prune_locked(time.monotonic())
            r = self._jobs.get(job_id)
            if r is None:
                return HTTP_NOT_FOUND, None, 0, {"ok": False, "error": "job not found"}
            st = r["status"]
            if st in ("queued", "running", "cancelling"):
                return HTTP_CONFLICT, None, 0, {"ok": False, "error": f"job still {st}", "status": st}
            if st == "cancelled":
                return HTTP_GONE, None, 0, {"ok": False, "error": "job was cancelled", "status": st}
            if st == "failed":
                code = int(r.get("error_code") or HTTP_INTERNAL_ERROR)
                return code, None, 0, {"ok": False, "error": r.get("error") or "job failed", "metrics": r.get("metrics")}
            metrics = r.get("metrics") or {"ok": True, "job_id": job_id}
            sp = r.get("mp4_path")
            if isinstance(sp, Path):
                fd = -1
                try:
                    fd = os.open(str(sp), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                    fst = os.fstat(fd)
                    if not stat.S_ISREG(fst.st_mode) or fst.st_uid != os.getuid():
                        os.close(fd)
                        fd = -1
                        return HTTP_GONE, None, 0, {"ok": False, "error": "result spool invalid"}
                    fh = os.fdopen(fd, "rb")
                    fd = -1
                    return HTTP_OK, fh, int(fst.st_size), metrics
                except OSError:
                    if fd >= 0:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    return HTTP_GONE, None, 0, {"ok": False, "error": "result already consumed or expired"}
            mp4 = r.get("mp4_bytes")
            if mp4 is not None:
                return HTTP_OK, mp4, len(mp4), metrics
            return HTTP_GONE, None, 0, {"ok": False, "error": "result already consumed or expired"}

    def peek_result(self, job_id: str) -> tuple[int, bytes | None, dict[str, Any]]:
        """Read completed MP4 result bytes without clearing it (backward-compatible helper)."""
        code, src, _sz, meta = self.peek_result_info(job_id)
        if code != HTTP_OK or src is None:
            return code, None, meta
        if hasattr(src, "read"):
            try:
                return HTTP_OK, src.read(), meta
            except OSError:
                return HTTP_GONE, None, {"ok": False, "error": "result already consumed or expired"}
            finally:
                try:
                    src.close()
                except OSError:
                    pass
        return HTTP_OK, src, meta

    def mark_result_consumed(self, job_id: str) -> None:
        with self._lock:
            r = self._jobs.get(job_id)
            if r is not None:
                self._clear_result_locked(r)
            self._prune_locked(time.monotonic())

    def pop_result(self, job_id: str) -> tuple[int, bytes | None, dict[str, Any]]:
        code, mp4, metrics = self.peek_result(job_id)
        if code == HTTP_OK and mp4 is not None:
            self.mark_result_consumed(job_id)
        return code, mp4, metrics
COMFY_QUEUE_EXTRA_IDX = 3
COMFY_QUEUE_EXTRA_MIN_LEN = 4
ORDER_ID_HEX_CHARS = 10


def _read_local_owner_token(token_file: Path) -> str | None:
    return _sched.read_owner_token(token_file)


def _http_json_with_headers(
    method: str,
    url: str,
    payload: dict[str, Any] | None,
    timeout_s: float,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    hdrs = dict(headers or {})
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            obj = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            return int(resp.status), obj if isinstance(obj, dict) else {}
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read()
        finally:
            exc.close()
        try:
            obj = json.loads(raw.decode("utf-8")) if raw.strip() else {}
        except Exception:
            obj = {"ok": False, "error": raw.decode("utf-8", errors="replace")[:COMFY_ERROR_MAX_CHARS]}
        return int(exc.code), obj if isinstance(obj, dict) else {"ok": False, "error": str(exc)}


def _short_ckpt_label(raw_ckpt: Any) -> str | None:
    if not isinstance(raw_ckpt, str) or not raw_ckpt.strip():
        return None
    name = Path(raw_ckpt.strip()).name.lower()
    if "fl2va" in name:
        return "fl2va"
    if "ref2va" in name:
        return "ref2va"
    if "t2va" in name:
        return "t2va"
    return Path(raw_ckpt.strip()).stem[:32]


class _SchedulerCoordinator:
    """Unified coordinator aggregating :8188 video gate, :8199 image scheduler, external AI tasks & 2-day telemetry."""

    def __init__(
        self,
        cfg: GatewayConfig,
        *,
        stack_manager: _StackSwitchManager | None = None,
        job_store: _AsyncJobStore | None = None,
    ) -> None:
        self._cfg = cfg
        self._stack_manager = stack_manager
        self._job_store = job_store
        self._telemetry = _sched.TelemetryLog(cfg.scheduler_log_path, retention_s=cfg.telemetry_retention_s)
        self._external = _sched.ExternalTaskRegistry(telemetry=self._telemetry)
        self._fallback_sched = _sched.FairQueueScheduler(kind="video", telemetry=self._telemetry)
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._hold_lock = threading.Lock()
        self._ready_lock = threading.Lock()
        self._last_ready_sig: tuple[int, Any] | None = None
        self._holding = False
        self._holding_image = False
        self._last_gate_ok = False
        self._last_image_ok = False
        self._comfy_sched_path = "/api/tt_h3/scheduler"
        self._auto_card_lock = threading.Lock()
        self._auto_card_task_id: str | None = None
        self._auto_card_label: str | None = None
        self._auto_card_source: str | None = None
        self._auto_card_started_mono: float = 0.0
        self._auto_card_peak_temp_c: float | None = None
        self._auto_card_peak_power_w: float | None = None
        self._auto_card_hottest_card: str | None = None
        self._auto_card_hot_warn: bool = False
        self._auto_card_hot_crit: bool = False
        self._auto_card_temps: dict[str, float] = {}
        self._auto_card_max_spread_c: float | None = None
        self._auto_card_start_edac: tuple[int, int] | None = None
        self._watch_th = threading.Thread(target=self._watchdog_loop, name="h3-sched-watchdog", daemon=True)
        self._watch_th.start()

    @property
    def telemetry(self) -> _sched.TelemetryLog:
        return self._telemetry

    @property
    def external_tasks(self) -> _sched.ExternalTaskRegistry:
        return self._external

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._watch_th.is_alive():
            self._watch_th.join(timeout=2.0)
        try:
            self._telemetry.close()
        except Exception:
            pass

    def _tok_headers(self) -> dict[str, str]:
        tok = _read_local_owner_token(self._cfg.owner_token_file)
        return {OWNER_TOKEN_HEADER: tok} if tok else {}

    def _comfy_sched_suffixes(self) -> tuple[str, str]:
        cur = self._comfy_sched_path
        alt = "/tt_h3/scheduler" if cur == "/api/tt_h3/scheduler" else "/api/tt_h3/scheduler"
        return (cur, alt)

    def _comfy_sched_get(self) -> dict[str, Any]:
        base = self._cfg.comfy_url.rstrip("/")
        for suffix in self._comfy_sched_suffixes():
            try:
                code, obj = _http_json_with_headers("GET", f"{base}{suffix}", None, SCHEDULER_HTTP_TIMEOUT_S, self._tok_headers())
                if code == HTTP_OK and isinstance(obj, dict) and obj.get("ok"):
                    self._comfy_sched_path = suffix
                    self._last_gate_ok = True
                    return obj
                if code != HTTP_NOT_FOUND:
                    break
            except Exception:
                break
        # Fallback to raw /api/queue + /api/history when queue_gate is not installed yet
        self._last_gate_ok = False
        q = _api_attr("_http_get_json")(f"{base}/api/queue", SCHEDULER_HTTP_TIMEOUT_S)
        try:
            hist = _api_attr("_http_get_json")(f"{base}/api/history?max_items=60", SCHEDULER_HTTP_TIMEOUT_S)
        except Exception:
            hist = {}
        def _to_w(it: Any) -> _sched.QueuedWork:
            num = float(it[0]) if len(it) >= 1 else 0.0
            pid = str(it[1]) if len(it) >= 2 else ""
            g = it[2] if len(it) >= 3 and isinstance(it[2], dict) else {}
            ex = it[3] if len(it) >= 4 and isinstance(it[3], dict) else {}
            tn = str(ex.get(_sched.H3_TENANT_KEY) or _sched.OPERATOR)
            bid = ex.get(_sched.H3_BATCH_KEY) or _sched.extract_graph_batch_id(g)
            ct = ex.get("create_time")
            return _sched.QueuedWork(work_id=pid, kind="video", tenant=tn, batch_id=bid, seq=self._fallback_sched.seq_for(pid), priority_num=num, created_ms=int(ct) if isinstance(ct, (int, float)) else None)
        run_raw = q.get("queue_running") or []
        pend_raw = q.get("queue_pending") or []
        pend_w = [_to_w(x) for x in pend_raw]
        run_w = [_to_w(x) for x in run_raw]
        self._fallback_sched.prune_stale_ids({w.work_id for w in pend_w} | {w.work_id for w in run_w})
        graphs = {str(it[1]): it[2] for it in list(run_raw) + list(pend_raw) if isinstance(it, (list, tuple)) and len(it) >= 3}
        ctimes = {str(it[1]): int(it[3]["create_time"]) for it in list(run_raw) + list(pend_raw) if isinstance(it, (list, tuple)) and len(it) >= 4 and isinstance(it[3], dict) and isinstance(it[3].get("create_time"), (int, float))}
        view = self._fallback_sched.view(pend_w, run_w, hist, int(time.time() * 1000), graphs_by_id=graphs, create_times_by_id=ctimes)
        view["ok"] = True
        view["gate_active"] = False
        return view

    def _comfy_sched_post(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        base = self._cfg.comfy_url.rstrip("/")
        first, second = self._comfy_sched_suffixes()
        code, obj = _http_json_with_headers("POST", f"{base}{first}", payload, SCHEDULER_HTTP_TIMEOUT_S, self._tok_headers())
        if code == HTTP_NOT_FOUND:
            code, obj = _http_json_with_headers("POST", f"{base}{second}", payload, SCHEDULER_HTTP_TIMEOUT_S, self._tok_headers())
            if code != HTTP_NOT_FOUND:
                self._comfy_sched_path = second
        return code, obj

    def _image_sched_get(self) -> dict[str, Any] | None:
        base = self._cfg.image_backend_url.rstrip("/")
        try:
            code, obj = _http_json_with_headers("GET", f"{base}/v1/images/scheduler", None, STACK_HEALTH_PROBE_TIMEOUT_S, self._tok_headers())
            if code == HTTP_OK and isinstance(obj, dict) and obj.get("ok"):
                self._last_image_ok = True
                return obj
        except Exception:
            pass
        self._last_image_ok = False
        return None

    def _image_sched_post(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
        base = self._cfg.image_backend_url.rstrip("/")
        try:
            return _http_json_with_headers("POST", f"{base}/v1/images/scheduler", payload, STACK_HEALTH_PROBE_TIMEOUT_S, self._tok_headers())
        except Exception:
            return None

    def sync_external_holds(self) -> None:
        """Synchronously apply or release mode='all' holds across both :8188 video and :8199 image schedulers."""
        with self._hold_lock:
            ext_active = self._external.has_running_card_holder()
            if ext_active:
                hold_pl = {
                    "action": "hold",
                    "hold_s": SCHEDULER_HOLD_LEASE_S,
                    "mode": "all",
                    "reason": "external_ai_task_running",
                    "actor": "system",
                }
                try:
                    code, _ = self._comfy_sched_post(hold_pl)
                    if code == HTTP_OK:
                        self._holding = True
                except Exception:
                    pass
                img_res = self._image_sched_post(hold_pl)
                if img_res is not None and img_res[0] == HTTP_OK:
                    self._holding_image = True
                return
            rel_pl = {"action": "hold", "hold_s": 0.0, "mode": "all", "reason": "clear", "actor": "system"}
            if self._holding:
                try:
                    code, _ = self._comfy_sched_post(rel_pl)
                    if code == HTTP_OK:
                        self._holding = False
                except Exception:
                    pass
            if self._holding_image:
                img_res = self._image_sched_post(rel_pl)
                if img_res is None or img_res[0] == HTTP_OK:
                    self._holding_image = False

    def _read_ready_json(self) -> tuple[int | None, dict[str, Any]]:
        return _api_attr("_read_ready_file_safe")(self._cfg.ready_file)

    def _observe_ready_file_restart(self, *, now_ms: int | None = None) -> bool:
        """Detect out-of-band engine restarts via ready_file mtime/pid/load_s changes and log deduplicated switch_events."""
        if self._stack_manager is not None and self._stack_manager.is_switching():
            return False
        mtime_ns, ready = self._read_ready_json()
        if mtime_ns is None:
            return False
        sig = (mtime_ns, ready.get("pid"))
        with self._ready_lock:
            prev = self._last_ready_sig
            self._last_ready_sig = sig
        if prev is None or sig == prev:
            return False
        dur_raw = ready.get("warmup_elapsed_s")
        if isinstance(dur_raw, bool) or not isinstance(dur_raw, (int, float)) or float(dur_raw) <= 0.0:
            dur_raw = ready.get("load_s")
        if isinstance(dur_raw, bool) or not isinstance(dur_raw, (int, float)) or float(dur_raw) <= 0.0:
            return False
        cur_ms = int(time.time() * _sched.MS_PER_SEC) if now_ms is None else int(now_ms)
        arch = self._telemetry.archive
        if arch is not None and arch.has_recent_switch(within_s=_sched.SWITCH_DEDUP_WINDOW_S, now_ms=cur_ms):
            return False
        to_stack = None
        if self._stack_manager is not None:
            try:
                to_stack = self._stack_manager.get_stack_status(check_comfy=False).get("active_stack")
            except Exception:
                to_stack = None
        to_lbl = str(to_stack or _short_ckpt_label(ready.get("ckpt")) or "engine")
        self._telemetry.record(
            "stack_switch",
            actor="system",
            target={"from_stack": "restart", "to_stack": to_lbl},
            detail=f"Engine restart ({to_lbl}, {float(dur_raw):.1f}s)",
            metrics={"switch_s": round(float(dur_raw), _sched.ROUND_S_DIGITS)},
            ts_ms=cur_ms,
        )
        return True

    def hardware_snapshot(
        self,
        *,
        hw_sample: dict[str, Any] | None = None,
        stack_status: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build strictly passive live card temp + active stack summary for Queue UI headers."""
        hw = hw_sample if hw_sample is not None else _sched.sample_tt_cards_passive()
        _, ready = self._read_ready_json()
        st = stack_status
        if st is None and self._stack_manager is not None:
            try:
                st = self._stack_manager.get_stack_status(check_comfy=False)
            except Exception:
                st = None
        max_t = hw.get("max_temp_c") if isinstance(hw, dict) else None
        max_tf = float(max_t) if isinstance(max_t, (int, float)) and not isinstance(max_t, bool) else None
        if max_tf is None:
            temp_status = "unknown"
        elif max_tf >= _sched.CARD_TEMP_CRIT_C:
            temp_status = "crit"
        elif max_tf >= _sched.CARD_TEMP_WARN_C:
            temp_status = "warn"
        else:
            temp_status = "ok"
        pow_raw = hw.get("total_power_w") if isinstance(hw, dict) else None
        pow_f = round(float(pow_raw), 1) if isinstance(pow_raw, (int, float)) and not isinstance(pow_raw, bool) else None
        cards = hw.get("cards") if isinstance(hw, dict) and isinstance(hw.get("cards"), list) else []
        dram_raw = ready.get("dram_free_mib_per_card")
        dram_f = round(float(dram_raw), 1) if isinstance(dram_raw, (int, float)) and not isinstance(dram_raw, bool) else None
        return {
            "active_stack": st.get("active_stack") if isinstance(st, dict) else None,
            "active_ckpt": _short_ckpt_label(ready.get("ckpt")),
            "active_profile": ready.get("profile") if isinstance(ready.get("profile"), str) else None,
            "active_lora": str(ready.get("active_lora") or ""),
            "active_lora_scale": _api_attr("_safe_ready_lora_scale")(ready),
            "dram_free_mib": dram_f,
            "max_temp_c": round(max_tf, 1) if max_tf is not None else None,
            "temp_spread_c": hw.get("temp_spread_c") if isinstance(hw, dict) else None,
            "card_temps": hw.get("card_temps") if isinstance(hw, dict) and isinstance(hw.get("card_temps"), dict) else None,
            "hottest_card": str(hw.get("hottest_card")) if isinstance(hw, dict) and hw.get("hottest_card") else None,
            "total_power_w": pow_f,
            "card_count": len(cards),
            "temp_status": temp_status,
            "locked": bool(st.get("locked")) if isinstance(st, dict) else False,
            "lock_reason": str(st.get("lock_reason") or "").strip() or None if isinstance(st, dict) else None,
            "switching": bool(st.get("switching")) if isinstance(st, dict) else False,
        }

    def _reset_auto_card_peaks_locked(self) -> None:
        self._auto_card_peak_temp_c = None
        self._auto_card_peak_power_w = None
        self._auto_card_hottest_card = None
        self._auto_card_hot_warn = False
        self._auto_card_hot_crit = False
        self._auto_card_temps = {}
        self._auto_card_max_spread_c = None
        self._auto_card_start_edac = None

    def _auto_card_extra_metrics_locked(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self._auto_card_peak_temp_c is not None:
            out["peak_temp_c"] = round(self._auto_card_peak_temp_c, 1)
            out["hot_warn"] = self._auto_card_hot_warn
            out["hot_crit"] = self._auto_card_hot_crit
        if self._auto_card_peak_power_w is not None:
            out["peak_power_w"] = round(self._auto_card_peak_power_w, 1)
        if self._auto_card_hottest_card:
            out["hottest_card"] = self._auto_card_hottest_card
        if self._auto_card_max_spread_c is not None:
            out["temp_spread_c"] = round(self._auto_card_max_spread_c, 1)
        if self._auto_card_temps:
            out["card_temps"] = dict(self._auto_card_temps)
        if self._auto_card_start_edac is not None:
            end_edac = _sched.read_edac_counts()
            if end_edac is not None:
                out["edac_ce_delta"] = max(0, int(end_edac[0]) - int(self._auto_card_start_edac[0]))
                out["edac_ue_delta"] = max(0, int(end_edac[1]) - int(self._auto_card_start_edac[1]))
        return out

    def _observe_unregistered_card_activity(
        self,
        *,
        refcnt: int | None = None,
        active_stack: str | None = None,
    ) -> None:
        """Passively detect & log card-holding scripts and keep explicit lock-holding tasks alive with peak telemetry."""
        if self._stack_manager is not None and self._stack_manager.is_switching():
            return
        locked, lock_reason = _api_attr("read_stack_lock_state")(self._cfg.stack_lock_file)
        cur_refcnt = _sched.read_tt_refcnt() if refcnt is None else refcnt
        cur_stack = active_stack
        if cur_stack is None:
            if self._stack_manager is not None:
                try:
                    cur_stack = str(self._stack_manager.get_stack_status(check_comfy=False).get("active_stack") or "unknown")
                except Exception:
                    cur_stack = "unknown"
            else:
                cur_stack = "unknown"

        cards_held_non_inf = bool(
            locked
            or (cur_refcnt is not None and cur_refcnt > 0 and cur_stack not in KNOWN_INFERENCE_STACKS and not self._last_image_ok)
        )
        has_explicit_raw = self._external.has_explicit_registered(ignore_prefix=AUTO_CARD_TASK_PREFIX)
        hw: dict[str, Any] | None = None
        if has_explicit_raw:
            hw = _sched.sample_tt_cards_passive()
            still_explicit = self._external.observe_card_activity(
                cards_held=cards_held_non_inf,
                lock_reason=lock_reason if locked else None,
                hw_sample=hw,
                ignore_prefix=AUTO_CARD_TASK_PREFIX,
            )
            if still_explicit:
                with self._auto_card_lock:
                    old_id = self._auto_card_task_id
                    self._auto_card_task_id = None
                    self._auto_card_label = None
                    self._auto_card_source = None
                    self._auto_card_started_mono = 0.0
                    self._reset_auto_card_peaks_locked()
                if old_id:
                    self._external.dismiss(old_id)
                return

        detected = False
        label = ""
        source = "card-lock"
        if locked:
            detected = True
            label = (lock_reason or "").strip() or "card-lock"
            source = "card-lock"
        elif cur_refcnt is not None and cur_refcnt > 0 and cur_stack not in KNOWN_INFERENCE_STACKS and not self._last_image_ok:
            holder = _sched.detect_tt_device_holder()
            if holder is not None:
                if holder[1] not in KNOWN_INFERENCE_PROC_NAMES:
                    detected = True
                    label = holder[1]
                    source = "card-proc"
            elif cur_stack == "none":
                detected = True
                label = f"unregistered-card-job (refcnt={cur_refcnt})"
                source = "card-proc"

        now_mono = time.monotonic()
        if hw is None and (detected or self._auto_card_task_id is not None):
            hw = _sched.sample_tt_cards_passive()
        with self._auto_card_lock:
            if isinstance(hw, dict):
                mt = hw.get("max_temp_c")
                if isinstance(mt, (int, float)) and not isinstance(mt, bool):
                    mt_f = float(mt)
                    if self._auto_card_peak_temp_c is None or mt_f > self._auto_card_peak_temp_c:
                        self._auto_card_peak_temp_c = mt_f
                        if hw.get("hottest_card"):
                            self._auto_card_hottest_card = str(hw["hottest_card"])
                    if mt_f >= _sched.CARD_TEMP_WARN_C:
                        self._auto_card_hot_warn = True
                    if mt_f >= _sched.CARD_TEMP_CRIT_C:
                        self._auto_card_hot_crit = True
                pw = hw.get("total_power_w")
                if isinstance(pw, (int, float)) and not isinstance(pw, bool):
                    pw_f = float(pw)
                    if self._auto_card_peak_power_w is None or pw_f > self._auto_card_peak_power_w:
                        self._auto_card_peak_power_w = pw_f
                sp = hw.get("temp_spread_c")
                if isinstance(sp, (int, float)) and not isinstance(sp, bool):
                    sp_f = float(sp)
                    if self._auto_card_max_spread_c is None or sp_f > self._auto_card_max_spread_c:
                        self._auto_card_max_spread_c = sp_f
                cm = hw.get("card_temps")
                if isinstance(cm, dict):
                    for cdev, cv in cm.items():
                        if isinstance(cv, (int, float)) and not isinstance(cv, bool):
                            cvf = round(float(cv), 1)
                            if str(cdev) not in self._auto_card_temps or cvf > self._auto_card_temps[str(cdev)]:
                                self._auto_card_temps[str(cdev)] = cvf

            if detected:
                if self._auto_card_task_id is not None and self._auto_card_label != label:
                    old_tid = self._auto_card_task_id
                    old_el = max(0.0, now_mono - self._auto_card_started_mono)
                    old_met = self._auto_card_extra_metrics_locked()
                    self._auto_card_task_id = None
                    self._auto_card_label = None
                    self._auto_card_source = None
                    self._reset_auto_card_peaks_locked()
                    try:
                        self._external.set_state(old_tid, "done", progress=f"Finished ({old_el:.0f}s)", extra_metrics=old_met)
                    except Exception:
                        pass
                if self._auto_card_task_id is None:
                    tid = f"{AUTO_CARD_TASK_PREFIX}{uuid.uuid4().hex[:8]}"
                    prog = f"Active ({source})"
                    if self._auto_card_peak_temp_c is not None:
                        prog += f" · {self._auto_card_peak_temp_c:.1f}°C"
                    self._external.register(
                        tid,
                        name=label,
                        tenant=_sched.OPERATOR,
                        resumable=False,
                        source=source,
                        heartbeat_ttl_s=AUTO_CARD_HEARTBEAT_TTL_S,
                        progress=prog,
                    )
                    self._auto_card_task_id = tid
                    self._auto_card_label = label
                    self._auto_card_source = source
                    self._auto_card_started_mono = now_mono
                    self._auto_card_start_edac = _sched.read_edac_counts()
                else:
                    el = max(0.0, now_mono - self._auto_card_started_mono)
                    prog = f"Running {el:.0f}s"
                    if self._auto_card_peak_temp_c is not None:
                        prog += f" · peak {self._auto_card_peak_temp_c:.1f}°C"
                    try:
                        self._external.heartbeat(self._auto_card_task_id, progress=prog)
                    except Exception:
                        self._auto_card_task_id = None
                        self._auto_card_label = None
                        self._auto_card_source = None
                        self._reset_auto_card_peaks_locked()
                return

            if self._auto_card_task_id is not None:
                cards_released = (cur_refcnt is None or cur_refcnt == 0 or cur_stack in KNOWN_INFERENCE_STACKS)
                if cards_released:
                    done_tid = self._auto_card_task_id
                    done_el = max(0.0, now_mono - self._auto_card_started_mono)
                    done_met = self._auto_card_extra_metrics_locked()
                    self._auto_card_task_id = None
                    self._auto_card_label = None
                    self._auto_card_source = None
                    self._auto_card_started_mono = 0.0
                    self._reset_auto_card_peaks_locked()
                    try:
                        self._external.set_state(done_tid, "done", progress=f"Finished ({done_el:.0f}s)", extra_metrics=done_met)
                    except Exception:
                        pass
                else:
                    el = max(0.0, now_mono - self._auto_card_started_mono)
                    try:
                        self._external.heartbeat(self._auto_card_task_id, progress=f"Releasing cards ({el:.0f}s)")
                    except Exception:
                        self._auto_card_task_id = None
                        self._auto_card_label = None
                        self._auto_card_source = None
                        self._reset_auto_card_peaks_locked()

    def _friend_comfy_pending(self) -> list[dict[str, Any]]:
        """Passively read pending workflows queued inside the optional secondary friend ComfyUI instance."""
        f_url = (self._cfg.friend_comfy_url or "").strip().rstrip("/")
        if not f_url:
            return []
        try:
            q = _api_attr("_http_get_json")(f"{f_url}/api/queue", FRIEND_COMFY_QUEUE_TIMEOUT_S)
        except Exception:
            return []
        pend = q.get("queue_pending") if isinstance(q, dict) else None
        if not isinstance(pend, list):
            return []
        out: list[dict[str, Any]] = []
        for it in pend:
            if not isinstance(it, (list, tuple)) or len(it) < 2:
                continue
            wid = str(it[1] or "").strip()
            if not wid:
                continue
            g = it[2] if len(it) >= 3 and isinstance(it[2], dict) else {}
            ex = it[3] if len(it) >= 4 and isinstance(it[3], dict) else {}
            summary, preview = _sched.extract_graph_task_info(g)
            ct = ex.get("create_time")
            created_ms = int(ct) if isinstance(ct, (int, float)) and not isinstance(ct, bool) else None
            out.append(
                {
                    "work_id": wid,
                    "kind": "video",
                    "owner": _sched.DEFAULT_FRIEND,
                    "source": "friend-queue",
                    "model": _sched.classify_graph(g).get("model"),
                    "summary": summary or "friend workflow",
                    "prompt_preview": preview,
                    "batch_id": _sched.extract_graph_batch_id(g),
                    "created_ms": created_ms,
                    "starts_in_s": None,
                    "est_s": None,
                    "position": None,
                    "paused": False,
                }
            )
        return out

    def _watchdog_loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=SCHEDULER_WATCHDOG_POLL_S)
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                self._observe_ready_file_restart()
            except Exception:
                pass
            try:
                self._observe_unregistered_card_activity()
            except Exception:
                pass
            try:
                with self._hold_lock:
                    ext_active = self._external.has_running_card_holder()
                    if ext_active:
                        hold_pl = {
                            "action": "hold",
                            "hold_s": SCHEDULER_HOLD_LEASE_S,
                            "mode": "all",
                            "reason": "external_ai_task_running",
                            "actor": "system",
                        }
                        try:
                            code, _ = self._comfy_sched_post(hold_pl)
                            if code == HTTP_OK:
                                self._holding = True
                        except Exception:
                            pass
                        img_res = self._image_sched_post(hold_pl)
                        if img_res is not None and img_res[0] == HTTP_OK:
                            self._holding_image = True
                        continue
                    if self._holding_image:
                        img_rel = self._image_sched_post(
                            {"action": "hold", "hold_s": 0.0, "mode": "all", "reason": "clear", "actor": "system"}
                        )
                        if img_rel is not None and img_rel[0] == HTTP_OK:
                            self._holding_image = False
                    want_mode: str | None = None
                    want_reason = ""
                    img = self._image_sched_get()
                    if img is not None:
                        if img.get("has_priority_waiting"):
                            want_mode = "non_priority"
                            want_reason = "priority_images_waiting"
                        elif float(img.get("oldest_waiting_age_s") or 0.0) >= _sched.IMAGE_YIELD_WAIT_S:
                            want_mode = "non_priority"
                            want_reason = "image_yield_aging"
                    if want_mode is not None:
                        code, _ = self._comfy_sched_post({
                            "action": "hold",
                            "hold_s": SCHEDULER_HOLD_LEASE_S,
                            "mode": want_mode,
                            "reason": want_reason,
                            "actor": "system",
                        })
                        if code == HTTP_OK:
                            self._holding = True
                    elif self._holding:
                        code_rel, _ = self._comfy_sched_post({
                            "action": "hold",
                            "hold_s": 0.0,
                            "mode": "non_priority",
                            "reason": "clear",
                            "actor": "system",
                        })
                        if code_rel == HTTP_OK:
                            self._holding = False
            except Exception:
                pass

    @staticmethod
    def _merge_queue_batches(vid: dict[str, Any], img: dict[str, Any] | None) -> list[dict[str, Any]]:
        bmap: dict[str, dict[str, Any]] = {}
        for src_b in vid.get("batches") or ():
            bid = str(src_b["batch_id"])
            bmap[bid] = dict(src_b)
        if img is not None:
            for src_b in img.get("batches") or ():
                bid = str(src_b["batch_id"])
                if bid in bmap:
                    bmap[bid]["images"] = int(bmap[bid].get("images", 0)) + int(src_b.get("images", 0))
                    bmap[bid]["running"] = int(bmap[bid].get("running", 0)) + int(src_b.get("running", 0))
                    bmap[bid]["waiting"] = int(bmap[bid].get("waiting", 0)) + int(src_b.get("waiting", 0))
                else:
                    bmap[bid] = dict(src_b)
        return list(bmap.values())

    def _merge_queue_events(self, vid: dict[str, Any], img: dict[str, Any] | None, now_ms: int) -> list[dict[str, Any]]:
        merged_ev: list[dict[str, Any]] = []
        seen_keys: set[tuple[Any, ...]] = set()
        for src_list in (
            self._telemetry.recent(limit=_sched.RECENT_EVENTS_LIMIT, event_types=_sched.PRESS_EVENT_TYPES, now_ms=now_ms),
            vid.get("recent_events") or (),
            (img.get("recent_events") or ()) if img is not None else (),
        ):
            for ev in src_list:
                if not isinstance(ev, dict):
                    continue
                ev_type = str(ev.get("type", ""))
                tgt = ev.get("target") if isinstance(ev.get("target"), dict) else {}
                oid = tgt.get("order_id")
                if isinstance(oid, str) and oid and ev_type in ("priority_push", "priority_clear"):
                    k: tuple[Any, ...] = ("oid", ev_type, oid)
                else:
                    k = (int(ev.get("ts_ms", 0)), ev_type, str(ev.get("actor", "")), str(ev.get("detail", "")))
                if k not in seen_keys:
                    seen_keys.add(k)
                    merged_ev.append(ev)
        merged_ev.sort(key=lambda e: int(e.get("ts_ms", 0)), reverse=True)
        return merged_ev[: _sched.RECENT_EVENTS_LIMIT]

    @staticmethod
    def _merge_queue_priority_stack(vid: dict[str, Any], img: dict[str, Any] | None) -> list[dict[str, Any]]:
        merged_pstack: list[dict[str, Any]] = []
        seen_poids: set[str] = set()
        for p_item in list(vid.get("priority_stack") or ()) + list((img.get("priority_stack") or ()) if img is not None else ()):
            if not isinstance(p_item, dict):
                continue
            poid = str(p_item.get("order_id") or "")
            if poid and poid in seen_poids:
                continue
            if poid:
                seen_poids.add(poid)
            merged_pstack.append(p_item)
        return merged_pstack

    def _enrich_running_and_waiting_video(
        self, vid: dict[str, Any], ext: list[dict[str, Any]]
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], int]:
        now_vid = dict(vid["now"]) if isinstance(vid.get("now"), dict) else None
        if now_vid is not None and self._job_store is not None:
            wid = str(now_vid.get("work_id") or "")
            if wid:
                with self._job_store._lock:
                    for jrec in self._job_store._jobs.values():
                        if str(jrec.get("prompt_id") or "") == wid and jrec.get("status") in ("running", "cancelling"):
                            if jrec.get("max_steps"):
                                now_vid["step"] = int(jrec.get("step") or 0)
                                now_vid["max_steps"] = int(jrec.get("max_steps") or 0)
                            if jrec.get("stage"):
                                now_vid["stage"] = str(jrec["stage"])
                            break
        vid_waiting = list(vid.get("waiting") or [])
        vid_wait_total = int(vid.get("waiting_total") if vid.get("waiting_total") is not None else len(vid_waiting))
        if self._job_store is not None:
            active_ext_ids = {str(t.get("task_id") or "") for t in ext if isinstance(t, dict)}
            seen_wait_ids = {str(w.get("work_id") or "") for w in vid_waiting if isinstance(w, dict)}
            for p_ext in self._job_store.pending_external_jobs():
                p_wid = str(p_ext.get("work_id") or "")
                if p_wid and p_wid not in active_ext_ids and p_wid not in seen_wait_ids:
                    seen_wait_ids.add(p_wid)
                    vid_waiting.append(p_ext)
                    vid_wait_total += 1
        friend_pend = self._friend_comfy_pending()
        if friend_pend:
            seen_w = {str(w.get("work_id") or "") for w in vid_waiting if isinstance(w, dict)}
            if isinstance(now_vid, dict) and now_vid.get("work_id"):
                seen_w.add(str(now_vid["work_id"]))
            added = 0
            for fp in friend_pend:
                fwid = str(fp.get("work_id") or "")
                if fwid and fwid not in seen_w:
                    seen_w.add(fwid)
                    vid_waiting.append(fp)
                    added += 1
            vid_wait_total += added
        return now_vid, vid_waiting, vid_wait_total

    def get_unified_queue(self, *, slim: bool = False) -> dict[str, Any]:
        vid = self._comfy_sched_get()
        img = self._image_sched_get()
        ext = self._external.snapshot()
        now_ms = int(time.time() * _sched.MS_PER_SEC)

        v_tel = vid.get("telemetry") if isinstance(vid.get("telemetry"), dict) else None
        i_tel = img.get("telemetry") if isinstance(img, dict) and isinstance(img.get("telemetry"), dict) else None
        tel = _sched.merge_telemetry_summaries(self._telemetry.summary(now_ms=now_ms), v_tel, i_tel)
        tel["comfy_gate_active"] = bool(vid.get("gate_active", False))
        tel["image_scheduler_ok"] = img is not None
        tel["video_dispatched"] = (v_tel or {}).get("dispatched_by_kind_tenant", {})
        tel["image_dispatched"] = (i_tel or {}).get("dispatched_by_kind_tenant", {})
        tel["active_holds"] = (1 if vid.get("hold") else 0) + (1 if (img is not None and img.get("hold")) else 0)

        merged_tasks: list[dict[str, Any]] = []
        if not slim:
            arch_tasks = (
                self._telemetry.archive.recent_tasks(limit=_sched.RECENT_TASKS_LIMIT)
                if self._telemetry.archive is not None
                else None
            )
            merged_tasks = self._merge_recent_tasks(
                self._telemetry.recent_tasks(limit=_sched.RECENT_TASKS_LIMIT, now_ms=now_ms),
                vid.get("recent_tasks") if isinstance(vid, dict) else None,
                img.get("recent_tasks") if isinstance(img, dict) else None,
                arch_tasks,
            )

        now_vid, vid_waiting, vid_wait_total = self._enrich_running_and_waiting_video(vid, ext)
        waiting_images = (img.get("waiting") or []) if img is not None else []
        waiting_images_total = int(
            img.get("waiting_total")
            if (img is not None and img.get("waiting_total") is not None)
            else len(waiting_images)
        )
        return {
            "ok": True,
            "now": now_vid,
            "now_image": img.get("now") if img is not None else None,
            "waiting": vid_waiting,
            "waiting_total": vid_wait_total,
            "waiting_images": waiting_images,
            "waiting_images_total": waiting_images_total,
            "batches": self._merge_queue_batches(vid, img),
            "if_sent_now": vid.get("if_sent_now") or {},
            "priority_stack": self._merge_queue_priority_stack(vid, img),
            "paused_count": int(vid.get("paused_count") or 0) + int((img.get("paused_count") if img is not None else 0) or 0),
            "hold": vid.get("hold") or (img.get("hold") if img is not None else None),
            "external_tasks": ext,
            "recent_events": [] if slim else self._merge_queue_events(vid, img, now_ms),
            "recent_tasks": merged_tasks,
            "telemetry": tel,
            "hardware": self.hardware_snapshot(),
        }

    @staticmethod
    def _merge_recent_tasks(*lists: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[tuple[int, str, str]] = set()
        for src in lists:
            if not isinstance(src, list):
                continue
            for item in src:
                if not isinstance(item, dict):
                    continue
                k = (int(item.get("ts_ms") or 0), str(item.get("kind") or ""), str(item.get("work_id") or ""))
                if k in seen:
                    continue
                seen.add(k)
                out.append(dict(item))
        out.sort(key=lambda r: int(r.get("ts_ms") or 0), reverse=True)
        return out[: _sched.RECENT_TASKS_LIMIT]

    def get_telemetry(self, *, since_s: float | None = None, limit: int = TELEMETRY_DEFAULT_LIMIT) -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        since_ms = None if since_s is None else (now_ms - int(max(0.0, since_s) * 1000))
        cap = max(1, min(TELEMETRY_MAX_LIMIT, int(limit)))
        events = self._telemetry.recent(limit=cap, since_ms=since_ms, now_ms=now_ms)
        try:
            vid = self._comfy_sched_get()
            v_evs = vid.get("recent_events") or []
        except Exception:
            vid = None
            v_evs = []
        try:
            img = self._image_sched_get()
            i_evs = (img.get("recent_events") or []) if isinstance(img, dict) else []
        except Exception:
            img = None
            i_evs = []
        v_tel = vid.get("telemetry") if isinstance(vid, dict) and isinstance(vid.get("telemetry"), dict) else None
        i_tel = img.get("telemetry") if isinstance(img, dict) and isinstance(img.get("telemetry"), dict) else None
        tel = _sched.merge_telemetry_summaries(self._telemetry.summary(now_ms=now_ms), v_tel, i_tel)
        tel["comfy_gate_active"] = bool(vid.get("gate_active", False)) if isinstance(vid, dict) else False
        tel["image_scheduler_ok"] = img is not None
        arch_tasks = (
            self._telemetry.archive.recent_tasks(limit=_sched.RECENT_TASKS_LIMIT, since_ms=since_ms)
            if self._telemetry.archive is not None
            else None
        )
        recent_tasks = self._merge_recent_tasks(
            self._telemetry.recent_tasks(limit=_sched.RECENT_TASKS_LIMIT, since_ms=since_ms, now_ms=now_ms),
            vid.get("recent_tasks") if isinstance(vid, dict) else None,
            img.get("recent_tasks") if isinstance(img, dict) else None,
            arch_tasks,
        )
        return {
            "ok": True,
            "summary": tel,
            "events": events,
            "video_events": v_evs,
            "image_events": i_evs,
            "recent_tasks": recent_tasks,
        }

    def get_insights(self, *, days: int = _sched.DEFAULT_INSIGHTS_DAYS) -> dict[str, Any]:
        arch = self._telemetry.archive
        if arch is None:
            return {
                "ok": True,
                "window_days": max(1, min(_sched.MAX_INSIGHTS_DAYS, int(days))),
                "total_jobs": 0,
                "success_jobs": 0,
                "failed_jobs": 0,
                "cancelled_jobs": 0,
                "success_rate_pct": None,
                "busy_s": 0.0,
                "idle_s": 0.0,
                "switch_s": 0.0,
                "card_hours": 0.0,
                "utilization_pct": None,
                "switch_overhead_pct": 0.0,
                "wait_p50_s": None,
                "wait_p95_s": None,
                "wait_max_s": None,
                "est_median_abs_err_s": None,
                "by_tenant": {},
                "by_model": {},
                "thermal": {"max_temp_c": None, "avg_peak_power_w": None, "jobs_over_86c": 0, "jobs_over_90c": 0, "hottest_card": None},
                "stack_switches": {"count": 0, "total_switch_s": 0.0},
                "daily": [],
                "archive_rows_total": 0,
                "archive_bytes": 0,
            }
        return arch.insights(days=days)

    def apply_turn_action(self, actor: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action") or "").strip().lower()
        if action == "priority":
            t_tenant = _sched.validate_tag(payload.get("target_tenant"), "target_tenant")
            t_batch = _sched.validate_tag(payload.get("target_batch"), "target_batch")
            if t_tenant is None and t_batch is None:
                t_tenant = actor
            mode = str(payload.get("mode") or "cap").strip().lower()
            cap = payload.get("cap", _sched.DEFAULT_PRIORITY_CAP if mode == "cap" else None)
            ratio = payload.get("ratio", _sched.DEFAULT_RUSH_RATIO if mode == "rush" else None)
            if mode not in _sched.VALID_PRIORITY_MODES:
                raise _sched.BadSchedulerInputError(f"Invalid mode {mode!r}; expected 'cap', 'full', or 'rush'")
            if mode == "cap":
                cap = _sched.parse_int_range(cap, 1, _sched.MAX_PRIORITY_CAP, "cap")
            elif mode == "rush":
                ratio = _sched.parse_int_range(ratio, _sched.MIN_RUSH_RATIO, _sched.MAX_RUSH_RATIO, "ratio")
                if cap is not None:
                    cap = _sched.parse_int_range(cap, 1, _sched.MAX_PRIORITY_CAP, "cap")
            shared_oid = uuid.uuid4().hex[:ORDER_ID_HEX_CHARS]
            fwd: dict[str, Any] = {
                "action": "priority",
                "actor": actor,
                "target_tenant": t_tenant,
                "target_batch": t_batch,
                "mode": mode,
                "ratio": ratio,
                "order_id": shared_oid,
            }
            if cap is not None:
                fwd["cap"] = cap
            v_code, v_obj = self._comfy_sched_post(fwd)
            if v_code not in (HTTP_OK, HTTP_NOT_FOUND):
                return v_code, v_obj
            if v_code == HTTP_NOT_FOUND:
                fb_kw: dict[str, Any] = {
                    "target_tenant": t_tenant,
                    "target_batch": t_batch,
                    "mode": mode,
                    "ratio": ratio,
                    "order_id": shared_oid,
                }
                if cap is not None:
                    fb_kw["cap"] = cap
                self._fallback_sched.push_priority(actor, **fb_kw)
            self._image_sched_post(fwd)
            self._external.on_priority_pushed(actor=actor, reason=f"priority:{t_batch or t_tenant}")
            target_desc = f"batch={t_batch}" if t_batch else f"tenant={t_tenant}"
            mode_lbl = "full" if mode == "full" else (f"rush {ratio}:1" if mode == "rush" else f"cap={cap}")
            self._telemetry.record(
                "priority_push",
                actor=actor,
                target={
                    "order_id": shared_oid,
                    "target_tenant": t_tenant,
                    "target_batch": t_batch,
                    "mode": mode,
                    "cap": cap,
                    "ratio": ratio if mode == "rush" else None,
                },
                detail=f"Priority ({mode_lbl}) for {target_desc}",
            )
            self._wake.set()
            return HTTP_OK, self.get_unified_queue()

        if action == "clear":
            oid = _sched.validate_tag(payload.get("order_id"), "order_id")
            fwd = {"action": "clear", "actor": actor, "order_id": oid}
            v_code, v_obj = self._comfy_sched_post(fwd)
            if v_code not in (HTTP_OK, HTTP_NOT_FOUND):
                return v_code, v_obj
            if v_code == HTTP_NOT_FOUND:
                self._fallback_sched.clear_priority(actor, order_id=oid)
            self._image_sched_post(fwd)
            self._telemetry.record("priority_clear", actor=actor, target={"order_id": oid}, detail="Resumed normal turns")
            q_after = self.get_unified_queue()
            if not q_after.get("priority_stack"):
                if self._external.on_priority_cleared(actor=actor):
                    q_after["external_tasks"] = self._external.snapshot()
            self._wake.set()
            return HTTP_OK, q_after

        if action == "cancel":
            wid = _sched.validate_tag(payload.get("work_id"), "work_id", required=True)
            kind = str(payload.get("kind") or "video").strip().lower()
            if kind not in ("video", "image"):
                raise _sched.BadSchedulerInputError(f"Invalid kind {kind!r}")
            allowed = None if actor == _sched.OPERATOR else actor
            fwd = {"action": "cancel_if_present", "actor": actor, "work_id": wid, "allowed_tenant": allowed}
            if kind == "image":
                res = self._image_sched_post(fwd)
                if res is None:
                    return HTTP_BAD_GATEWAY, {"ok": False, "error": "Image scheduler is not answering"}
                code, obj = res
            else:
                code, obj = self._comfy_sched_post(fwd)
                if code == HTTP_NOT_FOUND:
                    q_fb = _api_attr("_http_get_json")(f"{self._cfg.comfy_url.rstrip('/')}/api/queue", SCHEDULER_HTTP_TIMEOUT_S)
                    found_state: str | None = None
                    for bucket, is_running in ((q_fb.get("queue_pending") or (), False), (q_fb.get("queue_running") or (), True)):
                        for it in bucket:
                            if isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[1]) == str(wid):
                                ex = it[COMFY_QUEUE_EXTRA_IDX] if len(it) >= COMFY_QUEUE_EXTRA_MIN_LEN and isinstance(it[COMFY_QUEUE_EXTRA_IDX], dict) else {}
                                item_tenant = str(ex.get(_sched.H3_TENANT_KEY) or _sched.OPERATOR)
                                if allowed is not None and item_tenant != allowed:
                                    raise _sched.SchedulerError("Cannot cancel another user's job")
                                if is_running and not bool(ex.get(_sched.H3_RESUMABLE_KEY, False)):
                                    raise _sched.SchedulerError("Cannot stop a non-resumable render in progress; waiting for it to finish")
                                found_state = "running" if is_running else "pending"
                    if found_state is None:
                        code, obj = HTTP_OK, {"cancel": {"outcome": "already_absent"}}
                    elif found_state == "pending":
                        _api_attr("_http_post_json")(
                            f"{self._cfg.comfy_url.rstrip('/')}/api/queue",
                            {"delete": [str(wid)]},
                            SCHEDULER_HTTP_TIMEOUT_S,
                        )
                        code, obj = HTTP_OK, {"cancel": {"outcome": "deleted_pending"}}
                    else:
                        _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(self._cfg.comfy_url, str(wid))
                        code, obj = HTTP_OK, {"cancel": {"outcome": "interrupted_running"}}
            if code != HTTP_OK:
                return code, obj
            outcome = (obj.get("cancel") or {}).get("outcome", "ok")
            self._telemetry.record("cancel_job", actor=actor, target={"kind": kind, "work_id": wid}, detail=str(outcome))
            out = self.get_unified_queue()
            out["cancel"] = obj.get("cancel")
            return HTTP_OK, out

        if action == "pause_external_task":
            tid = _sched.validate_tag(payload.get("task_id"), "task_id", required=True)
            assert tid is not None
            task_info = self._external.request_pause(tid, actor=actor, reason=f"pause_requested_by:{actor}")
            self._wake.set()
            out = self.get_unified_queue()
            out["task"] = task_info
            return HTTP_OK, out

        if action == "resume_external_task":
            tid = _sched.validate_tag(payload.get("task_id"), "task_id", required=True)
            assert tid is not None
            task_info = self._external.resume_task(tid, actor=actor)
            self._wake.set()
            out = self.get_unified_queue()
            out["task"] = task_info
            return HTTP_OK, out

        raise _sched.BadSchedulerInputError(f"Unknown action {action!r}")

    def metrics_summary(self) -> dict[str, Any]:
        return {
            "comfy_gate_active": bool(self._last_gate_ok),
            "image_scheduler_ok": bool(self._last_image_ok),
            "external_tasks_active": len(self._external.snapshot()),
        }
