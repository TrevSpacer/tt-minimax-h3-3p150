#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_seedvr2_api.py -- Core-Adapter gateway runner for SeedVR2-7B 2K video upscaling on 4x P150.

Bridges h3_video_api.py (:8197, mode="seedvr2_7b") to Wave 5 h3_seedvr2_job.run_seedvr2_job and
h3_upscale.{probe_video_meta, plan_seedvr2_tp4_chunks, blend_temporal_chunks, fuse_video_files}
with zero circular imports, caller-aware :8188 self-deadlock exemption, arbitrary frame padding
to 1 (mod 4), 4-card temporal chunking for clips >= 85f, and unconditional NVMe workdir cleanup.
"""
from __future__ import annotations

import fcntl
import hmac
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request
import uuid

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import h3_seedvr2_job as sv2_job  # noqa: E402
import h3_upscale as up  # noqa: E402

# ---- Constants (Rule 2a) -------------------------------------------------------------------------
SEEDVR2_API_MAX_FRAMES = 360
SEEDVR2_MIN_SRC_DIM = 16
SEEDVR2_MAX_FPS = 240.0
SEEDVR2_API_MAX_W = 2560
SEEDVR2_API_MAX_H = 1440
SEEDVR2_API_MAX_SIDE = SEEDVR2_API_MAX_W
SEEDVR2_API_MAX_AREA = SEEDVR2_API_MAX_W * SEEDVR2_API_MAX_H
SEEDVR2_API_DEFAULT_W = 1920
SEEDVR2_API_DEFAULT_H = 1056
SEEDVR2_LOCK_FILENAME = "seedvr2.lock"
SEEDVR2_LOCK_FILE_MODE = 0o600
SEEDVR2_BATCH_MAX_CLIPS = 256
SEEDVR2_BATCH_POLL_S = 0.25
SEEDVR2_BATCH_JOIN_TIMEOUT_S = 60.0
SEEDVR2_BATCH_WINDOW_SIZE = 16
SEEDVR2_BATCH_MAX_REMOTE_GIB = 24.0
SEEDVR2_QC_ROUND_DIGITS = 3
SEEDVR2_QC_MAX_FAILURES = 4
SEEDVR2_WORK_UUID_CHARS = 8
TT_USDU_MAX_FRAMES = 243
TT_USDU_FRAME_GRID_BASE = 5
TT_USDU_FRAME_GRID_STEP = 17
TT_USDU_DEFAULT_TILE_W = 1024
TT_USDU_DEFAULT_TILE_H = 576
TT_USDU_DEFAULT_TILE_PADDING = 128
TT_USDU_DEFAULT_DENOISE = 0.28
TT_USDU_DEFAULT_STEPS = 5
TT_USDU_DEFAULT_CFG_VIDEO = 1.0
TT_USDU_DEFAULT_SHIFT_VIDEO = 5.0
TT_USDU_ENCODE_CRF = 14
TT_USDU_AUDIO_BITRATE = "192k"
FFMPEG_STDERR_TAIL_CHARS = 300
SEEDVR2_OUT_SUFFIX = "_seedvr2_2k.mp4"
USDU_OUT_SUFFIX = "_usdu_2k.mp4"
TT_USDU_MIN_DIM = 256
MANIFEST_FILE_MODE = 0o644
MANIFEST_NONCE_CHARS = 8
FFMPEG_WAIT_TIMEOUT_S = 180.0
SEEDVR2_BATCH_COMFY_URL = "http://127.0.0.1:8188"
SEEDVR2_BATCH_FRIEND_URL = ""
SEEDVR2_BATCH_GATEWAY_URL = "http://127.0.0.1:8197"
SEEDVR2_BATCH_IMAGE_URL = "http://127.0.0.1:8199"
BATCH_ALLOWED_ROOTS: tuple[Path, ...] = (
    Path("./output"),
    Path("/mnt/storage/Video-review"),
    Path("./input"),
    Path("./output"),
)
HTTP_BAD_REQUEST = 400
HTTP_LOCKED = 423
HTTP_INTERNAL_ERROR = 500
SEEDVR2_API_MAX_OUT_BYTES = 256 * 1024 * 1024
SEEDVR2_VALID_FUSIONS = frozenset({"adaptive", "tone-lock", "raw"})
SEEDVR2_VALID_BIT_DEPTHS = frozenset({8, 10})
SEEDVR2_DEFAULT_FUSION = "adaptive"
SEEDVR2_DEFAULT_BIT_DEPTH = 8
SEEDVR2_DEFAULT_SEED = 666
SEEDVR2_MAX_GRAIN_SIGMA = 6.0
SEEDVR2_FRAME_MOD = 4
SEEDVR2_FRAME_REM = 1
RGB_CHANNELS = 3

SEEDVR2_STAGE_MAX_STEPS = 6
SEEDVR2_STEP_WAIT = 0
SEEDVR2_STEP_PREP = 1
SEEDVR2_STEP_ENCODE = 2
SEEDVR2_STEP_DIT = 3
SEEDVR2_STEP_DECODE = 4
SEEDVR2_STEP_FUSE = 5
SEEDVR2_STEP_DONE = 6

SEEDVR2_LOCK_POLL_S = 0.5
SEEDVR2_IDLE_POLL_S = 2.0
SEEDVR2_IDLE_WAIT_DEFAULT_S = 600.0
SEEDVR2_HTTP_PROBE_TIMEOUT_S = 3.0
SEEDVR2_DECODE_POLL_S = 0.25
SEEDVR2_DECODE_TIMEOUT_S = 180.0
SEEDVR2_STREAM_COPY_CHUNK = 4 * 1024 * 1024
SEEDVR2_MAX_LOCK_FILE_BYTES = 8192
SEEDVR2_WORKDIR_MODE = 0o700
SEEDVR2_WORKDIR_PREFIX = "sv2api-"
SEEDVR2_JOB_ID_MAX_CHARS = 16
SEEDVR2_ORPHAN_MIN_AGE_S = 3600.0
SEEDVR2_DEFAULT_WORK_ROOT = Path.home() / ".cache" / "h3_seedvr2_api"
SEEDVR2_DEFAULT_SCHEDULER_URL = "http://127.0.0.1:8197"
SEEDVR2_CARDS = 4
REQUIRED_SEEDVR2_SCRIPTS = (
    "h3_seedvr2_tp4.py",
    "h3_seedvr2_vae_fast.py",
    "h3_seedvr2_kernels.py",
    "h3_weight_cache.py",
)

_SEEDVR2_EXEC_LOCK = threading.Lock()


class SeedVR2ApiError(Exception):
    """Domain error for gateway SeedVR2-7B validation, lock refusal, or pipeline failure."""

    def __init__(self, message: str, *, status_code: int = HTTP_BAD_REQUEST) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


SeedVR2CancelledError = sv2_job.SeedVR2CancelledError


def pad_frames_mod4(frames: int) -> int:
    """Validate 1..SEEDVR2_API_MAX_FRAMES and return smallest N >= frames with N == 1 (mod 4)."""
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise SeedVR2ApiError(f"SeedVR2 requires positive int frame count, got {frames!r}")
    if frames > SEEDVR2_API_MAX_FRAMES:
        raise SeedVR2ApiError(
            f"Input clip has {frames} frames, exceeding ComfyUI SeedVR2 limit ({SEEDVR2_API_MAX_FRAMES}f / 15s); "
            "use `h3 upscale --batch` for longer films"
        )
    rem = (SEEDVR2_FRAME_REM - frames) % SEEDVR2_FRAME_MOD
    return int(frames + rem)


def _read_stack_lock_safe(lock_file: Path) -> tuple[bool, str]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(lock_file), flags)
    except FileNotFoundError:
        return False, ""
    except OSError as exc:
        return True, f"unreadable lock ({exc})"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > SEEDVR2_MAX_LOCK_FILE_BYTES:
            return True, "operator lock"
        raw = os.read(fd, SEEDVR2_MAX_LOCK_FILE_BYTES).decode("utf-8", errors="replace").strip()
        if raw.startswith("{"):
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict) and obj.get("reason"):
                    return True, str(obj["reason"]).strip()
            except ValueError:
                pass
        return True, (raw.splitlines()[0].strip() if raw else "operator lock")
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _default_http_get_json(url: str, timeout_s: float) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        try:
            raise
        finally:
            exc.close()
    obj = json.loads(raw) if raw.strip() else {}
    return obj if isinstance(obj, dict) else {}


def check_seedvr2_cards_idle(
    *,
    comfy_url: str,
    image_backend_url: str,
    stack_lock_file: Path,
    owner_authed: bool,
    caller_prompt_id: str | None,
    has_other_running_jobs_fn: Callable[[], bool],
    is_stack_switching_fn: Callable[[], bool],
    has_external_card_holder_fn: Callable[[], bool] = lambda: False,
    http_get_fn: Callable[[str, float], dict[str, Any]] = _default_http_get_json,
) -> bool:
    """Return True iff host cards are safe to claim for SeedVR2 (exempting owner's own sole :8188 prompt)."""
    if is_stack_switching_fn() or has_other_running_jobs_fn() or has_external_card_holder_fn():
        return False

    locked, lock_reason = _read_stack_lock_safe(stack_lock_file)
    if locked:
        raise SeedVR2ApiError(f"Stack locked by operator: {lock_reason}", status_code=HTTP_LOCKED)

    if image_backend_url:
        try:
            h_obj = http_get_fn(f"{image_backend_url.rstrip('/')}/health", SEEDVR2_HTTP_PROBE_TIMEOUT_S)
            if bool(h_obj.get("busy")) or int(h_obj.get("queue_depth") or 0) > 0:
                return False
        except ConnectionRefusedError:
            pass
        except urllib.error.URLError as exc:
            if not isinstance(exc.reason, ConnectionRefusedError):
                return False
        except Exception:
            return False

    if comfy_url:
        try:
            q_obj = http_get_fn(f"{comfy_url.rstrip('/')}/api/queue", SEEDVR2_HTTP_PROBE_TIMEOUT_S)
        except Exception:
            return False
        running = q_obj.get("queue_running") or []
        pending = q_obj.get("queue_pending") or []
        if running:
            self_exempt = False
            if owner_authed and caller_prompt_id and len(running) == 1:
                item0 = running[0]
                run_pid = (
                    item0[1]
                    if isinstance(item0, (list, tuple)) and len(item0) >= 2 and isinstance(item0[1], str)
                    else ""
                )
                if run_pid and hmac.compare_digest(run_pid, caller_prompt_id):
                    self_exempt = True
            if not self_exempt:
                return False
        elif pending:
            return False

    return True


def wait_for_seedvr2_cards_idle(
    check_fn: Callable[[], bool],
    *,
    timeout_s: float = SEEDVR2_IDLE_WAIT_DEFAULT_S,
    poll_s: float = SEEDVR2_IDLE_POLL_S,
    cancel_event: threading.Event | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """Wait cooperatively until host cards are idle, honouring cancel_event and timeout."""
    deadline = time.monotonic() + max(1.0, float(timeout_s))
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise SeedVR2CancelledError("SeedVR2 cancelled while waiting for cards")
        if check_fn():
            return True
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting {timeout_s:.0f}s for host cards to become idle for SeedVR2")
        sleep_fn(poll_s)


def sweep_orphan_workdirs(
    work_root: Path,
    *,
    min_age_s: float = SEEDVR2_ORPHAN_MIN_AGE_S,
    exclude_name: str | None = None,
) -> int:
    """Remove stale sv2api-* workdirs left behind by crashes (never follows symlinks)."""
    if not work_root.is_dir() or work_root.is_symlink():
        return 0
    now = time.time()
    removed = 0
    for child in sorted(work_root.iterdir()):
        if not child.name.startswith(SEEDVR2_WORKDIR_PREFIX) or child.is_symlink() or not child.is_dir():
            continue
        if exclude_name and child.name == exclude_name:
            continue
        try:
            age_s = now - child.stat().st_mtime
            if age_s >= min_age_s:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


def decode_and_pad_raw_rgb24(
    src_mp4: Path,
    raw_out: Path,
    width: int,
    height: int,
    orig_frames: int,
    pad_frames: int,
    *,
    cancel_event: threading.Event | None = None,
) -> None:
    """Decode src_mp4 to raw RGB24 and repeat the final frame (0..3x) to reach pad_frames == 1 (mod 4)."""
    if src_mp4.is_symlink() or raw_out.is_symlink():
        raise SeedVR2ApiError("refusing symlink during SeedVR2 raw decode")
    frame_bytes = int(width) * int(height) * RGB_CHANNELS
    expected_orig = int(orig_frames) * frame_bytes
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
        "-i", str(src_mp4),
        "-frames:v", str(orig_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        str(raw_out),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + SEEDVR2_DECODE_TIMEOUT_S
    stderr_s = ""
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise SeedVR2CancelledError("SeedVR2 cancelled during input decode")
            if time.monotonic() >= deadline:
                proc.kill()
                proc.wait()
                raise TimeoutError(f"ffmpeg input decode timed out after {SEEDVR2_DECODE_TIMEOUT_S:.0f}s")
            try:
                _, stderr_s = proc.communicate(timeout=SEEDVR2_DECODE_POLL_S)
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass
    if proc.returncode != 0 or not raw_out.is_file():
        raise SeedVR2ApiError(f"ffmpeg decode failed (rc={proc.returncode}): {stderr_s.strip()}", status_code=HTTP_INTERNAL_ERROR)
    got_bytes = raw_out.stat().st_size
    if got_bytes < frame_bytes or (got_bytes % frame_bytes) != 0:
        raise SeedVR2ApiError(f"decoded raw size {got_bytes} B misaligned with frame size {frame_bytes} B")
    actual_frames = got_bytes // frame_bytes
    if actual_frames < orig_frames:
        # Pad short container metadata up to pad_frames cleanly using the final decoded frame
        need_pad = pad_frames - actual_frames
    elif got_bytes > expected_orig:
        with open(raw_out, "r+b") as fh:
            fh.truncate(expected_orig)
        need_pad = pad_frames - orig_frames
    else:
        need_pad = pad_frames - orig_frames
    if need_pad > 0:
        with open(raw_out, "r+b") as fh:
            fh.seek(-frame_bytes, os.SEEK_END)
            last_frame = fh.read(frame_bytes)
            if len(last_frame) != frame_bytes:
                raise SeedVR2ApiError("failed to read final frame for mod-4 padding")
            fh.seek(0, os.SEEK_END)
            for _ in range(need_pad):
                fh.write(last_frame)


def _slice_raw_chunks(
    full_raw: Path,
    work_dir: Path,
    chunks: list[tuple[int, int]],
    src_w: int,
    src_h: int,
) -> list[str]:
    """Slice full padded RGB24 video into per-chunk raw files in O(1) RAM."""
    frame_bytes = int(src_w) * int(src_h) * RGB_CHANNELS
    if len(chunks) == 1 and chunks[0][0] == 0:
        dst = work_dir / "raw_c0.rgb"
        os.replace(full_raw, dst)
        return [dst.name]
    raw_names: list[str] = []
    with open(full_raw, "rb") as src_f:
        for idx, (s_f, e_f) in enumerate(chunks):
            out_name = f"raw_c{idx}.rgb"
            dst = work_dir / out_name
            src_f.seek(int(s_f) * frame_bytes)
            rem = int(e_f - s_f) * frame_bytes
            with open(dst, "wb") as out_f:
                while rem > 0:
                    buf = src_f.read(min(SEEDVR2_STREAM_COPY_CHUNK, rem))
                    if not buf:
                        raise SeedVR2ApiError(f"truncated raw video slicing chunk {idx}")
                    out_f.write(buf)
                    rem -= len(buf)
            raw_names.append(out_name)
    full_raw.unlink(missing_ok=True)
    return raw_names


def _stage_seedvr2_scripts(scripts_dir: Path, work_dir: Path) -> None:
    if scripts_dir.is_symlink() or not scripts_dir.is_dir():
        raise SeedVR2ApiError(f"SeedVR2 scripts directory invalid: {scripts_dir}")
    for fname in REQUIRED_SEEDVR2_SCRIPTS:
        src = scripts_dir / fname
        if src.is_symlink() or not src.is_file():
            raise SeedVR2ApiError(f"Required Wave 5 SeedVR2 script missing or symlink: {src}")
        dst = work_dir / fname
        if dst.is_symlink():
            raise SeedVR2ApiError(f"Refusing symlink script destination: {dst}")
        shutil.copyfile(src, dst)


def _map_stage_to_progress(stage_text: str) -> tuple[int, str]:
    low = str(stage_text or "").strip().lower()
    if "paused" in low:
        return SEEDVR2_STEP_WAIT, f"SeedVR2 Paused ({stage_text})"
    if "resum" in low:
        return SEEDVR2_STEP_ENCODE, "SeedVR2 Resuming on 4x P150"
    if low.startswith("encode"):
        return SEEDVR2_STEP_ENCODE, "SeedVR2 VAE Encode (4x P150)"
    if low.startswith("dit"):
        return SEEDVR2_STEP_DIT, "SeedVR2 7B DiT (4x P150 TP=4)"
    if low.startswith("decode"):
        return SEEDVR2_STEP_DECODE, "SeedVR2 VAE Decode (4x P150)"
    return SEEDVR2_STEP_PREP, f"SeedVR2 ({stage_text})"


def _reject_any_symlink_ancestor(path: Path, label: str) -> None:
    """Reject symlinks at path or ANY ancestor directory BEFORE .resolve() (CWE-22/CWE-59)."""
    cur = path
    while True:
        if cur.is_symlink():
            raise SeedVR2ApiError(f"Refusing symlink in {label}: {cur}")
        if cur.parent == cur:
            break
        cur = cur.parent


def _acquire_exec_lock(
    work_root: Path,
    cancel_event: threading.Event | None,
    on_progress: Callable[[int | None, int | None, str | None], None] | None,
    deadline: float,
) -> int:
    """Acquire process-local lock + shared OS flock(work_root/seedvr2.lock) across :8197 and :8188."""
    notified = False
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise SeedVR2CancelledError("SeedVR2 cancelled while queued behind active SeedVR2 job")
        if _SEEDVR2_EXEC_LOCK.acquire(timeout=SEEDVR2_LOCK_POLL_S):
            break
        if not notified and on_progress is not None:
            on_progress(SEEDVR2_STEP_WAIT, SEEDVR2_STAGE_MAX_STEPS, "Waiting for Active SeedVR2 Job")
            notified = True
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for active SeedVR2 job to finish")

    lock_path = work_root / SEEDVR2_LOCK_FILENAME
    fd = -1
    try:
        if lock_path.is_symlink():
            raise SeedVR2ApiError(f"Refusing symlink SeedVR2 lock file: {lock_path}")
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(lock_path), flags, SEEDVR2_LOCK_FILE_MODE)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SeedVR2ApiError(f"SeedVR2 lock path is not a regular file: {lock_path}")
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise SeedVR2CancelledError("SeedVR2 cancelled while waiting on cross-process SeedVR2 lock")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                if not notified and on_progress is not None:
                    on_progress(SEEDVR2_STEP_WAIT, SEEDVR2_STAGE_MAX_STEPS, "Waiting for Active SeedVR2 Job")
                    notified = True
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for cross-process SeedVR2 lock")
                time.sleep(SEEDVR2_LOCK_POLL_S)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        _SEEDVR2_EXEC_LOCK.release()
        raise


def _release_exec_lock(lock_fd: int) -> None:
    try:
        if lock_fd >= 0:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(lock_fd)
            except OSError:
                pass
    finally:
        _SEEDVR2_EXEC_LOCK.release()


def _acquire_exec_lock_when_idle(
    work_root: Path,
    check_idle_fn: Callable[[], bool],
    *,
    cancel_event: threading.Event | None,
    on_progress: Callable[[int | None, int | None, str | None], None] | None,
    deadline: float,
) -> int:
    """Acquire exclusive cross-process SeedVR2 lock ONLY when cards are idle (eliminates AB-BA flock/:8188 deadlock)."""
    notified_wait = False
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise SeedVR2CancelledError("SeedVR2 cancelled while waiting for cards")
        lock_fd = _acquire_exec_lock(work_root, cancel_event, on_progress, deadline)
        try:
            if check_idle_fn():
                return lock_fd
        except BaseException:
            _release_exec_lock(lock_fd)
            raise
        _release_exec_lock(lock_fd)
        if not notified_wait and on_progress is not None:
            on_progress(SEEDVR2_STEP_WAIT, SEEDVR2_STAGE_MAX_STEPS, "Waiting for Cards")
            notified_wait = True
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for host cards to become idle for SeedVR2")
        time.sleep(SEEDVR2_IDLE_POLL_S)


def _validate_normalize_lufs(normalize_lufs: Any) -> float:
    if (
        isinstance(normalize_lufs, bool)
        or not math.isfinite(float(normalize_lufs))
        or (
            float(normalize_lufs) != 0.0
            and not (up.MIN_NORMALIZE_LUFS <= float(normalize_lufs) <= up.LOUDNORM_MAX_LUFS)
        )
    ):
        raise SeedVR2ApiError(
            f"normalize_lufs must be 0.0 (off) or finite in [{up.MIN_NORMALIZE_LUFS}, {up.LOUDNORM_MAX_LUFS}] "
            f"(ffmpeg loudnorm requires I <= -5.0), got {normalize_lufs!r}"
        )
    return float(normalize_lufs)


def _validate_grain_sigma(grain_sigma: Any) -> float:
    if (
        isinstance(grain_sigma, bool)
        or not isinstance(grain_sigma, (int, float))
        or not math.isfinite(float(grain_sigma))
        or not (0.0 <= float(grain_sigma) <= SEEDVR2_MAX_GRAIN_SIGMA)
    ):
        raise SeedVR2ApiError(
            f"grain_sigma must be finite in [0.0, {SEEDVR2_MAX_GRAIN_SIGMA}], got {grain_sigma!r}"
        )
    return float(grain_sigma)


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SeedVR2ApiError(f"seed must be an integer, got {seed!r}")
    return int(seed)


def _dedup_output_filename(stem: str, jid: str, suffix: str, seen_lower: set[str]) -> str:
    """Produce a case-insensitively unique output filename under multi-way stem collisions."""
    cand = f"{stem}{suffix}"
    coll_n = 0
    while cand.lower() in seen_lower:
        tag = jid if coll_n == 0 else f"{jid}_{coll_n}"
        cand = f"{stem}_{tag}{suffix}"
        coll_n += 1
    seen_lower.add(cand.lower())
    return cand


def _summarize_qc_gates(
    mp4_path: Path,
    *,
    has_audio: bool,
    audio_sample_rate: int | None,
) -> tuple[bool | None, dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Run report-only Frame + Audio QC gates, stripping per_frame so X-H3-Metrics stays <= 4096 B."""
    try:
        fg_full, ag_full = up._run_qc_gates(
            mp4_path,
            expect_audio=bool(has_audio),
            expected_sample_rate=audio_sample_rate,
        )
        fg_slim = {
            "passed": bool(fg_full.get("passed")),
            "max_p16": round(float(fg_full.get("max_p16") or 0.0), SEEDVR2_QC_ROUND_DIGITS),
            "max_p8": round(float(fg_full.get("max_p8") or 0.0), SEEDVR2_QC_ROUND_DIGITS),
            "failures": list(fg_full.get("failures") or ())[:SEEDVR2_QC_MAX_FAILURES],
        }
        ag_slim = (
            {
                "passed": bool(ag_full.get("passed")),
                "sample_rate": ag_full.get("sample_rate"),
                "failures": list(ag_full.get("failures") or ())[:SEEDVR2_QC_MAX_FAILURES],
            }
            if ag_full is not None
            else None
        )
        passed = bool(fg_slim["passed"]) and (ag_slim is None or bool(ag_slim["passed"]))
        return passed, fg_slim, ag_slim, None
    except Exception as exc:
        return None, None, None, f"{type(exc).__name__}: {exc}"


def _callable_accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def run_seedvr2_api_job(
    source_mp4: Path,
    *,
    job_id: str,
    width: int = SEEDVR2_API_DEFAULT_W,
    height: int = SEEDVR2_API_DEFAULT_H,
    resolution_preset: str = "custom",
    fusion: str = SEEDVR2_DEFAULT_FUSION,
    bit_depth: int = SEEDVR2_DEFAULT_BIT_DEPTH,
    grain_sigma: float = 0.0,
    seed: int = SEEDVR2_DEFAULT_SEED,
    quality_gate: bool = False,
    normalize_lufs: float = 0.0,
    owner: str = "operator",
    owner_authed: bool = False,
    caller_prompt_id: str | None = None,
    comfy_url: str = "",
    image_backend_url: str = "",
    stack_lock_file: Path = Path("./tt_minimax_h3/h3_stack.lock"),
    scheduler_url: str | None = SEEDVR2_DEFAULT_SCHEDULER_URL,
    has_other_running_jobs_fn: Callable[[], bool] = lambda: False,
    is_stack_switching_fn: Callable[[], bool] = lambda: False,
    has_external_card_holder_fn: Callable[[], bool] = lambda: False,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int | None, int | None, str | None], None] | None = None,
    timeout_s: float = SEEDVR2_IDLE_WAIT_DEFAULT_S,
    work_root: Path | None = None,
    scripts_dir: Path | None = None,
    wait_idle_fn: Callable[[], bool] | None = None,
    probe_fn: Callable[[Path], dict[str, Any]] | None = None,
    decode_raw_fn: Callable[[Path, Path, int, int, int, int], None] | None = None,
    run_job_fn: Callable[..., dict[str, Any]] | None = None,
    fuse_fn: Callable[..., int] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Run one standalone 4x P150 SeedVR2-7B 2K video upscale job with cooperative pause/resume & cleanup."""
    if fusion not in SEEDVR2_VALID_FUSIONS:
        raise SeedVR2ApiError(f"Unsupported fusion {fusion!r}; expected one of {sorted(SEEDVR2_VALID_FUSIONS)}")
    if bit_depth not in SEEDVR2_VALID_BIT_DEPTHS:
        raise SeedVR2ApiError(f"Unsupported bit_depth {bit_depth!r}; expected 8 or 10")
    grain_sigma = _validate_grain_sigma(grain_sigma)
    seed = _validate_seed(seed)
    _validate_normalize_lufs(normalize_lufs)
    preset_key = str(resolution_preset or "custom").strip().lower()
    if preset_key not in up.UPSCALE_PRESET_KEYS:
        raise SeedVR2ApiError(
            f"Unsupported resolution_preset {resolution_preset!r}; expected one of {sorted(up.UPSCALE_PRESET_KEYS)}"
        )
    if preset_key == "custom":
        try:
            up.validate_upscale_area(
                int(width),
                int(height),
                max_side=SEEDVR2_API_MAX_SIDE,
                max_area=SEEDVR2_API_MAX_AREA,
                align=up.DIM_ALIGN,
            )
        except up.UpscaleError as exc:
            raise SeedVR2ApiError(str(exc)) from exc
    if source_mp4.is_symlink() or not source_mp4.is_file():
        raise SeedVR2ApiError(f"Invalid or symlinked source video: {source_mp4}")

    t0 = time.perf_counter()
    deadline = time.monotonic() + max(1.0, float(timeout_s))
    raw_root = work_root if work_root is not None else SEEDVR2_DEFAULT_WORK_ROOT
    _reject_any_symlink_ancestor(raw_root, "work_root")
    root = raw_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, SEEDVR2_WORKDIR_MODE)

    clean_jid = "".join(ch for ch in str(job_id) if ch.isalnum())[:SEEDVR2_JOB_ID_MAX_CHARS] or "job"
    raw_work_dir = root / f"{SEEDVR2_WORKDIR_PREFIX}{clean_jid}"
    if raw_work_dir.is_symlink():
        raise SeedVR2ApiError(f"Refusing symlink work_dir: {raw_work_dir}")
    work_dir = raw_work_dir.resolve()
    if not work_dir.is_relative_to(root):
        raise SeedVR2ApiError(f"Refusing unsafe work_dir outside {root}: {work_dir}")

    def _emit(step: int, stage: str) -> None:
        if on_progress is not None:
            on_progress(step, SEEDVR2_STAGE_MAX_STEPS, stage)

    lock_fd = -1
    try:
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(mode=SEEDVR2_WORKDIR_MODE, parents=False, exist_ok=False)
        os.chmod(work_dir, SEEDVR2_WORKDIR_MODE)

        _stage_seedvr2_scripts(scripts_dir if scripts_dir is not None else TOOLS_DIR, work_dir)
        local_src = work_dir / "source_clip.mp4"
        shutil.copyfile(source_mp4, local_src)

        _emit(SEEDVR2_STEP_PREP, "SeedVR2 Prep (CPU)")
        meta = (probe_fn or up.probe_video_meta)(local_src)
        src_w, src_h = int(meta["width"]), int(meta["height"])
        if not (
            SEEDVR2_MIN_SRC_DIM <= src_w <= SEEDVR2_API_MAX_SIDE
            and SEEDVR2_MIN_SRC_DIM <= src_h <= SEEDVR2_API_MAX_SIDE
            and (src_w * src_h) <= SEEDVR2_API_MAX_AREA
        ):
            raise SeedVR2ApiError(
                f"Input video resolution {src_w}x{src_h} exceeds SeedVR2 bounds "
                f"(side<={SEEDVR2_API_MAX_SIDE}, area<={SEEDVR2_API_MAX_AREA})"
            )
        try:
            target_w, target_h = up.resolve_upscale_dims(
                src_w,
                src_h,
                preset=preset_key,
                width=int(width),
                height=int(height),
                max_side=SEEDVR2_API_MAX_SIDE,
                max_area=SEEDVR2_API_MAX_AREA,
                align=(up.DIM_ALIGN if preset_key == "custom" else up.UPSCALE_PRESET_ALIGN),
            )
        except up.UpscaleError as exc:
            raise SeedVR2ApiError(str(exc)) from exc
        orig_frames = int(meta["frames"])
        fps = float(meta.get("fps") or 24.0)
        if not math.isfinite(fps) or not (0.0 < fps <= SEEDVR2_MAX_FPS):
            raise SeedVR2ApiError(f"Invalid input video fps {fps!r}")
        has_audio = bool(meta.get("has_audio", False))
        audio_sr = meta.get("audio_sample_rate")
        pad_frames = pad_frames_mod4(orig_frames)

        full_raw = work_dir / "full_padded.rgb"
        if decode_raw_fn is not None:
            decode_raw_fn(local_src, full_raw, src_w, src_h, orig_frames, pad_frames)
        else:
            decode_and_pad_raw_rgb24(
                local_src, full_raw, src_w, src_h, orig_frames, pad_frames, cancel_event=cancel_event
            )

        chunks = up.plan_seedvr2_tp4_chunks(pad_frames, SEEDVR2_CARDS)
        raw_names = _slice_raw_chunks(full_raw, work_dir, chunks, src_w, src_h)
        jobs_spec = [
            {
                "job_id": f"c{idx:02d}",
                "raw_name": raw_names[idx],
                "out_name": f"out_c{idx:02d}.rgb",
                "src_w": src_w,
                "src_h": src_h,
                "frames": int(e_f - s_f),
                "res_w": int(target_w),
                "res_h": int(target_h),
            }
            for idx, (s_f, e_f) in enumerate(chunks)
        ]

        _emit(SEEDVR2_STEP_WAIT, "Waiting for Cards")
        if wait_idle_fn is not None:
            check_idle_for_job = wait_idle_fn
        else:
            def _check_idle_now() -> bool:
                return check_seedvr2_cards_idle(
                    comfy_url=comfy_url,
                    image_backend_url=image_backend_url,
                    stack_lock_file=stack_lock_file,
                    owner_authed=owner_authed,
                    caller_prompt_id=caller_prompt_id,
                    has_other_running_jobs_fn=has_other_running_jobs_fn,
                    is_stack_switching_fn=is_stack_switching_fn,
                    has_external_card_holder_fn=has_external_card_holder_fn,
                )

            check_idle_for_job = _check_idle_now

        lock_fd = _acquire_exec_lock_when_idle(
            root,
            check_idle_for_job,
            cancel_event=cancel_event,
            on_progress=on_progress,
            deadline=deadline,
        )
        sweep_orphan_workdirs(root, exclude_name=work_dir.name)

        # :8188-pinned owner prompts hold ComfyUI's single PromptExecutor thread -> resumable=False prevents 3-way deadlock
        is_comfy_pinned = bool(owner_authed and caller_prompt_id)
        spec = {
            "work_dir": str(work_dir),
            "mode": "tp4-resident",
            "backend": "seedvr2-7b",
            "tenant": str(owner),
            "model": "seedvr2_7b",
            "api_job_id": clean_jid,
            "cards": SEEDVR2_CARDS,
            "weight_dtype": "bf16",
            "oncard_gather": True,
            "fast_vae": True,
            "minimal_matmul": True,
            "gc_intermediates": True,
            "seed": int(seed),
            "resumable": not is_comfy_pinned,
            "scheduler_url": scheduler_url,
            "task_name": f"SeedVR2-7B 2K ({owner}, {orig_frames}f {target_w}x{target_h})",
            "jobs": jobs_spec,
        }

        def _on_stage(stage_txt: str) -> None:
            stp, label = _map_stage_to_progress(stage_txt)
            _emit(stp, label)

        out_mp4 = work_dir / "upscaled_2k.mp4"
        fuse_state: dict[str, Any] = {
            "done": False,
            "written": 0,
            "qc_passed": None,
            "fg_slim": None,
            "ag_slim": None,
            "qc_err": None,
        }

        def _do_blend_and_fuse() -> None:
            if fuse_state["done"]:
                return
            if cancel_event is not None and cancel_event.is_set():
                raise SeedVR2CancelledError("SeedVR2 cancelled before fusion")
            _emit(SEEDVR2_STEP_FUSE, "SeedVR2 Detail Fusion & MP4 Encode")
            if len(chunks) == 1:
                raw_sr = work_dir / jobs_spec[0]["out_name"]
                if raw_sr.is_symlink():
                    raise SeedVR2ApiError(f"Refusing symlink chunk output: {raw_sr}", status_code=HTTP_INTERNAL_ERROR)
                sr_full = raw_sr.resolve()
                if not sr_full.is_relative_to(work_dir):
                    raise SeedVR2ApiError(f"Refusing unsafe chunk output path: {sr_full}", status_code=HTTP_INTERNAL_ERROR)
            else:
                sr_full = (work_dir / "sr_blended.rgb").resolve()
                chunk_outs = []
                for jb in jobs_spec:
                    raw_cp = work_dir / jb["out_name"]
                    if raw_cp.is_symlink():
                        raise SeedVR2ApiError(f"Refusing symlink chunk output: {raw_cp}", status_code=HTTP_INTERNAL_ERROR)
                    cp = raw_cp.resolve()
                    if not cp.is_relative_to(work_dir):
                        raise SeedVR2ApiError(f"Refusing unsafe chunk output path: {cp}", status_code=HTTP_INTERNAL_ERROR)
                    chunk_outs.append(cp)
                up.blend_temporal_chunks(chunk_outs, chunks, int(target_w), int(target_h), sr_full)
                for cp in chunk_outs:
                    cp.unlink(missing_ok=True)

            fuse_kw: dict[str, Any] = {
                "width": int(target_w),
                "height": int(target_h),
                "fps": fps,
                "frames": orig_frames,
                "audio_source": (local_src if has_audio else None),
                "fusion": fusion,
                "bit_depth": int(bit_depth),
                "grain_sigma": float(grain_sigma),
            }
            if fuse_fn is None:
                fuse_kw["cancel_event"] = cancel_event
                fuse_kw["normalize_lufs"] = float(normalize_lufs)
                fuse_kw["audio_sample_rate"] = int(audio_sr) if audio_sr is not None else None
                written = up.fuse_video_files(local_src, sr_full, out_mp4, **fuse_kw)
            else:
                if float(normalize_lufs) < 0.0 and _callable_accepts_kwarg(fuse_fn, "normalize_lufs"):
                    fuse_kw["normalize_lufs"] = float(normalize_lufs)
                if audio_sr is not None and _callable_accepts_kwarg(fuse_fn, "audio_sample_rate"):
                    fuse_kw["audio_sample_rate"] = int(audio_sr)
                written = fuse_fn(local_src, sr_full, out_mp4, **fuse_kw)
            if cancel_event is not None and cancel_event.is_set():
                raise SeedVR2CancelledError("SeedVR2 cancelled during fusion")
            if out_mp4.is_symlink() or not out_mp4.is_file():
                raise SeedVR2ApiError("SeedVR2 fusion produced no valid output MP4", status_code=HTTP_INTERNAL_ERROR)
            out_sz = out_mp4.stat().st_size
            if out_sz <= 0 or out_sz > SEEDVR2_API_MAX_OUT_BYTES:
                raise SeedVR2ApiError(
                    f"SeedVR2 output MP4 size {out_sz} B out of bounds (max {SEEDVR2_API_MAX_OUT_BYTES} B)",
                    status_code=HTTP_INTERNAL_ERROR,
                )
            if quality_gate:
                qc_p, fg_s, ag_s, qc_e = _summarize_qc_gates(
                    out_mp4,
                    has_audio=has_audio,
                    audio_sample_rate=(int(audio_sr) if audio_sr is not None else None),
                )
                fuse_state["qc_passed"] = qc_p
                fuse_state["fg_slim"] = fg_s
                fuse_state["ag_slim"] = ag_s
                fuse_state["qc_err"] = qc_e
            fuse_state["written"] = int(written)
            fuse_state["done"] = True

        job_runner = run_job_fn if run_job_fn is not None else sv2_job.run_seedvr2_job
        run_kw: dict[str, Any] = {
            "check_idle_fn": check_idle_for_job,
            "cancel_event": cancel_event,
            "on_stage": _on_stage,
        }
        if run_job_fn is None or _callable_accepts_kwarg(job_runner, "on_outputs_ready"):
            run_kw["on_outputs_ready"] = _do_blend_and_fuse
        job_rep = job_runner(spec, **run_kw)
        if not fuse_state["done"]:
            _do_blend_and_fuse()

        written_frames = int(fuse_state["written"])
        if out_mp4.is_symlink() or not out_mp4.is_file():
            raise SeedVR2ApiError("SeedVR2 fusion produced no valid output MP4", status_code=HTTP_INTERNAL_ERROR)
        qc_passed: bool | None = fuse_state["qc_passed"]
        fg_slim: dict[str, Any] | None = fuse_state["fg_slim"]
        ag_slim: dict[str, Any] | None = fuse_state["ag_slim"]
        qc_err: str | None = fuse_state["qc_err"]
        mp4_bytes = out_mp4.read_bytes()

        _emit(SEEDVR2_STEP_DONE, "Complete")
        elapsed_s = round(time.perf_counter() - t0, 2)
        metrics: dict[str, Any] = {
            "ok": True,
            "job_id": job_id,
            "mode": "seedvr2_7b",
            "backend": "seedvr2-7b",
            "resolution_preset": preset_key,
            "out_size": f"{target_w}x{target_h}",
            "width": int(target_w),
            "height": int(target_h),
            "orig_frames": orig_frames,
            "pad_frames": pad_frames,
            "written_frames": written_frames,
            "chunks": len(chunks),
            "fusion": fusion,
            "bit_depth": int(bit_depth),
            "grain_sigma": float(grain_sigma),
            "normalize_lufs": float(normalize_lufs),
            "seed": int(seed),
            "has_audio": has_audio,
            "pause_count": int(job_rep.get("pause_count") or 0),
            "phase_timings": job_rep.get("phase_timings") or {},
            "wall_s": elapsed_s,
            "bytes": len(mp4_bytes),
        }
        if quality_gate:
            metrics["qc_passed"] = qc_passed
            if fg_slim is not None:
                metrics["frame_gate"] = fg_slim
            if ag_slim is not None:
                metrics["audio_gate"] = ag_slim
            if qc_err is not None:
                metrics["qc_error"] = qc_err
        return mp4_bytes, metrics
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if lock_fd >= 0:
            _release_exec_lock(lock_fd)


def validate_batch_folder_path(
    raw_path: str | Path,
    *,
    allowed_roots: Sequence[Path] = BATCH_ALLOWED_ROOTS,
    label: str = "folder",
    must_exist: bool = True,
) -> Path:
    """Validate an absolute symlink-free folder path strictly inside allowed_roots (CWE-22/CWE-59)."""
    txt = str(raw_path or "").strip()
    if not txt or any(ch in txt for ch in ("\x00", "\n", "\r")):
        raise SeedVR2ApiError(f"{label} must be a non-empty path without control characters")
    p = Path(txt)
    if not p.is_absolute():
        raise SeedVR2ApiError(f"{label} must be an absolute path, got {txt!r}")
    _reject_any_symlink_ancestor(p, label)
    resolved = p.resolve()
    roots_res = [Path(r).resolve() for r in allowed_roots]
    if not any(resolved.is_relative_to(ar) for ar in roots_res):
        allowed_txt = ", ".join(str(ar) for ar in roots_res)
        raise SeedVR2ApiError(f"{label} {resolved} is outside allowed roots ({allowed_txt})")
    if must_exist and not resolved.is_dir():
        raise SeedVR2ApiError(f"{label} directory not found: {resolved}")
    if resolved.exists() and not resolved.is_dir():
        raise SeedVR2ApiError(f"{label} is not a directory: {resolved}")
    return resolved


def _probe_other_services_busy(
    *,
    gateway_url: str = SEEDVR2_BATCH_GATEWAY_URL,
    friend_url: str = SEEDVR2_BATCH_FRIEND_URL,
    caller_prompt_id: str | None = None,
    http_get_fn: Callable[[str, float], dict[str, Any]] = _default_http_get_json,
) -> bool:
    probe_urls: list[str] = []
    if str(gateway_url or "").strip():
        probe_urls.append(f"{str(gateway_url).rstrip('/')}/queue")
    if str(friend_url or "").strip():
        probe_urls.append(f"{str(friend_url).rstrip('/')}/api/queue")
    for url in probe_urls:
        try:
            q = http_get_fn(url, SEEDVR2_HTTP_PROBE_TIMEOUT_S)
        except ConnectionRefusedError:
            continue
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ConnectionRefusedError):
                continue
            return True
        except Exception:
            return True
        now_item = q.get("now")
        now_is_self = (
            bool(caller_prompt_id)
            and isinstance(now_item, dict)
            and str(now_item.get("source") or "") == "comfy-ui"
            and hmac.compare_digest(str(now_item.get("work_id") or ""), str(caller_prompt_id))
        )
        wait_imgs = q.get("waiting_images")
        has_wait_imgs = bool(wait_imgs) if isinstance(wait_imgs, list) else int(wait_imgs or 0) > 0
        if (
            (now_item and not now_is_self)
            or q.get("now_image")
            or q.get("waiting")
            or int(q.get("waiting_total") or 0) > 0
            or has_wait_imgs
            or int(q.get("waiting_images_total") or 0) > 0
            or q.get("external_tasks")
            or q.get("queue_running")
            or q.get("queue_pending")
        ):
            return True
    return False


def _write_pulled_marker_atomic(work_dir: Path, job_id: str, out_mp4: Path) -> Path:
    if not sv2_job.SAFE_ID_RE.fullmatch(str(job_id)):
        raise SeedVR2ApiError(f"Unsafe job_id for pulled marker: {job_id!r}")
    base_res = work_dir.resolve()
    raw_marker = work_dir / f"ckpt_pulled_{job_id}.done"
    if raw_marker.is_symlink():
        raise SeedVR2ApiError(f"Refusing symlink pulled marker: {raw_marker}")
    marker = raw_marker.resolve()
    if not marker.is_relative_to(base_res):
        raise SeedVR2ApiError(f"Pulled marker escaped work_dir: {marker}")
    tmp = marker.with_name(f".{marker.name}.tmp_{os.getpid()}")
    try:
        tmp.write_text(json.dumps({"job_id": job_id, "output": out_mp4.name, "ts": time.time()}), encoding="utf-8")
        os.replace(tmp, marker)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return marker


def run_seedvr2_batch_folder(
    input_folder: str | Path,
    output_folder: str | Path,
    *,
    width: int = SEEDVR2_API_DEFAULT_W,
    height: int = SEEDVR2_API_DEFAULT_H,
    resolution_preset: str = "auto_1_5x",
    fusion: str = SEEDVR2_DEFAULT_FUSION,
    bit_depth: int = SEEDVR2_DEFAULT_BIT_DEPTH,
    grain_sigma: float = 0.0,
    seed: int = SEEDVR2_DEFAULT_SEED,
    quality_gate: bool = True,
    normalize_lufs: float = 0.0,
    caller_prompt_id: str | None = None,
    comfy_url: str = SEEDVR2_BATCH_COMFY_URL,
    image_backend_url: str = SEEDVR2_BATCH_IMAGE_URL,
    gateway_url: str = SEEDVR2_BATCH_GATEWAY_URL,
    friend_url: str = SEEDVR2_BATCH_FRIEND_URL,
    stack_lock_file: Path = Path("./tt_minimax_h3/h3_stack.lock"),
    scheduler_url: str | None = SEEDVR2_DEFAULT_SCHEDULER_URL,
    allowed_roots: Sequence[Path] = BATCH_ALLOWED_ROOTS,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int | None, int | None, str | None], None] | None = None,
    timeout_s: float = SEEDVR2_IDLE_WAIT_DEFAULT_S,
    work_root: Path | None = None,
    scripts_dir: Path | None = None,
    wait_idle_fn: Callable[[], bool] | None = None,
    probe_fn: Callable[[Path], dict[str, Any]] | None = None,
    decode_raw_fn: Callable[[Path, Path, int, int, int, int], None] | None = None,
    run_job_fn: Callable[..., dict[str, Any]] | None = None,
    fuse_fn: Callable[..., int] | None = None,
) -> dict[str, Any]:
    """Local :8188-only Wave 5 multi-clip SeedVR2-7B batch upscaler with bounded streaming & cross-process flock."""
    if fusion not in SEEDVR2_VALID_FUSIONS:
        raise SeedVR2ApiError(f"Unsupported fusion {fusion!r}; expected one of {sorted(SEEDVR2_VALID_FUSIONS)}")
    if bit_depth not in SEEDVR2_VALID_BIT_DEPTHS:
        raise SeedVR2ApiError(f"Unsupported bit_depth {bit_depth!r}; expected 8 or 10")
    grain_sigma = _validate_grain_sigma(grain_sigma)
    seed = _validate_seed(seed)
    _validate_normalize_lufs(normalize_lufs)
    preset_key = str(resolution_preset or "auto_1_5x").strip().lower()
    if preset_key not in up.UPSCALE_PRESET_KEYS:
        raise SeedVR2ApiError(
            f"Unsupported resolution_preset {resolution_preset!r}; expected one of {sorted(up.UPSCALE_PRESET_KEYS)}"
        )
    if preset_key == "custom":
        try:
            up.validate_upscale_area(
                int(width), int(height), max_side=SEEDVR2_API_MAX_SIDE, max_area=SEEDVR2_API_MAX_AREA, align=up.DIM_ALIGN
            )
        except up.UpscaleError as exc:
            raise SeedVR2ApiError(str(exc)) from exc

    # Initial fail-fast path validation (re-validated AFTER lock acquisition to prevent TOCTOU!)
    in_dir_pre = validate_batch_folder_path(input_folder, allowed_roots=allowed_roots, label="input_folder", must_exist=True)
    out_dir_pre = validate_batch_folder_path(output_folder, allowed_roots=allowed_roots, label="output_folder", must_exist=False)
    if out_dir_pre == in_dir_pre:
        raise SeedVR2ApiError(f"output_folder must differ from input_folder: {out_dir_pre}")

    t0 = time.perf_counter()
    deadline = time.monotonic() + max(1.0, float(timeout_s))
    raw_root = work_root if work_root is not None else SEEDVR2_DEFAULT_WORK_ROOT
    _reject_any_symlink_ancestor(raw_root, "work_root")
    root = raw_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, SEEDVR2_WORKDIR_MODE)
    raw_work_dir = root / f"{SEEDVR2_WORKDIR_PREFIX}b{uuid.uuid4().hex[:SEEDVR2_WORK_UUID_CHARS]}"
    if raw_work_dir.is_symlink():
        raise SeedVR2ApiError(f"Refusing symlink batch work_dir: {raw_work_dir}")
    work_dir = raw_work_dir.resolve()
    if not work_dir.is_relative_to(root):
        raise SeedVR2ApiError(f"Refusing unsafe batch work_dir: {work_dir}")

    if wait_idle_fn is not None:
        check_idle_for_job = wait_idle_fn
    else:
        def _check_batch_idle() -> bool:
            return check_seedvr2_cards_idle(
                comfy_url=comfy_url,
                image_backend_url=image_backend_url,
                stack_lock_file=stack_lock_file,
                owner_authed=True,
                caller_prompt_id=caller_prompt_id,
                has_other_running_jobs_fn=lambda: _probe_other_services_busy(
                    gateway_url=gateway_url, friend_url=friend_url, caller_prompt_id=caller_prompt_id
                ),
                is_stack_switching_fn=lambda: False,
            )

        check_idle_for_job = _check_batch_idle

    lock_fd = _acquire_exec_lock_when_idle(
        root,
        check_idle_for_job,
        cancel_event=cancel_event,
        on_progress=on_progress,
        deadline=deadline,
    )
    try:
        # VULN-6: Re-validate in_dir, out_dir, and clips AFTER acquiring lock to defeat symlink TOCTOU!
        in_dir = validate_batch_folder_path(input_folder, allowed_roots=allowed_roots, label="input_folder", must_exist=True)
        out_dir = validate_batch_folder_path(output_folder, allowed_roots=allowed_roots, label="output_folder", must_exist=False)
        if out_dir == in_dir:
            raise SeedVR2ApiError(f"output_folder must differ from input_folder: {out_dir}")
        clips: list[Path] = []
        for entry in sorted(in_dir.iterdir()):
            if entry.suffix.lower() != ".mp4":
                continue
            if entry.is_symlink():
                raise SeedVR2ApiError(f"Refusing symlinked clip inside input_folder: {entry}")
            if entry.is_file():
                clips.append(entry)
        if not clips:
            raise SeedVR2ApiError(f"No .mp4 clips found in {in_dir}")
        if len(clips) > SEEDVR2_BATCH_MAX_CLIPS:
            raise SeedVR2ApiError(f"Batch folder has {len(clips)} clips (max {SEEDVR2_BATCH_MAX_CLIPS})")

        sweep_orphan_workdirs(root, exclude_name=work_dir.name)
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(mode=SEEDVR2_WORKDIR_MODE, parents=False, exist_ok=False)
        os.chmod(work_dir, SEEDVR2_WORKDIR_MODE)
        _reject_any_symlink_ancestor(out_dir, "output_folder")
        out_dir.mkdir(parents=True, exist_ok=True)
        _stage_seedvr2_scripts(scripts_dir if scripts_dir is not None else TOOLS_DIR, work_dir)

        jobs_spec: list[dict[str, Any]] = []
        clip_meta: dict[str, dict[str, Any]] = {}
        seen_out_lower: set[str] = set()
        for idx, clip_p in enumerate(clips):
            jid = f"b{idx:03d}"
            meta = (probe_fn or up.probe_video_meta)(clip_p)
            src_w, src_h = int(meta["width"]), int(meta["height"])
            if not (
                SEEDVR2_MIN_SRC_DIM <= src_w <= SEEDVR2_API_MAX_SIDE
                and SEEDVR2_MIN_SRC_DIM <= src_h <= SEEDVR2_API_MAX_SIDE
                and (src_w * src_h) <= SEEDVR2_API_MAX_AREA
            ):
                raise SeedVR2ApiError(f"Clip {clip_p.name} resolution {src_w}x{src_h} exceeds SeedVR2 bounds")
            orig_frames = int(meta["frames"])
            pad_frames = pad_frames_mod4(orig_frames)
            fps = float(meta.get("fps") or 24.0)
            if not math.isfinite(fps) or not (0.0 < fps <= SEEDVR2_MAX_FPS):
                raise SeedVR2ApiError(f"Invalid fps {fps!r} in {clip_p.name}")
            try:
                tw, th = up.resolve_upscale_dims(
                    src_w,
                    src_h,
                    preset=preset_key,
                    width=int(width),
                    height=int(height),
                    max_side=SEEDVR2_API_MAX_SIDE,
                    max_area=SEEDVR2_API_MAX_AREA,
                    align=(up.DIM_ALIGN if preset_key == "custom" else up.UPSCALE_PRESET_ALIGN),
                )
            except up.UpscaleError as exc:
                raise SeedVR2ApiError(f"{clip_p.name}: {exc}") from exc

            # VULN-3: In production (decode_raw_fn is None), stage compact MP4 so h3_seedvr2_job decodes lazily inside window_size=16!
            raw_name = f"in_{jid}.rgb"
            out_name = f"out_{jid}.rgb24"
            job_entry: dict[str, Any] = {
                "job_id": jid,
                "raw_name": raw_name,
                "out_name": out_name,
                "src_w": src_w,
                "src_h": src_h,
                "frames": pad_frames,
                "orig_frames": orig_frames,
                "res_w": int(tw),
                "res_h": int(th),
            }
            if decode_raw_fn is not None:
                decode_raw_fn(clip_p, work_dir / raw_name, src_w, src_h, orig_frames, pad_frames)
            else:
                mp4_name = f"in_{jid}.mp4"
                shutil.copyfile(clip_p, work_dir / mp4_name)
                job_entry["mp4_name"] = mp4_name
            jobs_spec.append(job_entry)

            # VULN-8: Disambiguate multi-way case-insensitive stem collisions (e.g. A.mp4, A_b002.mp4, a.mp4)
            cand_out = _dedup_output_filename(clip_p.stem, jid, SEEDVR2_OUT_SUFFIX, seen_out_lower)
            clip_meta[jid] = {
                "src_path": clip_p,
                "out_mp4": out_dir / cand_out,
                "width": int(tw),
                "height": int(th),
                "fps": fps,
                "orig_frames": orig_frames,
                "pad_frames": pad_frames,
                "has_audio": bool(meta.get("has_audio", False)),
                "audio_sample_rate": meta.get("audio_sample_rate"),
                "out_name": out_name,
            }

        spec = {
            "work_dir": str(work_dir),
            "mode": "tp4-resident",
            "backend": "seedvr2-7b",
            "tenant": "operator",
            "model": "seedvr2_7b",
            "cards": SEEDVR2_CARDS,
            "weight_dtype": "bf16",
            "oncard_gather": True,
            "fast_vae": True,
            "minimal_matmul": True,
            "gc_intermediates": True,
            "window_size": SEEDVR2_BATCH_WINDOW_SIZE,
            "max_remote_gib": SEEDVR2_BATCH_MAX_REMOTE_GIB,
            "seed": int(seed),
            "resumable": False,
            "scheduler_url": scheduler_url,
            "task_name": f"SeedVR2-7B Batch 2K ({len(clips)} clips)",
            "jobs": jobs_spec,
        }

        consumed: dict[str, dict[str, Any]] = {}
        claimed: set[str] = set()
        state_lock = threading.Lock()
        consume_err: list[BaseException] = []
        stop_consumer = threading.Event()
        consumer_cancel = threading.Event()
        job_cancel = threading.Event()

        def _touch_batch_stop_files() -> None:
            try:
                (work_dir / "STOP").write_text("abort\n", encoding="utf-8")
                for c_idx in range(SEEDVR2_CARDS):
                    (work_dir / f"STOP_c{c_idx}").write_text("abort\n", encoding="utf-8")
            except OSError:
                pass

        def _sync_caller_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                job_cancel.set()
                consumer_cancel.set()

        def _consume_one(jid: str) -> None:
            with state_lock:
                if jid in claimed or jid in consumed:
                    return
                claimed.add(jid)
            cm = clip_meta[jid]
            out_rgb = work_dir / cm["out_name"]
            if out_rgb.is_symlink() or not out_rgb.is_file():
                raise SeedVR2ApiError(f"Decoded raw output missing or symlink for {jid}")
            _reject_any_symlink_ancestor(out_dir, "output_folder")
            final_mp4: Path = cm["out_mp4"]
            if final_mp4.is_symlink():
                raise SeedVR2ApiError(f"Refusing symlink batch output MP4: {final_mp4}")
            tmp_mp4 = final_mp4.with_name(f".{final_mp4.stem}.tmp_{os.getpid()}_{threading.get_ident()}_{jid}.mp4")
            if tmp_mp4.is_symlink():
                raise SeedVR2ApiError(f"Refusing symlink temp batch MP4: {tmp_mp4}")
            try:
                f_kw: dict[str, Any] = {
                    "width": cm["width"],
                    "height": cm["height"],
                    "fps": cm["fps"],
                    "frames": cm["orig_frames"],
                    "audio_source": (cm["src_path"] if cm["has_audio"] else None),
                    "fusion": fusion,
                    "bit_depth": int(bit_depth),
                    "grain_sigma": float(grain_sigma),
                }
                if fuse_fn is None:
                    f_kw["cancel_event"] = consumer_cancel
                    f_kw["normalize_lufs"] = float(normalize_lufs)
                    f_kw["audio_sample_rate"] = (
                        int(cm["audio_sample_rate"]) if cm["audio_sample_rate"] is not None else None
                    )
                    written = up.fuse_video_files(cm["src_path"], out_rgb, tmp_mp4, **f_kw)
                else:
                    if float(normalize_lufs) < 0.0 and _callable_accepts_kwarg(fuse_fn, "normalize_lufs"):
                        f_kw["normalize_lufs"] = float(normalize_lufs)
                    if cm["audio_sample_rate"] is not None and _callable_accepts_kwarg(fuse_fn, "audio_sample_rate"):
                        f_kw["audio_sample_rate"] = int(cm["audio_sample_rate"])
                    written = fuse_fn(cm["src_path"], out_rgb, tmp_mp4, **f_kw)
                _reject_any_symlink_ancestor(out_dir, "output_folder")
                os.replace(tmp_mp4, final_mp4)
            except BaseException:
                tmp_mp4.unlink(missing_ok=True)
                raise
            # Post-commit order (LESSONS.md 2026-12-29): write ckpt_pulled FIRST, THEN unlink out_*.rgb24 (zero TOCTOU!)
            _write_pulled_marker_atomic(work_dir, jid, final_mp4)
            try:
                if not out_rgb.is_symlink():
                    out_rgb.unlink(missing_ok=True)
            except OSError:
                pass
            qc_passed, fg_slim, ag_slim, qc_err = (
                _summarize_qc_gates(
                    final_mp4,
                    has_audio=cm["has_audio"],
                    audio_sample_rate=(int(cm["audio_sample_rate"]) if cm["audio_sample_rate"] is not None else None),
                )
                if quality_gate
                else (None, None, None, None)
            )
            row: dict[str, Any] = {
                "job_id": jid,
                "input": cm["src_path"].name,
                "output": final_mp4.name,
                "out_size": f"{cm['width']}x{cm['height']}",
                "orig_frames": cm["orig_frames"],
                "written_frames": int(written),
                "bytes": final_mp4.stat().st_size,
            }
            if quality_gate:
                row["qc_passed"] = qc_passed
                if fg_slim is not None:
                    row["frame_gate"] = fg_slim
                if ag_slim is not None:
                    row["audio_gate"] = ag_slim
                if qc_err is not None:
                    row["qc_error"] = qc_err
            with state_lock:
                consumed[jid] = row

        def _consumer_loop() -> None:
            try:
                while True:
                    _sync_caller_cancel()
                    with state_lock:
                        done_cnt = len(consumed)
                    if done_cnt >= len(jobs_spec) or stop_consumer.is_set() or job_cancel.is_set():
                        break
                    progressed = False
                    for jb in jobs_spec:
                        if stop_consumer.is_set() or job_cancel.is_set():
                            break
                        jid = jb["job_id"]
                        with state_lock:
                            if jid in claimed or jid in consumed:
                                continue
                        dec_m = sv2_job.stage_done_path(work_dir, "decode", jid)
                        if dec_m.is_file() and not dec_m.is_symlink():
                            _consume_one(jid)
                            progressed = True
                    if stop_consumer.is_set() or job_cancel.is_set():
                        break
                    if not progressed:
                        stop_consumer.wait(SEEDVR2_BATCH_POLL_S)
            except BaseException as exc:
                consume_err.append(exc)
                # VULN-4: Immediately abort producer & touch STOP files so 12 GiB backpressure never deadlocks 30m!
                job_cancel.set()
                _touch_batch_stop_files()

        consumer_thr = threading.Thread(target=_consumer_loop, name="sv2-batch-pull", daemon=False)
        consumer_thr.start()

        def _drain_consumer() -> None:
            stop_consumer.set()
            # VULN-1: Always join consumer_thr completely before touching remaining clips (zero concurrent _consume_one!)
            consumer_thr.join()
            if consume_err:
                raise consume_err[0]
            if (cancel_event is not None and cancel_event.is_set()) or job_cancel.is_set():
                raise SeedVR2CancelledError("SeedVR2 batch cancelled before draining remaining clips")
            for jb in jobs_spec:
                if (cancel_event is not None and cancel_event.is_set()) or job_cancel.is_set():
                    raise SeedVR2CancelledError("SeedVR2 batch cancelled during output drain")
                jid = jb["job_id"]
                with state_lock:
                    already = jid in consumed
                if not already:
                    _consume_one(jid)

        try:
            job_runner = run_job_fn if run_job_fn is not None else sv2_job.run_seedvr2_job
            run_kw: dict[str, Any] = {
                "check_idle_fn": check_idle_for_job,
                "cancel_event": job_cancel,
            }
            if run_job_fn is None or _callable_accepts_kwarg(job_runner, "on_outputs_ready"):
                run_kw["on_outputs_ready"] = _drain_consumer
            try:
                job_rep = job_runner(spec, **run_kw)
            except BaseException:
                if consume_err:
                    raise consume_err[0]
                raise
            _drain_consumer()
        except BaseException:
            consumer_cancel.set()
            stop_consumer.set()
            raise
        finally:
            stop_consumer.set()
            consumer_thr.join()

        ordered_rows = [consumed[jb["job_id"]] for jb in jobs_spec]
        elapsed_s = round(time.perf_counter() - t0, 2)
        if not quality_gate:
            qc_all: bool | None = None
        elif any(r.get("qc_passed") is False for r in ordered_rows):
            qc_all = False
        elif all(r.get("qc_passed") is True for r in ordered_rows):
            qc_all = True
        else:
            qc_all = None
        report = {
            "ok": True,
            "mode": "seedvr2_7b_batch",
            "backend": "seedvr2-7b",
            "input_folder": str(in_dir),
            "output_folder": str(out_dir),
            "resolution_preset": preset_key,
            "fusion": fusion,
            "bit_depth": int(bit_depth),
            "normalize_lufs": float(normalize_lufs),
            "count": len(ordered_rows),
            "qc_all_passed": qc_all,
            "phase_timings": job_rep.get("phase_timings") or {},
            "wall_s": elapsed_s,
            "clips": ordered_rows,
        }
        _write_batch_manifest_atomic(out_dir, report)
        return report
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        _release_exec_lock(lock_fd)


def _write_batch_manifest_atomic(out_dir: Path, report: dict[str, Any]) -> Path:
    """Atomically write out_dir/batch_manifest.json with O_CREAT|O_EXCL|O_NOFOLLOW (defeats CWE-59 symlink races)."""
    _reject_any_symlink_ancestor(out_dir, "output_folder")
    man_p = out_dir / "batch_manifest.json"
    if man_p.is_symlink():
        raise SeedVR2ApiError(f"Refusing symlink batch_manifest.json: {man_p}")
    nonce = uuid.uuid4().hex[:MANIFEST_NONCE_CHARS]
    tmp_man = man_p.with_name(f".{man_p.name}.tmp_{os.getpid()}_{threading.get_ident()}_{nonce}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(tmp_man), flags, MANIFEST_FILE_MODE)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1
            fh.write(json.dumps(report, indent=2))
        _reject_any_symlink_ancestor(out_dir, "output_folder")
        if man_p.is_symlink():
            raise SeedVR2ApiError(f"Refusing symlink batch_manifest.json: {man_p}")
        os.replace(tmp_man, man_p)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp_man.unlink(missing_ok=True)
        raise
    return man_p


def _pad_tt_usdu_frames(frames: int) -> int:
    if frames <= TT_USDU_FRAME_GRID_BASE:
        return TT_USDU_FRAME_GRID_BASE
    rem = (frames - TT_USDU_FRAME_GRID_BASE) % TT_USDU_FRAME_GRID_STEP
    return int(frames if rem == 0 else frames + (TT_USDU_FRAME_GRID_STEP - rem))


def _decode_mp4_to_rgb24_array(
    src_mp4: Path,
    src_w: int,
    src_h: int,
    expected_frames: int,
    *,
    cancel_event: threading.Event | None = None,
) -> Any:
    import numpy as np

    frame_bytes = int(src_w) * int(src_h) * RGB_CHANNELS
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error",
        "-i", str(src_mp4),
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-vframes", str(int(expected_frames)),
        "pipe:1",
    ]
    err_f = tempfile.SpooledTemporaryFile(max_size=up.STDERR_SPOOL_BYTES)
    proc: subprocess.Popen[bytes] | None = None
    chunks: list[bytes] = []
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err_f)
        assert proc.stdout is not None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=SEEDVR2_HTTP_PROBE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise SeedVR2CancelledError("TT-USDU batch cancelled during clip decode")
            buf = proc.stdout.read(SEEDVR2_STREAM_COPY_CHUNK)
            if not buf:
                break
            chunks.append(buf)
        proc.stdout.close()
        proc.stdout = None
        rc = proc.wait(timeout=FFMPEG_WAIT_TIMEOUT_S)
        err_f.seek(0)
        err_b = err_f.read()
    finally:
        if proc is not None:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=SEEDVR2_HTTP_PROBE_TIMEOUT_S)
                except Exception:
                    pass
        try:
            err_f.close()
        except OSError:
            pass
    if rc != 0:
        err_txt = err_b.decode("utf-8", errors="replace").strip()[-FFMPEG_STDERR_TAIL_CHARS:]
        raise SeedVR2ApiError(f"ffmpeg decode failed for {src_mp4.name} (rc={rc}): {err_txt}", status_code=HTTP_INTERNAL_ERROR)
    raw = b"".join(chunks)
    n_frames = len(raw) // frame_bytes
    if n_frames < 1:
        raise SeedVR2ApiError(f"ffmpeg decoded 0 frames from {src_mp4.name}", status_code=HTTP_INTERNAL_ERROR)
    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, int(src_h), int(src_w), RGB_CHANNELS)
    return arr.copy()


def _encode_rgb24_array_to_mp4(
    frames_u8: Any,
    out_mp4: Path,
    *,
    fps: float,
    audio_source: Path | None,
    audio_sample_rate: int | None,
    normalize_lufs: float,
    cancel_event: threading.Event | None = None,
) -> int:
    import numpy as np

    eff_lufs = _validate_normalize_lufs(normalize_lufs)
    arr = np.ascontiguousarray(frames_u8, dtype=np.uint8)
    n_frames, h, w = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{float(fps):.6f}",
        "-i", "pipe:0",
    ]
    if audio_source is not None:
        cmd.extend(["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0?"])
    else:
        cmd.extend(["-map", "0:v:0", "-an"])
    cmd.extend([
        "-c:v", "libx264", "-preset", "medium", "-crf", str(TT_USDU_ENCODE_CRF),
        "-pix_fmt", "yuv420p",
    ])
    if audio_source is not None:
        if eff_lufs < 0.0:
            eff_sr = (
                int(audio_sample_rate)
                if (audio_sample_rate is not None and int(audio_sample_rate) > 0)
                else up.DEFAULT_LOUDNORM_SAMPLE_RATE
            )
            af_chain = up.build_lufs_audio_filter(
                audio_source,
                target_lufs=eff_lufs,
                eff_sr=eff_sr,
                frames=n_frames,
                fps=fps,
            )
            cmd.extend(["-af", af_chain, "-c:a", "aac", "-b:a", TT_USDU_AUDIO_BITRATE, "-ar", str(eff_sr)])
        else:
            cmd.extend(["-c:a", "copy"])
    cmd.extend(["-movflags", "+faststart", str(out_mp4)])
    err_f = tempfile.SpooledTemporaryFile(max_size=up.STDERR_SPOOL_BYTES)
    proc: subprocess.Popen[bytes] | None = None
    broken_pipe = False
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f)
        assert proc.stdin is not None
        try:
            for fi in range(n_frames):
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=SEEDVR2_HTTP_PROBE_TIMEOUT_S)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    raise SeedVR2CancelledError("TT-USDU batch cancelled during MP4 encode")
                proc.stdin.write(arr[fi].tobytes())
        except BrokenPipeError:
            broken_pipe = True
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.stdin = None
        rc = proc.wait(timeout=FFMPEG_WAIT_TIMEOUT_S)
        err_f.seek(0)
        err_b = err_f.read()
    finally:
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=SEEDVR2_HTTP_PROBE_TIMEOUT_S)
                except Exception:
                    pass
        try:
            err_f.close()
        except OSError:
            pass
    if broken_pipe or rc != 0:
        err_txt = err_b.decode("utf-8", errors="replace").strip()[-FFMPEG_STDERR_TAIL_CHARS:]
        raise SeedVR2ApiError(f"ffmpeg encode failed for {out_mp4.name} (rc={rc}): {err_txt}", status_code=HTTP_INTERNAL_ERROR)
    return n_frames


def run_tt_usdu_batch_folder(
    input_folder: str | Path,
    output_folder: str | Path,
    *,
    load_stack_fn: Callable[[int, int, int], tuple[Any, Any, Any]],
    run_video_usdu_fn: Callable[..., tuple[Any, dict[str, Any]]],
    width: int = SEEDVR2_API_DEFAULT_W,
    height: int = SEEDVR2_API_DEFAULT_H,
    resolution_preset: str = "auto_1_5x",
    tile_w: int = TT_USDU_DEFAULT_TILE_W,
    tile_h: int = TT_USDU_DEFAULT_TILE_H,
    tile_padding: int = TT_USDU_DEFAULT_TILE_PADDING,
    denoise: float = TT_USDU_DEFAULT_DENOISE,
    steps: int = TT_USDU_DEFAULT_STEPS,
    cfg_video: float = TT_USDU_DEFAULT_CFG_VIDEO,
    shift_video: float = TT_USDU_DEFAULT_SHIFT_VIDEO,
    seed: int = SEEDVR2_DEFAULT_SEED,
    quality_gate: bool = True,
    normalize_lufs: float = 0.0,
    allowed_roots: Sequence[Path] = BATCH_ALLOWED_ROOTS,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int | None, int | None, str | None], None] | None = None,
    probe_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Local :8188-only multi-clip TT-USDU-Video batch upscaler (zero service stop, single stack load via DI)."""
    seed = _validate_seed(seed)
    _validate_normalize_lufs(normalize_lufs)
    preset_key = str(resolution_preset or "auto_1_5x").strip().lower()
    if preset_key not in up.UPSCALE_PRESET_KEYS:
        raise SeedVR2ApiError(
            f"Unsupported resolution_preset {resolution_preset!r}; expected one of {sorted(up.UPSCALE_PRESET_KEYS)}"
        )
    if preset_key == "custom":
        try:
            up.validate_upscale_area(
                int(width),
                int(height),
                max_side=SEEDVR2_API_MAX_SIDE,
                max_area=SEEDVR2_API_MAX_AREA,
                align=up.UPSCALE_PRESET_ALIGN,
            )
        except up.UpscaleError as exc:
            raise SeedVR2ApiError(str(exc)) from exc
        if int(width) < TT_USDU_MIN_DIM or int(height) < TT_USDU_MIN_DIM:
            raise SeedVR2ApiError(
                f"TT-USDU-Video requires canvas >= {TT_USDU_MIN_DIM}x{TT_USDU_MIN_DIM}, got {int(width)}x{int(height)}"
            )

    t0 = time.perf_counter()
    in_dir = validate_batch_folder_path(input_folder, allowed_roots=allowed_roots, label="input_folder", must_exist=True)
    out_dir = validate_batch_folder_path(output_folder, allowed_roots=allowed_roots, label="output_folder", must_exist=False)
    if out_dir == in_dir:
        raise SeedVR2ApiError(f"output_folder must differ from input_folder: {out_dir}")

    clips: list[Path] = []
    for entry in sorted(in_dir.iterdir()):
        if entry.suffix.lower() != ".mp4":
            continue
        if entry.is_symlink():
            raise SeedVR2ApiError(f"Refusing symlinked clip inside input_folder: {entry}")
        if entry.is_file():
            clips.append(entry)
    if not clips:
        raise SeedVR2ApiError(f"No .mp4 clips found in {in_dir}")
    if len(clips) > SEEDVR2_BATCH_MAX_CLIPS:
        raise SeedVR2ApiError(f"Batch folder has {len(clips)} clips (max {SEEDVR2_BATCH_MAX_CLIPS})")

    clip_plan: list[dict[str, Any]] = []
    seen_out_lower: set[str] = set()
    for idx, clip_p in enumerate(clips):
        jid = f"u{idx:03d}"
        meta = (probe_fn or up.probe_video_meta)(clip_p)
        src_w, src_h = int(meta["width"]), int(meta["height"])
        if not (
            SEEDVR2_MIN_SRC_DIM <= src_w <= SEEDVR2_API_MAX_SIDE
            and SEEDVR2_MIN_SRC_DIM <= src_h <= SEEDVR2_API_MAX_SIDE
            and (src_w * src_h) <= SEEDVR2_API_MAX_AREA
        ):
            raise SeedVR2ApiError(f"Clip {clip_p.name} resolution {src_w}x{src_h} exceeds TT-USDU bounds")
        orig_frames = int(meta["frames"])
        if orig_frames < 1 or orig_frames > TT_USDU_MAX_FRAMES:
            raise SeedVR2ApiError(
                f"Clip {clip_p.name} has {orig_frames} frames, outside TT-USDU-Video limit (1..{TT_USDU_MAX_FRAMES}f)"
            )
        fps = float(meta.get("fps") or 24.0)
        if not math.isfinite(fps) or not (0.0 < fps <= SEEDVR2_MAX_FPS):
            raise SeedVR2ApiError(f"Invalid fps {fps!r} in {clip_p.name}")
        try:
            tw, th = up.resolve_upscale_dims(
                src_w,
                src_h,
                preset=preset_key,
                width=int(width),
                height=int(height),
                max_side=SEEDVR2_API_MAX_SIDE,
                max_area=SEEDVR2_API_MAX_AREA,
                align=up.UPSCALE_PRESET_ALIGN,
            )
        except up.UpscaleError as exc:
            raise SeedVR2ApiError(f"{clip_p.name}: {exc}") from exc
        if int(tw) < TT_USDU_MIN_DIM or int(th) < TT_USDU_MIN_DIM:
            raise SeedVR2ApiError(
                f"{clip_p.name}: resolved canvas {int(tw)}x{int(th)} < minimum {TT_USDU_MIN_DIM}x{TT_USDU_MIN_DIM}"
            )
        cand_out = _dedup_output_filename(clip_p.stem, jid, USDU_OUT_SUFFIX, seen_out_lower)
        clip_plan.append(
            {
                "job_id": jid,
                "src_path": clip_p,
                "out_mp4": out_dir / cand_out,
                "src_w": src_w,
                "src_h": src_h,
                "width": int(tw),
                "height": int(th),
                "fps": fps,
                "orig_frames": orig_frames,
                "pad_frames": _pad_tt_usdu_frames(orig_frames),
                "has_audio": bool(meta.get("has_audio", False)),
                "audio_sample_rate": meta.get("audio_sample_rate"),
            }
        )

    _reject_any_symlink_ancestor(out_dir, "output_folder")
    out_dir.mkdir(parents=True, exist_ok=True)

    first = clip_plan[0]
    model, clip_enc, video_vae = load_stack_fn(first["width"], first["height"], first["pad_frames"])

    rows: list[dict[str, Any]] = []
    for idx, cm in enumerate(clip_plan):
        if cancel_event is not None and cancel_event.is_set():
            raise SeedVR2CancelledError("TT-USDU batch cancelled")
        _reject_any_symlink_ancestor(in_dir, "input_folder")
        _reject_any_symlink_ancestor(out_dir, "output_folder")
        src_p: Path = cm["src_path"]
        final_mp4: Path = cm["out_mp4"]
        if src_p.is_symlink() or not src_p.is_file():
            raise SeedVR2ApiError(f"Refusing symlink or missing clip during batch: {src_p}")
        if final_mp4.is_symlink():
            raise SeedVR2ApiError(f"Refusing symlink batch output MP4: {final_mp4}")

        src_u8 = _decode_mp4_to_rgb24_array(
            src_p, cm["src_w"], cm["src_h"], cm["orig_frames"], cancel_event=cancel_event
        )
        eff_tw, eff_th = int(tile_w), int(tile_h)
        if cm["height"] > cm["width"] and eff_tw > eff_th:
            eff_tw, eff_th = eff_th, eff_tw
        out_u8, u_met = run_video_usdu_fn(
            src_u8,
            model=model,
            clip=clip_enc,
            video_vae=video_vae,
            width=cm["width"],
            height=cm["height"],
            tile_w=eff_tw,
            tile_h=eff_th,
            tile_padding=int(tile_padding),
            denoise=float(denoise),
            steps=int(steps),
            cfg_video=float(cfg_video),
            shift_video=float(shift_video),
            seed=int(seed),
            fps=cm["fps"],
        )
        tmp_mp4 = final_mp4.with_name(f".{final_mp4.stem}.tmp_{os.getpid()}_{threading.get_ident()}_{cm['job_id']}.mp4")
        if tmp_mp4.is_symlink():
            raise SeedVR2ApiError(f"Refusing symlink temp batch MP4: {tmp_mp4}")
        if cm["has_audio"]:
            _reject_any_symlink_ancestor(in_dir, "input_folder")
            if src_p.is_symlink() or not src_p.is_file():
                raise SeedVR2ApiError(f"Refusing symlink or missing audio source during batch: {src_p}")
        try:
            written = _encode_rgb24_array_to_mp4(
                out_u8,
                tmp_mp4,
                fps=cm["fps"],
                audio_source=(src_p if cm["has_audio"] else None),
                audio_sample_rate=(int(cm["audio_sample_rate"]) if cm["audio_sample_rate"] is not None else None),
                normalize_lufs=float(normalize_lufs),
                cancel_event=cancel_event,
            )
            _reject_any_symlink_ancestor(out_dir, "output_folder")
            if final_mp4.is_symlink():
                raise SeedVR2ApiError(f"Refusing symlink batch output MP4: {final_mp4}")
            os.replace(tmp_mp4, final_mp4)
        except BaseException:
            tmp_mp4.unlink(missing_ok=True)
            raise

        qc_passed, fg_slim, ag_slim, qc_err = (
            _summarize_qc_gates(
                final_mp4,
                has_audio=cm["has_audio"],
                audio_sample_rate=(int(cm["audio_sample_rate"]) if cm["audio_sample_rate"] is not None else None),
            )
            if quality_gate
            else (None, None, None, None)
        )
        row: dict[str, Any] = {
            "job_id": cm["job_id"],
            "input": src_p.name,
            "output": str(final_mp4),
            "out_size": f"{cm['width']}x{cm['height']}",
            "orig_frames": cm["orig_frames"],
            "written_frames": int(written),
            "bytes": final_mp4.stat().st_size,
            "elapsed_s": float(u_met.get("elapsed_s") or 0.0) if isinstance(u_met, dict) else 0.0,
        }
        if quality_gate:
            row["qc_passed"] = qc_passed
            if fg_slim is not None:
                row["frame_gate"] = fg_slim
            if ag_slim is not None:
                row["audio_gate"] = ag_slim
            if qc_err is not None:
                row["qc_error"] = qc_err
        rows.append(row)
        if on_progress is not None:
            on_progress(idx + 1, len(clip_plan), f"TT-USDU-Video {idx + 1}/{len(clip_plan)}: {src_p.name}")

    elapsed_s = round(time.perf_counter() - t0, 2)
    if not quality_gate:
        qc_all: bool | None = None
    elif any(r.get("qc_passed") is False for r in rows):
        qc_all = False
    elif all(r.get("qc_passed") is True for r in rows):
        qc_all = True
    else:
        qc_all = None
    report: dict[str, Any] = {
        "ok": True,
        "mode": "tt_usdu_video_batch",
        "backend": "tt-usdu-video",
        "zero_service_stop": True,
        "input_folder": str(in_dir),
        "output_folder": str(out_dir),
        "resolution_preset": preset_key,
        "normalize_lufs": float(normalize_lufs),
        "count": len(rows),
        "qc_all_passed": qc_all,
        "wall_s": elapsed_s,
        "clips": rows,
    }
    _write_batch_manifest_atomic(out_dir, report)
    return report
