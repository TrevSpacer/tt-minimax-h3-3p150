# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Remote video generation, quality gate, stack switch, and frame extraction nodes (100% :8196-safe)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Callable
import base64
import io
import json
import math
import os
import socket
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
import wave

from . import nodes as _facade

DEFAULT_REMOTE_API_URL = os.environ.get("H3_VIDEO_SERVER_URL", "http://127.0.0.1:8197")

DEFAULT_REMOTE_TIMEOUT_S = 900

MIN_REMOTE_TIMEOUT_S = 30

MAX_REMOTE_TIMEOUT_S = 1800

MAX_REMOTE_QUEUE_WAIT_S = 21600

REMOTE_TIMEOUT_STEP_S = 30

MAX_REMOTE_REFS = 9

UINT8_MAX_F = 255.0

PCM16_MAX = 32767.0

PCM16_SAMPLE_WIDTH = 2

VIDEO_NDIM_BATCHED = 5

VIDEO_H_AXIS_FROM_END = -3

AUDIO_NDIM_BATCHED = 3

AUDIO_NDIM_STEREO = 2

IMAGE_NDIM_BATCHED = 4

IMAGE_NDIM_SINGLE = 3

RGB_CHANNELS = 3

QUALITY_GATE_REMOTE_MIN_FRAMES = 39

QUALITY_GATE_MAX_RETRIES = _facade.QUALITY_GATE_MAX_RETRIES

REMOTE_MODE_TABLE: tuple[tuple[str, str], ...] = (
    ("fl2va", "fl2va — First / Last Frame to Video (Sub-90s) [Default]"),
    ("t2va", "t2va — Text to Video + Synced Audio (Sub-90s)"),
    ("ref2va", "ref2va — Multi-Ref (<=9 pics + Blender video + audio)"),
)

REMOTE_MODE_LABELS = [label for _, label in REMOTE_MODE_TABLE]

REMOTE_MODE_LABEL_TO_KEY = {label: key for key, label in REMOTE_MODE_TABLE}

REMOTE_MODE_VALID_KEYS = frozenset(key for key, _ in REMOTE_MODE_TABLE)

DEFAULT_REMOTE_MODE_LABEL = REMOTE_MODE_LABELS[0]

REF_IMAGE_SIZE_OPTIONS = ["match", "max"]


def resolve_remote_mode_key(mode: str) -> str:
    if mode in REMOTE_MODE_LABEL_TO_KEY:
        return REMOTE_MODE_LABEL_TO_KEY[mode]
    if mode in REMOTE_MODE_VALID_KEYS:
        return mode
    raise ValueError(f"Unsupported remote mode {mode!r}; expected one of {sorted(REMOTE_MODE_VALID_KEYS)}")


def _tensor_frames_to_png_b64_list(img_tensor: Any, max_items: int = 1) -> list[str]:
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from PIL import Image

    arr = img_tensor.detach().cpu().numpy() if hasattr(img_tensor, "detach") else np.asarray(img_tensor)
    if arr.ndim == IMAGE_NDIM_SINGLE:
        arr = arr[None, ...]
    if arr.ndim != IMAGE_NDIM_BATCHED:
        raise ValueError(f"Expected IMAGE tensor with 3 or 4 dims, got shape {arr.shape}")
    n_items = min(int(arr.shape[0]), int(max_items))
    if n_items <= 0:
        return []
    fast_enc = None
    try:
        import h3_fast_media as _fm  # type: ignore[import-not-found]

        fn = getattr(_fm, "encode_png_rgb_ptr", None)
        if callable(fn):
            fast_enc = fn
    except Exception:
        fast_enc = None

    def _encode_one(idx: int) -> str:
        frame = np.ascontiguousarray(np.clip(arr[idx][..., :RGB_CHANNELS] * UINT8_MAX_F, 0.0, UINT8_MAX_F), dtype=np.uint8)
        if fast_enc is not None:
            raw_png = bytes(fast_enc(int(frame.ctypes.data), int(frame.nbytes), int(frame.shape[1]), int(frame.shape[0]), True))
        else:
            buf = io.BytesIO()
            Image.fromarray(frame, mode="RGB").save(buf, format="PNG", compress_level=1)
            raw_png = buf.getvalue()
        return base64.b64encode(raw_png).decode("ascii")

    if n_items > 1:
        with ThreadPoolExecutor(max_workers=min(_facade.PNG_B64_WORKERS, n_items)) as pool:
            return list(pool.map(_encode_one, range(n_items)))
    return [_encode_one(0)]


def _save_video_to_bytes(obj: Any) -> bytes:
    with tempfile.TemporaryDirectory(prefix="h3_vref_") as td:
        tmp_mp4 = Path(td) / "clip.mp4"
        try:
            obj.save_to(str(tmp_mp4))
            if tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
                return tmp_mp4.read_bytes()
        except (AttributeError, TypeError):
            pass
        buf = io.BytesIO()
        obj.save_to(buf)
        return buf.getvalue()


def _video_input_to_b64(video_obj: Any) -> str:
    src = video_obj.get_stream_source() if hasattr(video_obj, "get_stream_source") else video_obj
    if src is None and callable(getattr(video_obj, "save_to", None)):
        raw = _facade._save_video_to_bytes(video_obj)
    elif isinstance(src, io.BytesIO):
        src.seek(0)
        raw = src.read()
        src.seek(0)
    elif isinstance(src, (bytes, bytearray)):
        raw = bytes(src)
    elif callable(getattr(src, "save_to", None)):
        raw = _facade._save_video_to_bytes(src)
    else:
        raw = Path(str(src)).read_bytes()
    return base64.b64encode(raw).decode("ascii")


def _audio_input_to_wav_b64(audio_obj: dict[str, Any]) -> str:
    import numpy as np

    wf = audio_obj["waveform"]
    sr = int(audio_obj["sample_rate"])
    arr = wf.detach().cpu().numpy() if hasattr(wf, "detach") else np.asarray(wf)
    if arr.ndim == AUDIO_NDIM_BATCHED:
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != AUDIO_NDIM_STEREO:
        raise ValueError(f"Expected AUDIO waveform [C, L] or [B, C, L], got shape {arr.shape}")
    channels = int(arr.shape[0])
    interleaved = np.clip(arr.T, -1.0, 1.0)
    pcm = (interleaved * PCM16_MAX).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wfh:
        wfh.setnchannels(channels)
        wfh.setsampwidth(PCM16_SAMPLE_WIDTH)
        wfh.setframerate(sr)
        wfh.writeframes(pcm)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _mp4_bytes_to_comfy_video(mp4_bytes: bytes) -> Any:
    from comfy_api.latest._input_impl.video_types import VideoFromFile  # type: ignore

    return VideoFromFile(io.BytesIO(mp4_bytes))


def _std_http_call(
    method: str,
    url: str,
    body: bytes | None = None,
    timeout_s: int = _facade.REMOTE_HTTP_OP_TIMEOUT_S,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=int(timeout_s)) as resp:
            return int(resp.status), resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        try:
            body_err = exc.read()
            hdrs_err = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}
        finally:
            exc.close()
        return int(exc.code), body_err, hdrs_err


def _post_jobs_with_idempotency_retry(
    http_fn: Callable[..., tuple[int, bytes, dict[str, str]]] | None,
    url: str,
    body_bytes: bytes,
    timeout_s: int,
    *,
    idempotency_key: str,
    extra_headers: dict[str, str] | None = None,
    interrupt_check_fn: Callable[[], None] | None = None,
    overall_deadline: float,
) -> tuple[int, bytes, dict[str, str]]:
    """Submit POST /jobs with an Idempotency-Key and bounded transient retry (safe against duplicate renders)."""
    retry_deadline = min(overall_deadline, time.monotonic() + _facade.REMOTE_TRANSIENT_RETRY_DEADLINE_S)
    backoff = _facade.REMOTE_TRANSIENT_RETRY_BASE_S
    last_exc: Exception | None = None
    idem_hdrs = {"Idempotency-Key": idempotency_key}
    if extra_headers:
        idem_hdrs.update(extra_headers)
    for attempt in range(_facade.REMOTE_TRANSIENT_RETRY_MAX):
        if interrupt_check_fn is not None:
            interrupt_check_fn()
        try:
            if http_fn is None:
                sc, sraw, sh = _facade._std_http_call("POST", url, body_bytes, timeout_s, extra_headers=idem_hdrs)
            else:
                try:
                    sc, sraw, sh = http_fn("POST", url, body_bytes, timeout_s, idem_hdrs)
                except TypeError:
                    sc, sraw, sh = http_fn("POST", url, body_bytes, timeout_s)
            if sc not in _facade.REMOTE_TRANSIENT_HTTP_CODES or attempt + 1 >= _facade.REMOTE_TRANSIENT_RETRY_MAX:
                return sc, sraw, sh
            last_exc = RuntimeError(f"Transient HTTP {sc} submitting {url}")
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            last_exc = exc
            if attempt + 1 >= _facade.REMOTE_TRANSIENT_RETRY_MAX:
                raise
        rem = retry_deadline - time.monotonic()
        if rem <= 0.0:
            if last_exc is not None:
                raise last_exc
            break
        time.sleep(min(backoff, rem))
        backoff = min(_facade.REMOTE_TRANSIENT_RETRY_MAX_S, backoff * 2.0)
    assert last_exc is not None
    raise last_exc


def _poll_get_with_transient_retry(
    call: Callable[[str, str, bytes | None, int], tuple[int, bytes, dict[str, str]]],
    url: str,
    timeout_s: int,
    *,
    interrupt_check_fn: Callable[[], None] | None = None,
    overall_deadline: float,
) -> tuple[int, bytes, dict[str, str]]:
    """Retry transient network/502/503/504 errors on async job status polls up to 5x / 15s."""
    retry_deadline = min(overall_deadline, time.monotonic() + _facade.REMOTE_TRANSIENT_RETRY_DEADLINE_S)
    backoff = _facade.REMOTE_TRANSIENT_RETRY_BASE_S
    last_exc: Exception | None = None
    for attempt in range(_facade.REMOTE_TRANSIENT_RETRY_MAX):
        if interrupt_check_fn is not None:
            interrupt_check_fn()
        try:
            sc, sraw, sh = call("GET", url, None, timeout_s)
            if sc not in _facade.REMOTE_TRANSIENT_HTTP_CODES or attempt + 1 >= _facade.REMOTE_TRANSIENT_RETRY_MAX:
                return sc, sraw, sh
            last_exc = RuntimeError(f"Transient HTTP {sc} polling {url}")
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            last_exc = exc
            if attempt + 1 >= _facade.REMOTE_TRANSIENT_RETRY_MAX:
                raise
        rem = retry_deadline - time.monotonic()
        if rem <= 0.0:
            if last_exc is not None:
                raise last_exc
            break
        time.sleep(min(backoff, rem))
        backoff = min(_facade.REMOTE_TRANSIENT_RETRY_MAX_S, backoff * 2.0)
    assert last_exc is not None
    raise last_exc


def _remote_post_via_async_jobs(
    url: str,
    payload: dict[str, Any],
    timeout_s: int,
    *,
    http_fn: Callable[[str, str, bytes | None, int], tuple[int, bytes, dict[str, str]]] | None = None,
    progress_fn: Callable[[int, int], None] | None = None,
    interrupt_check_fn: Callable[[], None] | None = None,
    poll_interval_s: float = _facade.REMOTE_ASYNC_POLL_S,
    payload_bytes: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[bytes, str]:
    """Submit via async /jobs with live ComfyUI ProgressBar + safe interrupt->/cancel forwarding (falls back to /generate)."""
    base = url.strip().rstrip("/")
    call = http_fn if http_fn is not None else _facade._std_http_call
    if interrupt_check_fn is not None:
        interrupt_check_fn()
    body_bytes = payload_bytes if payload_bytes is not None else json.dumps(payload).encode("utf-8")
    t_poll0 = time.monotonic()
    deadline = t_poll0 + float(timeout_s)
    wait_cap_deadline = t_poll0 + max(float(timeout_s), float(MAX_REMOTE_QUEUE_WAIT_S))
    idem_key = f"comfy-{uuid.uuid4().hex}"
    code, raw, _hdrs = _facade._post_jobs_with_idempotency_retry(
        http_fn,
        f"{base}/jobs",
        body_bytes,
        _facade.REMOTE_HTTP_OP_TIMEOUT_S,
        idempotency_key=idem_key,
        extra_headers=extra_headers,
        interrupt_check_fn=interrupt_check_fn,
        overall_deadline=deadline,
    )
    if code == _facade.HTTP_STATUS_NOT_FOUND:
        if http_fn is not None:
            sc, sraw, sh = call("POST", f"{base}/generate", body_bytes, int(timeout_s))
            if sc != _facade.HTTP_STATUS_OK:
                raise RuntimeError(
                    f"MiniMax H3 Video API HTTP {sc} at {base}/generate: {sraw.decode('utf-8', errors='replace')}"
                )
            return sraw, sh.get("x-h3-metrics") or "{}"
        return _facade._sync_remote_post(base, payload, timeout_s, payload_bytes=body_bytes)
    if code not in (_facade.HTTP_STATUS_OK, _facade.HTTP_STATUS_ACCEPTED):
        raise RuntimeError(f"MiniMax H3 Video API HTTP {code} at {base}/jobs: {raw.decode('utf-8', errors='replace')}")
    job_id = str(json.loads(raw.decode("utf-8")).get("job_id") or "")
    if not job_id:
        raise RuntimeError(f"MiniMax H3 Video API /jobs missing job_id: {raw.decode('utf-8', errors='replace')}")

    last_step = -1
    last_max = 0
    last_log_sig: tuple[str, int, int, int] | None = None
    terminal = False
    try:
        while time.monotonic() < deadline:
            if interrupt_check_fn is not None:
                interrupt_check_fn()
            sc, sraw, _sh = _facade._poll_get_with_transient_retry(
                call,
                f"{base}/jobs/{job_id}",
                _facade.REMOTE_HTTP_OP_TIMEOUT_S,
                interrupt_check_fn=interrupt_check_fn,
                overall_deadline=deadline,
            )
            if sc != _facade.HTTP_STATUS_OK:
                raise RuntimeError(f"MiniMax H3 Video API HTTP {sc} polling /jobs/{job_id}: {sraw.decode('utf-8', errors='replace')}")
            st_obj = json.loads(sraw.decode("utf-8"))
            status = str(st_obj.get("status") or "")
            step = int(st_obj.get("step") or 0)
            max_steps = max(1, int(st_obj.get("max_steps") or 1))
            attempt = int(st_obj.get("attempt") or 1)
            max_attempts = max(1, int(st_obj.get("max_attempts") or 1))
            stage = str(st_obj.get("stage") or status or "Working")
            if status == "queued" or stage.startswith(("Waiting", "SeedVR2 Paused")):
                deadline = min(wait_cap_deadline, time.monotonic() + float(timeout_s))
            log_sig = (stage, attempt, step, max_steps)
            if log_sig != last_log_sig:
                print(
                    f"[h3-remote] job={job_id} att {attempt}/{max_attempts} step {step}/{max_steps} ({stage})",
                    flush=True,
                )
                last_log_sig = log_sig
            if progress_fn is not None and (step != last_step or max_steps != last_max):
                progress_fn(step, max_steps)
                last_step, last_max = step, max_steps
            if status == "done":
                terminal = True
                res_deadline = max(deadline, time.monotonic() + _facade.REMOTE_TRANSIENT_RETRY_DEADLINE_S)
                rc, mp4_bytes, rhdrs = _facade._poll_get_with_transient_retry(
                    call,
                    f"{base}/jobs/{job_id}/result?consume=1",
                    max(_facade.REMOTE_HTTP_OP_TIMEOUT_S, int(timeout_s)),
                    interrupt_check_fn=interrupt_check_fn,
                    overall_deadline=res_deadline,
                )
                if rc != _facade.HTTP_STATUS_OK:
                    raise RuntimeError(
                        f"MiniMax H3 Video API HTTP {rc} fetching /jobs/{job_id}/result: {mp4_bytes.decode('utf-8', errors='replace')}"
                    )
                return mp4_bytes, rhdrs.get("x-h3-metrics") or "{}"
            if status == "cancelled":
                terminal = True
                raise RuntimeError(f"MiniMax H3 Video job {job_id} was cancelled.")
            if status == "failed":
                terminal = True
                raise RuntimeError(f"MiniMax H3 Video job {job_id} failed: {st_obj.get('error')}")
            if poll_interval_s > 0.0:
                time.sleep(poll_interval_s)
        raise RuntimeError(f"MiniMax H3 Video job {job_id} timed out after {timeout_s}s")
    except BaseException:
        if not terminal:
            try:
                call("POST", f"{base}/jobs/{job_id}/cancel", b"{}", _facade.REMOTE_HTTP_CANCEL_TIMEOUT_S)
            except Exception as exc:
                print(f"[h3-remote] WARN: cancel request for job {job_id} failed ({exc})", flush=True)
        raise


def _sync_remote_post(
    base: str,
    payload: dict[str, Any],
    timeout_s: int,
    *,
    payload_bytes: bytes | None = None,
) -> tuple[bytes, str]:
    endpoint = base + "/generate"
    body_bytes = payload_bytes if payload_bytes is not None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body_bytes,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=int(timeout_s)) as resp:
            mp4_bytes = resp.read()
            metrics = resp.headers.get("X-H3-Metrics") or "{}"
            return mp4_bytes, metrics
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        finally:
            exc.close()
        raise RuntimeError(f"MiniMax H3 Video API HTTP {exc.code} at {endpoint}: {body}") from exc
    except Exception as exc:
        raise RuntimeError(f"MiniMax H3 Video API request failed at {endpoint}: {exc}") from exc


def _default_remote_post(
    url: str,
    payload: dict[str, Any],
    timeout_s: int,
    *,
    payload_bytes: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[bytes, str]:
    pbar_box: list[Any] = [None]
    pbar_max: list[int] = [0]

    def _prog(step: int, max_steps: int) -> None:
        try:
            import comfy.utils  # type: ignore

            if pbar_box[0] is None or pbar_max[0] != max_steps:
                pbar_box[0] = comfy.utils.ProgressBar(max_steps)
                pbar_max[0] = max_steps
            pbar_box[0].update_absolute(min(step, max_steps), max_steps)
        except ImportError:
            pass
        except Exception as exc:
            print(f"[h3-remote] WARN: progress bar update failed ({exc})", flush=True)

    def _check_intr() -> None:
        try:
            import comfy.model_management as mm  # type: ignore

            fn = getattr(mm, "throw_exception_if_processing_interrupted", None)
            if callable(fn):
                fn()
        except ImportError:
            pass

    return _facade._remote_post_via_async_jobs(
        url,
        payload,
        timeout_s,
        progress_fn=_prog,
        interrupt_check_fn=_check_intr,
        payload_bytes=payload_bytes,
        extra_headers=extra_headers,
    )

_REMOTE_POST_FN: Callable[[str, dict[str, Any], int], tuple[bytes, str]] | None = None

_REMOTE_VIDEO_WRAP_FN: Callable[[bytes], Any] | None = None


class TTMiniMaxH3GenerateRemote:
    """Pure-HTTP MiniMax H3 v3 video generator for sandboxed/remote ComfyUI instances (zero local weights)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (REMOTE_MODE_LABELS, {"default": DEFAULT_REMOTE_MODE_LABEL}),
                "profile": (_facade.PROFILE_LABELS, {"default": _facade.DEFAULT_PROFILE_LABEL}),
                "tier": (_facade.TIER_LABELS, {"default": _facade.DEFAULT_TIER_LABEL}),
                "canvas": (_facade.CANVAS_LABELS, {"default": _facade.DEFAULT_CANVAS_LABEL}),
                "duration": (_facade.DURATION_LABELS, {"default": _facade.DEFAULT_DURATION_LABEL}),
                "seed": (
                    "INT",
                    {"default": _facade.DEFAULT_SEED, "min": 0, "max": _facade.MAX_SEED, "control_after_generate": True},
                ),
                "positive_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "integrated_multimodal_description:\n"
                            "[Shot 1] Already in continuous motion at 0.00 seconds, cinematic 35mm film footage.\n\n"
                            "overall_soundscape:\nNatural ambient room tone. No voices, no speech.\n\n"
                            "non_diegetic_music:\nN/A"
                        ),
                    },
                ),
            },
            "optional": {
                "negative_prompt": ("STRING", {"multiline": True, "default": _facade.CINEMA_NEGATIVE_BASE}),
                "first_frame": ("IMAGE", {"tooltip": "First keyframe (<Picture 1>) for fl2va mode."}),
                "last_frame": ("IMAGE", {"tooltip": "Optional ending keyframe (<Picture 2>) for fl2va mode."}),
                "ref_image_1": ("IMAGE", {"tooltip": "Primary Hero Face (<Picture 1>) for ref2va mode (accepts ImageBatch)."}),
                "ref_image_2": ("IMAGE", {"tooltip": "Optional Ref 2 (<Picture 2>) for ref2va mode."}),
                "ref_image_3": ("IMAGE", {"tooltip": "Optional Ref 3 (<Picture 3>) for ref2va mode."}),
                "ref_image_4": ("IMAGE", {"tooltip": "Optional Ref 4 (<Picture 4>) for ref2va mode."}),
                "ref_image_5": ("IMAGE", {"tooltip": "Optional Ref 5 (<Picture 5>) for ref2va mode."}),
                "ref_image_6": ("IMAGE", {"tooltip": "Optional Ref 6 (<Picture 6>) for ref2va mode."}),
                "ref_image_7": ("IMAGE", {"tooltip": "Optional Ref 7 (<Picture 7>) for ref2va mode."}),
                "ref_image_8": ("IMAGE", {"tooltip": "Optional Ref 8 (<Picture 8>) for ref2va mode."}),
                "ref_image_9": ("IMAGE", {"tooltip": "Optional Ref 9 (<Picture 9>) for ref2va mode."}),
                "ref_video_1": ("VIDEO", {"tooltip": "Optional Blender/reference video (<Video 1>, 17k+5 frames) for ref2va."}),
                "ref_video_2": ("VIDEO", {"tooltip": "Optional Blender/reference video (<Video 2>, 17k+5 frames) for ref2va."}),
                "ref_video_3": ("VIDEO", {"tooltip": "Optional Blender/reference video (<Video 3>, 17k+5 frames) for ref2va."}),
                "ref_audio_1": ("AUDIO", {"tooltip": "Optional reference audio (<Audio 1>) for ref2va."}),
                "ref_audio_2": ("AUDIO", {"tooltip": "Optional reference audio (<Audio 2>) for ref2va."}),
                "ref_audio_3": ("AUDIO", {"tooltip": "Optional reference audio (<Audio 3>) for ref2va."}),
                "ref_image_size": (REF_IMAGE_SIZE_OPTIONS, {"default": "match"}),
                "custom_width": (
                    "INT",
                    {"default": _facade.DEFAULT_CUSTOM_W, "min": _facade.MIN_DIM_PX, "max": _facade.MAX_DIM_PX, "step": _facade.CANVAS_MULTIPLE},
                ),
                "custom_height": (
                    "INT",
                    {"default": _facade.DEFAULT_CUSTOM_H, "min": _facade.MIN_DIM_PX, "max": _facade.MAX_DIM_PX, "step": _facade.CANVAS_MULTIPLE},
                ),
                "custom_frames": (
                    "INT",
                    {"default": _facade.DEFAULT_CUSTOM_FRAMES, "min": _facade.MIN_FRAMES, "max": _facade.MAX_FRAMES, "step": _facade.FRAME_GRID_STEP},
                ),
                "steps_override": ("INT", {"default": 0, "min": 0, "max": _facade.MAX_STEPS}),
                "cfg_video_override": (
                    "FLOAT",
                    {"default": _facade.MIN_OVERRIDE_DISABLE, "min": _facade.MIN_OVERRIDE_DISABLE, "max": _facade.MAX_CFG, "step": _facade.CFG_STEP},
                ),
                "eta_override": (
                    "FLOAT",
                    {"default": _facade.ETA_OVERRIDE_DISABLE, "min": _facade.ETA_MIN, "max": _facade.ETA_MAX, "step": _facade.ETA_STEP},
                ),
                "server_url": ("STRING", {"default": DEFAULT_REMOTE_API_URL}),
                "timeout_s": (
                    "INT",
                    {
                        "default": DEFAULT_REMOTE_TIMEOUT_S,
                        "min": MIN_REMOTE_TIMEOUT_S,
                        "max": MAX_REMOTE_TIMEOUT_S,
                        "step": REMOTE_TIMEOUT_STEP_S,
                    },
                ),
                "quality_gate": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Per-frame quality gate on >=39f clips: auto-retries bad seeds up to max_retries times.",
                    },
                ),
                "max_retries": (
                    "INT",
                    {
                        "default": QUALITY_GATE_MAX_RETRIES,
                        "min": 0,
                        "max": QUALITY_GATE_MAX_RETRIES,
                        "tooltip": "Maximum new-seed retries when quality_gate detects a defect (0..3).",
                    },
                ),
                "cfg_audio_override": (
                    "FLOAT",
                    {
                        "default": _facade.CFG_AUDIO_OVERRIDE_DISABLE,
                        "min": _facade.CFG_AUDIO_OVERRIDE_DISABLE,
                        "max": _facade.MAX_CFG,
                        "step": _facade.CFG_STEP,
                        "tooltip": "-1.0 (or 0.0) uses tier default (2.5 APG). Positive values override audio guidance scale.",
                    },
                ),
                "audio_mode": (
                    _facade.AUDIO_MODE_OPTIONS,
                    {
                        "default": _facade.AUDIO_MODE_OPTIONS[0],
                        "tooltip": "inherit uses the video guider (APG default); apg or cfg overrides audio guidance mode.",
                    },
                ),
                "normalize_lufs": (
                    "FLOAT",
                    {
                        "default": _facade.REMOTE_DEFAULT_LUFS,
                        "min": _facade.REMOTE_MIN_LUFS,
                        "max": _facade.REMOTE_MAX_LUFS,
                        "step": _facade.REMOTE_LUFS_STEP,
                        "tooltip": "Optional ITU-R BS.1770-4 loudness normalization (0.0 = off, -16.0 = broadcast stereo with -1 dBTP ceiling).",
                    },
                ),
                "shift_video_override": (
                    "FLOAT",
                    {
                        "default": _facade.MIN_OVERRIDE_DISABLE,
                        "min": _facade.MIN_OVERRIDE_DISABLE,
                        "max": _facade.MAX_SHIFT,
                        "step": _facade.SHIFT_STEP,
                        "tooltip": "0.0 = use locked tier shift_video (8.0 for Fast-48s 10st; 12.0 for 12st/16st).",
                    },
                ),
                "batch_id": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional batch tag shared across videos and images for one-click Priority targeting.",
                    },
                ),
                "lora_name": (
                    _facade._discover_remote_lora_choices(),
                    {
                        "default": _facade.DEFAULT_LORA_NONE_LABEL,
                        "tooltip": "Optional runtime project LoRA ID from GET /v1/loras (or 'None (Main Model)' for Main weights).",
                    },
                ),
                "lora_scale": (
                    "FLOAT",
                    {
                        "default": _facade.DEFAULT_LORA_SCALE,
                        "min": _facade.LORA_SCALE_MIN,
                        "max": _facade.LORA_SCALE_MAX,
                        "step": _facade.LORA_SCALE_STEP,
                        "tooltip": "Runtime LoRA merge scale in [-4.0, 4.0] (1.0 default).",
                    },
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, lora_name: Any = _facade.DEFAULT_LORA_NONE_LABEL, **_kwargs: Any) -> bool | str:
        return _facade._validate_lora_name_input(lora_name)

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "metrics_json")
    FUNCTION = "generate"
    CATEGORY = "Tenstorrent/MiniMaxH3"

    def generate(
        self,
        mode: str,
        profile: str,
        tier: str,
        canvas: str,
        duration: str,
        seed: int,
        positive_prompt: str,
        negative_prompt: str = _facade.CINEMA_NEGATIVE_BASE,
        first_frame=None,
        last_frame=None,
        ref_image_1=None,
        ref_image_2=None,
        ref_image_3=None,
        ref_image_4=None,
        ref_image_5=None,
        ref_image_6=None,
        ref_image_7=None,
        ref_image_8=None,
        ref_image_9=None,
        ref_video_1=None,
        ref_video_2=None,
        ref_video_3=None,
        ref_audio_1=None,
        ref_audio_2=None,
        ref_audio_3=None,
        ref_image_size: str = "match",
        custom_width: int = _facade.DEFAULT_CUSTOM_W,
        custom_height: int = _facade.DEFAULT_CUSTOM_H,
        custom_frames: int = _facade.DEFAULT_CUSTOM_FRAMES,
        steps_override: int = 0,
        cfg_video_override: float = _facade.MIN_OVERRIDE_DISABLE,
        eta_override: float = _facade.ETA_OVERRIDE_DISABLE,
        server_url: str = DEFAULT_REMOTE_API_URL,
        timeout_s: int = DEFAULT_REMOTE_TIMEOUT_S,
        quality_gate: bool = True,
        max_retries: int = QUALITY_GATE_MAX_RETRIES,
        cfg_audio_override: float = _facade.CFG_AUDIO_OVERRIDE_DISABLE,
        audio_mode: str = "inherit",
        normalize_lufs: float = _facade.REMOTE_DEFAULT_LUFS,
        shift_video_override: float = _facade.MIN_OVERRIDE_DISABLE,
        batch_id: str = "",
        lora_name: str = _facade.DEFAULT_LORA_NONE_LABEL,
        lora_scale: float = _facade.DEFAULT_LORA_SCALE,
    ):
        lora_id = _facade._normalize_lora_name(lora_name)
        lora_scale_val = _facade._validate_lora_scale(lora_scale)
        mode_key = resolve_remote_mode_key(mode)
        profile_key = _facade.resolve_profile_key(profile)
        tier_spec = _facade.resolve_tier(tier)
        width, height = _facade.resolve_canvas(canvas, custom_width, custom_height)
        length = _facade.resolve_duration(duration, custom_frames)

        has_kf = first_frame is not None or last_frame is not None
        has_refs = any(
            x is not None
            for x in (
                ref_image_1, ref_image_2, ref_image_3, ref_image_4, ref_image_5,
                ref_image_6, ref_image_7, ref_image_8, ref_image_9,
                ref_video_1, ref_video_2, ref_video_3,
                ref_audio_1, ref_audio_2, ref_audio_3,
            )
        )
        if mode_key == "t2va" and (has_kf or has_refs):
            raise ValueError("t2va mode does not use keyframes or reference media; switch mode to fl2va or ref2va.")
        if mode_key == "fl2va" and has_refs:
            raise ValueError("fl2va mode uses first_frame/last_frame, not ref_image_*/ref_video_*/ref_audio_*; switch mode to ref2va.")
        if mode_key == "ref2va" and has_kf:
            raise ValueError("ref2va mode uses ref_image_1..9, not first_frame/last_frame; switch mode to fl2va or wire into ref_image_1.")

        ca_raw = float(cfg_audio_override)
        if not math.isfinite(ca_raw) or ca_raw < _facade.CFG_AUDIO_OVERRIDE_DISABLE or ca_raw > _facade.MAX_CFG:
            raise ValueError(
                f"cfg_audio_override must be finite and in [{_facade.CFG_AUDIO_OVERRIDE_DISABLE}, {_facade.MAX_CFG}], got {cfg_audio_override!r}"
            )
        am = str(audio_mode).strip().lower()
        if am not in _facade.VALID_AUDIO_MODES:
            raise ValueError(f"audio_mode must be one of {sorted(_facade.VALID_AUDIO_MODES)}, got {audio_mode!r}")
        lufs_val = float(normalize_lufs)
        if not math.isfinite(lufs_val) or lufs_val < _facade.REMOTE_MIN_LUFS or lufs_val > _facade.REMOTE_MAX_LUFS:
            raise ValueError(
                f"normalize_lufs must be finite and in [{_facade.REMOTE_MIN_LUFS}, {_facade.REMOTE_MAX_LUFS}], got {normalize_lufs!r}"
            )
        sv_raw = float(shift_video_override)
        if not math.isfinite(sv_raw) or sv_raw < 0.0 or sv_raw > _facade.MAX_SHIFT:
            raise ValueError(
                f"shift_video_override must be finite and in [0.0, {_facade.MAX_SHIFT}], got {shift_video_override!r}"
            )

        payload: dict[str, Any] = {
            "mode": mode_key,
            "profile": profile_key,
            "tier": tier_spec.key,
            "width": width,
            "height": height,
            "length": length,
            "seed": int(seed),
            "positive_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "ref_image_size": ref_image_size,
            "steps_override": int(steps_override),
            "cfg_video_override": float(cfg_video_override),
            "eta_override": float(eta_override),
            "quality_gate": bool(quality_gate) if length >= QUALITY_GATE_REMOTE_MIN_FRAMES else False,
            "max_retries": max(0, min(QUALITY_GATE_MAX_RETRIES, int(max_retries))),
            "cfg_audio_override": ca_raw,
            "audio_mode": am,
            "normalize_lufs": lufs_val,
            "lora_name": lora_id,
            "lora_scale": (_facade.DEFAULT_LORA_SCALE if not lora_id else lora_scale_val),
        }
        if sv_raw > 0.0:
            payload["shift_video_override"] = sv_raw
        if isinstance(batch_id, str) and batch_id.strip():
            payload["batch_id"] = batch_id.strip()

        if mode_key == "fl2va":
            if first_frame is not None:
                ff_list = _facade._tensor_frames_to_png_b64_list(first_frame, max_items=1)
                if not ff_list:
                    raise ValueError("first_frame IMAGE tensor batch is empty")
                payload["first_frame_b64"] = ff_list[0]
            if last_frame is not None:
                lf_list = _facade._tensor_frames_to_png_b64_list(last_frame, max_items=1)
                if not lf_list:
                    raise ValueError("last_frame IMAGE tensor batch is empty")
                payload["last_frame_b64"] = lf_list[0]
        elif mode_key == "ref2va":
            ref_imgs: list[str] = []
            for img in (
                ref_image_1,
                ref_image_2,
                ref_image_3,
                ref_image_4,
                ref_image_5,
                ref_image_6,
                ref_image_7,
                ref_image_8,
                ref_image_9,
            ):
                if img is not None and len(ref_imgs) < MAX_REMOTE_REFS:
                    ref_imgs.extend(_facade._tensor_frames_to_png_b64_list(img, max_items=MAX_REMOTE_REFS - len(ref_imgs)))
            if ref_imgs:
                payload["ref_images_b64"] = ref_imgs
            ref_vids = [_facade._video_input_to_b64(v) for v in (ref_video_1, ref_video_2, ref_video_3) if v is not None]
            if ref_vids:
                payload["ref_videos_b64"] = ref_vids[:_facade.REMOTE_MAX_VIDEOS]
            ref_auds = [_facade._audio_input_to_wav_b64(a) for a in (ref_audio_1, ref_audio_2, ref_audio_3) if a is not None]
            if ref_auds:
                payload["ref_audios_b64"] = ref_auds[:_facade.REMOTE_MAX_AUDIOS]

        body_bytes = json.dumps(payload).encode("utf-8")
        est_bytes = len(body_bytes)
        if est_bytes > _facade.REMOTE_MAX_PAYLOAD_BYTES:
            raise ValueError(
                f"Encoded remote video payload ({est_bytes} B) exceeds gateway limit {_facade.REMOTE_MAX_PAYLOAD_BYTES} B; "
                "trim reference video length or reduce ref image resolution."
            )

        wrap_fn = _facade._REMOTE_VIDEO_WRAP_FN if _facade._REMOTE_VIDEO_WRAP_FN is not None else _facade._mp4_bytes_to_comfy_video
        if _facade._REMOTE_POST_FN is not None:
            mp4_bytes, metrics_json = _facade._REMOTE_POST_FN(server_url, payload, int(timeout_s))
        else:
            mp4_bytes, metrics_json = _facade._default_remote_post(
                server_url, payload, int(timeout_s), payload_bytes=body_bytes
            )
        return (wrap_fn(mp4_bytes), metrics_json)

DEFAULT_GATE_MAX_P16 = 2.2

DEFAULT_GATE_MAX_P8 = 1.9

GATE_THRESHOLD_MIN = 0.5

GATE_THRESHOLD_MAX = 10.0

GATE_THRESHOLD_STEP = 0.05

GATE_DEFAULT_FPS = 24.0

GATE_MIN_FPS = 1.0

GATE_MAX_FPS = 120.0

GATE_FPS_STEP = 0.5

GATE_DEFAULT_SAMPLE_RATE = 32000


class TTMiniMaxH3QualityGate:
    """In-memory per-frame video + audio quality gate (dot-grid, detail, flicker, clipping, silence, AV sync)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "max_p16": (
                    "FLOAT",
                    {
                        "default": DEFAULT_GATE_MAX_P16,
                        "min": GATE_THRESHOLD_MIN,
                        "max": GATE_THRESHOLD_MAX,
                        "step": GATE_THRESHOLD_STEP,
                    },
                ),
                "max_p8": (
                    "FLOAT",
                    {
                        "default": DEFAULT_GATE_MAX_P8,
                        "min": GATE_THRESHOLD_MIN,
                        "max": GATE_THRESHOLD_MAX,
                        "step": GATE_THRESHOLD_STEP,
                    },
                ),
                "strict_raise": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "When true, raises RuntimeError on gate failure instead of passing through.",
                    },
                ),
                "audio": ("AUDIO",),
                "fps": (
                    "FLOAT",
                    {
                        "default": GATE_DEFAULT_FPS,
                        "min": GATE_MIN_FPS,
                        "max": GATE_MAX_FPS,
                        "step": GATE_FPS_STEP,
                        "tooltip": "Video FPS used to verify AV duration sync when audio is connected.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "BOOLEAN", "STRING", "IMAGE")
    RETURN_NAMES = ("images", "passed", "report_json", "worst_frame")
    FUNCTION = "check"
    OUTPUT_NODE = True
    CATEGORY = "Tenstorrent/MiniMaxH3"

    def check(
        self,
        images,
        max_p16: float = DEFAULT_GATE_MAX_P16,
        max_p8: float = DEFAULT_GATE_MAX_P8,
        strict_raise: bool = False,
        audio=None,
        fps: float = GATE_DEFAULT_FPS,
    ):
        import numpy as np
        import torch

        pack_dir = str(Path(__file__).resolve().parent)
        tools_root = str(Path(__file__).resolve().parent.parent)
        for cand in (pack_dir, tools_root):
            if cand not in sys.path:
                sys.path.insert(0, cand)
        h3_card_dir = "./tt_minimax_h3"
        if os.path.isdir(h3_card_dir) and h3_card_dir not in sys.path:
            sys.path.append(h3_card_dir)
        import h3_frame_gate as fg

        arr = images.detach().cpu().numpy() if hasattr(images, "detach") else np.asarray(images)
        if arr.ndim == IMAGE_NDIM_SINGLE:
            arr = arr[None, ...]
        if arr.ndim != IMAGE_NDIM_BATCHED or int(arr.shape[0]) < 1 or int(arr.shape[-1]) < RGB_CHANNELS:
            raise ValueError(f"images must have shape [B>=1, H, W, C>=3], got {tuple(arr.shape)}")
        frames_u8 = np.clip(arr[..., :RGB_CHANNELS] * UINT8_MAX_F, 0.0, UINT8_MAX_F).round().astype(np.uint8)
        thr = fg.GateThresholds(max_p16=float(max_p16), max_p8=float(max_p8))
        rep = fg.evaluate_frames(frames_u8, thresholds=thr)
        summary = rep.to_summary_dict()
        all_passed = bool(rep.passed)
        all_failures = list(rep.failures)

        if audio is not None and isinstance(audio, dict) and "waveform" in audio:
            import h3_audio_gate as ag

            wf = audio["waveform"]
            wf_np = wf.detach().cpu().numpy() if hasattr(wf, "detach") else np.asarray(wf)
            sr = int(audio.get("sample_rate", GATE_DEFAULT_SAMPLE_RATE))
            eff_fps = float(fps) if (math.isfinite(float(fps)) and float(fps) > 0.0) else GATE_DEFAULT_FPS
            vid_dur_s = float(arr.shape[0]) / eff_fps
            a_rep = ag.evaluate_waveform(wf_np, sample_rate=sr, video_duration_s=vid_dur_s)
            summary["audio_gate"] = a_rep.to_summary_dict()
            if not a_rep.passed:
                all_passed = False
                all_failures.extend(f"audio:{f}" for f in a_rep.failures)
            summary["passed"] = all_passed
            summary["failures"] = all_failures

        rep_json = json.dumps(summary)
        worst_idx = int(rep.worst_frames[0]) if rep.worst_frames else 0
        worst_idx = max(0, min(int(arr.shape[0]) - 1, worst_idx))
        if hasattr(images, "ndim") and images.ndim == IMAGE_NDIM_BATCHED:
            sliced_w = images[worst_idx : worst_idx + 1]
            worst_t = sliced_w.clone().contiguous() if hasattr(sliced_w, "clone") else sliced_w
        else:
            worst_t = torch.from_numpy(arr[worst_idx : worst_idx + 1].copy())
        if strict_raise and not all_passed:
            c3_mods = _facade._iter_h3_3card_modules()
            if not c3_mods:
                try:
                    import h3_3card_nodes as c3  # type: ignore[import-not-found]

                    c3_mods = [c3]
                except Exception:
                    c3_mods = []
            for c3_m in c3_mods:
                discard_fn = getattr(c3_m, "discard_preencoded_streams", None)
                if callable(discard_fn):
                    try:
                        discard_fn()
                    except Exception:
                        pass
            raise RuntimeError(f"MiniMax H3 Quality Gate FAILED: {'; '.join(all_failures)}")
        badge = (
            f"PASS | p16={rep.max_p16:.2f} p8={rep.max_p8:.2f}"
            if all_passed
            else f"FAIL | {'; '.join(all_failures)}"
        )
        return {"ui": {"text": [badge]}, "result": (images, all_passed, rep_json, worst_t)}


class TTMiniMaxH3StackSwitch:
    """Inspect or safely switch host between h3image and flux3 via the idle-guarded :8197/stack API."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target_stack": (
                    _facade.STACK_SWITCH_TARGETS,
                    {
                        "default": "status",
                        "tooltip": "status = inspect active stack/lock/busy state; h3image or flux3 = idle-guarded switch (~25-60s).",
                    },
                ),
            },
            "optional": {
                "video_api_url": (
                    "STRING",
                    {
                        "default": DEFAULT_REMOTE_API_URL,
                        "tooltip": "Guarded h3-video-api URL (default http://127.0.0.1:8197).",
                    },
                ),
                "timeout_s": (
                    "INT",
                    {
                        "default": _facade.STACK_SWITCH_DEFAULT_TIMEOUT_S,
                        "min": _facade.STACK_SWITCH_MIN_TIMEOUT_S,
                        "max": _facade.STACK_SWITCH_MAX_TIMEOUT_S,
                        "step": _facade.STACK_SWITCH_TIMEOUT_STEP_S,
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("active_stack", "status_json")
    FUNCTION = "switch"
    OUTPUT_NODE = True
    CATEGORY = "Tenstorrent/MiniMaxH3"

    @classmethod
    def IS_CHANGED(cls, **_kwargs: Any) -> float:
        return float("nan")

    def switch(
        self,
        target_stack: str = "status",
        video_api_url: str = DEFAULT_REMOTE_API_URL,
        timeout_s: int = _facade.STACK_SWITCH_DEFAULT_TIMEOUT_S,
    ) -> dict[str, Any]:
        target = str(target_stack or "status").strip().lower()
        if target not in _facade.VALID_STACK_SWITCH_TARGETS:
            raise ValueError(f"Unsupported target_stack {target_stack!r}; expected one of {_facade.STACK_SWITCH_TARGETS}")
        base = str(video_api_url or DEFAULT_REMOTE_API_URL).strip().rstrip("/")
        parsed = urllib.parse.urlparse(base)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"video_api_url must use http:// or https://, got {video_api_url!r}")
        call = _facade._STACK_HTTP_FN if _facade._STACK_HTTP_FN is not None else _facade._std_stack_http_call
        if target == "status":
            try:
                code, raw, _hdrs = call("GET", f"{base}/stack", None, min(int(timeout_s), _facade.REMOTE_HTTP_OP_TIMEOUT_S), None)
            except Exception as exc:
                raise RuntimeError(f"Failed to reach MiniMax H3 stack API at {base}/stack: {exc}") from exc
            if code != _facade.HTTP_STATUS_OK:
                raise RuntimeError(_facade._format_stack_http_error(code, raw, "status"))
            data = json.loads(raw.decode("utf-8"))
            active = str(data.get("active_stack") or "unknown")
            pretty = json.dumps(data, indent=2)
            return {"ui": {"active_stack": [active], "status_json": [pretty]}, "result": (active, pretty)}

        print(f"[tt-h3-stack] Switching host stack -> {target} (~25-60s)...", flush=True)
        try:
            import comfy.model_management as mm  # type: ignore

            intr_fn = getattr(mm, "throw_exception_if_processing_interrupted", None)
            if callable(intr_fn):
                intr_fn()
        except ImportError:
            intr_fn = None
        pbar = None
        try:
            import comfy.utils  # type: ignore

            pbar = comfy.utils.ProgressBar(_facade.STACK_SWITCH_PROGRESS_STEPS)
            pbar.update_absolute(1, _facade.STACK_SWITCH_PROGRESS_STEPS)
        except Exception:
            pbar = None
        payload, headers = _facade._build_stack_switch_request(target, base)
        req_body = json.dumps(payload).encode("utf-8")
        req_timeout = int(timeout_s) + _facade.STACK_SWITCH_CLIENT_MARGIN_S
        if callable(intr_fn):
            done_ev = threading.Event()
            res_box: list[tuple[int, bytes, dict[str, str]]] = []
            err_box: list[BaseException] = []

            def _do_switch_http() -> None:
                try:
                    res_box.append(call("POST", f"{base}/stack", req_body, req_timeout, headers))
                except BaseException as exc:
                    err_box.append(exc)
                finally:
                    done_ev.set()

            th = threading.Thread(target=_do_switch_http, name="h3-stack-switch", daemon=True)
            th.start()
            while not done_ev.wait(timeout=_facade.STACK_SWITCH_INTR_POLL_S):
                intr_fn()
            intr_fn()
            if err_box:
                raise RuntimeError(
                    f"Failed to switch MiniMax H3 stack to {target!r} via {base}/stack: {err_box[0]}"
                ) from err_box[0]
            code, raw, _hdrs = res_box[0]
        else:
            try:
                code, raw, _hdrs = call("POST", f"{base}/stack", req_body, req_timeout, headers)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to switch MiniMax H3 stack to {target!r} via {base}/stack: {exc}"
                ) from exc
        if code != _facade.HTTP_STATUS_OK:
            raise RuntimeError(_facade._format_stack_http_error(code, raw, target))
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or not data.get("ok"):
            raise RuntimeError(_facade._format_stack_http_error(code, raw, target))
        if data.get("switched"):
            _facade._reset_local_card_client_state()
        if pbar is not None:
            try:
                pbar.update_absolute(_facade.STACK_SWITCH_PROGRESS_STEPS, _facade.STACK_SWITCH_PROGRESS_STEPS)
            except Exception:
                pass
        active = str(data.get("active_stack") or target)
        pretty = json.dumps(data, indent=2)
        print(f"[tt-h3-stack] Stack ready: {active} ({data.get('elapsed_s', 0.0)}s)", flush=True)
        return {"ui": {"active_stack": [active], "status_json": [pretty]}, "result": (active, pretty)}

EXTRACT_FRAME_MODES = ["last", "first", "index"]

VALID_EXTRACT_FRAME_MODES = frozenset(EXTRACT_FRAME_MODES)

EXTRACT_FRAME_INDEX_MIN = -10000

EXTRACT_FRAME_INDEX_MAX = 10000


class TTMiniMaxH3ExtractFrame:
    """Zero-dependency one-wire continuity node extracting [1, H, W, C] frame from a video IMAGE batch."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "mode": (
                    EXTRACT_FRAME_MODES,
                    {
                        "default": "last",
                        "tooltip": "Extract the last frame (shot-to-shot continuity), first frame, or an explicit frame_index.",
                    },
                ),
            },
            "optional": {
                "frame_index": (
                    "INT",
                    {
                        "default": 0,
                        "min": EXTRACT_FRAME_INDEX_MIN,
                        "max": EXTRACT_FRAME_INDEX_MAX,
                        "step": 1,
                        "tooltip": "0-based frame index used when mode='index' (negative indices count from the end; clamped).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frame",)
    FUNCTION = "extract"
    CATEGORY = "Tenstorrent/MiniMaxH3"

    def extract(self, images, mode: str = "last", frame_index: int = 0):
        mode_clean = str(mode or "").strip().lower()
        if mode_clean not in VALID_EXTRACT_FRAME_MODES:
            raise ValueError(f"Unsupported extract mode {mode!r}; expected one of {EXTRACT_FRAME_MODES}")
        if isinstance(frame_index, bool):
            raise ValueError(f"frame_index must be an int, got {frame_index!r}")
        idx_req = int(frame_index)

        ndim = getattr(images, "ndim", None)
        if ndim == IMAGE_NDIM_SINGLE:
            batch = images[None, ...]
        elif ndim == IMAGE_NDIM_BATCHED:
            batch = images
        else:
            raise ValueError(f"Expected IMAGE tensor with 3 or 4 dims, got shape {getattr(images, 'shape', None)!r}")

        n_frames = int(batch.shape[0])
        if n_frames < 1:
            raise ValueError("Cannot extract frame from an empty IMAGE batch")

        if mode_clean == "first":
            idx = 0
        elif mode_clean == "last":
            idx = n_frames - 1
        else:
            idx = (n_frames + idx_req) if idx_req < 0 else idx_req
            idx = max(0, min(n_frames - 1, idx))

        sliced = batch[idx : idx + 1]
        if hasattr(sliced, "clone"):
            out = sliced.clone().contiguous()
        elif hasattr(sliced, "copy"):
            out = sliced.copy()
        else:
            out = sliced
        return (out,)


class TTMiniMaxH3ExtractVideoFrame:
    """Direct-seek VIDEO -> [1, H, W, 3] IMAGE continuity node (works on both local :8188 & remote :8196)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "mode": (
                    EXTRACT_FRAME_MODES,
                    {
                        "default": "last",
                        "tooltip": "Extract last frame (shot-to-shot continuity), first frame, or an explicit frame_index directly from VIDEO.",
                    },
                ),
            },
            "optional": {
                "frame_index": (
                    "INT",
                    {
                        "default": 0,
                        "min": EXTRACT_FRAME_INDEX_MIN,
                        "max": EXTRACT_FRAME_INDEX_MAX,
                        "step": 1,
                        "tooltip": "0-based frame index used when mode='index' (negative indices count from the end; clamped).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frame",)
    FUNCTION = "extract"
    CATEGORY = "Tenstorrent/MiniMaxH3"

    @staticmethod
    def _extract_via_pyav(source: Any, mode_clean: str, idx_req: int):
        import av  # type: ignore[import-not-found]
        import numpy as np
        import torch

        orig_pos: int | None = None
        if hasattr(source, "tell") and hasattr(source, "seek"):
            try:
                orig_pos = int(source.tell())
            except Exception:
                orig_pos = None
            source.seek(0)
        try:
            with av.open(source) as container:
                if not container.streams.video:
                    raise ValueError("VIDEO contains no video streams")
                vstream = container.streams.video[0]
                picked_frame: Any = None
                if mode_clean == "first":
                    for frame in container.decode(vstream):
                        picked_frame = frame
                        break
                elif mode_clean == "last":
                    dur_sec = None
                    if vstream.duration is not None and vstream.time_base is not None:
                        dur_sec = float(vstream.duration * vstream.time_base)
                    elif container.duration is not None:
                        dur_sec = float(container.duration) / float(_facade.AV_TIME_BASE_FALLBACK)
                    start_sec = (
                        float(vstream.start_time * vstream.time_base)
                        if (vstream.start_time is not None and vstream.time_base is not None)
                        else 0.0
                    )
                    if dur_sec is not None and dur_sec > _facade.EXTRACT_VIDEO_TAIL_SEEK_S:
                        try:
                            target_sec = max(start_sec, start_sec + dur_sec - _facade.EXTRACT_VIDEO_TAIL_SEEK_S)
                            target_ts = int(target_sec * _facade.AV_TIME_BASE_FALLBACK)
                            container.seek(target_ts, backward=True)
                        except Exception:
                            pass
                    for frame in container.decode(vstream):
                        picked_frame = frame
                    if picked_frame is None:
                        container.seek(0)
                        for frame in container.decode(vstream):
                            picked_frame = frame
                else:
                    if idx_req >= 0:
                        last_frame: Any = None
                        for i, frame in enumerate(container.decode(vstream)):
                            last_frame = frame
                            if i == idx_req:
                                picked_frame = frame
                                break
                        if picked_frame is None:
                            picked_frame = last_frame
                    else:
                        ring: deque[Any] = deque(maxlen=abs(idx_req))
                        for frame in container.decode(vstream):
                            ring.append(frame)
                        if ring:
                            picked_frame = ring[0]
                if picked_frame is None:
                    raise ValueError("VIDEO contains no decodable video frames")
                picked_rgb = picked_frame.to_ndarray(format="rgb24")
                arr_f = picked_rgb.astype(np.float32) / UINT8_MAX_F
                return torch.from_numpy(arr_f).unsqueeze(0).contiguous()
        finally:
            if orig_pos is not None and hasattr(source, "seek"):
                try:
                    source.seek(orig_pos)
                except Exception:
                    pass

    def extract(self, video, mode: str = "last", frame_index: int = 0):
        mode_clean = str(mode or "").strip().lower()
        if mode_clean not in VALID_EXTRACT_FRAME_MODES:
            raise ValueError(f"Unsupported extract mode {mode!r}; expected one of {EXTRACT_FRAME_MODES}")
        if isinstance(frame_index, bool):
            raise ValueError(f"frame_index must be an int, got {frame_index!r}")
        idx_req = int(frame_index)

        # Fast path: seek directly on underlying file/BytesIO stream via PyAV (avoids decoding all 243 frames!)
        stream_src = None
        if isinstance(video, (str, Path)):
            stream_src = str(video)
        elif isinstance(video, (bytes, bytearray)):
            stream_src = io.BytesIO(bytes(video))
        elif callable(getattr(video, "get_stream_source", None)):
            try:
                stream_src = video.get_stream_source()
                if isinstance(stream_src, (bytes, bytearray)):
                    stream_src = io.BytesIO(bytes(stream_src))
            except Exception:
                stream_src = None
        if stream_src is not None:
            try:
                return (self._extract_via_pyav(stream_src, mode_clean, idx_req),)
            except ImportError:
                pass
            except Exception:
                if isinstance(video, (str, Path)):
                    raise

        if callable(getattr(video, "get_components", None)):
            comp = video.get_components()
            imgs = getattr(comp, "images", None)
            if imgs is not None:
                return TTMiniMaxH3ExtractFrame().extract(imgs, mode=mode_clean, frame_index=idx_req)

        if callable(getattr(video, "save_to", None)):
            with tempfile.TemporaryDirectory(prefix="h3_vframe_") as td:
                tmp_mp4 = os.path.join(td, "clip.mp4")
                video.save_to(tmp_mp4)
                return (self._extract_via_pyav(tmp_mp4, mode_clean, idx_req),)

        raise TypeError(f"Unsupported VIDEO object for TTMiniMaxH3ExtractVideoFrame: {type(video).__name__}")
