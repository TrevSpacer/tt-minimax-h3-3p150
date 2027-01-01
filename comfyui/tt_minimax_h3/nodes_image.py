# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3-Image (:8199) ComfyUI node and stack-switch/token HTTP helpers (100% :8196-safe)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import base64
import io
import ipaddress
import json
import os
import socket
import sys
import time
import urllib.request

from . import nodes as _facade


def _load_core_io_module() -> Any:
    """Import h3_core_io via package/sibling search (100% :8196-safe, zero H3_DIR/scheduler dep)."""
    here = Path(__file__).resolve().parent
    for cand in (here, here.parent, here.parent.parent / "tt_minimax_h3"):
        c_str = str(cand)
        if cand.is_dir() and c_str not in sys.path:
            sys.path.insert(0, c_str)
    import h3_core_io as cio_mod  # type: ignore[import-not-found]

    return cio_mod


def _read_owner_token() -> str | None:
    tok_path = (os.environ.get("H3_OWNER_TOKEN_FILE") or DEFAULT_OWNER_TOKEN_FILE).strip()
    if not tok_path:
        return None
    cio = _load_core_io_module()
    return cio.read_owner_token_file(
        tok_path,
        min_chars=1,
        max_bytes=MAX_OWNER_TOKEN_BYTES,
        require_uid=False,
        forbidden_mode_mask=0,
        nonblock=True,
    )


DEFAULT_IMAGE_API_URL = "http://127.0.0.1:8199"

MAX_IMAGE_REFS = 16

IMAGE_MIN_DIM_PX = 512

IMAGE_MAX_DIM_PX = 5472

IMAGE_DEFAULT_DIM_PX = 2048

IMAGE_DEFAULT_STEPS = 6

IMAGE_MIN_STEPS = 1

IMAGE_MAX_STEPS = 12

IMAGE_DEFAULT_TIMEOUT_S = 300

IMAGE_MIN_TIMEOUT_S = 15

IMAGE_MAX_TIMEOUT_S = 900

IMAGE_TIMEOUT_STEP_S = 15

IMAGE_SIZE_TABLE: tuple[tuple[str | None, str], ...] = (
    ("2048x2048", "2048x2048 · 4 MP Square (1:1 · ~2s) [Default]"),
    ("4096x4096", "4096x4096 · 16 MP Ultra Square (1:1 · ~7s)"),
    ("2048x1120", "2048x1120 · 2.3 MP Cinema 16:9 (~2.5s)"),
    ("2752x1536", "2752x1536 · 4 MP Cinema 16:9"),
    ("5472x3072", "5472x3072 · 16 MP Cinema 16:9"),
    ("1536x2752", "1536x2752 · 4 MP Portrait 9:16"),
    ("3072x5472", "3072x5472 · 16 MP Portrait 9:16"),
    (None, "Auto (Match Ref 1 Aspect)"),
    ("custom", "Custom (use custom_width & custom_height below)"),
)

IMAGE_SIZE_LABELS = [label for _, label in IMAGE_SIZE_TABLE]

IMAGE_SIZE_LABEL_TO_VAL = {label: val for val, label in IMAGE_SIZE_TABLE}

DEFAULT_IMAGE_SIZE_LABEL = IMAGE_SIZE_LABELS[0]

IMAGE_DEFAULT_MIN_AREA = 2048 * 2048

IMAGE_MIN_AREA_TABLE: tuple[tuple[int, str], ...] = (
    (IMAGE_DEFAULT_MIN_AREA, "4 MP (2048x2048) [Default]"),
    (4096 * 4096, "16 MP (4096x4096)"),
    (1024 * 1024, "1 MP (1024x1024)"),
)

IMAGE_MIN_AREA_LABELS = [label for _, label in IMAGE_MIN_AREA_TABLE]

IMAGE_MIN_AREA_LABEL_TO_VAL = {label: val for val, label in IMAGE_MIN_AREA_TABLE}

DEFAULT_IMAGE_MIN_AREA_LABEL = IMAGE_MIN_AREA_LABELS[0]


def resolve_image_size(size_preset: str, custom_width: int, custom_height: int) -> str | None:
    val = IMAGE_SIZE_LABEL_TO_VAL.get(size_preset, size_preset)
    if val is None or val == "auto":
        return None
    if val == "custom":
        w = max(IMAGE_MIN_DIM_PX, min(IMAGE_MAX_DIM_PX, int(round(int(custom_width) / _facade.CANVAS_MULTIPLE)) * _facade.CANVAS_MULTIPLE))
        h = max(IMAGE_MIN_DIM_PX, min(IMAGE_MAX_DIM_PX, int(round(int(custom_height) / _facade.CANVAS_MULTIPLE)) * _facade.CANVAS_MULTIPLE))
        return f"{w}x{h}"
    return str(val)

IMAGE_ASYNC_POLL_INIT_S = 0.15

IMAGE_ASYNC_POLL_MAX_S = 0.35

IMAGE_ASYNC_POLL_STEP_S = 0.05

IMAGE_ASYNC_POLL_S = IMAGE_ASYNC_POLL_INIT_S

POLL_FLOAT_EPS = 1e-9

IMAGE_REF_MAX_SHORT_EDGE_TABLE: tuple[tuple[int, str], ...] = (
    (0, "Auto"),
    (1024, "1024"),
    (1536, "1536"),
    (2048, "2048"),
)

IMAGE_REF_MAX_SHORT_EDGE_LABELS = [label for _, label in IMAGE_REF_MAX_SHORT_EDGE_TABLE]

IMAGE_REF_MAX_SHORT_EDGE_LABEL_TO_VAL = {label: val for val, label in IMAGE_REF_MAX_SHORT_EDGE_TABLE}

DEFAULT_IMAGE_REF_MAX_SHORT_EDGE_LABEL = IMAGE_REF_MAX_SHORT_EDGE_LABELS[0]


def resolve_image_ref_max_short_edge(val: Any) -> int:
    if isinstance(val, bool):
        raise ValueError(f"Invalid ref_max_short_edge: {val!r}")
    if val is None:
        return 0
    s = str(val).strip()
    if s in IMAGE_REF_MAX_SHORT_EDGE_LABEL_TO_VAL:
        return IMAGE_REF_MAX_SHORT_EDGE_LABEL_TO_VAL[s]
    if s.lower() == "auto" or s == "":
        return 0
    return int(s)


def _sync_image_post(endpoint: str, payload: dict[str, Any], timeout_s: int) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"MiniMax-H3-Image server_url must use http:// or https://, got {endpoint!r}")
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=int(timeout_s)) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        finally:
            exc.close()
        raise RuntimeError(f"MiniMax-H3-Image HTTP {exc.code} at {endpoint}: {body}") from exc
    except Exception as exc:
        raise RuntimeError(f"MiniMax-H3-Image request failed at {endpoint}: {exc}") from exc

IMAGE_SUBMIT_RETRY_HTTP_CODES = frozenset({503})


def _post_image_jobs_with_transient_retry(
    call: Callable[[str, str, bytes | None, int], tuple[int, bytes, dict[str, str]]],
    url: str,
    body_bytes: bytes,
    timeout_s: int,
    *,
    interrupt_check_fn: Callable[[], None] | None = None,
    overall_deadline: float,
) -> tuple[int, bytes, dict[str, str]]:
    """Retry ONLY pre-acceptance errors (HTTP 503 or ConnectionRefusedError) on POST /v1/images/jobs."""
    retry_deadline = min(overall_deadline, time.monotonic() + _facade.REMOTE_TRANSIENT_RETRY_DEADLINE_S)
    backoff = _facade.REMOTE_TRANSIENT_RETRY_BASE_S
    last_exc: Exception | None = None
    for attempt in range(_facade.REMOTE_TRANSIENT_RETRY_MAX):
        if interrupt_check_fn is not None:
            interrupt_check_fn()
        try:
            sc, sraw, sh = call("POST", url, body_bytes, timeout_s)
            if sc not in IMAGE_SUBMIT_RETRY_HTTP_CODES or attempt + 1 >= _facade.REMOTE_TRANSIENT_RETRY_MAX:
                return sc, sraw, sh
            last_exc = RuntimeError(f"Transient HTTP {sc} submitting {url}")
        except (ConnectionRefusedError, urllib.error.URLError) as exc:
            if isinstance(exc, urllib.error.URLError) and not isinstance(getattr(exc, "reason", None), ConnectionRefusedError):
                raise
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


def _image_post_via_async_jobs(
    endpoint: str,
    payload: dict[str, Any],
    timeout_s: int,
    *,
    http_fn: Callable[[str, str, bytes | None, int], tuple[int, bytes, dict[str, str]]] | None = None,
    progress_fn: Callable[[int, int], None] | None = None,
    interrupt_check_fn: Callable[[], None] | None = None,
    poll_interval_s: float = IMAGE_ASYNC_POLL_S,
) -> dict[str, Any]:
    """Submit :8199 image job via /v1/images/jobs with live ProgressBar + interrupt->cancel (404 falls back to sync)."""
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"MiniMax-H3-Image server_url must use http:// or https://, got {endpoint!r}")
    base = f"{parsed.scheme}://{parsed.netloc}"
    call = http_fn if http_fn is not None else _facade._std_http_call
    if interrupt_check_fn is not None:
        interrupt_check_fn()
    t_sub0 = time.monotonic()
    body_bytes = json.dumps(payload).encode("utf-8")
    code, raw, _hdrs = _facade._post_image_jobs_with_transient_retry(
        call,
        f"{base}/v1/images/jobs",
        body_bytes,
        _facade.REMOTE_HTTP_OP_TIMEOUT_S,
        interrupt_check_fn=interrupt_check_fn,
        overall_deadline=t_sub0 + float(timeout_s),
    )
    if code == _facade.HTTP_STATUS_NOT_FOUND:
        if http_fn is not None:
            sc, sraw, _sh = call("POST", endpoint, body_bytes, int(timeout_s))
            if sc != _facade.HTTP_STATUS_OK:
                raise RuntimeError(f"MiniMax-H3-Image HTTP {sc} at {endpoint}: {sraw.decode('utf-8', errors='replace')}")
            return json.loads(sraw.decode("utf-8"))
        return _facade._sync_image_post(endpoint, payload, timeout_s)
    if code not in (_facade.HTTP_STATUS_OK, _facade.HTTP_STATUS_ACCEPTED):
        raise RuntimeError(f"MiniMax-H3-Image HTTP {code} at {base}/v1/images/jobs: {raw.decode('utf-8', errors='replace')}")
    job_id = str(json.loads(raw.decode("utf-8")).get("job_id") or "")
    if not job_id:
        raise RuntimeError(f"MiniMax-H3-Image /v1/images/jobs missing job_id: {raw.decode('utf-8', errors='replace')}")

    t_ipoll0 = time.monotonic()
    deadline = t_ipoll0 + float(timeout_s)
    wait_cap_deadline = t_ipoll0 + max(float(timeout_s), float(_facade.MAX_REMOTE_QUEUE_WAIT_S))
    last_step = -1
    last_max = 0
    last_log_sig: tuple[str, int, int] | None = None
    cur_poll_s = float(poll_interval_s)
    ramp_poll = abs(cur_poll_s - IMAGE_ASYNC_POLL_INIT_S) < POLL_FLOAT_EPS
    terminal = False
    try:
        while time.monotonic() < deadline:
            if interrupt_check_fn is not None:
                interrupt_check_fn()
            sc, sraw, _sh = _facade._poll_get_with_transient_retry(
                call,
                f"{base}/v1/images/jobs/{job_id}",
                _facade.REMOTE_HTTP_OP_TIMEOUT_S,
                interrupt_check_fn=interrupt_check_fn,
                overall_deadline=deadline,
            )
            if sc != _facade.HTTP_STATUS_OK:
                raise RuntimeError(
                    f"MiniMax-H3-Image HTTP {sc} polling /v1/images/jobs/{job_id}: {sraw.decode('utf-8', errors='replace')}"
                )
            st_obj = json.loads(sraw.decode("utf-8"))
            status = str(st_obj.get("status") or "")
            if status == "queued":
                deadline = min(wait_cap_deadline, time.monotonic() + float(timeout_s))
            step = int(st_obj.get("overall_step", st_obj.get("step", 0)) or 0)
            max_steps = max(1, int(st_obj.get("overall_max_steps", st_obj.get("max_steps", 1)) or 1))
            img_i = int(st_obj.get("image_index", 1) or 1)
            batch_n = int(st_obj.get("batch_count", 1) or 1)
            local_step = int(st_obj.get("step", step) or 0)
            local_max = max(1, int(st_obj.get("max_steps", max_steps) or 1))
            stage = str(st_obj.get("stage") or status or "Working")
            log_sig = (stage, img_i, local_step)
            if log_sig != last_log_sig:
                print(
                    f"[h3-image] job={job_id} img {img_i}/{batch_n} step {local_step}/{local_max} ({stage})",
                    flush=True,
                )
                last_log_sig = log_sig
            if progress_fn is not None and (step != last_step or max_steps != last_max):
                progress_fn(step, max_steps)
                last_step, last_max = step, max_steps
            if status == "done":
                terminal = True
                res_deadline = max(deadline, time.monotonic() + _facade.REMOTE_TRANSIENT_RETRY_DEADLINE_S)
                rc, rraw, _rh = _facade._poll_get_with_transient_retry(
                    call,
                    f"{base}/v1/images/jobs/{job_id}/result",
                    max(_facade.REMOTE_HTTP_OP_TIMEOUT_S, int(timeout_s)),
                    interrupt_check_fn=interrupt_check_fn,
                    overall_deadline=res_deadline,
                )
                if rc != _facade.HTTP_STATUS_OK:
                    raise RuntimeError(
                        f"MiniMax-H3-Image HTTP {rc} fetching /v1/images/jobs/{job_id}/result: {rraw.decode('utf-8', errors='replace')}"
                    )
                return json.loads(rraw.decode("utf-8"))
            if status == "cancelled":
                terminal = True
                raise RuntimeError(f"MiniMax-H3-Image job {job_id} was cancelled.")
            if status == "failed":
                terminal = True
                raise RuntimeError(f"MiniMax-H3-Image job {job_id} failed: {st_obj.get('error')}")
            if cur_poll_s > 0.0:
                time.sleep(cur_poll_s)
                if ramp_poll and cur_poll_s < IMAGE_ASYNC_POLL_MAX_S:
                    cur_poll_s = min(IMAGE_ASYNC_POLL_MAX_S, cur_poll_s + IMAGE_ASYNC_POLL_STEP_S)
        raise RuntimeError(f"MiniMax-H3-Image job {job_id} timed out after {timeout_s}s")
    except BaseException:
        if not terminal:
            try:
                call("POST", f"{base}/v1/images/jobs/{job_id}/cancel", b"{}", _facade.REMOTE_HTTP_CANCEL_TIMEOUT_S)
            except Exception as exc:
                print(f"[h3-image] WARN: cancel request for job {job_id} failed ({exc})", flush=True)
        raise

DEFAULT_OWNER_TOKEN_FILE = str(Path.home() / ".config" / "h3-video-api" / "owner.token")

OWNER_TOKEN_HEADER = "X-H3-Owner-Token"

MAX_OWNER_TOKEN_BYTES = 256

STACK_HEALTH_PROBE_TIMEOUT_S = 2.0

STACK_SWITCH_DEFAULT_TIMEOUT_S = 180

STACK_SWITCH_CLIENT_MARGIN_S = 15

STACK_SWITCH_INTR_POLL_S = 0.25

STACK_SWITCH_MIN_TIMEOUT_S = 15

STACK_SWITCH_MAX_TIMEOUT_S = 600

STACK_SWITCH_TIMEOUT_STEP_S = 15

LOCAL_IMAGE_BACKEND_PORT = 8199

LOCAL_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

H3_IMAGE_HEALTH_SERVICE = "minimax-h3-image-4p150"

STACK_SWITCH_TARGETS = ["status", "h3image", "flux3"]

VALID_STACK_SWITCH_TARGETS = frozenset(STACK_SWITCH_TARGETS)

STACK_ERROR_PREVIEW_CHARS = 300

_STACK_HTTP_FN: Callable[..., tuple[int, bytes, dict[str, str]]] | None = None


def _std_stack_http_call(
    method: str,
    url: str,
    body: bytes | None = None,
    timeout_s: float = _facade.REMOTE_HTTP_OP_TIMEOUT_S,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    hdrs: dict[str, str] = {}
    if body is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            return int(resp.status), resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        try:
            body_err = exc.read()
            hdrs_err = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}
        finally:
            exc.close()
        return int(exc.code), body_err, hdrs_err


def _is_local_8199_url(server_url: str) -> bool:
    parsed = urllib.parse.urlparse(server_url.strip())
    if parsed.scheme != "http" or parsed.port != LOCAL_IMAGE_BACKEND_PORT:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("0.0.0.0", "::"):
        return False
    if host in LOCAL_LOOPBACK_HOSTS:
        return True
    env_hosts: set[str] = set()
    comfy_listen = (os.environ.get("COMFY_LISTEN") or "").strip().lower()
    if comfy_listen and comfy_listen not in ("0.0.0.0", "::"):
        env_hosts.add(comfy_listen)
    for item in (os.environ.get("H3_STACK_LOCAL_HOSTS") or "").split(","):
        cleaned = item.strip().lower()
        if cleaned and cleaned not in ("0.0.0.0", "::"):
            env_hosts.add(cleaned)
    if host in env_hosts:
        return True
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip_obj.is_unspecified or ip_obj.is_multicast:
        return False
    fam = socket.AF_INET6 if isinstance(ip_obj, ipaddress.IPv6Address) else socket.AF_INET
    s = socket.socket(fam, socket.SOCK_DGRAM)
    try:
        s.bind((str(ip_obj), 0))
        return True
    except OSError:
        return False
    finally:
        s.close()


def _get_current_comfy_prompt_id() -> str | None:
    try:
        from comfy_execution.utils import current_prompt_id, get_executing_context  # type: ignore

        pid = current_prompt_id.get()
        if pid:
            return str(pid)
        ctx = get_executing_context()
        if ctx is not None and getattr(ctx, "prompt_id", None):
            return str(ctx.prompt_id)
    except Exception:
        pass
    try:
        import server  # type: ignore

        inst = getattr(server, "PromptServer", None)
        inst = getattr(inst, "instance", None) if inst is not None else None
        pid = getattr(inst, "last_prompt_id", None) if inst is not None else None
        if pid:
            return str(pid)
    except Exception:
        pass
    return None


def _format_stack_http_error(code: int, raw: bytes, target: str) -> str:
    txt = raw.decode("utf-8", errors="replace").strip()
    detail = txt[:STACK_ERROR_PREVIEW_CHARS]
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            detail = str(obj.get("error") or detail)
            if obj.get("retry_after_s") is not None and "retry" not in detail.lower():
                detail = f"{detail} (retry_after_s={obj['retry_after_s']})"
    except Exception:
        pass
    return f"Cannot switch host stack to {target!r} (HTTP {code}): {detail}"


def _is_loopback_http_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url.strip())
    host = (parsed.hostname or "").strip().lower()
    return parsed.scheme == "http" and host in LOCAL_LOOPBACK_HOSTS


def _build_stack_switch_request(target_stack: str, api_base: str) -> tuple[dict[str, Any], dict[str, str]]:
    payload: dict[str, Any] = {"stack": target_stack}
    headers: dict[str, str] = {}
    if _is_loopback_http_url(api_base):
        tok = _facade._read_owner_token()
        if tok:
            headers[OWNER_TOKEN_HEADER] = tok
            pid = _facade._get_current_comfy_prompt_id()
            if pid:
                payload["caller_prompt_id"] = pid
    return payload, headers


def _is_probe_timeout_exc(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, (TimeoutError, socket.timeout)):
        return True
    return False


def _ensure_local_image_stack(
    server_url: str,
    *,
    stack_api_url: str | None = None,
    switch_timeout_s: int = STACK_SWITCH_DEFAULT_TIMEOUT_S,
    http_fn: Callable[..., tuple[int, bytes, dict[str, str]]] | None = None,
) -> None:
    """Auto-switch local :8199 to h3image via :8197/stack when serving FLUX 3 or down (no-op for remote URLs)."""
    if not _is_local_8199_url(server_url):
        return
    parsed = urllib.parse.urlparse(server_url.strip())
    base_8199 = f"{parsed.scheme}://{parsed.netloc}"
    call = http_fn if http_fn is not None else (_facade._STACK_HTTP_FN if _facade._STACK_HTTP_FN is not None else _facade._std_stack_http_call)
    try:
        code, raw, _hdrs = call("GET", f"{base_8199}/health", None, STACK_HEALTH_PROBE_TIMEOUT_S, None)
        if code == _facade.HTTP_STATUS_OK:
            obj = json.loads(raw.decode("utf-8"))
            if isinstance(obj, dict) and obj.get("ok") is True and obj.get("service") == H3_IMAGE_HEALTH_SERVICE:
                return
    except Exception as exc:
        if _is_probe_timeout_exc(exc):
            raise RuntimeError(
                f"Timed out probing {base_8199}/health (backend may be busy); refusing automatic stack switch."
            ) from exc

    api_base = (stack_api_url or os.environ.get("H3_VIDEO_SERVER_URL") or _facade.DEFAULT_REMOTE_API_URL).strip().rstrip("/")
    print("[tt-h3-stack] Switching host stack -> h3image (~25-60s)...", flush=True)
    payload, headers = _build_stack_switch_request("h3image", api_base)
    try:
        sc, sraw, _sh = call(
            "POST",
            f"{api_base}/stack",
            json.dumps(payload).encode("utf-8"),
            int(switch_timeout_s) + STACK_SWITCH_CLIENT_MARGIN_S,
            headers,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to contact stack switch gateway at {api_base}/stack: {exc}") from exc
    if sc != _facade.HTTP_STATUS_OK:
        raise RuntimeError(_format_stack_http_error(sc, sraw, "h3image"))
    try:
        resp = json.loads(sraw.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Invalid JSON from {api_base}/stack: {exc}") from exc
    if not isinstance(resp, dict) or not resp.get("ok"):
        raise RuntimeError(_format_stack_http_error(sc, sraw, "h3image"))
    if resp.get("switched"):
        _facade._reset_local_card_client_state()
    print(f"[tt-h3-stack] Stack ready: h3image ({resp.get('elapsed_s', 0.0)}s)", flush=True)


def _default_image_post(endpoint: str, payload: dict[str, Any], timeout_s: int) -> dict[str, Any]:
    _facade._ensure_local_image_stack(endpoint, switch_timeout_s=max(STACK_SWITCH_DEFAULT_TIMEOUT_S, int(timeout_s)))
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

    return _facade._image_post_via_async_jobs(
        endpoint,
        payload,
        timeout_s,
        progress_fn=_prog,
        interrupt_check_fn=_check_intr,
    )


def _png_b64_to_comfy_image(b64_str: str) -> Any:
    import numpy as np
    from PIL import Image
    import torch

    raw = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / _facade.UINT8_MAX_F
    return torch.from_numpy(arr[None, ...].copy())

_IMAGE_POST_FN: Callable[[str, dict[str, Any], int], dict[str, Any]] | None = None


class TTMiniMaxH3ImageGenerate:
    """MiniMax-H3-Image 4x P150 Generator & 16-Reference Editor (4-16 MP, PDD 6-step, :8199)."""

    @classmethod
    def INPUT_TYPES(cls):
        opt: dict[str, Any] = {
            "ref_images_batch": (
                "IMAGE",
                {"tooltip": "Optional batched IMAGE tensor of up to 16 references (Picture 1..16)."},
            ),
        }
        for idx in range(1, MAX_IMAGE_REFS + 1):
            opt[f"ref_image_{idx}"] = (
                "IMAGE",
                {"tooltip": f"Optional reference image slot {idx} (Picture {idx}, up to 16 total)."},
            )
        opt.update(
            {
                "custom_width": (
                    "INT",
                    {"default": IMAGE_DEFAULT_DIM_PX, "min": IMAGE_MIN_DIM_PX, "max": IMAGE_MAX_DIM_PX, "step": _facade.CANVAS_MULTIPLE},
                ),
                "custom_height": (
                    "INT",
                    {"default": IMAGE_DEFAULT_DIM_PX, "min": IMAGE_MIN_DIM_PX, "max": IMAGE_MAX_DIM_PX, "step": _facade.CANVAS_MULTIPLE},
                ),
                "min_generation_area": (IMAGE_MIN_AREA_LABELS, {"default": DEFAULT_IMAGE_MIN_AREA_LABEL}),
                "server_url": ("STRING", {"default": DEFAULT_IMAGE_API_URL}),
                "timeout_s": (
                    "INT",
                    {
                        "default": IMAGE_DEFAULT_TIMEOUT_S,
                        "min": IMAGE_MIN_TIMEOUT_S,
                        "max": IMAGE_MAX_TIMEOUT_S,
                        "step": IMAGE_TIMEOUT_STEP_S,
                    },
                ),
                "quality_gate": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Optional per-image dot/artifact gate on :8199 with automatic new-seed retries.",
                    },
                ),
                "max_retries": (
                    "INT",
                    {
                        "default": _facade.QUALITY_GATE_MAX_RETRIES,
                        "min": 0,
                        "max": _facade.QUALITY_GATE_MAX_RETRIES,
                        "tooltip": "Maximum new-seed retries when quality_gate is enabled (0..3).",
                    },
                ),
                "batch_count": (
                    "INT",
                    {
                        "default": _facade.IMAGE_DEFAULT_BATCH_COUNT,
                        "min": _facade.IMAGE_MIN_BATCH_COUNT,
                        "max": _facade.IMAGE_MAX_BATCH_COUNT,
                        "tooltip": "Generate 1..4 sequential seeds (seed..seed+n-1) in one call reusing cached 16-ref encodings.",
                    },
                ),
                "ref_max_short_edge": (
                    IMAGE_REF_MAX_SHORT_EDGE_LABELS,
                    {
                        "default": DEFAULT_IMAGE_REF_MAX_SHORT_EDGE_LABEL,
                        "tooltip": "Optional cap on reference image short edge (Auto=2048px 1-4 refs / 1MP 5-16 refs, or explicit 1024/1536/2048).",
                    },
                ),
                "batch_id": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional batch tag shared across videos and images for one-click Priority targeting.",
                    },
                ),
            }
        )
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "A cinematic medium shot photographed on 35mm film, crisp natural lighting, "
                            "rich surface textures, ultra-detailed 16 MP clarity."
                        ),
                    },
                ),
                "size_preset": (IMAGE_SIZE_LABELS, {"default": DEFAULT_IMAGE_SIZE_LABEL}),
                "seed": (
                    "INT",
                    {"default": _facade.DEFAULT_SEED, "min": 0, "max": _facade.MAX_SEED, "control_after_generate": True},
                ),
                "steps": (
                    "INT",
                    {"default": IMAGE_DEFAULT_STEPS, "min": IMAGE_MIN_STEPS, "max": IMAGE_MAX_STEPS},
                ),
            },
            "optional": opt,
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "metrics_json")
    FUNCTION = "generate"
    CATEGORY = "Tenstorrent/MiniMaxH3"

    def generate(
        self,
        prompt: str,
        size_preset: str,
        seed: int,
        steps: int,
        ref_images_batch=None,
        custom_width: int = IMAGE_DEFAULT_DIM_PX,
        custom_height: int = IMAGE_DEFAULT_DIM_PX,
        min_generation_area: str = DEFAULT_IMAGE_MIN_AREA_LABEL,
        server_url: str = DEFAULT_IMAGE_API_URL,
        timeout_s: int = IMAGE_DEFAULT_TIMEOUT_S,
        quality_gate: bool = False,
        max_retries: int = _facade.QUALITY_GATE_MAX_RETRIES,
        batch_count: int = _facade.IMAGE_DEFAULT_BATCH_COUNT,
        ref_max_short_edge: str = DEFAULT_IMAGE_REF_MAX_SHORT_EDGE_LABEL,
        batch_id: str = "",
        **ref_slots: Any,
    ):
        from concurrent.futures import ThreadPoolExecutor
        import torch

        if isinstance(batch_count, bool):
            raise ValueError(f"batch_count must be an int in [{_facade.IMAGE_MIN_BATCH_COUNT}..{_facade.IMAGE_MAX_BATCH_COUNT}], got {batch_count!r}")
        n_batch = int(batch_count)
        if n_batch < _facade.IMAGE_MIN_BATCH_COUNT or n_batch > _facade.IMAGE_MAX_BATCH_COUNT:
            raise ValueError(f"batch_count must be in [{_facade.IMAGE_MIN_BATCH_COUNT}..{_facade.IMAGE_MAX_BATCH_COUNT}], got {batch_count!r}")
        ref_max_px = resolve_image_ref_max_short_edge(ref_max_short_edge)
        ref_b64s: list[str] = []
        ordered_inputs = [ref_images_batch] + [ref_slots.get(f"ref_image_{i}") for i in range(1, MAX_IMAGE_REFS + 1)]
        for img_t in ordered_inputs:
            if img_t is None:
                continue
            batch_b64 = _facade._tensor_frames_to_png_b64_list(img_t, max_items=MAX_IMAGE_REFS + 1)
            ref_b64s.extend(batch_b64)
            if len(ref_b64s) > MAX_IMAGE_REFS:
                raise ValueError(
                    f"MiniMax-H3-Image supports at most {MAX_IMAGE_REFS} reference images, got {len(ref_b64s)}"
                )

        size_str = resolve_image_size(size_preset, custom_width, custom_height)
        min_area = IMAGE_MIN_AREA_LABEL_TO_VAL.get(min_generation_area, IMAGE_DEFAULT_MIN_AREA)
        if size_str is not None and min_generation_area == DEFAULT_IMAGE_MIN_AREA_LABEL and "x" in size_str:
            parts_sz = size_str.lower().split("x", 1)
            try:
                req_area = int(parts_sz[0]) * int(parts_sz[1])
                if req_area > 0:
                    min_area = min(min_area, req_area)
            except ValueError:
                pass
        payload: dict[str, Any] = {
            "prompt": prompt,
            "seed": int(seed),
            "num_inference_steps": int(steps),
            "min_generation_area": int(min_area),
        }
        if ref_max_px > 0:
            payload["ref_max_short_edge"] = ref_max_px
        if n_batch > 1:
            payload["n"] = n_batch
        if quality_gate:
            payload["quality_gate"] = True
            payload["max_retries"] = max(0, min(_facade.QUALITY_GATE_MAX_RETRIES, int(max_retries)))
        if size_str is not None:
            payload["size"] = size_str
        if isinstance(batch_id, str) and batch_id.strip():
            payload["batch_id"] = batch_id.strip()
        base_url = server_url.strip().rstrip("/")
        if ref_b64s:
            payload["images"] = ref_b64s
            endpoint = f"{base_url}/v1/images/edits"
        else:
            endpoint = f"{base_url}/v1/images/generations"

        post_fn = _facade._IMAGE_POST_FN if _facade._IMAGE_POST_FN is not None else _facade._default_image_post
        resp = post_fn(endpoint, payload, int(timeout_s))
        data = resp.get("data") or []
        if not data or "b64_json" not in data[0]:
            raise RuntimeError(f"MiniMax-H3-Image response missing data[0].b64_json: {resp}")
        b64_items = [str(item["b64_json"]) for item in data]
        if len(b64_items) > 1:
            with ThreadPoolExecutor(max_workers=min(_facade.IMAGE_MAX_BATCH_COUNT, len(b64_items))) as pool:
                decoded = list(pool.map(_facade._png_b64_to_comfy_image, b64_items))
        else:
            decoded = [_facade._png_b64_to_comfy_image(b64_items[0])]
        img_out = decoded[0] if len(decoded) == 1 else torch.cat(decoded, dim=0)
        metrics_json = json.dumps(resp.get("timing", {}))
        return (img_out, metrics_json)
