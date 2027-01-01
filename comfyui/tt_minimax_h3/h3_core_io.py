#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_core_io.py -- Pure-stdlib safe file I/O, owner token, RFC 9110 Content-Length, and HTTP JSON helpers.

Invariants:
- 100% Python standard library ONLY (zero torch, zero h3_queue_scheduler, zero card/device imports)
  so :8197 (TORCH_MAPS=0) and :8196 (remote-client isolated pack) can import it directly.
- All HTTP calls use module-qualified `urllib.request.urlopen` so test monkeypatches on
  `urllib.request.urlopen` continue to intercept cleanly.
"""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import tempfile
from typing import Any, Callable
import urllib.error
import urllib.request

SAFE_CONTENT_LENGTH_TOKEN_RE = re.compile(r"^[0-9]+$")
MAX_CONTENT_LENGTH_DIGITS = 19
DEFAULT_MIN_OWNER_TOKEN_CHARS = 16
DEFAULT_MAX_OWNER_TOKEN_BYTES = 256
DEFAULT_OWNER_FORBIDDEN_MODE_MASK = 0o077
DEFAULT_HTTP_ERROR_BODY_BYTES = 4096
DEFAULT_FFPROBE_TIMEOUT_S = 30.0
SHARED_FILE_MODE = 0o644
ATOMIC_TEMP_MODE = 0o600
ATOMIC_TEMP_RAND_BYTES = 8
ATOMIC_TEMP_MAX_ATTEMPTS = 32


def read_regular_file_bytes_safe(
    path: str | os.PathLike[str],
    *,
    max_bytes: int,
    require_uid: int | None = None,
    forbidden_mode_mask: int = 0,
    nonblock: bool = True,
    allow_empty: bool = False,
) -> tuple[str, os.stat_result | None, bytes | None]:
    """Open path with O_NOFOLLOW (+ optional O_NONBLOCK) and validate regular file/UID/mode/size.

    Returns (status, st, data) where status is one of:
    - "ok": regular file passed all checks; st and data are populated.
    - "missing": strictly FileNotFoundError only (safe for fail-closed lock readers).
    - "invalid": non-regular (dir/FIFO/dev), UID mismatch, forbidden mode bits, empty (unless
      allow_empty=True), or exceeds max_bytes.
    - "error": OSError (e.g. ELOOP on symlink, EACCES, EISDIR).
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    if nonblock:
        flags |= getattr(os, "O_NONBLOCK", 0)
    fd = -1
    try:
        fd = os.open(os.fspath(path), flags)
    except FileNotFoundError:
        return "missing", None, None
    except OSError:
        return "error", None, None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return "invalid", st, None
        if require_uid is not None and st.st_uid != require_uid:
            return "invalid", st, None
        if forbidden_mode_mask and (stat.S_IMODE(st.st_mode) & forbidden_mode_mask) != 0:
            return "invalid", st, None
        if st.st_size > max_bytes or (not allow_empty and st.st_size <= 0):
            return "invalid", st, None
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(max_bytes + 1)
        if len(raw) > max_bytes or (not allow_empty and len(raw) == 0):
            return "invalid", st, None
        return "ok", st, raw
    except OSError:
        return "error", None, None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def read_json_file_safe(
    path: str | os.PathLike[str],
    *,
    max_bytes: int,
    require_uid: int | None = None,
    nonblock: bool = True,
) -> tuple[int | None, dict[str, Any] | None]:
    """Read a bounded regular JSON object file safely; returns (st_mtime_ns, dict) or (None, None)."""
    status, st, raw = read_regular_file_bytes_safe(
        path,
        max_bytes=max_bytes,
        require_uid=require_uid,
        nonblock=nonblock,
        allow_empty=False,
    )
    if status != "ok" or st is None or raw is None:
        return None, None
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError):
        return None, None
    if not isinstance(obj, dict):
        return None, None
    return int(st.st_mtime_ns), obj


def read_owner_token_file(
    token_file: str | os.PathLike[str] | None,
    *,
    min_chars: int = DEFAULT_MIN_OWNER_TOKEN_CHARS,
    max_bytes: int = DEFAULT_MAX_OWNER_TOKEN_BYTES,
    require_uid: bool = True,
    forbidden_mode_mask: int = DEFAULT_OWNER_FORBIDDEN_MODE_MASK,
    nonblock: bool = True,
) -> str | None:
    """Read an owner token from a regular non-symlink file with configurable UID/mode/length guards."""
    if token_file is None:
        return None
    raw_path = os.fspath(token_file).strip()
    if not raw_path:
        return None
    status, _st, raw = read_regular_file_bytes_safe(
        raw_path,
        max_bytes=max_bytes,
        require_uid=(os.getuid() if require_uid else None),
        forbidden_mode_mask=forbidden_mode_mask,
        nonblock=nonblock,
        allow_empty=False,
    )
    if status != "ok" or raw is None:
        return None
    try:
        tok = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None
    if len(tok) < min_chars or len(tok) > max_bytes:
        return None
    return tok


def parse_strict_content_length(
    headers: Any,
    *,
    allow_zero: bool = False,
    max_bytes: int | None = None,
) -> tuple[int | None, str | None]:
    """Strict RFC 9110 Content-Length parser rejecting smuggling tokens, present-empty, and conflicts."""
    if headers is None:
        raw_vals: list[Any] = []
    elif hasattr(headers, "get_all"):
        raw_vals = list(headers.get_all("Content-Length") or [])
    elif hasattr(headers, "items"):
        raw_vals = [v for k, v in headers.items() if str(k).lower() == "content-length"]
    else:
        val = headers.get("Content-Length") if hasattr(headers, "get") else None
        raw_vals = [val] if val is not None else []

    parsed: set[int] = set()
    for v in raw_vals:
        for tok in str(v).split(","):
            tok_s = tok.strip(" \t")
            if len(tok_s) > MAX_CONTENT_LENGTH_DIGITS or not SAFE_CONTENT_LENGTH_TOKEN_RE.fullmatch(tok_s):
                return None, "invalid Content-Length"
            parsed.add(int(tok_s))
    if len(parsed) > 1:
        return None, "conflicting duplicate Content-Length headers"
    length = next(iter(parsed)) if parsed else 0
    if (allow_zero and length < 0) or (not allow_zero and length <= 0):
        return None, f"invalid Content-Length {length}"
    if max_bytes is not None and length > max_bytes:
        return None, f"invalid Content-Length {length}"
    return length, None


def close_http_error(exc: BaseException) -> None:
    """Safely close an HTTPError response body to prevent ResourceWarning leaks."""
    if isinstance(exc, urllib.error.HTTPError):
        try:
            exc.close()
        except OSError:
            pass


def read_http_error_body_and_close(
    exc: urllib.error.HTTPError,
    *,
    max_bytes: int = DEFAULT_HTTP_ERROR_BODY_BYTES,
) -> bytes:
    """Read up to max_bytes from an HTTPError response body and close it unconditionally."""
    try:
        data = exc.read(max_bytes)
        return bytes(data) if data else b""
    except OSError:
        return b""
    finally:
        close_http_error(exc)


def http_get_json_safe(
    url: str,
    *,
    timeout_s: float,
    headers: dict[str, str] | None = None,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """GET JSON object using module-qualified urllib.request.urlopen and leak-free HTTPError close."""
    target: Any = urllib.request.Request(url, headers=dict(headers)) if headers else url
    try:
        with urllib.request.urlopen(target, timeout=timeout_s) as resp:
            raw_b = resp.read(max_bytes + 1) if max_bytes is not None else resp.read()
    except urllib.error.HTTPError as exc:
        try:
            raise
        finally:
            close_http_error(exc)
    if max_bytes is not None and len(raw_b) > max_bytes:
        raise ValueError(f"HTTP response from {url} exceeded {max_bytes} bytes")
    text = raw_b.decode("utf-8", errors="replace") if raw_b else ""
    obj = json.loads(text) if text.strip() else {}
    return obj if isinstance(obj, dict) else {}



def http_post_json_safe(
    url: str,
    payload: dict[str, Any],
    *,
    timeout_s: float,
    headers: dict[str, str] | None = None,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """POST JSON payload using module-qualified urllib.request.urlopen and leak-free HTTPError close."""
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=req_headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_b = resp.read(max_bytes + 1) if max_bytes is not None else resp.read()
    except urllib.error.HTTPError as exc:
        try:
            raise
        finally:
            close_http_error(exc)
    if max_bytes is not None and len(raw_b) > max_bytes:
        raise ValueError(f"HTTP response from {url} exceeded {max_bytes} bytes")
    text = raw_b.decode("utf-8", errors="replace") if raw_b else ""
    obj = json.loads(text) if text.strip() else {}
    return obj if isinstance(obj, dict) else {}


def _has_symlink_ancestor(dst: Path) -> bool:
    if dst.is_symlink():
        return True
    for anc in dst.parents:
        if anc.is_symlink():
            return True
    return False


def write_bytes_atomic(
    path: str | os.PathLike[str],
    data: bytes | bytearray | memoryview,
    *,
    mode: int | None = None,
    fsync: bool = True,
    fsync_dir: bool = False,
    mkdir: bool = False,
    prefix: str | None = None,
    suffix: str = ".tmp",
    preserve_mtime: bool = False,
    reject_symlink: bool = False,
) -> None:
    """Atomically write bytes via O_CREAT|O_EXCL temp + optional fchmod/fsync/utime + os.replace."""
    dst = Path(os.path.abspath(os.fspath(path)))
    parent = dst.parent
    if reject_symlink and _has_symlink_ancestor(dst):
        raise OSError(errno.ELOOP, f"Refusing symlink target or ancestor: {dst}")
    if mkdir:
        parent.mkdir(parents=True, exist_ok=True)
        if reject_symlink and _has_symlink_ancestor(dst):
            raise OSError(errno.ELOOP, f"Refusing symlink target or ancestor: {dst}")

    pfx = prefix if prefix is not None else f".{dst.name}."
    if reject_symlink:
        dfd = os.open(
            str(parent),
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
        fd = -1
        tmp_name: str | None = None
        replaced = False
        try:
            orig_ns: tuple[int, int] | None = None
            if preserve_mtime:
                try:
                    st = os.lstat(dst.name, dir_fd=dfd)
                    if stat.S_ISLNK(st.st_mode):
                        raise OSError(errno.ELOOP, f"Refusing symlink target: {dst}")
                    orig_ns = (int(st.st_atime_ns), int(st.st_mtime_ns))
                except FileNotFoundError:
                    orig_ns = None
            oflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            for _ in range(ATOMIC_TEMP_MAX_ATTEMPTS):
                cand = f"{pfx}{secrets.token_hex(ATOMIC_TEMP_RAND_BYTES)}{suffix}"
                try:
                    fd = os.open(cand, oflags, ATOMIC_TEMP_MODE, dir_fd=dfd)
                    tmp_name = cand
                    break
                except FileExistsError:
                    continue
            if fd < 0 or tmp_name is None:
                raise FileExistsError(f"Unable to allocate unique temp file in {parent}")
            if mode is not None:
                os.fchmod(fd, mode)
            with os.fdopen(fd, "wb") as fh:
                fd = -1
                fh.write(data)
                fh.flush()
                if orig_ns is not None:
                    try:
                        os.utime(fh.fileno(), ns=orig_ns)
                    except OSError:
                        pass
                if fsync:
                    os.fsync(fh.fileno())
            try:
                st_dst = os.lstat(dst.name, dir_fd=dfd)
                if stat.S_ISLNK(st_dst.st_mode):
                    raise OSError(errno.ELOOP, f"Refusing symlink target: {dst}")
            except FileNotFoundError:
                pass
            os.replace(tmp_name, dst.name, src_dir_fd=dfd, dst_dir_fd=dfd)
            replaced = True
            if fsync_dir:
                try:
                    os.fsync(dfd)
                except OSError:
                    pass
        except BaseException:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if tmp_name is not None and not replaced:
                try:
                    os.unlink(tmp_name, dir_fd=dfd)
                except OSError:
                    pass
            raise
        finally:
            try:
                os.close(dfd)
            except OSError:
                pass
        return

    orig_ns = None
    if preserve_mtime:
        try:
            st = os.lstat(dst)
            orig_ns = (int(st.st_atime_ns), int(st.st_mtime_ns))
        except FileNotFoundError:
            orig_ns = None

    fd = -1
    tmp_path: str | None = None
    replaced = False
    try:
        fd, tmp_path = tempfile.mkstemp(
            prefix=pfx,
            suffix=suffix,
            dir=str(parent),
        )
        if mode is not None:
            os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(data)
            fh.flush()
            if orig_ns is not None:
                try:
                    os.utime(fh.fileno(), ns=orig_ns)
                except OSError:
                    pass
            if fsync:
                os.fsync(fh.fileno())
        os.replace(tmp_path, str(dst))
        replaced = True
        if fsync_dir:
            dfd = -1
            try:
                dfd = os.open(
                    str(parent),
                    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
                )
                os.fsync(dfd)
            except OSError:
                pass
            finally:
                if dfd >= 0:
                    try:
                        os.close(dfd)
                    except OSError:
                        pass
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None and not replaced:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def write_text_atomic(
    path: str | os.PathLike[str],
    text: str,
    *,
    encoding: str = "utf-8",
    **kw: Any,
) -> None:
    """Atomically write UTF-8 text using write_bytes_atomic."""
    write_bytes_atomic(path, text.encode(encoding), **kw)


def write_json_atomic(
    path: str | os.PathLike[str],
    obj: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
    separators: tuple[str, str] | None = None,
    ensure_ascii: bool = True,
    trailing_newline: bool = False,
    **kw: Any,
) -> None:
    """Atomically serialize and write a JSON value (dict, list, etc.) using write_text_atomic."""
    text = json.dumps(
        obj,
        indent=indent,
        sort_keys=sort_keys,
        separators=separators,
        ensure_ascii=ensure_ascii,
    )
    if trailing_newline:
        text += "\n"
    write_text_atomic(path, text, **kw)


def ffprobe_json(
    path: str | os.PathLike[str],
    *,
    show_entries: str | None = None,
    select_streams: str | None = None,
    show_streams: bool = False,
    show_format: bool = False,
    count_packets: bool = False,
    timeout_s: float = DEFAULT_FFPROBE_TIMEOUT_S,
    check_output_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run ffprobe with -v error -of json and stdin=DEVNULL, returning the parsed JSON dict."""
    cmd = ["ffprobe", "-v", "error"]
    if select_streams is not None:
        cmd.extend(["-select_streams", select_streams])
    if count_packets:
        cmd.append("-count_packets")
    if show_entries is not None:
        cmd.extend(["-show_entries", show_entries])
    if show_streams:
        cmd.append("-show_streams")
    if show_format:
        cmd.append("-show_format")
    cmd.extend(["-of", "json", "--", os.fspath(path)])

    if check_output_fn is not None:
        raw = check_output_fn(cmd, stdin=subprocess.DEVNULL, text=True, timeout=timeout_s)
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    else:
        cp = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if cp.returncode != 0:
            raise subprocess.CalledProcessError(cp.returncode, cmd, output=cp.stdout, stderr=cp.stderr)
        text = cp.stdout or ""

    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError(f"ffprobe returned non-object JSON for {path}")
    return obj
