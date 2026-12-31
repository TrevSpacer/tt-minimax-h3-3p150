# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Drop-in native ttnn 0.81.1 resident card server for MiniMax H3 on 2x Blackhole P150 (TT_VISIBLE_DEVICES=0,1).

Protocol-compatible with h6_server.py / h6_nodes.py / h6_submit.py:
  - Unix domain socket framing: 4-byte uint32 JSON header len, 8-byte uint64 payload len, JSON header, payload
  - Supports ops: ctx, octx, run (raw, pickle, oncard final/both), vae, vae_batch (DP=2), vae_encode_batch (DP=2), set_profile, stat, stop
  - Control files alongside <sock>: <stem>.stop (clean release), <stem>.profile (pristine|pristine_bf16)
  - Optional --heartbeat driver-liveness watchdog + clean SIGTERM/SIGINT device close
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import heapq
import inspect
import io
import json
import math
import mmap
import os
import re
import selectors
import signal
import socket
import stat
import struct
import tempfile
import threading
import time
from typing import Any

import torch

from h6_stack_fast import (
    CTX_CACHE_MAX,
    DEFAULT_RS_NUM_LINKS,
    ONCARD_MODES,
    PROFILES,
    H3FastStack,
)
from h7_vae_enc_fast import H3FastVAEEncoder
from h7_vae_fast import H3FastVAEDecoder

HDR_LEN_STRUCT = "<I"
BLOB_LEN_STRUCT = "<Q"
HDR_LEN_BYTES = 4
BLOB_LEN_BYTES = 8
RAW_ALIGN_BYTES = 64
SOCKET_TIMEOUT_S = 5.0
SERVER_TORCH_CPU_THREADS = 8
SERVER_QWEN_CPU_THREADS = 32
PRIO_MINIMAX = 0
PRIO_FLUX3 = 1
PRIO_IMAGE = 1
PRIO_WARMUP = 10
WARMUP_START_DELAY_S = 1.0
WARMUP_IMG_2MP_SIZE = "2048x1120"
WARMUP_IMG_4MP_SIZE = "2048x2048"
WARMUP_IMG_16MP_SIZE = "4096x4096"
WARMUP_IMG_DEFAULT_MIN_AREA = 2048 * 2048
WARMUP_IMG_SEED = 7919
WARMUP_IMG_STEPS = 1
WARMUP_IMG_1REF_704P_S = 2048
WARMUP_IMG_1REF_NUM_REFS = 1
WARMUP_IMG_1REF_TOKENS = 880
WARMUP_IMG_16REF_S = 33217
WARMUP_VID_141F_S = 39488
WARMUP_VID_REF2VA_141F_S = 54016
STATS_SNAPSHOT_INTERVAL_S = 60.0
STATS_SNAPSHOT_ACTIVE_INTERVAL_S = 2.0
WARMUP_ROUND_DIGITS = 2
DEFAULT_QWEN3VL_HOST = "127.0.0.1"
DEFAULT_QWEN3VL_PORT = 8198
DEFAULT_QWEN3VL_TOKENIZER_DIR = "./models/text_encoders/qwen25_tokenizer"
DEFAULT_FLUX3_HOST = "0.0.0.0"
DEFAULT_FLUX3_PORT = 8199
DEFAULT_IMAGE_HOST = "0.0.0.0"
DEFAULT_IMAGE_PORT = 8199
DEFAULT_IMAGE_VAE_CKPT = "./models/vae/minimax_h3_image_vae_fp16.safetensors"
DEFAULT_IMAGE_TRACE_BYTES = 128_000_000
DEFAULT_LORA_SCALE = 1.0
DEFAULT_FLUX3_TRACE_BYTES = 140_000_000
FLUX3_PUP_BFP4_MID_RANGE = (1, 32)
TP4_THRESHOLD = 4
HTTP_JOIN_TIMEOUT_S = 5.0
WARMUP_JOIN_TIMEOUT_S = 10.0
FRAME_READ_TIMEOUT_S = 60.0
FRAME_SEND_TIMEOUT_S = 60.0
MAX_HDR_BYTES = 16 * 1024 * 1024
MAX_BLOB_BYTES = 2 * 1024 * 1024 * 1024
MAX_SEAM_ENTRIES = 4096
SOCKET_PERMS = 0o600
DEFAULT_HEARTBEAT_TIMEOUT_S = 60.0
DEFAULT_HEARTBEAT_GRACE_S = 180.0
DEFAULT_BLOCKS = 50
DEFAULT_TP = 2
SOCKET_BACKLOG = 4
ROUND_SEAM_DIGITS = 4
ROUND_SUMMARY_DIGITS = 3
GIB_DIV = 2**30
VAE_MOMENTS_EMPTY_SHAPE = (0, 48, 1, 16, 16)
VAE_SHM_DIR = "/dev/shm"
VAE_SHM_PREFIX = "h3_vae_z_shm_"
VAE_SHM_SLOTS = 2
VAE_SHM_PERMS = 0o600
VAE_SHM_TTL_S = 120.0
VAE_SHM_DIR_SCAN_INTERVAL_S = 30.0
BF16_BYTES = 2
RAW_VIEW_SPEC_FIELDS = 5
RAW_VIEW_ALLOWED_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}
SWITCH_CKPT_ALLOWLIST: dict[str, str] = {
    "fl2va": "minimax_h3_fl2va_pruned_bf16.safetensors",
    "ref2va": "minimax_h3_ref2va_pruned_bf16.safetensors",
}


def _resolve_switch_ckpt_path(target: str, base_ckpt: str) -> str:
    """Strict CWE-22 allow-list for switch_ckpt RPC: accepts 'fl2va', 'ref2va', or canonical matching path in base_ckpt dir."""
    raw = str(target or "").strip()
    if not raw or "\x00" in raw:
        raise ValueError(f"Invalid switch_ckpt target: {target!r}")
    base_dir = os.path.realpath(os.path.dirname(os.path.realpath(base_ckpt)))
    allowed_paths = {
        mode: os.path.realpath(os.path.join(base_dir, fname))
        for mode, fname in SWITCH_CKPT_ALLOWLIST.items()
    }
    low = raw.lower()
    if low in allowed_paths:
        cand = allowed_paths[low]
    else:
        cand = os.path.realpath(raw)
        if cand not in allowed_paths.values():
            raise ValueError(
                f"Rejected switch_ckpt target {target!r}; allowed modes={sorted(allowed_paths.keys())}"
            )
    if os.path.dirname(cand) != base_dir or not os.path.isfile(cand):
        raise ValueError(f"switch_ckpt target missing or outside model dir: {cand}")
    return cand


def _send(sock: socket.socket, header: dict, blob: bytes = b"") -> None:
    hb = json.dumps(header).encode()
    prev_to = sock.gettimeout()
    sock.settimeout(FRAME_SEND_TIMEOUT_S)
    try:
        sock.sendall(struct.pack(HDR_LEN_STRUCT, len(hb)) + struct.pack(BLOB_LEN_STRUCT, len(blob)) + hb)
        if blob:
            sock.sendall(blob)
    finally:
        sock.settimeout(prev_to)


def _recvn(
    sock: socket.socket,
    n: int,
    allow_idle_timeout: bool = False,
    deadline: float | None = None,
) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise ConnectionError(f"frame read exceeded total deadline ({got}/{n} bytes)")
            sock.settimeout(rem)
        try:
            k = sock.recv_into(mv[got:], n - got)
        except socket.timeout:
            if allow_idle_timeout and got == 0:
                raise
            raise ConnectionError(f"partial frame read timed out ({got}/{n} bytes)") from None
        if not k:
            raise EOFError("peer closed")
        got += k
    return bytes(buf)


def _recvn_into(sock: socket.socket, n: int, deadline: float | None = None) -> torch.Tensor:
    buf = torch.empty(n, dtype=torch.uint8)
    mv = memoryview(buf.numpy())
    got = 0
    while got < n:
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise ConnectionError(f"frame body exceeded total deadline ({got}/{n} bytes)")
            sock.settimeout(rem)
        try:
            k = sock.recv_into(mv[got:], n - got)
        except socket.timeout:
            raise ConnectionError(f"partial frame body timed out ({got}/{n} bytes)") from None
        if not k:
            raise EOFError("peer closed")
        got += k
    return buf


def _recv(sock: socket.socket):
    """Receive one framed message matching h6_nodes._Card wire format: <u32 hdr_len><u64 blob_len><hdr><blob>."""
    t0 = time.perf_counter()
    h4 = _recvn(sock, HDR_LEN_BYTES, allow_idle_timeout=True)
    t1 = time.perf_counter()
    prev_to = sock.gettimeout()
    deadline = time.monotonic() + FRAME_READ_TIMEOUT_S
    try:
        hl = struct.unpack(HDR_LEN_STRUCT, h4)[0]
        if hl == 0 or hl > MAX_HDR_BYTES:
            raise ValueError(f"invalid frame header length {hl}")
        bl = struct.unpack(BLOB_LEN_STRUCT, _recvn(sock, BLOB_LEN_BYTES, deadline=deadline))[0]
        if bl > MAX_BLOB_BYTES:
            raise ValueError(f"invalid frame blob length {bl}")
        h = json.loads(_recvn(sock, hl, deadline=deadline))
        if not isinstance(h, dict):
            raise ValueError(f"invalid frame header type {type(h).__name__}")
        if bl == 0:
            blob = b""
        elif h.get("raw") is not None:
            blob = _recvn_into(sock, bl, deadline=deadline)
        else:
            blob = _recvn(sock, bl, deadline=deadline)
    finally:
        sock.settimeout(prev_to)
    t2 = time.perf_counter()
    return h, blob, t1 - t0, t2 - t1


def _blob_of(d: dict) -> bytes:
    b = io.BytesIO()
    torch.save(d, b)
    return b.getvalue()


def _send_raw(sock: socket.socket, header: dict, tensors: dict[str, torch.Tensor]) -> int:
    """Zero-copy raw tensor frame matching h6_nodes._Card._send_raw (64-byte aligned uint8 views)."""
    tensors = {k: t.detach().contiguous() for k, t in tensors.items()}
    spec = []
    off = 0
    for k, t in tensors.items():
        nb = t.numel() * t.element_size()
        spec.append([k, str(t.dtype).replace("torch.", ""), list(t.shape), off, nb])
        off += -(-nb // RAW_ALIGN_BYTES) * RAW_ALIGN_BYTES
    hb = json.dumps(dict(header, raw=spec)).encode()
    prev_to = sock.gettimeout()
    sock.settimeout(FRAME_SEND_TIMEOUT_S)
    try:
        sock.sendall(struct.pack(HDR_LEN_STRUCT, len(hb)) + struct.pack(BLOB_LEN_STRUCT, off) + hb)
        for (_, _, _, _, nb), t in zip(spec, tensors.values()):
            if nb:
                sock.sendall(t.reshape(-1).view(torch.uint8).numpy())
            pad = -nb % RAW_ALIGN_BYTES
            if pad:
                sock.sendall(bytes(pad))
    finally:
        sock.settimeout(prev_to)
    return off


def _raw_views(spec: list, buf: torch.Tensor) -> dict[str, torch.Tensor]:
    """Reconstruct zero-copy tensor views matching h6_nodes._Card._raw_views (strict allowlist + bounds check)."""
    out = {}
    buf_len = int(buf.numel()) if torch.is_tensor(buf) else len(buf)
    for item in spec:
        if not isinstance(item, (list, tuple)) or len(item) != RAW_VIEW_SPEC_FIELDS:
            raise ValueError(f"invalid raw tensor spec entry: {item!r}")
        k, dt_name, shape, off, nb = item
        if not isinstance(k, str) or not isinstance(dt_name, str) or dt_name not in RAW_VIEW_ALLOWED_DTYPES:
            raise ValueError(f"disallowed raw tensor dtype {dt_name!r} for key {k!r}")
        if not isinstance(shape, (list, tuple)) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
            raise ValueError(f"invalid raw tensor shape {shape!r} for key {k!r}")
        if isinstance(off, bool) or isinstance(nb, bool) or not isinstance(off, int) or not isinstance(nb, int):
            raise ValueError(f"invalid raw tensor offset/nbytes for key {k!r}")
        dt = RAW_VIEW_ALLOWED_DTYPES[dt_name]
        elem_size = torch.empty((), dtype=dt).element_size()
        numel = 1
        for d in shape:
            numel *= d
        if nb != numel * elem_size:
            raise ValueError(f"raw tensor nbytes mismatch for key {k!r}: {nb} != {numel * elem_size}")
        if off < 0 or nb < 0 or off + nb > buf_len:
            raise ValueError(f"raw tensor slice [{off}:{off + nb}] out of bounds ({buf_len}) for key {k!r}")
        if nb and (off % elem_size) != 0:
            raise ValueError(f"raw tensor offset {off} not aligned to {elem_size} bytes for key {k!r}")
        out[k] = buf[off : off + nb].view(dt).reshape(shape) if nb else torch.empty(shape, dtype=dt)
    return out


def _atomic_write_json(path: str, payload: dict, *, preserve_mtime: bool = False) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    with _ATOMIC_JSON_LOCK:
        orig_ns: tuple[int, int] | None = None
        if preserve_mtime:
            try:
                st = os.stat(path)
                orig_ns = (st.st_atime_ns, st.st_mtime_ns)
            except OSError:
                orig_ns = None
        fd, tmp = tempfile.mkstemp(prefix=".h6tmp_", suffix=".json", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            if orig_ns is not None:
                try:
                    os.utime(tmp, ns=orig_ns)
                except OSError:
                    pass
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


_ATOMIC_JSON_LOCK = threading.Lock()

DEFAULT_LORA_DIRS: tuple[str, ...] = ("$HOME/h3_lora", "./models/loras")
DEFAULT_LORA_NONE_LABEL = "None (Main Model)"
LORA_SCALE_MIN = -4.0
LORA_SCALE_MAX = 4.0
LORA_SCALE_ROUND_DIGITS = 6
LORA_SCAN_MAX_DEPTH = 3
LORA_MIB_DIV = float(1024 * 1024)
LORA_MIB_ROUND_DIGITS = 1
LORA_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/\-]{0,127}$")


def parse_lora_dirs(raw: str | None = None) -> tuple[str, ...]:
    """Parse os.pathsep-delimited H3_LORA_DIRS with env-var and tilde expansion."""
    val = os.environ.get("H3_LORA_DIRS") if raw is None else raw
    if not val or not str(val).strip():
        return DEFAULT_LORA_DIRS
    out: list[str] = []
    for part in str(val).split(os.pathsep):
        cleaned = part.strip()
        if cleaned:
            out.append(os.path.expanduser(os.path.expandvars(cleaned)))
    return tuple(out) if out else DEFAULT_LORA_DIRS


def _is_contained_lora_file(root_real: str, cand_path: str) -> bool:
    """Verify every path component below root_real is non-symlink (CWE-22/59) and final target is a regular file."""
    rel = os.path.relpath(cand_path, root_real)
    if rel == "." or rel.startswith("..") or os.path.isabs(rel):
        return False
    cur = root_real
    for part in rel.split(os.sep):
        if part in ("", ".", ".."):
            return False
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            return False
    real_c = os.path.realpath(cur)
    if not real_c.startswith(root_real + os.sep):
        return False
    try:
        st = os.lstat(cur)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode)


def _scan_allowed_lora_entries(allowed_dirs: tuple[str, ...] | list[str] | None = None) -> list[tuple[str, str, int]]:
    """Return [(logical_id, real_path, size_bytes)] across allowlisted LoRA directories (zero symlinks)."""
    dirs = tuple(allowed_dirs) if allowed_dirs is not None else parse_lora_dirs()
    seen_ids: set[str] = set()
    entries: list[tuple[str, str, int]] = []
    for raw_dir in dirs:
        d_exp = os.path.expanduser(os.path.expandvars(str(raw_dir)))
        if not d_exp or os.path.islink(d_exp) or not os.path.isdir(d_exp):
            continue
        root_real = os.path.realpath(d_exp)
        for cur_root, subdirs, files in os.walk(root_real, followlinks=False):
            rel_root = os.path.relpath(cur_root, root_real)
            depth = 0 if rel_root == "." else len(rel_root.split(os.sep))
            if depth >= LORA_SCAN_MAX_DEPTH:
                subdirs[:] = []
            else:
                subdirs[:] = sorted(sd for sd in subdirs if not os.path.islink(os.path.join(cur_root, sd)))
            for fn in sorted(files):
                if not fn.endswith(".safetensors"):
                    continue
                full = os.path.join(cur_root, fn)
                if not _is_contained_lora_file(root_real, full):
                    continue
                rel_p = os.path.relpath(full, root_real).replace(os.sep, "/")
                logical_id = rel_p[: -len(".safetensors")]
                if logical_id in seen_ids:
                    continue
                try:
                    sz = int(os.lstat(full).st_size)
                except OSError:
                    continue
                seen_ids.add(logical_id)
                entries.append((logical_id, os.path.realpath(full), sz))
    entries.sort(key=lambda row: row[0])
    return entries


def discover_allowed_loras(allowed_dirs: tuple[str, ...] | list[str] | None = None) -> list[dict[str, Any]]:
    """Return UI-safe logical LoRA catalog (id, label, size_mib) with zero raw host paths."""
    out: list[dict[str, Any]] = []
    for logical_id, _real_p, sz in _scan_allowed_lora_entries(allowed_dirs):
        out.append({
            "id": logical_id,
            "label": logical_id.replace("/", " / "),
            "size_mib": round(sz / LORA_MIB_DIV, LORA_MIB_ROUND_DIGITS),
        })
    return out


def resolve_allowed_lora_path(
    name_or_id: Any, allowed_dirs: tuple[str, ...] | list[str] | None = None
) -> tuple[str, str]:
    """Resolve a logical LoRA ID to (logical_id, real_path) or ('', '') for Main; fail closed on invalid/escaping names."""
    if name_or_id is None:
        return ("", "")
    if not isinstance(name_or_id, str):
        raise ValueError(f"lora_name must be a string or None, got {type(name_or_id).__name__}")
    raw = name_or_id.strip()
    if not raw or raw.lower() in ("none", DEFAULT_LORA_NONE_LABEL.lower()):
        return ("", "")
    if (
        "\x00" in raw
        or "\\" in raw
        or raw.startswith("/")
        or any(seg in ("", ".", "..") for seg in raw.split("/"))
    ):
        raise ValueError(f"Rejected unsafe LoRA identifier: {name_or_id!r}")
    if not LORA_SAFE_ID_RE.match(raw):
        raise ValueError(f"Invalid LoRA identifier syntax: {name_or_id!r}")
    want_id = raw[: -len(".safetensors")] if raw.endswith(".safetensors") else raw
    entries = _scan_allowed_lora_entries(allowed_dirs)
    for lid, real_p, _sz in entries:
        if lid == want_id:
            return (lid, real_p)
    base_matches = [(lid, real_p) for lid, real_p, _sz in entries if lid.rsplit("/", 1)[-1] == want_id]
    if len(base_matches) == 1:
        return base_matches[0]
    raise ValueError(f"LoRA not found in allowlisted directories: {name_or_id!r}")


def revalidate_allowed_lora_path(
    logical_id: str,
    allowed_dirs: tuple[str, ...] | list[str] | None = None,
    *,
    expected_real_path: str | None = None,
) -> tuple[str, os.stat_result]:
    """Re-verify containment and non-symlink regular-file status under dev_lock (1 direct check when expected_real_path given)."""
    dirs = tuple(allowed_dirs) if allowed_dirs is not None else parse_lora_dirs()
    real_p = ""
    if expected_real_path:
        for raw_dir in dirs:
            d_exp = os.path.expanduser(os.path.expandvars(str(raw_dir)))
            if not d_exp or os.path.islink(d_exp) or not os.path.isdir(d_exp):
                continue
            root_real = os.path.realpath(d_exp)
            if _is_contained_lora_file(root_real, expected_real_path):
                rel_p = os.path.relpath(expected_real_path, root_real).replace(os.sep, "/")
                if rel_p.endswith(".safetensors") and rel_p[: -len(".safetensors")] == logical_id:
                    real_p = os.path.realpath(expected_real_path)
                    break
    if not real_p:
        _lid, real_p = resolve_allowed_lora_path(logical_id, dirs)
    if not real_p:
        raise ValueError(f"LoRA vanished or became invalid: {logical_id!r}")
    try:
        st = os.lstat(real_p)
    except OSError as exc:
        raise ValueError(f"LoRA file unreadable for {logical_id!r}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"LoRA target is not a regular file for {logical_id!r}")
    return (real_p, st)


def _sanitize_lora_rpc_error(
    exc: BaseException,
    *,
    logical_id: str = "",
    real_lora_path: str = "",
    ckpt_path: str = "",
    allowed_dirs: tuple[str, ...] | list[str] = (),
) -> str:
    """Strip raw host filesystem paths from set_lora RPC error strings before sending over h6.sock."""
    msg = str(exc)
    label = logical_id or "<lora>"
    for raw_p, repl in (
        (real_lora_path, label),
        (os.path.dirname(real_lora_path) if real_lora_path else "", "<lora_dir>"),
        (ckpt_path, os.path.basename(ckpt_path) if ckpt_path else "<ckpt>"),
        (os.path.dirname(ckpt_path) if ckpt_path else "", "<ckpt_dir>"),
    ):
        if raw_p:
            msg = msg.replace(raw_p, repl)
    for d in allowed_dirs:
        d_exp = os.path.expanduser(os.path.expandvars(str(d)))
        for cand in (d_exp, os.path.realpath(d_exp) if d_exp else ""):
            if cand and cand != os.sep:
                msg = msg.replace(cand, "<lora_dir>")
    return msg


def _validate_lora_scale(raw_scale: Any) -> float:
    if raw_scale is None:
        return float(DEFAULT_LORA_SCALE)
    if isinstance(raw_scale, bool) or not isinstance(raw_scale, (int, float)):
        raise ValueError(f"lora_scale must be finite in [{LORA_SCALE_MIN}, {LORA_SCALE_MAX}], got {raw_scale!r}")
    sc = float(raw_scale)
    if not math.isfinite(sc) or sc < LORA_SCALE_MIN or sc > LORA_SCALE_MAX:
        raise ValueError(f"lora_scale must be finite in [{LORA_SCALE_MIN}, {LORA_SCALE_MAX}], got {raw_scale!r}")
    return sc


class _VaeShmPool:
    """Per-request POSIX /dev/shm writer for zero-copy vae_batch_z (mode 0600, O_NOFOLLOW, TTL reaper).

    Each acquire() creates a unique per-request file (`oneshot=True`) so concurrent clients or >2 pipelined
    waves never overwrite or ftruncate an active consumer's mapping (0 SIGBUS / 0 frame corruption).
    The server closes its mmap+fd immediately after writing via release_writer(); the client opens+mmaps
    and unlinks immediately; sweep_stale() reaps any file orphaned by a crashed client past VAE_SHM_TTL_S.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._uid = os.getuid()
        self._pid = os.getpid()
        self._pending: dict[str, float] = {}
        self._name_to_path: dict[str, str] = {}
        self._active_writers: dict[str, tuple[int, mmap.mmap, str]] = {}
        self._deferred_mmaps: list[mmap.mmap] = []
        self._last_dir_scan_ts: float = 0.0
        self.sweep_stale(force_all_own_pid=False)

    def acquire(self, shape: tuple[int, int, int]) -> tuple[str, torch.Tensor] | None:
        if not os.path.isdir(VAE_SHM_DIR):
            return None
        n_tiles, n_patch, out_dim = int(shape[0]), int(shape[1]), int(shape[2])
        n_elems = n_tiles * n_patch * out_dim
        n_bytes = n_elems * BF16_BYTES
        if n_bytes <= 0:
            return None
        self.sweep_stale()
        with self._lock:
            self._seq += 1
            seq = self._seq
        name = f"{VAE_SHM_PREFIX}{self._uid}_{self._pid}_{seq}.bin"
        path = os.path.join(VAE_SHM_DIR, name)
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, VAE_SHM_PERMS)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != self._uid:
                raise RuntimeError(f"VAE SHM slot {path} failed S_ISREG/uid check")
            os.fchmod(fd, VAE_SHM_PERMS)
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(fd, 0, n_bytes)
            else:
                os.ftruncate(fd, n_bytes)
            mm = mmap.mmap(fd, n_bytes, access=mmap.ACCESS_WRITE)
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        with self._lock:
            self._pending[path] = time.monotonic()
            self._name_to_path[name] = path
            self._active_writers[name] = (fd, mm, path)
        tensor = torch.frombuffer(mm, dtype=torch.bfloat16, count=n_elems).reshape(n_tiles, n_patch, out_dim)
        return name, tensor

    def release_writer(self, name: str, *, unlink: bool = False) -> None:
        with self._lock:
            entry = self._active_writers.pop(name, None)
            path = entry[2] if entry is not None else self._name_to_path.get(name)
            if unlink:
                self._name_to_path.pop(name, None)
                if path is not None:
                    self._pending.pop(path, None)
        if entry is not None:
            fd, mm, _p = entry
            try:
                mm.close()
            except BufferError:
                with self._lock:
                    self._deferred_mmaps.append(mm)
            try:
                os.close(fd)
            except OSError:
                pass
        if unlink and path is not None:
            try:
                os.unlink(path)
            except OSError:
                pass

    def sweep_stale(self, *, force_all_own_pid: bool = False) -> int:
        now = time.monotonic()
        removed = 0
        with self._lock:
            still_open: list[mmap.mmap] = []
            for mm in self._deferred_mmaps:
                try:
                    mm.close()
                except BufferError:
                    still_open.append(mm)
                except Exception:
                    pass
            self._deferred_mmaps = still_open
            expired = [p for p, ts in self._pending.items() if force_all_own_pid or (now - ts) >= VAE_SHM_TTL_S]
            exp_set = set(expired)
            for p in expired:
                self._pending.pop(p, None)
            if exp_set:
                for k in [nm for nm, vp in self._name_to_path.items() if vp in exp_set]:
                    self._name_to_path.pop(k, None)
            do_dir_scan = force_all_own_pid or (now - self._last_dir_scan_ts) >= VAE_SHM_DIR_SCAN_INTERVAL_S
            if do_dir_scan:
                self._last_dir_scan_ts = now
        for p in expired:
            try:
                os.unlink(p)
                removed += 1
            except FileNotFoundError:
                pass
            except OSError:
                pass
        if not do_dir_scan:
            return removed
        own_prefix = f"{VAE_SHM_PREFIX}{self._uid}_"
        try:
            for fname in os.listdir(VAE_SHM_DIR):
                if not (fname.startswith(own_prefix) and fname.endswith(".bin")):
                    continue
                fpath = os.path.join(VAE_SHM_DIR, fname)
                try:
                    st = os.lstat(fpath)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode) or st.st_uid != self._uid:
                    continue
                if (time.time() - st.st_mtime) >= VAE_SHM_TTL_S:
                    try:
                        os.unlink(fpath)
                        removed += 1
                    except OSError:
                        pass
        except OSError:
            pass
        return removed

    def close(self) -> None:
        with self._lock:
            names = list(self._active_writers.keys())
        for name in names:
            self.release_writer(name, unlink=True)
        self.sweep_stale(force_all_own_pid=True)


class PriorityDeviceLock:
    """Priority-ordered exclusive lock for a shared MeshDevice (PRIO_MINIMAX=0 preempts PRIO_FLUX3=1)."""

    is_priority_lock = True
    supports_release_traces_only = True

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._held = False
        self._closed = False
        self._seq = 0
        self._waiters: list[tuple[int, int]] = []
        self._on_acquire: dict[int, Any] = {}
        self._vae_trace_release: Any = None
        self._qwen_trace_release: Any = None
        self._extra_trace_releases: list[tuple[Any, int | None]] = []

    def set_on_acquire(self, priority: int, callback) -> None:
        with self._cond:
            if callback is None:
                self._on_acquire.pop(int(priority), None)
            else:
                self._on_acquire[int(priority)] = callback

    def add_trace_release(self, callback, *, skip_priority: int | None = None) -> None:
        if callback is None:
            return
        skip_p = int(skip_priority) if skip_priority is not None else None
        with self._cond:
            self._extra_trace_releases = [
                (cb, sp) for cb, sp in self._extra_trace_releases if cb is not callback
            ]
            self._extra_trace_releases.append((callback, skip_p))

    def set_vae_trace_release(self, callback) -> None:
        with self._cond:
            self._vae_trace_release = callback

    def set_qwen_trace_release(self, callback) -> None:
        with self._cond:
            self._qwen_trace_release = callback

    def locked(self) -> bool:
        with self._cond:
            return self._held

    def mark_closed(self) -> None:
        """Mark the underlying MeshDevice closed so waking/future callers fail cleanly instead of touching a closed mesh."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @contextlib.contextmanager
    def acquire(
        self,
        priority: int = PRIO_MINIMAX,
        run_hooks: bool = True,
        keep_vae_trace: bool = False,
        keep_qwen_trace: bool = False,
        release_traces_only: bool = False,
        allow_when_closed: bool = False,
    ):
        prio_i = int(priority)
        with self._cond:
            if self._closed and not allow_when_closed:
                raise RuntimeError("MeshDevice is shutting down")
            self._seq += 1
            ticket = (prio_i, self._seq)
            heapq.heappush(self._waiters, ticket)
            try:
                while (self._held or self._waiters[0] != ticket) and not (self._closed and not allow_when_closed):
                    self._cond.wait()
                if self._closed and not allow_when_closed:
                    raise RuntimeError("MeshDevice is shutting down")
                heapq.heappop(self._waiters)
                self._held = True
                do_traces = run_hooks or release_traces_only
                hook = self._on_acquire.get(prio_i) if (run_hooks and not release_traces_only) else None
                vae_rel = None if (keep_vae_trace or not do_traces) else self._vae_trace_release
                qwen_rel = None if (keep_qwen_trace or not do_traces) else self._qwen_trace_release
                extra_rels = (
                    [
                        cb
                        for cb, sp in self._extra_trace_releases
                        if release_traces_only or sp is None or sp != prio_i
                    ]
                    if do_traces
                    else []
                )
            except BaseException:
                if ticket in self._waiters:
                    self._waiters.remove(ticket)
                    heapq.heapify(self._waiters)
                    self._cond.notify_all()
                raise
        try:
            if vae_rel is not None:
                vae_rel()
            if qwen_rel is not None:
                try:
                    qwen_rel(drop_large_kv=True)
                except TypeError:
                    qwen_rel()
            for er in extra_rels:
                er()
            if hook is not None:
                hook()
            yield
        finally:
            with self._cond:
                self._held = False
                self._cond.notify_all()


PRISTINE_BF16_PROFILE = "pristine_bf16"
BF16_WEIGHT_PROFILES = ("pristine_bf16", "pristine_bf16_hifi4")
HEAVY_VIDEO_QWEN_KV_EVICT_S = 50_000
HEAVY_VIDEO_QWEN_KV_RETAIN_MAX = 2048
CORESIDENT_IMAGE_FALLBACK_PROFILE = "bfp8_sparse"
ENV_IMAGE_PROFILE = "H6_IMAGE_PROFILE"


def _resolve_image_coresidency(
    profile: str,
    image_ckpt: str | None,
    dit_ram_swap: bool,
) -> tuple[bool, str, str]:
    """Resolve (use_ram_swap, dram_mode, image_profile) for co-resident H3-Image.

    Under BF16-weight Video Gold Master profiles (`pristine_bf16`, `pristine_bf16_hifi4`),
    loading both 50-block Video and Image DiTs in BF16 leaves only ~1.95 GiB/card free DRAM
    and OOMs on the first 141f ReduceScatter. Automatically switch to ram_swap with compact
    bfp8_sparse Image DiT so Video Gold Master keeps ~10.5 GiB/card free DRAM while :8199 Image
    stays callable on demand. Optional H6_IMAGE_PROFILE lets :8199 run an independent BFP8
    profile (e.g. pristine HiFi2 or pristine_hifi4) without changing Video DiT.
    """
    if not image_ckpt:
        return False, "all_resident", profile
    ov = os.environ.get(ENV_IMAGE_PROFILE, "").strip()
    if ov:
        valid_img_profs = tuple(p for p in PROFILES if p not in BF16_WEIGHT_PROFILES)
        if ov not in valid_img_profs:
            raise ValueError(
                f"{ENV_IMAGE_PROFILE}={ov!r} is unsupported for co-resident H3-Image; expected one of {valid_img_profs}"
            )
    if profile in BF16_WEIGHT_PROFILES:
        return True, "ram_swap", ov or CORESIDENT_IMAGE_FALLBACK_PROFILE
    use_swap = bool(dit_ram_swap)
    return use_swap, ("ram_swap" if use_swap else "all_resident"), ov or profile


def _call_warmup_synthetic(dit: Any, seq_len: int, **kw: Any) -> float:
    """Invoke dit.warmup_synthetic_step forwarding only kwargs accepted by its signature (test-mock safe)."""
    fn = dit.warmup_synthetic_step
    try:
        sig = inspect.signature(fn)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not has_varkw:
            kw = {k: v for k, v in kw.items() if k in sig.parameters}
    except (TypeError, ValueError):
        pass
    return float(fn(seq_len, **kw))


def _precision_telemetry(eng: Any, vae: Any, img_dit: Any, img_vae: Any) -> dict[str, Any]:
    """Build unified precision observability fields shared across h6.ready, stats RPC, and :8199 /metrics."""
    if callable(getattr(eng, "_use_hifi4_mm", None)):
        use_hifi4 = bool(eng._use_hifi4_mm())
    else:
        use_hifi4 = (getattr(eng, "profile", "") in ("pristine_hifi4", "pristine_bf16_hifi4")) or bool(
            getattr(eng, "pristine_hifi4", False)
        )
    if img_vae is None:
        iv_prec = None
    elif callable(getattr(img_vae, "precision_summary", None)):
        iv_prec = img_vae.precision_summary()
    else:
        iv_prec = {
            "hi_prec": bool(getattr(img_vae, "hi_prec", False)),
            "bf16_act": bool(getattr(img_vae, "bf16_act", False)),
            "hifi4": bool(getattr(img_vae, "hifi4_prec", False)),
        }
    return {
        "pristine_hifi4": use_hifi4,
        "image_profile": getattr(img_dit, "profile", None) if img_dit is not None else None,
        "video_vae_hi_prec": bool(getattr(vae, "hi_prec", False)) if vae is not None else None,
        "image_vae_hi_prec": iv_prec["hi_prec"] if iv_prec is not None else None,
        "image_vae_bf16_act": iv_prec["bf16_act"] if iv_prec is not None else None,
        "image_vae_hifi4": iv_prec["hifi4"] if iv_prec is not None else None,
    }


def _run_h3_background_warmup(
    eng: Any,
    img_eng: Any,
    dev_lock: Any,
    stop_flag: list[bool],
    ready_path: str,
    ready_info: dict[str, Any],
    *,
    ready_info_lock: threading.Lock | None = None,
    run_shape_warmup: bool = True,
    materialize_alt: bool = True,
    warmup_extended: bool = False,
) -> None:
    """Non-blocking lowest-priority post-ready background tasks: alt-ckpt RAM materialization + hero shape ProgramCache warmup."""
    time.sleep(WARMUP_START_DELAY_S)
    warmed: list[str] = []
    t_all = time.perf_counter()
    ready_dirty = False
    rlock = ready_info_lock if ready_info_lock is not None else contextlib.nullcontext()

    if materialize_alt and not stop_flag[0] and callable(getattr(eng, "materialize_alt_ckpt_bundles", None)):
        try:
            mat_res = eng.materialize_alt_ckpt_bundles(dev_lock=dev_lock, prio=PRIO_WARMUP, stop_flag=stop_flag)
            if mat_res.get("materialized_bundles", 0) > 0 and not stop_flag[0]:
                with rlock:
                    ready_info["alt_ckpt_materialized"] = True
                    ready_info["alt_ckpt_materialize_s"] = round(float(mat_res.get("elapsed_s", 0.0)), WARMUP_ROUND_DIGITS)
                ready_dirty = True
                print(
                    f"[h6-fast] background alt-ckpt materialize complete ({mat_res['materialized_tensors']} tensors) "
                    f"in {mat_res['elapsed_s']:.2f}s",
                    flush=True,
                )
        except Exception as exc:
            print(f"[h6-fast] background alt-ckpt materialize skipped ({exc})", flush=True)

    img_on_dev = run_shape_warmup and img_eng is not None and bool(getattr(getattr(img_eng, "dit", None), "_blocks_on_device", True))

    def _run_img_warmup_shape(label: str, size_str: str, prompt_text: str) -> None:
        try:
            with dev_lock.acquire(PRIO_WARMUP):
                if not stop_flag[0] and bool(getattr(getattr(img_eng, "dit", None), "_blocks_on_device", True)):
                    t0 = time.perf_counter()
                    stats_ref = getattr(img_eng, "_stats", None)
                    saved_stats = dict(stats_ref) if isinstance(stats_ref, dict) else None
                    gen_kw: dict[str, Any] = {
                        "size": size_str,
                        "seed": WARMUP_IMG_SEED,
                        "steps": WARMUP_IMG_STEPS,
                        "is_warmup": True,
                    }
                    if "x" in size_str:
                        try:
                            ws, hs = size_str.lower().split("x", 1)
                            area = int(ws) * int(hs)
                            if area > 0:
                                gen_kw["min_generation_area"] = min(WARMUP_IMG_DEFAULT_MIN_AREA, area)
                        except (ValueError, TypeError):
                            pass
                    try:
                        img_eng.generate(prompt_text, **gen_kw)
                    finally:
                        if saved_stats is not None and isinstance(stats_ref, dict):
                            stats_ref.update(saved_stats)
                        if hasattr(img_eng.dit, "evict_large_ccl_bufs"):
                            img_eng.dit.evict_large_ccl_bufs()
                    warmed.append(label)
                    print(f"[h6-fast] warmup {label} done in {time.perf_counter() - t0:.2f}s", flush=True)
        except Exception as exc:
            print(f"[h6-fast] warmup {label} skipped ({exc})", flush=True)

    if img_on_dev and not stop_flag[0]:
        _run_img_warmup_shape("img_2048_4mp", WARMUP_IMG_4MP_SIZE, "Warmup benchmark still frame.")

    if img_on_dev and warmup_extended and not stop_flag[0]:
        _run_img_warmup_shape("img_2048x1120_2mp", WARMUP_IMG_2MP_SIZE, "Warmup benchmark 2MP cinema frame.")

    if img_on_dev and warmup_extended and not stop_flag[0]:
        _run_img_warmup_shape("img_4096_16mp", WARMUP_IMG_16MP_SIZE, "Warmup benchmark 16MP frame.")

    if img_on_dev and warmup_extended and not stop_flag[0] and callable(getattr(img_eng.dit, "warmup_synthetic_step", None)):
        try:
            with dev_lock.acquire(PRIO_WARMUP):
                if not stop_flag[0] and bool(getattr(getattr(img_eng, "dit", None), "_blocks_on_device", True)):
                    dt = _call_warmup_synthetic(
                        img_eng.dit,
                        WARMUP_IMG_1REF_704P_S,
                        image_mode=True,
                        num_refs=WARMUP_IMG_1REF_NUM_REFS,
                        tokens_per_ref=WARMUP_IMG_1REF_TOKENS,
                        target_tokens=WARMUP_IMG_1REF_TOKENS,
                    )
                    warmed.append("img_1ref_1280x704")
                    print(f"[h6-fast] warmup img_1ref_1280x704 (S={WARMUP_IMG_1REF_704P_S}) done in {dt:.2f}s", flush=True)
        except Exception as exc:
            print(f"[h6-fast] warmup img_1ref_1280x704 skipped ({exc})", flush=True)

    if img_on_dev and not stop_flag[0] and callable(getattr(img_eng.dit, "warmup_synthetic_step", None)):
        try:
            with dev_lock.acquire(PRIO_WARMUP):
                if not stop_flag[0] and bool(getattr(getattr(img_eng, "dit", None), "_blocks_on_device", True)):
                    dt = _call_warmup_synthetic(img_eng.dit, WARMUP_IMG_16REF_S, image_mode=True)
                    warmed.append("img_16ref_4mp")
                    print(f"[h6-fast] warmup img_16ref_4mp (S={WARMUP_IMG_16REF_S}) done in {dt:.2f}s", flush=True)
        except Exception as exc:
            print(f"[h6-fast] warmup img_16ref_4mp skipped ({exc})", flush=True)

    if run_shape_warmup and bool(getattr(eng, "_blocks_on_device", True)) and not stop_flag[0] and callable(getattr(eng, "warmup_synthetic_step", None)):
        try:
            with dev_lock.acquire(PRIO_WARMUP):
                live_vid_armed = (getattr(eng, "_sig", None) is not None) or (getattr(eng, "oc_kinds", None) is not None)
                if not stop_flag[0] and bool(getattr(eng, "_blocks_on_device", True)) and not live_vid_armed:
                    if img_eng is not None and hasattr(getattr(img_eng, "dit", None), "evict_large_ccl_bufs"):
                        img_eng.dit.evict_large_ccl_bufs()
                    dt = eng.warmup_synthetic_step(WARMUP_VID_141F_S, image_mode=False)
                    warmed.append("vid_fl2va_141f")
                    print(f"[h6-fast] warmup vid_fl2va_141f (S={WARMUP_VID_141F_S}) done in {dt:.2f}s", flush=True)
                elif live_vid_armed:
                    print("[h6-fast] warmup vid_fl2va_141f skipped (live video client armed)", flush=True)
        except Exception as exc:
            print(f"[h6-fast] warmup vid_fl2va_141f skipped ({exc})", flush=True)

    if run_shape_warmup and warmup_extended and bool(getattr(eng, "_blocks_on_device", True)) and not stop_flag[0] and callable(getattr(eng, "warmup_synthetic_step", None)):
        try:
            with dev_lock.acquire(PRIO_WARMUP):
                live_vid_armed = (getattr(eng, "_sig", None) is not None) or (getattr(eng, "oc_kinds", None) is not None)
                if not stop_flag[0] and bool(getattr(eng, "_blocks_on_device", True)) and not live_vid_armed:
                    dt = eng.warmup_synthetic_step(WARMUP_VID_REF2VA_141F_S, image_mode=False)
                    if hasattr(eng, "evict_large_ccl_bufs"):
                        eng.evict_large_ccl_bufs()
                    warmed.append("vid_ref2va_141f")
                    print(f"[h6-fast] warmup vid_ref2va_141f (S={WARMUP_VID_REF2VA_141F_S}) done in {dt:.2f}s", flush=True)
                elif live_vid_armed:
                    print("[h6-fast] warmup vid_ref2va_141f skipped (live video client armed)", flush=True)
        except Exception as exc:
            print(f"[h6-fast] warmup vid_ref2va_141f skipped ({exc})", flush=True)

    if (warmed or ready_dirty) and not stop_flag[0]:
        try:
            with dev_lock.acquire(PRIO_WARMUP, run_hooks=False):
                dram_free = round(eng.dram_free_mib(), 1)
            with rlock:
                if warmed:
                    ready_info["warmed_shapes"] = warmed
                ready_info["warmup_elapsed_s"] = round(time.perf_counter() - t_all, WARMUP_ROUND_DIGITS)
                ready_info["dram_free_mib_per_card"] = dram_free
                snap_ready = dict(ready_info)
            _atomic_write_json(ready_path, snap_ready, preserve_mtime=True)
            print(
                f"[h6-fast] background post-ready complete (warmed={warmed}, alt_mat={snap_ready.get('alt_ckpt_materialized', False)}) "
                f"in {snap_ready['warmup_elapsed_s']:.2f}s | DRAM free/card={dram_free:.1f} MiB",
                flush=True,
            )
        except Exception as exc:
            print(f"[h6-fast] warmup ready_info update skipped ({exc})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="MiniMax H3 native ttnn 0.81.1 Blackhole P150 card server")
    ap.add_argument("--ckpt", default="./models/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors")
    ap.add_argument(
        "--alt-ckpt",
        default=None,
        help="Optional alternate fl2va/ref2va checkpoint to preload into pinned host RAM for instant ~1s DMA hot-swap",
    )
    ap.add_argument("--vae-ckpt", default="./models/vae/minimax_h3_video_vae_fp16.safetensors")
    ap.add_argument("--sock", default="/tmp/tt_minimax_h3_h6.sock")
    ap.add_argument("--ready", default="/tmp/tt_minimax_h3_h6.ready")
    ap.add_argument("--stats", default="/tmp/tt_minimax_h3_h6_stats.json")
    ap.add_argument("--profile", default=os.environ.get("H6_PROFILE", "pristine"), choices=list(PROFILES))
    ap.add_argument("--oncard", default=os.environ.get("H6_ONCARD_SRV", "both"), choices=list(ONCARD_MODES))
    ap.add_argument("--tp", type=int, default=DEFAULT_TP)
    ap.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS)
    ap.add_argument("--num-links", type=int, default=DEFAULT_RS_NUM_LINKS)
    ap.add_argument("--sdpa-q-chunk", type=int, default=None)
    ap.add_argument("--sdpa-k-chunk", type=int, default=None)
    ap.add_argument("--no-vae", action="store_true")
    ap.add_argument("--no-vae-enc", action="store_true")
    ap.add_argument("--heartbeat", default=None)
    ap.add_argument("--heartbeat-timeout", type=float, default=DEFAULT_HEARTBEAT_TIMEOUT_S)
    ap.add_argument("--heartbeat-grace", type=float, default=DEFAULT_HEARTBEAT_GRACE_S)
    ap.add_argument("--qwen3vl-ckpt", default=None, help="Optional co-resident Qwen3-VL-32B safetensors on shared MeshDevice")
    ap.add_argument("--qwen3vl-tokenizer-dir", default=DEFAULT_QWEN3VL_TOKENIZER_DIR)
    ap.add_argument("--qwen3vl-host", default=DEFAULT_QWEN3VL_HOST)
    ap.add_argument("--qwen3vl-port", type=int, default=0, help="Qwen3-VL HTTP port (default 8198 when --qwen3vl-ckpt is set)")
    ap.add_argument(
        "--qwen3vl-vit-device",
        choices=["auto", "cpu", "card"],
        default="auto",
        help="ViT placement: auto selects 'card' (TP=4 exact FP32) when tp>=4 else 'cpu'",
    )
    ap.add_argument("--qwen3vl-fused-add-rmsnorm", action="store_true")
    ap.add_argument("--qwen3vl-no-fused-gqa", action="store_true")
    ap.add_argument("--flux3-model-dir", default=None, help="Optional co-resident FLUX 3 Image Klein model dir on shared MeshDevice")
    ap.add_argument("--flux3-pup-dir", default=None, help="Optional co-resident 9B Qwen3.5 PUP model dir")
    ap.add_argument("--flux3-host", default=DEFAULT_FLUX3_HOST)
    ap.add_argument("--flux3-port", type=int, default=0, help="FLUX 3 HTTP port (default 8199 when --flux3-model-dir is set)")
    ap.add_argument("--flux3-no-pup", action="store_true")
    ap.add_argument("--flux3-warmup", action="store_true")
    ap.add_argument("--flux3-bfp4-pup", action="store_true")
    ap.add_argument("--flux3-no-trace", action="store_true")
    ap.add_argument("--image-ckpt", default=None, help="Optional co-resident MiniMax-H3-Image DiT safetensors on shared MeshDevice")
    ap.add_argument("--image-vae-ckpt", default=DEFAULT_IMAGE_VAE_CKPT, help="MiniMax-H3-Image 24L 2D VAE safetensors")
    ap.add_argument("--image-host", default=DEFAULT_IMAGE_HOST)
    ap.add_argument("--image-port", type=int, default=0, help="MiniMax-H3-Image HTTP port (default 8199 when --image-ckpt is set)")
    ap.add_argument("--dit-ram-swap", action="store_true", help="Mode B: swap inactive Video/Image DiT BFP8 blocks to pinned host RAM")
    ap.add_argument("--warmup-h3-shapes", action="store_true", help="Background post-ready ProgramCache warmup for 4MP, 16-Ref 4MP, and 141f Video")
    ap.add_argument("--warmup-extended", action="store_true", help="Opt-in extended warmup adding img_4096_16mp and vid_ref2va_141f")
    ap.add_argument("--lora", default=None, help="Optional Turbo LoRA safetensors folded into Video DiT at load time")
    ap.add_argument("--lora-scale", type=float, default=DEFAULT_LORA_SCALE, help="Scale for --lora (default 1.0)")
    ap.add_argument("--trace-region-bytes", type=int, default=0)
    ap.add_argument("--cpu-threads", type=int, default=None)
    a = ap.parse_args()
    vit_dev_hint = (
        ("card" if a.tp >= TP4_THRESHOLD else "cpu") if a.qwen3vl_vit_device == "auto" else a.qwen3vl_vit_device
    )
    if a.cpu_threads is not None:
        torch.set_num_threads(max(1, min(a.cpu_threads, os.cpu_count() or 1)))
    elif a.qwen3vl_ckpt and vit_dev_hint == "cpu":
        torch.set_num_threads(max(1, min(SERVER_QWEN_CPU_THREADS, os.cpu_count() or 1)))
    else:
        torch.set_num_threads(SERVER_TORCH_CPU_THREADS)

    stop_flag = [False]

    def _on_sig(signum, _frame):
        print(f"[h6-fast] signal {signum} received; draining and closing cleanly", flush=True)
        stop_flag[0] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    os.makedirs(os.path.dirname(os.path.abspath(a.sock)), exist_ok=True)
    for p in (a.sock, a.ready):
        if os.path.exists(p):
            os.unlink(p)

    trace_bytes = a.trace_region_bytes
    if trace_bytes <= 0 and a.flux3_model_dir and not a.flux3_no_trace:
        trace_bytes = DEFAULT_FLUX3_TRACE_BYTES
    elif trace_bytes <= 0 and a.image_ckpt:
        trace_bytes = DEFAULT_IMAGE_TRACE_BYTES

    lora_obj = None
    if a.lora:
        from h18_lora_merge import TurboLoRA

        print(f"[h6-fast] loading TurboLoRA from {a.lora} (scale={a.lora_scale}) ...", flush=True)
        lora_obj = TurboLoRA(a.lora, scale=float(a.lora_scale))

    t0 = time.perf_counter()
    print(f"[h6-fast] loading 50-block H3 DiT ({a.profile}) from {a.ckpt} ...", flush=True)
    eng = H3FastStack(
        a.ckpt,
        tp=a.tp,
        blocks=a.blocks,
        profile=a.profile,
        oncard=a.oncard,
        rs_num_links=a.num_links,
        sdpa_q_chunk=a.sdpa_q_chunk,
        sdpa_k_chunk=a.sdpa_k_chunk,
        lora=lora_obj,
        trace_region_size=trace_bytes,
    )
    if a.alt_ckpt and lora_obj is None:
        alt_resolved = _resolve_switch_ckpt_path(a.alt_ckpt, a.ckpt)
        dt_alt = eng.preload_alt_ckpt(alt_resolved)
        print(f"[h6-fast] preloaded alt ckpt {os.path.basename(alt_resolved)} into host RAM in {dt_alt:.2f}s", flush=True)
    dev_lock = PriorityDeviceLock()
    vae = None
    vae_enc = None
    qwen = None
    qwen_srv = None
    qwen_th = None
    flux3 = None
    flux3_srv = None
    flux3_th = None
    img_dit = None
    img_vae = None
    img_eng = None
    img_srv = None
    img_th = None
    qwen_port = (a.qwen3vl_port or DEFAULT_QWEN3VL_PORT) if a.qwen3vl_ckpt else None
    flux3_port = (a.flux3_port or DEFAULT_FLUX3_PORT) if a.flux3_model_dir else None
    image_port = (a.image_port or DEFAULT_IMAGE_PORT) if a.image_ckpt else None
    use_ram_swap, dram_mode, image_profile = _resolve_image_coresidency(a.profile, a.image_ckpt, a.dit_ram_swap)
    vit_dev = ("card" if a.tp >= TP4_THRESHOLD else "cpu") if a.qwen3vl_vit_device == "auto" else a.qwen3vl_vit_device
    vae_shm = _VaeShmPool()
    srv = None
    sel = None
    clients: set[socket.socket] = set()
    stats_lock = threading.Lock()
    ready_info_lock = threading.Lock()
    warmup_th: threading.Thread | None = None
    server_start_mono = time.monotonic()
    steps, tot_dit_s = 0, 0.0
    v_tiles, tot_vae_s = 0, 0.0
    e_tiles, tot_enc_s = 0, 0.0
    tot_lock_wait_s = 0.0
    ckpt_swaps = 0
    seam: collections.deque[dict[str, Any]] = collections.deque(maxlen=MAX_SEAM_ENTRIES)
    load_s = 0.0
    ready_info: dict[str, Any] = {}
    last_stats_write = 0.0
    last_stats_sig: tuple[int, int, int, int, int] = (-1, -1, -1, -1, -1)

    def _qwen_stats_pair() -> tuple[int, float]:
        if qwen_srv is not None and hasattr(qwen_srv, "qwen_stats_snapshot"):
            try:
                qs = qwen_srv.qwen_stats_snapshot()
                if isinstance(qs, dict):
                    return int(qs.get("requests", 0) or 0), float(qs.get("total_s", 0.0) or 0.0)
            except Exception:
                pass
        return 0, 0.0

    def _runtime_stats_snapshot(*, dram_free: float | None = None, include_seam: bool = False) -> dict[str, Any]:
        with stats_lock:
            cur_steps = steps
            cur_dit_s = tot_dit_s
            cur_vt = v_tiles
            cur_vs = tot_vae_s
            cur_et = e_tiles
            cur_es = tot_enc_s
            cur_lw = tot_lock_wait_s
            cur_sw = ckpt_swaps
            cur_load_s = load_s
            seam_copy = list(seam) if include_seam else None
        q_reqs, q_tot_s = _qwen_stats_pair()
        mean_step = round(cur_dit_s / cur_steps, ROUND_SUMMARY_DIGITS) if cur_steps else None
        out: dict[str, Any] = {
            "ok": True,
            "engine": "h6_stack_fast_081",
            "uptime_s": round(time.monotonic() - server_start_mono, WARMUP_ROUND_DIGITS),
            "profile": eng.profile,
            "late_sigma": getattr(eng, "late_refine_sigma", 0.0),
            "late_mode": getattr(eng, "late_refine_mode", "pristine"),
            "ckpt": eng.ckpt,
            "active_lora": str(getattr(eng, "_active_lora_id", "") or ""),
            "active_lora_scale": float(getattr(eng, "_active_lora_scale", DEFAULT_LORA_SCALE)),
            "hot_swap_ckpt": eng.lora is None,
            "cached_ckpts": eng.cached_ckpts() if hasattr(eng, "cached_ckpts") else [],
            "dit_steps": cur_steps,
            "steps": cur_steps,
            "total_dit_s": round(cur_dit_s, ROUND_SUMMARY_DIGITS),
            "total_s": cur_dit_s,
            "mean_step_s": mean_step,
            "mean_s": cur_dit_s / cur_steps if cur_steps else None,
            "vae_tiles": cur_vt,
            "vae_total_s": round(cur_vs, ROUND_SUMMARY_DIGITS),
            "vae_enc_tiles": cur_et,
            "vae_enc_total_s": round(cur_es, ROUND_SUMMARY_DIGITS),
            "qwen_requests": q_reqs,
            "qwen_total_s": round(q_tot_s, ROUND_SUMMARY_DIGITS),
            "total_lock_wait_s": round(cur_lw, ROUND_SUMMARY_DIGITS),
            "ckpt_swaps": cur_sw,
            "load_s": round(cur_load_s, WARMUP_ROUND_DIGITS),
            **_precision_telemetry(eng, vae, img_dit, img_vae),
        }
        if dram_free is not None:
            out["dram_free_mib_per_card"] = round(dram_free, 1)
        if seam_copy is not None:
            out["seam"] = seam_copy
        return out

    def _maybe_flush_stats(*, force: bool = False, min_interval_s: float = STATS_SNAPSHOT_ACTIVE_INTERVAL_S) -> None:
        nonlocal last_stats_write, last_stats_sig
        now_mono = time.monotonic()
        q_reqs, _ = _qwen_stats_pair()
        cur_sig = (steps, v_tiles, e_tiles, ckpt_swaps, q_reqs)
        if cur_sig != last_stats_sig and (force or (now_mono - last_stats_write) >= min_interval_s):
            try:
                _atomic_write_json(a.stats, _runtime_stats_snapshot(include_seam=False))
                last_stats_write = now_mono
                last_stats_sig = cur_sig
            except OSError as exc:
                print(f"[h6-fast] WARN: stats snapshot write failed ({exc})", flush=True)
    try:
        if not a.no_vae:
            print(f"[h6-fast] loading 36-block DP={a.tp} Video VAE Decoder from {a.vae_ckpt} ...", flush=True)
            vae = H3FastVAEDecoder(a.vae_ckpt, tp=a.tp, mesh=eng.mesh)
            if not a.no_vae_enc:
                print(f"[h6-fast] loading DP={a.tp} Video VAE Encoder (1f+17f) from {a.vae_ckpt} ...", flush=True)
                vae_enc = H3FastVAEEncoder(a.vae_ckpt, mesh=eng.mesh, load_video_encoder=True)
        if a.qwen3vl_ckpt:
            from h3_qwen3vl_card2 import OnCardMiniMaxQwen3VL, start_http_background

            use_gqa = (a.tp >= TP4_THRESHOLD) and (not a.qwen3vl_no_fused_gqa)
            print(
                f"[h6-fast] loading TP={a.tp} Qwen3-VL-32B (vit={vit_dev}, gqa={use_gqa}) from {a.qwen3vl_ckpt} ...",
                flush=True,
            )
            qwen = OnCardMiniMaxQwen3VL(
                eng.mesh,
                ckpt_path=a.qwen3vl_ckpt,
                tokenizer_dir=a.qwen3vl_tokenizer_dir,
                vit_device=vit_dev,
                tp=a.tp,
                use_fused_add_rmsnorm=a.qwen3vl_fused_add_rmsnorm,
                use_fused_gqa_qkv_nrs=use_gqa,
            )
            qwen_srv, qwen_th = start_http_background(qwen, a.qwen3vl_host, qwen_port, dev_lock, prio=PRIO_MINIMAX)
        if a.flux3_model_dir:
            from h3_flux3_tp4 import CoResidentFlux3Engine, start_flux3_http_background

            pup_bfp4 = FLUX3_PUP_BFP4_MID_RANGE if a.flux3_bfp4_pup else None
            print(
                f"[h6-fast] loading TP={a.tp} co-resident FLUX 3 (pup={'off' if a.flux3_no_pup else a.flux3_pup_dir}) ...",
                flush=True,
            )
            flux3 = CoResidentFlux3Engine(
                eng.mesh,
                model_dir=a.flux3_model_dir,
                pup_dir=a.flux3_pup_dir,
                load_pup=bool(a.flux3_pup_dir and not a.flux3_no_pup),
                tp=a.tp,
                num_links=eng.rs_num_links,
                pup_bfp4_range=pup_bfp4,
                use_trace=not a.flux3_no_trace,
            )
            if a.flux3_warmup:
                with dev_lock.acquire(PRIO_FLUX3):
                    flux3.warmup_default_traces()
            dev_lock.add_trace_release(flux3.release_traces, skip_priority=PRIO_FLUX3)
            flux3_srv, flux3_th = start_flux3_http_background(
                flux3, a.flux3_host, flux3_port, dev_lock, prio=PRIO_FLUX3
            )
        if a.image_ckpt:
            from h3_image_engine import MiniMaxH3ImageEngine, start_image_http_background

            if qwen is None or vae_enc is None:
                raise RuntimeError("--image-ckpt requires --qwen3vl-ckpt and VAE encoder on shared MeshDevice")
            print(
                f"[h6-fast] loading TP={a.tp} co-resident MiniMax-H3-Image DiT ({dram_mode}, profile={image_profile}) from {a.image_ckpt} ...",
                flush=True,
            )
            img_dit = H3FastStack(
                a.image_ckpt,
                tp=a.tp,
                blocks=a.blocks,
                profile=image_profile,
                oncard=a.oncard,
                rs_num_links=a.num_links,
                mesh=eng.mesh,
                allow_env_hifi4=False,
            )
            print(f"[h6-fast] loading 24-block DP={a.tp} Image VAE Decoder from {a.image_vae_ckpt} ...", flush=True)
            img_vae = H3FastVAEDecoder(a.image_vae_ckpt, tp=a.tp, mesh=eng.mesh)
            def _on_before_img_dit() -> None:
                # Evict stale large (>=32k) Video SP CCL buffers & VAE enc staging before Image DiT runs
                if hasattr(eng, "evict_large_ccl_bufs"):
                    eng.evict_large_ccl_bufs()
                if vae_enc is not None and hasattr(vae_enc, "release_caches"):
                    vae_enc.release_caches()
                if use_ram_swap and not img_dit._blocks_on_device:
                    if eng._blocks_on_device:
                        eng.offload_blocks_to_host()
                    img_dit.load_blocks_from_host()

            if use_ram_swap:
                dt_off = img_dit.offload_blocks_to_host()
                print(
                    f"[h6-fast] Mode B ({f'auto {a.profile}' if a.profile in BF16_WEIGHT_PROFILES else '--dit-ram-swap'}): "
                    f"offloaded Image DiT ({image_profile}) to pinned host RAM in {dt_off:.2f}s",
                    flush=True,
                )

            prev_hook = dev_lock._on_acquire.get(PRIO_MINIMAX)

            def _minimax_hook() -> None:
                if prev_hook is not None:
                    prev_hook()
                if hasattr(img_dit, "evict_large_ccl_bufs"):
                    img_dit.evict_large_ccl_bufs()
                if vae_enc is not None and hasattr(vae_enc, "release_caches"):
                    vae_enc.release_caches()
                if use_ram_swap and not eng._blocks_on_device:
                    if img_dit._blocks_on_device:
                        img_dit.offload_blocks_to_host()
                    eng.load_blocks_from_host()

            dev_lock.set_on_acquire(PRIO_MINIMAX, _minimax_hook)

            def _img_metrics_provider() -> dict[str, Any]:
                with ready_info_lock:
                    ri = dict(ready_info)
                ckpt_s = str(ri.get("ckpt") or eng.ckpt or "")
                snap = _runtime_stats_snapshot()
                return {
                    "active_ckpt": os.path.basename(ckpt_s) if ckpt_s else None,
                    "active_profile": ri.get("profile") or eng.profile,
                    "warmed_shapes": list(ri.get("warmed_shapes") or ()),
                    "dram_free_mib_per_card": ri.get("dram_free_mib_per_card"),
                    "fabric_pkt_bytes": ri.get("fabric_pkt_bytes"),
                    "alt_ckpt_materialized": bool(ri.get("alt_ckpt_materialized", False)),
                    "alt_ckpt_materialize_s": ri.get("alt_ckpt_materialize_s"),
                    "warmup_elapsed_s": ri.get("warmup_elapsed_s"),
                    "uptime_s": snap["uptime_s"],
                    "dit_steps": snap["dit_steps"],
                    "mean_step_s": snap["mean_step_s"],
                    "vae_tiles": snap["vae_tiles"],
                    "total_lock_wait_s": snap["total_lock_wait_s"],
                    "ckpt_swaps": snap["ckpt_swaps"],
                    "pristine_hifi4": snap["pristine_hifi4"],
                    "image_profile": snap["image_profile"],
                    "video_vae_hi_prec": snap["video_vae_hi_prec"],
                    "image_vae_hi_prec": snap["image_vae_hi_prec"],
                    "image_vae_bf16_act": snap["image_vae_bf16_act"],
                    "image_vae_hifi4": snap["image_vae_hifi4"],
                }

            img_eng = MiniMaxH3ImageEngine(
                img_dit, img_vae, vae_enc, qwen, on_before_dit=_on_before_img_dit
            )
            img_srv, img_th = start_image_http_background(
                img_eng,
                a.image_host,
                image_port,
                dev_lock,
                prio=PRIO_IMAGE,
                dram_mode=dram_mode,
                metrics_provider=_img_metrics_provider,
            )

        if vae is not None and hasattr(vae, "release_traces"):
            dev_lock.set_vae_trace_release(vae.release_traces)
        if img_vae is not None and hasattr(img_vae, "release_traces"):
            dev_lock.add_trace_release(img_vae.release_traces, skip_priority=PRIO_IMAGE)
        if img_dit is not None and hasattr(img_dit, "release_traces"):
            dev_lock.add_trace_release(img_dit.release_traces, skip_priority=PRIO_IMAGE)
        if qwen is not None and hasattr(qwen, "release_traces"):
            dev_lock.set_qwen_trace_release(qwen.release_traces)
        load_s = time.perf_counter() - t0
        with dev_lock.acquire(PRIO_MINIMAX, run_hooks=False):
            dram_free_mib = eng.dram_free_mib()
        prec_tel = _precision_telemetry(eng, vae, img_dit, img_vae)
        dp_tag = f"DP={a.tp}"
        img_vae_tag = (
            f"hi={prec_tel['image_vae_hi_prec']},bf16={prec_tel['image_vae_bf16_act']},hifi4={prec_tel['image_vae_hifi4']}"
            if img_vae
            else "off"
        )
        print(
            f"[h6-fast] READY in {load_s:.1f}s | tp={a.tp} | profile={eng.profile} | "
            f"pristine_hifi4={prec_tel['pristine_hifi4']} | "
            f"vae_dec={dp_tag if vae else 'off'} | vae_enc={f'{dp_tag}(1f+17f)' if vae_enc else 'off'} | "
            f"qwen3vl={f':{qwen_port}({vit_dev})' if qwen else 'off'} | "
            f"flux3={f':{flux3_port}' if flux3 else 'off'} | "
            f"h3_image={f':{image_port}({dram_mode},{image_profile},vae:{img_vae_tag})' if img_eng else 'off'} | "
            f"DRAM free/card={dram_free_mib:.0f} MiB",
            flush=True,
        )

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(a.sock)
        os.chmod(a.sock, SOCKET_PERMS)
        srv.listen(SOCKET_BACKLOG)
        srv.settimeout(SOCKET_TIMEOUT_S)

        with ready_info_lock:
            ready_info.update({
                "engine": "h6_stack_fast_081",
                "load_s": round(load_s, 2),
                "tp": a.tp,
                "blocks": a.blocks,
                "profile": eng.profile,
                "ckpt": eng.ckpt,
                "hot_swap_ckpt": lora_obj is None,
                "alt_ckpt_materialized": False,
                "fabric_pkt_bytes": getattr(eng, "fabric_pkt_bytes", None),
                "lora": a.lora,
                "active_lora": "",
                "active_lora_scale": float(DEFAULT_LORA_SCALE),
                "vae": f"dp{a.tp}_bf16" if vae else None,
                "image_vae": f"dp{a.tp}_24l" if img_vae else None,
                "vae_enc": f"dp{a.tp}_bf16_1f_17f" if vae_enc else None,
                "qwen3vl_port": qwen_port,
                "qwen3vl_vit_device": vit_dev if qwen else None,
                "flux3_port": flux3_port,
                "image_port": image_port,
                "dram_mode": dram_mode if img_eng else None,
                "dram_free_mib_per_card": round(dram_free_mib, 1),
                "wire": eng.wire,
                "frame": "raw",
                "oncard": eng.oc_level,
                "token_refiner": bool(eng.tr_w),
                **prec_tel,
            })
            _atomic_write_json(a.ready, dict(ready_info))
        print(f"[h6-fast] listening on {a.sock}", flush=True)
        if a.warmup_h3_shapes or a.warmup_extended or (a.alt_ckpt and lora_obj is None):
            warmup_th = threading.Thread(
                target=_run_h3_background_warmup,
                args=(eng, img_eng, dev_lock, stop_flag, a.ready, ready_info),
                kwargs={
                    "ready_info_lock": ready_info_lock,
                    "run_shape_warmup": bool(a.warmup_h3_shapes or a.warmup_extended),
                    "materialize_alt": bool(a.alt_ckpt and lora_obj is None),
                    "warmup_extended": bool(a.warmup_extended),
                },
                name="h6-bg-warmup",
                daemon=True,
            )
            warmup_th.start()

        stem = os.path.splitext(a.sock)[0]
        stop_file = stem + ".stop"
        profile_file = stem + ".profile"
        profile_out = stem + "_profile.json"
        for f in (stop_file, profile_file, profile_out):
            if os.path.exists(f):
                os.unlink(f)

        hb_t0 = [time.monotonic()]
        hb_seen = [False]

        def _heartbeat_dead() -> bool:
            if not a.heartbeat:
                return False
            now_mono = time.monotonic()
            try:
                age = time.time() - os.stat(a.heartbeat).st_mtime
            except OSError:
                if hb_seen[0]:
                    return (now_mono - hb_t0[0]) > a.heartbeat_timeout
                return (now_mono - hb_t0[0]) > a.heartbeat_grace
            hb_seen[0] = True
            hb_t0[0] = now_mono
            return age > a.heartbeat_timeout

        def _poll_control() -> bool:
            if stop_flag[0]:
                return True
            if os.path.exists(stop_file):
                try:
                    os.unlink(stop_file)
                except FileNotFoundError:
                    pass
                print("[h6-fast] stop file seen; releasing", flush=True)
                return True
            if _heartbeat_dead():
                print("[h6-fast] heartbeat stale; releasing", flush=True)
                return True
            if os.path.exists(profile_file):
                want = ""
                try:
                    with open(profile_file, encoding="utf-8") as pf:
                        want = (pf.read() or "").strip()
                    os.unlink(profile_file)
                except FileNotFoundError:
                    want = ""
                if want:
                    prev = eng.profile
                    try:
                        with dev_lock.acquire(PRIO_MINIMAX):
                            eng.set_profile(want)
                        with ready_info_lock:
                            ready_info["profile"] = eng.profile
                            ready_info["pristine_hifi4"] = _precision_telemetry(eng, vae, img_dit, img_vae)["pristine_hifi4"]
                            ready_info["late_sigma"] = getattr(eng, "late_refine_sigma", 0.0)
                            ready_info["late_mode"] = getattr(eng, "late_refine_mode", "pristine")
                            ready_snap = dict(ready_info)
                        _atomic_write_json(a.ready, ready_snap, preserve_mtime=True)
                        ack = {
                            "ok": True,
                            "previous": prev,
                            "applied": eng.profile,
                            "late_sigma": getattr(eng, "late_refine_sigma", 0.0),
                            "late_mode": getattr(eng, "late_refine_mode", "pristine"),
                        }
                    except ValueError as exc:
                        ack = {"ok": False, "previous": prev, "applied": eng.profile, "error": str(exc)}
                    _atomic_write_json(profile_out, ack)
                    print(f"[h6-fast] profile switch: {json.dumps(ack)}", flush=True)
            return False

        sel = selectors.DefaultSelector()
        sel.register(srv, selectors.EVENT_READ, data="accept")

        def _drop_client(c: socket.socket) -> None:
            clients.discard(c)
            if sel is not None:
                try:
                    sel.unregister(c)
                except (KeyError, ValueError):
                    pass
            try:
                c.close()
            except OSError:
                pass
            print("[h6-fast] client disconnected; ready for next", flush=True)

        def _locked_dram_free() -> float:
            with dev_lock.acquire(PRIO_MINIMAX, run_hooks=False):
                return eng.dram_free_mib()

        while not _poll_control():
            events = sel.select(timeout=SOCKET_TIMEOUT_S)
            if not events:
                _maybe_flush_stats(force=False, min_interval_s=STATS_SNAPSHOT_ACTIVE_INTERVAL_S)
                continue
            for key, _mask in events:
                if key.data == "accept":
                    try:
                        conn, _ = srv.accept()
                    except OSError:
                        continue
                    conn.settimeout(SOCKET_TIMEOUT_S)
                    clients.add(conn)
                    sel.register(conn, selectors.EVENT_READ, data="client")
                    continue

                conn = key.fileobj
                assert isinstance(conn, socket.socket)
                try:
                    h, blob, t_wait, t_wire = _recv(conn)
                except socket.timeout:
                    continue
                except (ConnectionError, EOFError, OSError):
                    _drop_client(conn)
                    continue
                except Exception as exc:
                    print(f"[h6-fast] malformed client frame ({exc}); dropping client", flush=True)
                    _drop_client(conn)
                    continue

                op = h.get("op")
                try:
                    if op == "ctx":
                        if h.get("raw") is not None:
                            d_raw = _raw_views(h["raw"], blob) if h["raw"] else {}
                            rope_t = d_raw.get("rope")
                            segs_in = [tuple(s) for s in h["segs"]]
                            n_rows_in = int(h["n_rows"])
                            s_in = int(h["S"])
                            rope_hash_in = str(h.get("rope_hash") or "")
                        else:
                            d = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
                            rope_t = d["rope"]
                            segs_in = [tuple(s) for s in d["segs"]]
                            n_rows_in = int(d["n_rows"])
                            s_in = int(d["S"])
                            rope_hash_in = str(h.get("rope_hash") or d.get("rope_hash") or "")
                        try:
                            with dev_lock.acquire(PRIO_MINIMAX):
                                if qwen is not None and s_in >= HEAVY_VIDEO_QWEN_KV_EVICT_S and hasattr(qwen, "release_traces"):
                                    qwen.release_traces(drop_large_kv=True, max_retain_len=HEAVY_VIDEO_QWEN_KV_RETAIN_MAX)
                                if vae_enc is not None and s_in >= HEAVY_VIDEO_QWEN_KV_EVICT_S and hasattr(vae_enc, "release_caches"):
                                    vae_enc.release_caches()
                                eng.set_context(rope_t, segs_in, n_rows_in, s_in, rope_hash=rope_hash_in)
                        except ValueError as exc:
                            _send(conn, {"ok": False, "error": str(exc)})
                            continue
                        rp = eng.sparse_plan
                        rp_str = (
                            f"n_k={rp['n_k']} n_q={rp['q_num_chunks']} K={rp['k_early']}/{rp['k_mid']}"
                            if rp else "none"
                        )
                        print(
                            f"[h6-fast] ctx: S={eng.S} (tile={eng.S_tile}, pad={eng.S_pad}) "
                            f"n_rows={eng.n_rows} tilerow={eng.use_tilerow} sdpa={eng.sdpa_chunks} sparse=({rp_str})",
                            flush=True,
                        )
                        _send(
                            conn,
                            {
                                "ok": True,
                                "wire": eng.wire,
                                "frame": "raw",
                                "ctx_raw": True,
                                "oncard": eng.oc_level,
                                "ctx_lru": CTX_CACHE_MAX,
                                "txt_key": True,
                                "vae_batch": bool(vae),
                                "vae_batch_z": bool(vae),
                                "vae_encode_batch": bool(vae_enc),
                                "token_refiner": bool(eng.tr_w),
                            },
                        )
                    elif op == "octx":
                        if h.get("info") is not None:
                            d = h["info"]
                        else:
                            d = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
                        try:
                            s_exp = int(h["S"]) if "S" in h else eng.S
                            with dev_lock.acquire(PRIO_MINIMAX):
                                eng.set_oncard(d, s_exp)
                            rp = eng.sparse_plan
                            rp_str = (
                                f"imgs={rp['n_img_segs']} vids={rp['n_vid_segs']} quota={rp['img_quota']} K={rp['k_early']}/{rp['k_mid']}"
                                if rp else "none"
                            )
                            print(
                                f"[h6-fast] octx: kinds={len(eng.oc_kinds or [])} "
                                f"vseg={eng.oc_vseg} aseg={eng.oc_aseg} (oncard={eng.oc_level}, {rp_str})",
                                flush=True,
                            )
                            _send(conn, {"ok": True, "oncard": eng.oc_level})
                        except ValueError as exc:
                            _send(conn, {"ok": False, "error": str(exc)})
                    elif op == "run":
                        t2 = time.perf_counter()
                        raw = h.get("raw") is not None
                        io_mode = h.get("io")
                        sigma_raw = h.get("sigma_v")
                        sigma_v = float(sigma_raw) if sigma_raw is not None else None
                        txt_key = h.get("txt_key")
                        d = _raw_views(h["raw"], blob) if raw else torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
                        t_deser = time.perf_counter() - t2
                        t1 = time.perf_counter()
                        t_acq = t1
                        try:
                            with dev_lock.acquire(PRIO_MINIMAX):
                                t_acq = time.perf_counter()
                                out_dict = (
                                    eng.run_io(d, io_mode, sigma_v=sigma_v, txt_key=txt_key)
                                    if io_mode
                                    else {"x": eng.run(d["x"], d["t_emb"], sigma_v=sigma_v)}
                                )
                        except ValueError as exc:
                            _send(conn, {"ok": False, "error": str(exc)})
                            continue
                        lock_wait_s = max(0.0, t_acq - t1)
                        dt = max(0.0, time.perf_counter() - t_acq)
                        with stats_lock:
                            steps += 1
                            tot_dit_s += dt
                            tot_lock_wait_s += lock_wait_s
                        t3 = time.perf_counter()
                        if raw:
                            n_out = _send_raw(conn, {"ok": True, "s": dt, "lock_wait_s": lock_wait_s}, out_dict)
                        else:
                            ob = _blob_of(out_dict)
                            _send(conn, {"ok": True, "s": dt, "lock_wait_s": lock_wait_s}, ob)
                            n_out = len(ob)
                        t_send = time.perf_counter() - t3
                        if getattr(eng, "last_step_magcache_skip", False):
                            mode_tag = f"{eng.profile}/magcache"
                        elif getattr(eng, "last_step_dense_early", False):
                            mode_tag = f"{eng.profile}/dense"
                        else:
                            mode_tag = eng.profile
                        sig_tag = f" σ={sigma_v:.3f}" if sigma_v is not None else ""
                        with stats_lock:
                            seam.append({
                                "step": steps, "profile": mode_tag, "io": io_mode or "host",
                                "sigma_v": round(sigma_v, ROUND_SEAM_DIGITS) if sigma_v is not None else None,
                                "eng_s": round(dt, ROUND_SEAM_DIGITS),
                                "lock_wait_s": round(lock_wait_s, ROUND_SEAM_DIGITS),
                                "wait_s": round(t_wait, ROUND_SEAM_DIGITS), "wire_in_s": round(t_wire, ROUND_SEAM_DIGITS),
                                "deser_s": round(t_deser, ROUND_SEAM_DIGITS), "wire_out_s": round(t_send, ROUND_SEAM_DIGITS),
                                "S": eng.S,
                            })
                        print(
                            f"[h6-fast] step {steps} ({mode_tag}{sig_tag}, io={io_mode or 'host'}): 50 blocks in {dt:.2f}s "
                            f"(mean {tot_dit_s / steps:.2f}s) | wire {t_wire:.2f}/{t_send:.2f}s | "
                            f"{len(blob) / GIB_DIV:.3f} GiB in {n_out / GIB_DIV:.3f} GiB out",
                            flush=True,
                        )
                        _maybe_flush_stats(force=False)
                    elif op == "vae":
                        if vae is None:
                            _send(conn, {"ok": False, "error": "server started with --no-vae"})
                            continue
                        raw_v1 = h.get("raw") is not None
                        d = _raw_views(h["raw"], blob) if raw_v1 else torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
                        t1 = time.perf_counter()
                        with dev_lock.acquire(PRIO_MINIMAX, release_traces_only=True):
                            t_acq = time.perf_counter()
                            out = vae.run(d["x"], d["rope"])
                        lock_wait_s = max(0.0, t_acq - t1)
                        dt = max(0.0, time.perf_counter() - t_acq)
                        with stats_lock:
                            v_tiles += 1
                            tot_vae_s += dt
                            tot_lock_wait_s += lock_wait_s
                        print(f"[h6-fast] vae tile {v_tiles}: S={d['x'].shape[0]} in {dt*1000:.1f} ms", flush=True)
                        if raw_v1:
                            _send_raw(conn, {"ok": True, "s": dt, "lock_wait_s": lock_wait_s}, {"x": out})
                        else:
                            _send(conn, {"ok": True, "s": dt, "lock_wait_s": lock_wait_s}, _blob_of({"x": out}))
                        _maybe_flush_stats(force=False)
                    elif op == "vae_batch":
                        if vae is None:
                            _send(conn, {"ok": False, "error": "server started with --no-vae"})
                            continue
                        raw_v = h.get("raw") is not None
                        if raw_v:
                            d_raw = _raw_views(h["raw"], blob)
                            n_t = int(h["n"])
                            shared_r = d_raw.get("r_shared")
                            tiles = [
                                (d_raw[f"x{i}"], shared_r if shared_r is not None else d_raw[f"r{i}"])
                                for i in range(n_t)
                            ]
                        else:
                            d = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
                            tiles = list(zip(d["xs"], d["ropes"]))
                        t1 = time.perf_counter()
                        with dev_lock.acquire(PRIO_MINIMAX, keep_vae_trace=True, release_traces_only=True):
                            t_acq = time.perf_counter()
                            outs = vae.run_batch(tiles)
                        lock_wait_s = max(0.0, t_acq - t1)
                        dt = max(0.0, time.perf_counter() - t_acq)
                        with stats_lock:
                            v_tiles += len(tiles)
                            tot_vae_s += dt
                            tot_lock_wait_s += lock_wait_s
                        print(
                            f"[h6-fast] vae_batch ({len(tiles)} tiles DP={a.tp}, raw={raw_v}): {dt:.2f}s "
                            f"({dt*1000/max(1, len(tiles)):.1f} ms/tile eff!)",
                            flush=True,
                        )
                        if raw_v:
                            _send_raw(conn, {"ok": True, "s": dt, "lock_wait_s": lock_wait_s, "n": len(outs)}, {f"o{i}": o for i, o in enumerate(outs)})
                        else:
                            _send(conn, {"ok": True, "s": dt, "lock_wait_s": lock_wait_s}, _blob_of({"xs": outs}))
                    elif op == "vae_batch_z":
                        if vae is None:
                            _send(conn, {"ok": False, "error": "server started with --no-vae"})
                            continue
                        if h.get("raw") is None:
                            raise ValueError("vae_batch_z requires raw framing")
                        d_raw = _raw_views(h["raw"], blob)
                        z_packed = d_raw["z_packed"]
                        r_shared = d_raw["r_shared"]
                        n_t = int(z_packed.shape[0])
                        n_p = int(z_packed.shape[1])
                        shm_req = bool(h.get("shm"))
                        shm_acq = None
                        if shm_req:
                            try:
                                shm_acq = vae_shm.acquire((n_t, n_p, vae.out_dim))
                            except OSError as exc:
                                print(
                                    f"[h6-fast] WARN: VAE SHM acquire failed ({exc}); falling back to raw socket",
                                    flush=True,
                                )
                                shm_acq = None
                        t1 = time.perf_counter()
                        out_packed = None
                        try:
                            with dev_lock.acquire(PRIO_MINIMAX, keep_vae_trace=True, release_traces_only=True):
                                t_acq = time.perf_counter()
                                out_packed = vae.run_batch_z(
                                    z_packed, r_shared, out_packed=shm_acq[1] if shm_acq is not None else None
                                )
                        except BaseException:
                            out_packed = None
                            if shm_acq is not None:
                                shm_name = shm_acq[0]
                                shm_acq = None
                                vae_shm.release_writer(shm_name, unlink=True)
                            raise
                        lock_wait_s = max(0.0, t_acq - t1)
                        dt = max(0.0, time.perf_counter() - t_acq)
                        with stats_lock:
                            v_tiles += n_t
                            tot_vae_s += dt
                            tot_lock_wait_s += lock_wait_s
                        print(
                            f"[h6-fast] vae_batch_z ({n_t} tiles DP={a.tp} packed{' shm' if shm_acq else ''}): {dt:.2f}s "
                            f"({dt*1000/max(1, n_t):.1f} ms/tile eff!)",
                            flush=True,
                        )
                        if shm_acq is not None:
                            shm_name = shm_acq[0]
                            out_shape = list(out_packed.shape)
                            out_nbytes = out_packed.numel() * out_packed.element_size()
                            # Release tensor view + writer mmap/fd immediately before notifying client.
                            del out_packed, shm_acq
                            vae_shm.release_writer(shm_name, unlink=False)
                            try:
                                _send(
                                    conn,
                                    {
                                        "ok": True,
                                        "s": dt,
                                        "lock_wait_s": lock_wait_s,
                                        "n": n_t,
                                        "shm": {
                                            "name": shm_name,
                                            "shape": out_shape,
                                            "dtype": "bfloat16",
                                            "nbytes": out_nbytes,
                                            "oneshot": True,
                                        },
                                    },
                                )
                            except BaseException:
                                vae_shm.release_writer(shm_name, unlink=True)
                                raise
                        else:
                            _send_raw(conn, {"ok": True, "s": dt, "lock_wait_s": lock_wait_s, "n": n_t}, {"o_packed": out_packed})
                            del out_packed, shm_acq
                        _maybe_flush_stats(force=True)
                    elif op == "vae_encode_batch":
                        if vae_enc is None:
                            _send(conn, {"ok": False, "error": "server started without VAE encoder"})
                            continue
                        raw_e = h.get("raw") is not None
                        packed_e = False
                        if raw_e:
                            d_raw = _raw_views(h["raw"], blob)
                            if "t_packed" in d_raw:
                                packed_e = True
                                tiles = d_raw["t_packed"]
                                n_t = int(tiles.shape[0])
                                t_fr = int(tiles.shape[2]) if n_t else 0
                            else:
                                n_t = int(h["n"])
                                tiles = [d_raw[f"t{i}"] for i in range(n_t)]
                                t_fr = int(tiles[0].shape[2]) if tiles else 0
                        else:
                            d = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
                            tiles = d["tiles"]
                            n_t = len(tiles)
                            t_fr = int(tiles[0].shape[2]) if tiles else 0
                        t1 = time.perf_counter()
                        with dev_lock.acquire(PRIO_MINIMAX, release_traces_only=True):
                            t_acq = time.perf_counter()
                            moments = vae_enc.encode_tiles_batch(tiles)
                        lock_wait_s = max(0.0, t_acq - t1)
                        dt = max(0.0, time.perf_counter() - t_acq)
                        with stats_lock:
                            e_tiles += n_t
                            tot_enc_s += dt
                            tot_lock_wait_s += lock_wait_s
                        print(
                            f"[h6-fast] vae_encode_batch ({n_t}x{t_fr}f DP={a.tp}, raw={raw_e}, packed={packed_e}): {dt:.2f}s "
                            f"({dt*1000/max(1, n_t):.1f} ms/tile eff!)",
                            flush=True,
                        )
                        if packed_e:
                            m_packed = torch.cat(moments, dim=0).contiguous() if moments else torch.empty(VAE_MOMENTS_EMPTY_SHAPE)
                            _send_raw(conn, {"ok": True, "s": dt, "lock_wait_s": lock_wait_s, "n": len(moments)}, {"m_packed": m_packed})
                        elif raw_e:
                            _send_raw(
                                conn,
                                {"ok": True, "s": dt, "lock_wait_s": lock_wait_s, "n": len(moments)},
                                {f"m{i}": m for i, m in enumerate(moments)},
                            )
                        else:
                            _send(conn, {"ok": True, "s": dt, "lock_wait_s": lock_wait_s}, _blob_of({"moments": moments}))
                        _maybe_flush_stats(force=False)
                    elif op == "refine_text":
                        if not eng.tr_w:
                            _send(conn, {"ok": False, "error": "card token_refiner not loaded"})
                            continue
                        raw_tr = h.get("raw") is not None
                        d = _raw_views(h["raw"], blob) if raw_tr else torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
                        x_in = d["x"]
                        t1 = time.perf_counter()
                        with dev_lock.acquire(PRIO_MINIMAX):
                            t_acq = time.perf_counter()
                            out = eng.refine_text(x_in)
                        lock_wait_s = max(0.0, t_acq - t1)
                        dt = max(0.0, time.perf_counter() - t_acq)
                        with stats_lock:
                            tot_lock_wait_s += lock_wait_s
                        print(f"[h6-fast] refine_text (L={int(x_in.shape[-2])}): {dt*1000:.1f} ms", flush=True)
                        if raw_tr:
                            _send_raw(conn, {"ok": True, "s": dt, "lock_wait_s": lock_wait_s}, {"x": out})
                        else:
                            _send(conn, {"ok": True, "s": dt, "lock_wait_s": lock_wait_s}, _blob_of({"x": out}))
                    elif op == "set_profile":
                        want = str(h.get("profile", "")).strip()
                        prev = eng.profile
                        try:
                            late_sigma = float(h.get("late_sigma", 0.0))
                            late_mode = str(h.get("late_mode", "pristine")).strip() or "pristine"
                            with dev_lock.acquire(PRIO_MINIMAX):
                                eng.set_profile(want, late_sigma=late_sigma, late_mode=late_mode)
                            with ready_info_lock:
                                ready_info["profile"] = eng.profile
                                ready_info["pristine_hifi4"] = _precision_telemetry(eng, vae, img_dit, img_vae)["pristine_hifi4"]
                                ready_info["late_sigma"] = eng.late_refine_sigma
                                ready_info["late_mode"] = eng.late_refine_mode
                                _atomic_write_json(a.ready, dict(ready_info), preserve_mtime=True)
                            ack = {
                                "ok": True,
                                "previous": prev,
                                "applied": eng.profile,
                                "late_sigma": eng.late_refine_sigma,
                                "late_mode": eng.late_refine_mode,
                            }
                        except (ValueError, TypeError) as exc:
                            ack = {"ok": False, "previous": prev, "applied": eng.profile, "error": str(exc)}
                        print(f"[h6-fast] profile switch (rpc): {json.dumps(ack)}", flush=True)
                        _send(conn, ack)
                    elif op == "switch_ckpt":
                        want_target = str(h.get("target") or h.get("mode") or h.get("ckpt") or "").strip()
                        prev_ckpt = eng.ckpt
                        try:
                            target_path = _resolve_switch_ckpt_path(want_target, a.ckpt)
                            with dev_lock.acquire(PRIO_MINIMAX):
                                ack = eng.switch_ckpt(target_path)
                                dram_after_swap = round(eng.dram_free_mib(), 1)
                            if ack.get("ok") and eng.ckpt != prev_ckpt:
                                with stats_lock:
                                    ckpt_swaps += 1
                            with ready_info_lock:
                                ready_info["ckpt"] = eng.ckpt
                                ready_info["active_lora"] = str(getattr(eng, "_active_lora_id", "") or "")
                                ready_info["active_lora_scale"] = float(getattr(eng, "_active_lora_scale", DEFAULT_LORA_SCALE))
                                ready_info["dram_free_mib_per_card"] = dram_after_swap
                                _atomic_write_json(a.ready, dict(ready_info), preserve_mtime=True)
                        except (ValueError, RuntimeError, FileNotFoundError) as exc:
                            ack = {"ok": False, "previous": prev_ckpt, "ckpt": eng.ckpt, "error": str(exc)}
                        print(f"[h6-fast] ckpt hot-swap (rpc): {json.dumps(ack)}", flush=True)
                        _send(conn, ack)
                    elif op == "list_loras":
                        allowed_dirs = parse_lora_dirs()
                        _send(conn, {
                            "ok": True,
                            "loras": discover_allowed_loras(allowed_dirs),
                            "active_lora": str(getattr(eng, "_active_lora_id", "") or ""),
                            "active_lora_scale": float(getattr(eng, "_active_lora_scale", DEFAULT_LORA_SCALE)),
                            "runtime_swap_enabled": eng.lora is None,
                        })
                    elif op == "set_lora":
                        prev_lid = str(getattr(eng, "_active_lora_id", "") or "")
                        logical_id = ""
                        real_lora_path = ""
                        allowed_dirs = parse_lora_dirs()
                        premerged_cpu = None
                        prebuilt_bundle = None
                        try:
                            if eng.lora is not None:
                                raise ValueError("Cannot runtime-swap LoRA while static CLI --lora is active")
                            scale_f = _validate_lora_scale(h.get("scale", DEFAULT_LORA_SCALE))
                            logical_id, real_lora_path = resolve_allowed_lora_path(h.get("lora"), allowed_dirs)
                            pre_sig = None
                            if real_lora_path and scale_f != 0.0:
                                real_lora_path, st_lora = revalidate_allowed_lora_path(
                                    logical_id, allowed_dirs, expected_real_path=real_lora_path
                                )
                                # Snapshot ckpt/lofi/LRU hit & donor under brief dev_lock (no unsynchronized OrderedDict read!)
                                with dev_lock.acquire(PRIO_MINIMAX):
                                    cur_ckpt_snap = os.path.realpath(eng.ckpt)
                                    cur_lofi_snap = bool(getattr(eng, "_out_lofi_loaded", False))
                                    cand_key = (
                                        cur_ckpt_snap,
                                        real_lora_path,
                                        int(st_lora.st_size),
                                        int(st_lora.st_mtime_ns),
                                        round(scale_f, LORA_SCALE_ROUND_DIGITS),
                                    )
                                    lora_lru = getattr(eng, "_lora_host_bundles", None)
                                    cache_hit = isinstance(lora_lru, dict) and cand_key in lora_lru
                                    donor_snap = None
                                    if not cache_hit:
                                        bundles_d = getattr(eng, "_ckpt_host_bundles", None)
                                        if isinstance(bundles_d, dict) and cur_ckpt_snap in bundles_d and eng._bundle_covers_live_keys(bundles_d[cur_ckpt_snap]):
                                            donor_snap = bundles_d[cur_ckpt_snap]
                                        elif not getattr(eng, "_active_lora_path", ""):
                                            bundles_d = bundles_d if isinstance(bundles_d, dict) else {}
                                            eng._ckpt_host_bundles = bundles_d
                                            bundles_d[cur_ckpt_snap] = eng._snapshot_active_bundle()
                                            donor_snap = bundles_d[cur_ckpt_snap]
                                if not cache_hit and donor_snap is not None:
                                    # Stream 4-block CPU merges OUTSIDE dev_lock (<3.0 GiB peak vs 36 GiB!) + brief chunk conversions
                                    from h6_stack_fast import LORA_MERGE_CHUNK_BLOCKS, _trim_host_ram, prepare_lora_cpu_weights

                                    pre_sig = (cur_ckpt_snap, cur_lofi_snap, int(st_lora.st_size), int(st_lora.st_mtime_ns))
                                    w_host_acc: list[dict] = []
                                    tr_host_acc: dict = {}
                                    chunk_ok = True
                                    for b0 in range(0, eng.nblocks, LORA_MERGE_CHUNK_BLOCKS):
                                        b1 = min(eng.nblocks, b0 + LORA_MERGE_CHUNK_BLOCKS)
                                        premerged_cpu = prepare_lora_cpu_weights(
                                            cur_ckpt_snap,
                                            real_lora_path,
                                            scale_f,
                                            nblocks=eng.nblocks,
                                            tp=eng.tp,
                                            hc=eng.hc,
                                            hd_c=eng.hd_c,
                                            ffn_c=eng.ffn_c,
                                            use_halfsplit_rope=bool(getattr(eng, "use_halfsplit_rope", False)),
                                            include_lofi=cur_lofi_snap,
                                            lofi_range=(int(getattr(eng, "lofi_sdpa_start", 0)), int(getattr(eng, "lofi_sdpa_end", -1))),
                                            want_tr=bool(eng.tr_w),
                                            block_start=b0,
                                            block_end=b1,
                                        )
                                        with dev_lock.acquire(PRIO_MINIMAX):
                                            if (os.path.realpath(eng.ckpt), bool(getattr(eng, "_out_lofi_loaded", False))) != (cur_ckpt_snap, cur_lofi_snap):
                                                chunk_ok = False
                                            else:
                                                tr_res = eng.convert_lora_cpu_chunk(
                                                    premerged_cpu, donor_snap, w_host_acc, include_lofi=cur_lofi_snap
                                                )
                                                if tr_res is not None:
                                                    tr_host_acc = tr_res
                                        premerged_cpu = None
                                        if not chunk_ok:
                                            break
                                    if chunk_ok and len(w_host_acc) == eng.nblocks:
                                        prebuilt_bundle = dict(donor_snap)
                                        prebuilt_bundle["W"] = w_host_acc
                                        prebuilt_bundle["tr_w"] = tr_host_acc
                                        prebuilt_bundle["_materialized"] = True
                                    w_host_acc = []
                                    _trim_host_ram()
                            with dev_lock.acquire(PRIO_MINIMAX):
                                if real_lora_path:
                                    # Re-verify containment & non-symlink regular file under dev_lock (closes TOCTOU)
                                    real_lora_path, st_now = revalidate_allowed_lora_path(
                                        logical_id, allowed_dirs, expected_real_path=real_lora_path
                                    )
                                    if prebuilt_bundle is not None:
                                        now_sig = (
                                            os.path.realpath(eng.ckpt),
                                            bool(getattr(eng, "_out_lofi_loaded", False)),
                                            int(st_now.st_size),
                                            int(st_now.st_mtime_ns),
                                        )
                                        if now_sig != pre_sig:
                                            prebuilt_bundle = None
                                ack = eng.set_lora(
                                    real_lora_path,
                                    scale_f,
                                    lora_id=logical_id,
                                    premerged_cpu=premerged_cpu,
                                    prebuilt_bundle=prebuilt_bundle,
                                )
                                premerged_cpu = None
                                prebuilt_bundle = None
                                dram_after_lora = round(eng.dram_free_mib(), 1)
                            with ready_info_lock:
                                ready_info["active_lora"] = str(getattr(eng, "_active_lora_id", "") or "")
                                ready_info["active_lora_scale"] = float(getattr(eng, "_active_lora_scale", DEFAULT_LORA_SCALE))
                                ready_info["dram_free_mib_per_card"] = dram_after_lora
                                _atomic_write_json(a.ready, dict(ready_info), preserve_mtime=True)
                        except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
                            ack = {
                                "ok": False,
                                "previous": prev_lid,
                                "active_lora": str(getattr(eng, "_active_lora_id", "") or ""),
                                "error": _sanitize_lora_rpc_error(
                                    exc,
                                    logical_id=logical_id,
                                    real_lora_path=real_lora_path,
                                    ckpt_path=os.path.realpath(eng.ckpt),
                                    allowed_dirs=allowed_dirs,
                                ),
                            }
                        finally:
                            premerged_cpu = None
                            prebuilt_bundle = None
                        print(f"[h6-fast] lora hot-swap (rpc): {json.dumps(ack)}", flush=True)
                        _send(conn, ack)
                    elif op in ("stat", "stats"):
                        _send(conn, _runtime_stats_snapshot(dram_free=_locked_dram_free()))
                    elif op == "stop":
                        _send(conn, {"ok": True})
                        stop_flag[0] = True
                        break
                    else:
                        _send(conn, {"ok": False, "error": f"unknown op {op!r}"})
                except (ConnectionError, EOFError, OSError):
                    _drop_client(conn)
                except Exception as exc:
                    import traceback
                    print(f"[h6-fast] request error (op={op!r}): {exc}\n{traceback.format_exc()}", flush=True)
                    try:
                        _send(conn, {"ok": False, "error": str(exc)})
                    except OSError:
                        _drop_client(conn)
                finally:
                    # Drop heavy request/response tensors before returning to idle select().
                    blob = b""
                    d = d_raw = tiles = moments = outs = out_dict = m_packed = out_packed = None
                    rope_t = shared_r = z_packed = r_shared = x_in = out = None
                    premerged_cpu = prebuilt_bundle = None
    finally:
        stop_flag[0] = True
        for c in list(clients):
            clients.discard(c)
            if sel is not None:
                try:
                    sel.unregister(c)
                except (KeyError, ValueError):
                    pass
            try:
                c.close()
            except OSError:
                pass
        if sel is not None:
            try:
                sel.close()
            except Exception:
                pass
        try:
            summary = _runtime_stats_snapshot(include_seam=True)
            _atomic_write_json(a.stats, summary)
            print(f"[h6-fast] shutdown summary: {json.dumps(summary)}", flush=True)
        except Exception as exc:
            print(f"[h6-fast] WARN: shutdown stats write failed ({exc})", flush=True)
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        try:
            vae_shm.close()
        except Exception as exc:
            print(f"[h6-fast] WARN: vae_shm close failed ({exc})", flush=True)
        for p in (a.sock, a.ready):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass
        for label, http_srv, http_th in (
            ("image", img_srv, img_th),
            ("flux3", flux3_srv, flux3_th),
            ("qwen", qwen_srv, qwen_th),
        ):
            if http_srv is not None:
                try:
                    http_srv.shutdown()
                except Exception as exc:
                    print(f"[h6-fast] WARN: {label} HTTP shutdown failed ({exc})", flush=True)
                js = getattr(http_srv, "job_store", None)
                if js is not None and callable(getattr(js, "close", None)):
                    try:
                        js.close()
                    except Exception as exc:
                        print(f"[h6-fast] WARN: {label} job_store close failed ({exc})", flush=True)
                try:
                    http_srv.server_close()
                except Exception as exc:
                    print(f"[h6-fast] WARN: {label} server_close failed ({exc})", flush=True)
            if http_th is not None:
                http_th.join(timeout=HTTP_JOIN_TIMEOUT_S)
        # Signal PriorityDeviceLock closed BEFORE joining warmup / closing hardware so no waking
        # thread can touch MeshDevice after eng.close()!
        dev_lock.mark_closed()
        if warmup_th is not None and warmup_th.is_alive():
            warmup_th.join(timeout=WARMUP_JOIN_TIMEOUT_S)
        with dev_lock.acquire(PRIO_MINIMAX, run_hooks=False, allow_when_closed=True):
            for label, comp in (
                ("img_vae", img_vae),
                ("img_dit", img_dit),
                ("flux3", flux3),
                ("qwen", qwen),
                ("vae_enc", vae_enc),
                ("vae", vae),
                ("eng", eng),
            ):
                if comp is not None:
                    try:
                        comp.close()
                    except Exception as exc:
                        print(f"[h6-fast] WARN: {label}.close() failed ({exc})", flush=True)


if __name__ == "__main__":
    main()
