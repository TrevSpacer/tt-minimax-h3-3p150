# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""ComfyUI custom nodes for the 3-card all-resident MiniMax H3 stack.

Provides three drop-in nodes (zero edits to ComfyUI vendor files or h6_nodes.py):
  1. TTMiniMaxH3Qwen3VLCard2
       Drop-in CLIP loader backed by Card 2's persistent Qwen3-VL-32B HTTP daemon
       (h3_qwen3vl_card2.py on http://127.0.0.1:8198). Uses 0 GiB host RAM and plugs
       directly into stock MiniMaxH3ImageToVideo (t2va / fl2va) and
       MiniMaxH3ReferenceToVideo (ref2va, including Blender videos + audio markers).
  2. TTMiniMaxH3FastVAE
       Drop-in VAE wrapper that batches all spatial tiles per temporal chunk into
       h6_server_fast.py's DP=2 `vae_batch` op (2 tiles in parallel across Cards 0 & 1)
       while running ComfyUI's exact overlap `blend()` loop, plus single-tile `vae`
       routing for untiled decodes.
  3. TTMiniMaxH3ProfileSwitch
       Verifies or switches h6_server_fast.py's active quality profile (`pristine`
       or `pristine_bf16`) via the instant `set_profile` socket RPC.
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
import contextlib
import copy
import hashlib
import io
import json
import math
import mmap
import os
import socket
import stat
from concurrent.futures import ThreadPoolExecutor
import struct
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
import warnings

import torch

QWEN_SHM_DIR = "/dev/shm"
QWEN_SHM_PREFIX = "/dev/shm/h3_qwen3vl_resp_"
QWEN_SHM_MIME = "application/vnd.h3-shm+json"
QWEN_SHM_HEADER = "X-H3-Shm"
QWEN_PARENT_TRACKED_HEADER = "X-H3-Parent-Tracked"
QWEN_SHM_HAVE_COND_HEADER = "X-H3-Have-Cond"
QWEN_SHM_LOCAL_HOSTS = frozenset(("127.0.0.1", "localhost", "::1"))
QWEN_SHM_COND_ELEM_BYTES = 2
QWEN_SHM_TAG_ELEM_BYTES = 8

DEFAULT_CARD2_URL = "http://127.0.0.1:8198"
DEFAULT_H6_SOCK = "/tmp/tt_minimax_h3_h6.sock"
DEFAULT_HTTP_TIMEOUT_S = 180
MIN_HTTP_TIMEOUT_S = 10
MAX_HTTP_TIMEOUT_S = 600
HEALTH_TIMEOUT_S = 10
SOCK_CONNECT_TIMEOUT_S = 30.0
HDR_LEN_STRUCT = "<I"
BLOB_LEN_STRUCT = "<Q"
HDR_LEN_BYTES = 4
BLOB_LEN_BYTES = 8
RAW_ALIGN_BYTES = 64
PROFILE_CHOICES = (
    "pristine",
    "pristine_hifi4",
    "pristine_bf16",
    "pristine_bf16_hifi4",
    "bfp8_fast",
    "bfp8_turbo",
    "bfp8_sparse",
    "bfp8_sparse_hi",
)
GUIDANCE_MODES = ("apg", "cfg")
AUDIO_GUIDANCE_MODES = ("inherit", "apg", "cfg")
PACKED_LATENT_NDIM = 3
DEFAULT_UNCOND_REUSE_STRIDE = 1
MAX_UNCOND_REUSE_STRIDE = 4
UNCOND_RESET_EPS = 1e-6
DEFAULT_CFG_VIDEO = 1.6
DEFAULT_CFG_AUDIO = 2.5
DEFAULT_SIGMA_MIN = 0.82
DEFAULT_SIGMA_MAX = 1.0
DEFAULT_APG_ETA = 0.0
DEFAULT_APG_NORM_THRESH = 0.0
CFG_MAX = 20.0
CFG_STEP = 0.1
SIGMA_STEP = 0.05
APG_ETA_MIN = -2.0
APG_ETA_MAX = 2.0
APG_NORM_MAX = 50.0
APG_NORM_STEP = 0.25
APG_EPS = 1e-8
MIN_GUIDANCE_SCALE = 1.0 + 1e-4
PROFILE_POLL_SLEEP_S = 0.25
PROFILE_POLL_MAX_ITERS = 40
TILE_SIZE_MIN = 0
TILE_SIZE_MAX = 4096
TILE_SIZE_STEP = 16
DEFAULT_DECODE_TILE_SIZE = 256
BYTES_PER_MIB = 1024 * 1024
ROPE_NDIM = 3
UNPATCHIFY_PERM = (0, 4, 1, 5, 2, 6, 3, 7)
VAE_ENC_TILE_HW = 256
VAE_ENC_FRAMES = (1, 17)
REF_VIDEO_MIN_FRAMES = 5
REF_VIDEO_FRAME_STEP = 17
BONG_ITER_STEPS = 100
BONG_COEFF_EPS = 1e-12
AUDIO_VAE_CPU_THREADS = 8
HTTP_CONFLICT_STATUS = 409
PIXEL_U8_SCALE = 255.0
PIXEL_U8_ROUNDTRIP_EPS = 1e-4
CARD2_VIT_KEY_CACHE_MAX = 256
CARD2_MEDIA_HASH_BYTES = 16
AUDIO_VAE_RESBLOCK_OMP_THREADS = 4
AUDIO_VAE_CONCURRENT_OMP_THREADS = 4
AUDIO_VAE_RESBLOCK_WORKERS = 3
AUDIO_VAE_SNAKE_EPS = 1e-9
VAE_DECODE_CPU_THREADS = 6
VAE_DECODE_CONCURRENT_THREADS = 4
VAE_STITCH_WORKERS = 4
VAE_SHM_DIR = "/dev/shm"
VAE_SHM_PREFIX = "h3_vae_z_shm_"
VAE_SHM_CACHE_MAX = 4
VAE_ROPE_CACHE_MAX = 16
DECODED_AV_HANDOFF_TTL_S = 120.0
CARD2_POLL_INTERVAL_S = 0.5
PACKED_NOISE_ALLOWED_KWARGS = frozenset({"sigma", "sigma_next"})
REF_LATENT_CACHE_MAX_ITEMS = 64
COND_CACHE_MAX_ITEMS = 8
REF_ENC_IMG_MAX_BATCH_TILES = 256
REF_ENC_VID_MAX_BATCH_TILES = 96
REF_COND_WORKERS = 3
VID_SPEC_SOUNDTRACK_IDX = 3
CONTENT_HASH_BYTES = 16
DECODE_AV_DEFAULT_FPS = 24.0
DECODE_AV_MIN_FPS = 1.0
DECODE_AV_MAX_FPS = 120.0
DECODE_AV_WORKERS = 2
AUDIO_STD_SCALE = 5.0
DEFAULT_AUDIO_SAMPLE_RATE = 44100
FAST_MP4_PRESET = "veryfast"
FAST_MP4_CRF = 14
FAST_MP4_AAC_BITRATE = 256000
MIN_AAC_BITRATE = 64000
STEREO_CHANNELS = 2
FAST_MP4_THREADS = 16
FAST_MP4_YUV_WORKERS = 8
FAST_MP4_TMPFS_DIR = "/tmp"
REMOTE_FS_TYPES = frozenset({"nfs", "nfs4", "cifs", "smb3", "fuse.sshfs", "9p"})
PROC_MOUNTS_MIN_FIELDS = 3


def _is_remote_fs(path: str | os.PathLike) -> bool:
    """Return True only when `path` resides on a network/remote mount (skip /tmp staging on local NVMe)."""
    try:
        real = os.path.realpath(os.fspath(path))
        best_mp = ""
        best_fs = ""
        with open("/proc/mounts", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < PROC_MOUNTS_MIN_FIELDS:
                    continue
                mp = parts[1].replace("\\040", " ")
                if (real == mp or real.startswith(mp.rstrip("/") + "/")) and len(mp) > len(best_mp):
                    best_mp = mp
                    best_fs = parts[2]
        return best_fs in REMOTE_FS_TYPES
    except OSError:
        return True

def _get_mp4_yuv_pool() -> ThreadPoolExecutor:
    with _SHARED_RT.mp4_yuv_pool_lock:
        if _SHARED_RT.mp4_yuv_pool is None:
            _SHARED_RT.mp4_yuv_pool = ThreadPoolExecutor(
                max_workers=FAST_MP4_YUV_WORKERS, thread_name_prefix="h3-mp4-yuv"
            )
        return _SHARED_RT.mp4_yuv_pool
PIXEL_U8_MAX = 255.0
H6_RPC_POLL_S = 1.0
H6_RPC_DEFAULT_TIMEOUT_S = 240.0


def _recvn(sock: socket.socket, n: int, timeout_s: float = H6_RPC_DEFAULT_TIMEOUT_S) -> bytes:
    deadline = time.monotonic() + float(timeout_s)
    prev_to = sock.gettimeout()
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    try:
        while got < n:
            _check_comfy_interrupted()
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(f"h6 fast server read timed out after {timeout_s:.1f}s ({got}/{n} bytes)")
            sock.settimeout(min(H6_RPC_POLL_S, rem))
            try:
                k = sock.recv_into(mv[got:], n - got)
            except socket.timeout:
                continue
            if not k:
                raise ConnectionError("h6 fast server closed the connection")
            got += k
        return bytes(buf)
    finally:
        try:
            sock.settimeout(prev_to)
        except OSError:
            pass


def _recvn_into(sock: socket.socket, n: int, timeout_s: float = H6_RPC_DEFAULT_TIMEOUT_S) -> torch.Tensor:
    deadline = time.monotonic() + float(timeout_s)
    prev_to = sock.gettimeout()
    buf = torch.empty(n, dtype=torch.uint8)
    mv = memoryview(buf.numpy())
    got = 0
    try:
        while got < n:
            _check_comfy_interrupted()
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(f"h6 fast server raw read timed out after {timeout_s:.1f}s ({got}/{n} bytes)")
            sock.settimeout(min(H6_RPC_POLL_S, rem))
            try:
                k = sock.recv_into(mv[got:], n - got)
            except socket.timeout:
                continue
            if not k:
                raise ConnectionError("h6 fast server closed the connection")
            got += k
        return buf
    finally:
        try:
            sock.settimeout(prev_to)
        except OSError:
            pass


def _close_vae_shm_entry(fd: int, mm: mmap.mmap, deferred: list[tuple[int, mmap.mmap]]) -> None:
    try:
        mm.close()
    except BufferError:
        deferred.append((fd, mm))
        return
    except Exception:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def _drain_deferred_vae_shm(deferred: list[tuple[int, mmap.mmap]]) -> None:
    if not deferred:
        return
    still: list[tuple[int, mmap.mmap]] = []
    for fd, mm in deferred:
        try:
            mm.close()
        except BufferError:
            still.append((fd, mm))
            continue
        except Exception:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
    deferred[:] = still


def _frombuffer_readonly_silent(mm: mmap.mmap, dtype: torch.dtype, count: int, offset: int = 0) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*given buffer is not writable.*", category=UserWarning)
        return torch.frombuffer(mm, dtype=dtype, count=count, offset=offset)


_SHARED_STATE_MOD_NAME = "_h3_3card_shared_runtime"
NOISE_GEN_LOCK_CACHE_MAX = 64


def _ensure_shared_core_fields(mod: types.ModuleType) -> types.ModuleType:
    if not hasattr(mod, "h6_sock_lock"):
        mod.h6_sock_lock = threading.RLock()
    if not hasattr(mod, "h6_sock_pool"):
        mod.h6_sock_pool = {}
    if not hasattr(mod, "vae_shm_lock"):
        mod.vae_shm_lock = threading.Lock()
    if not hasattr(mod, "vae_shm_map"):
        mod.vae_shm_map = OrderedDict()
    if not hasattr(mod, "vae_shm_deferred"):
        mod.vae_shm_deferred = []
    if not hasattr(mod, "card2_last_cond_lock"):
        mod.card2_last_cond_lock = threading.Lock()
    if not hasattr(mod, "card2_last_cond_by_url"):
        mod.card2_last_cond_by_url = {}
    if not hasattr(mod, "noise_gen_locks_lock"):
        mod.noise_gen_locks_lock = threading.Lock()
    if not hasattr(mod, "noise_gen_locks"):
        mod.noise_gen_locks = OrderedDict()
    if not hasattr(mod, "vae_skip_tl"):
        mod.vae_skip_tl = threading.local()
    if not hasattr(mod, "vae_hydrate_lock"):
        mod.vae_hydrate_lock = threading.Lock()
    if not hasattr(mod, "atexit_vae_shm_registered"):
        mod.atexit_vae_shm_registered = False
    if not hasattr(mod, "atexit_h6_sock_registered"):
        mod.atexit_h6_sock_registered = False
    if not hasattr(mod, "atexit_preencoded_registered"):
        mod.atexit_preencoded_registered = False
    if not hasattr(mod, "atexit_pools_registered"):
        mod.atexit_pools_registered = False
    for pname in ("mp4_yuv_pool", "audio_resblock_pool", "vae_stitch_pool", "noise_prefetch_pool"):
        if not hasattr(mod, pname):
            setattr(mod, pname, None)
        if not hasattr(mod, f"{pname}_lock"):
            setattr(mod, f"{pname}_lock", threading.Lock())
    return mod


def _get_shared_runtime_base() -> types.ModuleType:
    mod = sys.modules.get(_SHARED_STATE_MOD_NAME)
    if mod is None:
        mod = types.ModuleType(_SHARED_STATE_MOD_NAME)
        sys.modules[_SHARED_STATE_MOD_NAME] = mod
    return _ensure_shared_core_fields(mod)


_SHARED_RT = _get_shared_runtime_base()
_VAE_SHM_LOCK = _SHARED_RT.vae_shm_lock
_VAE_SHM_MAP: OrderedDict[str, tuple[int, mmap.mmap, int, int]] = _SHARED_RT.vae_shm_map
_VAE_SHM_DEFERRED: list[tuple[int, mmap.mmap]] = _SHARED_RT.vae_shm_deferred


def _close_all_vae_shm_mappings() -> None:
    with _VAE_SHM_LOCK:
        _drain_deferred_vae_shm(_VAE_SHM_DEFERRED)
        for _p, (fd, mm, _sz, _ino) in list(_VAE_SHM_MAP.items()):
            _close_vae_shm_entry(fd, mm, _VAE_SHM_DEFERRED)
        _VAE_SHM_MAP.clear()
        _drain_deferred_vae_shm(_VAE_SHM_DEFERRED)


if not _SHARED_RT.atexit_vae_shm_registered:
    atexit.register(_close_all_vae_shm_mappings)
    _SHARED_RT.atexit_vae_shm_registered = True


def _shutdown_shared_pools() -> None:
    for pname in ("mp4_yuv_pool", "audio_resblock_pool", "vae_stitch_pool", "noise_prefetch_pool"):
        lock = getattr(_SHARED_RT, f"{pname}_lock", None)
        if lock is None:
            continue
        with lock:
            pool = getattr(_SHARED_RT, pname, None)
            if pool is not None:
                setattr(_SHARED_RT, pname, None)
                try:
                    pool.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass


if not _SHARED_RT.atexit_pools_registered:
    atexit.register(_shutdown_shared_pools)
    _SHARED_RT.atexit_pools_registered = True


class _H6SockPool:
    """Persistent Unix-socket client pool keyed on (<sock_path>, <ready_mtime_ns>) for zero connect overhead."""

    _lock = _SHARED_RT.h6_sock_lock
    _pool: dict[str, tuple[socket.socket, int]] = _SHARED_RT.h6_sock_pool

    @classmethod
    def _ready_ident(cls, sock_path: str) -> int | None:
        ready = os.path.splitext(sock_path)[0] + ".ready"
        try:
            return os.stat(ready).st_mtime_ns
        except OSError:
            return None

    @classmethod
    def _connect_new(cls, sock_path: str) -> socket.socket:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(SOCK_CONNECT_TIMEOUT_S)
            s.connect(sock_path)
            s.settimeout(H6_RPC_DEFAULT_TIMEOUT_S)
            return s
        except BaseException:
            try:
                s.close()
            except OSError:
                pass
            raise

    @classmethod
    def acquire(cls, sock_path: str) -> tuple[socket.socket, bool]:
        """Return (sock, is_pooled). Ephemeral test sockets without a .ready file are never pooled."""
        ident = cls._ready_ident(sock_path)
        if ident is None:
            return cls._connect_new(sock_path), False
        entry = cls._pool.get(sock_path)
        if entry is not None:
            s, cached_id = entry
            if cached_id == ident:
                return s, True
            try:
                s.close()
            except OSError:
                pass
            cls._pool.pop(sock_path, None)
            _close_all_vae_shm_mappings()
        s = cls._connect_new(sock_path)
        cls._pool[sock_path] = (s, ident)
        return s, True

    @classmethod
    def drop(cls, sock_path: str) -> None:
        with cls._lock:
            entry = cls._pool.pop(sock_path, None)
            if entry is not None:
                try:
                    entry[0].close()
                except OSError:
                    pass
        _close_all_vae_shm_mappings()

    @classmethod
    def drop_all(cls) -> None:
        with cls._lock:
            for _sp, entry in list(cls._pool.items()):
                try:
                    entry[0].close()
                except OSError:
                    pass
            cls._pool.clear()
        _close_all_vae_shm_mappings()


if not _SHARED_RT.atexit_h6_sock_registered:
    atexit.register(_H6SockPool.drop_all)
    _SHARED_RT.atexit_h6_sock_registered = True


def _validate_vae_shm_name(name: str) -> str:
    """Strict CWE-22 containment check: accept only pure basename under /dev/shm matching h3_vae_z_shm_."""
    if (
        not isinstance(name, str)
        or not name
        or "/" in name
        or "\\" in name
        or ".." in name
        or not name.startswith(VAE_SHM_PREFIX)
        or not name.endswith(".bin")
    ):
        raise ValueError(f"Rejected unsafe VAE SHM name: {name!r}")
    root = os.path.realpath(VAE_SHM_DIR)
    cand = os.path.realpath(os.path.join(root, name))
    if os.path.dirname(cand) != root or os.path.basename(cand) != name:
        raise ValueError(f"Rejected out-of-root VAE SHM path: {name!r}")
    return cand


_VAE_SHM_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _open_vae_shm_view(shm_info: dict) -> torch.Tensor:
    """Zero-copy read-only mmap tensor view over server-written /dev/shm slot (O_NOFOLLOW, uid+S_ISREG)."""
    path = _validate_vae_shm_name(str(shm_info.get("name", "")))
    my_uid = os.getuid()
    oneshot = bool(shm_info.get("oneshot", False))

    def _unlink_owned_oneshot() -> None:
        if not oneshot:
            return
        try:
            st_u = os.lstat(path)
            if stat.S_ISREG(st_u.st_mode) and st_u.st_uid == my_uid:
                os.unlink(path)
        except OSError:
            pass

    try:
        dt_name = str(shm_info.get("dtype", ""))
        dt = _VAE_SHM_DTYPES.get(dt_name)
        if dt is None:
            raise ValueError(f"Unsupported VAE SHM dtype: {dt_name!r}")
        raw_shape = shm_info.get("shape")
        if not isinstance(raw_shape, (list, tuple)) or not raw_shape:
            raise ValueError(f"Invalid VAE SHM shape: {raw_shape!r}")
        shape = [int(x) for x in raw_shape]
        if any(d <= 0 for d in shape):
            raise ValueError(f"VAE SHM shape dims must be positive: {shape!r}")
        numel = 1
        for d in shape:
            numel *= d
        nbytes = int(shm_info.get("nbytes", 0))
        expected_bytes = numel * dt.itemsize
        if nbytes <= 0 or nbytes != expected_bytes:
            raise ValueError(f"VAE SHM nbytes mismatch ({nbytes} != {expected_bytes})")
    except BaseException:
        _unlink_owned_oneshot()
        raise
    if oneshot:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = -1
        mm = None
        try:
            fd = os.open(path, flags)
            st_fd = os.fstat(fd)
            if not stat.S_ISREG(st_fd.st_mode) or st_fd.st_uid != my_uid:
                raise RuntimeError(f"VAE SHM slot {path} failed S_ISREG/uid verification")
            if st_fd.st_size < nbytes:
                raise RuntimeError(f"VAE SHM slot {path} too small ({st_fd.st_size} < {nbytes})")
            mm = mmap.mmap(fd, st_fd.st_size, access=mmap.ACCESS_READ)
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            # Close fd immediately; Linux keeps unlinked mmap backing alive until tensor/mmap is GC'd.
            os.close(fd)
            fd = -1
            return _frombuffer_readonly_silent(mm, dt, numel).reshape(shape)
        except BaseException:
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            _unlink_owned_oneshot()
            raise

    with _VAE_SHM_LOCK:
        _drain_deferred_vae_shm(_VAE_SHM_DEFERRED)
        entry = _VAE_SHM_MAP.get(path)
        st_cur = os.lstat(path)
        if not stat.S_ISREG(st_cur.st_mode) or st_cur.st_uid != my_uid:
            raise ValueError(f"Rejected non-regular or foreign-owned VAE SHM slot: {path}")
        if entry is not None:
            fd, mm, sz, ino = entry
            if sz >= nbytes and ino == st_cur.st_ino:
                _VAE_SHM_MAP.move_to_end(path)
                return _frombuffer_readonly_silent(mm, dt, numel).reshape(shape)
            _close_vae_shm_entry(fd, mm, _VAE_SHM_DEFERRED)
            del _VAE_SHM_MAP[path]
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        try:
            st_fd = os.fstat(fd)
            if not stat.S_ISREG(st_fd.st_mode) or st_fd.st_uid != my_uid:
                raise RuntimeError(f"VAE SHM slot {path} failed S_ISREG/uid verification")
            if st_fd.st_size < nbytes:
                raise RuntimeError(f"VAE SHM slot {path} too small ({st_fd.st_size} < {nbytes})")
            mm = mmap.mmap(fd, st_fd.st_size, access=mmap.ACCESS_READ)
        except Exception:
            os.close(fd)
            raise
        while len(_VAE_SHM_MAP) >= VAE_SHM_CACHE_MAX:
            _old_p, (ofd, omm, _osz, _oino) = _VAE_SHM_MAP.popitem(last=False)
            _close_vae_shm_entry(ofd, omm, _VAE_SHM_DEFERRED)
        _VAE_SHM_MAP[path] = (fd, mm, st_fd.st_size, st_fd.st_ino)
        return _frombuffer_readonly_silent(mm, dt, numel).reshape(shape)


def _check_comfy_interrupted() -> None:
    """Propagate ComfyUI user cancellation immediately when running inside ComfyUI."""
    try:
        import comfy.model_management as mm  # type: ignore[import-not-found]

        fn = getattr(mm, "throw_exception_if_processing_interrupted", None)
        if callable(fn):
            fn()
    except ImportError:
        pass


def _make_progress_bar(total: int):
    try:
        from comfy.utils import ProgressBar  # type: ignore[import-not-found]

        return ProgressBar(max(1, int(total)))
    except Exception:
        return None


def _call_h6_raw(
    sock_path: str, op: str, tensors: dict[str, torch.Tensor], extra_hdr: dict | None = None
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Zero-copy 64-byte aligned raw binary tensor RPC over persistent pooled Unix socket."""
    clean = {k: t.detach().contiguous() for k, t in tensors.items()}
    spec = []
    off = 0
    for k, t in clean.items():
        nb = t.numel() * t.element_size()
        spec.append([k, str(t.dtype).replace("torch.", ""), list(t.shape), off, nb])
        off += -(-nb // RAW_ALIGN_BYTES) * RAW_ALIGN_BYTES
    hdr_dict = {"op": op, "raw": spec}
    if extra_hdr:
        hdr_dict.update(extra_hdr)
    hb = json.dumps(hdr_dict).encode("utf-8")
    frame = struct.pack(HDR_LEN_STRUCT, len(hb)) + struct.pack(BLOB_LEN_STRUCT, off) + hb

    def _exchange(s: socket.socket) -> tuple[dict, dict[str, torch.Tensor]]:
        s.sendall(frame)
        for (_, _, _, _, nb), t in zip(spec, clean.values()):
            if nb:
                s.sendall(t.reshape(-1).view(torch.uint8).numpy())
            pad = -nb % RAW_ALIGN_BYTES
            if pad:
                s.sendall(bytes(pad))
        hl = struct.unpack(HDR_LEN_STRUCT, _recvn(s, HDR_LEN_BYTES))[0]
        bl = struct.unpack(BLOB_LEN_STRUCT, _recvn(s, BLOB_LEN_BYTES))[0]
        hdr = json.loads(_recvn(s, hl).decode("utf-8"))
        if not hdr.get("ok"):
            raise RuntimeError(f"h6 fast server error on {op}: {hdr}")
        if not bl:
            return hdr, {}
        if hdr.get("raw"):
            buf = _recvn_into(s, bl)
            out = {}
            for k, dt_name, shape, roff, rnb in hdr["raw"]:
                dt = getattr(torch, dt_name)
                out[k] = buf[roff : roff + rnb].view(dt).reshape(shape) if rnb else torch.empty(shape, dtype=dt)
            return hdr, out
        raw_bytes = _recvn(s, bl)
        return hdr, torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)

    with _H6SockPool._lock:
        for attempt in range(2):
            s, pooled = _H6SockPool.acquire(sock_path)
            try:
                return _exchange(s)
            except TimeoutError:
                if pooled:
                    _H6SockPool.drop(sock_path)
                raise
            except (ConnectionError, BrokenPipeError, OSError):
                if pooled:
                    _H6SockPool.drop(sock_path)
                    if attempt == 0:
                        continue
                raise
            except BaseException:
                if pooled:
                    _H6SockPool.drop(sock_path)
                raise
            finally:
                if not pooled:
                    s.close()


def _call_h6_pickle(
    sock_path: str,
    op: str,
    payload: dict | None = None,
    extra_hdr: dict | None = None,
    *,
    timeout_s: float | None = None,
) -> tuple[dict, dict | None]:
    """One pickle-framed request to h6_server_fast.py (exact <u32 hdr><u64 blob> wire contract)."""
    blob = b""
    if payload is not None:
        buf = io.BytesIO()
        torch.save(payload, buf)
        blob = buf.getvalue()
    hdr_dict = {"op": op}
    if extra_hdr:
        hdr_dict.update(extra_hdr)
    hb = json.dumps(hdr_dict).encode("utf-8")
    frame = struct.pack(HDR_LEN_STRUCT, len(hb)) + struct.pack(BLOB_LEN_STRUCT, len(blob)) + hb
    conn_to = float(timeout_s) if timeout_s is not None else SOCK_CONNECT_TIMEOUT_S
    read_to = float(timeout_s) if timeout_s is not None else H6_RPC_DEFAULT_TIMEOUT_S
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(conn_to)
        s.connect(sock_path)
        s.settimeout(read_to)
        s.sendall(frame)
        if blob:
            s.sendall(blob)
        hl = struct.unpack(HDR_LEN_STRUCT, _recvn(s, HDR_LEN_BYTES))[0]
        bl = struct.unpack(BLOB_LEN_STRUCT, _recvn(s, BLOB_LEN_BYTES))[0]
        hdr = json.loads(_recvn(s, hl).decode("utf-8"))
        resp_blob = _recvn(s, bl) if bl else b""
    if not hdr.get("ok"):
        raise RuntimeError(f"h6 fast server error on {op}: {hdr}")
    if not resp_blob:
        return hdr, None
    return hdr, torch.load(io.BytesIO(resp_blob), map_location="cpu", weights_only=True)


def _detach_cpu_float(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().cpu().to(torch.float32).contiguous()


def _sanitize_ref_items(ref_items: list[dict] | None) -> list[dict] | None:
    if not ref_items:
        return None
    out = []
    for item in ref_items:
        clean = {"type": str(item["type"])}
        if "data" in item and torch.is_tensor(item["data"]):
            clean["data"] = _detach_cpu_float(item["data"])
        if "timestamps" in item and item["timestamps"] is not None:
            clean["timestamps"] = [float(t) for t in item["timestamps"]]
        out.append(clean)
    return out


def _ref_cache_enabled() -> bool:
    return os.environ.get("H3_REF_CACHE", "1").strip() != "0"


def _tensor_content_hash(tensor: torch.Tensor) -> bytes:
    """Fast 128-bit BLAKE2b content fingerprint over shape, dtype, and raw CPU bytes (zero copy)."""
    t = tensor.detach().cpu().contiguous()
    h = hashlib.blake2b(digest_size=CONTENT_HASH_BYTES)
    h.update(f"{tuple(t.shape)}|{t.dtype}|".encode("ascii"))
    if t.numel() > 0:
        h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
    return h.digest()


class _BoundedLRU:
    """Thread-safe bounded LRU cache for host-RAM reference latents and Card 2 conditioning."""

    def __init__(self, max_items: int) -> None:
        self.max_items = max(1, int(max_items))
        self._lock = threading.Lock()
        self._data: OrderedDict = OrderedDict()

    def get(self, key):
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                self._data.move_to_end(key)
            return val

    def put(self, key, val) -> None:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = val
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)

    def __setitem__(self, key, val) -> None:
        self.put(key, val)

    def pop(self, key, default=None):
        with self._lock:
            return self._data.pop(key, default)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


FAST_MEDIA_FALLBACK_DIRS = ("./tt_minimax_h3",)


def _get_shared_runtime():
    """Return a single process-wide state object shared across dual-imported h3_3card_nodes copies."""
    mod = _get_shared_runtime_base()
    if not hasattr(mod, "ref_img_cache"):
        mod.ref_img_cache = _BoundedLRU(REF_LATENT_CACHE_MAX_ITEMS)
        mod.ref_vid_cache = _BoundedLRU(REF_LATENT_CACHE_MAX_ITEMS)
        mod.ref_aud_cache = _BoundedLRU(REF_LATENT_CACHE_MAX_ITEMS)
        mod.card2_cond_cache = _BoundedLRU(COND_CACHE_MAX_ITEMS)
        mod.card2_media_keys = _BoundedLRU(CARD2_VIT_KEY_CACHE_MAX)
        mod.vae_tile_enc_cache = _BoundedLRU(REF_LATENT_CACHE_MAX_ITEMS)
        mod.concurrent_av_state = threading.local()
        mod.cpu_thr_lock = threading.Lock()
        mod.cpu_thr_stack = []
        mod.cpu_thr_state = {"saved": 0}
        mod.preencoded_video_lock = threading.Lock()
        mod.preencoded_video_cache = OrderedDict()
        mod.preencoded_audio_lock = threading.Lock()
        mod.preencoded_audio_cache = OrderedDict()
    if not hasattr(mod, "preencoded_audio_lock"):
        mod.preencoded_audio_lock = threading.Lock()
    if not hasattr(mod, "preencoded_audio_cache"):
        mod.preencoded_audio_cache = OrderedDict()
    if not hasattr(mod, "vae_rope_cache"):
        mod.vae_rope_cache = _BoundedLRU(VAE_ROPE_CACHE_MAX)
    if not hasattr(mod, "decoded_av_lock"):
        mod.decoded_av_lock = threading.Lock()
    if not hasattr(mod, "decoded_av_slot"):
        mod.decoded_av_slot = {}
    if not hasattr(mod, "suppress_stream_pipe_tl"):
        mod.suppress_stream_pipe_tl = threading.local()
    return mod


_SHARED_RT = _get_shared_runtime()
_REF_IMG_LATENT_CACHE = _SHARED_RT.ref_img_cache
_REF_VID_LATENT_CACHE = _SHARED_RT.ref_vid_cache
_REF_AUD_LATENT_CACHE = _SHARED_RT.ref_aud_cache
_CARD2_COND_CACHE = _SHARED_RT.card2_cond_cache
_CARD2_SERVER_MEDIA_KEYS = _SHARED_RT.card2_media_keys
_VAE_TILE_ENC_CACHE = _SHARED_RT.vae_tile_enc_cache
_VAE_ROPE_CACHE = _SHARED_RT.vae_rope_cache
_CONCURRENT_AV_STATE = _SHARED_RT.concurrent_av_state


def _tensor_content_digest(t: torch.Tensor) -> tuple[tuple[int, ...], str, bytes]:
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy()
    h = hashlib.blake2b(memoryview(raw), digest_size=16).digest()
    return tuple(int(s) for s in t.shape), str(t.dtype), h


def _latent_handoff_key(lat_obj) -> tuple | None:
    if lat_obj is None:
        return None
    if getattr(lat_obj, "is_nested", False):
        try:
            parts = lat_obj.unbind()
            return tuple(_tensor_content_digest(p) for p in parts)
        except Exception:
            return (id(lat_obj),)
    if torch.is_tensor(lat_obj):
        return (_tensor_content_digest(lat_obj),)
    return (id(lat_obj),)


def set_suppress_stream_pipe(active: bool) -> None:
    """Suppress background _StreamH264Pipe during quality-gate candidate decodes (zero wasted x264 encodes)."""
    _SHARED_RT.suppress_stream_pipe_tl.active = bool(active)


def stash_decoded_av(lat_obj, images: torch.Tensor, audio: dict, *, normalize_lufs: float = 0.0) -> None:
    """One-shot handoff of already-decoded (images, audio) from QualityGateRetryingGuider to TTMiniMaxH3DecodeAV."""
    key = _latent_handoff_key(lat_obj)
    if key is None:
        return
    with _SHARED_RT.decoded_av_lock:
        _SHARED_RT.decoded_av_slot.clear()
        _SHARED_RT.decoded_av_slot["entry"] = {
            "key": key,
            "ts": time.monotonic(),
            "images": images,
            "audio": audio,
            "normalize_lufs": float(normalize_lufs),
        }


def consume_decoded_av(lat_obj, *, normalize_lufs: float = 0.0) -> tuple[torch.Tensor, dict] | None:
    """Consume one-shot decoded (images, audio) if latent matches and TTL has not expired."""
    key = _latent_handoff_key(lat_obj)
    if key is None:
        return None
    with _SHARED_RT.decoded_av_lock:
        entry = _SHARED_RT.decoded_av_slot.get("entry")
        if entry is None:
            return None
        age = time.monotonic() - float(entry.get("ts", 0.0))
        if age > DECODED_AV_HANDOFF_TTL_S or entry.get("key") != key:
            if age > DECODED_AV_HANDOFF_TTL_S:
                _SHARED_RT.decoded_av_slot.clear()
            return None
        _SHARED_RT.decoded_av_slot.clear()
        imgs = entry["images"]
        aud = entry["audio"]
        stashed_lufs = float(entry.get("normalize_lufs", 0.0))
    if abs(float(normalize_lufs) - stashed_lufs) > UNCOND_RESET_EPS and float(normalize_lufs) < 0.0:
        aud = _apply_optional_lufs_normalization(aud, float(normalize_lufs))
    return imgs, aud


def clear_ref_conditioning_caches() -> None:
    """Clear all host-RAM reference latent and Card 2 conditioning LRU caches."""
    _REF_IMG_LATENT_CACHE.clear()
    _REF_VID_LATENT_CACHE.clear()
    _REF_AUD_LATENT_CACHE.clear()
    _CARD2_COND_CACHE.clear()
    _CARD2_SERVER_MEDIA_KEYS.clear()
    _VAE_TILE_ENC_CACHE.clear()
    _VAE_ROPE_CACHE.clear()
    with _SHARED_RT.decoded_av_lock:
        _SHARED_RT.decoded_av_slot.clear()


def reset_all_card_client_state(sock_path: str | None = None) -> None:
    """Reset pooled Unix sockets, VAE SHM mappings, Card-2 delta state, and h6_nodes._Card on daemon/stack switch."""
    if sock_path:
        _H6SockPool.drop(sock_path)
    else:
        _H6SockPool.drop_all()
    _CARD2_SERVER_MEDIA_KEYS.clear()
    with _CARD2_LAST_COND_LOCK:
        _CARD2_LAST_COND_BY_URL.clear()
    seen_cards: set[int] = set()
    for mod_name, h6_mod in list(sys.modules.items()):
        if h6_mod is None:
            continue
        mod_file = os.path.basename(str(getattr(h6_mod, "__file__", "") or ""))
        if not (
            mod_name == "h6_nodes"
            or mod_name.endswith(".h6_nodes")
            or "/h6_nodes" in mod_name
            or mod_file == "h6_nodes.py"
        ):
            continue
        card = getattr(h6_mod, "_Card", None)
        if card is None or id(card) in seen_cards:
            continue
        seen_cards.add(id(card))
        reset_fn = getattr(card, "reset", None)
        if callable(reset_fn):
            reset_fn()
        else:
            c_sock = getattr(card, "sock", None)
            if c_sock is not None:
                try:
                    c_sock.close()
                except OSError:
                    pass
                card.sock = None
            card.ident = None
            if hasattr(card, "ctx_lru"):
                card.ctx_lru = []


def _pack_media_for_http(t: torch.Tensor) -> tuple[torch.Tensor, bytes]:
    """Quantize [0,1] 8-bit images losslessly to uint8 (4x smaller HTTP) and return (wire_tensor, blake2b_key)."""
    tc = t.detach().cpu().contiguous()
    wire = tc
    if tc.dtype == torch.float32 and tc.numel() > 0:
        u8 = (tc * PIXEL_U8_SCALE).round().clamp(0.0, PIXEL_U8_SCALE).to(torch.uint8)
        if float((u8.to(torch.float32) / PIXEL_U8_SCALE - tc).abs().max().item()) < PIXEL_U8_ROUNDTRIP_EPS:
            wire = u8
    h = hashlib.blake2b(digest_size=CARD2_MEDIA_HASH_BYTES)
    h.update(str((tuple(wire.shape), str(wire.dtype))).encode("ascii"))
    h.update(memoryview(wire.view(torch.uint8).numpy()))
    return wire, h.digest()


def _build_card2_wire_payload(url: str, tokens: dict, *, allow_key_only: bool) -> tuple[dict, list[bytes]]:
    """Build compact HTTP /encode payload: 2 KiB cache-key refs on server hit, else lossless uint8."""
    sent_keys: list[bytes] = []
    imgs_in = tokens.get("images")
    refs_in = tokens.get("ref_items")
    imgs_out = None
    refs_out = None
    if imgs_in:
        imgs_out = []
        for im in imgs_in:
            if torch.is_tensor(im):
                wire, mkey = _pack_media_for_http(im)
                sent_keys.append(mkey)
                if allow_key_only and _CARD2_SERVER_MEDIA_KEYS.get((url, mkey)) is not None:
                    imgs_out.append({"media_key": mkey})
                else:
                    imgs_out.append({"data": wire, "media_key": mkey})
            else:
                imgs_out.append(im)
    if refs_in:
        refs_out = []
        for item in refs_in:
            data = item.get("data")
            if torch.is_tensor(data) and item.get("type") in ("image", "video"):
                wire, mkey = _pack_media_for_http(data)
                sent_keys.append(mkey)
                new_item = {k: v for k, v in item.items() if k != "data"}
                new_item["media_key"] = mkey
                if not (allow_key_only and _CARD2_SERVER_MEDIA_KEYS.get((url, mkey)) is not None):
                    new_item["data"] = wire
                refs_out.append(new_item)
            else:
                refs_out.append(item)
    return {"prompt": str(tokens.get("prompt", "")), "images": imgs_out, "ref_items": refs_out}, sent_keys


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in QWEN_SHM_LOCAL_HOSTS


def _read_qwen_shm_response(meta: dict, *, parent_cond: torch.Tensor | None = None) -> dict:
    """Read raw BF16 cond (or prefix-delta suffix) + int64 tags written to /dev/shm with CWE-22 containment."""
    raw_path = str(meta.get("shm_path", ""))
    if not raw_path or ".." in raw_path.split(os.sep):
        raise ValueError(f"Refusing invalid shm_path: {raw_path!r}")
    norm_p = os.path.normpath(raw_path)
    if os.path.islink(norm_p):
        raise ValueError(f"Refusing symlink shm_path: {raw_path!r}")
    real_p = os.path.realpath(norm_p)
    if os.path.dirname(real_p) != QWEN_SHM_DIR or not real_p.startswith(QWEN_SHM_PREFIX):
        raise ValueError(f"Refusing shm_path outside {QWEN_SHM_PREFIX}: {raw_path!r}")
    fd = -1
    can_unlink = False
    try:
        cond_shape = tuple(int(v) for v in meta["cond_shape"])
        tags_shape = tuple(int(v) for v in meta["tags_shape"])
        if any(v < 0 for v in cond_shape) or any(v < 0 for v in tags_shape):
            raise ValueError(f"SHM metadata has negative shape dimensions: {cond_shape}, {tags_shape}")
        cond_nbytes = int(meta["cond_nbytes"])
        tags_nbytes = int(meta["tags_nbytes"])
        exp_cond = math.prod(cond_shape) * QWEN_SHM_COND_ELEM_BYTES
        exp_tags = math.prod(tags_shape) * QWEN_SHM_TAG_ELEM_BYTES
        if cond_nbytes != exp_cond or tags_nbytes != exp_tags or cond_nbytes < 0 or tags_nbytes < 0:
            raise ValueError(f"SHM metadata byte mismatch: {cond_nbytes} vs {exp_cond}, {tags_nbytes} vs {exp_tags}")
        total_nbytes = cond_nbytes + tags_nbytes
        open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(real_p, open_flags)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
            raise ValueError(f"SHM file failed regular-file/uid check: {real_p}")
        can_unlink = True
        if st.st_size != total_nbytes:
            raise ValueError(f"SHM file size mismatch: {st.st_size} != {total_nbytes}")
        if total_nbytes == 0:
            cond = torch.empty(cond_shape, dtype=torch.bfloat16)
            tags = torch.empty(tags_shape, dtype=torch.int64)
        else:
            with mmap.mmap(fd, total_nbytes, access=mmap.ACCESS_COPY) as mm:
                if cond_nbytes == 0:
                    cond = torch.empty(cond_shape, dtype=torch.bfloat16)
                else:
                    cond = (
                        torch.frombuffer(mm, dtype=torch.uint8, count=cond_nbytes, offset=0)
                        .view(torch.bfloat16)
                        .reshape(cond_shape)
                        .clone()
                    )
                if tags_nbytes == 0:
                    tags = torch.empty(tags_shape, dtype=torch.int64)
                else:
                    tags = (
                        torch.frombuffer(mm, dtype=torch.uint8, count=tags_nbytes, offset=cond_nbytes)
                        .view(torch.int64)
                        .reshape(tags_shape)
                        .clone()
                    )
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if can_unlink:
            try:
                os.unlink(real_p)
            except OSError:
                pass
    delta_prefix_len = int(meta.get("delta_prefix_len", 0))
    if delta_prefix_len > 0:
        if parent_cond is None or int(parent_cond.shape[1]) < delta_prefix_len:
            raise ValueError(f"Prefix-delta SHM response requires parent_cond of length >= {delta_prefix_len}")
        cond = torch.cat((parent_cond[:, :delta_prefix_len, :].to(torch.bfloat16), cond), dim=1).contiguous()
    return {
        "cond": cond,
        "minimax_token_tags": tags,
        "full_hash": str(meta.get("full_hash", "")),
        "seq_len": int(meta["seq_len"]),
        "seq_pad": int(meta["seq_pad"]),
        "vit_s": float(meta.get("vit_s", 0.0)),
        "lm_s": float(meta.get("lm_s", 0.0)),
        "total_s": float(meta.get("total_s", 0.0)),
    }


_CARD2_LAST_COND_BY_URL: dict[str, tuple[str, torch.Tensor]] = _SHARED_RT.card2_last_cond_by_url
_CARD2_LAST_COND_LOCK = _SHARED_RT.card2_last_cond_lock


def _card2_tokens_cache_key(url: str, tokens: dict) -> tuple:
    img_sig = tuple(_tensor_content_hash(im) for im in (tokens.get("images") or []))
    ref_sig = []
    for item in tokens.get("ref_items") or []:
        data = item.get("data")
        dh = _tensor_content_hash(data) if torch.is_tensor(data) else None
        ts = tuple(float(v) for v in item["timestamps"]) if item.get("timestamps") is not None else None
        ref_sig.append((str(item.get("type", "")), dh, ts))
    return (url, str(tokens.get("prompt", "")), img_sig, tuple(ref_sig))


class _TTCard2CLIP:
    """Drop-in ComfyUI CLIP proxy backed by Card 2's resident Qwen3-VL-32B HTTP server."""

    _h3_card2_clip = True

    def __init__(self, url: str, timeout_s: int = DEFAULT_HTTP_TIMEOUT_S) -> None:
        self.url = url.rstrip("/")
        self.timeout_s = int(timeout_s)
        self.use_clip_schedule = False

    def clone(self) -> _TTCard2CLIP:
        return _TTCard2CLIP(self.url, self.timeout_s)

    def tokenize(self, text: str, images=None, minimax_ref_items=None, **_kwargs) -> dict:
        imgs = None
        if images:
            imgs = [_detach_cpu_float(im) for im in images if im is not None]
        return {
            "prompt": str(text),
            "images": imgs,
            "ref_items": _sanitize_ref_items(minimax_ref_items),
        }

    def encode_from_tokens(self, tokens: dict, return_pooled: bool = False, return_dict: bool = False):
        if not isinstance(tokens, dict) or "prompt" not in tokens:
            raise TypeError(f"TTCard2CLIP expected token dict from tokenize(), got {type(tokens).__name__}")
        _check_comfy_interrupted()
        use_cache = _ref_cache_enabled()
        cache_key = _card2_tokens_cache_key(self.url, tokens) if use_cache else None
        cached = _CARD2_COND_CACHE.get(cache_key) if cache_key is not None else None
        if cached is not None:
            cond_bf, tags = cached
            cond = cond_bf.to(torch.float32) if cond_bf.dtype != torch.float32 else cond_bf
            print(
                f"[h3-3card] Card 2 Qwen3-VL cache HIT: seq={cond.shape[1]} (0.000s)",
                flush=True,
            )
        else:
            t0 = time.perf_counter()
            raw = None
            resp_ct = ""
            body = b""
            sent_keys: list[bytes] = []
            req_headers = {
                "Content-Type": "application/octet-stream",
                QWEN_PARENT_TRACKED_HEADER: "1",
            }
            last_entry = None
            if _is_loopback_url(self.url):
                req_headers[QWEN_SHM_HEADER] = "1"
                with _CARD2_LAST_COND_LOCK:
                    last_entry = _CARD2_LAST_COND_BY_URL.get(self.url)
                if last_entry is not None and last_entry[0]:
                    req_headers[QWEN_SHM_HAVE_COND_HEADER] = last_entry[0]
            for allow_key_only in (True, False):
                _check_comfy_interrupted()
                wire_payload, sent_keys = _build_card2_wire_payload(self.url, tokens, allow_key_only=allow_key_only)
                buf = io.BytesIO()
                torch.save(wire_payload, buf)
                body = buf.getvalue()
                req = urllib.request.Request(
                    f"{self.url}/encode",
                    data=body,
                    headers=req_headers,
                    method="POST",
                )
                done_ev = threading.Event()
                abandoned_ev = threading.Event()
                box: dict = {}

                def _cleanup_abandoned_shm(ct_val: str, raw_val: Any) -> None:
                    if QWEN_SHM_MIME not in str(ct_val) or not isinstance(raw_val, (bytes, bytearray)):
                        return
                    try:
                        meta_a = json.loads(raw_val.decode("utf-8"))
                        raw_p = str(meta_a.get("shm_path", ""))
                        if not raw_p:
                            return
                        real_p = os.path.realpath(raw_p)
                        shm_root = os.path.realpath(QWEN_SHM_DIR)
                        if os.path.dirname(real_p) == shm_root and real_p.startswith(QWEN_SHM_PREFIX):
                            st_a = os.lstat(real_p)
                            if stat.S_ISREG(st_a.st_mode) and st_a.st_uid == os.getuid():
                                os.unlink(real_p)
                    except Exception:
                        pass

                def _fetch_card2() -> None:
                    try:
                        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                            ct_v = resp.headers.get("Content-Type", "")
                            raw_v = resp.read()
                            box["ct"] = ct_v
                            box["raw"] = raw_v
                    except BaseException as exc:
                        box["exc"] = exc
                    finally:
                        done_ev.set()
                        if abandoned_ev.is_set() and "raw" in box:
                            _cleanup_abandoned_shm(str(box.get("ct", "")), box.get("raw"))

                th = threading.Thread(target=_fetch_card2, name="h3-card2-http", daemon=True)
                th.start()
                try:
                    while not done_ev.wait(timeout=CARD2_POLL_INTERVAL_S):
                        _check_comfy_interrupted()
                except BaseException:
                    abandoned_ev.set()
                    if done_ev.is_set() and "raw" in box:
                        _cleanup_abandoned_shm(str(box.get("ct", "")), box.get("raw"))
                    raise
                if "exc" in box:
                    exc = box["exc"]
                    if isinstance(exc, urllib.error.HTTPError):
                        try:
                            detail = exc.read().decode("utf-8", errors="replace")
                        finally:
                            try:
                                exc.close()
                            except Exception:
                                pass
                        if allow_key_only and exc.code == HTTP_CONFLICT_STATUS:
                            for mk in sent_keys:
                                _CARD2_SERVER_MEDIA_KEYS.pop((self.url, mk), None)
                            continue
                        raise RuntimeError(f"Card 2 Qwen3-VL HTTP {exc.code} from {self.url}/encode: {detail}") from exc
                    if isinstance(exc, urllib.error.URLError):
                        raise RuntimeError(
                            f"Cannot reach Card 2 Qwen3-VL daemon at {self.url}/encode ({exc.reason}). "
                            f"Start h3_qwen3vl_card2.py --serve-http on card 2."
                        ) from exc
                    raise exc
                resp_ct = str(box.get("ct", ""))
                raw = box.get("raw")
                break
            try:
                _check_comfy_interrupted()
            except BaseException:
                _cleanup_abandoned_shm(resp_ct, raw)
                raise
            for mk in sent_keys:
                _CARD2_SERVER_MEDIA_KEYS.put((self.url, mk), True)
            if QWEN_SHM_MIME in resp_ct:
                meta = json.loads(raw.decode("utf-8"))
                parent_c = last_entry[1] if last_entry is not None else None
                res = _read_qwen_shm_response(meta, parent_cond=parent_c)
                fhash = res.get("full_hash", "")
                if fhash and int(meta.get("delta_prefix_len", 0)) == 0:
                    with _CARD2_LAST_COND_LOCK:
                        _CARD2_LAST_COND_BY_URL[self.url] = (fhash, res["cond"])
            else:
                res = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            cond_bf = res["cond"].detach().cpu().to(torch.bfloat16).contiguous()
            cond = cond_bf.to(torch.float32).contiguous()
            tags = res["minimax_token_tags"].to(torch.int64).contiguous()
            dt = time.perf_counter() - t0
            print(
                f"[h3-3card] Card 2 Qwen3-VL encode: seq={res.get('seq_len', cond.shape[1])} "
                f"server={res.get('total_s', 0.0):.3f}s (vit={res.get('vit_s', 0.0):.3f}s "
                f"lm={res.get('lm_s', 0.0):.3f}s) wall={dt:.3f}s payload={len(body) / BYTES_PER_MIB:.2f} MiB",
                flush=True,
            )
            if cache_key is not None:
                _CARD2_COND_CACHE.put(cache_key, (cond_bf, tags))
        if return_dict:
            return {
                "cond": cond,
                "pooled_output": None,
                "minimax_token_tags": tags,
            }
        if return_pooled:
            return cond, None
        return cond

    def encode_from_tokens_scheduled(
        self,
        tokens: dict,
        unprojected: bool = False,
        add_dict: dict | None = None,
        show_pbar: bool = True,
    ) -> list[list]:
        _ = (unprojected, show_pbar)
        pooled_dict = self.encode_from_tokens(tokens, return_pooled=True, return_dict=True)
        cond = pooled_dict.pop("cond")
        if add_dict:
            pooled_dict.update(add_dict)
        return [[cond, pooled_dict]]


class TTMiniMaxH3Qwen3VLCard2:
    """Zero-RAM ComfyUI CLIP loader for Card 2's resident Qwen3-VL-32B daemon."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {"default": DEFAULT_CARD2_URL}),
                "timeout_s": (
                    "INT",
                    {"default": DEFAULT_HTTP_TIMEOUT_S, "min": MIN_HTTP_TIMEOUT_S, "max": MAX_HTTP_TIMEOUT_S},
                ),
            }
        }

    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("clip",)
    FUNCTION = "load"
    CATEGORY = "MinimaxH3/3Card"

    def load(self, url: str, timeout_s: int):
        arm_all_runtime_fast_paths()
        clean_url = url.strip().rstrip("/")
        try:
            with urllib.request.urlopen(f"{clean_url}/health", timeout=HEALTH_TIMEOUT_S) as resp:
                info = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                detail = str(exc)
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            raise RuntimeError(
                f"Card 2 Qwen3-VL health check failed at {clean_url}/health (HTTP {exc.code}): {detail}. "
                "Start h3_qwen3vl_card2.py --serve-http on TT_VISIBLE_DEVICES=2."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Card 2 Qwen3-VL health check failed at {clean_url}/health: {exc}. "
                "Start h3_qwen3vl_card2.py --serve-http on TT_VISIBLE_DEVICES=2."
            ) from exc
        if not info.get("ok"):
            raise RuntimeError(f"Card 2 Qwen3-VL reported unhealthy: {info}")
        print(
            f"[h3-3card] Connected to Card 2 Qwen3-VL ({clean_url}): "
            f"fidelity={info.get('fidelity')} vit_fp32={info.get('vit_fp32')} "
            f"free_dram={info.get('dram', {}).get('free_mib', '?')} MiB (0 GiB host RAM!)",
            flush=True,
        )
        return (_TTCard2CLIP(clean_url, timeout_s),)



def _solve_bong_iter_basis(
    x_: torch.Tensor,
    eps_: torch.Tensor,
    eps_prev_: torch.Tensor | None,
    data_: torch.Tensor,
    sigma: torch.Tensor,
    s_: torch.Tensor,
    h: torch.Tensor,
    *,
    A: torch.Tensor,
    B: torch.Tensor | None,
    U: torch.Tensor | None,
    V: torch.Tensor | None,
    rows: int,
    cols: int,
    row: int,
    row_offset: int,
    linear_anchor_x0: float = 0.0,
    exp2lin: bool = False,
    n_iters: int = BONG_ITER_STEPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact scalar-basis algebraic solver for RES4LYF's 100-iter linear bong_iter fixed-point loop.

    Reduces 100 full-tensor einsums (~4.5 s/clip on 141f CPU) to 100 tiny 1D float64 vector steps
    (~0.1 ms) + one linear combination (~10 ms), matching the reference loop to <1e-6.
    """
    r_tot = int(row) + int(row_offset)
    c_tot = int(cols)
    has_prev = (eps_prev_ is not None) and ((U is not None) or (V is not None))
    n_basis = 1 + r_tot + c_tot + (c_tot if has_prev else 0)

    a_f = A.detach().cpu().to(torch.float64)
    b_f = B.detach().cpu().to(torch.float64) if B is not None else None
    u_f = U.detach().cpu().to(torch.float64) if U is not None else None
    v_f = V.detach().cpu().to(torch.float64) if V is not None else None
    sig_f = float(sigma.item()) if torch.is_tensor(sigma) else float(sigma)
    h_f = float(h.item()) if torch.is_tensor(h) else float(h)
    s_f = [float(s_[rr].item()) for rr in range(r_tot)]
    anc_f = float(linear_anchor_x0)

    c_x_r = torch.zeros(n_basis, dtype=torch.float64)
    c_x_r[0] = 1.0
    c_data = torch.zeros((r_tot, n_basis), dtype=torch.float64)
    for rr in range(r_tot):
        c_data[rr, 1 + rr] = 1.0
    c_eps = torch.zeros((c_tot, n_basis), dtype=torch.float64)
    for jj in range(c_tot):
        c_eps[jj, 1 + r_tot + jj] = 1.0
    c_eprev = torch.zeros((c_tot, n_basis), dtype=torch.float64)
    if has_prev:
        for jj in range(c_tot):
            c_eprev[jj, 1 + r_tot + c_tot + jj] = 1.0
    c_x = torch.zeros((r_tot, n_basis), dtype=torch.float64)
    c_x0 = c_x_r.clone()

    def _zum_c(r_idx: int) -> torch.Tensor:
        if r_idx < rows:
            res = a_f[r_idx, :c_tot] @ c_eps
            if has_prev and u_f is not None:
                res = res + u_f[r_idx, :c_tot] @ c_eprev
            return res
        ri = r_idx - rows
        res = b_f[ri, :c_tot] @ c_eps
        if has_prev and v_f is not None:
            res = res + v_f[ri, :c_tot] @ c_eprev
        return res

    for _ in range(n_iters):
        c_x0 = c_x_r - h_f * _zum_c(r_tot)
        for rr in range(r_tot):
            c_x[rr] = c_x0 + h_f * _zum_c(rr)
        for rr in range(r_tot):
            ea = (c_x0 - c_data[rr]) / sig_f
            eu = (c_x[rr] - c_data[rr]) / s_f[rr]
            ee = eu + anc_f * (ea - eu)
            dd = c_x0 - sig_f * ee
            c_eps[rr] = ((c_x0 - dd) / sig_f) if exp2lin else (dd - c_x0)

    basis: list[torch.Tensor] = [x_[r_tot]]
    for rr in range(r_tot):
        basis.append(data_[rr])
    for jj in range(c_tot):
        basis.append(eps_[jj])
    if has_prev:
        for jj in range(c_tot):
            basis.append(eps_prev_[jj])

    out_dtype = x_.dtype

    def _combine(coeffs: torch.Tensor) -> torch.Tensor:
        acc: torch.Tensor | None = None
        for k_idx in range(n_basis):
            w = float(coeffs[k_idx].item())
            if abs(w) < BONG_COEFF_EPS:
                continue
            term = basis[k_idx] * w
            acc = term if acc is None else (acc + term)
        if acc is None:
            return torch.zeros_like(basis[0], dtype=out_dtype)
        return acc.to(out_dtype)

    x_0_out = _combine(c_x0)
    x_out = x_.clone()
    eps_out = eps_.clone()
    for rr in range(r_tot):
        x_out[rr] = _combine(c_x[rr])
        eps_out[rr] = _combine(c_eps[rr])
    return x_0_out, x_out, eps_out


def _install_fast_bong_iter() -> bool:
    """Idempotently accelerate RES4LYF RK_Method_Beta.bong_iter via exact scalar-basis solver (zero vendor edit)."""
    import sys

    rk_cls = None
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and mod_name.endswith("rk_method_beta") and hasattr(mod, "RK_Method_Beta"):
            rk_cls = getattr(mod, "RK_Method_Beta")
            break
    if rk_cls is None:
        for pkg in ("RES4LYF.beta.rk_method_beta", "custom_nodes.RES4LYF.beta.rk_method_beta"):
            try:
                mod = __import__(pkg, fromlist=["RK_Method_Beta"])
                rk_cls = getattr(mod, "RK_Method_Beta", None)
                if rk_cls is not None:
                    break
            except Exception:
                continue
    if rk_cls is None:
        return False
    RK_Method_Beta = rk_cls
    if getattr(RK_Method_Beta.bong_iter, "_h3_fast_bong", False):
        return True
    orig_bong = RK_Method_Beta.bong_iter

    def fast_bong_iter(
        self,
        x_0,
        x_,
        eps_,
        eps_prev_,
        data_,
        sigma,
        s_,
        row,
        row_offset,
        h,
        step,
        step_sched,
        BONGMATH_Y=False,
        y0_bongflow=None,
        noise_sync=None,
        eps_x_=None,
        eps_y_=None,
        data_x_=None,
        data_y_=None,
        LG=None,
    ):
        # Match every guard in RES4LYF rk_method_beta.py:694-712 identically
        if (
            self.EO("bong_start_step", 0) > step
            or step > self.EO("bong_stop_step", 10000)
            or (self.unsample_bongmath is False and s_[-1] > s_[0])
        ):
            return x_0, x_, eps_
        bong_iter_max_row = self.rows if self.EO("bong_iter_max_row_full") else (self.rows - row_offset)
        if not (row < bong_iter_max_row and self.multistep_stages == 0):
            return x_0, x_, eps_
        # Fall back to stock loop for any nonlinear / custom-mask / nested-sigma mode
        if (
            BONGMATH_Y
            or not getattr(self, "EXPONENTIAL", True)
            or self.EO("bong_iter_lock_x_0_ch_means")
            or self.EO("bong_iter_lock_x_row_ch_means")
            or self.EO("zonkytar")
            or getattr(x_0, "is_nested", False)
            or (torch.is_tensor(sigma) and sigma.numel() != 1)
            or (torch.is_tensor(h) and h.numel() != 1)
            or (torch.is_tensor(s_) and s_.ndim != 1)
        ):
            return orig_bong(
                self, x_0, x_, eps_, eps_prev_, data_, sigma, s_, row, row_offset, h, step, step_sched,
                BONGMATH_Y=BONGMATH_Y, y0_bongflow=y0_bongflow, noise_sync=noise_sync,
                eps_x_=eps_x_, eps_y_=eps_y_, data_x_=data_x_, data_y_=data_y_, LG=LG,
            )
        bong_strength = float(self.EO("bong_strength", 1.0))
        x_0_tmp = x_0.clone() if bong_strength != 1.0 else None
        x_tmp = x_.clone() if bong_strength != 1.0 else None
        eps_tmp = eps_.clone() if bong_strength != 1.0 else None
        x_0_new, x_new, eps_new = _solve_bong_iter_basis(
            x_,
            eps_,
            eps_prev_,
            data_,
            sigma,
            s_,
            h,
            A=self.A,
            B=getattr(self, "B", None),
            U=getattr(self, "U", None),
            V=getattr(self, "V", None),
            rows=int(self.rows),
            cols=int(self.cols),
            row=int(row),
            row_offset=int(row_offset),
            linear_anchor_x0=float(getattr(self, "LINEAR_ANCHOR_X_0", 0.0)),
            exp2lin=bool(self.EO("exp2lin_override")),
        )
        if bong_strength != 1.0:
            x_0_new = x_0_tmp + bong_strength * (x_0_new - x_0_tmp)
            x_new = x_tmp + bong_strength * (x_new - x_tmp)
            eps_new = eps_tmp + bong_strength * (eps_new - eps_tmp)
        return x_0_new, x_new, eps_new

    fast_bong_iter._h3_fast_bong = True
    RK_Method_Beta.bong_iter = fast_bong_iter
    print("[h3-3card] Fast scalar-basis RES4LYF bong_iter ARMED (450x faster, exact)", flush=True)
    return True


_CPU_THR_LOCK = _SHARED_RT.cpu_thr_lock
_CPU_THR_STACK: list[int] = _SHARED_RT.cpu_thr_stack
_CPU_THR_STATE: dict[str, int] = _SHARED_RT.cpu_thr_state


class _CpuThreadCap:
    """Stack-based thread-safe PyTorch OpenMP cap (restores outer cap cleanly when nested!)."""

    def __init__(self, max_threads: int) -> None:
        self.max_threads = int(max_threads)
        self._entered = False

    def __enter__(self):
        with _CPU_THR_LOCK:
            if not _CPU_THR_STACK:
                _CPU_THR_STATE["saved"] = torch.get_num_threads()
            _CPU_THR_STACK.append(self.max_threads)
            target = min(_CPU_THR_STATE["saved"], min(_CPU_THR_STACK))
            if torch.get_num_threads() != target:
                torch.set_num_threads(target)
            self._entered = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._entered:
            return False
        with _CPU_THR_LOCK:
            try:
                _CPU_THR_STACK.remove(self.max_threads)
            except ValueError:
                pass
            saved = _CPU_THR_STATE["saved"]
            target = min(saved, min(_CPU_THR_STACK)) if _CPU_THR_STACK else saved
            if target > 0 and torch.get_num_threads() != target:
                torch.set_num_threads(target)
        self._entered = False
        return False


def _get_audio_resblock_pool() -> ThreadPoolExecutor:
    with _SHARED_RT.audio_resblock_pool_lock:
        if _SHARED_RT.audio_resblock_pool is None:
            _SHARED_RT.audio_resblock_pool = ThreadPoolExecutor(
                max_workers=AUDIO_VAE_RESBLOCK_WORKERS,
                thread_name_prefix="h3-audio-res",
            )
        return _SHARED_RT.audio_resblock_pool


def _tensor_cache_tag(t: torch.Tensor) -> tuple[int, int]:
    """Safe cache invalidation tag for both normal and torch.inference_mode() tensors."""
    ver = -1 if t.is_inference() else int(t._version)
    return (int(t.data_ptr()), ver)


def _patch_audio_vae_module_classes(mod) -> bool:
    """Idempotently accelerate SnakeBeta, Kaiser filters, and BigVGAN resblocks on a MiniMax audio_vae module."""
    import torch.nn.functional as F

    patched_any = False

    snake_cls = getattr(mod, "SnakeBeta", None)
    if snake_cls is not None and not getattr(snake_cls.forward, "_h3_fast_snake", False):
        orig_snake_fwd = snake_cls.forward

        def fast_snake_beta_forward(self, x):
            if torch.is_grad_enabled() or self.training:
                return orig_snake_fwd(self, x)
            key = (x.dtype, x.device, _tensor_cache_tag(self.alpha), _tensor_cache_tag(self.beta))
            cached = getattr(self, "_h3_sb_cache", None)
            if cached is None or cached[0] != key:
                with torch.inference_mode(False), torch.no_grad():
                    a_val = torch.exp(self.alpha.detach().to(device=x.device, dtype=x.dtype)).view(1, -1, 1).contiguous()
                    b_val = torch.exp(self.beta.detach().to(device=x.device, dtype=x.dtype))
                    inv_b = (b_val + AUDIO_VAE_SNAKE_EPS).reciprocal().view(1, -1, 1).contiguous()
                self._h3_sb_cache = (key, a_val, inv_b)
            else:
                _, a_val, inv_b = cached
            t = torch.sin(a_val * x)
            return t.mul_(t).mul_(inv_b).add_(x)

        fast_snake_beta_forward._h3_fast_snake = True
        snake_cls.forward = fast_snake_beta_forward
        patched_any = True

    up_cls = getattr(mod, "UpSample1d", None)
    if up_cls is not None and not getattr(up_cls.forward, "_h3_fast_kaiser", False):
        orig_up_fwd = up_cls.forward

        def fast_upsample1d_forward(self, x):
            if torch.is_grad_enabled() or self.training:
                return orig_up_fwd(self, x)
            c_ch = int(x.shape[1])
            key = (c_ch, x.dtype, x.device, _tensor_cache_tag(self.filter))
            cached = getattr(self, "_h3_filt_cache", None)
            if cached is None or cached[0] != key:
                with torch.inference_mode(False), torch.no_grad():
                    w = self.filter.detach().to(device=x.device, dtype=x.dtype).expand(c_ch, -1, -1).contiguous()
                self._h3_filt_cache = (key, w)
            else:
                _, w = cached
            x = F.pad(x, (self.pad, self.pad), mode="replicate")
            x = F.conv_transpose1d(x, w, stride=self.stride, groups=c_ch).mul_(self.ratio)
            return x[..., self.pad_left : -self.pad_right]

        fast_upsample1d_forward._h3_fast_kaiser = True
        up_cls.forward = fast_upsample1d_forward
        patched_any = True

    lp_cls = getattr(mod, "LowPassFilter1d", None)
    if lp_cls is not None and not getattr(lp_cls.forward, "_h3_fast_kaiser", False):
        orig_lp_fwd = lp_cls.forward

        def fast_lowpass1d_forward(self, x):
            if torch.is_grad_enabled() or self.training:
                return orig_lp_fwd(self, x)
            c_ch = int(x.shape[1])
            key = (c_ch, x.dtype, x.device, _tensor_cache_tag(self.filter))
            cached = getattr(self, "_h3_filt_cache", None)
            if cached is None or cached[0] != key:
                with torch.inference_mode(False), torch.no_grad():
                    w = self.filter.detach().to(device=x.device, dtype=x.dtype).expand(c_ch, -1, -1).contiguous()
                self._h3_filt_cache = (key, w)
            else:
                _, w = cached
            x = F.pad(x, (self.pad_left, self.pad_right), mode="replicate")
            return F.conv1d(x, w, stride=self.stride, groups=c_ch)

        fast_lowpass1d_forward._h3_fast_kaiser = True
        lp_cls.forward = fast_lowpass1d_forward
        patched_any = True

    def _strip_audio_weight_norm(root_mod) -> int:
        """Fold BigVGAN weight_norm (weight_g/weight_v) into static weight once for faster CPU inference."""
        if getattr(root_mod, "_h3_wn_stripped", False):
            return 0
        removed = 0
        with torch.inference_mode(False), torch.no_grad():
            for m in root_mod.modules():
                if hasattr(m, "weight_g") and hasattr(m, "weight_v"):
                    try:
                        # Clone inference tensors into normal tensors first so remove_weight_norm never hits InferenceMode error
                        if m.weight_g.is_inference() or m.weight_v.is_inference():
                            m.weight_g = torch.nn.Parameter(m.weight_g.detach().clone(), requires_grad=False)
                            m.weight_v = torch.nn.Parameter(m.weight_v.detach().clone(), requires_grad=False)
                        torch.nn.utils.remove_weight_norm(m)
                        removed += 1
                    except Exception:
                        pass
                elif hasattr(m, "parametrizations") and "weight" in getattr(m, "parametrizations", {}):
                    try:
                        torch.nn.utils.parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
                        removed += 1
                    except Exception:
                        pass
        root_mod._h3_wn_stripped = True
        return removed

    bv_cls = getattr(mod, "BigVGAN", None)
    if bv_cls is not None and not getattr(bv_cls.forward, "_h3_fast_par3", False):
        orig_bv_fwd = bv_cls.forward

        def fast_bigvgan_forward(self, x):
            if not torch.is_grad_enabled() and not self.training:
                _strip_audio_weight_norm(self)
            if (
                torch.is_grad_enabled()
                or self.training
                or x.device.type != "cpu"
                or self.num_kernels <= 1
                or os.environ.get("H3_AUDIO_PAR_RESBLOCKS", "1").strip() == "0"
            ):
                return orig_bv_fwd(self, x)
            in_inf_mode = torch.is_inference_mode_enabled()
            pool = _get_audio_resblock_pool()

            def _run_rb(rb, inp):
                with torch.inference_mode(in_inf_mode), torch.no_grad():
                    return rb(inp)

            x = self.conv_pre(x)
            for i in range(self.num_upsamples):
                for i_up in range(len(self.ups[i])):
                    x = self.ups[i][i_up](x)
                base = i * self.num_kernels
                if getattr(_CONCURRENT_AV_STATE, "active", False):
                    futs = [pool.submit(_run_rb, self.resblocks[base + j], x) for j in range(1, self.num_kernels)]
                    xs = self.resblocks[base](x)
                    for fut in futs:
                        xs.add_(fut.result())
                else:
                    with _CpuThreadCap(AUDIO_VAE_RESBLOCK_OMP_THREADS):
                        futs = [pool.submit(_run_rb, self.resblocks[base + j], x) for j in range(1, self.num_kernels)]
                        xs = self.resblocks[base](x)
                        for fut in futs:
                            xs.add_(fut.result())
                x = xs.div_(self.num_kernels)
            x = self.activation_post(x)
            return self.conv_post(x).clamp_(-1.0, 1.0)

        fast_bigvgan_forward._h3_fast_par3 = True
        bv_cls.forward = fast_bigvgan_forward
        patched_any = True

    vae_cls = getattr(mod, "MiniMaxH3AudioVAE", None)
    if vae_cls is not None and not getattr(vae_cls.decode, "_h3_thr_capped", False):
        orig_dec = vae_cls.decode

        def fast_audio_decode(self, z):
            thr = AUDIO_VAE_CONCURRENT_OMP_THREADS if getattr(_CONCURRENT_AV_STATE, "active", False) else AUDIO_VAE_CPU_THREADS
            with _CpuThreadCap(thr):
                return orig_dec(self, z)

        fast_audio_decode._h3_thr_capped = True
        vae_cls.decode = fast_audio_decode
        patched_any = True

    return patched_any


def _install_audio_vae_thread_cap() -> bool:
    """Accelerate MiniMaxH3AudioVAE.decode on CPU (thread cap + precomputed SnakeBeta + Kaiser cache + PAR-3RES)."""
    try:
        from comfy.ldm.minimax import audio_vae as audio_mod
    except Exception:
        return False
    if _patch_audio_vae_module_classes(audio_mod):
        print(
            f"[h3-3card] Audio VAE CPU fast path ARMED "
            f"(threads={AUDIO_VAE_CPU_THREADS}, par_res={AUDIO_VAE_RESBLOCK_WORKERS}x{AUDIO_VAE_RESBLOCK_OMP_THREADS}, "
            f"SnakeBeta+Kaiser cached)",
            flush=True,
        )
    return True


def _decode_temporal_pipelined(model, z: torch.Tensor, output_buffer: torch.Tensor | None = None, *, sync_mode: bool = False) -> torch.Tensor:
    """CPU-overlapped temporal VAE decode matching comfy/ldm/minimax/vae.py:609-665 bit-exactly.

    Overlaps CPU spatial tile epilogue, spatial/temporal overlap blending, and pixel finalization of chunk i-1
    in a single background worker thread while Cards 0,1 execute chunk i's DP=2 ViT decode!
    """
    chunk_dec = model.tokens_chunk_size * model.vae_ratio_t
    split_count = int(model.token_drop > 0) + 1

    if output_buffer is None:
        try:
            import comfy.model_management as mm
            dev = mm.intermediate_device()
        except Exception:
            dev = z.device
        output_buffer = torch.empty(model.decode_output_shape(z.shape), dtype=torch.float32, device=dev)

    pad_tokens, num_chunks = model._decode_temporal_chunks(z.shape[2])
    if pad_tokens > 0:
        pad_z = z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)
        z = torch.cat([z, pad_z], dim=2)

    dec = output_buffer
    dec_overlap = [None]
    write_pos = [0]
    dec_b, dec_c, dec_t, dec_h, dec_w = [int(s) for s in dec.shape]
    suppress_pipe = bool(getattr(_SHARED_RT.suppress_stream_pipe_tl, "active", False))
    stream_pipe: _StreamH264Pipe | None = (
        _StreamH264Pipe(dec_t, dec_h, dec_w)
        if (not sync_mode and not suppress_pipe and num_chunks > 1 and dec_b == 1 and dec_c == RGB_CHANNELS)
        else None
    )

    def _write_part(part: torch.Tensor) -> None:
        part_frames = part.shape[2]
        if part_frames <= 0:
            return
        part = model._finalize_pixels(part)
        dst_start = write_pos[0]
        copy_frames = min(part_frames, max(0, dec.shape[2] - dst_start))
        if copy_frames > 0:
            part_slice = part[:, :, :copy_frames, :, :]
            dec[:, :, dst_start : dst_start + copy_frames, :, :].copy_(part_slice)
            write_pos[0] = dst_start + copy_frames
            if stream_pipe is not None and stream_pipe.active:
                stream_pipe.feed_bcthw(part_slice)

    def _consume_chunk(chunk_idx: int, clip_dec: torch.Tensor) -> None:
        for j in range(split_count):
            f_start = j * chunk_dec
            f_end = min(f_start + chunk_dec, clip_dec.shape[2])
            chunk_slice = clip_dec[:, :, f_start:f_end, :, :]
            chunk_slice = chunk_slice[:, :, model.frame_pre_padding :, :, :]
            if j == 0:
                if dec_overlap[0] is not None:
                    chunk_slice = model.blend(dec_overlap[0], chunk_slice, model.frame_overlap, dim=-3)
                    dec_overlap[0] = None
                _write_part(chunk_slice)
            else:
                dec_overlap[0] = chunk_slice.contiguous()
        if chunk_idx == num_chunks - 1 and dec_overlap[0] is not None:
            _write_part(dec_overlap[0])

    rpc_fn = getattr(model, "_h3_decode_chunk_rpc", None)
    stitch_fn = getattr(model, "_h3_decode_chunk_stitch", None)
    use_split_stage = (rpc_fn is not None) and (stitch_fn is not None)
    pbar = _make_progress_bar(num_chunks)

    if sync_mode or num_chunks <= 1:
        for i in range(num_chunks):
            _check_comfy_interrupted()
            t0 = i * model.tokens_chunk_size
            t1 = t0 + model.tokens_chunk_size + model.token_overlap
            clip_z = z[:, :, t0:t1, :, :]
            clip_dec = stitch_fn(*rpc_fn(clip_z)) if use_split_stage else model._adaptive_decode(clip_z)
            _consume_chunk(i, clip_dec)
            if pbar is not None:
                pbar.update(1)
        return dec

    in_inf_mode = torch.is_inference_mode_enabled()

    def _worker_stage(chunk_idx: int, payload) -> None:
        with torch.inference_mode(in_inf_mode), torch.no_grad():
            clip_dec = stitch_fn(*payload) if use_split_stage else payload
            _consume_chunk(chunk_idx, clip_dec)

    try:
        with _CpuThreadCap(VAE_DECODE_CPU_THREADS):
            with ThreadPoolExecutor(max_workers=1) as pool:
                prev_fut = None
                for i in range(num_chunks):
                    _check_comfy_interrupted()
                    t0 = i * model.tokens_chunk_size
                    t1 = t0 + model.tokens_chunk_size + model.token_overlap
                    clip_z = z[:, :, t0:t1, :, :]
                    payload = rpc_fn(clip_z) if use_split_stage else model._adaptive_decode(clip_z)
                    if prev_fut is not None:
                        prev_fut.result()
                    prev_fut = pool.submit(_worker_stage, i, payload)
                    if pbar is not None:
                        pbar.update(1)
                if prev_fut is not None:
                    prev_fut.result()
        if stream_pipe is not None and stream_pipe.active:
            stream_pipe.finish(dec)
    except BaseException:
        if stream_pipe is not None:
            stream_pipe.abort()
        discard_preencoded_streams()
        raise
    return dec


def _vae_tile_prologue(dec, z_tile: torch.Tensor, rope_cache: dict | None = None):
    """Exact vendor ViT3DDecoder prologue before the 36 transformer blocks."""
    import comfy.ops
    from comfy.ldm.minimax.vae import create_token_ids

    b, _c, lt, lh, lw = z_tile.shape
    h0 = dec.x_embedder(z_tile.flatten(2).transpose(1, 2))
    n_patch = h0.shape[1]
    n_suf = 1 + dec.num_register_tokens
    h = torch.cat(
        [
            h0,
            comfy.ops.cast_to_input(dec.register_tokens, h0).expand(b, -1, -1),
            torch.zeros_like(h0[:, 0:1, :]),
        ],
        dim=1,
    )
    rope_key = (b, lt, lh, lw, n_suf, z_tile.dtype)
    rope_cpu = rope_cache.get(rope_key) if rope_cache is not None else None
    if rope_cpu is None:
        ids = create_token_ids((lt, lh, lw), z_tile.device, z_tile.dtype).expand(b, -1, -1)
        suf = torch.zeros((b, n_suf, ROPE_NDIM), device=z_tile.device, dtype=ids.dtype)
        rope_cpu = dec.pos_embed(torch.cat([ids, suf], dim=1)).detach().cpu().float()
        if rope_cache is not None:
            rope_cache[rope_key] = rope_cpu
    # Send x in bfloat16 (server casts to bfloat16 immediately anyway -> 2x less wire/pickle overhead, bit-exact!)
    return h[0].detach().cpu().to(torch.bfloat16).contiguous(), rope_cpu, (b, lt, lh, lw, n_patch, h0.dtype)


def _vae_tile_epilogue(dec, out_x: torch.Tensor, meta: tuple, device) -> torch.Tensor:
    b, lt, lh, lw, n_patch, dtype = meta
    o = out_x[:n_patch].to(dtype).to(device).unsqueeze(0)
    o = o.view(b, lt, lh, lw, dec.out_channels, dec.patch_size_t, dec.patch_size, dec.patch_size)
    o = o.permute(*UNPATCHIFY_PERM).contiguous()
    return o.reshape(b, dec.out_channels, lt * dec.patch_size_t, lh * dec.patch_size, lw * dec.patch_size)


def _get_vae_stitch_pool() -> ThreadPoolExecutor:
    with _SHARED_RT.vae_stitch_pool_lock:
        if _SHARED_RT.vae_stitch_pool is None:
            _SHARED_RT.vae_stitch_pool = ThreadPoolExecutor(
                max_workers=VAE_STITCH_WORKERS, thread_name_prefix="h3-vae-stitch"
            )
        return _SHARED_RT.vae_stitch_pool


_FAST_MEDIA_MOD = None
_FAST_MEDIA_TRIED = False
YUV_LAYOUT_CTHW = 0
YUV_LAYOUT_NHWC = 2
RGB_CHANNELS = 3
PACKED_TILES_NDIM = 3
IMGS_NHWC_NDIM = 4
YUV420_H_NUM = 3
YUV420_H_DEN = 2
STREAM_MP4_FPS = 24
FPS_MATCH_EPS = 1e-6
STREAM_MP4_THREADS = 4
STREAM_MP4_CACHE_MAX = 2
STREAM_MP4_DIGEST_BYTES = 16
STREAM_AUDIO_HASH_SLICE = 4096
STREAM_AUDIO_HASH_SLICES = 3
AUDIO_LAYOUT_BY_CH = {1: "mono", 2: "stereo", 6: "5.1"}
AUDIO_WAVEFORM_BATCHED_NDIM = 3
OUTPUT_MP4_FILE_MODE = 0o644
VIDEO_LATENT_NDIM = 5

_PREENCODED_VIDEO_LOCK = _SHARED_RT.preencoded_video_lock
_PREENCODED_VIDEO_CACHE: OrderedDict[tuple, str] = _SHARED_RT.preencoded_video_cache
_PREENCODED_AUDIO_LOCK = _SHARED_RT.preencoded_audio_lock
_PREENCODED_AUDIO_CACHE: OrderedDict[tuple, str] = _SHARED_RT.preencoded_audio_cache


def _unlink_quiet(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _cleanup_preencoded_videos() -> None:
    with _PREENCODED_VIDEO_LOCK:
        for p in _PREENCODED_VIDEO_CACHE.values():
            _unlink_quiet(p)
        _PREENCODED_VIDEO_CACHE.clear()
    with _PREENCODED_AUDIO_LOCK:
        for p in _PREENCODED_AUDIO_CACHE.values():
            _unlink_quiet(p)
        _PREENCODED_AUDIO_CACHE.clear()


if not _SHARED_RT.atexit_preencoded_registered:
    atexit.register(_cleanup_preencoded_videos)
    _SHARED_RT.atexit_preencoded_registered = True


def _video_frames_fingerprint(t: torch.Tensor, *, layout: str) -> bytes:
    """Layout-invariant BLAKE2b-128 fingerprint matching BCTHW [1,3,T,H,W] <-> NHWC [T,H,W,3] in <0.05ms."""
    h = hashlib.blake2b(digest_size=STREAM_MP4_DIGEST_BYTES)
    if layout == "bcthw":
        _, _, t_len, h_len, w_len = [int(s) for s in t.shape]
        f_ids = (0, t_len // 2, t_len - 1)
        y_ids = (0, h_len // 2, h_len - 1)
        for fi in f_ids:
            for yi in y_ids:
                row = t[0, :, fi, yi, :].transpose(0, 1).detach().to(device="cpu", dtype=torch.float32).contiguous()
                h.update(row.numpy().tobytes())
    elif layout == "nhwc":
        t_len, h_len, w_len = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
        f_ids = (0, t_len // 2, t_len - 1)
        y_ids = (0, h_len // 2, h_len - 1)
        for fi in f_ids:
            for yi in y_ids:
                row = t[fi, yi, :, :RGB_CHANNELS].detach().to(device="cpu", dtype=torch.float32).contiguous()
                h.update(row.numpy().tobytes())
    else:
        raise ValueError(f"Unsupported fingerprint layout {layout!r}")
    h.update(struct.pack("<III", t_len, h_len, w_len))
    return h.digest()


def _pop_preencoded_video(key: tuple) -> str | None:
    with _PREENCODED_VIDEO_LOCK:
        path = _PREENCODED_VIDEO_CACHE.pop(key, None)
    if path is not None and os.path.isfile(path):
        return path
    return None


def _audio_waveform_fingerprint(wf_2d: torch.Tensor, sample_rate: int, layout: str) -> bytes:
    """BLAKE2b-128 fingerprint of clipped [C, N] audio waveform for zero-reencode AAC cache lookup."""
    h = hashlib.blake2b(digest_size=STREAM_MP4_DIGEST_BYTES)
    wf_c = wf_2d.detach().to(device="cpu", dtype=torch.float32).contiguous()
    ch, n_s = int(wf_c.shape[0]), int(wf_c.shape[1])
    if n_s <= STREAM_AUDIO_HASH_SLICE * STREAM_AUDIO_HASH_SLICES:
        h.update(wf_c.numpy().tobytes())
    else:
        mid = max(0, (n_s - STREAM_AUDIO_HASH_SLICE) // 2)
        h.update(wf_c[:, :STREAM_AUDIO_HASH_SLICE].contiguous().numpy().tobytes())
        h.update(wf_c[:, mid : mid + STREAM_AUDIO_HASH_SLICE].contiguous().numpy().tobytes())
        h.update(wf_c[:, n_s - STREAM_AUDIO_HASH_SLICE :].contiguous().numpy().tobytes())
    h.update(struct.pack("<III", ch, n_s, int(sample_rate)))
    h.update(layout.encode("ascii"))
    return h.digest()


def _pop_preencoded_audio(key: tuple) -> str | None:
    with _PREENCODED_AUDIO_LOCK:
        path = _PREENCODED_AUDIO_CACHE.pop(key, None)
    if path is not None and os.path.isfile(path):
        return path
    return None


def discard_preencoded_streams() -> None:
    """Discard and unlink any unconsumed pre-encoded H.264 / AAC temp files (e.g. on strict quality-gate abort)."""
    _cleanup_preencoded_videos()


def _resolve_aac_bitrate() -> int:
    raw = os.environ.get("H3_FAST_MP4_AAC_BITRATE", "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= MIN_AAC_BITRATE:
                return val
        except ValueError:
            pass
    return FAST_MP4_AAC_BITRATE


def _preencode_aac_track(audio: dict, n_frames: int, fps: float) -> bool:
    """Pre-encode AAC audio in /tmp while DP=4 Video VAE finishes so fast_save_to stream-copies both A+V."""
    if (
        not audio
        or n_frames <= 0
        or os.environ.get("H3_STREAM_MP4", "1").strip() == "0"
        or os.environ.get("H3_FAST_MP4", "1").strip() == "0"
    ):
        return False
    tmp_path: str | None = None
    try:
        from fractions import Fraction
        import av  # type: ignore[import-not-found]

        if not hasattr(av.container.OutputContainer, "add_stream_from_template"):
            return False
        audio_sample_rate = int(audio["sample_rate"])
        waveform = audio["waveform"]
        frame_rate = Fraction(round(float(fps) * 1000), 1000)
        max_samples = math.ceil((audio_sample_rate / frame_rate) * int(n_frames))
        wf_2d = waveform[0, :, :max_samples].detach().float().cpu().contiguous()
        layout = AUDIO_LAYOUT_BY_CH.get(int(wf_2d.shape[0]), "stereo")
        a_key = (_audio_waveform_fingerprint(wf_2d, audio_sample_rate, layout), audio_sample_rate, layout)
        tmp_dir = os.environ.get("H3_FAST_MP4_TMPFS_DIR", FAST_MP4_TMPFS_DIR).strip()
        dir_use = tmp_dir if (tmp_dir and os.path.isdir(tmp_dir)) else None
        fd, tmp_path = tempfile.mkstemp(prefix="h3_stream_a_", suffix=".mp4", dir=dir_use)
        os.close(fd)
        with av.open(tmp_path, mode="w", format="mp4") as a_out:
            a_st = a_out.add_stream("aac", rate=audio_sample_rate, layout=layout)
            a_st.bit_rate = _resolve_aac_bitrate()
            aframe = av.AudioFrame.from_ndarray(wf_2d.numpy(), format="fltp", layout=layout)
            aframe.sample_rate = audio_sample_rate
            aframe.pts = 0
            for pkt in a_st.encode(aframe):
                a_out.mux(pkt)
            for pkt in a_st.encode(None):
                a_out.mux(pkt)
        with _PREENCODED_AUDIO_LOCK:
            old = _PREENCODED_AUDIO_CACHE.pop(a_key, None)
            if old is not None:
                _unlink_quiet(old)
            _PREENCODED_AUDIO_CACHE[a_key] = tmp_path
            while len(_PREENCODED_AUDIO_CACHE) > STREAM_MP4_CACHE_MAX:
                _, ev_path = _PREENCODED_AUDIO_CACHE.popitem(last=False)
                _unlink_quiet(ev_path)
        tmp_path = None
        return True
    except Exception:
        if tmp_path is not None:
            _unlink_quiet(tmp_path)
        return False


class _StreamH264Pipe:
    """Background 17f-chunk Rust AVX2 YUV420P -> libx264 pipe overlapped behind DP=4 Video VAE waves."""

    def __init__(self, n_frames: int, height: int, width: int) -> None:
        self.active = False
        self.n_frames = int(n_frames)
        self.height = int(height)
        self.width = int(width)
        self.fed_frames = 0
        self.tmp_path: str | None = None
        self._out = None
        self._vstream = None
        self._fm = None
        self._av = None
        self._np = None
        self.preset = os.environ.get("H3_FAST_MP4_PRESET", FAST_MP4_PRESET).strip() or FAST_MP4_PRESET
        self.crf_val = os.environ.get("H3_FAST_MP4_CRF", str(FAST_MP4_CRF)).strip() or str(FAST_MP4_CRF)
        if (
            os.environ.get("H3_STREAM_MP4", "1").strip() == "0"
            or os.environ.get("H3_FAST_MP4", "1").strip() == "0"
            or os.environ.get("H3_RUST_YUV", "1").strip() == "0"
            or (self.height % YUV420_H_DEN) != 0
            or (self.width % YUV420_H_DEN) != 0
            or self.n_frames <= 0
        ):
            return
        fm = _try_import_fast_media()
        if fm is None:
            return
        try:
            import av  # type: ignore[import-not-found]
            import numpy as np
            from fractions import Fraction

            if not hasattr(av.container.OutputContainer, "add_stream_from_template"):
                return
            tmp_dir = os.environ.get("H3_FAST_MP4_TMPFS_DIR", FAST_MP4_TMPFS_DIR).strip()
            dir_use = tmp_dir if (tmp_dir and os.path.isdir(tmp_dir)) else None
            fd, path = tempfile.mkstemp(prefix="h3_stream_v_", suffix=".mp4", dir=dir_use)
            os.close(fd)
            self.tmp_path = path
            out = av.open(path, mode="w", format="mp4")
            self._out = out
            vs = out.add_stream("h264", rate=Fraction(STREAM_MP4_FPS, 1))
            vs.width = self.width
            vs.height = self.height
            vs.pix_fmt = "yuv420p"
            vs.thread_type = "FRAME"
            vs.thread_count = STREAM_MP4_THREADS
            vs.options = {
                "preset": self.preset,
                "crf": self.crf_val,
                "threads": str(STREAM_MP4_THREADS),
            }
            self._vstream = vs
            self._fm = fm
            self._av = av
            self._np = np
            self.active = True
        except Exception:
            self.abort()

    def feed_bcthw(self, part: torch.Tensor) -> None:
        if not self.active:
            return
        try:
            nf = int(part.shape[2])
            if nf <= 0:
                return
            part_c = part.detach().to(device="cpu", dtype=torch.float32).contiguous()
            yuv_h = self.height * YUV420_H_NUM // YUV420_H_DEN
            into_fn = getattr(self._fm, "frames_f32_to_yuv420p_into_ptr", None)
            if callable(into_fn):
                yuv_buf = getattr(self, "_yuv_buf", None)
                if yuv_buf is None or tuple(yuv_buf.shape) != (nf, yuv_h, self.width):
                    yuv_buf = self._np.empty((nf, yuv_h, self.width), dtype=self._np.uint8)
                    self._yuv_buf = yuv_buf
                into_fn(
                    part_c.data_ptr(),
                    part_c.numel(),
                    int(yuv_buf.ctypes.data),
                    int(yuv_buf.nbytes),
                    nf,
                    self.height,
                    self.width,
                    YUV_LAYOUT_CTHW,
                    False,
                )
                yuv_arr = yuv_buf
            else:
                yuv_bytes = self._fm.frames_f32_to_yuv420p_ptr(
                    part_c.data_ptr(), part_c.numel(), nf, self.height, self.width, YUV_LAYOUT_CTHW, False
                )
                yuv_arr = self._np.frombuffer(yuv_bytes, dtype=self._np.uint8).reshape(nf, yuv_h, self.width)
            for idx in range(nf):
                frame = self._av.VideoFrame.from_ndarray(yuv_arr[idx], format="yuv420p")
                for pkt in self._vstream.encode(frame):
                    self._out.mux(pkt)
            self.fed_frames += nf
        except Exception:
            self.abort()

    def finish(self, dec_bcthw: torch.Tensor) -> None:
        if not self.active:
            return
        try:
            for pkt in self._vstream.encode(None):
                self._out.mux(pkt)
            self._out.close()
            self._out = None
            if self.fed_frames != int(dec_bcthw.shape[2]) or self.tmp_path is None:
                self.abort()
                return
            fp = _video_frames_fingerprint(dec_bcthw, layout="bcthw")
            key = (fp, self.n_frames, self.height, self.width, self.preset, self.crf_val, STREAM_MP4_FPS)
            with _PREENCODED_VIDEO_LOCK:
                old = _PREENCODED_VIDEO_CACHE.pop(key, None)
                if old is not None:
                    _unlink_quiet(old)
                _PREENCODED_VIDEO_CACHE[key] = self.tmp_path
                while len(_PREENCODED_VIDEO_CACHE) > STREAM_MP4_CACHE_MAX:
                    _, ev_path = _PREENCODED_VIDEO_CACHE.popitem(last=False)
                    _unlink_quiet(ev_path)
            self.tmp_path = None
            self.active = False
        except Exception:
            self.abort()

    def abort(self) -> None:
        self.active = False
        if self._out is not None:
            try:
                self._out.close()
            except Exception:
                pass
            self._out = None
        if self.tmp_path is not None:
            _unlink_quiet(self.tmp_path)
            self.tmp_path = None


def _try_import_fast_media():
    global _FAST_MEDIA_MOD, _FAST_MEDIA_TRIED
    if not _FAST_MEDIA_TRIED:
        _FAST_MEDIA_TRIED = True
        _fm = None
        try:
            import h3_fast_media as _fm  # type: ignore[import-not-found]
        except Exception:
            cand_dirs = [os.path.dirname(os.path.abspath(__file__)), *FAST_MEDIA_FALLBACK_DIRS]
            for d in cand_dirs:
                if d and os.path.isdir(d) and d not in sys.path:
                    sys.path.insert(0, d)
            try:
                import h3_fast_media as _fm  # type: ignore[import-not-found]
            except Exception:
                _fm = None
        _FAST_MEDIA_MOD = (
            _fm
            if (
                _fm is not None
                and callable(getattr(_fm, "unpatchify_and_stitch_ptr", None))
                and callable(getattr(_fm, "frames_f32_to_yuv420p_ptr", None))
            )
            else None
        )
    return _FAST_MEDIA_MOD


def _stitch_decoded_tiles_fast(
    dec,
    outs,
    metas: list[tuple],
    y_idx: list[int],
    y_overlap: list[int],
    x_idx: list[int],
    x_overlap: list[int],
    height: int,
    width: int,
    z_device,
) -> torch.Tensor:
    """Parallel-epilogue zero-clone in-place spatial tile stitcher (exact match to comfy MiniMax VAE blend())."""
    n_rows = len(y_idx)
    n_cols = len(x_idx)
    n_tiles = n_rows * n_cols
    meta0 = metas[0]
    b, lt, lh, lw, _np, out_dt = meta0
    t_frames = lt * dec.patch_size_t
    canvas = torch.empty((b, dec.out_channels, t_frames, height, width), dtype=out_dt, device=z_device)

    fm = _try_import_fast_media() if os.environ.get("H3_RUST_STITCH", "1").strip() != "0" else None
    if (
        fm is not None
        and b == 1
        and out_dt == torch.float32
        and z_device.type == "cpu"
        and isinstance(outs, torch.Tensor)
        and outs.ndim == PACKED_TILES_NDIM
        and int(outs.shape[0]) == n_tiles
        and outs.dtype in (torch.bfloat16, torch.float32)
        and all(m == meta0 for m in metas)
    ):
        outs_c = outs if outs.is_contiguous() else outs.contiguous()
        fm.unpatchify_and_stitch_ptr(
            outs_c.data_ptr(),
            outs_c.numel() * outs_c.element_size(),
            canvas.data_ptr(),
            canvas.numel(),
            outs_c.dtype == torch.bfloat16,
            n_tiles,
            int(outs_c.shape[1]),
            lt,
            lh,
            lw,
            int(dec.out_channels),
            int(dec.patch_size_t),
            int(dec.patch_size),
            int(dec.patch_size),
            [int(v) for v in y_idx],
            [int(v) for v in y_overlap],
            [int(v) for v in x_idx],
            [int(v) for v in x_overlap],
            int(height),
            int(width),
        )
        return canvas

    def _ep(idx: int) -> torch.Tensor:
        return _vae_tile_epilogue(dec, outs[idx], metas[idx], z_device)

    if n_tiles >= 4 and z_device.type == "cpu":
        tiles = list(_get_vae_stitch_pool().map(_ep, range(n_tiles)))
    else:
        tiles = [_ep(k) for k in range(n_tiles)]

    w_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _ramp(ov: int, dim: int) -> torch.Tensor:
        key = (ov, dim)
        w = w_cache.get(key)
        if w is None:
            r = torch.arange(ov, device=z_device, dtype=out_dt) / ov
            sh = [1, 1, 1, 1, 1]
            sh[dim] = ov
            w = r.view(*sh)
            w_cache[key] = w
        return w

    # Separable 2D bilinear stitch: horizontal blend per full-height row strip, then vertical blend across strips.
    row_strips: list[torch.Tensor] = []
    prefix_shape = tuple(canvas.shape[:-2])
    for i in range(n_rows):
        row_th = int(tiles[i * n_cols].shape[-2])
        strip = torch.empty((*prefix_shape, row_th, int(width)), device=z_device, dtype=out_dt)
        out_x = 0
        for j in range(n_cols):
            t = tiles[i * n_cols + j]
            tw = int(t.shape[-1])
            x_trim = x_overlap[j] if j < n_cols - 1 else 0
            eff_w = tw - x_trim
            dst = strip[..., :, out_x : out_x + eff_w]
            dst.copy_(t[..., :, :eff_w])
            if j > 0 and x_overlap[j - 1] > 0:
                prev_t = tiles[i * n_cols + (j - 1)]
                ov_x = min(x_overlap[j - 1], eff_w, int(prev_t.shape[-1]))
                x0 = int(prev_t.shape[-1]) - x_overlap[j - 1]
                wx = _ramp(ov_x, -1)
                prev_x = prev_t[..., :, x0 : x0 + ov_x]
                dst_x = dst[..., :, :ov_x]
                dst_x.mul_(wx).add_(prev_x * (1.0 - wx))
            out_x += eff_w
        row_strips.append(strip)

    out_y = 0
    for i in range(n_rows):
        strip = row_strips[i]
        th = int(strip.shape[-2])
        y_trim = y_overlap[i] if i < n_rows - 1 else 0
        eff_h = th - y_trim
        dst = canvas[..., out_y : out_y + eff_h, :]
        dst.copy_(strip[..., :eff_h, :])
        if i > 0 and y_overlap[i - 1] > 0:
            prev_s = row_strips[i - 1]
            ov_y = min(y_overlap[i - 1], eff_h, int(prev_s.shape[-2]))
            y0 = int(prev_s.shape[-2]) - y_overlap[i - 1]
            wy = _ramp(ov_y, -2)
            prev_y = prev_s[..., y0 : y0 + ov_y, :]
            dst_y = dst[..., :ov_y, :]
            dst_y.mul_(wy).add_(prev_y * (1.0 - wy))
        out_y += eff_h
    return canvas


class TTMiniMaxH3FastVAE:
    """Route H3 Video VAE decoding to Cards 0,1 with DP=2 batched spatial tiles."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "sock": ("STRING", {"default": DEFAULT_H6_SOCK}),
            },
            "optional": {
                "tile_size": (
                    "INT",
                    {"default": DEFAULT_DECODE_TILE_SIZE, "min": TILE_SIZE_MIN, "max": TILE_SIZE_MAX, "step": TILE_SIZE_STEP},
                ),
            },
        }

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("vae",)
    FUNCTION = "run"
    CATEGORY = "MinimaxH3/3Card"

    def run(self, vae, sock: str, tile_size: int = DEFAULT_DECODE_TILE_SIZE):
        arm_all_runtime_fast_paths()
        v = copy.copy(vae)
        model = v.first_stage_model
        # Keep model.tile_size=256 for both tiled_encode and tiled_decode (55.91 dB PSNR vs CPU;
        # 384px was rejected at 41.85 dB due to visible 16x16 patch seams).
        dec = model.decoder
        dec._h3_fast_sock = sock
        dec._h6_sock = sock
        model._h3_fast_sock = sock
        model._h3_decode_tile_size = int(tile_size) if tile_size and tile_size > 0 else 0
        model._h3_vae_auto_hydrate_enc = True
        fast_cfg = getattr(model, "_h3_vae_fast_cfg", None)
        if isinstance(fast_cfg, dict):
            fast_cfg["sock"] = sock
            fast_cfg["tile_size"] = int(tile_size)
        if getattr(model, "_h3_fast_patched", False):
            print(
                f"[h3-3card] Fast DP=2 VAE already patched; socket -> {sock} "
                f"(decode_tile_size={model._h3_decode_tile_size or model.tile_size})",
                flush=True,
            )
            return (v,)

        def single_forward(x: torch.Tensor) -> torch.Tensor:
            xh, rope, meta = _vae_tile_prologue(dec, x)
            sock_now = getattr(dec, "_h6_sock", None) or dec._h3_fast_sock
            _, out = _call_h6_pickle(sock_now, "vae", {"x": xh, "rope": rope})
            return _vae_tile_epilogue(dec, out["x"], meta, x.device)

        rope_cache_shared = _VAE_ROPE_CACHE
        vae_batch_z_ok = [os.environ.get("H3_VAE_BATCH_Z", "1").strip() != "0"]

        @torch.no_grad()
        def _decode_chunk_rpc(z: torch.Tensor):
            from comfy.ldm.minimax.vae import create_token_ids

            height = z.shape[-2] * model.vae_ratio
            width = z.shape[-1] * model.vae_ratio
            saved_ts = model.tile_size
            dec_ts = getattr(model, "_h3_decode_tile_size", 0)
            if dec_ts > 0:
                model.tile_size = dec_ts
            try:
                y_idx, y_len, y_overlap = model.split_tiles(height)
                x_idx, x_len, x_overlap = model.split_tiles(width)
            finally:
                model.tile_size = saved_ts

            pqc_ks = getattr(model.post_quant_conv, "kernel_size", None)
            uniform_tiles = len(set(y_len)) == 1 and len(set(x_len)) == 1
            if (
                vae_batch_z_ok[0]
                and pqc_ks in ((1, 1, 1), 1)
                and uniform_tiles
                and int(z.shape[0]) == 1
                and len(y_idx) * len(x_idx) > 0
            ):
                b, _c, lt = int(z.shape[0]), int(z.shape[1]), int(z.shape[2])
                zl0 = y_len[0] // model.vae_ratio
                zw0 = x_len[0] // model.vae_ratio
                n_patch = lt * zl0 * zw0
                n_suf = 1 + dec.num_register_tokens
                rope_key = (b, lt, zl0, zw0, n_suf, z.dtype)
                r_shared = rope_cache_shared.get(rope_key)
                if r_shared is None:
                    ids = create_token_ids((lt, zl0, zw0), z.device, z.dtype).expand(b, -1, -1)
                    suf = torch.zeros((b, n_suf, ROPE_NDIM), device=z.device, dtype=ids.dtype)
                    r_shared = dec.pos_embed(torch.cat([ids, suf], dim=1)).detach().cpu().float().contiguous()
                    rope_cache_shared[rope_key] = r_shared
                z_tiles = []
                metas = []
                meta0 = (b, lt, zl0, zw0, n_patch, z.dtype)
                z_cpu = z.detach().cpu().float()
                for i_pos in y_idx:
                    zi = i_pos // model.vae_ratio
                    for j_pos in x_idx:
                        zj = j_pos // model.vae_ratio
                        z_tiles.append(z_cpu[0, :, :, zi : zi + zl0, zj : zj + zw0].flatten(1).transpose(0, 1))
                        metas.append(meta0)
                z_packed = torch.stack(z_tiles, dim=0).contiguous()
                t0 = time.perf_counter()
                use_shm = os.environ.get("H3_VAE_SHM", "1").strip() != "0" and os.path.isdir(VAE_SHM_DIR)
                try:
                    hdr_r, resp = _call_h6_raw(
                        model._h3_fast_sock,
                        "vae_batch_z",
                        {"z_packed": z_packed, "r_shared": r_shared},
                        extra_hdr={"n": len(z_tiles), "shm": use_shm},
                    )
                    if hdr_r.get("shm"):
                        outs = _open_vae_shm_view(hdr_r["shm"])
                        tag_z = "packed_z+shm"
                    else:
                        outs = resp["o_packed"]
                        tag_z = "packed_z"
                    dt = time.perf_counter() - t0
                    print(
                        f"[h3-3card] DP=2 VAE tiled_decode ({tag_z}): {len(z_tiles)} tiles in {dt:.2f}s "
                        f"({dt * 1000.0 / max(1, len(z_tiles)):.1f} ms/tile eff)",
                        flush=True,
                    )
                    return outs, metas, y_idx, y_overlap, x_idx, x_overlap, height, width, z.device
                except RuntimeError as exc:
                    if "unknown op" not in str(exc):
                        raise
                    vae_batch_z_ok[0] = False

            z_post = model.post_quant_conv(z) if pqc_ks in ((1, 1, 1), 1) else None
            xs, ropes, metas = [], [], []
            for i_pos, i_len in zip(y_idx, y_len):
                zi, zl = i_pos // model.vae_ratio, i_len // model.vae_ratio
                for j_pos, j_len in zip(x_idx, x_len):
                    zj, zw = j_pos // model.vae_ratio, j_len // model.vae_ratio
                    z_tile = (
                        z_post[..., zi : zi + zl, zj : zj + zw]
                        if z_post is not None
                        else model.post_quant_conv(z[..., zi : zi + zl, zj : zj + zw])
                    )
                    xh, rope, meta = _vae_tile_prologue(dec, z_tile, rope_cache=rope_cache_shared)
                    xs.append(xh)
                    ropes.append(rope)
                    metas.append(meta)

            t0 = time.perf_counter()
            raw_tensors: dict[str, torch.Tensor] = {f"x{i}": xh for i, xh in enumerate(xs)}
            all_same_rope = len(ropes) > 0 and all(
                r is ropes[0] or (r.shape == ropes[0].shape and torch.equal(r, ropes[0])) for r in ropes[1:]
            )
            if all_same_rope:
                raw_tensors["r_shared"] = ropes[0]
            else:
                for i, rp in enumerate(ropes):
                    raw_tensors[f"r{i}"] = rp
            _, resp = _call_h6_raw(model._h3_fast_sock, "vae_batch", raw_tensors, extra_hdr={"n": len(xs)})
            outs = [resp[f"o{i}"] for i in range(len(xs))] if "o0" in resp else resp["xs"]
            dt = time.perf_counter() - t0
            print(
                f"[h3-3card] DP=2 VAE tiled_decode: {len(xs)} tiles in {dt:.2f}s "
                f"({dt * 1000.0 / max(1, len(xs)):.1f} ms/tile eff)",
                flush=True,
            )
            return outs, metas, y_idx, y_overlap, x_idx, x_overlap, height, width, z.device

        @torch.no_grad()
        def _decode_chunk_stitch(outs, metas, y_idx, y_overlap, x_idx, x_overlap, height, width, z_device):
            return _stitch_decoded_tiles_fast(
                dec, outs, metas, y_idx, y_overlap, x_idx, x_overlap, height, width, z_device
            )

        @torch.no_grad()
        def batched_tiled_decode(z: torch.Tensor) -> torch.Tensor:
            return _decode_chunk_stitch(*_decode_chunk_rpc(z))

        @torch.no_grad()
        def pipelined_decode_temporal(z: torch.Tensor, output_buffer=None) -> torch.Tensor:
            return _decode_temporal_pipelined(model, z, output_buffer=output_buffer, sync_mode=False)

        orig_tiled_encode = model.tiled_encode

        @torch.no_grad()
        def batched_tiled_encode(x: torch.Tensor) -> torch.Tensor:
            height, width = x.shape[-2], x.shape[-1]
            y_idx, y_len, y_overlap = model.split_tiles(height)
            x_idx, x_len, x_overlap = model.split_tiles(width)
            if (
                x.shape[2] not in VAE_ENC_FRAMES
                or any(yl != VAE_ENC_TILE_HW for yl in y_len)
                or any(xl != VAE_ENC_TILE_HW for xl in x_len)
            ):
                _hydrate_skipped_vae_encoder(model)
                return orig_tiled_encode(x)

            enc_key = (
                ("tile_enc", id(model), int(x.shape[2]), int(height), int(width), _tensor_content_hash(x))
                if _ref_cache_enabled()
                else None
            )
            if enc_key is not None:
                hit = _VAE_TILE_ENC_CACHE.get(enc_key)
                if hit is not None:
                    print(
                        f"[h3-3card] DP=2 VAE tiled_encode cache HIT ({len(y_idx) * len(x_idx)}x{x.shape[2]}f, 0.00s)",
                        flush=True,
                    )
                    return hit.to(dtype=x.dtype, device=x.device)

            tiles = []
            for i_pos, i_len in zip(y_idx, y_len):
                for j_pos, j_len in zip(x_idx, x_len):
                    tiles.append(x[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len].detach().cpu().to(torch.bfloat16).contiguous())

            t0 = time.perf_counter()
            same_shape = bool(tiles) and all(t.shape == tiles[0].shape and t.dtype == tiles[0].dtype for t in tiles)
            if same_shape:
                raw_enc = {"t_packed": torch.cat(tiles, dim=0).contiguous()}
            else:
                raw_enc = {f"t{i}": t for i, t in enumerate(tiles)}
            _, resp = _call_h6_raw(model._h3_fast_sock, "vae_encode_batch", raw_enc, extra_hdr={"n": len(tiles)})
            if "m_packed" in resp:
                mp = resp["m_packed"]
                moments = [mp[i : i + 1] for i in range(len(tiles))]
            elif "m0" in resp:
                moments = [resp[f"m{i}"] for i in range(len(tiles))]
            else:
                moments = resp["moments"]
            dt = time.perf_counter() - t0
            print(
                f"[h3-3card] DP=2 VAE tiled_encode: {len(tiles)}x{x.shape[2]}f tiles in {dt:.2f}s "
                f"({dt * 1000.0 / max(1, len(tiles)):.1f} ms/tile eff)",
                flush=True,
            )

            out_mom = _stitch_encoded_tiles(
                model, moments, y_idx, y_overlap, x_idx, x_overlap, x.dtype, x.device
            )
            if enc_key is not None:
                _VAE_TILE_ENC_CACHE.put(enc_key, out_mom.detach().cpu())
            return out_mom

        dec.forward = single_forward
        dec._h6_patched = True
        model._h3_decode_chunk_rpc = _decode_chunk_rpc
        model._h3_decode_chunk_stitch = _decode_chunk_stitch
        model.tiled_decode = batched_tiled_decode
        if hasattr(model, "decode_temporal"):
            model.decode_temporal = pipelined_decode_temporal
        model.tiled_encode = batched_tiled_encode
        model._h3_fast_patched = True
        print(
            f"[h3-3card] Routed Video VAE decode ({len(dec.transformer_blocks)} blocks) + "
            f"encode (1f+17f) to {sock} (DP=2 batched tiles)",
            flush=True,
        )
        return (v,)


class TTMiniMaxH3ProfileSwitch:
    """Hot-switch h6_server_fast.py between `pristine` (BFP8) and `pristine_bf16` (100% BF16) between runs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "sock": ("STRING", {"default": DEFAULT_H6_SOCK}),
                "profile": (list(PROFILE_CHOICES), {"default": "bfp8_sparse"}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "switch"
    CATEGORY = "MinimaxH3/3Card"

    def switch(self, model, sock: str, profile: str):
        if profile not in PROFILE_CHOICES:
            raise ValueError(f"Unsupported profile {profile!r}; expected one of {PROFILE_CHOICES}")
        # Check current profile first so switching to the active profile is a <1 ms no-op
        # (never skip if pristine_hifi4 env flag disagrees with requested profile, so set_profile clears it).
        stat_hdr, _ = _call_h6_pickle(sock, "stat")
        want_hifi4 = profile in ("pristine_hifi4", "pristine_bf16_hifi4")
        if stat_hdr.get("profile") == profile and bool(stat_hdr.get("pristine_hifi4", False)) == want_hifi4:
            print(f"[h3-3card] Cards 0,1 already on profile={profile}", flush=True)
            return (model,)
        # Prefer instant RPC switch (works even with persistent clients open); fall back to .profile file
        try:
            ack, _ = _call_h6_pickle(sock, "set_profile", extra_hdr={"profile": profile})
            print(f"[h3-3card] Switched Cards 0,1 profile (rpc): {ack['previous']} -> {ack['applied']}", flush=True)
            return (model,)
        except RuntimeError as exc:
            if "unknown op" not in str(exc):
                raise
        stem = os.path.splitext(sock)[0]
        prof_file = stem + ".profile"
        ack_file = stem + "_profile.json"
        if os.path.exists(ack_file):
            os.unlink(ack_file)
        with open(prof_file, "w", encoding="utf-8") as fh:
            fh.write(profile + "\n")
        for _ in range(PROFILE_POLL_MAX_ITERS):
            _check_comfy_interrupted()
            if os.path.exists(ack_file):
                with open(ack_file, encoding="utf-8") as fh:
                    ack = json.loads(fh.read())
                if not ack.get("ok"):
                    raise RuntimeError(f"Profile switch to {profile!r} failed: {ack}")
                print(f"[h3-3card] Switched Cards 0,1 profile: {ack['previous']} -> {ack['applied']}", flush=True)
                return (model,)
            time.sleep(PROFILE_POLL_SLEEP_S)
        raise TimeoutError(f"Timed out waiting for profile switch ack at {ack_file}")


DEFAULT_LORA_NONE_LABEL = "None (Main Model)"
LORA_SCALE_MIN = -4.0
LORA_SCALE_MAX = 4.0
LORA_SCALE_EPS = 1e-6
LORA_LIST_DEFAULT_TIMEOUT_S = 2.0


def list_server_loras(
    sock: str, *, timeout_s: float = LORA_LIST_DEFAULT_TIMEOUT_S, fail_open: bool = False
) -> dict:
    """Query resident h6_server_fast for allowlisted logical LoRAs with short bounded timeout."""
    try:
        hdr, _ = _call_h6_pickle(sock, "list_loras", timeout_s=timeout_s)
        return hdr
    except (OSError, TimeoutError, RuntimeError, ValueError) as exc:
        if fail_open:
            return {"ok": False, "loras": [], "active_lora": "", "active_lora_scale": 1.0, "error": str(exc)}
        raise


def set_server_lora(sock: str, lora_name: str | None, lora_scale: float = 1.0) -> dict:
    """Hot-swap resident h6_server_fast LoRA (Main <-> Project LoRA), preserving server mtime/size cache validation."""
    if isinstance(lora_scale, bool) or not isinstance(lora_scale, (int, float)):
        raise ValueError(f"lora_scale must be finite in [{LORA_SCALE_MIN}, {LORA_SCALE_MAX}], got {lora_scale!r}")
    sc = float(lora_scale)
    if not math.isfinite(sc) or sc < LORA_SCALE_MIN or sc > LORA_SCALE_MAX:
        raise ValueError(f"lora_scale must be finite in [{LORA_SCALE_MIN}, {LORA_SCALE_MAX}], got {lora_scale!r}")
    raw = "" if lora_name is None else str(lora_name).strip()
    if not raw or raw.lower() in ("none", DEFAULT_LORA_NONE_LABEL.lower()):
        target_id = ""
    else:
        target_id = raw[: -len(".safetensors")] if raw.endswith(".safetensors") else raw
    stat_hdr, _ = _call_h6_pickle(sock, "stat")
    cur_id = str(stat_hdr.get("active_lora") or "")
    # Only short-circuit locally on Main -> Main; non-empty LoRAs always pass through set_lora so
    # h6_stack_fast validates (st_size, st_mtime_ns, scale) when a LoRA file is retrained in-place.
    if target_id == "" and cur_id == "":
        return {"ok": True, "active_lora": "", "active_lora_scale": 1.0, "noop": True}
    ack, _ = _call_h6_pickle(sock, "set_lora", extra_hdr={"lora": target_id, "scale": sc})
    print(f"[h3-3card] Switched Cards LoRA (rpc): {cur_id or 'main'} -> {ack.get('active_lora') or 'main'} (scale={ack.get('active_lora_scale', sc)})", flush=True)
    return ack


def _apg_combine(
    cond: torch.Tensor,
    uncond: torch.Tensor,
    scale: float,
    mode: str,
    apg_eta: float,
    norm_thresh: float,
) -> torch.Tensor:
    """Apply CFG or Adaptive Projected Guidance on a single unpacked video or audio tensor."""
    if scale <= MIN_GUIDANCE_SCALE:
        return cond
    diff = cond - uncond
    if mode == "cfg":
        return uncond + scale * diff
    flat_c = cond.reshape(cond.shape[0], -1)
    flat_d = diff.reshape(diff.shape[0], -1)
    if norm_thresh > 0.0:
        d_rms = flat_d.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(APG_EPS)
        flat_d = flat_d * torch.minimum(torch.ones_like(d_rms), norm_thresh / d_rms)
    c_unit = flat_c / flat_c.norm(p=2, dim=-1, keepdim=True).clamp_min(APG_EPS)
    d_par = (flat_d * c_unit).sum(dim=-1, keepdim=True) * c_unit
    d_orth = flat_d - d_par
    mod_d = (d_orth + apg_eta * d_par).reshape_as(cond)
    return cond + (scale - 1.0) * mod_d


def _make_av_guider(
    model_patcher,
    positive,
    negative,
    *,
    mode: str,
    cfg_video: float,
    cfg_audio: float,
    sigma_min: float,
    sigma_max: float,
    apg_eta: float,
    apg_norm_threshold: float,
    uncond_reuse_stride: int = DEFAULT_UNCOND_REUSE_STRIDE,
    audio_mode: str = "inherit",
):
    """Build a real comfy.samplers.CFGGuider subclass for AV-aware sigma-windowed CFG/APG."""
    import comfy.samplers
    import comfy.utils

    stride = max(DEFAULT_UNCOND_REUSE_STRIDE, int(uncond_reuse_stride))
    eff_audio_mode = mode if audio_mode == "inherit" else audio_mode
    reuse_state: dict[str, object] = {"prev_sig": None, "guided_idx": 0, "cached_uncond": None}

    class _MiniMaxH3AVGuider(comfy.samplers.CFGGuider):
        def sample(self, *args, **kwargs):
            reuse_state["prev_sig"] = None
            reuse_state["guided_idx"] = 0
            reuse_state["cached_uncond"] = None
            try:
                return super().sample(*args, **kwargs)
            finally:
                reuse_state["prev_sig"] = None
                reuse_state["guided_idx"] = 0
                reuse_state["cached_uncond"] = None

        def predict_noise(self, x, timestep, model_options=None, seed=None):
            opts = self.model_options if model_options is None else model_options
            sig = float(timestep.reshape(-1)[0].item()) if torch.is_tensor(timestep) else float(timestep)
            prev_sig = reuse_state["prev_sig"]
            if prev_sig is None or sig > float(prev_sig) + UNCOND_RESET_EPS:
                reuse_state["guided_idx"] = 0
                reuse_state["cached_uncond"] = None
            reuse_state["prev_sig"] = sig
            active = (
                (cfg_video > MIN_GUIDANCE_SCALE or cfg_audio > MIN_GUIDANCE_SCALE)
                and sigma_min <= sig <= sigma_max
            )
            pos_c = self.conds.get("positive")
            if not active:
                return comfy.samplers.sampling_function(
                    self.inner_model, x, timestep, None, pos_c, 1.0, model_options=opts, seed=seed
                )
            neg_c = self.conds.get("negative")
            g_idx = int(reuse_state["guided_idx"])
            cached_u = reuse_state["cached_uncond"]
            can_reuse = (
                stride > DEFAULT_UNCOND_REUSE_STRIDE
                and cached_u is not None
                and (g_idx % stride != 0)
                and isinstance(cached_u, torch.Tensor)
                and cached_u.shape == x.shape
            )
            if can_reuse:
                cond_out = comfy.samplers.calc_cond_batch(self.inner_model, [pos_c], x, timestep, opts)[0]
                uncond_out = cached_u
            else:
                cond_out, uncond_out = comfy.samplers.calc_cond_batch(
                    self.inner_model, [pos_c, neg_c], x, timestep, opts
                )
                if stride > DEFAULT_UNCOND_REUSE_STRIDE:
                    reuse_state["cached_uncond"] = uncond_out.detach()
            reuse_state["guided_idx"] = g_idx + 1
            shapes = getattr(self.inner_model, "latent_shapes", None)
            if shapes and len(shapes) >= STEREO_CHANNELS and x.ndim == PACKED_LATENT_NDIM:
                c_parts = list(comfy.utils.unpack_latents(cond_out, shapes))
                u_parts = list(comfy.utils.unpack_latents(uncond_out, shapes))
                v_g = _apg_combine(c_parts[0], u_parts[0], cfg_video, mode, apg_eta, apg_norm_threshold)
                a_g = _apg_combine(c_parts[1], u_parts[1], cfg_audio, eff_audio_mode, apg_eta, apg_norm_threshold)
                packed, _ = comfy.utils.pack_latents([v_g, a_g, *c_parts[STEREO_CHANNELS:]])
                return packed
            if getattr(cond_out, "is_nested", False) and getattr(uncond_out, "is_nested", False):
                c_parts = list(cond_out.unbind())
                u_parts = list(uncond_out.unbind())
                if len(c_parts) >= STEREO_CHANNELS and len(u_parts) >= STEREO_CHANNELS:
                    v_g = _apg_combine(c_parts[0], u_parts[0], cfg_video, mode, apg_eta, apg_norm_threshold)
                    a_g = _apg_combine(
                        c_parts[1], u_parts[1], cfg_audio, eff_audio_mode, apg_eta, apg_norm_threshold
                    )
                    return type(cond_out)([v_g, a_g, *c_parts[STEREO_CHANNELS:]])
            return _apg_combine(cond_out, uncond_out, cfg_video, mode, apg_eta, apg_norm_threshold)

    guider = _MiniMaxH3AVGuider(model_patcher)
    guider.set_conds(positive, negative)
    guider.set_cfg(max(cfg_video, cfg_audio))
    return guider


class TTMiniMaxH3AVGuider:
    """AV-aware sigma-windowed CFG / Adaptive Projected Guidance (APG) guider for MiniMax H3."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "mode": (list(GUIDANCE_MODES), {"default": "apg"}),
                "cfg_video": ("FLOAT", {"default": DEFAULT_CFG_VIDEO, "min": 1.0, "max": CFG_MAX, "step": CFG_STEP}),
                "cfg_audio": ("FLOAT", {"default": DEFAULT_CFG_AUDIO, "min": 1.0, "max": CFG_MAX, "step": CFG_STEP}),
                "sigma_min": ("FLOAT", {"default": DEFAULT_SIGMA_MIN, "min": 0.0, "max": 1.0, "step": SIGMA_STEP}),
                "sigma_max": ("FLOAT", {"default": DEFAULT_SIGMA_MAX, "min": 0.0, "max": 1.0, "step": SIGMA_STEP}),
                "apg_eta": ("FLOAT", {"default": DEFAULT_APG_ETA, "min": APG_ETA_MIN, "max": APG_ETA_MAX, "step": CFG_STEP}),
                "apg_norm_threshold": (
                    "FLOAT",
                    {"default": DEFAULT_APG_NORM_THRESH, "min": 0.0, "max": APG_NORM_MAX, "step": APG_NORM_STEP},
                ),
            },
            "optional": {
                "uncond_reuse_stride": (
                    "INT",
                    {
                        "default": DEFAULT_UNCOND_REUSE_STRIDE,
                        "min": DEFAULT_UNCOND_REUSE_STRIDE,
                        "max": MAX_UNCOND_REUSE_STRIDE,
                        "step": 1,
                    },
                ),
                "audio_mode": (list(AUDIO_GUIDANCE_MODES), {"default": "inherit"}),
            },
        }

    RETURN_TYPES = ("GUIDER",)
    RETURN_NAMES = ("guider",)
    FUNCTION = "get_guider"
    CATEGORY = "MinimaxH3/3Card"

    def get_guider(
        self,
        model,
        positive,
        negative,
        mode: str,
        cfg_video: float,
        cfg_audio: float,
        sigma_min: float,
        sigma_max: float,
        apg_eta: float,
        apg_norm_threshold: float,
        uncond_reuse_stride: int = DEFAULT_UNCOND_REUSE_STRIDE,
        audio_mode: str = "inherit",
    ):
        arm_all_runtime_fast_paths()
        guider = _make_av_guider(
            model,
            positive,
            negative,
            mode=mode,
            cfg_video=cfg_video,
            cfg_audio=cfg_audio,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            apg_eta=apg_eta,
            apg_norm_threshold=apg_norm_threshold,
            uncond_reuse_stride=uncond_reuse_stride,
            audio_mode=audio_mode,
        )
        return (guider,)



def _stitch_encoded_tiles(
    model,
    moments: list[torch.Tensor],
    y_idx: list[int],
    y_overlap: list[int],
    x_idx: list[int],
    x_overlap: list[int],
    dtype: torch.dtype,
    device,
) -> torch.Tensor:
    n_cols = len(x_idx)
    rows = [
        [moments[i * n_cols + j].to(dtype=dtype, device=device) for j in range(n_cols)]
        for i in range(len(y_idx))
    ]
    latent_y_overlap = [o // model.vae_ratio for o in y_overlap]
    latent_x_overlap = [o // model.vae_ratio for o in x_overlap]

    row_strips = []
    for row in rows:
        result_row = []
        for j, tile in enumerate(row):
            if j > 0 and latent_x_overlap[j - 1] > 0:
                tile = model.blend(row[j - 1], tile, latent_x_overlap[j - 1], dim=-1)
            if j < len(row) - 1 and latent_x_overlap[j] > 0:
                tile = tile[..., :, : -latent_x_overlap[j]]
            result_row.append(tile)
        row_strips.append(torch.cat(result_row, dim=-1))
    result_rows = []
    for i, strip in enumerate(row_strips):
        out_s = (
            model.blend(row_strips[i - 1], strip, latent_y_overlap[i - 1], dim=-2)
            if (i > 0 and latent_y_overlap[i - 1] > 0)
            else strip
        )
        if i < len(row_strips) - 1 and latent_y_overlap[i] > 0:
            out_s = out_s[..., : -latent_y_overlap[i], :]
        result_rows.append(out_s)
    return torch.cat(result_rows, dim=-2)


def _finalize_encoded_moments(vae, model, moments: torch.Tensor) -> torch.Tensor:
    mean = torch.chunk(moments.float(), 2, dim=1)[0]
    latents_mean = model.latents_mean.view(1, -1, 1, 1, 1).to(mean)
    latents_std = model.latents_std.view(1, -1, 1, 1, 1).to(mean)
    out = (mean - latents_mean) / latents_std
    out_dev = getattr(vae, "output_device", out.device)
    out_dt_fn = getattr(vae, "vae_output_dtype", None)
    out_dt = out_dt_fn() if callable(out_dt_fn) else out.dtype
    out = out.to(device=out_dev, dtype=out_dt)
    fmt_fn = getattr(vae, "format_encoded", None)
    if callable(fmt_fn):
        out = fmt_fn(out)
    return out


def _call_vae_encode_chunks(sock_path: str, tiles: list[torch.Tensor], max_batch_tiles: int) -> list[torch.Tensor]:
    if not tiles:
        return []
    out: list[torch.Tensor] = []
    t_fr = int(tiles[0].shape[2])
    t0 = time.perf_counter()
    n_batches = (len(tiles) + max_batch_tiles - 1) // max_batch_tiles
    pbar = _make_progress_bar(n_batches) if n_batches > 1 else None
    for pos in range(0, len(tiles), max_batch_tiles):
        _check_comfy_interrupted()
        chunk = tiles[pos : pos + max_batch_tiles]
        same_shape = all(t.shape == chunk[0].shape and t.dtype == chunk[0].dtype for t in chunk)
        if same_shape:
            raw_enc = {"t_packed": torch.cat(chunk, dim=0).contiguous()}
        else:
            raw_enc = {f"t{i}": t for i, t in enumerate(chunk)}
        _, resp = _call_h6_raw(sock_path, "vae_encode_batch", raw_enc, extra_hdr={"n": len(chunk)})
        if "m_packed" in resp:
            mp = resp["m_packed"]
            moms = [mp[i : i + 1] for i in range(len(chunk))]
        elif "m0" in resp:
            moms = [resp[f"m{i}"] for i in range(len(chunk))]
        else:
            moms = resp["moments"]
        out.extend(moms)
        if pbar is not None:
            pbar.update(1)
    dt = time.perf_counter() - t0
    print(
        f"[h3-3card] DP=2 batched ref VAE encode: {len(tiles)}x{t_fr}f tiles in {dt:.2f}s "
        f"({dt * 1000.0 / max(1, len(tiles)):.1f} ms/tile eff)",
        flush=True,
    )
    return out


def _get_ref_nvme_cache(namespace: str):
    """Return optional security-hardened 0o700 O_NOFOLLOW zero-pickle NVMe cache for ref2va clips/images."""
    for d in (os.path.dirname(os.path.abspath(__file__)), *FAST_MEDIA_FALLBACK_DIRS):
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.append(d)
    try:
        import h3_weight_cache as wc
    except Exception:
        return None
    if not wc.ref_nvme_cache_enabled():
        return None
    root = wc.get_ref_nvme_cache_root()
    caches = getattr(_SHARED_RT, "nvme_ref_caches", None)
    if caches is None:
        caches = {}
        _SHARED_RT.nvme_ref_caches = caches
    key = (namespace, str(root))
    c = caches.get(key)
    if c is None:
        c = wc.NvmeTensorDiskCache(root, namespace=namespace)
        caches[key] = c
    return c


def _ref_nvme_key(kind: str, content_hash: bytes, vae=None, model=None) -> str:
    h = hashlib.blake2b(digest_size=CONTENT_HASH_BYTES)
    h.update(f"h3_ref_v1|{kind}|".encode("ascii"))
    if vae is not None:
        out_dt_fn = getattr(vae, "vae_output_dtype", None)
        out_dt = out_dt_fn() if callable(out_dt_fn) else getattr(vae, "vae_dtype", "")
        h.update(f"{out_dt}|".encode("ascii"))
    if model is not None:
        h.update(f"{getattr(model, 'clip_length', '')}|{getattr(model, 'token_drop', '')}|".encode("ascii"))
        lm = getattr(model, "latents_mean", None)
        ls = getattr(model, "latents_std", None)
        if torch.is_tensor(lm):
            h.update(lm.detach().cpu().float().contiguous().view(torch.uint8).numpy().tobytes())
        if torch.is_tensor(ls):
            h.update(ls.detach().cpu().float().contiguous().view(torch.uint8).numpy().tobytes())
    h.update(content_hash)
    return h.hexdigest()


def _batch_encode_ref_images(vae, img_list: list[torch.Tensor]) -> list[torch.Tensor]:
    """Encode 1..N resized [1, H, W, 3] reference images via content-hashed LRU + optional NVMe cache + single batched DP=4 RPC."""
    if not img_list:
        return []
    use_cache = _ref_cache_enabled()
    nvme_cache = _get_ref_nvme_cache("ref_img") if use_cache else None
    model = getattr(vae, "first_stage_model", None)
    vae_id = id(model) if model is not None else id(vae)
    results: list[torch.Tensor | None] = [None] * len(img_list)
    misses: list[tuple[int, torch.Tensor, tuple | None, str | None]] = []
    nvme_hits = 0

    for idx, img in enumerate(img_list):
        chash = _tensor_content_hash(img) if use_cache else None
        ckey = ("img", vae_id, chash) if chash is not None else None
        nkey = _ref_nvme_key("img", chash, vae, model) if (chash is not None and nvme_cache is not None) else None
        hit = _REF_IMG_LATENT_CACHE.get(ckey) if ckey is not None else None
        if hit is None and nkey is not None and nvme_cache is not None:
            disk_hit = nvme_cache.get(nkey)
            if disk_hit is not None and "z" in disk_hit[0]:
                hit = disk_hit[0]["z"]
                if ckey is not None:
                    _REF_IMG_LATENT_CACHE.put(ckey, hit)
                nvme_hits += 1
        if hit is not None:
            results[idx] = hit
        else:
            misses.append((idx, img, ckey, nkey))

    if not misses:
        src_tag = f"NVMe={nvme_hits}" if nvme_hits else "RAM"
        print(f"[h3-3card] Ref image VAE cache HIT ({len(img_list)}/{len(img_list)}, {src_tag}, 0.00s)", flush=True)
        return [r for r in results if r is not None]

    can_batch = (
        model is not None
        and getattr(model, "_h3_fast_patched", False)
        and getattr(model, "tiling", True)
        and bool(getattr(model, "_h3_fast_sock", ""))
    )

    if not can_batch:
        for idx, img, ckey, nkey in misses:
            z = vae.encode(img)
            results[idx] = z
            if ckey is not None:
                _REF_IMG_LATENT_CACHE.put(ckey, z)
            if nkey is not None and nvme_cache is not None:
                try:
                    nvme_cache.put(nkey, {"z": z})
                except Exception as exc:
                    print(f"[h3-3card] WARN: ref_img NVMe cache write failed ({exc})", flush=True)
        return [r for r in results if r is not None]

    sock_path = model._h3_fast_sock
    vae_dtype = getattr(vae, "vae_dtype", torch.float32)
    vae_dev = getattr(vae, "device", torch.device("cpu"))
    all_tiles: list[torch.Tensor] = []
    batch_meta: list[tuple[int, tuple | None, str | None, int, int, list, list, list, list, torch.dtype]] = []
    fallback_misses: list[tuple[int, torch.Tensor, tuple | None, str | None]] = []

    for idx, img, ckey, nkey in misses:
        pix = img
        crop_fn = getattr(vae, "vae_encode_crop_pixels", None)
        if callable(crop_fn):
            pix = crop_fn(pix)
        x = pix.movedim(-1, 1).movedim(1, 0).unsqueeze(0)
        x = vae.process_input(x).to(vae_dtype)
        x = model._normalize_pixels(x.to(vae_dev))
        height, width = int(x.shape[-2]), int(x.shape[-1])
        y_idx, y_len, y_ov = model.split_tiles(height)
        x_idx, x_len, x_ov = model.split_tiles(width)
        if any(yl != VAE_ENC_TILE_HW for yl in y_len) or any(xl != VAE_ENC_TILE_HW for xl in x_len):
            fallback_misses.append((idx, img, ckey, nkey))
            continue
        start_off = len(all_tiles)
        for i_pos, i_len in zip(y_idx, y_len):
            for j_pos, j_len in zip(x_idx, x_len):
                all_tiles.append(
                    x[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len].detach().cpu().to(torch.bfloat16).contiguous()
                )
        batch_meta.append((idx, ckey, nkey, start_off, len(all_tiles) - start_off, y_idx, y_ov, x_idx, x_ov, x.dtype))

    if all_tiles:
        all_moments = _call_vae_encode_chunks(sock_path, all_tiles, REF_ENC_IMG_MAX_BATCH_TILES)
        for idx, ckey, nkey, start_off, count, y_idx, y_ov, x_idx, x_ov, x_dt in batch_meta:
            moms = all_moments[start_off : start_off + count]
            stitched = _stitch_encoded_tiles(model, moms, y_idx, y_ov, x_idx, x_ov, x_dt, vae_dev)
            stitched = stitched[:, :, -1:, :, :]
            z = _finalize_encoded_moments(vae, model, stitched)
            results[idx] = z
            if ckey is not None:
                _REF_IMG_LATENT_CACHE.put(ckey, z)
            if nkey is not None and nvme_cache is not None:
                try:
                    nvme_cache.put(nkey, {"z": z})
                except Exception as exc:
                    print(f"[h3-3card] WARN: ref_img NVMe cache write failed ({exc})", flush=True)

    for idx, img, ckey, nkey in fallback_misses:
        z = vae.encode(img)
        results[idx] = z
        if ckey is not None:
            _REF_IMG_LATENT_CACHE.put(ckey, z)
        if nkey is not None and nvme_cache is not None:
            try:
                nvme_cache.put(nkey, {"z": z})
            except Exception as exc:
                print(f"[h3-3card] WARN: ref_img NVMe cache write failed ({exc})", flush=True)

    return [r for r in results if r is not None]


def _batch_encode_ref_videos(vae, vid_list: list[torch.Tensor]) -> list[torch.Tensor]:
    """Encode 1..N frame-snapped [N, H, W, 3] reference videos via LRU + optional NVMe cache + single batched 17f DP=4 RPC."""
    if not vid_list:
        return []
    use_cache = _ref_cache_enabled()
    nvme_cache = _get_ref_nvme_cache("ref_vid") if use_cache else None
    model = getattr(vae, "first_stage_model", None)
    vae_id = id(model) if model is not None else id(vae)
    results: list[torch.Tensor | None] = [None] * len(vid_list)
    misses: list[tuple[int, torch.Tensor, tuple | None, str | None]] = []
    nvme_hits = 0

    for idx, frames in enumerate(vid_list):
        chash = _tensor_content_hash(frames) if use_cache else None
        ckey = ("vid", vae_id, chash) if chash is not None else None
        nkey = _ref_nvme_key("vid", chash, vae, model) if (chash is not None and nvme_cache is not None) else None
        hit = _REF_VID_LATENT_CACHE.get(ckey) if ckey is not None else None
        if hit is None and nkey is not None and nvme_cache is not None:
            disk_hit = nvme_cache.get(nkey)
            if disk_hit is not None and "z" in disk_hit[0]:
                hit = disk_hit[0]["z"]
                if ckey is not None:
                    _REF_VID_LATENT_CACHE.put(ckey, hit)
                nvme_hits += 1
        if hit is not None:
            results[idx] = hit
        else:
            misses.append((idx, frames, ckey, nkey))

    if not misses:
        src_tag = f"NVMe={nvme_hits}" if nvme_hits else "RAM"
        print(f"[h3-3card] Ref video VAE cache HIT ({len(vid_list)}/{len(vid_list)}, {src_tag}, 0.00s)", flush=True)
        return [r for r in results if r is not None]

    clip_len = int(getattr(model, "clip_length", 0)) if model is not None else 0
    can_batch = (
        model is not None
        and getattr(model, "_h3_fast_patched", False)
        and getattr(model, "tiling", True)
        and bool(getattr(model, "_h3_fast_sock", ""))
        and clip_len in VAE_ENC_FRAMES
    )

    if not can_batch:
        for idx, frames, ckey, nkey in misses:
            z = vae.encode(frames)
            results[idx] = z
            if ckey is not None:
                _REF_VID_LATENT_CACHE.put(ckey, z)
            if nkey is not None and nvme_cache is not None:
                try:
                    nvme_cache.put(nkey, {"z": z})
                except Exception as exc:
                    print(f"[h3-3card] WARN: ref_vid NVMe cache write failed ({exc})", flush=True)
        return [r for r in results if r is not None]

    sock_path = model._h3_fast_sock
    vae_dtype = getattr(vae, "vae_dtype", torch.float32)
    vae_dev = getattr(vae, "device", torch.device("cpu"))
    all_tiles: list[torch.Tensor] = []
    vid_meta: list[tuple[int, tuple | None, str | None, list[tuple[int, int]], list, list, list, list, torch.dtype]] = []
    fallback_misses: list[tuple[int, torch.Tensor, tuple | None, str | None]] = []

    for idx, frames, ckey, nkey in misses:
        pix = frames
        crop_fn = getattr(vae, "vae_encode_crop_pixels", None)
        if callable(crop_fn):
            pix = crop_fn(pix)
        x_full = pix.movedim(-1, 1).movedim(1, 0).unsqueeze(0)
        x_full = vae.process_input(x_full).to(vae_dtype)
        height, width = int(x_full.shape[-2]), int(x_full.shape[-1])
        y_idx, y_len, y_ov = model.split_tiles(height)
        x_idx, x_len, x_ov = model.split_tiles(width)
        if any(yl != VAE_ENC_TILE_HW for yl in y_len) or any(xl != VAE_ENC_TILE_HW for xl in x_len):
            fallback_misses.append((idx, frames, ckey, nkey))
            continue
        clip_spans: list[tuple[int, int]] = []
        n_clips = math.ceil(int(x_full.shape[2]) / clip_len)
        for ci in range(n_clips):
            clip_x = x_full[:, :, ci * clip_len : (ci + 1) * clip_len, :, :].to(vae_dev)
            if clip_x.shape[2] < clip_len:
                pad_f = clip_x[:, :, -1:].repeat(1, 1, clip_len - clip_x.shape[2], 1, 1)
                clip_x = torch.cat([clip_x, pad_f], dim=2)
            clip_x = model._normalize_pixels(clip_x)
            start_off = len(all_tiles)
            for i_pos, i_len in zip(y_idx, y_len):
                for j_pos, j_len in zip(x_idx, x_len):
                    all_tiles.append(
                        clip_x[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len]
                        .detach()
                        .cpu()
                        .to(torch.bfloat16)
                        .contiguous()
                    )
            clip_spans.append((start_off, len(all_tiles) - start_off))
        vid_meta.append((idx, ckey, nkey, clip_spans, y_idx, y_ov, x_idx, x_ov, x_full.dtype))

    if all_tiles:
        all_moments = _call_vae_encode_chunks(sock_path, all_tiles, REF_ENC_VID_MAX_BATCH_TILES)
        token_drop = int(getattr(model, "token_drop", 0))
        for idx, ckey, nkey, clip_spans, y_idx, y_ov, x_idx, x_ov, x_dt in vid_meta:
            z_clips = []
            for start_off, count in clip_spans:
                moms = all_moments[start_off : start_off + count]
                z_clips.append(_stitch_encoded_tiles(model, moms, y_idx, y_ov, x_idx, x_ov, x_dt, vae_dev))
            moments = torch.cat(z_clips, dim=2)
            if token_drop > 0:
                moments = moments[:, :, :-token_drop]
            z = _finalize_encoded_moments(vae, model, moments)
            results[idx] = z
            if ckey is not None:
                _REF_VID_LATENT_CACHE.put(ckey, z)
            if nkey is not None and nvme_cache is not None:
                try:
                    nvme_cache.put(nkey, {"z": z})
                except Exception as exc:
                    print(f"[h3-3card] WARN: ref_vid NVMe cache write failed ({exc})", flush=True)

    for idx, frames, ckey, nkey in fallback_misses:
        z = vae.encode(frames)
        results[idx] = z
        if ckey is not None:
            _REF_VID_LATENT_CACHE.put(ckey, z)
        if nkey is not None and nvme_cache is not None:
            try:
                nvme_cache.put(nkey, {"z": z})
            except Exception as exc:
                print(f"[h3-3card] WARN: ref_vid NVMe cache write failed ({exc})", flush=True)

    return [r for r in results if r is not None]


REF_AUDIO_BATCH_NDIM = 3
DEFAULT_REF_AUDIO_SR = 32000


def _normalize_ref_audio_stereo(waveform: torch.Tensor) -> torch.Tensor:
    """Normalize [L], [C, L], or [B, C, L] reference audio to stereo [1, 2, L]."""
    if waveform.ndim == 1:
        wav = waveform.unsqueeze(0).unsqueeze(0)
    elif waveform.ndim == STEREO_CHANNELS:
        wav = waveform.unsqueeze(0)
    elif waveform.ndim == REF_AUDIO_BATCH_NDIM:
        if int(waveform.shape[0]) < 1:
            raise ValueError(f"Empty audio waveform batch shape {tuple(waveform.shape)}")
        wav = waveform[:1]
    else:
        raise ValueError(f"Unsupported audio waveform rank {waveform.ndim} (shape {tuple(waveform.shape)})")
    ch = int(wav.shape[1])
    if ch < 1 or int(wav.shape[2]) < 1:
        raise ValueError(f"Empty audio waveform shape {tuple(waveform.shape)}")
    if ch == 1:
        return wav.repeat(1, STEREO_CHANNELS, 1)
    if ch > STEREO_CHANNELS:
        return wav[:, :STEREO_CHANNELS, :]
    return wav


def _resample_ref_audio(wav: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    if sr == target_sr:
        return wav
    try:
        import comfy.audio as comfy_audio

        return comfy_audio.resample(wav, sr, target_sr)
    except Exception:
        import torchaudio

        return torchaudio.functional.resample(wav, sr, target_sr)


def _ref_aud_nvme_key(sr: int, vae_sr: int, content_hash: bytes, audio_vae=None) -> str:
    h = hashlib.blake2b(digest_size=CONTENT_HASH_BYTES)
    vae_tag = type(audio_vae).__name__ if audio_vae is not None else ""
    h.update(f"h3_ref_aud_v1|{sr}|{vae_sr}|{vae_tag}|".encode("ascii"))
    h.update(content_hash)
    return h.hexdigest()


def _encode_ref_audio_cached(audio_vae, audio: dict) -> tuple[torch.Tensor, int]:
    waveform = _normalize_ref_audio_stereo(audio["waveform"])
    sr = int(audio["sample_rate"])
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", DEFAULT_REF_AUDIO_SR))
    use_cache = _ref_cache_enabled()
    chash = _tensor_content_hash(waveform) if use_cache else None
    ckey = ("aud", id(audio_vae), sr, chash) if chash is not None else None
    nvme_cache = _get_ref_nvme_cache("ref_aud") if use_cache else None
    nkey = _ref_aud_nvme_key(sr, vae_sr, chash, audio_vae) if (chash is not None and nvme_cache is not None) else None
    if ckey is not None:
        hit = _REF_AUD_LATENT_CACHE.get(ckey)
        if hit is not None:
            return hit
    if nkey is not None and nvme_cache is not None:
        disk_hit = nvme_cache.get(nkey)
        if disk_hit is not None and "z" in disk_hit[0]:
            z = disk_hit[0]["z"]
            res = (z, int(z.shape[-1]))
            if ckey is not None:
                _REF_AUD_LATENT_CACHE.put(ckey, res)
            print("[h3-3card] Ref audio VAE cache HIT (NVMe, 0.00s)", flush=True)
            return res
    wav = _resample_ref_audio(waveform, sr, vae_sr)
    with _CpuThreadCap(AUDIO_VAE_CPU_THREADS):
        z = audio_vae.encode(wav.movedim(1, -1))
    res = (z, int(z.shape[-1]))
    if ckey is not None:
        _REF_AUD_LATENT_CACHE.put(ckey, res)
    if nkey is not None and nvme_cache is not None:
        try:
            nvme_cache.put(nkey, {"z": z})
        except Exception as exc:
            print(f"[h3-3card] WARN: ref_aud NVMe cache write failed ({exc})", flush=True)
    return res


def _run_ref2va_conditioning_parallel(
    clip,
    vae,
    audio_vae,
    prompt: str,
    ref_items: list[dict],
    img_specs: list[tuple[torch.Tensor, int, int]],
    vid_specs: list[tuple[torch.Tensor, int, int, dict | None]],
    aud_specs: list[dict],
) -> tuple[list, list[dict]]:
    """Overlap Card 2 Qwen3-VL, Cards 0+1 DP=2 batched Video VAE Enc, and CPU Audio VAE Enc (bit-exact)."""
    in_inf_mode = torch.is_inference_mode_enabled()

    def _run_qwen():
        with torch.inference_mode(in_inf_mode), torch.no_grad():
            tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
            return clip.encode_from_tokens_scheduled(tokens)

    def _run_video_vae():
        if vae is None:
            return [], []
        with torch.inference_mode(in_inf_mode), torch.no_grad():
            img_zs = _batch_encode_ref_images(vae, [sp[0] for sp in img_specs])
            vid_zs = _batch_encode_ref_videos(vae, [sp[0] for sp in vid_specs])
            return img_zs, vid_zs

    def _run_audio_vae():
        if audio_vae is None:
            return [(None, 0)] * len(vid_specs), []
        with torch.inference_mode(in_inf_mode), torch.no_grad():
            vid_auds = [
                _encode_ref_audio_cached(audio_vae, sp[VID_SPEC_SOUNDTRACK_IDX])
                if (vae is not None and sp[VID_SPEC_SOUNDTRACK_IDX] is not None)
                else (None, 0)
                for sp in vid_specs
            ]
            standalone_auds = [_encode_ref_audio_cached(audio_vae, aud) for aud in aud_specs]
            return vid_auds, standalone_auds

    t0 = time.perf_counter()
    can_parallel_qwen = isinstance(clip, _TTCard2CLIP) or bool(getattr(clip, "_h3_card2_clip", False))
    has_video_work = vae is not None and bool(img_specs or vid_specs)
    has_audio_work = audio_vae is not None and bool(
        aud_specs or (vae is not None and any(sp[VID_SPEC_SOUNDTRACK_IDX] is not None for sp in vid_specs))
    )

    if can_parallel_qwen and (has_video_work or has_audio_work):
        with ThreadPoolExecutor(max_workers=REF_COND_WORKERS) as pool:
            f_qwen = pool.submit(_run_qwen)
            f_vid = pool.submit(_run_video_vae) if has_video_work else None
            f_aud = pool.submit(_run_audio_vae) if has_audio_work else None
            cond = f_qwen.result()
            img_zs, vid_zs = f_vid.result() if f_vid is not None else ([], [])
            vid_auds, standalone_auds = (
                f_aud.result() if f_aud is not None else ([(None, 0)] * len(vid_specs), [])
            )
    else:
        img_zs, vid_zs = _run_video_vae() if has_video_work else ([], [])
        vid_auds, standalone_auds = (
            _run_audio_vae() if has_audio_work else ([(None, 0)] * len(vid_specs), [])
        )
        cond = _run_qwen()

    ref_blocks: list[dict] = []
    for (_, th, tw), z in zip(img_specs, img_zs):
        ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": z})
    for (_, ch, cw, _st), z, (audio_latent, ref_audio_t) in zip(vid_specs, vid_zs, vid_auds):
        ref_blocks.append(
            {
                "kind": "video_audio" if ref_audio_t else "video",
                "latent_t": int(z.shape[2]),
                "latent_h": ch // 16,
                "latent_w": cw // 16,
                "ref_audio_t": ref_audio_t,
                "latent": z,
                "audio_latent": audio_latent,
            }
        )
    for audio_latent, ref_audio_t in standalone_auds:
        ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t, "audio_latent": audio_latent})

    dt = time.perf_counter() - t0
    if img_specs or vid_specs or aud_specs:
        print(
            f"[h3-3card] Parallel ref2va conditioning ({len(img_specs)} img, {len(vid_specs)} vid, "
            f"{sum(1 for sp in vid_specs if sp[3] is not None) + len(aud_specs)} aud): {dt:.2f}s total",
            flush=True,
        )
    return cond, ref_blocks


def _install_parallel_ref_conditioning() -> bool:
    """Idempotently upgrade MiniMaxH3ReferenceToVideo & MiniMaxH3ImageToVideo (incl. ComfyUI 0.50.0 NODE_CLASS_MAPPINGS)."""
    try:
        import node_helpers
        from comfy_api.latest import io as comfy_io
    except Exception:
        return False

    # Collect EVERY loaded module copy of nodes_minimax_h3: ComfyUI 0.50.0 loads comfy_extras/nodes_minimax_h3.py
    # under its full path key in sys.modules (used by nodes.NODE_CLASS_MAPPINGS), distinct from comfy_extras.nodes_minimax_h3!
    target_mods: list = []
    seen_ids: set[int] = set()

    def _add_mod(m) -> None:
        if m is not None and id(m) not in seen_ids:
            seen_ids.add(id(m))
            target_mods.append(m)

    nodes_mod = sys.modules.get("nodes")
    if nodes_mod is not None:
        ncm = getattr(nodes_mod, "NODE_CLASS_MAPPINGS", None)
        if isinstance(ncm, dict):
            for cname in ("MiniMaxH3ReferenceToVideo", "MiniMaxH3ImageToVideo"):
                cls_reg = ncm.get(cname)
                if cls_reg is not None:
                    _add_mod(sys.modules.get(getattr(cls_reg, "__module__", "")))
    try:
        from comfy_extras import nodes_minimax_h3 as _nmh3_std

        _add_mod(_nmh3_std)
    except Exception:
        pass
    if not target_mods:
        return False

    patched_any = False
    for nmh3 in target_mods:
        ref_cls = getattr(nmh3, "MiniMaxH3ReferenceToVideo", None)
        if ref_cls is not None and not getattr(ref_cls.execute, "_h3_parallel_cond", False):
            patched_any = True

            def _make_fast_ref_execute(mod_ref):
                @classmethod
                def fast_ref_execute(
                    cls,
                    clip,
                    prompt,
                    width,
                    height,
                    length,
                    ref_image_size="match",
                    vae=None,
                    audio_vae=None,
                    ref_images=None,
                    ref_videos=None,
                    ref_video_audios=None,
                    ref_audios=None,
                ):
                    latent, frame_count = mod_ref._empty_av_latent(width, height, length)
                    ref_items: list[dict] = []
                    img_specs: list[tuple[torch.Tensor, int, int]] = []
                    vid_specs: list[tuple[torch.Tensor, int, int, dict | None]] = []
                    aud_specs: list[dict] = []

                    for img in (ref_images or {}).values():
                        if img is None:
                            continue
                        h, w = img.shape[1], img.shape[2]
                        if ref_image_size == "match":
                            scale = min(1.0, math.sqrt((width * height) / (w * h)))
                        else:
                            scale = min(1.0, mod_ref.REF_IMAGE_SHORT_EDGE / min(w, h))
                        tw = max(mod_ref.CANVAS_MULTIPLE, round(w * scale / mod_ref.CANVAS_MULTIPLE) * mod_ref.CANVAS_MULTIPLE)
                        th = max(mod_ref.CANVAS_MULTIPLE, round(h * scale / mod_ref.CANVAS_MULTIPLE) * mod_ref.CANVAS_MULTIPLE)
                        resized = mod_ref._resize(img[:1], tw, th, "disabled")
                        ref_items.append({"type": "image", "data": resized})
                        img_specs.append((resized, th, tw))

                    ref_video_audios = ref_video_audios or {}
                    for name, video_frames in (ref_videos or {}).items():
                        if video_frames is None:
                            continue
                        soundtrack = ref_video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
                        vh, vw = video_frames.shape[1], video_frames.shape[2]
                        cw, ch = mod_ref.adapt_canvas(vw, vh)
                        if vw * vh < cw * ch:
                            cw = max(mod_ref.CANVAS_MULTIPLE, round(vw / mod_ref.CANVAS_MULTIPLE) * mod_ref.CANVAS_MULTIPLE)
                            ch = max(mod_ref.CANVAS_MULTIPLE, round(vh / mod_ref.CANVAS_MULTIPLE) * mod_ref.CANVAS_MULTIPLE)
                        frames = mod_ref._resize(video_frames, cw, ch, "disabled")
                        if frames.shape[0] > frame_count:
                            frames = frames[:frame_count]
                        n = frames.shape[0]
                        if n < REF_VIDEO_MIN_FRAMES:
                            raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
                        while n % REF_VIDEO_FRAME_STEP != REF_VIDEO_MIN_FRAMES:
                            n -= 1
                        frames = frames[:n]
                        if soundtrack is not None:
                            ref_items.append({"type": "audio"})
                        sample_idx = list(range(0, frames.shape[0], mod_ref.FPS // 2))
                        qwen_frames = frames[sample_idx]
                        ref_items.append(
                            {
                                "type": "video",
                                "data": qwen_frames,
                                "timestamps": [i / 2.0 for i in range(len(sample_idx))],
                            }
                        )
                        vid_specs.append((frames, ch, cw, soundtrack))

                    for audio in (ref_audios or {}).values():
                        if audio is None:
                            continue
                        ref_items.append({"type": "audio"})
                        aud_specs.append(audio)

                    cond, ref_blocks = _run_ref2va_conditioning_parallel(
                        clip, vae, audio_vae, prompt, ref_items, img_specs, vid_specs, aud_specs
                    )
                    if ref_blocks:
                        cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": ref_blocks})
                    return comfy_io.NodeOutput(cond, latent)

                fast_ref_execute.__func__._h3_parallel_cond = True
                return fast_ref_execute

            ref_cls.execute = _make_fast_ref_execute(nmh3)

        img_cls = getattr(nmh3, "MiniMaxH3ImageToVideo", None)
        if img_cls is not None and not getattr(img_cls.execute, "_h3_parallel_cond", False):
            patched_any = True

            def _make_fast_i2v_execute(mod_ref):
                @classmethod
                def fast_i2v_execute(cls, clip, vae, prompt, width, height, length, first_frame=None, last_frame=None):
                    latent, frame_count = mod_ref._empty_av_latent(width, height, length)
                    images = []
                    keyframes = []
                    if first_frame is not None:
                        img = mod_ref._resize(first_frame[:1], width, height, "disabled")
                        images.append(img)
                        keyframes.append({"resolved_frame_index": 0, "image": img})
                    if last_frame is not None:
                        img = mod_ref._resize(last_frame[:1], width, height, "center")
                        images.append(img)
                        keyframes.append({"resolved_frame_index": frame_count - 1, "image": img})

                    in_inf_mode = torch.is_inference_mode_enabled()

                    def _run_qwen():
                        with torch.inference_mode(in_inf_mode), torch.no_grad():
                            tokens = clip.tokenize(prompt, images=images)
                            return clip.encode_from_tokens_scheduled(tokens)

                    def _run_kfs():
                        with torch.inference_mode(in_inf_mode), torch.no_grad():
                            return _batch_encode_ref_images(vae, [kf["image"] for kf in keyframes])

                    if keyframes and (isinstance(clip, _TTCard2CLIP) or bool(getattr(clip, "_h3_card2_clip", False))):
                        with ThreadPoolExecutor(max_workers=2) as pool:
                            f_q = pool.submit(_run_qwen)
                            f_v = pool.submit(_run_kfs)
                            cond = f_q.result()
                            kf_zs = f_v.result()
                    else:
                        cond = _run_qwen()
                        kf_zs = _run_kfs() if keyframes else []

                    if keyframes:
                        for kf, z in zip(keyframes, kf_zs):
                            kf.pop("image", None)
                            kf["latent"] = z
                        cond = node_helpers.conditioning_set_values(
                            cond,
                            {
                                "minimax_keyframes": keyframes,
                                "minimax_frame_count": frame_count,
                            },
                        )
                    return comfy_io.NodeOutput(cond, latent)

                fast_i2v_execute.__func__._h3_parallel_cond = True
                return fast_i2v_execute

            img_cls.execute = _make_fast_i2v_execute(nmh3)

    if patched_any:
        print(
            f"[h3-3card] Parallel 3-way ref2va/fl2va conditioning + batched VAE + LRU/NVMe cache ARMED ({len(target_mods)} mod(s))",
            flush=True,
        )
    return True


def _install_fast_video_save() -> bool:
    """Idempotently accelerate ComfyUI VideoFromComponents.save_to for default 8-bit H.264 MP4 muxing.

    Replaces single-threaded per-frame uint8 + swscale + x264 medium (~2.4-3.0s for 141f 1280x704)
    with vectorized uint8 + parallel RGB->YUV420P + multithreaded x264 veryfast CRF 18 (~0.6-0.7s,
    higher visual fidelity than default CRF 23). Falls back to stock save_to on 10-bit or custom CRF.
    """
    try:
        import av
        from fractions import Fraction
        import comfy_api.latest._input_impl.video_types as vt
        from comfy_api.latest import Types
    except Exception:
        return False

    vfc_cls = getattr(vt, "VideoFromComponents", None)
    if vfc_cls is None or getattr(vfc_cls.save_to, "_h3_fast_mp4", False):
        return bool(vfc_cls is not None)
    orig_save = vfc_cls.save_to

    def fast_save_to(
        self,
        path,
        format=Types.VideoContainer.AUTO,
        codec=Types.VideoCodec.AUTO,
        metadata=None,
        bit_depth=None,
        crf=None,
        color_space=None,
        preset=None,
        chroma_subsampling=None,
        **extra_kwargs,
    ):
        eff_depth = self.get_bit_depth() if bit_depth is None else bit_depth
        if (
            os.environ.get("H3_FAST_MP4", "1").strip() == "0"
            or eff_depth >= 10
            or crf is not None
            or color_space is not None
            or preset is not None
            or chroma_subsampling is not None
            or bool(extra_kwargs)
            or codec not in (Types.VideoCodec.AUTO, Types.VideoCodec.H264)
            or format not in (Types.VideoContainer.AUTO, Types.VideoContainer.MP4)
        ):
            call_kw = dict(format=format, codec=codec, metadata=metadata, bit_depth=bit_depth, crf=crf)
            if color_space is not None:
                call_kw["color_space"] = color_space
            if preset is not None:
                call_kw["preset"] = preset
            if chroma_subsampling is not None:
                call_kw["chroma_subsampling"] = chroma_subsampling
            call_kw.update(extra_kwargs)
            return orig_save(self, path, **call_kw)

        import shutil
        import tempfile

        comps = self.get_components()
        images = comps.images
        audio = comps.audio
        frame_rate = Fraction(round(float(comps.frame_rate) * 1000), 1000)
        if int(images.shape[0]) <= 0 or float(frame_rate) <= 0.0:
            return orig_save(self, path, format=format, codec=codec, metadata=metadata)
        if audio:
            wf_chk = audio.get("waveform")
            sr_chk = int(audio.get("sample_rate", 0))
            if (
                wf_chk is None
                or wf_chk.ndim != AUDIO_WAVEFORM_BATCHED_NDIM
                or int(wf_chk.shape[0]) <= 0
                or sr_chk <= 0
                or int(wf_chk.shape[1]) not in AUDIO_LAYOUT_BY_CH
                or int(wf_chk.shape[2]) <= 0
            ):
                return orig_save(self, path, format=format, codec=codec, metadata=metadata)
        preset = os.environ.get("H3_FAST_MP4_PRESET", FAST_MP4_PRESET).strip() or FAST_MP4_PRESET
        crf_val = os.environ.get("H3_FAST_MP4_CRF", str(FAST_MP4_CRF)).strip() or str(FAST_MP4_CRF)

        t0 = time.perf_counter()
        tmp_stage_path: str | None = None
        sibling_tmp_path: str | None = None
        pre_path: str | None = None
        pre_audio_path: str | None = None
        stream_copied = False
        audio_stream_copied = False
        mux_target = path
        tmp_dir = os.environ.get("H3_FAST_MP4_TMPFS_DIR", FAST_MP4_TMPFS_DIR).strip()
        try:
            if isinstance(path, (str, os.PathLike)) and tmp_dir and os.path.isdir(tmp_dir) and _is_remote_fs(path):
                fd, tmp_stage_path = tempfile.mkstemp(prefix="h3_mp4_", suffix=".mp4", dir=tmp_dir)
                os.close(fd)
                mux_target = tmp_stage_path
            if hasattr(vt, "mp4_output_open_kwargs"):
                open_kwargs = dict(vt.mp4_output_open_kwargs(mux_target, format, codec))
            elif hasattr(vt, "get_open_write_kwargs"):
                open_kwargs = dict(vt.get_open_write_kwargs(mux_target, "mp4", format))
            else:
                open_kwargs = {"mode": "w", "options": {"movflags": "use_metadata_tags+faststart"}}
            if not isinstance(mux_target, (str, os.PathLike)) and "format" not in open_kwargs:
                open_kwargs["format"] = "mp4"

            n_frames = int(images.shape[0])
            imgs_cpu = images.detach().cpu()
            img_h, img_w = int(imgs_cpu.shape[1]), int(imgs_cpu.shape[2])
            if (
                os.environ.get("H3_STREAM_MP4", "1").strip() != "0"
                and frame_rate == Fraction(STREAM_MP4_FPS, 1)
                and imgs_cpu.dtype == torch.float32
                and imgs_cpu.ndim == IMGS_NHWC_NDIM
                and int(imgs_cpu.shape[-1]) == RGB_CHANNELS
                and hasattr(av.container.OutputContainer, "add_stream_from_template")
            ):
                fp_key = (
                    _video_frames_fingerprint(imgs_cpu, layout="nhwc"),
                    n_frames,
                    img_h,
                    img_w,
                    preset,
                    crf_val,
                    STREAM_MP4_FPS,
                )
                pre_path = _pop_preencoded_video(fp_key)

            with contextlib.ExitStack() as stack:
                output = stack.enter_context(av.open(mux_target, **open_kwargs))
                if metadata is not None:
                    for key, value in metadata.items():
                        output.metadata[key] = json.dumps(value)

                audio_sample_rate = 1
                audio_stream = None
                waveform = None
                layout = "stereo"
                a_in = None
                in_as = None
                if audio:
                    audio_sample_rate = int(audio["sample_rate"])
                    waveform = audio["waveform"]
                    max_samples = math.ceil((audio_sample_rate / frame_rate) * images.shape[0])
                    waveform = waveform[0, :, :max_samples]
                    layout = AUDIO_LAYOUT_BY_CH.get(int(waveform.shape[0]), "stereo")
                    if (
                        os.environ.get("H3_STREAM_MP4", "1").strip() != "0"
                        and hasattr(av.container.OutputContainer, "add_stream_from_template")
                    ):
                        a_key = (_audio_waveform_fingerprint(waveform, audio_sample_rate, layout), audio_sample_rate, layout)
                        pre_audio_path = _pop_preencoded_audio(a_key)
                        if pre_audio_path is not None:
                            a_in = stack.enter_context(av.open(pre_audio_path, "r"))
                            in_as = a_in.streams.audio[0]

                if pre_path is not None:
                    v_in = stack.enter_context(av.open(pre_path, "r"))
                    in_vs = v_in.streams.video[0]
                    out_vs = output.add_stream_from_template(in_vs)
                    if in_as is not None:
                        audio_stream = output.add_stream_from_template(in_as)
                    elif audio and waveform is not None:
                        audio_stream = output.add_stream("aac", rate=audio_sample_rate, layout=layout)
                        audio_stream.bit_rate = _resolve_aac_bitrate()
                    for pkt in v_in.demux(in_vs):
                        if pkt.dts is None:
                            continue
                        pkt.stream = out_vs
                        output.mux(pkt)
                    stream_copied = True
                else:
                    video_stream = output.add_stream("h264", rate=frame_rate)
                    video_stream.width = int(images.shape[2])
                    video_stream.height = int(images.shape[1])
                    video_stream.pix_fmt = "yuv420p"
                    video_stream.thread_type = "FRAME"
                    video_stream.thread_count = FAST_MP4_THREADS
                    video_stream.options = {
                        "preset": preset,
                        "crf": crf_val,
                        "threads": str(FAST_MP4_THREADS),
                    }
                    if in_as is not None:
                        audio_stream = output.add_stream_from_template(in_as)
                    elif audio and waveform is not None:
                        audio_stream = output.add_stream("aac", rate=audio_sample_rate, layout=layout)
                        audio_stream.bit_rate = _resolve_aac_bitrate()

                    fm = _try_import_fast_media() if os.environ.get("H3_RUST_YUV", "1").strip() != "0" else None
                    if (
                        fm is not None
                        and imgs_cpu.dtype == torch.float32
                        and imgs_cpu.ndim == IMGS_NHWC_NDIM
                        and int(imgs_cpu.shape[-1]) == RGB_CHANNELS
                        and (img_h % YUV420_H_DEN) == 0
                        and (img_w % YUV420_H_DEN) == 0
                    ):
                        import numpy as np
                        imgs_c = imgs_cpu if imgs_cpu.is_contiguous() else imgs_cpu.contiguous()
                        yuv_h = img_h * YUV420_H_NUM // YUV420_H_DEN
                        into_fn = getattr(fm, "frames_f32_to_yuv420p_into_ptr", None)
                        if callable(into_fn):
                            yuv_arr = np.empty((n_frames, yuv_h, img_w), dtype=np.uint8)
                            into_fn(
                                imgs_c.data_ptr(),
                                imgs_c.numel(),
                                int(yuv_arr.ctypes.data),
                                int(yuv_arr.nbytes),
                                n_frames,
                                img_h,
                                img_w,
                                YUV_LAYOUT_NHWC,
                                False,
                            )
                        else:
                            yuv_bytes = fm.frames_f32_to_yuv420p_ptr(
                                imgs_c.data_ptr(), imgs_c.numel(), n_frames, img_h, img_w, YUV_LAYOUT_NHWC, False
                            )
                            yuv_arr = np.frombuffer(yuv_bytes, dtype=np.uint8).reshape(n_frames, yuv_h, img_w)
                        for idx in range(n_frames):
                            frame = av.VideoFrame.from_ndarray(yuv_arr[idx], format="yuv420p")
                            for packet in video_stream.encode(frame):
                                output.mux(packet)
                    else:
                        def _rgb_to_yuv(idx: int):
                            f_u8 = imgs_cpu[idx].mul(PIXEL_U8_MAX).clamp_(0.0, PIXEL_U8_MAX).to(torch.uint8).contiguous().numpy()
                            return av.VideoFrame.from_ndarray(f_u8, format="rgb24").reformat(format="yuv420p")

                        pool = _get_mp4_yuv_pool()
                        for frame in pool.map(_rgb_to_yuv, range(n_frames)):
                            for packet in video_stream.encode(frame):
                                output.mux(packet)

                    for packet in video_stream.encode(None):
                        output.mux(packet)

                if a_in is not None and in_as is not None and audio_stream is not None:
                    for pkt in a_in.demux(in_as):
                        if pkt.dts is None:
                            continue
                        pkt.stream = audio_stream
                        output.mux(pkt)
                    audio_stream_copied = True
                elif audio_stream is not None and waveform is not None:
                    aframe = av.AudioFrame.from_ndarray(
                        waveform.detach().float().cpu().contiguous().numpy(),
                        format="fltp",
                        layout=layout,
                    )
                    aframe.sample_rate = audio_sample_rate
                    aframe.pts = 0
                    for packet in audio_stream.encode(aframe):
                        output.mux(packet)
                    for packet in audio_stream.encode(None):
                        output.mux(packet)
            if tmp_stage_path is not None:
                dst_p = os.fspath(path)
                dst_dir = os.path.dirname(dst_p) or "."
                dst_base = os.path.basename(dst_p)
                fd_s, sibling_tmp_path = tempfile.mkstemp(
                    prefix=f".{dst_base}.", suffix=".tmp", dir=dst_dir
                )
                os.close(fd_s)
                shutil.copyfile(tmp_stage_path, sibling_tmp_path)
                os.chmod(sibling_tmp_path, OUTPUT_MP4_FILE_MODE)
                os.replace(sibling_tmp_path, dst_p)
                sibling_tmp_path = None
        finally:
            if pre_path is not None:
                _unlink_quiet(pre_path)
            if pre_audio_path is not None:
                _unlink_quiet(pre_audio_path)
            if tmp_stage_path is not None:
                _unlink_quiet(tmp_stage_path)
            if sibling_tmp_path is not None:
                _unlink_quiet(sibling_tmp_path)

        dt = time.perf_counter() - t0
        if stream_copied and audio_stream_copied:
            mode_tag = "stream-remux-av"
        elif stream_copied:
            mode_tag = "stream-remux"
        elif audio_stream_copied:
            mode_tag = f"preset={preset} crf={crf_val} audio-remux"
        else:
            mode_tag = f"preset={preset} crf={crf_val}"
        print(
            f"[h3-3card] Fast H.264 MP4 mux ({int(images.shape[0])}f {int(images.shape[2])}x{int(images.shape[1])}, "
            f"{mode_tag}): {dt:.2f}s",
            flush=True,
        )

    fast_save_to._h3_fast_mp4 = True
    vfc_cls.save_to = fast_save_to
    print(
        f"[h3-3card] Fast MP4 muxer ARMED (preset={FAST_MP4_PRESET}, crf={FAST_MP4_CRF}, threads={FAST_MP4_THREADS})",
        flush=True,
    )
    return True


def _get_noise_prefetch_pool() -> ThreadPoolExecutor:
    with _SHARED_RT.noise_prefetch_pool_lock:
        if _SHARED_RT.noise_prefetch_pool is None:
            _SHARED_RT.noise_prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-noise-pf")
        return _SHARED_RT.noise_prefetch_pool


def _patch_noise_generator_module(mod) -> bool:
    """Idempotently patch GaussianNoiseGenerator & PackedNoiseGenerator on a RES4LYF noise_classes module."""
    gng_cls = getattr(mod, "GaussianNoiseGenerator", None)
    png_cls = getattr(mod, "PackedNoiseGenerator", None)
    if gng_cls is None:
        return False
    patched_any = False

    def _get_noise_gen_lock(gen) -> threading.Lock:
        gid = id(gen)
        with _SHARED_RT.noise_gen_locks_lock:
            lk = _SHARED_RT.noise_gen_locks.get(gid)
            if lk is None:
                lk = threading.Lock()
                _SHARED_RT.noise_gen_locks[gid] = lk
                while len(_SHARED_RT.noise_gen_locks) > NOISE_GEN_LOCK_CACHE_MAX:
                    _SHARED_RT.noise_gen_locks.popitem(last=False)
            else:
                _SHARED_RT.noise_gen_locks.move_to_end(gid)
            return lk

    def _produce_one_cloned(size, dtype, layout, device, pre_state):
        tmp_gen = torch.Generator(device=device)
        tmp_gen.set_state(pre_state)
        n = torch.randn(size, dtype=dtype, layout=layout, device=device, generator=tmp_gen)
        return (n - n.mean()) / n.std(), tmp_gen.get_state().clone()

    def _produce_packed_cloned(stream_specs, b_sz, device, pre_state):
        tmp_gen = torch.Generator(device=device)
        tmp_gen.set_state(pre_state)
        parts = []
        for sz, dt, lay, dev in stream_specs:
            n = torch.randn(sz, dtype=dt, layout=lay, device=dev, generator=tmp_gen)
            parts.append(((n - n.mean()) / n.std()).reshape(b_sz, 1, -1))
        return torch.cat(parts, dim=-1), tmp_gen.get_state().clone()

    if not getattr(gng_cls.generate, "_h3_async_pf", False):
        orig_gen = gng_cls.generate

        def fast_gaussian_generate(self, *, mean=None, std=None, **kwargs):
            if os.environ.get("H3_ASYNC_NOISE", "1").strip() == "0" or getattr(self, "_h3_in_packed", False):
                return orig_gen(self, mean=mean, std=std, **kwargs)
            dev = getattr(self, "device", None)
            gen = getattr(self, "generator", None)
            can_pf = (
                mean is None
                and std is None
                and not kwargs
                and dev is not None
                and getattr(dev, "type", "") == "cpu"
                and gen is not None
            )
            pending = getattr(self, "_h3_pf_state", None)
            gen_lock = _get_noise_gen_lock(gen) if gen is not None else None
            if not can_pf:
                self._h3_pf_state = None
                return orig_gen(self, mean=mean, std=std, **kwargs)

            sig = (tuple(self.size), self.dtype, self.layout, self.device, id(gen), int(self.last_seed))
            hit = False
            if pending is not None and pending[0] == sig:
                with gen_lock:
                    cur_state = gen.get_state()
                if torch.equal(cur_state, pending[2]):
                    out_cand, post_state = pending[1].result()
                    with gen_lock:
                        if torch.equal(gen.get_state(), pending[2]):
                            gen.set_state(post_state)
                            out = out_cand
                            self.last_seed += 1
                            hit = True
            if not hit:
                self._h3_pf_state = None
                with gen_lock:
                    out = orig_gen(self, mean=mean, std=std, **kwargs)

            next_sig = (tuple(self.size), self.dtype, self.layout, self.device, id(gen), int(self.last_seed))
            with gen_lock:
                pre_state = gen.get_state().clone()
            fut = _get_noise_prefetch_pool().submit(
                _produce_one_cloned, self.size, self.dtype, self.layout, self.device, pre_state
            )
            self._h3_pf_state = (next_sig, fut, pre_state)
            return out

        fast_gaussian_generate._h3_async_pf = True
        gng_cls.generate = fast_gaussian_generate
        patched_any = True

    if png_cls is not None and not getattr(png_cls.__call__, "_h3_async_pf", False):
        orig_packed_call = png_cls.__call__

        def fast_packed_call(self, **kwargs):
            streams = getattr(self, "streams", ())
            for s in streams:
                s._h3_in_packed = True
            gen = getattr(self, "generator", None)
            dev = getattr(self, "device", None)
            can_pf = (
                os.environ.get("H3_ASYNC_NOISE", "1").strip() != "0"
                and (not kwargs or set(kwargs.keys()) <= PACKED_NOISE_ALLOWED_KWARGS)
                and bool(streams)
                and gen is not None
                and dev is not None
                and getattr(dev, "type", "") == "cpu"
                and all(type(s) is gng_cls and getattr(s, "generator", None) is gen for s in streams)
            )
            pending = getattr(self, "_h3_pf_state", None)
            gen_lock = _get_noise_gen_lock(gen) if gen is not None else None
            if not can_pf:
                self._h3_pf_state = None
                return orig_packed_call(self, **kwargs)

            specs = tuple((tuple(s.size), s.dtype, s.layout, s.device) for s in streams)
            seeds = tuple(int(s.last_seed) for s in streams)
            sig = (specs, id(gen), seeds)
            hit = False
            if pending is not None and pending[0] == sig:
                with gen_lock:
                    cur_state = gen.get_state()
                if torch.equal(cur_state, pending[2]):
                    out_cand, post_state = pending[1].result()
                    with gen_lock:
                        if torch.equal(gen.get_state(), pending[2]):
                            gen.set_state(post_state)
                            out = out_cand
                            for s in streams:
                                s.last_seed += 1
                            hit = True
            if not hit:
                self._h3_pf_state = None
                with gen_lock:
                    out = orig_packed_call(self, **kwargs)

            next_sig = (specs, id(gen), tuple(int(s.last_seed) for s in streams))
            with gen_lock:
                pre_state = gen.get_state().clone()
            fut = _get_noise_prefetch_pool().submit(
                _produce_packed_cloned, specs, int(self.size[0]), dev, pre_state
            )
            self._h3_pf_state = (next_sig, fut, pre_state)
            return out

        fast_packed_call._h3_async_pf = True
        png_cls.__call__ = fast_packed_call
        patched_any = True

    return patched_any


def _install_async_gaussian_noise_prefetch() -> bool:
    """Idempotently prefetch RES4LYF Gaussian/PackedNoiseGenerator CPU torch.randn on a background thread.

    Overlaps ~65 ms/step CPU PRNG behind the 2.0-2.9s P150 DiT eval with bit-exact generator parity.
    """
    import sys

    mod_found = None
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and mod_name.endswith("noise_classes") and hasattr(mod, "GaussianNoiseGenerator"):
            mod_found = mod
            break
    if mod_found is None:
        for pkg in ("RES4LYF.beta.noise_classes", "custom_nodes.RES4LYF.beta.noise_classes"):
            try:
                mod = __import__(pkg, fromlist=["GaussianNoiseGenerator"])
                if hasattr(mod, "GaussianNoiseGenerator"):
                    mod_found = mod
                    break
            except Exception:
                continue
    if mod_found is None:
        return False
    if _patch_noise_generator_module(mod_found):
        print("[h3-3card] Async bit-exact Gaussian+PackedNoiseGenerator CPU prefetch ARMED", flush=True)
    return True


VAE_WEIGHT_MODES = frozenset({"load", "skip"})
DEFAULT_VAE_WEIGHT_MODE = "load"
VAE_SKIP_PREFIXES = ("decoder.transformer_blocks.", "encoder.")
VAE_IMAGE_PROJ_OUT_ROWS = 768
SAFETENSORS_HDR_LEN_BYTES = 8
SAFETENSORS_HDR_MAX_BYTES = 64 * 1024 * 1024
VAE_SKIP_GIB_DIV = float(1 << 30)
VAE_SKIP_FP32_FACTOR = 2.0
VAE_SKIP_ERR_PREVIEW = 5
_VAE_ST_DTYPE_MAP: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "U8": torch.uint8,
}
_VAE_SKIP_TL = _SHARED_RT.vae_skip_tl
_VAE_HYDRATE_LOCK = _SHARED_RT.vae_hydrate_lock


@contextlib.contextmanager
def vae_weight_mode_override(mode: str | None):
    """Thread-local override for _vae_weight_mode() without mutating process-wide os.environ."""
    if mode is not None:
        norm = str(mode).strip().lower()
        if norm not in VAE_WEIGHT_MODES:
            raise ValueError(f"H3_VAE_WEIGHTS override={mode!r} is not one of {sorted(VAE_WEIGHT_MODES)}")
    else:
        norm = None
    prev = getattr(_VAE_SKIP_TL, "mode_override", None)
    _VAE_SKIP_TL.mode_override = norm
    try:
        yield
    finally:
        _VAE_SKIP_TL.mode_override = prev


def _vae_weight_mode() -> str:
    override = getattr(_VAE_SKIP_TL, "mode_override", None)
    if override is not None:
        return override
    val = os.environ.get("H3_VAE_WEIGHTS", DEFAULT_VAE_WEIGHT_MODE).strip().lower() or DEFAULT_VAE_WEIGHT_MODE
    if val not in VAE_WEIGHT_MODES:
        raise ValueError(f"H3_VAE_WEIGHTS={val!r} is not one of {sorted(VAE_WEIGHT_MODES)}")
    return val


def _read_safetensors_header(path: str) -> dict[str, Any]:
    with open(path, "rb") as fh:
        raw_len = fh.read(SAFETENSORS_HDR_LEN_BYTES)
        if len(raw_len) != SAFETENSORS_HDR_LEN_BYTES:
            raise ValueError(f"Truncated safetensors header in {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len <= 0 or hdr_len > SAFETENSORS_HDR_MAX_BYTES:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"Invalid safetensors header JSON in {path}")
    return hdr


def _is_h3_video_vae_header(hdr: dict[str, Any]) -> bool:
    """Return True only for unquantized stock MiniMaxH3VideoVAE checkpoints (excludes H3-Image & Audio VAEs)."""
    if "decoder.transformer_blocks.0.scale1" not in hdr:
        return False
    proj_info = hdr.get("decoder.proj_out.weight")
    if isinstance(proj_info, dict):
        shape = proj_info.get("shape")
        if isinstance(shape, (list, tuple)) and shape and int(shape[0]) == VAE_IMAGE_PROJ_OUT_ROWS:
            return False
    for k in hdr:
        if k.endswith(".comfy_quant") or k.endswith(".scale_weight"):
            return False
    return True


def _lean_h3_video_vae_sd(
    path: str,
) -> tuple[dict[str, torch.Tensor], dict[str, str] | None, dict[str, tuple[tuple[int, ...], torch.dtype]], int]:
    """Load only tiny host Video VAE tensors (~12 MiB) and supply meta placeholders for card-executed weights."""
    import safetensors

    hdr = _read_safetensors_header(path)
    sd: dict[str, torch.Tensor] = {}
    skipped: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    nbytes = 0
    with safetensors.safe_open(path, framework="pt", device="cpu") as sf:
        meta = sf.metadata()
        for k in sf.keys():
            if k.startswith(VAE_SKIP_PREFIXES):
                info = hdr[k]
                dt = _VAE_ST_DTYPE_MAP.get(str(info.get("dtype", "")))
                if dt is None:
                    raise RuntimeError(f"H3_VAE_WEIGHTS=skip: unknown safetensors dtype {info.get('dtype')!r} for {k}")
                shape = tuple(int(d) for d in info["shape"])
                sd[k] = torch.empty(shape, dtype=dt, device="meta")
                skipped[k] = (shape, dt)
                a_off, b_off = info["data_offsets"]
                nbytes += int(b_off) - int(a_off)
            else:
                sd[k] = sf.get_tensor(k)
    return sd, meta, skipped, nbytes


def _arm_vae_skip_guards(model, reason: str) -> None:
    """Attach loud forward pre-hooks on skipped Video VAE decoder blocks and encoder."""
    dec = getattr(model, "decoder", None)
    blocks = getattr(dec, "transformer_blocks", None)
    if blocks is not None:
        def _dec_guard(_mod, _args):
            raise RuntimeError(
                f"MiniMaxH3VideoVAE decoder.transformer_blocks called on CPU while weights were skipped ({reason}). "
                "Route decode through TTMiniMaxH3FastVAE or re-run with H3_VAE_WEIGHTS=load."
            )

        for blk in blocks:
            if not getattr(blk, "_h3_vae_skip_guarded", False):
                blk.register_forward_pre_hook(_dec_guard)
                blk._h3_vae_skip_guarded = True

    enc = getattr(model, "encoder", None)
    if enc is not None and not getattr(enc, "_h3_vae_skip_guarded", False):
        def _enc_guard(_mod, _args):
            if getattr(model, "_h3_vae_auto_hydrate_enc", False):
                _hydrate_skipped_vae_encoder(model)
                return None
            raise RuntimeError(
                f"MiniMaxH3VideoVAE encoder called on CPU while weights were skipped ({reason}). "
                "Route encode through TTMiniMaxH3FastVAE (auto-hydrates unsupported shapes) or re-run with H3_VAE_WEIGHTS=load."
            )

        handle = enc.register_forward_pre_hook(_enc_guard)
        model._h3_vae_enc_guard_handle = handle
        enc._h3_vae_skip_guarded = True


def _hydrate_skipped_vae_encoder(model) -> None:
    """Lazily hydrate skipped encoder.* weights from disk once if an unsupported encode shape falls back to CPU."""
    if getattr(model, "_h3_vae_encoder_loaded", True):
        return
    vae_path = getattr(model, "_h3_vae_skipped_path", None)
    enc = getattr(model, "encoder", None)
    if not vae_path:
        raise RuntimeError(
            "Cannot lazy-hydrate MiniMaxH3VideoVAE encoder.*: _h3_vae_skipped_path is unset (fail-closed)"
        )
    if enc is None:
        raise RuntimeError(
            "Cannot lazy-hydrate MiniMaxH3VideoVAE encoder.*: model.encoder is missing (fail-closed)"
        )
    with _VAE_HYDRATE_LOCK:
        if getattr(model, "_h3_vae_encoder_loaded", True):
            return
        import safetensors

        t0 = time.perf_counter()
        with torch.inference_mode(False), torch.no_grad():
            existing: dict[str, tuple[torch.device, torch.dtype]] = {}
            for pname, param in enc.named_parameters(recurse=True):
                dev = param.device if param.device.type != "meta" else torch.device("cpu")
                existing[pname] = (dev, param.dtype)
            for bname, buf in enc.named_buffers(recurse=True):
                dev = buf.device if buf.device.type != "meta" else torch.device("cpu")
                existing[bname] = (dev, buf.dtype)
            default_dev, default_dt = next(iter(existing.values()), (torch.device("cpu"), torch.float32))
            enc_sd: dict[str, torch.Tensor] = {}
            with safetensors.safe_open(str(vae_path), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    if k.startswith("encoder."):
                        sub = k[len("encoder.") :]
                        t_dev, t_dt = existing.get(sub, (default_dev, default_dt))
                        enc_sd[sub] = sf.get_tensor(k).to(device=t_dev, dtype=t_dt)
            if not enc_sd:
                raise RuntimeError(
                    f"Lazy-hydration failed: no encoder.* tensors found in {vae_path} (fail-closed)"
                )
            try:
                res = enc.load_state_dict(enc_sd, strict=False, assign=True)
            except TypeError:
                res = enc.load_state_dict(enc_sd, strict=False)
            missing = list(getattr(res, "missing_keys", ()) or ())
            if missing:
                raise RuntimeError(
                    f"Lazy-hydration failed: {len(missing)} encoder.* key(s) missing from {vae_path}: "
                    f"{missing[:VAE_SKIP_ERR_PREVIEW]}"
                )
        handle = getattr(model, "_h3_vae_enc_guard_handle", None)
        if handle is not None:
            try:
                handle.remove()
            except Exception:
                pass
            model._h3_vae_enc_guard_handle = None
        enc._h3_vae_skip_guarded = False
        model._h3_vae_encoder_loaded = True
        print(
            f"[h3-3card] Lazy-hydrated MiniMaxH3VideoVAE encoder.* ({len(enc_sd)} tensors) "
            f"for CPU fallback in {time.perf_counter() - t0:.3f}s",
            flush=True,
        )


def _build_lean_vae_instance(vae_path: str, metadata: dict[str, str] | None = None, device=None):
    """Construct a lean MiniMaxH3VideoVAE instance with skipped decoder blocks + guarded lazy encoder."""
    import comfy.sd as _sd  # type: ignore[import-not-found]

    sd, meta_loaded, skipped, nbytes = _lean_h3_video_vae_sd(vae_path)
    eff_meta = metadata if metadata is not None else meta_loaded
    _VAE_SKIP_TL.active = True
    try:
        vae = _sd.VAE(sd=sd, metadata=eff_meta, device=device) if device is not None else _sd.VAE(sd=sd, metadata=eff_meta)
    finally:
        _VAE_SKIP_TL.active = False
    vae.throw_exception_if_invalid()
    fsm = vae.first_stage_model
    named = dict(fsm.named_parameters(recurse=True))
    named.update(dict(fsm.named_buffers(recurse=True)))
    bad = []
    for k, (shape, _dt) in skipped.items():
        p = named.get(k)
        if p is None:
            bad.append(f"{k}: skipped, missing from constructed MiniMaxH3VideoVAE")
        elif tuple(p.shape) != shape:
            bad.append(f"{k}: constructed {tuple(p.shape)} != checkpoint {shape}")
    if bad:
        raise RuntimeError(
            f"H3_VAE_WEIGHTS=skip refused ({len(bad)} mismatches): " + "; ".join(bad[:VAE_SKIP_ERR_PREVIEW])
        )
    fast_cfg: dict[str, Any] = {}
    fsm._h3_vae_skipped_path = str(vae_path)
    fsm._h3_vae_encoder_loaded = False
    fsm._h3_vae_fast_cfg = fast_cfg
    _arm_vae_skip_guards(fsm, "H3_VAE_WEIGHTS=skip")
    vae.patcher.cached_patcher_init = (_reload_lean_vae_patcher, (str(vae_path), eff_meta, device, fast_cfg))
    return vae, len(sd), len(skipped), nbytes


def _reload_lean_vae_patcher(vae_path: str, metadata=None, device=None, fast_cfg: dict[str, Any] | None = None):
    """ComfyUI cached_patcher_init factory keeping reloaded H3 Video VAE lean and card-routed."""
    vae, _nt, _ns, _nb = _build_lean_vae_instance(vae_path, metadata=metadata, device=device)
    if isinstance(fast_cfg, dict) and fast_cfg.get("sock"):
        vae = TTMiniMaxH3FastVAE().run(
            vae, str(fast_cfg["sock"]), int(fast_cfg.get("tile_size", DEFAULT_DECODE_TILE_SIZE))
        )[0]
    return vae.patcher


def _install_lean_vae_loader() -> bool:
    """Idempotently hook ComfyUI VAELoader for opt-in H3_VAE_WEIGHTS=skip (~9.7 GiB CPU RAM cut)."""
    try:
        import comfy.ldm.minimax.vae as _mm_vae  # type: ignore[import-not-found]
        import folder_paths  # type: ignore[import-not-found]
        import nodes as _comfy_nodes  # type: ignore[import-not-found]
    except Exception:
        return False
    vl_cls = getattr(_comfy_nodes, "VAELoader", None)
    if vl_cls is None or getattr(vl_cls.load_vae, "_h3_vae_skip_wrapped", False):
        return False

    orig_load_vae = vl_cls.load_vae
    orig_mm_load_sd = _mm_vae.MiniMaxH3VideoVAE.load_state_dict
    causal_cls = getattr(_mm_vae, "CausalConv3d", None)
    orig_causal_reset = getattr(causal_cls, "reset_parameters", None) if causal_cls is not None else None

    if causal_cls is not None and callable(orig_causal_reset) and not getattr(orig_causal_reset, "_h3_vae_skip_wrapped", False):
        def _lean_causal_reset(self):
            if getattr(_VAE_SKIP_TL, "active", False):
                return None
            return orig_causal_reset(self)

        _lean_causal_reset._h3_vae_skip_wrapped = True
        causal_cls.reset_parameters = _lean_causal_reset

    if not getattr(orig_mm_load_sd, "_h3_vae_skip_wrapped", False):
        def _lean_mm_load_sd(self, state_dict, strict=True, assign=False):
            metas = {k for k, v in state_dict.items() if torch.is_tensor(v) and v.device.type == "meta"}
            if not metas:
                return orig_mm_load_sd(self, state_dict, strict=strict, assign=assign)
            clean_sd = {k: v for k, v in state_dict.items() if k not in metas}
            res = orig_mm_load_sd(self, clean_sd, strict=False, assign=assign)
            missing = [k for k in res.missing_keys if k not in metas]
            unexpected = list(res.unexpected_keys)
            if strict and (missing or unexpected):
                parts = []
                if missing:
                    parts.append(f"Missing key(s) in state_dict: {', '.join(repr(k) for k in missing)}.")
                if unexpected:
                    parts.append(f"Unexpected key(s) in state_dict: {', '.join(repr(k) for k in unexpected)}.")
                raise RuntimeError("Error(s) in loading state_dict for MiniMaxH3VideoVAE:\n\t" + "\n\t".join(parts))
            return torch.nn.modules.module._IncompatibleKeys(missing, unexpected)

        _lean_mm_load_sd._h3_vae_skip_wrapped = True
        _mm_vae.MiniMaxH3VideoVAE.load_state_dict = _lean_mm_load_sd

    def _lean_load_vae(self, vae_name):
        mode = _vae_weight_mode()
        if mode != "skip":
            return orig_load_vae(self, vae_name)
        if vae_name == "pixel_space" or vae_name in getattr(self, "image_taes", ()) or os.path.splitext(str(vae_name))[0] in getattr(self, "video_taes", ()):
            return orig_load_vae(self, vae_name)
        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        if not str(vae_path).lower().endswith((".safetensors", ".sft")):
            return orig_load_vae(self, vae_name)
        try:
            hdr = _read_safetensors_header(vae_path)
        except Exception:
            return orig_load_vae(self, vae_name)
        if not _is_h3_video_vae_header(hdr):
            return orig_load_vae(self, vae_name)

        t0 = time.perf_counter()
        vae, n_total, n_skip, nbytes = _build_lean_vae_instance(str(vae_path))
        print(
            f"[h3-3card] H3_VAE_WEIGHTS=skip: SKIPPED {n_skip} Video VAE tensors = "
            f"{nbytes / VAE_SKIP_GIB_DIV:.3f} GiB FP16 (~{nbytes * VAE_SKIP_FP32_FACTOR / VAE_SKIP_GIB_DIV:.2f} GiB FP32) "
            f"never read; loaded {n_total - n_skip} host tensors in {time.perf_counter() - t0:.3f}s",
            flush=True,
        )
        return (vae,)

    _lean_load_vae._h3_vae_skip_wrapped = True
    vl_cls.load_vae = _lean_load_vae
    print(f"[h3-3card] Lean Video VAE loader hook ARMED (H3_VAE_WEIGHTS={_vae_weight_mode()})", flush=True)
    return True


def arm_all_runtime_fast_paths() -> None:
    """Idempotently arm all host-side MiniMax H3 runtime optimizations before Run 1 conditioning."""
    _install_fast_bong_iter()
    _install_audio_vae_thread_cap()
    _install_parallel_ref_conditioning()
    _install_fast_video_save()
    _install_async_gaussian_noise_prefetch()
    _install_lean_vae_loader()


def _decode_audio_latent_exact(audio_vae, samples: dict) -> dict:
    """Exact mirror of ComfyUI comfy_extras/nodes_audio.py:vae_decode_audio."""
    if "audio_samples" in samples:
        a_lat = samples["audio_samples"]
    else:
        lat = samples["samples"]
        a_lat = lat.unbind()[-1] if getattr(lat, "is_nested", False) else lat
    audio = audio_vae.decode(a_lat).movedim(-1, 1)
    std = torch.std(audio, dim=[1, 2], keepdim=True) * AUDIO_STD_SCALE
    std[std < 1.0] = 1.0
    audio = audio / std
    fsm = getattr(audio_vae, "first_stage_model", None)
    vae_sr = getattr(
        audio_vae,
        "audio_sample_rate_output",
        getattr(
            audio_vae,
            "audio_sample_rate",
            getattr(fsm, "output_sample_rate", DEFAULT_AUDIO_SAMPLE_RATE),
        ),
    )
    sr = samples["sample_rate"] if "sample_rate" in samples else vae_sr
    return {"waveform": audio, "sample_rate": int(sr)}


def _build_comfy_video_from_components(images: torch.Tensor, audio: dict, fps: float):
    """Wrap decoded (images, audio, fps) into ComfyUI VideoFromComponents (returns None outside ComfyUI)."""
    try:
        from fractions import Fraction
        from comfy_api.latest import InputImpl, Types

        return InputImpl.VideoFromComponents(
            Types.VideoComponents(images=images, audio=audio, frame_rate=Fraction(round(float(fps) * 1000), 1000)),
            bit_depth=8,
        )
    except Exception:
        return None


DECODE_AV_DEFAULT_LUFS = 0.0
DECODE_AV_MIN_LUFS = -30.0
DECODE_AV_MAX_LUFS = 0.0
DECODE_AV_LUFS_STEP = 1.0


def _apply_optional_lufs_normalization(audio: dict, target_lufs: float) -> dict:
    """Optionally normalize decoded BigVGAN audio to target_lufs (e.g. -16.0 LUFS) before AAC pre-encode."""
    tgt = float(target_lufs)
    if tgt >= 0.0 or not isinstance(audio, dict) or "waveform" not in audio:
        return audio
    tools_root = os.path.dirname(os.path.abspath(__file__))
    if tools_root not in sys.path:
        sys.path.insert(0, tools_root)
    h3_card_dir = "./tt_minimax_h3"
    if os.path.isdir(h3_card_dir) and h3_card_dir not in sys.path:
        sys.path.append(h3_card_dir)
    import h3_audio_gate as ag

    wf = audio["waveform"]
    sr = int(audio.get("sample_rate", ag.EXPECTED_SAMPLE_RATE))
    wf_np = wf.detach().float().cpu().numpy() if torch.is_tensor(wf) else wf
    norm_np, info = ag.normalize_waveform_lufs(wf_np, sample_rate=sr, target_lufs=tgt)
    out_t = torch.from_numpy(norm_np.copy())
    if torch.is_tensor(wf):
        out_t = out_t.to(dtype=wf.dtype, device=wf.device)
    print(
        f"[h3-3card] Audio LUFS normalized: {info['input_lufs']} -> {info['output_lufs']} LUFS "
        f"(gain={info['applied_gain_db']:+.2f} dB, peak={info['peak_db']} dBFS, limited={info['peak_limited']})",
        flush=True,
    )
    out = dict(audio)
    out["waveform"] = out_t
    return out


class TTMiniMaxH3DecodeAV:
    """Concurrent Video VAE (4x Blackhole P150) + Audio VAE (CPU) decoder + Video bundler (bit-exact)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "video_vae": ("VAE",),
                "audio_vae": ("VAE",),
            },
            "optional": {
                "fps": (
                    "FLOAT",
                    {
                        "default": DECODE_AV_DEFAULT_FPS,
                        "min": DECODE_AV_MIN_FPS,
                        "max": DECODE_AV_MAX_FPS,
                        "step": 0.5,
                    },
                ),
                "normalize_lufs": (
                    "FLOAT",
                    {
                        "default": DECODE_AV_DEFAULT_LUFS,
                        "min": DECODE_AV_MIN_LUFS,
                        "max": DECODE_AV_MAX_LUFS,
                        "step": DECODE_AV_LUFS_STEP,
                        "tooltip": "0.0 = off (raw audio); e.g. -16.0 normalizes integrated loudness to -16 LUFS (-1 dBTP ceiling).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("VIDEO", "IMAGE", "AUDIO")
    RETURN_NAMES = ("video", "images", "audio")
    FUNCTION = "decode"
    CATEGORY = "MinimaxH3/3Card"

    def decode(
        self,
        samples: dict,
        video_vae,
        audio_vae,
        fps: float = DECODE_AV_DEFAULT_FPS,
        normalize_lufs: float = DECODE_AV_DEFAULT_LUFS,
    ):
        arm_all_runtime_fast_paths()
        _check_comfy_interrupted()
        lat = samples["samples"]
        stashed = consume_decoded_av(lat, normalize_lufs=float(normalize_lufs))
        if stashed is not None:
            images, audio = stashed
            print(
                f"[h3-3card] Reused quality-gate decoded AV ({int(images.shape[0])}f, 0.00s duplicate decode saved)",
                flush=True,
            )
            video = _build_comfy_video_from_components(images, audio, float(fps))
            return (video, images, audio)
        v_lat = lat.unbind()[0] if getattr(lat, "is_nested", False) else lat
        in_inf_mode = torch.is_inference_mode_enabled()

        v_fsm = getattr(video_vae, "first_stage_model", None)
        expected_frames: int | None = None
        if v_fsm is not None and hasattr(v_fsm, "decode_output_shape") and getattr(v_lat, "ndim", 0) == VIDEO_LATENT_NDIM:
            try:
                expected_frames = int(v_fsm.decode_output_shape(v_lat.shape)[2])
            except Exception:
                expected_frames = None

        timings = {"video": 0.0, "audio": 0.0}

        def _run_video():
            tv0 = time.perf_counter()
            with torch.inference_mode(in_inf_mode), torch.no_grad():
                imgs = video_vae.decode(v_lat)
                if imgs.ndim == 5:
                    imgs = imgs[0] if imgs.shape[0] == 1 else imgs.reshape(-1, imgs.shape[-3], imgs.shape[-2], imgs.shape[-1])
                timings["video"] = time.perf_counter() - tv0
                return imgs

        def _run_audio():
            ta0 = time.perf_counter()
            _CONCURRENT_AV_STATE.active = True
            try:
                with torch.inference_mode(in_inf_mode), torch.no_grad():
                    out_a = _decode_audio_latent_exact(audio_vae, samples)
                    out_a = _apply_optional_lufs_normalization(out_a, float(normalize_lufs))
                    if expected_frames is not None and expected_frames > 0:
                        _preencode_aac_track(out_a, expected_frames, float(fps))
                    timings["audio"] = time.perf_counter() - ta0
                    return out_a
            finally:
                _CONCURRENT_AV_STATE.active = False

        t0 = time.perf_counter()
        prev_sup = bool(getattr(_SHARED_RT.suppress_stream_pipe_tl, "active", False))
        non_24fps = abs(float(fps) - float(STREAM_MP4_FPS)) > FPS_MATCH_EPS
        if non_24fps and not prev_sup:
            set_suppress_stream_pipe(True)
        try:
            with _CpuThreadCap(VAE_DECODE_CONCURRENT_THREADS):
                with ThreadPoolExecutor(max_workers=DECODE_AV_WORKERS, thread_name_prefix="h3-dec-av") as pool:
                    f_aud = pool.submit(_run_audio)
                    images = _run_video()
                    audio = f_aud.result()
        except BaseException:
            discard_preencoded_streams()
            raise
        finally:
            if non_24fps and not prev_sup:
                set_suppress_stream_pipe(False)
        dt = time.perf_counter() - t0
        print(
            f"[h3-3card] Concurrent AV decode ({int(images.shape[0])}f: "
            f"video={timings['video']:.2f}s audio={timings['audio']:.2f}s, total={dt:.2f}s)",
            flush=True,
        )
        video = _build_comfy_video_from_components(images, audio, float(fps))
        return (video, images, audio)


arm_all_runtime_fast_paths()

NODE_CLASS_MAPPINGS = {
    "TTMiniMaxH3Qwen3VLCard2": TTMiniMaxH3Qwen3VLCard2,
    "TTMiniMaxH3FastVAE": TTMiniMaxH3FastVAE,
    "TTMiniMaxH3ProfileSwitch": TTMiniMaxH3ProfileSwitch,
    "TTMiniMaxH3AVGuider": TTMiniMaxH3AVGuider,
    "TTMiniMaxH3DecodeAV": TTMiniMaxH3DecodeAV,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TTMiniMaxH3Qwen3VLCard2": "MiniMax H3 · Card 2 Qwen3-VL-32B (0 RAM)",
    "TTMiniMaxH3FastVAE": "MiniMax H3 · Fast DP=2 Video VAE (Cards 0,1)",
    "TTMiniMaxH3ProfileSwitch": "MiniMax H3 · Card Server Profile Check",
    "TTMiniMaxH3AVGuider": "MiniMax H3 · AV Sigma-Windowed APG/CFG Guider",
    "TTMiniMaxH3DecodeAV": "MiniMax H3 · Parallel Video+Audio VAE Decode",
}
