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
import threading
import time
import importlib
from pathlib import Path
from typing import Any
import types
import urllib.error
import urllib.parse
import urllib.request
import warnings

import torch


class _FacadeProxy:
    """Live facade proxy backed directly by this module's globals() dict (zero sys.modules aliasing)."""

    __slots__ = ("_ns",)

    def __init__(self, ns: dict[str, Any]) -> None:
        object.__setattr__(self, "_ns", ns)

    def __getattr__(self, name: str) -> Any:
        ns = object.__getattribute__(self, "_ns")
        if name in ns:
            return ns[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__getattribute__(self, "_ns")[name] = value


def _import_3card_helper(name: str) -> Any:
    """Import sibling 3-card leaf module from tools/, public tt_minimax_h3/, or host ./tt_minimax_h3."""
    here = Path(__file__).resolve().parent
    cands = [
        here,
        here.parent / "tt_minimax_h3",
        Path(os.environ.get("H3_3CARD_DIR") or "./tt_minimax_h3"),
    ]
    for cand in cands:
        cand_s = str(cand)
        if cand.is_dir() and (cand / f"{name}.py").is_file():
            if cand_s not in sys.path:
                sys.path.insert(0, cand_s)
            break
    return importlib.import_module(name)


_FACADE = _FacadeProxy(globals())
_vae_fast = _import_3card_helper("h3_3card_vae_fast")
_ref_cond = _import_3card_helper("h3_3card_ref_cond")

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



def _solve_bong_iter_basis(x_: torch.Tensor, eps_: torch.Tensor, eps_prev_: torch.Tensor | None, data_: torch.Tensor, sigma: torch.Tensor, s_: torch.Tensor, h: torch.Tensor, *, A: torch.Tensor, B: torch.Tensor | None, U: torch.Tensor | None, V: torch.Tensor | None, rows: int, cols: int, row: int, row_offset: int, linear_anchor_x0: float = 0.0, exp2lin: bool = False, n_iters: int = BONG_ITER_STEPS) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _vae_fast._solve_bong_iter_basis(_FACADE, x_, eps_, eps_prev_, data_, sigma, s_, h, A=A, B=B, U=U, V=V, rows=rows, cols=cols, row=row, row_offset=row_offset, linear_anchor_x0=linear_anchor_x0, exp2lin=exp2lin, n_iters=n_iters)


def _install_fast_bong_iter() -> bool:
    return _vae_fast._install_fast_bong_iter(_FACADE)


_CPU_THR_LOCK = _SHARED_RT.cpu_thr_lock
_CPU_THR_STACK: list[int] = _SHARED_RT.cpu_thr_stack
_CPU_THR_STATE: dict[str, int] = _SHARED_RT.cpu_thr_state


class _CpuThreadCap(_vae_fast._CpuThreadCap):
    _n3_mod = _FACADE


def _get_audio_resblock_pool() -> ThreadPoolExecutor:
    return _vae_fast._get_audio_resblock_pool(_FACADE)


def _tensor_cache_tag(t: torch.Tensor) -> tuple[int, int]:
    return _vae_fast._tensor_cache_tag(_FACADE, t)


def _patch_audio_vae_module_classes(mod) -> bool:
    return _vae_fast._patch_audio_vae_module_classes(_FACADE, mod)


def _install_audio_vae_thread_cap() -> bool:
    return _vae_fast._install_audio_vae_thread_cap(_FACADE)


def _decode_temporal_pipelined(model, z: torch.Tensor, output_buffer: torch.Tensor | None = None, *, sync_mode: bool = False) -> torch.Tensor:
    return _vae_fast._decode_temporal_pipelined(_FACADE, model, z, output_buffer, sync_mode=sync_mode)


def _vae_tile_prologue(dec, z_tile: torch.Tensor, rope_cache: dict | None = None):
    return _vae_fast._vae_tile_prologue(_FACADE, dec, z_tile, rope_cache)


def _vae_tile_epilogue(dec, out_x: torch.Tensor, meta: tuple, device) -> torch.Tensor:
    return _vae_fast._vae_tile_epilogue(_FACADE, dec, out_x, meta, device)


def _get_vae_stitch_pool() -> ThreadPoolExecutor:
    return _vae_fast._get_vae_stitch_pool(_FACADE)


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
    return _vae_fast._video_frames_fingerprint(_FACADE, t, layout=layout)


def _pop_preencoded_video(key: tuple) -> str | None:
    return _vae_fast._pop_preencoded_video(_FACADE, key)


def _audio_waveform_fingerprint(wf_2d: torch.Tensor, sample_rate: int, layout: str) -> bytes:
    return _vae_fast._audio_waveform_fingerprint(_FACADE, wf_2d, sample_rate, layout)


def _pop_preencoded_audio(key: tuple) -> str | None:
    return _vae_fast._pop_preencoded_audio(_FACADE, key)


def discard_preencoded_streams() -> None:
    return _vae_fast.discard_preencoded_streams(_FACADE)


def _resolve_aac_bitrate() -> int:
    return _vae_fast._resolve_aac_bitrate(_FACADE)


def _preencode_aac_track(audio: dict, n_frames: int, fps: float) -> bool:
    return _vae_fast._preencode_aac_track(_FACADE, audio, n_frames, fps)


class _StreamH264Pipe(_vae_fast._StreamH264Pipe):
    _n3_mod = _FACADE


def _try_import_fast_media():
    return _vae_fast._try_import_fast_media(_FACADE)


def _stitch_decoded_tiles_fast(dec, outs, metas: list[tuple], y_idx: list[int], y_overlap: list[int], x_idx: list[int], x_overlap: list[int], height: int, width: int, z_device) -> torch.Tensor:
    return _vae_fast._stitch_decoded_tiles_fast(_FACADE, dec, outs, metas, y_idx, y_overlap, x_idx, x_overlap, height, width, z_device)


class TTMiniMaxH3FastVAE(_vae_fast.TTMiniMaxH3FastVAE):
    _n3_mod = _FACADE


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



def _stitch_encoded_tiles(model, moments: list[torch.Tensor], y_idx: list[int], y_overlap: list[int], x_idx: list[int], x_overlap: list[int], dtype: torch.dtype, device) -> torch.Tensor:
    return _ref_cond._stitch_encoded_tiles(_FACADE, model, moments, y_idx, y_overlap, x_idx, x_overlap, dtype, device)


def _finalize_encoded_moments(vae, model, moments: torch.Tensor) -> torch.Tensor:
    return _ref_cond._finalize_encoded_moments(_FACADE, vae, model, moments)


def _call_vae_encode_chunks(sock_path: str, tiles: list[torch.Tensor], max_batch_tiles: int) -> list[torch.Tensor]:
    return _ref_cond._call_vae_encode_chunks(_FACADE, sock_path, tiles, max_batch_tiles)


def _get_ref_nvme_cache(namespace: str):
    return _ref_cond._get_ref_nvme_cache(_FACADE, namespace)


def _ref_nvme_key(kind: str, content_hash: bytes, vae = None, model = None) -> str:
    return _ref_cond._ref_nvme_key(_FACADE, kind, content_hash, vae, model)


def _batch_encode_ref_images(vae, img_list: list[torch.Tensor]) -> list[torch.Tensor]:
    return _ref_cond._batch_encode_ref_images(_FACADE, vae, img_list)


def _batch_encode_ref_videos(vae, vid_list: list[torch.Tensor]) -> list[torch.Tensor]:
    return _ref_cond._batch_encode_ref_videos(_FACADE, vae, vid_list)


REF_AUDIO_BATCH_NDIM = 3
DEFAULT_REF_AUDIO_SR = 32000


def _normalize_ref_audio_stereo(waveform: torch.Tensor) -> torch.Tensor:
    return _ref_cond._normalize_ref_audio_stereo(_FACADE, waveform)


def _resample_ref_audio(wav: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    return _ref_cond._resample_ref_audio(_FACADE, wav, sr, target_sr)


def _ref_aud_nvme_key(sr: int, vae_sr: int, content_hash: bytes, audio_vae = None) -> str:
    return _ref_cond._ref_aud_nvme_key(_FACADE, sr, vae_sr, content_hash, audio_vae)


def _encode_ref_audio_cached(audio_vae, audio: dict) -> tuple[torch.Tensor, int]:
    return _ref_cond._encode_ref_audio_cached(_FACADE, audio_vae, audio)


def _run_ref2va_conditioning_parallel(clip, vae, audio_vae, prompt: str, ref_items: list[dict], img_specs: list[tuple[torch.Tensor, int, int]], vid_specs: list[tuple[torch.Tensor, int, int, dict | None]], aud_specs: list[dict]) -> tuple[list, list[dict]]:
    return _ref_cond._run_ref2va_conditioning_parallel(_FACADE, clip, vae, audio_vae, prompt, ref_items, img_specs, vid_specs, aud_specs)


def _install_parallel_ref_conditioning() -> bool:
    return _ref_cond._install_parallel_ref_conditioning(_FACADE)


def _install_fast_video_save() -> bool:
    return _vae_fast._install_fast_video_save(_FACADE)


def _get_noise_prefetch_pool() -> ThreadPoolExecutor:
    return _ref_cond._get_noise_prefetch_pool(_FACADE)


def _patch_noise_generator_module(mod) -> bool:
    return _ref_cond._patch_noise_generator_module(_FACADE, mod)


def _install_async_gaussian_noise_prefetch() -> bool:
    return _ref_cond._install_async_gaussian_noise_prefetch(_FACADE)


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


def vae_weight_mode_override(mode: str | None):
    return _vae_fast.vae_weight_mode_override(_FACADE, mode)


def _vae_weight_mode() -> str:
    return _vae_fast._vae_weight_mode(_FACADE)


def _read_safetensors_header(path: str) -> dict[str, Any]:
    return _vae_fast._read_safetensors_header(_FACADE, path)


def _is_h3_video_vae_header(hdr: dict[str, Any]) -> bool:
    return _vae_fast._is_h3_video_vae_header(_FACADE, hdr)


def _lean_h3_video_vae_sd(path: str) -> tuple[dict[str, torch.Tensor], dict[str, str] | None, dict[str, tuple[tuple[int, ...], torch.dtype]], int]:
    return _vae_fast._lean_h3_video_vae_sd(_FACADE, path)


def _arm_vae_skip_guards(model, reason: str) -> None:
    return _vae_fast._arm_vae_skip_guards(_FACADE, model, reason)


def _hydrate_skipped_vae_encoder(model) -> None:
    return _vae_fast._hydrate_skipped_vae_encoder(_FACADE, model)


def _build_lean_vae_instance(vae_path: str, metadata: dict[str, str] | None = None, device = None):
    return _vae_fast._build_lean_vae_instance(_FACADE, vae_path, metadata, device)


def _reload_lean_vae_patcher(vae_path: str, metadata = None, device = None, fast_cfg: dict[str, Any] | None = None):
    return _vae_fast._reload_lean_vae_patcher(_FACADE, vae_path, metadata, device, fast_cfg)


def _install_lean_vae_loader() -> bool:
    return _vae_fast._install_lean_vae_loader(_FACADE)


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
