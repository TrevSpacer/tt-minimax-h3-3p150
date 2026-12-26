# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Security-hardened NVMe pre-tilized flatbuffer weight cache for 4x Blackhole P150.

Caches pre-sharded, pre-tilized `ttnn` mesh tensors via `ttnn.dump_tensor` / `ttnn.load_tensor`
to cut cold `h6-card-h3family.service` boot time 3-4x with bit-exact (`max_diff == 0.0`) parity.

Security & Integrity Invariants:
  - Strict CWE-22 containment: cache keys are pure BLAKE2b hex digests; tensor filenames are pure
    alphanumeric/underscore `.tensorbin` basenames with zero path separators or symlinks.
  - Manifest validation checks schema version, source safetensors canonical path + size + mtime_ns,
    ttnn version, architecture/profile signature, exact tensor file set, exact byte sizes, regular
    file type (`S_ISREG`), and current UID ownership.
  - Zero pickle / zero `torch.load`: only JSON manifest + C++ `ttnn` FlatBuffers.
  - Atomic manifest commit (`tmp` + `os.replace`) written LAST after every tensor file succeeds.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import tempfile
import threading
from typing import Any, Sequence

CACHE_SCHEMA_VERSION = 1
DEFAULT_WEIGHT_CACHE_DIR = os.path.expanduser("~/.cache/h3_tt_weights")
DEFAULT_REF_NVME_CACHE_DIR = os.path.expanduser("~/.cache/h3_ref_nvme")
CACHE_KEY_HEX_BYTES = 12
CACHE_DIR_MODE = 0o700
CACHE_FILE_MODE = 0o600
MANIFEST_MAX_BYTES = 16 * 1024 * 1024
MANIFEST_FILENAME = "manifest.json"
SAFE_TENSOR_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.tensorbin$")
SAFE_COMPONENT_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
SAFE_DISK_KEY_RE = re.compile(r"^[0-9a-f]{16,64}$")
DISK_CACHE_MAGIC = b"H3TBIN01"
DISK_CACHE_HDR_STRUCT = "<I"
DISK_CACHE_HDR_LEN_BYTES = 4
DISK_CACHE_HDR_MAX_BYTES = 1 * 1024 * 1024
DISK_CACHE_DEFAULT_MAX_ENTRY_BYTES = 256 * 1024 * 1024
DISK_CACHE_DEFAULT_MAX_ENTRIES = 128
DISK_CACHE_DEFAULT_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
DISK_CACHE_QWEN_VIT_DEFAULT_MAX_BYTES = 8 * 1024 * 1024 * 1024
GIB_BYTES = 1024 * 1024 * 1024
DISK_CACHE_NAMESPACE_DEFAULT_BYTES: dict[str, int] = {
    "qwen_vit": DISK_CACHE_QWEN_VIT_DEFAULT_MAX_BYTES,
}
DEFAULT_SYSFS_TT_DIR = "/sys/class/tenstorrent"
MIN_HEALTHY_PCIE_GT_S = 16.0
MIN_HEALTHY_PCIE_WIDTH = 16
_TT_NODE_RE = re.compile(r"^tenstorrent!([0-9]+)$")
_PCIE_GT_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*GT/s")
DISK_CACHE_SUFFIX = ".h3bin"
DISK_CACHE_SCHEMA_VERSION = 1
DISK_CACHE_MAX_NDIM = 8
DISK_CACHE_ALLOWED_DTYPES: dict[str, int] = {
    "float32": 4,
    "bfloat16": 2,
    "float16": 2,
    "int64": 8,
    "int32": 4,
    "uint8": 1,
}


def ref_nvme_cache_enabled() -> bool:
    return os.environ.get("H3_REF_NVME_CACHE", "0").strip().lower() in ("1", "true", "yes", "on")


def get_ref_nvme_cache_root() -> Path:
    raw = os.environ.get("H3_REF_NVME_CACHE_DIR", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    return Path(DEFAULT_REF_NVME_CACHE_DIR)


def get_ref_nvme_max_bytes(namespace: str) -> int:
    """Return configured byte cap for an NVMe tensor cache namespace (8 GiB default for qwen_vit, 2 GiB others)."""
    ns_norm = re.sub(r"[^A-Za-z0-9]", "_", str(namespace or "")).upper()
    for env_key in (f"H3_REF_NVME_MAX_GIB_{ns_norm}", "H3_REF_NVME_MAX_GIB"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            try:
                val = float(raw)
                if val > 0.0:
                    return max(1024 * 1024, int(round(val * GIB_BYTES)))
            except ValueError:
                pass
    return int(DISK_CACHE_NAMESPACE_DEFAULT_BYTES.get(namespace, DISK_CACHE_DEFAULT_MAX_TOTAL_BYTES))


def _read_sysfs_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _parse_aer_total(raw: str | None, key: str) -> int:
    if not raw:
        return 0
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0] == key:
            try:
                return max(0, int(parts[1]))
            except ValueError:
                return 0
    return 0


def collect_passive_pcie_telemetry(sysfs_class_dir: str = DEFAULT_SYSFS_TT_DIR) -> dict[str, Any]:
    """100% passive sysfs PCIe link speed/width, AER counters, and fan RPMs across Tenstorrent cards (zero tt-smi)."""
    cls_path = Path(sysfs_class_dir)
    pcie_links: list[dict[str, Any]] = []
    fan_rpms: dict[str, int | None] = {}
    degraded_links = 0
    aer_cor_total = 0
    aer_nonfatal_total = 0

    if not cls_path.is_dir():
        return {
            "pcie_links": pcie_links,
            "degraded_links": degraded_links,
            "aer_cor_total": aer_cor_total,
            "aer_nonfatal_total": aer_nonfatal_total,
            "fan_rpms": fan_rpms,
        }

    nodes: list[tuple[int, Path]] = []
    try:
        for entry in cls_path.iterdir():
            m = _TT_NODE_RE.match(entry.name)
            if m:
                nodes.append((int(m.group(1)), entry))
    except OSError:
        nodes = []
    nodes.sort(key=lambda item: item[0])

    for dev_id, node_path in nodes:
        dev_dir = node_path / "device"
        cur_spd = _read_sysfs_text(dev_dir / "current_link_speed")
        max_spd = _read_sysfs_text(dev_dir / "max_link_speed")
        cur_wid_raw = _read_sysfs_text(dev_dir / "current_link_width")
        cur_wid = int(cur_wid_raw) if (cur_wid_raw and cur_wid_raw.isdigit()) else None
        gt_m = _PCIE_GT_RE.search(cur_spd or "")
        cur_gt = float(gt_m.group(1)) if gt_m else None
        degraded = (
            cur_gt is None
            or cur_gt < MIN_HEALTHY_PCIE_GT_S
            or cur_wid is None
            or cur_wid < MIN_HEALTHY_PCIE_WIDTH
        )
        if degraded:
            degraded_links += 1

        cor = _parse_aer_total(_read_sysfs_text(dev_dir / "aer_dev_correctable"), "TOTAL_ERR_COR")
        nf = _parse_aer_total(_read_sysfs_text(dev_dir / "aer_dev_nonfatal"), "TOTAL_ERR_NONFATAL")
        aer_cor_total += cor
        aer_nonfatal_total += nf

        rpm_val: int | None = None
        hwmon_root = dev_dir / "hwmon"
        if hwmon_root.is_dir():
            try:
                for hm in sorted(hwmon_root.iterdir()):
                    raw_rpm = _read_sysfs_text(hm / "fan1_input")
                    if raw_rpm is not None and raw_rpm.isdigit():
                        rpm_val = int(raw_rpm)
                        break
            except OSError:
                rpm_val = None
        fan_rpms[str(dev_id)] = rpm_val
        pcie_links.append(
            {
                "dev_id": dev_id,
                "current_link_speed": cur_spd,
                "current_gt_s": cur_gt,
                "current_link_width": cur_wid,
                "max_link_speed": max_spd,
                "aer_cor": cor,
                "aer_nonfatal": nf,
                "degraded": degraded,
            }
        )

    return {
        "pcie_links": pcie_links,
        "degraded_links": degraded_links,
        "aer_cor_total": aer_cor_total,
        "aer_nonfatal_total": aer_nonfatal_total,
        "fan_rpms": fan_rpms,
    }


def weight_cache_enabled() -> bool:
    return os.environ.get("H3_WEIGHT_CACHE", "1").strip() not in ("0", "false", "False", "off")


def get_weight_cache_root() -> Path:
    raw = os.environ.get("H3_WEIGHT_CACHE_DIR", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    return Path(DEFAULT_WEIGHT_CACHE_DIR)


def _source_stat(source_ckpt: str | Path) -> tuple[str, int, int]:
    real = os.path.realpath(str(source_ckpt))
    st = os.stat(real)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Weight cache source is not a regular file: {real}")
    return real, int(st.st_size), int(st.st_mtime_ns)


def compute_cache_key(source_ckpt: str | Path, component: str, sig: dict[str, Any]) -> str:
    if not SAFE_COMPONENT_RE.match(component):
        raise ValueError(f"Unsafe weight cache component name: {component!r}")
    real, size, mtime_ns = _source_stat(source_ckpt)
    payload = json.dumps(
        {
            "v": CACHE_SCHEMA_VERSION,
            "component": component,
            "source_real": real,
            "source_size": size,
            "source_mtime_ns": mtime_ns,
            "sig": sig,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=CACHE_KEY_HEX_BYTES).hexdigest()
    return f"{component}_{digest}"


def resolve_cache_dir(cache_root: str | Path, source_ckpt: str | Path, *, component: str, sig: dict[str, Any]) -> Path:
    root = Path(os.path.realpath(str(cache_root)))
    key = compute_cache_key(source_ckpt, component, sig)
    cand = (root / key).resolve()
    if cand.parent != root or cand.name != key:
        raise ValueError(f"Weight cache dir escapes root: {cand}")
    return cand


def safe_tensor_path(cache_dir: str | Path, filename: str) -> Path:
    if (
        not isinstance(filename, str)
        or not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or "\x00" in filename
        or not SAFE_TENSOR_NAME_RE.match(filename)
    ):
        raise ValueError(f"Rejected unsafe weight cache tensor filename: {filename!r}")
    base = Path(os.path.realpath(str(cache_dir)))
    raw = base / filename
    if raw.is_symlink():
        raise ValueError(f"Rejected symlink weight cache tensor: {raw}")
    cand = raw.resolve()
    if cand.parent != base or cand.name != filename:
        raise ValueError(f"Weight cache tensor path escapes cache dir: {cand}")
    return cand


def write_manifest_atomic(
    cache_dir: str | Path,
    source_ckpt: str | Path,
    *,
    files: Sequence[str],
    sig: dict[str, Any],
) -> Path:
    cdir = Path(os.path.realpath(str(cache_dir)))
    cdir.mkdir(parents=True, exist_ok=True, mode=CACHE_DIR_MODE)
    os.chmod(cdir, CACHE_DIR_MODE)
    real, size, mtime_ns = _source_stat(source_ckpt)
    my_uid = os.getuid()
    file_sizes: dict[str, int] = {}
    for fname in files:
        tp = safe_tensor_path(cdir, fname)
        st = os.lstat(tp)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != my_uid or st.st_size <= 0:
            raise ValueError(f"Weight cache tensor file missing or invalid: {tp}")
        file_sizes[fname] = int(st.st_size)

    manifest = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "complete": True,
        "source_real": real,
        "source_size": size,
        "source_mtime_ns": mtime_ns,
        "sig": sig,
        "files": file_sizes,
    }
    dst = cdir / MANIFEST_FILENAME
    fd, tmp_name = tempfile.mkstemp(prefix=".manifest_", suffix=".tmp", dir=str(cdir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, sort_keys=True, separators=(",", ":"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dst)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return dst


def validate_cache_dir(
    cache_dir: str | Path,
    source_ckpt: str | Path,
    *,
    expected_files: Sequence[str],
    sig: dict[str, Any],
) -> bool:
    try:
        raw_dir = Path(str(cache_dir))
        if raw_dir.is_symlink():
            return False
        cdir = Path(os.path.realpath(str(raw_dir)))
        my_uid = os.getuid()
        dst = os.lstat(cdir)
        if not stat.S_ISDIR(dst.st_mode) or dst.st_uid != my_uid:
            return False
        manifest_path = cdir / MANIFEST_FILENAME
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(manifest_path), flags)
        try:
            mst = os.fstat(fd)
            if not stat.S_ISREG(mst.st_mode) or mst.st_uid != my_uid or mst.st_size <= 0 or mst.st_size > MANIFEST_MAX_BYTES:
                return False
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                manifest = json.load(fh)
        finally:
            if fd >= 0:
                os.close(fd)
        if not isinstance(manifest, dict):
            return False
        if manifest.get("schema_version") != CACHE_SCHEMA_VERSION or manifest.get("complete") is not True:
            return False
        real, size, mtime_ns = _source_stat(source_ckpt)
        if (
            manifest.get("source_real") != real
            or manifest.get("source_size") != size
            or manifest.get("source_mtime_ns") != mtime_ns
            or manifest.get("sig") != sig
        ):
            return False
        files_map = manifest.get("files")
        if not isinstance(files_map, dict):
            return False
        exp_set = set(expected_files)
        if set(files_map.keys()) != exp_set:
            return False
        for fname in expected_files:
            tp = safe_tensor_path(cdir, fname)
            st = os.lstat(tp)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != my_uid:
                return False
            exp_sz = int(files_map[fname])
            if exp_sz <= 0 or st.st_size != exp_sz:
                return False
        return True
    except Exception:
        return False


def invalidate_manifest(cache_dir: str | Path) -> None:
    try:
        mp = Path(os.path.realpath(str(cache_dir))) / MANIFEST_FILENAME
        if mp.is_file() and not mp.is_symlink():
            mp.unlink()
    except OSError:
        pass


class NvmeTensorDiskCache:
    """Security-hardened 0o700 O_NOFOLLOW zero-pickle BLAKE2b NVMe cache for ref latents & ViT embeddings."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        namespace: str,
        max_entries: int = DISK_CACHE_DEFAULT_MAX_ENTRIES,
        max_total_bytes: int | None = None,
        max_entry_bytes: int = DISK_CACHE_DEFAULT_MAX_ENTRY_BYTES,
    ) -> None:
        if not SAFE_COMPONENT_RE.match(namespace):
            raise ValueError(f"Unsafe NVMe cache namespace: {namespace!r}")
        self.namespace = namespace
        self.cache_dir = Path(os.path.expanduser(str(cache_dir)))
        self.max_entries = max(1, int(max_entries))
        eff_max_bytes = get_ref_nvme_max_bytes(namespace) if max_total_bytes is None else int(max_total_bytes)
        self.max_total_bytes = max(1024, eff_max_bytes)
        self.max_entry_bytes = max(1024, int(max_entry_bytes))
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._writes = 0

    def stats(self) -> dict[str, Any]:
        entries = 0
        total_bytes = 0
        prefix = f"{self.namespace}_"
        with self._lock:
            my_uid = os.getuid()
            if self.cache_dir.is_dir() and not self.cache_dir.is_symlink():
                try:
                    for p in self.cache_dir.iterdir():
                        if not (p.name.startswith(prefix) and p.name.endswith(DISK_CACHE_SUFFIX)):
                            continue
                        try:
                            st = os.lstat(p)
                        except OSError:
                            continue
                        if stat.S_ISREG(st.st_mode) and st.st_uid == my_uid:
                            entries += 1
                            total_bytes += int(st.st_size)
                except OSError:
                    pass
            return {
                "namespace": self.namespace,
                "entries": entries,
                "bytes": total_bytes,
                "max_bytes": self.max_total_bytes,
                "hits": int(self._hits),
                "misses": int(self._misses),
                "writes": int(self._writes),
            }

    def _open_dir_fd(self, *, create: bool) -> tuple[int, Path]:
        raw = self.cache_dir
        if raw.is_symlink():
            raise ValueError(f"Refusing symlink NVMe cache dir: {raw}")
        if create:
            raw.mkdir(parents=True, exist_ok=True, mode=CACHE_DIR_MODE)
        dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        dir_fd = os.open(str(raw), dflags)
        try:
            st = os.fstat(dir_fd)
            if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
                raise ValueError(f"NVMe cache dir failed S_ISDIR/uid check: {raw}")
            if create:
                os.fchmod(dir_fd, CACHE_DIR_MODE)
            return dir_fd, Path(os.path.realpath(str(raw)))
        except Exception:
            os.close(dir_fd)
            raise

    def _ensure_dir_locked(self) -> Path:
        dir_fd, cdir = self._open_dir_fd(create=True)
        os.close(dir_fd)
        return cdir

    def _entry_path(self, cdir: Path, key_hex: str) -> Path:
        if not isinstance(key_hex, str) or not SAFE_DISK_KEY_RE.match(key_hex):
            raise ValueError(f"Rejected unsafe NVMe cache key: {key_hex!r}")
        fname = f"{self.namespace}_{key_hex}{DISK_CACHE_SUFFIX}"
        cand = cdir / fname
        if cand.parent != cdir or cand.name != fname:
            raise ValueError(f"NVMe cache path escapes cache dir: {cand}")
        return cand

    def _prune_locked(self, cdir: Path) -> None:
        prefix = f"{self.namespace}_"
        entries: list[tuple[float, int, Path]] = []
        total_bytes = 0
        try:
            for p in cdir.iterdir():
                if not (p.name.startswith(prefix) and p.name.endswith(DISK_CACHE_SUFFIX)):
                    continue
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
                    continue
                entries.append((float(st.st_mtime), int(st.st_size), p))
                total_bytes += int(st.st_size)
        except OSError:
            return
        if len(entries) <= self.max_entries and total_bytes <= self.max_total_bytes:
            return
        entries.sort(key=lambda item: item[0])
        while entries and (len(entries) > self.max_entries or total_bytes > self.max_total_bytes):
            _mt, sz, victim = entries.pop(0)
            try:
                victim.unlink()
                total_bytes -= sz
            except OSError:
                pass

    def get(self, key_hex: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        if not isinstance(key_hex, str) or not SAFE_DISK_KEY_RE.match(key_hex):
            return None
        import torch

        with self._lock:
            dir_fd = -1
            fd = -1
            try:
                dir_fd, cdir = self._open_dir_fd(create=False)
                ep = self._entry_path(cdir, key_hex)
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(ep.name, flags, dir_fd=dir_fd)
                st = os.fstat(fd)
                if (
                    not stat.S_ISREG(st.st_mode)
                    or st.st_uid != os.getuid()
                    or st.st_size <= len(DISK_CACHE_MAGIC) + DISK_CACHE_HDR_LEN_BYTES
                    or st.st_size > self.max_entry_bytes
                ):
                    return None
                try:
                    os.utime(fd, None)
                except OSError:
                    pass
                with os.fdopen(fd, "rb") as fh:
                    fd = -1
                    raw = fh.read(self.max_entry_bytes + 1)
                if len(raw) > self.max_entry_bytes or not raw.startswith(DISK_CACHE_MAGIC):
                    return None
                hdr_off = len(DISK_CACHE_MAGIC)
                hdr_len = struct.unpack(DISK_CACHE_HDR_STRUCT, raw[hdr_off : hdr_off + DISK_CACHE_HDR_LEN_BYTES])[0]
                if hdr_len == 0 or hdr_len > DISK_CACHE_HDR_MAX_BYTES:
                    return None
                body_off = hdr_off + DISK_CACHE_HDR_LEN_BYTES + hdr_len
                if body_off > len(raw):
                    return None
                hdr = json.loads(raw[hdr_off + DISK_CACHE_HDR_LEN_BYTES : body_off].decode("utf-8"))
                if not isinstance(hdr, dict) or hdr.get("v") != DISK_CACHE_SCHEMA_VERSION:
                    return None
                specs = hdr.get("tensors")
                meta = hdr.get("meta")
                if not isinstance(specs, list) or not isinstance(meta, dict):
                    return None
                payload = memoryview(raw)[body_off:]
                tensors: dict[str, Any] = {}
                for sp in specs:
                    if not isinstance(sp, dict):
                        return None
                    name = sp.get("name")
                    dt_name = sp.get("dtype")
                    shape = sp.get("shape")
                    off_raw = sp.get("offset", -1)
                    nb_raw = sp.get("nbytes", -1)
                    if isinstance(off_raw, bool) or isinstance(nb_raw, bool):
                        return None
                    off = int(off_raw)
                    nb = int(nb_raw)
                    if (
                        not isinstance(name, str)
                        or not name
                        or dt_name not in DISK_CACHE_ALLOWED_DTYPES
                        or not isinstance(shape, list)
                        or len(shape) > DISK_CACHE_MAX_NDIM
                        or any((isinstance(d, bool) or not isinstance(d, int) or d < 0) for d in shape)
                        or off < 0
                        or nb < 0
                        or (off + nb) > len(payload)
                    ):
                        return None
                    numel = 1
                    for d in shape:
                        numel *= d
                    if numel * DISK_CACHE_ALLOWED_DTYPES[dt_name] != nb:
                        return None
                    dt = getattr(torch, dt_name)
                    if nb == 0:
                        t_out = torch.empty(shape, dtype=dt)
                    else:
                        buf = bytearray(payload[off : off + nb])
                        t_out = torch.frombuffer(buf, dtype=dt).reshape(shape)
                    tensors[name] = t_out
                self._hits += 1
                return tensors, dict(meta)
            except (OSError, ValueError):
                self._misses += 1
                return None
            except Exception:
                self._misses += 1
                return None
            finally:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                if dir_fd >= 0:
                    try:
                        os.close(dir_fd)
                    except OSError:
                        pass

    def put(self, key_hex: str, tensors: dict[str, Any], *, meta: dict[str, Any] | None = None) -> Path:
        if not isinstance(key_hex, str) or not SAFE_DISK_KEY_RE.match(key_hex):
            raise ValueError(f"Rejected unsafe NVMe cache key: {key_hex!r}")
        import torch

        specs: list[dict[str, Any]] = []
        blobs: list[bytes] = []
        off = 0
        for name, t_in in tensors.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Invalid tensor name in NVMe cache: {name!r}")
            t = t_in.detach().cpu().contiguous()
            dt_name = str(t.dtype).replace("torch.", "")
            if dt_name not in DISK_CACHE_ALLOWED_DTYPES:
                raise ValueError(f"Unsupported NVMe cache dtype: {dt_name!r}")
            raw_b = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() > 0 else b""
            nb = len(raw_b)
            specs.append(
                {
                    "name": name,
                    "dtype": dt_name,
                    "shape": [int(d) for d in t.shape],
                    "offset": off,
                    "nbytes": nb,
                }
            )
            blobs.append(raw_b)
            off += nb
        hdr_bytes = json.dumps(
            {"v": DISK_CACHE_SCHEMA_VERSION, "meta": dict(meta or {}), "tensors": specs},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(hdr_bytes) > DISK_CACHE_HDR_MAX_BYTES:
            raise ValueError("NVMe cache header exceeds max size")
        total_len = len(DISK_CACHE_MAGIC) + DISK_CACHE_HDR_LEN_BYTES + len(hdr_bytes) + off
        if total_len > self.max_entry_bytes:
            raise ValueError(f"NVMe cache entry {total_len} B exceeds max {self.max_entry_bytes} B")

        with self._lock:
            cdir = self._ensure_dir_locked()
            dst = self._entry_path(cdir, key_hex)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{self.namespace}_", suffix=".tmp", dir=str(cdir))
            try:
                os.fchmod(fd, CACHE_FILE_MODE)
                with os.fdopen(fd, "wb") as fh:
                    fd = -1
                    fh.write(DISK_CACHE_MAGIC)
                    fh.write(struct.pack(DISK_CACHE_HDR_STRUCT, len(hdr_bytes)))
                    fh.write(hdr_bytes)
                    for b in blobs:
                        if b:
                            fh.write(b)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, dst)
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
            self._writes += 1
            self._prune_locked(cdir)
            return dst


def summarize_ref_nvme_cache(cache_root: str | Path | None = None) -> dict[str, Any]:
    """Passive O_NOFOLLOW summary of ~/.cache/h3_ref_nvme entries & bytes grouped by namespace."""
    root = Path(os.path.expanduser(str(cache_root))) if cache_root is not None else get_ref_nvme_cache_root()
    by_ns: dict[str, dict[str, int]] = {}
    total_entries = 0
    total_bytes = 0
    if not root.is_dir() or root.is_symlink():
        return {"root": str(root), "entries": 0, "bytes": 0, "by_namespace": by_ns}
    my_uid = os.getuid()
    try:
        for p in root.iterdir():
            if not p.name.endswith(DISK_CACHE_SUFFIX):
                continue
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_uid != my_uid:
                continue
            stem = p.name[: -len(DISK_CACHE_SUFFIX)]
            parts = stem.rsplit("_", 1)
            ns = parts[0] if len(parts) == 2 and SAFE_COMPONENT_RE.match(parts[0]) else "other"
            rec = by_ns.setdefault(ns, {"entries": 0, "bytes": 0})
            rec["entries"] += 1
            rec["bytes"] += int(st.st_size)
            total_entries += 1
            total_bytes += int(st.st_size)
    except OSError:
        pass
    return {
        "root": str(root),
        "entries": total_entries,
        "bytes": total_bytes,
        "by_namespace": by_ns,
    }


def _safe_dir_bytes(dir_path: Path, my_uid: int) -> int:
    total = 0
    try:
        for entry in dir_path.iterdir():
            try:
                st = os.lstat(entry)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_uid == my_uid:
                total += int(st.st_size)
    except OSError:
        pass
    return total


def _safe_rmtree_flat_cache_dir(root_real: Path, cand_dir: Path, my_uid: int) -> bool:
    """Safely remove one validated flatbuffer cache dir under root_real (strict CWE-22 + dir_fd O_NOFOLLOW + UID)."""
    if cand_dir.is_symlink():
        return False
    cname = cand_dir.name
    if not cname or "/" in cname or cname in (".", ".."):
        return False
    resolved = cand_dir.resolve()
    if resolved.parent != root_real or resolved.name != cname:
        return False
    dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    root_fd = -1
    dir_fd = -1
    try:
        root_fd = os.open(str(root_real), dflags)
        rst = os.fstat(root_fd)
        if not stat.S_ISDIR(rst.st_mode) or rst.st_uid != my_uid:
            return False
        dir_fd = os.open(cname, dflags, dir_fd=root_fd)
        dst = os.fstat(dir_fd)
        if not stat.S_ISDIR(dst.st_mode) or dst.st_uid != my_uid:
            return False
        for fname in os.listdir(dir_fd):
            if "/" in fname or fname in (".", ".."):
                continue
            fst = os.lstat(fname, dir_fd=dir_fd)
            if stat.S_ISREG(fst.st_mode) and fst.st_uid == my_uid:
                os.unlink(fname, dir_fd=dir_fd)
        os.close(dir_fd)
        dir_fd = -1
        os.rmdir(cname, dir_fd=root_fd)
        return True
    except OSError:
        return False
    finally:
        if dir_fd >= 0:
            try:
                os.close(dir_fd)
            except OSError:
                pass
        if root_fd >= 0:
            try:
                os.close(root_fd)
            except OSError:
                pass


def inspect_and_prune_weight_caches(
    weight_root: str | Path | None = None,
    ref_root: str | Path | None = None,
    *,
    prune_stale: bool = False,
) -> dict[str, Any]:
    """Inspect h3_tt_weights/ + h3_ref_nvme/ and optionally remove stale flatbuffer dirs whose source ckpt changed."""
    w_root = Path(os.path.expanduser(str(weight_root))) if weight_root is not None else get_weight_cache_root()
    ref_summary = summarize_ref_nvme_cache(ref_root)
    active_dirs: list[dict[str, Any]] = []
    stale_dirs: list[dict[str, Any]] = []
    pruned_dirs: list[str] = []
    weight_total_bytes = 0
    my_uid = os.getuid()

    if w_root.is_dir() and not w_root.is_symlink():
        w_real = Path(os.path.realpath(str(w_root)))
        for child in sorted(w_real.iterdir()):
            if child.is_symlink():
                continue
            try:
                cst = os.lstat(child)
            except OSError:
                continue
            if not stat.S_ISDIR(cst.st_mode) or cst.st_uid != my_uid:
                continue
            sz = _safe_dir_bytes(child, my_uid)
            weight_total_bytes += sz
            mpath = child / MANIFEST_FILENAME
            is_stale = False
            reason = "active"
            source_real = None
            fd = -1
            try:
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(str(mpath), flags)
                mst = os.fstat(fd)
                if not stat.S_ISREG(mst.st_mode) or mst.st_uid != my_uid or mst.st_size > MANIFEST_MAX_BYTES:
                    reason = "invalid_manifest"
                else:
                    with os.fdopen(fd, "r", encoding="utf-8") as fh:
                        fd = -1
                        manifest = json.load(fh)
                    if not isinstance(manifest, dict):
                        reason = "invalid_manifest"
                    else:
                        source_real = manifest.get("source_real")
                        exp_sz = manifest.get("source_size")
                        exp_mt = manifest.get("source_mtime_ns")
                        if not isinstance(source_real, str) or not source_real:
                            is_stale = True
                            reason = "missing_source_field"
                        elif (
                            isinstance(exp_sz, bool)
                            or not isinstance(exp_sz, int)
                            or isinstance(exp_mt, bool)
                            or not isinstance(exp_mt, int)
                        ):
                            reason = "invalid_manifest"
                        elif not os.path.isfile(source_real):
                            is_stale = True
                            reason = "source_missing"
                        else:
                            sst = os.stat(source_real)
                            if int(sst.st_size) != exp_sz or int(sst.st_mtime_ns) != exp_mt:
                                is_stale = True
                                reason = "source_stat_mismatch"
            except FileNotFoundError:
                reason = "no_manifest"
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                reason = "unreadable_manifest"
            finally:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

            info = {"name": child.name, "bytes": sz, "source_real": source_real, "reason": reason}
            if is_stale:
                stale_dirs.append(info)
                if prune_stale and _safe_rmtree_flat_cache_dir(w_real, child, my_uid):
                    pruned_dirs.append(child.name)
            else:
                active_dirs.append(info)

    return {
        "weight_root": str(w_root),
        "weight_bytes": weight_total_bytes,
        "active_weight_dirs": active_dirs,
        "stale_weight_dirs": stale_dirs,
        "pruned_weight_dirs": pruned_dirs,
        "ref_nvme": ref_summary,
    }
