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

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import struct
import tempfile
import threading
import time
from typing import Any, Callable, Sequence

CACHE_SCHEMA_VERSION = 1
DEFAULT_WEIGHT_CACHE_DIR = os.path.expanduser("~/.cache/h3_tt_weights")
DEFAULT_REF_NVME_CACHE_DIR = os.path.expanduser("~/.cache/h3_ref_nvme")
CACHE_KEY_HEX_BYTES = 12
CACHE_DIR_MODE = 0o700
CACHE_FILE_MODE = 0o600
MANIFEST_MAX_BYTES = 16 * 1024 * 1024
MANIFEST_FILENAME = "manifest.json"
SAFE_TENSOR_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.(?:tensorbin|safetensors)$")
SAFE_COMPONENT_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
SAFETENSORS_CACHE_FORMAT = "safetensors_v1"
MEMINFO_PATH = Path("/proc/meminfo")
KIB_BYTES = 1024
PREFETCH_DEFAULT_MIN_MEM_AVAIL_GIB = 24.0
PREFETCH_DEFAULT_MAX_MEM_FRAC = 0.40
PREFETCH_READ_CHUNK_BYTES = 4 * 1024 * 1024
PREFETCH_MIN_TMP_NAME_LEN = 5
FADVISE_DEFAULT_WINDOW = 16
PREFETCH_ROUND_DIGITS = 3
SAFE_DISK_KEY_RE = re.compile(r"^[0-9a-f]{16,64}$")
DISK_CACHE_MAGIC = b"H3TBIN01"
DISK_CACHE_HDR_STRUCT = "<I"
DISK_CACHE_HDR_LEN_BYTES = 4
DISK_CACHE_HDR_MAX_BYTES = 1 * 1024 * 1024
DISK_CACHE_DEFAULT_MAX_ENTRY_BYTES = 256 * 1024 * 1024
DISK_CACHE_DEFAULT_MAX_ENTRIES = 1024
DISK_CACHE_NAMESPACE_DEFAULT_ENTRIES: dict[str, int] = {
    "qwen_vit": 1024,
    "img_ref": 4096,
}
DISK_CACHE_DEFAULT_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
DISK_CACHE_QWEN_VIT_DEFAULT_MAX_BYTES = 8 * 1024 * 1024 * 1024
GIB_BYTES = 1024 * 1024 * 1024
DISK_CACHE_NAMESPACE_DEFAULT_BYTES: dict[str, int] = {
    "qwen_vit": DISK_CACHE_QWEN_VIT_DEFAULT_MAX_BYTES,
}
DEFAULT_SYSFS_TT_DIR = "/sys/class/tenstorrent"
DEFAULT_SYSFS_EDAC_DIR = "/sys/devices/system/edac/mc"
DEFAULT_MAX_EDAC_CE_DELTA = 100
STALE_PARTIAL_MIN_AGE_S = 3600.0
MIN_HEALTHY_PCIE_GT_S = 16.0
MIN_HEALTHY_PCIE_WIDTH = 16
DEAD_U32 = 0xFFFFFFFF
DEAD_FW_VER = "255.255.255.255"
MAX_HEALTHY_CARD_TEMP_C = 85.0
MILLIDEGREES_PER_C = 1000.0
ACTIVE_FAN_CARD_TYPES = frozenset({"p150a"})
_TT_NODE_RE = re.compile(r"^tenstorrent!([0-9]+)$")
_EDAC_MC_RE = re.compile(r"^mc[0-9]+$")
_PCIE_GT_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*GT/s")
DISK_CACHE_SUFFIX = ".h3bin"
DISK_CACHE_TMP_SUFFIX = ".tmp"
DISK_CACHE_SCHEMA_VERSION = 1
DISK_CACHE_MAX_NDIM = 8
DISK_CACHE_UTIME_THROTTLE_S = 60.0
DISK_CACHE_STALE_TMP_MAX_AGE_S = 3600.0
DISK_CACHE_CHECKSUM_BYTES = 16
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


def get_ref_nvme_max_entries(namespace: str) -> int:
    ns_key = f"H3_REF_NVME_MAX_ENTRIES_{namespace.upper()}"
    for env_key in (ns_key, "H3_REF_NVME_MAX_ENTRIES"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            try:
                val = int(raw)
                if val > 0:
                    return val
            except ValueError:
                pass
    return int(DISK_CACHE_NAMESPACE_DEFAULT_ENTRIES.get(namespace, DISK_CACHE_DEFAULT_MAX_ENTRIES))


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


def _parse_int_auto(raw: str | None) -> int | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


def collect_edac_counts(sysfs_edac_dir: str = DEFAULT_SYSFS_EDAC_DIR) -> dict[str, Any]:
    """Read passive EDAC UE and CE counters across all memory controllers."""
    root = Path(sysfs_edac_dir)
    ue_total = 0
    ce_total = 0
    per_mc: dict[str, dict[str, int]] = {}
    if not root.is_dir():
        return {"ue_total": 0, "ce_total": 0, "per_mc": per_mc}
    try:
        entries = sorted(root.iterdir(), key=lambda p: p.name)
    except OSError:
        entries = []
    for mc in entries:
        if not _EDAC_MC_RE.match(mc.name) or not mc.is_dir():
            continue
        ue = _parse_int_auto(_read_sysfs_text(mc / "ue_count")) or 0
        ce = _parse_int_auto(_read_sysfs_text(mc / "ce_count")) or 0
        ue_total += max(0, ue)
        ce_total += max(0, ce)
        per_mc[mc.name] = {"ue": max(0, ue), "ce": max(0, ce)}
    return {"ue_total": ue_total, "ce_total": ce_total, "per_mc": per_mc}


def collect_passive_pcie_telemetry(sysfs_class_dir: str = DEFAULT_SYSFS_TT_DIR) -> dict[str, Any]:
    """100% passive sysfs PCIe link speed/width, AER, therm_trip, heartbeat, temp & fan RPMs (zero tt-smi)."""
    cls_path = Path(sysfs_class_dir)
    pcie_links: list[dict[str, Any]] = []
    fan_rpms: dict[str, int | None] = {}
    degraded_links = 0
    aer_cor_total = 0
    aer_nonfatal_total = 0
    aer_fatal_total = 0
    therm_trip_total = 0

    if not cls_path.is_dir():
        return {
            "pcie_links": pcie_links,
            "degraded_links": degraded_links,
            "aer_cor_total": aer_cor_total,
            "aer_nonfatal_total": aer_nonfatal_total,
            "aer_fatal_total": aer_fatal_total,
            "therm_trip_total": therm_trip_total,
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
        fat = _parse_aer_total(_read_sysfs_text(dev_dir / "aer_dev_fatal"), "TOTAL_ERR_FATAL")
        aer_cor_total += cor
        aer_nonfatal_total += nf
        aer_fatal_total += fat

        card_type = _read_sysfs_text(node_path / "tt_card_type")
        fw_ver = _read_sysfs_text(node_path / "tt_fw_bundle_ver")
        hb_raw = _read_sysfs_text(node_path / "tt_heartbeat")
        hb_val = _parse_int_auto(hb_raw)
        tt_raw = _read_sysfs_text(node_path / "tt_therm_trip_count")
        tt_val = _parse_int_auto(tt_raw)
        if tt_val is not None:
            therm_trip_total += max(0, tt_val)

        rpm_val: int | None = None
        temp_c: float | None = None
        hwmon_root = dev_dir / "hwmon"
        if hwmon_root.is_dir():
            try:
                for hm in sorted(hwmon_root.iterdir()):
                    if rpm_val is None:
                        raw_rpm = _read_sysfs_text(hm / "fan1_input")
                        if raw_rpm is not None and raw_rpm.isdigit():
                            rpm_val = int(raw_rpm)
                    if temp_c is None:
                        raw_t = _read_sysfs_text(hm / "temp1_input")
                        if raw_t is not None and raw_t.lstrip("-").isdigit():
                            temp_c = round(int(raw_t) / MILLIDEGREES_PER_C, 1)
                    if rpm_val is not None and temp_c is not None:
                        break
            except OSError:
                pass
        fan_rpms[str(dev_id)] = rpm_val
        pcie_links.append(
            {
                "dev_id": dev_id,
                "card_type": card_type,
                "fw_bundle_ver": fw_ver,
                "heartbeat": hb_val,
                "therm_trip_count": tt_val,
                "temp_c": temp_c,
                "current_link_speed": cur_spd,
                "current_gt_s": cur_gt,
                "current_link_width": cur_wid,
                "max_link_speed": max_spd,
                "aer_cor": cor,
                "aer_nonfatal": nf,
                "aer_fatal": fat,
                "degraded": degraded,
            }
        )

    return {
        "pcie_links": pcie_links,
        "degraded_links": degraded_links,
        "aer_cor_total": aer_cor_total,
        "aer_nonfatal_total": aer_nonfatal_total,
        "aer_fatal_total": aer_fatal_total,
        "therm_trip_total": therm_trip_total,
        "fan_rpms": fan_rpms,
    }


def evaluate_passive_card_faults(
    telemetry: dict[str, Any],
    *,
    prev_telemetry: dict[str, Any] | None = None,
    edac_ue: int = 0,
    edac_ce_delta: int = 0,
    max_edac_ce_delta: int = DEFAULT_MAX_EDAC_CE_DELTA,
    aer_baseline: dict[str, Any] | None = None,
    max_temp_c: float = MAX_HEALTHY_CARD_TEMP_C,
    expected_cards: int = 0,
) -> dict[str, Any]:
    """Evaluate passive sysfs telemetry for red-light / therm-trip / hung-ARC / PCIe / fan-stall faults."""
    links = list(telemetry.get("pcie_links") or ())
    fan_rpms = telemetry.get("fan_rpms") or {}
    base_cards = (aer_baseline.get("cards") or {}) if isinstance(aer_baseline, dict) else {}
    prev_hb: dict[int, int] = {}
    if prev_telemetry is not None:
        for pl in prev_telemetry.get("pcie_links") or ():
            hb = pl.get("heartbeat")
            if isinstance(hb, int) and hb != DEAD_U32:
                prev_hb[int(pl["dev_id"])] = hb

    faults: list[str] = []
    warnings: list[str] = []
    needs_reset = False
    needs_dmc_reset = False

    if len(links) == 0:
        faults.append(f"no_cards_detected(expected={int(expected_cards)})")
        needs_reset = True
        needs_dmc_reset = True
    elif int(expected_cards) > 0 and len(links) < int(expected_cards):
        faults.append(f"missing_cards={len(links)}<{int(expected_cards)}")
        needs_reset = True
        needs_dmc_reset = True

    for lk in links:
        cid = int(lk["dev_id"])
        if "therm_trip_count" in lk:
            tt_raw = lk.get("therm_trip_count")
            if tt_raw is None:
                faults.append(f"card{cid}:therm_trip_unreadable")
                needs_reset = True
                needs_dmc_reset = True
            else:
                tt = int(tt_raw)
                if tt > 0:
                    faults.append(f"card{cid}:therm_trip_count={tt}")
                    needs_reset = True
                    needs_dmc_reset = True
        fw = lk.get("fw_bundle_ver")
        if fw == DEAD_FW_VER:
            faults.append(f"card{cid}:dead_fw={fw}")
            needs_reset = True
            needs_dmc_reset = True
        if "heartbeat" in lk:
            hb = lk.get("heartbeat")
            if hb is None:
                faults.append(f"card{cid}:heartbeat_unreadable")
                needs_reset = True
                needs_dmc_reset = True
            elif hb == DEAD_U32:
                faults.append(f"card{cid}:dead_heartbeat")
                needs_reset = True
                needs_dmc_reset = True
            elif isinstance(hb, int) and cid in prev_hb and hb == prev_hb[cid]:
                faults.append(f"card{cid}:frozen_heartbeat={hb}")
                needs_reset = True
                needs_dmc_reset = True
        if lk.get("degraded"):
            faults.append(f"card{cid}:degraded_pcie={lk.get('current_link_speed')}x{lk.get('current_link_width')}")
            needs_reset = True
        b_ent = base_cards.get(str(cid)) if isinstance(base_cards, dict) else None
        base_nf = int(b_ent.get("aer_nonfatal", 0) or 0) if isinstance(b_ent, dict) else 0
        base_fat = int(b_ent.get("aer_fatal", 0) or 0) if isinstance(b_ent, dict) else 0
        nf = int(lk.get("aer_nonfatal", 0) or 0)
        eff_nf = (nf - base_nf) if (aer_baseline is not None and nf >= base_nf) else nf
        if eff_nf > 0:
            faults.append(f"card{cid}:aer_nonfatal={eff_nf}")
            needs_reset = True
        fat = int(lk.get("aer_fatal", 0) or 0)
        eff_fat = (fat - base_fat) if (aer_baseline is not None and fat >= base_fat) else fat
        if eff_fat > 0:
            faults.append(f"card{cid}:aer_fatal={eff_fat}")
            needs_reset = True
            needs_dmc_reset = True
        temp = lk.get("temp_c")
        if temp is not None and float(temp) >= float(max_temp_c):
            faults.append(f"card{cid}:temp_c={float(temp):.1f}>={float(max_temp_c):.1f}")
        ctype = str(lk.get("card_type") or "").strip().lower()
        rpm = fan_rpms.get(str(cid))
        if ctype in ACTIVE_FAN_CARD_TYPES and rpm == 0:
            faults.append(f"card{cid}:fan_stalled_0rpm")
            needs_reset = True
            needs_dmc_reset = True

    if int(edac_ue) > 0:
        faults.append(f"edac_ue={int(edac_ue)}")
    if int(max_edac_ce_delta) > 0 and int(edac_ce_delta) >= int(max_edac_ce_delta):
        warnings.append(f"edac_ce_burst={int(edac_ce_delta)}>={int(max_edac_ce_delta)}")

    return {
        "ok": not faults,
        "needs_reset": needs_reset,
        "needs_dmc_reset": needs_dmc_reset,
        "faults": faults,
        "warnings": warnings,
        "card_count": len(links),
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
    raw_root = Path(os.path.expanduser(str(cache_root)))
    if raw_root.is_symlink():
        raise ValueError(f"Refusing symlink weight cache root: {raw_root}")
    if raw_root.exists():
        rst = os.lstat(raw_root)
        if not stat.S_ISDIR(rst.st_mode) or rst.st_uid != os.getuid():
            raise ValueError(f"Refusing non-owned or non-directory weight cache root: {raw_root}")
    root = Path(os.path.realpath(str(raw_root)))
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
            fd = -1
            json.dump(manifest, fh, sort_keys=True, separators=(",", ":"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dst)
        dfd = -1
        try:
            dfd = os.open(str(cdir), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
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
            raw_sz = files_map[fname]
            if isinstance(raw_sz, bool) or not isinstance(raw_sz, int):
                return False
            exp_sz = int(raw_sz)
            if exp_sz <= 0 or st.st_size != exp_sz:
                return False
        return True
    except Exception:
        return False


def ensure_private_cache_dir(cache_dir: str | Path) -> Path:
    """Create a weight-cache directory with owner-only 0o700 mode, rejecting symlinks & non-owned dirs via O_NOFOLLOW fd."""
    cdir = Path(cache_dir)
    if cdir.is_symlink():
        raise ValueError(f"Refusing symlink weight-cache directory: {cdir}")
    cdir.mkdir(parents=True, mode=CACHE_DIR_MODE, exist_ok=True)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(cdir), flags)
    except OSError as exc:
        raise ValueError(f"Refusing unsafe/symlink weight-cache directory {cdir}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            raise ValueError(f"Refusing non-owned or non-directory weight-cache path: {cdir}")
        os.fchmod(fd, CACHE_DIR_MODE)
    finally:
        os.close(fd)
    return cdir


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
        max_entries: int | None = None,
        max_total_bytes: int | None = None,
        max_entry_bytes: int = DISK_CACHE_DEFAULT_MAX_ENTRY_BYTES,
    ) -> None:
        if not SAFE_COMPONENT_RE.match(namespace):
            raise ValueError(f"Unsafe NVMe cache namespace: {namespace!r}")
        self.namespace = namespace
        self.cache_dir = Path(os.path.expanduser(str(cache_dir)))
        eff_max_entries = get_ref_nvme_max_entries(namespace) if max_entries is None else int(max_entries)
        self.max_entries = max(1, eff_max_entries)
        eff_max_bytes = get_ref_nvme_max_bytes(namespace) if max_total_bytes is None else int(max_total_bytes)
        self.max_total_bytes = max(1024, eff_max_bytes)
        self.max_entry_bytes = min(max(1024, int(max_entry_bytes)), self.max_total_bytes)
        self._lock = threading.Lock()
        self._access_ts: dict[str, float] = {}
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

    def _prune_locked(
        self,
        cdir: Path,
        *,
        dir_fd: int | None = None,
        protect_name: str | None = None,
        reserve_bytes: int = 0,
    ) -> None:
        prefix = f"{self.namespace}_"
        tmp_prefix = f".{self.namespace}_"
        now_s = time.time()
        my_uid = os.getuid()
        entries: list[tuple[float, int, str]] = []
        live_names: set[str] = set()
        total_bytes = 0
        try:
            names = os.listdir(dir_fd) if dir_fd is not None else [p.name for p in cdir.iterdir()]
            for name in names:
                if name.startswith(tmp_prefix) and name.endswith(DISK_CACHE_TMP_SUFFIX):
                    try:
                        tst = (
                            os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                            if dir_fd is not None
                            else os.lstat(cdir / name)
                        )
                        if (
                            stat.S_ISREG(tst.st_mode)
                            and tst.st_uid == my_uid
                            and (now_s - float(tst.st_mtime)) > DISK_CACHE_STALE_TMP_MAX_AGE_S
                        ):
                            if dir_fd is not None:
                                os.unlink(name, dir_fd=dir_fd)
                            else:
                                (cdir / name).unlink()
                    except OSError:
                        pass
                    continue
                if not (name.startswith(prefix) and name.endswith(DISK_CACHE_SUFFIX)):
                    continue
                try:
                    st = (
                        os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                        if dir_fd is not None
                        else os.lstat(cdir / name)
                    )
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode) or st.st_uid != my_uid:
                    continue
                live_names.add(name)
                eff_ts = max(float(st.st_mtime), float(self._access_ts.get(name, 0.0)))
                entries.append((eff_ts, int(st.st_size), name))
                total_bytes += int(st.st_size)
        except OSError:
            return
        for stale_k in [k for k in self._access_ts if k not in live_names]:
            self._access_ts.pop(stale_k, None)
        target_bytes = max(0, self.max_total_bytes - max(0, int(reserve_bytes)))
        if len(entries) <= self.max_entries and total_bytes <= target_bytes:
            return
        entries.sort(key=lambda item: item[0])
        victims = [item for item in entries if item[2] != protect_name]
        cur_count = len(entries)
        while victims and (cur_count > self.max_entries or total_bytes > target_bytes):
            _mt, sz, victim_name = victims.pop(0)
            try:
                if dir_fd is not None:
                    os.unlink(victim_name, dir_fd=dir_fd)
                else:
                    (cdir / victim_name).unlink()
                self._access_ts.pop(victim_name, None)
                total_bytes -= sz
                cur_count -= 1
            except OSError:
                pass

    def get(self, key_hex: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        if not isinstance(key_hex, str) or not SAFE_DISK_KEY_RE.match(key_hex):
            with self._lock:
                self._misses += 1
            return None
        import torch

        dir_fd = -1
        fd = -1
        ep_name: str | None = None
        can_unlink = False
        file_ino: int | None = None

        def _fail(*, unlink_corrupt: bool = False) -> None:
            with self._lock:
                self._misses += 1
                if unlink_corrupt and can_unlink and dir_fd >= 0 and ep_name:
                    try:
                        cur_st = os.stat(ep_name, dir_fd=dir_fd, follow_symlinks=False)
                        if file_ino is None or cur_st.st_ino == file_ino:
                            os.unlink(ep_name, dir_fd=dir_fd)
                    except OSError:
                        pass

        try:
            dir_fd, cdir = self._open_dir_fd(create=False)
            ep = self._entry_path(cdir, key_hex)
            ep_name = ep.name
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(ep_name, flags, dir_fd=dir_fd)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
                _fail(unlink_corrupt=False)
                return None
            can_unlink = True
            file_ino = st.st_ino
            if st.st_size > self.max_entry_bytes:
                _fail(unlink_corrupt=False)
                return None
            if st.st_size <= len(DISK_CACHE_MAGIC) + DISK_CACHE_HDR_LEN_BYTES:
                _fail(unlink_corrupt=True)
                return None
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                prefix_len = len(DISK_CACHE_MAGIC) + DISK_CACHE_HDR_LEN_BYTES
                prefix = fh.read(prefix_len)
                if len(prefix) != prefix_len or not prefix.startswith(DISK_CACHE_MAGIC):
                    _fail(unlink_corrupt=True)
                    return None
                hdr_off = len(DISK_CACHE_MAGIC)
                hdr_len = struct.unpack(DISK_CACHE_HDR_STRUCT, prefix[hdr_off : prefix_len])[0]
                if hdr_len == 0 or hdr_len > DISK_CACHE_HDR_MAX_BYTES:
                    _fail(unlink_corrupt=True)
                    return None
                body_off = prefix_len + hdr_len
                if body_off > st.st_size or body_off > self.max_entry_bytes:
                    _fail(unlink_corrupt=True)
                    return None
                hdr_bytes = fh.read(hdr_len)
                if len(hdr_bytes) != hdr_len:
                    _fail(unlink_corrupt=True)
                    return None
                hdr = json.loads(hdr_bytes.decode("utf-8"))
                if not isinstance(hdr, dict) or hdr.get("v") != DISK_CACHE_SCHEMA_VERSION:
                    _fail(unlink_corrupt=True)
                    return None
                specs = hdr.get("tensors")
                meta = hdr.get("meta")
                exp_b2b = hdr.get("payload_blake2b")
                if (
                    not isinstance(specs, list)
                    or not specs
                    or not isinstance(meta, dict)
                    or not isinstance(exp_b2b, str)
                    or len(exp_b2b) != DISK_CACHE_CHECKSUM_BYTES * 2
                ):
                    _fail(unlink_corrupt=True)
                    return None
                payload_len = int(st.st_size) - body_off
                parsed_specs: list[tuple[str, str, list[int], int, int]] = []
                seen_names: set[str] = set()
                contiguous = True
                cur_off = 0
                max_end = 0
                for sp in specs:
                    if not isinstance(sp, dict):
                        _fail(unlink_corrupt=True)
                        return None
                    name = sp.get("name")
                    dt_name = sp.get("dtype")
                    shape = sp.get("shape")
                    off_raw = sp.get("offset", -1)
                    nb_raw = sp.get("nbytes", -1)
                    if isinstance(off_raw, bool) or isinstance(nb_raw, bool):
                        _fail(unlink_corrupt=True)
                        return None
                    off = int(off_raw)
                    nb = int(nb_raw)
                    if (
                        not isinstance(name, str)
                        or not name
                        or name in seen_names
                        or dt_name not in DISK_CACHE_ALLOWED_DTYPES
                        or not isinstance(shape, list)
                        or len(shape) > DISK_CACHE_MAX_NDIM
                        or any((isinstance(d, bool) or not isinstance(d, int) or d < 0) for d in shape)
                        or off < 0
                        or nb < 0
                        or (off + nb) > payload_len
                    ):
                        _fail(unlink_corrupt=True)
                        return None
                    numel = 1
                    for d in shape:
                        numel *= d
                    if numel * DISK_CACHE_ALLOWED_DTYPES[dt_name] != nb:
                        _fail(unlink_corrupt=True)
                        return None
                    seen_names.add(name)
                    if off != cur_off:
                        contiguous = False
                    cur_off += nb
                    if (off + nb) > max_end:
                        max_end = off + nb
                    parsed_specs.append((name, dt_name, shape, off, nb))
                if max_end != payload_len:
                    _fail(unlink_corrupt=True)
                    return None
                tensors: dict[str, Any] = {}
                hasher = hashlib.blake2b(digest_size=DISK_CACHE_CHECKSUM_BYTES)
                if contiguous:
                    # Single-pass streaming read directly into per-tensor buffers (cuts peak RAM 2x vs read()+slice copy).
                    for name, dt_name, shape, _off, nb in parsed_specs:
                        dt = getattr(torch, dt_name)
                        if nb == 0:
                            tensors[name] = torch.empty(shape, dtype=dt)
                            continue
                        buf = bytearray(nb)
                        mv = memoryview(buf)
                        try:
                            got = 0
                            while got < nb:
                                nread = fh.readinto(mv[got:])
                                if not nread:
                                    _fail(unlink_corrupt=True)
                                    return None
                                got += nread
                            hasher.update(mv)
                        finally:
                            mv.release()
                        tensors[name] = torch.frombuffer(buf, dtype=dt).reshape(shape)
                    if fh.read(1):
                        _fail(unlink_corrupt=True)
                        return None
                else:
                    raw_payload = fh.read(payload_len + 1)
                    if len(raw_payload) != payload_len:
                        _fail(unlink_corrupt=True)
                        return None
                    payload = memoryview(raw_payload)
                    try:
                        hasher.update(payload)
                        for name, dt_name, shape, off, nb in parsed_specs:
                            dt = getattr(torch, dt_name)
                            if nb == 0:
                                tensors[name] = torch.empty(shape, dtype=dt)
                            else:
                                buf = bytearray(payload[off : off + nb])
                                tensors[name] = torch.frombuffer(buf, dtype=dt).reshape(shape)
                    finally:
                        payload.release()
                if hasher.hexdigest() != exp_b2b:
                    _fail(unlink_corrupt=True)
                    return None
            now_hit = time.time()
            with self._lock:
                self._access_ts[ep_name] = now_hit
                self._hits += 1
            if (now_hit - float(st.st_mtime)) > DISK_CACHE_UTIME_THROTTLE_S:
                try:
                    os.utime(ep_name, None, dir_fd=dir_fd, follow_symlinks=False)
                except (OSError, NotImplementedError):
                    pass
            return tensors, dict(meta)
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError):
            _fail(unlink_corrupt=True)
            return None
        except OSError:
            _fail(unlink_corrupt=False)
            return None
        except Exception:
            _fail(unlink_corrupt=False)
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
        if not isinstance(tensors, dict) or not tensors:
            raise ValueError("NVMe cache put requires a non-empty tensors dict")
        import errno
        import torch

        specs: list[dict[str, Any]] = []
        views: list[memoryview] = []
        keep_alive: list[Any] = []
        try:
            payload_h = hashlib.blake2b(digest_size=DISK_CACHE_CHECKSUM_BYTES)
            off = 0
            for name, t_in in tensors.items():
                if not isinstance(name, str) or not name:
                    raise ValueError(f"Invalid tensor name in NVMe cache: {name!r}")
                t = t_in.detach().cpu().contiguous()
                if t.ndim > DISK_CACHE_MAX_NDIM:
                    raise ValueError(
                        f"NVMe cache tensor {name!r} ndim={t.ndim} exceeds max {DISK_CACHE_MAX_NDIM}"
                    )
                dt_name = str(t.dtype).replace("torch.", "")
                if dt_name not in DISK_CACHE_ALLOWED_DTYPES:
                    raise ValueError(f"Unsupported NVMe cache dtype: {dt_name!r}")
                if t.numel() > 0:
                    arr_u8 = t.reshape(-1).view(torch.uint8).numpy()
                    keep_alive.append(arr_u8)
                    mv = memoryview(arr_u8)
                    nb = mv.nbytes
                    payload_h.update(mv)
                    views.append(mv)
                else:
                    nb = 0
                    views.append(memoryview(b""))
                specs.append(
                    {
                        "name": name,
                        "dtype": dt_name,
                        "shape": [int(d) for d in t.shape],
                        "offset": off,
                        "nbytes": nb,
                    }
                )
                off += nb
            hdr_bytes = json.dumps(
                {
                    "v": DISK_CACHE_SCHEMA_VERSION,
                    "meta": dict(meta or {}),
                    "tensors": specs,
                    "payload_blake2b": payload_h.hexdigest(),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            if len(hdr_bytes) > DISK_CACHE_HDR_MAX_BYTES:
                raise ValueError("NVMe cache header exceeds max size")
            total_len = len(DISK_CACHE_MAGIC) + DISK_CACHE_HDR_LEN_BYTES + len(hdr_bytes) + off
            if total_len > self.max_entry_bytes:
                raise ValueError(f"NVMe cache entry {total_len} B exceeds max {self.max_entry_bytes} B")

            wflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            nonce_bytes = DISK_CACHE_CHECKSUM_BYTES // 2
            with self._lock:
                dir_fd, cdir = self._open_dir_fd(create=True)
                try:
                    dst = self._entry_path(cdir, key_hex)
                    self._prune_locked(cdir, dir_fd=dir_fd, protect_name=dst.name, reserve_bytes=total_len)
                    for attempt in range(2):
                        tmp_base = (
                            f".{self.namespace}_{os.getpid()}_{os.urandom(nonce_bytes).hex()}{DISK_CACHE_TMP_SUFFIX}"
                        )
                        fd = -1
                        try:
                            fd = os.open(tmp_base, wflags, CACHE_FILE_MODE, dir_fd=dir_fd)
                            os.fchmod(fd, CACHE_FILE_MODE)
                            with os.fdopen(fd, "wb") as fh:
                                fd = -1
                                fh.write(DISK_CACHE_MAGIC)
                                fh.write(struct.pack(DISK_CACHE_HDR_STRUCT, len(hdr_bytes)))
                                fh.write(hdr_bytes)
                                for mv in views:
                                    if mv.nbytes:
                                        fh.write(mv)
                                fh.flush()
                                os.fsync(fh.fileno())
                            os.replace(tmp_base, dst.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                            try:
                                os.fsync(dir_fd)
                            except OSError:
                                pass
                            break
                        except OSError as exc:
                            if fd >= 0:
                                try:
                                    os.close(fd)
                                except OSError:
                                    pass
                            try:
                                os.unlink(tmp_base, dir_fd=dir_fd)
                            except OSError:
                                pass
                            if exc.errno == errno.ENOSPC and attempt == 0:
                                self._prune_locked(
                                    cdir,
                                    dir_fd=dir_fd,
                                    protect_name=dst.name,
                                    reserve_bytes=self.max_total_bytes,
                                )
                                continue
                            raise
                        except BaseException:
                            if fd >= 0:
                                try:
                                    os.close(fd)
                                except OSError:
                                    pass
                            try:
                                os.unlink(tmp_base, dir_fd=dir_fd)
                            except OSError:
                                pass
                            raise
                    self._writes += 1
                    self._access_ts[dst.name] = time.time()
                    self._prune_locked(cdir, dir_fd=dir_fd, protect_name=dst.name)
                    return dst
                finally:
                    try:
                        os.close(dir_fd)
                    except OSError:
                        pass
        finally:
            for mv in views:
                mv.release()
            keep_alive.clear()


def summarize_ref_nvme_cache(cache_root: str | Path | None = None) -> dict[str, Any]:
    """Passive O_NOFOLLOW summary of ~/.cache/h3_ref_nvme entries & bytes grouped by namespace."""
    root = Path(os.path.expanduser(str(cache_root))) if cache_root is not None else get_ref_nvme_cache_root()
    by_ns: dict[str, dict[str, int]] = {}
    total_entries = 0
    total_bytes = 0
    tmp_files = 0
    tmp_bytes = 0
    if not root.is_dir() or root.is_symlink():
        return {
            "root": str(root),
            "entries": 0,
            "bytes": 0,
            "tmp_files": 0,
            "tmp_bytes": 0,
            "by_namespace": by_ns,
        }
    my_uid = os.getuid()
    try:
        for p in root.iterdir():
            is_entry = p.name.endswith(DISK_CACHE_SUFFIX)
            is_tmp = p.name.endswith(DISK_CACHE_TMP_SUFFIX)
            if not (is_entry or is_tmp):
                continue
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_uid != my_uid:
                continue
            if is_tmp:
                tmp_files += 1
                tmp_bytes += int(st.st_size)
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
        "tmp_files": tmp_files,
        "tmp_bytes": tmp_bytes,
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


MNT_PATH_MIN_PARTS = 3
_SAFE_MNT_VOL_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _source_mount_available(source_real: str) -> bool:
    """Return False when a missing source file resides under an unmounted /mnt/<vol> or missing parent mount."""
    p = Path(source_real).resolve()
    parts = p.parts
    if len(parts) >= MNT_PATH_MIN_PARTS and parts[0] == "/" and parts[1] == "mnt":
        vol = parts[2]
        if not _SAFE_MNT_VOL_RE.fullmatch(vol):
            return False
        mnt_base = Path("/mnt").resolve()
        mnt_root = (mnt_base / vol).resolve()
        if not mnt_root.is_relative_to(mnt_base):
            return False
        if not mnt_root.is_dir():
            return False
        try:
            if not os.path.ismount(mnt_root) and not any(mnt_root.iterdir()):
                return False
        except OSError:
            return False
    return p.parent.is_dir()


BF16_LIVE_PROFILES = frozenset({"pristine_bf16", "pristine_bf16_hifi4"})
KNOWN_WEIGHT_DTYPES = frozenset({"DataType.BFLOAT16", "DataType.BFLOAT8_B"})


def _read_live_ready_state(ready_file: str | Path | None, my_uid: int) -> dict[str, Any] | None:
    """Safely read h6.ready JSON (O_NOFOLLOW | O_NONBLOCK, regular file, same UID, <= MANIFEST_MAX_BYTES)."""
    if ready_file is None:
        return None
    rpath = Path(os.path.expanduser(str(ready_file)))
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = -1
    try:
        fd = os.open(str(rpath), flags)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != my_uid or st.st_size <= 0 or st.st_size > MANIFEST_MAX_BYTES:
            return None
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            obj = json.load(fh)
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _classify_dormant_weight_dir(
    name: str,
    sig: dict[str, Any] | None,
    live_ready: dict[str, Any] | None,
) -> str | None:
    """Return dormant reason when a valid active flatbuffer mismatches the live stack config, else None (fail-safe)."""
    if live_ready is None or not isinstance(sig, dict):
        return None
    if name.startswith("dit_"):
        w_dt = sig.get("w_dt")
        if not isinstance(w_dt, str) or w_dt not in KNOWN_WEIGHT_DTYPES:
            return None
        raw_audio_en = sig.get("audio_enabled")
        if raw_audio_en is not None and not isinstance(raw_audio_en, bool):
            return None
        audio_en = True if raw_audio_en is None else raw_audio_en
        live_prof = live_ready.get("profile") if audio_en else live_ready.get("image_profile")
        if not isinstance(live_prof, str) or not live_prof.strip():
            return None
        expected_dt = "DataType.BFLOAT16" if live_prof.strip() in BF16_LIVE_PROFILES else "DataType.BFLOAT8_B"
        if w_dt != expected_dt:
            return f"dormant_dtype:{w_dt}"
        return None
    if name.startswith("vae_dec_"):
        hi_prec = sig.get("hi_prec")
        is_image_2d = sig.get("is_image_2d")
        if not isinstance(hi_prec, bool) or not isinstance(is_image_2d, bool):
            return None
        live_hi = live_ready.get("image_vae_hi_prec") if is_image_2d else live_ready.get("video_vae_hi_prec")
        if not isinstance(live_hi, bool):
            return None
        if hi_prec != live_hi:
            return f"dormant_vae_hi_prec:{hi_prec}"
        return None
    return None


def inspect_and_prune_weight_caches(
    weight_root: str | Path | None = None,
    ref_root: str | Path | None = None,
    *,
    prune_stale: bool = False,
    prune_obsolete_formats: bool = True,
    ttnn_version: str | None = None,
    stale_partial_min_age_s: float = STALE_PARTIAL_MIN_AGE_S,
    ready_file: str | Path | None = None,
    prune_dormant: bool = False,
) -> dict[str, Any]:
    """Inspect h3_tt_weights/ + h3_ref_nvme/ and optionally remove stale or explicitly dormant flatbuffer dirs."""
    w_root = Path(os.path.expanduser(str(weight_root))) if weight_root is not None else get_weight_cache_root()
    ref_summary = summarize_ref_nvme_cache(ref_root)
    active_dirs: list[dict[str, Any]] = []
    dormant_dirs: list[dict[str, Any]] = []
    stale_dirs: list[dict[str, Any]] = []
    pruned_dirs: list[str] = []
    pruned_dormant_dirs: list[str] = []
    reclaimed_dormant_bytes = 0
    pruned_tmp_files = 0
    weight_total_bytes = 0
    my_uid = os.getuid()
    now_s = time.time()
    live_ready = _read_live_ready_state(ready_file, my_uid)

    def _reap_stale_manifest_tmps(cdir: Path) -> int:
        reaped = 0
        dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        dfd = -1
        try:
            dfd = os.open(str(cdir), dflags)
            for fname in os.listdir(dfd):
                if not (fname.startswith(".") and fname.endswith(".tmp") and len(fname) > PREFETCH_MIN_TMP_NAME_LEN):
                    continue
                try:
                    tst = os.stat(fname, dir_fd=dfd, follow_symlinks=False)
                    if (
                        stat.S_ISREG(tst.st_mode)
                        and tst.st_uid == my_uid
                        and (now_s - float(tst.st_mtime)) > DISK_CACHE_STALE_TMP_MAX_AGE_S
                    ):
                        os.unlink(fname, dir_fd=dfd)
                        reaped += 1
                except OSError:
                    pass
        except OSError:
            pass
        finally:
            if dfd >= 0:
                try:
                    os.close(dfd)
                except OSError:
                    pass
        return reaped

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
            parsed_sig: dict[str, Any] | None = None
            fd = -1
            try:
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(str(mpath), flags)
                mst = os.fstat(fd)
                if not stat.S_ISREG(mst.st_mode) or mst.st_uid != my_uid or mst.st_size <= 0 or mst.st_size > MANIFEST_MAX_BYTES:
                    reason = "invalid_manifest"
                    if stale_partial_min_age_s >= 0.0 and max(0.0, now_s - float(cst.st_mtime)) >= float(stale_partial_min_age_s):
                        is_stale = True
                else:
                    with os.fdopen(fd, "r", encoding="utf-8") as fh:
                        fd = -1
                        manifest = json.load(fh)
                    if not isinstance(manifest, dict):
                        reason = "invalid_manifest"
                        if stale_partial_min_age_s >= 0.0 and max(0.0, now_s - float(cst.st_mtime)) >= float(stale_partial_min_age_s):
                            is_stale = True
                    else:
                        source_real = manifest.get("source_real")
                        exp_sz = manifest.get("source_size")
                        exp_mt = manifest.get("source_mtime_ns")
                        sig = manifest.get("sig") if isinstance(manifest.get("sig"), dict) else {}
                        parsed_sig = sig
                        man_ttnn = (sig.get("ttnn_ver") or sig.get("ttnn")) if isinstance(sig, dict) else None
                        files_map = manifest.get("files")
                        if manifest.get("schema_version") != CACHE_SCHEMA_VERSION:
                            is_stale = True
                            reason = "schema_version_mismatch"
                        elif ttnn_version and isinstance(man_ttnn, str) and man_ttnn and man_ttnn != str(ttnn_version):
                            is_stale = True
                            reason = "ttnn_version_mismatch"
                        elif (
                            prune_obsolete_formats
                            and isinstance(sig, dict)
                            and sig.get("component") == "seedvr2_7b_tp4"
                            and sig.get("weight_dtype") == "bfp8_b"
                        ):
                            is_stale = True
                            reason = "obsolete_seedvr2_bfp8"
                        elif (
                            prune_obsolete_formats
                            and child.name.startswith("dit_")
                            and isinstance(sig, dict)
                            and sig.get("halfsplit_rope") is False
                        ):
                            is_stale = True
                            reason = "obsolete_non_halfsplit_rope"
                        elif manifest.get("complete") is not True:
                            age_s = max(0.0, now_s - float(cst.st_mtime))
                            if stale_partial_min_age_s >= 0.0 and age_s >= float(stale_partial_min_age_s):
                                is_stale = True
                            reason = "incomplete_manifest"
                        elif not isinstance(source_real, str) or not source_real:
                            is_stale = True
                            reason = "missing_source_field"
                        elif (
                            isinstance(exp_sz, bool)
                            or not isinstance(exp_sz, int)
                            or isinstance(exp_mt, bool)
                            or not isinstance(exp_mt, int)
                        ):
                            reason = "invalid_manifest"
                            if stale_partial_min_age_s >= 0.0 and max(0.0, now_s - float(cst.st_mtime)) >= float(stale_partial_min_age_s):
                                is_stale = True
                        elif not os.path.isfile(source_real):
                            if _source_mount_available(source_real):
                                is_stale = True
                                reason = "source_missing"
                            else:
                                is_stale = False
                                reason = "source_mount_unavailable"
                        else:
                            sst = os.stat(source_real)
                            if int(sst.st_size) != exp_sz or int(sst.st_mtime_ns) != exp_mt:
                                is_stale = True
                                reason = "source_stat_mismatch"
                            elif not isinstance(files_map, dict) or not files_map:
                                is_stale = True
                                reason = "tensor_files_corrupt"
                            else:
                                for fname, fsz in files_map.items():
                                    if isinstance(fsz, bool) or not isinstance(fsz, int) or fsz <= 0:
                                        is_stale = True
                                        reason = "tensor_files_corrupt"
                                        break
                                    try:
                                        tp = safe_tensor_path(child, str(fname))
                                        tst = os.lstat(tp)
                                        if not stat.S_ISREG(tst.st_mode) or tst.st_uid != my_uid or int(tst.st_size) != fsz:
                                            is_stale = True
                                            reason = "tensor_files_corrupt"
                                            break
                                    except (OSError, ValueError):
                                        is_stale = True
                                        reason = "tensor_files_corrupt"
                                        break
            except FileNotFoundError:
                age_s = max(0.0, now_s - float(cst.st_mtime))
                if stale_partial_min_age_s >= 0.0 and age_s >= float(stale_partial_min_age_s):
                    is_stale = True
                    reason = "abandoned_partial_dump"
                else:
                    reason = "no_manifest"
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                reason = "unreadable_manifest"
                if stale_partial_min_age_s >= 0.0 and max(0.0, now_s - float(cst.st_mtime)) >= float(stale_partial_min_age_s):
                    is_stale = True
            finally:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

            dormant_reason = (
                _classify_dormant_weight_dir(child.name, parsed_sig, live_ready)
                if (not is_stale and reason == "active")
                else None
            )
            info = {"name": child.name, "bytes": sz, "source_real": source_real, "reason": dormant_reason or reason}
            if is_stale:
                stale_dirs.append(info)
                if prune_stale and _safe_rmtree_flat_cache_dir(w_real, child, my_uid):
                    pruned_dirs.append(child.name)
            elif dormant_reason is not None:
                dormant_dirs.append(info)
                if prune_dormant and _safe_rmtree_flat_cache_dir(w_real, child, my_uid):
                    pruned_dormant_dirs.append(child.name)
                    reclaimed_dormant_bytes += sz
            else:
                if prune_stale:
                    pruned_tmp_files += _reap_stale_manifest_tmps(child)
                active_dirs.append(info)

    return {
        "weight_root": str(w_root),
        "weight_bytes": weight_total_bytes,
        "active_weight_dirs": active_dirs,
        "dormant_weight_dirs": dormant_dirs,
        "stale_weight_dirs": stale_dirs,
        "pruned_weight_dirs": pruned_dirs,
        "pruned_dormant_dirs": pruned_dormant_dirs,
        "reclaimed_dormant_bytes": reclaimed_dormant_bytes,
        "pruned_tmp_files": pruned_tmp_files,
        "ref_nvme": ref_summary,
    }


def safetensors_ckpt_cache_sig(component: str, *, extra_sig: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build deterministic pure-torch safetensors cache signature (omits ttnn_ver so upgrades do not prune)."""
    if not SAFE_COMPONENT_RE.match(component):
        raise ValueError(f"Unsafe weight cache component name: {component!r}")
    sig: dict[str, Any] = {"component": component, "format": SAFETENSORS_CACHE_FORMAT}
    if extra_sig:
        sig.update(extra_sig)
    return sig


def check_safetensors_ckpt_cache_hit(
    source_ckpt: str | Path,
    *,
    cache_root: str | Path,
    component: str,
    filename: str,
    extra_sig: dict[str, Any] | None = None,
) -> tuple[Path, Path, dict[str, Any], bool]:
    """Pure-stdlib (zero torch) NVMe safetensors cache probe returning (cache_dir, tensor_path, sig, hit)."""
    if not isinstance(filename, str) or not filename.endswith(".safetensors"):
        raise ValueError(f"Safetensors cache filename must end with .safetensors, got {filename!r}")
    sig = safetensors_ckpt_cache_sig(component, extra_sig=extra_sig)
    cdir = resolve_cache_dir(cache_root, source_ckpt, component=component, sig=sig)
    tp = safe_tensor_path(cdir, filename)
    hit = validate_cache_dir(cdir, source_ckpt, expected_files=[filename], sig=sig)
    return cdir, tp, sig, hit


def save_safetensors_ckpt_cache(
    tensors: dict[str, Any],
    source_ckpt: str | Path,
    *,
    cache_root: str | Path,
    component: str,
    filename: str,
    extra_sig: dict[str, Any] | None = None,
) -> Path:
    """Atomically save CPU tensors as a 0o600 safetensors file + manifest.json (zero pickle, clones views)."""
    if not isinstance(filename, str) or not filename.endswith(".safetensors"):
        raise ValueError(f"Safetensors cache filename must end with .safetensors, got {filename!r}")
    if not tensors:
        raise ValueError("Refusing to write empty safetensors cache")
    from safetensors.torch import save_file

    sig = safetensors_ckpt_cache_sig(component, extra_sig=extra_sig)
    cdir = ensure_private_cache_dir(resolve_cache_dir(cache_root, source_ckpt, component=component, sig=sig))
    dst = safe_tensor_path(cdir, filename)
    clean_sd = {str(k): v.detach().cpu().contiguous().clone() for k, v in tensors.items()}
    fd, tmp_name = tempfile.mkstemp(prefix=f".{filename}_", suffix=".tmp", dir=str(cdir))
    replaced = False
    my_uid = os.getuid()
    try:
        os.fchmod(fd, CACHE_FILE_MODE)
        os.close(fd)
        fd = -1
        save_file(clean_sd, tmp_name)
        sfd = os.open(tmp_name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        try:
            sst = os.fstat(sfd)
            if not stat.S_ISREG(sst.st_mode) or sst.st_uid != my_uid or sst.st_size <= 0:
                raise ValueError(f"Refusing invalid safetensors temp file: {tmp_name}")
            os.fchmod(sfd, CACHE_FILE_MODE)
            os.fsync(sfd)
        finally:
            os.close(sfd)
        os.replace(tmp_name, dst)
        replaced = True
        write_manifest_atomic(cdir, source_ckpt, files=[filename], sig=sig)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if replaced:
            invalidate_manifest(cdir)
        else:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return dst


def ensure_safetensors_ckpt_cache(
    source_ckpt: str | Path,
    *,
    cache_root: str | Path,
    component: str,
    filename: str,
    key_filter: Callable[[str], bool] | None = None,
    weights_only: bool = True,
    extra_sig: dict[str, Any] | None = None,
) -> tuple[Path, bool]:
    """Ensure a ColdStore .pth checkpoint (or filtered subset) is cached on NVMe as zero-pickle .safetensors."""
    _cdir, tp, _sig, hit = check_safetensors_ckpt_cache_hit(
        source_ckpt,
        cache_root=cache_root,
        component=component,
        filename=filename,
        extra_sig=extra_sig,
    )
    if hit:
        return tp, True
    import torch

    raw = torch.load(str(source_ckpt), map_location="cpu", weights_only=bool(weights_only))
    sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    if not isinstance(sd, dict):
        raise ValueError(f"Expected dict state_dict in {source_ckpt}, got {type(sd).__name__}")
    filtered = {
        str(k): v
        for k, v in sd.items()
        if torch.is_tensor(v) and (key_filter is None or key_filter(str(k)))
    }
    if not filtered:
        raise ValueError(f"No matching tensor keys extracted from {source_ckpt}")
    dst = save_safetensors_ckpt_cache(
        filtered,
        source_ckpt,
        cache_root=cache_root,
        component=component,
        filename=filename,
        extra_sig=extra_sig,
    )
    return dst, False


def read_mem_available_bytes(meminfo_path: Path = MEMINFO_PATH) -> int | None:
    """Read Linux MemAvailable in bytes from /proc/meminfo, returning None if unreadable."""
    try:
        raw = meminfo_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in raw.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * KIB_BYTES
    return None


def fadvise_tensor_window(
    cache_dir: str | Path,
    files: Sequence[str],
    idx: int,
    *,
    window: int = FADVISE_DEFAULT_WINDOW,
) -> int:
    """Issue incremental POSIX_FADV_WILLNEED lookahead (0..window-1 at idx==0, single lookahead idx+window-1 after)."""
    fadv = getattr(os, "posix_fadvise", None)
    willneed = getattr(os, "POSIX_FADV_WILLNEED", None)
    if fadv is None or willneed is None or window <= 0 or idx < 0 or not files:
        return 0
    raw_dir = Path(str(cache_dir))
    if raw_dir.is_symlink():
        return 0
    n_files = len(files)
    if idx == 0:
        targets = range(0, min(n_files, int(window)))
    else:
        nxt = idx + int(window) - 1
        if nxt >= n_files:
            return 0
        targets = range(nxt, nxt + 1)
    my_uid = os.getuid()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    advised = 0
    for ti in targets:
        try:
            tp = safe_tensor_path(raw_dir, files[ti])
            fd = os.open(str(tp), flags)
            try:
                st = os.fstat(fd)
                if stat.S_ISREG(st.st_mode) and st.st_uid == my_uid and st.st_size > 0:
                    fadv(fd, 0, 0, willneed)
                    advised += 1
            finally:
                os.close(fd)
        except (OSError, ValueError):
            continue
    return advised


def prefetch_weight_cache_dirs(
    cache_root: str | Path,
    *,
    prefixes: Sequence[str],
    min_mem_avail_bytes: int = int(PREFETCH_DEFAULT_MIN_MEM_AVAIL_GIB * GIB_BYTES),
    max_mem_frac: float = PREFETCH_DEFAULT_MAX_MEM_FRAC,
    stop_event: threading.Event | None = None,
    meminfo_path: Path = MEMINFO_PATH,
    read_chunk_bytes: int = PREFETCH_READ_CHUNK_BYTES,
) -> dict[str, Any]:
    """Sequentially warm OS page cache for matching weight-cache dirs under strict live-RAM & cumulative caps."""
    t0 = time.perf_counter()
    if (
        isinstance(max_mem_frac, bool)
        or not isinstance(max_mem_frac, (int, float))
        or not math.isfinite(float(max_mem_frac))
        or float(max_mem_frac) < 0.0
        or float(max_mem_frac) > 1.0
        or isinstance(min_mem_avail_bytes, bool)
        or not isinstance(min_mem_avail_bytes, (int, float))
        or not math.isfinite(float(min_mem_avail_bytes))
        or float(min_mem_avail_bytes) < 0.0
    ):
        return {"files_read": 0, "bytes_read": 0, "dirs_scanned": 0, "stopped_reason": "invalid_budget", "elapsed_s": 0.0}
    init_avail = read_mem_available_bytes(meminfo_path)
    if init_avail is None:
        return {"files_read": 0, "bytes_read": 0, "dirs_scanned": 0, "stopped_reason": "meminfo_unavailable", "elapsed_s": 0.0}
    min_mem = max(0, int(min_mem_avail_bytes))
    if init_avail < min_mem:
        return {"files_read": 0, "bytes_read": 0, "dirs_scanned": 0, "stopped_reason": "low_memory", "elapsed_s": 0.0}
    frac = float(max_mem_frac)
    max_budget = int(init_avail * frac)
    if max_budget <= 0:
        return {"files_read": 0, "bytes_read": 0, "dirs_scanned": 0, "stopped_reason": "budget_cap", "elapsed_s": 0.0}

    clean_pfxs = tuple(str(p) for p in prefixes if str(p))
    if not clean_pfxs:
        return {"files_read": 0, "bytes_read": 0, "dirs_scanned": 0, "stopped_reason": "no_prefixes", "elapsed_s": 0.0}

    root_raw = Path(os.path.expanduser(str(cache_root)))
    if root_raw.is_symlink():
        return {"files_read": 0, "bytes_read": 0, "dirs_scanned": 0, "stopped_reason": "unsafe_root", "elapsed_s": 0.0}
    my_uid = os.getuid()
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    o_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    root_fd = -1
    try:
        root_fd = os.open(str(root_raw), dir_flags)
        rst = os.fstat(root_fd)
        if not stat.S_ISDIR(rst.st_mode) or rst.st_uid != my_uid:
            return {"files_read": 0, "bytes_read": 0, "dirs_scanned": 0, "stopped_reason": "unsafe_root", "elapsed_s": 0.0}
        try:
            child_names = sorted(os.listdir(root_fd))
        except OSError:
            return {"files_read": 0, "bytes_read": 0, "dirs_scanned": 0, "stopped_reason": "missing_root", "elapsed_s": 0.0}

        files_read = 0
        bytes_read = 0
        dirs_scanned = 0
        stopped_reason = "done"
        buf = bytearray(max(KIB_BYTES, int(read_chunk_bytes)))
        mv = memoryview(buf)

        for cname in child_names:
            if stop_event is not None and stop_event.is_set():
                stopped_reason = "stop_event"
                break
            if not any(cname.startswith(p) for p in clean_pfxs):
                continue
            child_fd = -1
            try:
                try:
                    child_fd = os.open(cname, dir_flags, dir_fd=root_fd)
                    cst = os.fstat(child_fd)
                    if not stat.S_ISDIR(cst.st_mode) or cst.st_uid != my_uid:
                        continue
                    mst = os.stat(MANIFEST_FILENAME, dir_fd=child_fd, follow_symlinks=False)
                    if not stat.S_ISREG(mst.st_mode) or mst.st_uid != my_uid:
                        continue
                    entry_names = sorted(os.listdir(child_fd))
                except OSError:
                    continue
                dirs_scanned += 1
                for ename in entry_names:
                    if stop_event is not None and stop_event.is_set():
                        stopped_reason = "stop_event"
                        break
                    if bytes_read >= max_budget:
                        stopped_reason = "budget_cap"
                        break
                    cur_avail = read_mem_available_bytes(meminfo_path)
                    if cur_avail is None or cur_avail < min_mem:
                        stopped_reason = "low_memory"
                        break
                    if not SAFE_TENSOR_NAME_RE.match(ename):
                        continue
                    fd = -1
                    try:
                        fd = os.open(ename, o_flags, dir_fd=child_fd)
                        fst = os.fstat(fd)
                        if not stat.S_ISREG(fst.st_mode) or fst.st_uid != my_uid or fst.st_size <= 0:
                            continue
                        file_bytes = 0
                        with os.fdopen(fd, "rb", buffering=0) as fh:
                            fd = -1
                            while True:
                                if stop_event is not None and stop_event.is_set():
                                    stopped_reason = "stop_event"
                                    break
                                rem = max_budget - bytes_read
                                if rem <= 0:
                                    stopped_reason = "budget_cap"
                                    break
                                n_got = fh.readinto(mv[: min(len(buf), rem)])
                                if not n_got:
                                    break
                                file_bytes += int(n_got)
                                bytes_read += int(n_got)
                        if file_bytes > 0:
                            files_read += 1
                        if stopped_reason != "done":
                            break
                    except OSError:
                        continue
                    finally:
                        if fd >= 0:
                            try:
                                os.close(fd)
                            except OSError:
                                pass
            finally:
                if child_fd >= 0:
                    try:
                        os.close(child_fd)
                    except OSError:
                        pass
            if stopped_reason != "done":
                break
    except OSError:
        return {"files_read": 0, "bytes_read": 0, "dirs_scanned": 0, "stopped_reason": "missing_root", "elapsed_s": 0.0}
    finally:
        if root_fd >= 0:
            try:
                os.close(root_fd)
            except OSError:
                pass

    return {
        "files_read": files_read,
        "bytes_read": bytes_read,
        "dirs_scanned": dirs_scanned,
        "stopped_reason": stopped_reason,
        "elapsed_s": round(time.perf_counter() - t0, PREFETCH_ROUND_DIGITS),
    }


def _main_cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NVMe weight cache prefetch & zero-pickle safetensors converter.")
    ap.add_argument("--prefetch-dir", default=None, help="Cache root directory to warm in OS page cache")
    ap.add_argument("--prefixes", nargs="+", default=["qwen3vl_"], help="Directory name prefixes to prefetch")
    ap.add_argument("--min-mem-avail-gib", type=float, default=PREFETCH_DEFAULT_MIN_MEM_AVAIL_GIB)
    ap.add_argument("--max-mem-frac", type=float, default=PREFETCH_DEFAULT_MAX_MEM_FRAC)
    ap.add_argument("--convert-pth", default=None, help="Source ColdStore .pth checkpoint to cache as .safetensors")
    ap.add_argument("--cache-root", default=None, help="Target weight cache root for --convert-pth")
    ap.add_argument("--component", default=None, help="Cache component name for --convert-pth")
    ap.add_argument("--filename", default=None, help="Target .safetensors filename for --convert-pth")
    ap.add_argument("--unsafe-pickle", action="store_true", help="Allow weights_only=False when loading legacy .pth")
    args = ap.parse_args(argv)

    if args.prefetch_dir:
        min_gib = float(args.min_mem_avail_gib)
        max_frac = float(args.max_mem_frac)
        if not math.isfinite(min_gib) or min_gib < 0.0:
            ap.error(f"--min-mem-avail-gib must be finite and >= 0, got {args.min_mem_avail_gib!r}")
        if not math.isfinite(max_frac) or not (0.0 <= max_frac <= 1.0):
            ap.error(f"--max-mem-frac must be finite in [0.0, 1.0], got {args.max_mem_frac!r}")
        stop_ev = threading.Event()

        def _on_sig(_signum: int, _frame: Any) -> None:
            stop_ev.set()

        for sig_num in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig_num, _on_sig)
            except (ValueError, OSError):
                pass
        res = prefetch_weight_cache_dirs(
            args.prefetch_dir,
            prefixes=args.prefixes,
            min_mem_avail_bytes=int(min_gib * GIB_BYTES),
            max_mem_frac=max_frac,
            stop_event=stop_ev,
        )
        print(json.dumps(res), flush=True)
        return 0

    if args.convert_pth:
        if not args.cache_root or not args.component or not args.filename:
            ap.error("--convert-pth requires --cache-root, --component, and --filename")
        dst, hit = ensure_safetensors_ckpt_cache(
            args.convert_pth,
            cache_root=args.cache_root,
            component=args.component,
            filename=args.filename,
            weights_only=not bool(args.unsafe_pickle),
        )
        print(json.dumps({"path": str(dst), "cache_hit": hit}), flush=True)
        return 0

    ap.error("specify --prefetch-dir or --convert-pth")
    return 2


if __name__ == "__main__":
    raise SystemExit(_main_cli())
