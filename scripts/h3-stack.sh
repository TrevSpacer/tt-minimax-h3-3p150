#!/usr/bin/env bash
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
# h3-stack — Cleanly manage & switch host 4x Blackhole P150 K4 H3-Family / FLUX 3 stacks:
#   - flux3         : h6-card-fast.service     (MiniMax H3 Video + FLUX 3 + 9B PUP)
#   - h3image       : h6-card-h3family.service (MiniMax H3 Video + MiniMax H3 Image 16-Ref 4-16MP)
#   - lock [reason] : pin active stack against non-forced / remote switches (atomic 0644 JSON lock)
#   - unlock        : release operator stack pin
#   - status        : show active stack, lock state, h6.ready, :8198/:8199 health (--deep adds passive sysfs PCIe/AER/therm_trip/fan/EDAC, live stats RPC, /metrics)
#   - check-cards   : 100% passive card fault/red-light check (therm_trip, heartbeat, PCIe, AER, fan, temp, EDAC; --auto-reset safely resets when idle)
#   - reset-cards   : idle-guarded graceful stop -> refcnt==0 -> tt-reset-all [--dmc] -> restart active stack
#   - cache            : inspect h3_tt_weights/ + h3_ref_nvme/ + tt-metal-cache/ sizes (pass --prune-stale / --prune-dormant / --prune-metal-cache)
#   - maintain         : idle-safe weekly hygiene (clean-tmp + stale/metal cache prune + verify-deploy; pass --apply --idle-only --json)
#   - verify-deploy    : deterministically check byte parity across local & remote ComfyUI nodes/templates + precision drop-in + anchor dimensions
#   - sync-remote-client : dry-run (default) or --apply atomic sync of allow-listed remote nodes & templates to remote-client
#   - clean-tmp        : inspect expired /tmp/h3_stream_*.mp4 & _h3api_* temp orphans (dry-run by default; pass --apply when idle)
#
# Never touches h6-card-fast.service config; waits for /sys/module/tenstorrent/refcnt == 0
# between stops and starts so KMD/UMD transitions cleanly without card resets.
set -euo pipefail

CMD="${1:-status}"
FLAG="${2:-}"
UNIT_FLUX3="h6-card-fast.service"
UNIT_H3IMG="h6-card-h3family.service"
H3_DIR="${H3_DIR:-./tt_minimax_h3}"
SHM_DIR="${H3_SHM_DIR:-/dev/shm}"
COMFY_DIR="${H3_COMFY_DIR:-./comfy}"
FRIEND_DIR="${H3_REMOTE_CLIENT_DIR:-./comfy_remote}"
LORA_DIR="${H3_LORA_DIR:-$HOME/h3_lora}"
LORA_DIRS="${H3_LORA_DIRS:-${LORA_DIR}:${COMFY_DIR}/models/loras}"
READY="${H3_READY_FILE:-${H3_DIR}/h6.ready}"
SOCK="${H3_SOCK_FILE:-${H3_DIR}/h6.sock}"
LOCK_FILE="${H3_STACK_LOCK_FILE:-${H3_DIR}/h3_stack.lock}"
STACK_OP_FLOCK="${H3_STACK_OP_FLOCK:-${H3_DIR}/.h3_stack_op.flock}"
LAST_STACK_FILE="${H3_LAST_STACK_FILE:-${H3_DIR}/.h3_last_stack}"
AER_BASELINE_FILE="${H3_AER_BASELINE_FILE:-${H3_DIR}/.h3_aer_baseline.json}"
VIDEO_METRICS_URL="${H3_VIDEO_METRICS_URL:-http://127.0.0.1:8197/metrics}"
VIDEO_TASKS_URL="${H3_VIDEO_TASKS_URL:-}"
QWEN_HEALTH_URL="${H3_QWEN_HEALTH_URL:-http://127.0.0.1:8198/health}"
IMAGE_HEALTH_URL="${H3_IMAGE_HEALTH_URL:-http://127.0.0.1:8199/health}"
IMAGE_METRICS_URL="${H3_IMAGE_METRICS_URL:-http://127.0.0.1:8199/metrics}"
EDAC_CE_STATE_FILE="${H3_EDAC_CE_STATE_FILE:-${H3_DIR}/.h3_edac_ce_state.json}"
METAL_CACHE_DIR="${H3_METAL_CACHE_DIR:-${HOME}/.cache/tt-metal-cache}"
SEEDVR2_DP_CACHE_DIR="${H3_SEEDVR2_DP_CACHE_DIR:-${HOME}/.cache/h3_seedvr2_dp}"
UV_CACHE_DIR="${H3_UV_CACHE_DIR:-${HOME}/.cache/uv}"
METAL_CACHE_MAX_AGE_DAYS="${H3_METAL_CACHE_MAX_AGE_DAYS:-3}"
METAL_CACHE_MAX_GIB="${H3_METAL_CACHE_MAX_GIB:-20}"
CKPT_BIN="${H3_CKPT_BIN:-h3-ckpt}"
PRECISION_DROPIN_FILE="${H3_PRECISION_DROPIN_FILE:-${HOME}/.config/systemd/user/h6-card-h3family.service.d/65-hifi2-image.conf}"
REFCNT_FILE="/sys/module/tenstorrent/refcnt"
TT_RESET_BIN="${TT_RESET_BIN:-./scripts/tt-reset-all}"
SYSFS_TT_DIR="${H3_SYSFS_TT_DIR:-/sys/class/tenstorrent}"
HEARTBEAT_SAMPLE_S="${H3_HEARTBEAT_SAMPLE_S:-0.6}"
EDAC_GLOB="${H3_EDAC_GLOB:-/sys/devices/system/edac/mc/mc*/ue_count}"
EDAC_SYSFS_DIR="${H3_EDAC_SYSFS_DIR:-/sys/devices/system/edac/mc}"
if [ -n "${H3_EXPECTED_CARDS:-}" ]; then
  EXPECTED_CARDS="${H3_EXPECTED_CARDS}"
elif [ "$SYSFS_TT_DIR" = "/sys/class/tenstorrent" ]; then
  EXPECTED_CARDS="4"
else
  EXPECTED_CARDS="0"
fi
AUTO_RESET_COOLDOWN_S="${H3_AUTO_RESET_COOLDOWN_S:-3600}"
AUTO_RESET_STATE_FILE="${H3_AUTO_RESET_STATE_FILE:-${H3_DIR}/.h3_card_auto_reset.ts}"
OP_LOCK_HELD="0"

acquire_stack_op_lock() {
  if [ "$OP_LOCK_HELD" = "1" ]; then
    return 0
  fi
  mkdir -p "$(dirname "$STACK_OP_FLOCK")" 2>/dev/null || true
  if [ -L "$STACK_OP_FLOCK" ]; then
    echo "ERROR: refusing symlink lock file: $STACK_OP_FLOCK" >&2
    exit 4
  fi
  exec 9>>"$STACK_OP_FLOCK"
  if ! flock -w 30 9; then
    echo "ERROR: another h3-stack / h3-ckpt / tt-ensure-eth operation holds $STACK_OP_FLOCK" >&2
    exit 4
  fi
  OP_LOCK_HELD="1"
}

save_last_stack() {
  local name="$1"
  python3 - "$LAST_STACK_FILE" "$name" <<'PY' 2>/dev/null || true
import os, stat, sys, tempfile
path, val = sys.argv[1], sys.argv[2].strip()
parent = os.path.dirname(os.path.abspath(path))
if os.path.islink(parent) or not os.path.isdir(parent):
    sys.exit(0)
try:
    lst = os.lstat(path)
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        sys.exit(0)
except FileNotFoundError:
    pass
fd, tmp = tempfile.mkstemp(prefix=".h3_last_stack_", dir=parent)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(val + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
except Exception:
    try:
        os.unlink(tmp)
    except OSError:
        pass
PY
}

read_last_stack() {
  if [ -f "$LAST_STACK_FILE" ] && [ ! -L "$LAST_STACK_FILE" ]; then
    tr -d '[:space:]' < "$LAST_STACK_FILE" 2>/dev/null || true
  fi
}

write_aer_baseline() {
  python3 - "$H3_DIR" "$SYSFS_TT_DIR" "$EDAC_SYSFS_DIR" "$AER_BASELINE_FILE" <<'PY' 2>/dev/null || true
import json, os, stat, sys, tempfile, time
sys.path.insert(0, sys.argv[1])
import h3_weight_cache as wc
sysfs_dir, edac_dir, out_path = sys.argv[2], sys.argv[3], sys.argv[4]
parent = os.path.dirname(os.path.abspath(out_path))
if os.path.islink(parent) or not os.path.isdir(parent):
    sys.exit(0)
try:
    lst = os.lstat(out_path)
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        sys.exit(0)
except FileNotFoundError:
    pass
tel = wc.collect_passive_pcie_telemetry(sysfs_dir)
edac = wc.collect_edac_counts(edac_dir)
cards = {
    str(lk["dev_id"]): {
        "aer_nonfatal": int(lk.get("aer_nonfatal", 0) or 0),
        "aer_fatal": int(lk.get("aer_fatal", 0) or 0),
    }
    for lk in tel.get("pcie_links") or ()
}
payload = {"recorded_at": int(time.time()), "cards": cards, "edac_ce_total": int(edac.get("ce_total", 0))}
fd, tmp = tempfile.mkstemp(prefix=".h3_aer_base_", dir=parent)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(tmp, 0o600)
    os.replace(tmp, out_path)
except Exception:
    try:
        os.unlink(tmp)
    except OSError:
        pass
PY
}

stop_unit_unconditional() {
  local unit="$1"
  local st
  st="$(systemctl --user is-active "$unit" 2>/dev/null || true)"
  if [ "$st" != "inactive" ] && [ -n "$st" ]; then
    echo "[h3-stack] Stopping ${unit} (state=${st})..."
    systemctl --user stop "$unit" || true
  fi
  if [ "$st" = "failed" ]; then
    systemctl --user reset-failed "$unit" 2>/dev/null || true
  fi
}

show_lock_line() {
  python3 - "$LOCK_FILE" <<'PY'
import json, os, stat, sys
path = sys.argv[1]
flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
try:
    fd = os.open(path, flags)
except FileNotFoundError:
    print("stack lock                         : unlocked")
    sys.exit(0)
except OSError as exc:
    print(f"stack lock                         : LOCKED (unsafe/unreadable lock file: {exc})")
    sys.exit(0)
try:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        print("stack lock                         : LOCKED (non-regular lock file)")
        sys.exit(0)
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
        fd = -1
        obj = json.loads(fh.read(8192))
    if isinstance(obj, dict) and obj.get("locked", True):
        reason = str(obj.get("reason") or "operator lock")
        since = str(obj.get("locked_at") or "")
        suffix = f", since {since}" if since else ""
        print(f"stack lock                         : LOCKED ({reason}{suffix})")
    else:
        print("stack lock                         : unlocked")
except Exception as exc:
    print(f"stack lock                         : LOCKED (corrupt lock file: {exc})")
finally:
    if fd >= 0:
        try:
            os.close(fd)
        except OSError:
            pass
PY
}

cmd_lock() {
  shift || true
  local reason="${*:-operator lock}"
  python3 - "$LOCK_FILE" "$reason" <<'PY'
import datetime, json, os, stat, sys, tempfile
lock_path = sys.argv[1]
reason = sys.argv[2].strip() or "operator lock"
parent = os.path.dirname(os.path.abspath(lock_path))
if os.path.islink(parent) or not os.path.isdir(parent):
    print(f"ERROR: unsafe lock parent directory: {parent}", file=sys.stderr)
    sys.exit(1)
try:
    lst = os.lstat(lock_path)
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        print(f"ERROR: refusing to overwrite non-regular/symlink lock file: {lock_path}", file=sys.stderr)
        sys.exit(1)
except FileNotFoundError:
    pass
payload = {
    "locked": True,
    "reason": reason,
    "locked_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
data = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
fd, tmp_path = tempfile.mkstemp(prefix=".h3_stack_lock_", dir=parent)
try:
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, lock_path)
except Exception:
    try:
        os.unlink(tmp_path)
    except OSError:
        pass
    raise
print(f"[h3-stack] Locked ({lock_path}): {reason}")
PY
}

cmd_unlock() {
  python3 - "$LOCK_FILE" <<'PY'
import os, stat, sys
lock_path = sys.argv[1]
try:
    lst = os.lstat(lock_path)
except FileNotFoundError:
    print(f"[h3-stack] Already unlocked ({lock_path}).")
    sys.exit(0)
if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
    print(f"ERROR: refusing to unlink non-regular/symlink lock file: {lock_path}", file=sys.stderr)
    sys.exit(1)
os.unlink(lock_path)
print(f"[h3-stack] Unlocked ({lock_path}).")
PY
}

check_stack_lock() {
  if [ "$FLAG" = "--force" ]; then
    return 0
  fi
  python3 - "$LOCK_FILE" <<'PY'
import json, os, stat, sys
path = sys.argv[1]
flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
try:
    fd = os.open(path, flags)
except FileNotFoundError:
    sys.exit(0)
except OSError as exc:
    print(f"ERROR: Stack lock file unsafe/unreadable ({exc}). Fix or pass --force.", file=sys.stderr)
    sys.exit(4)
try:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        print("ERROR: Stack lock path is not a regular file. Fix or pass --force.", file=sys.stderr)
        sys.exit(4)
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
        obj = json.loads(fh.read(8192))
    if isinstance(obj, dict) and obj.get("locked", True):
        reason = str(obj.get("reason") or "operator lock")
        print(f"ERROR: Stack locked by operator: {reason}. Run 'h3-stack unlock' or pass --force.", file=sys.stderr)
        sys.exit(4)
except SystemExit:
    raise
except Exception as exc:
    print(f"ERROR: Stack lock file corrupt ({exc}). Run 'h3-stack unlock' or pass --force.", file=sys.stderr)
    sys.exit(4)
PY
}

is_8199_matching() {
  local expected_svc="$1"
  python3 - "$IMAGE_HEALTH_URL" "$expected_svc" <<'PY'
import json, sys, urllib.request
url, expected = sys.argv[1], sys.argv[2]
try:
    with urllib.request.urlopen(url, timeout=2.0) as r:
        obj = json.loads(r.read().decode("utf-8"))
except Exception:
    sys.exit(1)
if obj.get("ok") is True and str(obj.get("service") or "") == expected:
    sys.exit(0)
sys.exit(1)
PY
}

show_status() {
  local deep="0" as_json="0"
  shift || true
  for arg in "$@"; do
    case "$arg" in
      --deep) deep="1" ;;
      --json) as_json="1" ;;
      "") ;;
      *) echo "ERROR: unknown status flag '$arg' (want --deep|--json)" >&2; exit 2 ;;
    esac
  done
  local s_flux s_img refcnt
  s_flux="$(systemctl --user is-active "$UNIT_FLUX3" 2>/dev/null || true)"
  s_img="$(systemctl --user is-active "$UNIT_H3IMG" 2>/dev/null || true)"
  refcnt="$(cat "$REFCNT_FILE" 2>/dev/null || echo NA)"
  local payload_json
  payload_json="$(python3 - \
    "$s_flux" "$s_img" "$refcnt" "$LOCK_FILE" "$READY" \
    "$QWEN_HEALTH_URL" "$IMAGE_HEALTH_URL" "$VIDEO_METRICS_URL" "$IMAGE_METRICS_URL" \
    "$deep" "$H3_DIR" "$SYSFS_TT_DIR" "$HEARTBEAT_SAMPLE_S" "$EDAC_GLOB" "$EXPECTED_CARDS" \
    "$EDAC_SYSFS_DIR" "$AER_BASELINE_FILE" "$EDAC_CE_STATE_FILE" "$SOCK" "$PRECISION_DROPIN_FILE" \
    "$LORA_DIRS" <<'PY'
import glob, json, os, socket, stat, struct, sys, time, urllib.request
from pathlib import Path
(
    s_flux, s_img, refcnt, lock_file, ready_file,
    qwen_url, img_health_url, vid_metrics_url, img_metrics_url,
    deep_s, h3_dir, sysfs_dir, sample_s_str, edac_glob, exp_cards_str,
    edac_dir, base_path, ce_state_path, sock_path, dropin_path,
    lora_dirs_raw,
) = sys.argv[1:22]
deep = deep_s == "1"

def _count_available_loras(dirs_raw):
    seen = set()
    max_depth = 3
    for raw_d in dirs_raw.split(os.pathsep):
        d = raw_d.strip()
        if not d or os.path.islink(d) or not os.path.isdir(d):
            continue
        root_real = os.path.realpath(d)
        for cur, subdirs, files in os.walk(root_real, followlinks=False):
            rel_dir = os.path.relpath(cur, root_real)
            depth = 0 if rel_dir == "." else rel_dir.count(os.sep) + 1
            if depth >= max_depth:
                subdirs[:] = []
            else:
                subdirs[:] = [sd for sd in subdirs if not os.path.islink(os.path.join(cur, sd))]
            for fn in files:
                if not fn.endswith(".safetensors"):
                    continue
                fp = os.path.join(cur, fn)
                if os.path.islink(fp):
                    continue
                try:
                    st = os.lstat(fp)
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                    stem = fn[: -len(".safetensors")]
                    lid = stem if rel_dir == "." else f"{rel_dir}/{stem}"
                    seen.add(lid)
    return len(seen)

def _get_json(url, timeout=2.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None

def _read_precision_dropin(path):
    res = {"path": path, "present": False, "env": {}}
    fd = -1
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 8192:
            return res
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as fh:
            fd = -1
            raw = fh.read(8192)
        res["present"] = True
        for ln in raw.splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or not s.startswith("Environment="):
                continue
            kv = s[len("Environment="):].strip().strip('"').strip("'")
            if "=" in kv:
                k, v = kv.split("=", 1)
                res["env"][k.strip()] = v.strip()
    except OSError:
        pass
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
    return res

lock_state = {"locked": False, "reason": None, "locked_at": None}
try:
    fd = os.open(lock_file, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            lock_state = {"locked": True, "reason": "non-regular lock file", "locked_at": None}
        else:
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                obj = json.loads(fh.read(8192))
            if not isinstance(obj, dict) or obj.get("locked", True):
                lock_state = {
                    "locked": True,
                    "reason": str(obj.get("reason") or "operator lock") if isinstance(obj, dict) else "corrupt non-object lock file",
                    "locked_at": obj.get("locked_at") if isinstance(obj, dict) else None,
                }
    finally:
        if fd >= 0:
            os.close(fd)
except FileNotFoundError:
    pass
except Exception as exc:
    lock_state = {"locked": True, "reason": f"corrupt/unsafe lock file: {exc}", "locked_at": None}

ready_obj = None
if os.path.isfile(ready_file):
    try:
        with open(ready_file, "r", encoding="utf-8") as fh:
            ready_obj = json.load(fh)
    except Exception:
        ready_obj = None

img_health = _get_json(img_health_url)
dropin_info = _read_precision_dropin(dropin_path)
r_map = ready_obj if isinstance(ready_obj, dict) else {}
ih_map = img_health if isinstance(img_health, dict) else {}
precision_summary = {
    "video_profile": r_map.get("profile"),
    "pristine_hifi4": r_map.get("pristine_hifi4"),
    "image_profile": ih_map.get("image_profile") if ih_map.get("image_profile") is not None else r_map.get("image_profile"),
    "video_vae_hi_prec": r_map.get("video_vae_hi_prec"),
    "image_vae_hi_prec": ih_map.get("image_vae_hi_prec") if ih_map.get("image_vae_hi_prec") is not None else r_map.get("image_vae_hi_prec"),
    "image_vae_bf16_act": ih_map.get("image_vae_bf16_act") if ih_map.get("image_vae_bf16_act") is not None else r_map.get("image_vae_bf16_act"),
    "image_vae_hifi4": ih_map.get("image_vae_hifi4") if ih_map.get("image_vae_hifi4") is not None else r_map.get("image_vae_hifi4"),
    "dropin_present": dropin_info["present"],
}

raw_lora_scale = r_map.get("active_lora_scale")
lora_scale = (
    float(raw_lora_scale)
    if (isinstance(raw_lora_scale, (int, float)) and not isinstance(raw_lora_scale, bool))
    else None
)
lora_summary = {
    "active_lora": str(r_map.get("active_lora") or ""),
    "active_lora_scale": lora_scale,
    "available_count": _count_available_loras(lora_dirs_raw),
}

thermal_summary = None
if h3_dir and h3_dir not in sys.path:
    sys.path.insert(0, h3_dir)
try:
    import h3_queue_scheduler as _qsched
    _tsnap = _qsched.sample_tt_cards_passive(Path(sysfs_dir))
    if isinstance(_tsnap, dict) and _tsnap:
        thermal_summary = {
            "max_temp_c": _tsnap.get("max_temp_c"),
            "min_temp_c": _tsnap.get("min_temp_c"),
            "temp_spread_c": _tsnap.get("temp_spread_c"),
            "temp_spread_warn": bool(_tsnap.get("temp_spread_warn", False)),
            "over_warn_cards": list(_tsnap.get("over_warn_cards") or ()),
            "over_crit_cards": list(_tsnap.get("over_crit_cards") or ()),
            "total_power_w": _tsnap.get("total_power_w"),
            "cards": list(_tsnap.get("cards") or ()),
        }
except Exception:
    thermal_summary = None

out = {
    "services": {"flux3": s_flux, "h3image": s_img},
    "lock": lock_state,
    "refcnt": refcnt,
    "ready_file": ready_file,
    "ready": ready_obj,
    "precision": precision_summary,
    "precision_dropin": dropin_info,
    "lora": lora_summary,
    "thermal": thermal_summary,
    "qwen_health": _get_json(qwen_url),
    "image_health": img_health,
}

if deep:
    sys.path.insert(0, h3_dir)
    try:
        import h3_weight_cache as wc
        sample_s = float(sample_s_str)
        t0 = wc.collect_passive_pcie_telemetry(sysfs_dir)
        if sample_s > 0.0 and t0.get("pcie_links"):
            time.sleep(sample_s)
            t1 = wc.collect_passive_pcie_telemetry(sysfs_dir)
            prev = t0
        else:
            t1 = t0
            prev = None
        edac_ue = 0
        for p in glob.glob(edac_glob):
            try:
                with open(p, encoding="utf-8") as efh:
                    edac_ue += int(efh.read().strip())
            except (OSError, ValueError):
                pass
        edac_info = wc.collect_edac_counts(edac_dir) if os.path.isdir(edac_dir) else {"ce_total": 0, "ue_total": edac_ue}
        ce_total = int(edac_info.get("ce_total", 0) or 0)
        aer_baseline = None
        try:
            bfd = os.open(base_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                bst = os.fstat(bfd)
                if stat.S_ISREG(bst.st_mode) and bst.st_size <= 65536:
                    with os.fdopen(bfd, "r", encoding="utf-8") as bfh:
                        bfd = -1
                        cand = json.load(bfh)
                    if isinstance(cand, dict):
                        aer_baseline = cand
            finally:
                if bfd >= 0:
                    os.close(bfd)
        except Exception:
            aer_baseline = None
        base_ce = int(aer_baseline.get("edac_ce_total", ce_total) or 0) if isinstance(aer_baseline, dict) else ce_total
        ce_delta = max(0, ce_total - base_ce) if ce_total >= base_ce else ce_total
        verdict = wc.evaluate_passive_card_faults(
            t1, prev_telemetry=prev, edac_ue=edac_ue, edac_ce_delta=ce_delta,
            aer_baseline=aer_baseline, expected_cards=int(exp_cards_str),
        )
        out["cards"] = {"telemetry": t1, "edac_ue": edac_ue, "edac_ce": ce_total, "verdict": verdict}
    except Exception as exc:
        out["cards"] = {"error": str(exc)}

    sock_stats = None
    if os.path.exists(sock_path):
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(2.0)
            try:
                s.connect(sock_path)
                hb = json.dumps({"op": "stats"}).encode("utf-8")
                s.sendall(struct.pack("<I", len(hb)) + struct.pack("<Q", 0) + hb)
                def _rn(n):
                    b = bytearray(n); mv = memoryview(b); g = 0
                    while g < n:
                        k = s.recv_into(mv[g:], n - g)
                        if not k: raise EOFError
                        g += k
                    return bytes(b)
                hl = struct.unpack("<I", _rn(4))[0]
                bl = struct.unpack("<Q", _rn(8))[0]
                if hl > 1048576 or bl > 16777216:
                    raise ValueError(f"oversized sock_stats frame (hl={hl}, bl={bl})")
                sock_stats = json.loads(_rn(hl).decode("utf-8"))
                if bl: _rn(bl)
            finally:
                s.close()
        except Exception:
            sock_stats = None
    out["sock_stats"] = sock_stats
    out["video_metrics"] = _get_json(vid_metrics_url)
    out["image_metrics"] = _get_json(img_metrics_url)

print(json.dumps(out))
PY
)"
  if [ "$as_json" = "1" ]; then
    echo "$payload_json"
    return 0
  fi
  python3 - "$payload_json" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(f"h6-card-fast.service     (flux3)   : {d['services']['flux3']}")
print(f"h6-card-h3family.service (h3image) : {d['services']['h3image']}")
lk = d["lock"]
if lk.get("locked"):
    suf = f", since {lk['locked_at']}" if lk.get("locked_at") else ""
    print(f"stack lock                         : LOCKED ({lk.get('reason')}{suf})")
else:
    print("stack lock                         : unlocked")
print(f"tenstorrent refcnt                 : {d['refcnt']}")
if d["ready"] is not None:
    print(f"ready ({d['ready_file']}):")
    print(json.dumps(d["ready"]))
else:
    print("ready: none")
print(f":8198/health -> {json.dumps(d['qwen_health']) if d['qwen_health'] is not None else 'down'}")
print(f":8199/health -> {json.dumps(d['image_health']) if d['image_health'] is not None else 'down'}")
pr = d.get("precision") or {}
print(
    f"precision    -> video={pr.get('video_profile')} hifi4={pr.get('pristine_hifi4')} "
    f"image={pr.get('image_profile')} img_vae(hi={pr.get('image_vae_hi_prec')},"
    f"bf16={pr.get('image_vae_bf16_act')},hifi4={pr.get('image_vae_hifi4')}) "
    f"dropin={'present' if pr.get('dropin_present') else 'absent'}"
)
lr = d.get("lora") or {}
lr_act = lr.get("active_lora") or "none"
lr_sc = lr.get("active_lora_scale")
lr_sc_s = f" (scale={lr_sc})" if (lr.get("active_lora") and lr_sc is not None) else ""
print(f"lora         -> active={lr_act}{lr_sc_s} available={lr.get('available_count', 0)}")
th = d.get("thermal")
if isinstance(th, dict):
    ow = th.get("over_warn_cards") or []
    oc = th.get("over_crit_cards") or []
    sp_warn = bool(th.get("temp_spread_warn"))
    if ow or oc or sp_warn:
        c_desc = ", ".join(
            f"{c.get('dev')}({c.get('type') or '?'},{c.get('temp_c')}C,fan={c.get('fan_rpm') if c.get('fan_rpm') is not None else 'passive'})"
            for c in (th.get("cards") or [])
        )
        lvl = "CRIT" if oc else "WARN"
        print(
            f"thermal      -> {lvl} max={th.get('max_temp_c')}C spread={th.get('temp_spread_c')}C "
            f"power={th.get('total_power_w')}W [{c_desc}]"
        )
if "cards" in d:
    print("--- deep passive hwmon, PCIe/AER, fan RPM & EDAC (baseline-aware 2-sample, zero tt-smi) ---")
    cards = d["cards"]
    if "error" in cards:
        print(f"  cards telemetry error: {cards['error']}")
    else:
        tel = cards["telemetry"]
        v = cards["verdict"]
        for c in tel["pcie_links"]:
            rpm = tel["fan_rpms"].get(str(c["dev_id"]))
            rpm_s = f"{rpm} RPM" if rpm is not None else "n/a"
            temp_s = f"{c['temp_c']}C" if c.get("temp_c") is not None else "n/a"
            tc = c.get("therm_trip_count")
            tag = "DEGRADED" if c["degraded"] else ("UNREADABLE" if tc is None else ("TRIP" if int(tc) > 0 else "OK"))
            print(
                f"  card {c['dev_id']} [{tag}] type={c.get('card_type') or 'n/a'} temp={temp_s} "
                f"link={c['current_link_speed']} x{c['current_link_width']} (max={c['max_link_speed']}) "
                f"aer_cor={c['aer_cor']} aer_nf={c['aer_nonfatal']} aer_f={c.get('aer_fatal', 0)} "
                f"therm_trip={tc if tc is not None else 'n/a'} hb={c.get('heartbeat')} fan={rpm_s}"
            )
        print(
            f"  pcie_summary degraded_links={tel['degraded_links']} edac_ue={cards['edac_ue']} edac_ce={cards['edac_ce']} "
            f"card_health={'OK' if v['ok'] else 'FAULT(' + ','.join(v['faults']) + ')'}"
        )
    if d.get("sock_stats") is not None:
        print("h6.sock stats ->", json.dumps(d["sock_stats"]))
    print(f":8197/metrics -> {json.dumps(d['video_metrics']) if d.get('video_metrics') is not None else 'down'}")
    print(f":8199/metrics -> {json.dumps(d['image_metrics']) if d.get('image_metrics') is not None else 'down'}")
PY
}

check_comfy_idle() {
  if [ "$FLAG" = "--force" ]; then
    return 0
  fi
  local st_flux st_img
  st_flux="$(systemctl --user is-active "$UNIT_FLUX3" 2>/dev/null || true)"
  st_img="$(systemctl --user is-active "$UNIT_H3IMG" 2>/dev/null || true)"
  if [ "$st_flux" = "activating" ] || [ "$st_flux" = "reloading" ] || [ "$st_img" = "activating" ] || [ "$st_img" = "reloading" ]; then
    echo "ERROR: Card service is currently starting/reloading (${UNIT_FLUX3}=${st_flux}, ${UNIT_H3IMG}=${st_img}). Wait or pass --force." >&2
    exit 3
  fi
  local comfy_url="${H3_COMFY_URL:-}"
  if [ -z "$comfy_url" ]; then
    comfy_url="$(python3 - "$HOME/.config/comfyui-node.env" <<'PY'
import os, sys
env_p = sys.argv[1]
host = "127.0.0.1"
if os.path.isfile(env_p):
    try:
        with open(env_p, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#") or not s.startswith("COMFY_LISTEN="):
                    continue
                val = s.split("=", 1)[1].strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1].strip()
                if val:
                    host = val
    except OSError:
        pass
if host in ("", "0.0.0.0", "::", "[::]"):
    host = "127.0.0.1"
elif ":" in host and not host.startswith("["):
    host = f"[{host}]"
print(f"http://{host}:8188")
PY
)"
  fi
  python3 - "$comfy_url" "$IMAGE_HEALTH_URL" "$IMAGE_METRICS_URL" "$VIDEO_METRICS_URL" "$VIDEO_TASKS_URL" "$QWEN_HEALTH_URL" <<'PY'
import json, sys, urllib.error, urllib.parse, urllib.request
comfy_url, img_health, img_metrics, vid_metrics, vid_tasks, qwen_health = (
    sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
)
if not vid_tasks:
    _vp = urllib.parse.urlsplit(vid_metrics)
    vid_tasks = f"{_vp.scheme}://{_vp.netloc}/scheduler/tasks"

def _is_refused(exc):
    cur = exc
    seen = set()
    while isinstance(cur, BaseException) and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ConnectionRefusedError):
            return True
        rsn = getattr(cur, "reason", None)
        if isinstance(rsn, BaseException):
            cur = rsn
        else:
            cur = cur.__cause__ or cur.__context__
    return False

try:
    with urllib.request.urlopen(f"{comfy_url}/api/queue", timeout=3.0) as r:
        q = json.loads(r.read().decode("utf-8"))
    run_q = q.get("queue_running") or []
    pend_q = q.get("queue_pending") or []
    if run_q or pend_q:
        print(
            f"ERROR: ComfyUI :8188 has active/pending jobs (running={len(run_q)}, pending={len(pend_q)}). "
            "Wait for idle or pass --force.",
            file=sys.stderr,
        )
        sys.exit(3)
except SystemExit:
    raise
except Exception as exc:
    if not _is_refused(exc):
        print(f"ERROR: ComfyUI :8188 queue probe failed ({exc}); refusing to interrupt (pass --force).", file=sys.stderr)
        sys.exit(3)

try:
    with urllib.request.urlopen(vid_metrics, timeout=2.0) as r:
        vm = json.loads(r.read().decode("utf-8"))
    v_jobs = vm.get("jobs") if isinstance(vm.get("jobs"), dict) else {}
    v_active = int(vm.get("active_jobs", v_jobs.get("running", 0)) or 0) + int(vm.get("queue_depth", v_jobs.get("queued", 0)) or 0)
    if v_active > 0:
        print(
            f"ERROR: Video API :8197 has active/queued jobs (active={v_active}). Wait for idle or pass --force.",
            file=sys.stderr,
        )
        sys.exit(3)
except SystemExit:
    raise
except Exception as exc:
    if not _is_refused(exc):
        print(f"ERROR: Video API :8197/metrics probe failed ({exc}); refusing to interrupt (pass --force).", file=sys.stderr)
        sys.exit(3)

try:
    with urllib.request.urlopen(img_health, timeout=2.0) as r:
        h = json.loads(r.read().decode("utf-8"))
    if h.get("busy") or int(h.get("queue_depth") or 0) > 0:
        print(
            f"ERROR: Image backend :8199 ({h.get('service')}) is busy (busy={h.get('busy')}, "
            f"queue_depth={h.get('queue_depth', 0)}). Wait for idle or pass --force.",
            file=sys.stderr,
        )
        sys.exit(3)
    if h.get("service") == "minimax-h3-image-4p150" and "queue_depth" not in h:
        try:
            with urllib.request.urlopen(img_metrics, timeout=2.0) as r2:
                m = json.loads(r2.read().decode("utf-8"))
            if m.get("busy") or int(m.get("queue_depth") or 0) > 0:
                print(
                    f"ERROR: Image backend :8199 has active/queued jobs (busy={m.get('busy')}, "
                    f"queue_depth={m.get('queue_depth', 0)}). Wait for idle or pass --force.",
                    file=sys.stderr,
                )
                sys.exit(3)
        except SystemExit:
            raise
        except Exception as exc:
            if not _is_refused(exc):
                print(f"ERROR: Image backend :8199/metrics probe failed ({exc}); refusing to interrupt (pass --force).", file=sys.stderr)
                sys.exit(3)
except SystemExit:
    raise
except Exception as exc:
    if not _is_refused(exc):
        print(f"ERROR: Image backend :8199/health probe failed ({exc}); refusing to interrupt (pass --force).", file=sys.stderr)
        sys.exit(3)

try:
    with urllib.request.urlopen(vid_tasks, timeout=2.0) as r:
        vt = json.loads(r.read().decode("utf-8"))
    running_ext = [
        t for t in (vt.get("tasks") or [])
        if isinstance(t, dict) and str(t.get("state") or "").lower() == "running"
    ]
    if running_ext:
        names = ", ".join(str(t.get("name") or t.get("task_id") or "external") for t in running_ext[:3])
        print(
            f"ERROR: Active external card task(s) registered at :8197/scheduler/tasks ({names}). "
            "Wait for idle or pass --force.",
            file=sys.stderr,
        )
        sys.exit(3)
except SystemExit:
    raise
except Exception as exc:
    if not _is_refused(exc):
        print(f"ERROR: External task probe ({vid_tasks}) failed ({exc}); refusing to interrupt (pass --force).", file=sys.stderr)
        sys.exit(3)

try:
    with urllib.request.urlopen(qwen_health, timeout=2.0) as r:
        qh = json.loads(r.read().decode("utf-8"))
    if isinstance(qh, dict) and qh.get("busy"):
        print(
            "ERROR: Qwen3-VL :8198 backend is currently busy. Wait for idle or pass --force.",
            file=sys.stderr,
        )
        sys.exit(3)
except SystemExit:
    raise
except Exception as exc:
    if not _is_refused(exc):
        print(f"ERROR: Qwen3-VL :8198/health probe failed ({exc}); refusing to interrupt (pass --force).", file=sys.stderr)
        sys.exit(3)
PY
}

wait_refcnt_zero() {
  local i rc
  for i in $(seq 1 45); do
    rc="$(cat "$REFCNT_FILE" 2>/dev/null || echo 0)"
    if [ "$rc" = "0" ]; then
      return 0
    fi
    sleep 2
  done
  echo "ERROR: timed out waiting for $REFCNT_FILE == 0 (current: $(cat "$REFCNT_FILE" 2>/dev/null || echo NA))" >&2
  exit 1
}

switch_to() {
  local target_unit="$1"
  local other_unit="$2"
  local label="$3"
  local expected_svc="$4"
  local skip_prechecks="${5:-0}"

  acquire_stack_op_lock

  if systemctl --user is-active --quiet "$target_unit" && [ -f "$READY" ] && is_8199_matching "$expected_svc"; then
    echo "[h3-stack] Already running ${label} (${target_unit})."
    show_status
    exit 0
  fi

  if [ "$skip_prechecks" != "1" ]; then
    check_stack_lock
    check_comfy_idle
  fi

  local prev_stack="unknown" target_stack="flux3" sw_t0
  if systemctl --user is-active --quiet "$UNIT_H3IMG"; then
    prev_stack="h3image"
  elif systemctl --user is-active --quiet "$UNIT_FLUX3"; then
    prev_stack="flux3"
  fi
  if [ "$target_unit" = "$UNIT_H3IMG" ]; then
    target_stack="h3image"
  fi
  sw_t0="$(date +%s)"

  stop_unit_unconditional "$other_unit"
  stop_unit_unconditional "$target_unit"
  wait_refcnt_zero
  if [ -f "$READY" ] && [ ! -L "$READY" ]; then
    rm -f "$READY"
  fi

  if [ "$target_unit" = "$UNIT_H3IMG" ]; then
    save_last_stack "h3image"
  else
    save_last_stack "flux3"
  fi
  echo "[h3-stack] Starting ${target_unit} (${label})..."
  systemctl --user daemon-reload
  systemctl --user start "$target_unit"

  local i st_u
  for i in $(seq 1 210); do
    st_u="$(systemctl --user is-active "$target_unit" 2>/dev/null || true)"
    if [ -f "$READY" ] && [ "$st_u" = "active" ] && is_8199_matching "$expected_svc"; then
      echo "[h3-stack] READY (${i}x2s): ${label} (${target_unit}) is live!"
      if [ "${H3_STACK_SKIP_ARCHIVE:-0}" != "1" ]; then
        local sw_dt="$(( $(date +%s) - sw_t0 ))"
        python3 - "$H3_DIR" "$prev_stack" "$target_stack" "$sw_dt" <<'PYEOF' 2>/dev/null || true
import sys
sys.path.insert(0, sys.argv[1])
import h3_queue_scheduler as sched
sched.record_stack_switch_to_archive(sys.argv[2], sys.argv[3], float(sys.argv[4]), actor="operator")
PYEOF
      fi
      show_status
      exit 0
    fi
    if [ "$st_u" != "active" ] && [ "$st_u" != "activating" ] && [ "$st_u" != "reloading" ]; then
      echo "ERROR: ${target_unit} failed to start (state=${st_u:-unknown})!" >&2
      journalctl --user -u "$target_unit" -n 50 --no-pager >&2
      exit 1
    fi
    sleep 2
  done
  echo "ERROR: timed out waiting for $READY and :8199/health (${expected_svc}) from ${target_unit}" >&2
  exit 1
}

cmd_cache() {
  local prune="0" prune_dormant="0" prune_metal="0" as_json="0"
  shift || true
  for arg in "$@"; do
    case "$arg" in
      --prune-stale) prune="1" ;;
      --prune-dormant) prune_dormant="1" ;;
      --prune-metal-cache) prune_metal="1" ;;
      --force) FLAG="--force" ;;
      --json) as_json="1" ;;
      "") ;;
      *) echo "ERROR: unknown cache flag '$arg' (want --prune-stale|--prune-dormant|--prune-metal-cache|--force|--json)" >&2; exit 2 ;;
    esac
  done
  if [ "$prune" = "1" ] || [ "$prune_dormant" = "1" ] || [ "$prune_metal" = "1" ]; then
    acquire_stack_op_lock
    if [ "$prune_dormant" = "1" ]; then
      check_stack_lock
    fi
    check_comfy_idle
  fi
  python3 - "$H3_DIR" "$prune" "$prune_dormant" "$prune_metal" "$as_json" "$METAL_CACHE_DIR" "$UV_CACHE_DIR" "${COMFY_DIR}/input" "$METAL_CACHE_MAX_AGE_DAYS" "$METAL_CACHE_MAX_GIB" "$READY" "$SEEDVR2_DP_CACHE_DIR" <<'PY'
import fnmatch, inspect, json, math, os, re, shutil, stat, sys, time
sys.path.insert(0, sys.argv[1])
import h3_weight_cache as wc
prune = sys.argv[2] == "1"
prune_dormant = sys.argv[3] == "1"
prune_metal = sys.argv[4] == "1"
as_json = sys.argv[5] == "1"
metal_dir, uv_dir, comfy_in = sys.argv[6], sys.argv[7], sys.argv[8]
ready_file = sys.argv[11]
seedvr2_dp_dir = sys.argv[12]
try:
    max_age_days = float(sys.argv[9])
    max_gib = float(sys.argv[10])
except ValueError as exc:
    print(f"ERROR: invalid metal cache limit: {exc}", file=sys.stderr)
    sys.exit(2)
if not math.isfinite(max_age_days) or max_age_days < 0.0:
    print(f"ERROR: H3_METAL_CACHE_MAX_AGE_DAYS must be finite >= 0, got {sys.argv[9]!r}", file=sys.stderr)
    sys.exit(2)
if not math.isfinite(max_gib) or max_gib < 0.0:
    print(f"ERROR: H3_METAL_CACHE_MAX_GIB must be finite >= 0, got {sys.argv[10]!r}", file=sys.stderr)
    sys.exit(2)

_wc_params = inspect.signature(wc.inspect_and_prune_weight_caches).parameters
if prune_dormant and "prune_dormant" not in _wc_params:
    print("ERROR: h3_weight_cache.inspect_and_prune_weight_caches does not support prune_dormant", file=sys.stderr)
    sys.exit(2)
_wc_kwargs = {"prune_stale": prune}
if "ready_file" in _wc_params:
    _wc_kwargs["ready_file"] = ready_file
if "prune_dormant" in _wc_params:
    _wc_kwargs["prune_dormant"] = prune_dormant
rep = wc.inspect_and_prune_weight_caches(**_wc_kwargs)

def _tree_bytes_and_mtime(root):
    total = 0
    count = 0
    newest = 0.0
    if not os.path.isdir(root) or os.path.islink(root):
        return 0, 0, 0.0
    for dp, _dn, fns in os.walk(root, followlinks=False):
        for fn in fns:
            fp = os.path.join(dp, fn)
            try:
                st = os.lstat(fp)
                if stat.S_ISREG(st.st_mode):
                    total += int(st.st_size)
                    count += 1
                    mt = max(float(st.st_mtime), float(st.st_atime))
                    if mt > newest:
                        newest = mt
            except OSError:
                pass
    if count == 0:
        try:
            rst = os.lstat(root)
            newest = max(float(rst.st_mtime), float(rst.st_atime))
        except OSError:
            newest = 0.0
    return total, count, newest

def _tree_bytes(root):
    total, count, _newest = _tree_bytes_and_mtime(root)
    return total, count

def _is_owned_dir(path, uid):
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and st.st_uid == uid

now_s = time.time()
cutoff = now_s - max_age_days * 86400.0
protect_cutoff = now_s - 3600.0
try:
    if ready_file and os.path.isfile(ready_file):
        rmt = float(os.lstat(ready_file).st_mtime)
        if rmt <= now_s:
            protect_cutoff = min(protect_cutoff, rmt - 600.0)
except OSError:
    pass
my_uid = os.getuid()
_LEGACY_BUILD_RE = re.compile(r"^tt-metal-cache(?:[0-9]+)?$")
_DP_CARD_RE = re.compile(r"^c[0-9]+$")

def _scan_and_prune_metal_root(root_dir, *, do_prune, apply_budget):
    pruned_dirs = 0
    reclaimed_bytes = 0
    prunable_entries = 0
    prunable_bytes = 0
    if not _is_owned_dir(root_dir, my_uid):
        return {
            "root": root_dir, "bytes": 0, "files": 0,
            "prunable_entries": 0, "prunable_bytes": 0,
            "pruned_entries": 0, "reclaimed_bytes": 0,
        }
    root_real = os.path.realpath(root_dir)
    candidates = []

    def _collect_cands(cur_dir, depth):
        try:
            names = sorted(os.listdir(cur_dir))
        except OSError:
            return
        sub_dirs = []
        has_reg = False
        for nm in names:
            cp = os.path.join(cur_dir, nm)
            try:
                cst = os.lstat(cp)
            except OSError:
                continue
            if cst.st_uid != my_uid:
                continue
            if stat.S_ISREG(cst.st_mode):
                has_reg = True
                if depth == 0:
                    candidates.append((max(float(cst.st_mtime), float(cst.st_atime)), int(cst.st_size), cp, False, cur_dir))
            elif stat.S_ISDIR(cst.st_mode):
                sub_dirs.append(cp)
        if depth == 0:
            for sd in sub_dirs:
                _collect_cands(sd, 1)
            return
        if sub_dirs and not has_reg and depth < 3:
            for sd in sub_dirs:
                _collect_cands(sd, depth + 1)
            return
        sz, _cnt, newest = _tree_bytes_and_mtime(cur_dir)
        candidates.append((newest, sz, cur_dir, True, os.path.dirname(cur_dir)))

    for top in sorted(os.listdir(root_real)):
        top_p = os.path.join(root_real, top)
        if not _is_owned_dir(top_p, my_uid):
            continue
        if _LEGACY_BUILD_RE.fullmatch(top):
            sz, _cnt, newest = _tree_bytes_and_mtime(top_p)
            candidates.append((newest, sz, top_p, True, root_real))
        else:
            _collect_cands(top_p, 0)

    def _delete_cand(entry):
        _mt, sz, path_c, is_dir, parent_c = entry
        if os.path.islink(path_c):
            return None
        try:
            cst = os.lstat(path_c)
        except OSError:
            return None
        if cst.st_uid != my_uid:
            return None
        if is_dir and not stat.S_ISDIR(cst.st_mode):
            return None
        if (not is_dir) and not stat.S_ISREG(cst.st_mode):
            return None
        cand_real = os.path.realpath(path_c)
        if cand_real != os.path.abspath(path_c) or cand_real == root_real or not cand_real.startswith(root_real + os.sep):
            return None
        try:
            if is_dir:
                shutil.rmtree(path_c)
            else:
                os.unlink(path_c)
            if parent_c != root_real and os.path.dirname(parent_c) != root_real and not os.path.islink(parent_c):
                try:
                    if not os.listdir(parent_c):
                        os.rmdir(parent_c)
                except OSError:
                    pass
            return sz
        except OSError:
            return None

    to_prune = []
    remaining = []
    for cand in candidates:
        if cand[0] < cutoff and cand[0] < protect_cutoff:
            to_prune.append(cand)
        else:
            remaining.append(cand)

    if apply_budget and max_gib > 0.0:
        budget_b = int(max_gib * (1024 ** 3))
        rem_bytes = sum(c[1] for c in remaining)
        if rem_bytes > budget_b:
            for cand in sorted(remaining, key=lambda c: c[0]):
                if rem_bytes <= budget_b:
                    break
                if cand[0] >= protect_cutoff:
                    continue
                to_prune.append(cand)
                rem_bytes -= cand[1]

    prunable_entries = len(to_prune)
    prunable_bytes = sum(c[1] for c in to_prune)

    if do_prune:
        for cand in to_prune:
            reclaimed = _delete_cand(cand)
            if reclaimed is not None:
                pruned_dirs += 1
                reclaimed_bytes += reclaimed
        for top in sorted(os.listdir(root_real)):
            top_p = os.path.join(root_real, top)
            try:
                tst = os.lstat(top_p)
                if stat.S_ISDIR(tst.st_mode) and tst.st_uid == my_uid and not os.listdir(top_p):
                    os.rmdir(top_p)
            except OSError:
                pass

    cur_bytes, cur_files = _tree_bytes(root_real)
    return {
        "root": root_dir, "bytes": cur_bytes, "files": cur_files,
        "prunable_entries": prunable_entries, "prunable_bytes": prunable_bytes,
        "pruned_entries": pruned_dirs, "reclaimed_bytes": reclaimed_bytes,
    }

primary_metal = _scan_and_prune_metal_root(metal_dir, do_prune=prune_metal, apply_budget=True)

dp_metal_reports = []
if seedvr2_dp_dir and _is_owned_dir(seedvr2_dp_dir, my_uid):
    dp_real = os.path.realpath(seedvr2_dp_dir)
    for cname in sorted(os.listdir(dp_real)):
        if not _DP_CARD_RE.fullmatch(cname):
            continue
        c_dir = os.path.join(dp_real, cname)
        if not _is_owned_dir(c_dir, my_uid):
            continue
        c_cache = os.path.join(c_dir, ".cache")
        if not _is_owned_dir(c_cache, my_uid):
            continue
        c_metal = os.path.join(c_cache, "tt-metal-cache")
        has_metal = _is_owned_dir(c_metal, my_uid)
        entry = (
            _scan_and_prune_metal_root(c_metal, do_prune=prune_metal, apply_budget=True)
            if has_metal
            else {
                "root": c_metal, "bytes": 0, "files": 0,
                "prunable_entries": 0, "prunable_bytes": 0,
                "pruned_entries": 0, "reclaimed_bytes": 0,
            }
        )
        entry["card"] = cname
        # Also prune aged legacy sibling dirs cN/.cache/tt-metal-cache[0-9]+ (never cN/.cache/tt-metal-cache or bh kernels)
        sib_prunable = 0
        sib_prunable_b = 0
        sib_pruned = 0
        sib_reclaimed = 0
        c_cache_real = os.path.realpath(c_cache)
        for sib in sorted(os.listdir(c_cache_real)):
            if sib == "tt-metal-cache" or not re.fullmatch(r"tt-metal-cache[0-9]+", sib):
                continue
            sib_p = os.path.join(c_cache_real, sib)
            if os.path.islink(sib_p) or not _is_owned_dir(sib_p, my_uid):
                continue
            sib_real = os.path.realpath(sib_p)
            if sib_real != os.path.abspath(sib_p) or not sib_real.startswith(c_cache_real + os.sep):
                continue
            sz, _cnt, newest = _tree_bytes_and_mtime(sib_p)
            if newest < cutoff and newest < protect_cutoff:
                sib_prunable += 1
                sib_prunable_b += sz
                if prune_metal and not os.path.islink(sib_p) and _is_owned_dir(sib_p, my_uid):
                    try:
                        shutil.rmtree(sib_p)
                        sib_pruned += 1
                        sib_reclaimed += sz
                    except OSError:
                        pass
        entry["prunable_entries"] += sib_prunable
        entry["prunable_bytes"] += sib_prunable_b
        entry["pruned_entries"] += sib_pruned
        entry["reclaimed_bytes"] += sib_reclaimed
        if has_metal or sib_prunable > 0 or sib_pruned > 0:
            dp_metal_reports.append(entry)

uv_bytes, uv_files = _tree_bytes(uv_dir)
anchor_pats = ("bakeoff_*.png", "h3anchor_*.png", "c4_flux3_harbour_anchor.png", "c6_cand2_deck_clean_s12712.png", "rope_closeup_cand3_s303.png")
non_anchor_bytes = 0
non_anchor_count = 0
if os.path.isdir(comfy_in) and not os.path.islink(comfy_in):
    for fn in os.listdir(comfy_in):
        if any(fnmatch.fnmatch(fn, pat) for pat in anchor_pats):
            continue
        fp = os.path.join(comfy_in, fn)
        try:
            st = os.lstat(fp)
            if stat.S_ISREG(st.st_mode):
                non_anchor_bytes += int(st.st_size)
                non_anchor_count += 1
        except OSError:
            pass

rep["weight_dir_count"] = (
    len(rep.get("active_weight_dirs") or ())
    + len(rep.get("dormant_weight_dirs") or ())
    + len(rep.get("stale_weight_dirs") or ())
)
rep["tt_metal_cache"] = primary_metal
rep["seedvr2_dp_metal_caches"] = dp_metal_reports
rep["uv_cache"] = {"root": uv_dir, "bytes": uv_bytes, "files": uv_files}
rep["comfy_input_non_anchors"] = {"root": comfy_in, "bytes": non_anchor_bytes, "files": non_anchor_count}

if as_json:
    print(json.dumps(rep, indent=2, sort_keys=True))
    sys.exit(0)

gib = 1024 ** 3
mib = 1024 ** 2
dormant_list = rep.get("dormant_weight_dirs") or []
pruned_dormant = set(rep.get("pruned_dormant_dirs") or ())
print(
    f"Weight cache ({rep['weight_root']}): {rep['weight_bytes'] / gib:.2f} GiB across "
    f"{len(rep['active_weight_dirs'])} active + {len(dormant_list)} dormant + {len(rep['stale_weight_dirs'])} stale dir(s)"
)
for d in rep["active_weight_dirs"]:
    print(f"  [ACTIVE] {d['name']} ({d['bytes'] / gib:.2f} GiB) -> {d['source_real']}")
for d in dormant_list:
    tag = "PRUNED-DORMANT" if d["name"] in pruned_dormant else "DORMANT(opt-in --prune-dormant)"
    print(f"  [{tag}] {d['name']} ({d['bytes'] / gib:.2f} GiB, {d['reason']}) -> {d['source_real']}")
for d in rep["stale_weight_dirs"]:
    tag = "PRUNED" if d["name"] in rep["pruned_weight_dirs"] else "STALE(dry-run)"
    print(f"  [{tag}] {d['name']} ({d['bytes'] / gib:.2f} GiB, {d['reason']}) -> {d['source_real']}")
rn = rep["ref_nvme"]
print(f"Ref NVMe cache ({rn['root']}): {rn['bytes'] / mib:.1f} MiB across {rn['entries']} entry(s)")
for ns, info in sorted(rn["by_namespace"].items()):
    print(f"  [{ns}] {info['entries']} entries, {info['bytes'] / mib:.1f} MiB")
print(
    f"tt-metal-cache ({primary_metal['root']}): {primary_metal['bytes'] / gib:.2f} GiB ({primary_metal['files']} files; "
    f"prunable={primary_metal['prunable_entries']}/{primary_metal['prunable_bytes'] / gib:.2f} GiB, "
    f"pruned={primary_metal['pruned_entries']}, reclaimed={primary_metal['reclaimed_bytes'] / gib:.2f} GiB)"
)
if dp_metal_reports:
    dp_b = sum(e["bytes"] for e in dp_metal_reports)
    dp_pb = sum(e["prunable_bytes"] for e in dp_metal_reports)
    dp_pe = sum(e["prunable_entries"] for e in dp_metal_reports)
    dp_pd = sum(e["pruned_entries"] for e in dp_metal_reports)
    dp_rb = sum(e["reclaimed_bytes"] for e in dp_metal_reports)
    print(
        f"seedvr2_dp metal caches ({len(dp_metal_reports)} cards, CoW-shared): {dp_b / gib:.2f} GiB logical "
        f"(prunable={dp_pe}/{dp_pb / gib:.2f} GiB, pruned={dp_pd}, reclaimed={dp_rb / gib:.2f} GiB logical)"
    )
print(f"uv cache ({uv_dir}): {uv_bytes / gib:.2f} GiB ({uv_files} files)")
print(f"comfy/input non-anchors ({comfy_in}): {non_anchor_bytes / mib:.1f} MiB ({non_anchor_count} files)")
PY
}

cmd_verify_deploy() {
  local as_json="0"
  shift || true
  for arg in "$@"; do
    case "$arg" in
      --json) as_json="1" ;;
      "") ;;
      *) echo "ERROR: unknown verify-deploy flag '$arg' (want --json)" >&2; exit 2 ;;
    esac
  done
  local fail=0
  local _v_log
  _v_log="$(mktemp "${TMPDIR:-/tmp}/.h3_verify_deploy_XXXXXX.tsv")"
  trap "rm -f $(printf '%q' "$_v_log")" EXIT RETURN

  _record_chk() {
    local status="$1" label="$2" msg="$3"
    local clean_msg
    clean_msg="${msg//$'\t'/ }"
    clean_msg="${clean_msg//$'\n'/ }"
    printf '%s\t%s\t%s\n' "$status" "$label" "$clean_msg" >> "$_v_log"
    if [ "$as_json" != "1" ]; then
      if [ "$status" = "OK" ]; then
        echo "[OK]   ${label}: ${msg}"
      else
        echo "[FAIL] ${label}: ${msg}"
      fi
    fi
  }

  _cmp_pair() {
    local a="$1" b="$2" label="$3"
    if [ ! -f "$a" ]; then
      _record_chk "FAIL" "$label" "missing $a"
      fail=1
      return
    fi
    if cmp -s "$a" "$b" 2>/dev/null; then
      _record_chk "OK" "$label" "byte-identical"
    elif sudo -n cmp -s "$a" "$b" 2>/dev/null; then
      _record_chk "OK" "$label" "byte-identical (sudo)"
    else
      _record_chk "FAIL" "$label" "MISMATCH or missing ($a vs $b)"
      fail=1
    fi
  }

  _cmp_pair "${H3_DIR}/h3_3card_nodes.py" "${COMFY_DIR}/custom_nodes/h3_3card_nodes.py" "h3_3card_nodes.py"
  _cmp_pair "${H3_DIR}/h6_nodes.py" "${COMFY_DIR}/custom_nodes/h6_nodes.py" "h6_nodes.py"
  if [ -f "${H3_DIR}/h3_queue_scheduler.py" ] || [ -f "${COMFY_DIR}/custom_nodes/tt_minimax_h3/h3_queue_scheduler.py" ]; then
    _cmp_pair "${H3_DIR}/h3_queue_scheduler.py" "${COMFY_DIR}/custom_nodes/tt_minimax_h3/h3_queue_scheduler.py" "tt_minimax_h3/h3_queue_scheduler.py"
  fi
  if [ -f "${COMFY_DIR}/custom_nodes/h3_queue_scheduler.py" ]; then
    _record_chk "FAIL" "stale_custom_nodes_h3_queue_scheduler" "stale top-level ${COMFY_DIR}/custom_nodes/h3_queue_scheduler.py causes ComfyUI boot skip warning (canonical: tt_minimax_h3/h3_queue_scheduler.py)"
    fail=1
  fi
  if [ "$H3_DIR" = "./tt_minimax_h3" ] || [ -f "${H3_DIR}/h3_core_io.py" ] || [ -f "${COMFY_DIR}/custom_nodes/tt_minimax_h3/h3_core_io.py" ]; then
    _cmp_pair "${H3_DIR}/h3_core_io.py" "${COMFY_DIR}/custom_nodes/tt_minimax_h3/h3_core_io.py" "tt_minimax_h3/h3_core_io.py"
    _cmp_pair "${COMFY_DIR}/custom_nodes/tt_minimax_h3/h3_core_io.py" "${FRIEND_DIR}/custom_nodes/tt_minimax_h3/h3_core_io.py" "remote-client/tt_minimax_h3/h3_core_io.py"
  fi
  if [ -f "${COMFY_DIR}/custom_nodes/h3_core_io.py" ]; then
    _record_chk "FAIL" "stale_custom_nodes_h3_core_io" "stale top-level ${COMFY_DIR}/custom_nodes/h3_core_io.py (canonical: tt_minimax_h3/h3_core_io.py)"
    fail=1
  fi
  if [ "$H3_DIR" = "./tt_minimax_h3" ] || [ -f "${H3_DIR}/h3_queue_archive.py" ] || [ -f "${COMFY_DIR}/custom_nodes/tt_minimax_h3/h3_queue_archive.py" ]; then
    _cmp_pair "${H3_DIR}/h3_queue_archive.py" "${COMFY_DIR}/custom_nodes/tt_minimax_h3/h3_queue_archive.py" "tt_minimax_h3/h3_queue_archive.py"
  fi
  if [ -f "${COMFY_DIR}/custom_nodes/h3_queue_archive.py" ]; then
    _record_chk "FAIL" "stale_custom_nodes_h3_queue_archive" "stale top-level ${COMFY_DIR}/custom_nodes/h3_queue_archive.py (canonical: tt_minimax_h3/h3_queue_archive.py)"
    fail=1
  fi
  local _forb_f _forb_p
  for _forb_f in h3_queue_scheduler.py h3_queue_archive.py video_usdu.py h3_3card_vae_fast.py h3_3card_ref_cond.py; do
    _forb_p="${FRIEND_DIR}/custom_nodes/tt_minimax_h3/${_forb_f}"
    if [ -e "$_forb_p" ] || [ -L "$_forb_p" ] || sudo -n test -e "$_forb_p" -o -L "$_forb_p" 2>/dev/null; then
      _record_chk "FAIL" "forbidden_remote_client_${_forb_f%.py}" "forbidden local-only module present in remote-client (${_forb_p})"
      fail=1
    fi
  done
  local _leaf3_f _leaf3_stale _leaf3_friend
  for _leaf3_f in h3_3card_vae_fast.py h3_3card_ref_cond.py; do
    _leaf3_stale="${COMFY_DIR}/custom_nodes/${_leaf3_f}"
    if [ -e "$_leaf3_stale" ] || [ -L "$_leaf3_stale" ]; then
      _record_chk "FAIL" "stale_custom_nodes_${_leaf3_f%.py}" "stale top-level ${_leaf3_stale} causes ComfyUI boot skip warning (canonical: ${H3_DIR}/${_leaf3_f})"
      fail=1
    fi
    _leaf3_friend="${FRIEND_DIR}/custom_nodes/${_leaf3_f}"
    if [ -e "$_leaf3_friend" ] || [ -L "$_leaf3_friend" ] || sudo -n test -e "$_leaf3_friend" -o -L "$_leaf3_friend" 2>/dev/null; then
      _record_chk "FAIL" "forbidden_remote_client_top_${_leaf3_f%.py}" "forbidden local-only module present in remote-client (${_leaf3_friend})"
      fail=1
    fi
  done
  local _sub_f
  for _sub_f in nodes_remote.py nodes_image.py nodes_upscale.py; do
    if [ "$H3_DIR" = "./tt_minimax_h3" ] || [ -f "${H3_DIR}/tt_minimax_h3/${_sub_f}" ] || [ -f "${COMFY_DIR}/custom_nodes/tt_minimax_h3/${_sub_f}" ]; then
      _cmp_pair "${H3_DIR}/tt_minimax_h3/${_sub_f}" "${COMFY_DIR}/custom_nodes/tt_minimax_h3/${_sub_f}" "h3_dir/tt_minimax_h3/${_sub_f}"
      _cmp_pair "${COMFY_DIR}/custom_nodes/tt_minimax_h3/${_sub_f}" "${FRIEND_DIR}/custom_nodes/tt_minimax_h3/${_sub_f}" "remote-client/tt_minimax_h3/${_sub_f}"
    fi
  done
  local _single_f _single_p _single_msg
  for _single_f in h3_safetensors_mmap.py h3_video_api_client.py h3_video_api_store.py h3_image_codec.py h3_image_http.py h3_3card_vae_fast.py h3_3card_ref_cond.py; do
    _single_p="${H3_DIR}/${_single_f}"
    if [ "$H3_DIR" = "./tt_minimax_h3" ] || [ -e "$_single_p" ] || [ -L "$_single_p" ]; then
      if _single_msg="$(python3 - "$_single_p" <<'PY'
import os, stat, sys
p = sys.argv[1]
fd = -1
try:
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
        print(f"non-regular or empty: {p}")
        sys.exit(1)
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
        fd = -1
        compile(fh.read(), p, "exec")
    print("regular & syntax-ok")
except Exception as exc:
    print(f"error ({exc})")
    sys.exit(1)
finally:
    if fd >= 0:
        try:
            os.close(fd)
        except OSError:
            pass
PY
)"; then
        _record_chk "OK" "${_single_f}" "$_single_msg"
      else
        _record_chk "FAIL" "${_single_f}" "${_single_msg:-missing or invalid (${_single_p})}"
        fail=1
      fi
    fi
  done
  if [ "$H3_DIR" = "./tt_minimax_h3" ] || [ -f "${H3_DIR}/h3_control_ui.py" ] || [ -f "${COMFY_DIR}/custom_nodes/tt_minimax_h3/h3_control_ui.py" ]; then
    _cmp_pair "${H3_DIR}/h3_control_ui.py" "${COMFY_DIR}/custom_nodes/tt_minimax_h3/h3_control_ui.py" "tt_minimax_h3/h3_control_ui.py"
    _cmp_pair "${COMFY_DIR}/custom_nodes/tt_minimax_h3/h3_control_ui.py" "${FRIEND_DIR}/custom_nodes/tt_minimax_h3/h3_control_ui.py" "remote-client/tt_minimax_h3/h3_control_ui.py"
  fi
  if [ -f "${COMFY_DIR}/custom_nodes/h3_control_ui.py" ]; then
    _record_chk "FAIL" "stale_custom_nodes_h3_control_ui" "stale top-level ${COMFY_DIR}/custom_nodes/h3_control_ui.py (canonical: tt_minimax_h3/h3_control_ui.py)"
    fail=1
  fi
  if [ "$H3_DIR" = "./tt_minimax_h3" ] || [ -f "${H3_DIR}/tt_minimax_h3/web/tt_h3_control.js" ] || [ -f "${COMFY_DIR}/custom_nodes/tt_minimax_h3/web/tt_h3_control.js" ]; then
    _cmp_pair "${H3_DIR}/tt_minimax_h3/web/tt_h3_control.js" "${COMFY_DIR}/custom_nodes/tt_minimax_h3/web/tt_h3_control.js" "h3_dir/tt_minimax_h3/web/tt_h3_control.js"
    _cmp_pair "${COMFY_DIR}/custom_nodes/tt_minimax_h3/web/tt_h3_control.js" "${FRIEND_DIR}/custom_nodes/tt_minimax_h3/web/tt_h3_control.js" "remote-client/tt_minimax_h3/web/tt_h3_control.js"
  fi
  if [ -f "${H3_DIR}/tt_minimax_h3/nodes.py" ]; then
    _cmp_pair "${H3_DIR}/tt_minimax_h3/nodes.py" "${COMFY_DIR}/custom_nodes/tt_minimax_h3/nodes.py" "h3_dir/tt_minimax_h3/nodes.py"
  fi
  if [ -f "${H3_DIR}/tt_minimax_h3/__init__.py" ]; then
    _cmp_pair "${H3_DIR}/tt_minimax_h3/__init__.py" "${COMFY_DIR}/custom_nodes/tt_minimax_h3/__init__.py" "h3_dir/tt_minimax_h3/__init__.py"
  fi
  if [ -f "${H3_DIR}/tt_minimax_h3/queue_gate.py" ]; then
    _cmp_pair "${H3_DIR}/tt_minimax_h3/queue_gate.py" "${COMFY_DIR}/custom_nodes/tt_minimax_h3/queue_gate.py" "h3_dir/tt_minimax_h3/queue_gate.py"
  fi
  if [ -f "${H3_DIR}/tt_minimax_h3/video_usdu.py" ]; then
    _cmp_pair "${H3_DIR}/tt_minimax_h3/video_usdu.py" "${COMFY_DIR}/custom_nodes/tt_minimax_h3/video_usdu.py" "h3_dir/tt_minimax_h3/video_usdu.py"
  fi
  _cmp_pair "${COMFY_DIR}/custom_nodes/tt_minimax_h3/nodes.py" "${FRIEND_DIR}/custom_nodes/tt_minimax_h3/nodes.py" "tt_minimax_h3/nodes.py"
  _cmp_pair "${COMFY_DIR}/custom_nodes/tt_minimax_h3/__init__.py" "${FRIEND_DIR}/custom_nodes/tt_minimax_h3/__init__.py" "tt_minimax_h3/__init__.py"
  if [ -f "${COMFY_DIR}/custom_nodes/tt_minimax_h3/queue_gate.py" ]; then
    _cmp_pair "${COMFY_DIR}/custom_nodes/tt_minimax_h3/queue_gate.py" "${FRIEND_DIR}/custom_nodes/tt_minimax_h3/queue_gate.py" "tt_minimax_h3/queue_gate.py"
  fi
  if [ -f "${COMFY_DIR}/custom_nodes/tt_flux3_ultra/nodes.py" ]; then
    _cmp_pair "${COMFY_DIR}/custom_nodes/tt_flux3_ultra/nodes.py" "${FRIEND_DIR}/custom_nodes/tt_flux3_ultra/nodes.py" "tt_flux3_ultra/nodes.py"
  fi
  if [ "$H3_DIR" = "./tt_minimax_h3" ] || [ -n "${H3_CKPT_BIN:-}" ]; then
    if [ -x "$CKPT_BIN" ]; then
      _record_chk "OK" "h3-ckpt" "present & executable (${CKPT_BIN})"
      if [ -f "${H3_DIR}/h3_switch_ckpt.sh" ]; then
        _cmp_pair "${H3_DIR}/h3_switch_ckpt.sh" "$CKPT_BIN" "h3_switch_ckpt.sh"
      fi
    else
      _record_chk "FAIL" "h3-ckpt" "missing or not executable (${CKPT_BIN})"
      fail=1
    fi
  fi
  if [ "$H3_DIR" = "./tt_minimax_h3" ] || [ -n "${H3_PRECISION_DROPIN_FILE:-}" ]; then
    local _dropin_msg
    if _dropin_msg="$(python3 - "$PRECISION_DROPIN_FILE" <<'PY'
import os, stat, sys
p = sys.argv[1]
want = {
    "H6_IMAGE_PROFILE": "pristine",
    "H7_IMG_VAE_HI_PREC": "1",
    "H7_VAE_BF16_ACT": "1",
    "H7_VAE_HIFI4": "1",
}
fd = -1
try:
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_size > 8192:
        print(f"non-regular or oversized drop-in {p}")
        sys.exit(1)
    with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as fh:
        fd = -1
        raw = fh.read(8192)
except OSError as exc:
    print(f"missing/unreadable drop-in {p}: {exc}")
    sys.exit(1)
finally:
    if fd >= 0:
        os.close(fd)
found = {}
for ln in raw.splitlines():
    s = ln.strip()
    if s.startswith("Environment="):
        kv = s[len("Environment="):].strip().strip('"').strip("'")
        if "=" in kv:
            k, v = kv.split("=", 1)
            found[k.strip()] = v.strip()
bad = [f"{k}={found.get(k)!r}(want {v!r})" for k, v in want.items() if found.get(k) != v]
if bad:
    print("precision mismatch: " + ", ".join(bad))
    sys.exit(1)
print("54 dB image VAE + pristine image DiT drop-in verified")
PY
    )"; then
      _record_chk "OK" "precision_dropin" "$_dropin_msg"
    else
      _record_chk "FAIL" "precision_dropin" "$_dropin_msg"
      fail=1
    fi
  fi

  if [ -d "${COMFY_DIR}/custom_nodes/tt_minimax_h3/example_workflows" ] && [ -d "${COMFY_DIR}/user/default/workflows" ] && { [ "$H3_DIR" = "./tt_minimax_h3" ] || [ "${H3_VERIFY_LOCAL_WORKFLOWS:-0}" = "1" ]; }; then
    for f in "${COMFY_DIR}/custom_nodes/tt_minimax_h3/example_workflows"/*.json; do
      [ -f "$f" ] || continue
      local bn_loc
      bn_loc="$(basename "$f")"
      _cmp_pair "$f" "${COMFY_DIR}/user/default/workflows/${bn_loc}" "comfy/user_workflows/${bn_loc}"
    done
  fi

  if [ "$H3_DIR" = "./tt_minimax_h3" ] || [ "${H3_VERIFY_SEEDVR2_SCRIPTS:-0}" = "1" ]; then
    local _sv2_msg
    if _sv2_msg="$(python3 - "$H3_DIR" <<'PY'
import os, stat, sys
h3_dir = sys.argv[1]
max_bytes = 2 * 1024 * 1024
required = (
    "h3_seedvr2_api.py",
    "h3_seedvr2_job.py",
    "h3_seedvr2_tp4.py",
    "h3_seedvr2_vae_fast.py",
    "h3_seedvr2_kernels.py",
    "h3_upscale.py",
    "h3_upscale_fusion.py",
    "h3_upscale_seedvr2_scripts.py",
    "h3_upscale_usdu.py",
    "h3_weight_cache.py",
    "h3_frame_gate.py",
    "h3_audio_gate.py",
)
bad = []
for fn in required:
    p = os.path.join(h3_dir, fn)
    fd = -1
    try:
        fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > max_bytes:
            bad.append(f"{fn}(non-regular-or-oversized)")
            continue
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            src = fh.read(max_bytes)
        compile(src, p, "exec")
    except FileNotFoundError:
        bad.append(f"{fn}(missing)")
    except OSError as exc:
        bad.append(f"{fn}(os:{exc.strerror or exc})")
    except Exception as exc:
        bad.append(f"{fn}(syntax:{exc})")
    finally:
        if fd >= 0:
            os.close(fd)
if bad:
    print("; ".join(bad))
    sys.exit(1)
print(f"{len(required)} SeedVR2/upscale/QC scripts verified (read-only O_NOFOLLOW syntax OK)")
PY
    )"; then
      _record_chk "OK" "seedvr2_scripts" "$_sv2_msg"
    else
      _record_chk "FAIL" "seedvr2_scripts" "$_sv2_msg"
      fail=1
    fi
  fi

  if [ "$H3_DIR" = "./tt_minimax_h3" ] || [ "${H3_VERIFY_LORA_SCRIPTS:-0}" = "1" ]; then
    local _lora_msg
    if _lora_msg="$(python3 - "$H3_DIR" <<'PY'
import os, stat, sys
h3_dir = sys.argv[1]
max_bytes = 2 * 1024 * 1024
required = (
    "h18_lora_merge.py",
    "h3_lora_data.py",
    "h3_lora_train.py",
    "h3_lora_turbo.py",
    "h3_lora_kernels.py",
    "h3_lora_emit.py",
    "h3_lora_ref.py",
)
bad = []
for fn in required:
    p = os.path.join(h3_dir, fn)
    fd = -1
    try:
        fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > max_bytes:
            bad.append(f"{fn}(non-regular-or-oversized)")
            continue
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            src = fh.read(max_bytes)
        compile(src, p, "exec")
    except FileNotFoundError:
        bad.append(f"{fn}(missing)")
    except OSError as exc:
        bad.append(f"{fn}(os:{exc.strerror or exc})")
    except Exception as exc:
        bad.append(f"{fn}(syntax:{exc})")
    finally:
        if fd >= 0:
            os.close(fd)
if bad:
    print("; ".join(bad))
    sys.exit(1)
print(f"{len(required)} LoRA scripts verified (read-only O_NOFOLLOW syntax OK)")
PY
    )"; then
      _record_chk "OK" "lora_scripts" "$_lora_msg"
    else
      _record_chk "FAIL" "lora_scripts" "$_lora_msg"
      fail=1
    fi
    local _ldir_msg
    if _ldir_msg="$(python3 - "$LORA_DIRS" <<'PY'
import os, sys
raw_dirs = [d.strip() for d in sys.argv[1].split(os.pathsep) if d.strip()]
bad = []
present = 0
for d in raw_dirs:
    if os.path.islink(d):
        bad.append(f"symlink:{d}")
    elif os.path.exists(d):
        if not os.path.isdir(d):
            bad.append(f"non-dir:{d}")
        else:
            present += 1
if bad:
    print("; ".join(bad))
    sys.exit(1)
print(f"{present}/{len(raw_dirs)} non-symlink LoRA dir(s) verified")
PY
    )"; then
      _record_chk "OK" "lora_dir" "$_ldir_msg"
    else
      _record_chk "FAIL" "lora_dir" "$_ldir_msg"
      fail=1
    fi
  fi

  if [ -d "${COMFY_DIR}/custom_nodes/tt_minimax_h3/remote_workflows" ]; then
    for f in "${COMFY_DIR}/custom_nodes/tt_minimax_h3/remote_workflows"/*.json; do
      [ -f "$f" ] || continue
      local bn
      bn="$(basename "$f")"
      _cmp_pair "$f" "${FRIEND_DIR}/custom_nodes/tt_minimax_h3/example_workflows/${bn}" "remote-client/example_workflows/${bn}"
      if [ -d "${FRIEND_DIR}/user/default/workflows" ] || sudo -n test -d "${FRIEND_DIR}/user/default/workflows" 2>/dev/null; then
        _cmp_pair "$f" "${FRIEND_DIR}/user/default/workflows/${bn}" "remote-client/user_workflows/${bn}"
      fi
    done
  fi

  local _friend_ex="${FRIEND_DIR}/custom_nodes/tt_minimax_h3/example_workflows"
  local _friend_user_wf="${FRIEND_DIR}/user/default/workflows"
  local _py_cmd=(python3)
  if [ ! -r "$_friend_ex" ] && sudo -n test -d "$_friend_ex" 2>/dev/null; then
    _py_cmd=(sudo -n python3)
  fi
  if [ -d "$_friend_ex" ] || sudo -n test -d "$_friend_ex" 2>/dev/null; then
    local _wf_msg
    if _wf_msg="$("${_py_cmd[@]}" - "$_friend_ex" "$_friend_user_wf" <<'PY'
import glob, json, os, sys
ex_dir, user_dir = sys.argv[1], sys.argv[2]
forbidden = {
    "TTMiniMaxH3StackLoader",
    "TTMiniMaxH3CinemaSampler",
    "TTMiniMaxH3DecodeAV",
    "TTMiniMaxH3SeedVR2BatchUpscale",
}
bad = []
checked_ex = 0
checked_user = 0
for label, scan_dir in (("example_workflows", ex_dir), ("user/default/workflows", user_dir)):
    if not os.path.isdir(scan_dir):
        continue
    for p in sorted(glob.glob(os.path.join(scan_dir, "*.json"))):
        if label == "example_workflows":
            checked_ex += 1
        else:
            checked_user += 1
        try:
            with open(p, encoding="utf-8") as wfh:
                d = json.loads(wfh.read())
        except Exception as exc:
            bad.append((f"{label}/{os.path.basename(p)}", f"invalid-json:{exc}"))
            continue
        found = sorted({n.get("type", "") for n in d.get("nodes", []) if n.get("type", "") in forbidden})
        if found:
            bad.append((f"{label}/{os.path.basename(p)}", ",".join(found)))
if checked_ex == 0:
    print(f"0 remote template(s) found in {ex_dir}")
    sys.exit(1)
if bad:
    print("; ".join(f"{name}({reason})" for name, reason in bad))
    sys.exit(1)
print(f"{checked_ex} example + {checked_user} user template(s), 0 direct-card nodes")
PY
    )"; then
      _record_chk "OK" "remote-client/workflows" "$_wf_msg"
    else
      _record_chk "FAIL" "remote-client/workflows" "$_wf_msg"
      fail=1
    fi
  else
    _record_chk "FAIL" "remote-client/workflows" "missing ${_friend_ex}"
    fail=1
  fi

  local _friend_mgr="${FRIEND_DIR}/user/__manager/config.ini"
  local _mgr_py=(python3)
  if [ ! -r "$_friend_mgr" ] && sudo -n test -f "$_friend_mgr" 2>/dev/null; then
    _mgr_py=(sudo -n python3)
  fi
  if [ -f "$_friend_mgr" ] || sudo -n test -f "$_friend_mgr" 2>/dev/null; then
    local _mgr_msg
    if _mgr_msg="$("${_mgr_py[@]}" - "$_friend_mgr" <<'PY'
import configparser, sys
cp = configparser.ConfigParser()
cp.read(sys.argv[1], encoding="utf-8")
sec = cp["default"] if "default" in cp else (cp[cp.sections()[0]] if cp.sections() else {})
nm = str(sec.get("network_mode", "")).strip().lower()
db = str(sec.get("db_mode", "")).strip().lower()
if nm != "offline" or db != "cache":
    print(f"expected network_mode=offline, db_mode=cache; got network_mode={nm!r}, db_mode={db!r}")
    sys.exit(1)
print("network_mode=offline, db_mode=cache")
PY
    )"; then
      _record_chk "OK" "remote-client/manager_config" "$_mgr_msg"
    else
      _record_chk "FAIL" "remote-client/manager_config" "$_mgr_msg"
      fail=1
    fi
  fi

  if [ -f "${H3_DIR}/h3_fast_media.abi3.so" ]; then
    if [ "${H3_VERIFY_FAST_MEDIA_IMPORT:-0}" = "1" ] || [ "$H3_DIR" = "./tt_minimax_h3" ]; then
      local _fm_py="python3"
      [ -x "$_fm_py" ] || _fm_py="python3"
      if "$_fm_py" -c 'import sys; sys.path.insert(0, sys.argv[1]); import h3_fast_media' "${H3_DIR}" 2>/dev/null; then
        _record_chk "OK" "h3_fast_media.abi3.so" "present & importable"
      else
        _record_chk "FAIL" "h3_fast_media.abi3.so" "failed import check in ${H3_DIR}"
        fail=1
      fi
    else
      _record_chk "OK" "h3_fast_media.abi3.so" "present"
    fi
  else
    _record_chk "FAIL" "h3_fast_media.abi3.so" "missing in ${H3_DIR}"
    fail=1
  fi

  local _anc_msg
  if _anc_msg="$(python3 - "${COMFY_DIR}/input" <<'PY'
import glob, os, struct, sys
in_dir = sys.argv[1]
patterns = ("bakeoff_*.png", "h3anchor_*.png", "c4_flux3_harbour_anchor.png", "c6_cand2_deck_clean_s12712.png", "rope_closeup_cand3_s303.png")
checked = 0
bad = []
for pat in patterns:
    for p in sorted(glob.glob(os.path.join(in_dir, pat))):
        with open(p, "rb") as fh:
            hdr = fh.read(24)
        if len(hdr) < 24 or hdr[:8] != b"\x89PNG\r\n\x1a\n" or hdr[12:16] != b"IHDR":
            bad.append((os.path.basename(p), "not-png"))
            continue
        w, h = struct.unpack(">II", hdr[16:24])
        checked += 1
        if (w, h) != (1280, 704):
            bad.append((os.path.basename(p), f"{w}x{h}"))
if checked == 0:
    print(f"0 canonical anchor PNGs found in {in_dir}")
    sys.exit(1)
if bad:
    print("; ".join(f"{name}={dim}" for name, dim in bad))
    sys.exit(1)
print(f"{checked} canonical PNGs verified 1280x704")
PY
  )"; then
    _record_chk "OK" "anchors" "$_anc_msg"
  else
    _record_chk "FAIL" "anchors" "$_anc_msg"
    fail=1
  fi

  if [ "$as_json" = "1" ]; then
    python3 - "$_v_log" "$fail" <<'PY'
import json, sys
rows = []
with open(sys.argv[1], encoding="utf-8") as fh:
    for ln in fh:
        ln = ln.rstrip("\n")
        if not ln:
            continue
        parts = ln.split("\t", 2)
        if len(parts) == 3:
            rows.append({"ok": parts[0] == "OK", "label": parts[1], "detail": parts[2]})
print(json.dumps({"ok": sys.argv[2] == "0", "checks": rows}, indent=2))
PY
  fi
  if [ "$fail" -ne 0 ]; then
    rm -f "$_v_log"
    trap - EXIT RETURN
    if [ "$as_json" != "1" ]; then
      echo "[h3-stack] verify-deploy FAILED" >&2
    fi
    exit 1
  fi
  rm -f "$_v_log"
  trap - EXIT RETURN
  if [ "$as_json" != "1" ]; then
    echo "[h3-stack] verify-deploy PASSED"
  fi
}

cmd_sync_remote_client() {
  local apply="0" as_json="0"
  shift || true
  for arg in "$@"; do
    case "$arg" in
      --apply) apply="1" ;;
      --json) as_json="1" ;;
      "") ;;
      *) echo "ERROR: unknown sync-remote-client flag '$arg' (want --apply|--json)" >&2; exit 2 ;;
    esac
  done
  if [ "$apply" = "1" ]; then
    acquire_stack_op_lock
  fi
  local src_pack="${COMFY_DIR}/custom_nodes/tt_minimax_h3"
  local dst_pack="${FRIEND_DIR}/custom_nodes/tt_minimax_h3"
  local dst_ex="${dst_pack}/example_workflows"
  local dst_user="${FRIEND_DIR}/user/default/workflows"
  local use_sudo="0"
  if { [ -e "$dst_pack" ] && [ ! -w "$dst_pack" ]; } || { [ ! -e "$dst_pack" ] && [ ! -w "$FRIEND_DIR" ]; }; then
    if sudo -n -u remote-client test -d "$FRIEND_DIR" 2>/dev/null; then
      use_sudo="1"
    fi
  fi
  local -a pairs=()
  local f bn
  for bn in h3_core_io.py h3_control_ui.py web/tt_h3_control.js queue_gate.py nodes_image.py nodes_remote.py nodes_upscale.py nodes.py __init__.py; do
    if [ -f "${src_pack}/${bn}" ]; then
      pairs+=("${src_pack}/${bn}|${dst_pack}/${bn}")
    fi
  done
  if [ -d "${src_pack}/remote_workflows" ]; then
    for f in "${src_pack}/remote_workflows"/*.json; do
      [ -f "$f" ] || continue
      bn="$(basename "$f")"
      pairs+=("${f}|${dst_ex}/${bn}")
      if [ -d "$dst_user" ] || { [ "$use_sudo" = "1" ] && sudo -n -u remote-client test -d "$dst_user" 2>/dev/null; }; then
        pairs+=("${f}|${dst_user}/${bn}")
      fi
    done
  fi
  if [ "${#pairs[@]}" -eq 0 ]; then
    echo "ERROR: no allow-listed tt_minimax_h3 files found under ${src_pack}" >&2
    exit 1
  fi
  local changed=0 synced=0 unchanged=0
  local _s_log
  _s_log="$(mktemp "${TMPDIR:-/tmp}/.h3_sync_friend_XXXXXX.tsv")"
  trap "rm -f $(printf '%q' "$_s_log")" EXIT RETURN
  local entry src dst st_tag
  for entry in "${pairs[@]}"; do
    src="${entry%%|*}"
    dst="${entry#*|}"
    if cmp -s "$src" "$dst" 2>/dev/null || { [ "$use_sudo" = "1" ] && sudo -n -u remote-client cmp -s - "$dst" < "$src" 2>/dev/null; }; then
      unchanged=$((unchanged + 1))
      printf 'UNCHANGED\t%s\t%s\n' "$src" "$dst" >> "$_s_log"
      continue
    fi
    changed=$((changed + 1))
    if [ "$apply" = "1" ]; then
      local rel_dst
      rel_dst="${dst#"${FRIEND_DIR}/"}"
      if [ "$rel_dst" = "$dst" ] || [ -z "$rel_dst" ]; then
        echo "ERROR: refusing unsafe sync destination outside FRIEND_DIR: $dst" >&2
        exit 1
      fi
      local -a writer_cmd=(python3)
      if [ "$use_sudo" = "1" ]; then
        writer_cmd=(sudo -n -u remote-client python3)
      fi
      # Never write as root inside FRIEND_DIR: walk O_DIRECTORY|O_NOFOLLOW as target user and atomically replace via dir_fd.
      local _sync_py
      _sync_py='
import os, secrets, stat, sys
root_dir, rel_path = sys.argv[1], sys.argv[2]
data = sys.stdin.buffer.read()
parts = [p for p in rel_path.split("/") if p and p != "."]
if not parts or any(p == ".." for p in parts):
    raise SystemExit(f"unsafe relative path: {rel_path!r}")
dir_parts, leaf = parts[:-1], parts[-1]
dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
cur_fd = os.open(root_dir, dir_flags)
try:
    for seg in dir_parts:
        try:
            os.mkdir(seg, 0o755, dir_fd=cur_fd)
        except FileExistsError:
            pass
        nxt_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
        os.close(cur_fd)
        cur_fd = nxt_fd
    try:
        st_dst = os.lstat(leaf, dir_fd=cur_fd)
        if not stat.S_ISREG(st_dst.st_mode):
            raise SystemExit(f"refusing to overwrite non-regular destination {rel_path!r}")
    except FileNotFoundError:
        pass
    tmp_name = f".sync_{os.getpid()}_{secrets.token_hex(6)}"
    tfd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644, dir_fd=cur_fd)
    try:
        mv = memoryview(data)
        off = 0
        while off < len(mv):
            n = os.write(tfd, mv[off:])
            if n <= 0:
                raise OSError("short write")
            off += n
        os.fchmod(tfd, 0o644)
        os.fsync(tfd)
    except BaseException:
        os.close(tfd)
        try:
            os.unlink(tmp_name, dir_fd=cur_fd)
        except OSError:
            pass
        raise
    os.close(tfd)
    try:
        os.replace(tmp_name, leaf, src_dir_fd=cur_fd, dst_dir_fd=cur_fd)
    except BaseException:
        try:
            os.unlink(tmp_name, dir_fd=cur_fd)
        except OSError:
            pass
        raise
finally:
    os.close(cur_fd)
'
      "${writer_cmd[@]}" -c "$_sync_py" "$FRIEND_DIR" "$rel_dst" < "$src"
      synced=$((synced + 1))
      st_tag="SYNCED"
    else
      st_tag="WOULD_SYNC"
    fi
    printf '%s\t%s\t%s\n' "$st_tag" "$src" "$dst" >> "$_s_log"
  done
  if [ "$as_json" = "1" ]; then
    python3 - "$_s_log" "$apply" "$changed" "$synced" "$unchanged" <<'PY'
import json, sys
items = []
with open(sys.argv[1], encoding="utf-8") as fh:
    for ln in fh:
        parts = ln.rstrip("\n").split("\t", 2)
        if len(parts) == 3:
            items.append({"status": parts[0], "src": parts[1], "dst": parts[2]})
print(json.dumps({
    "ok": True,
    "apply": sys.argv[2] == "1",
    "changed": int(sys.argv[3]),
    "synced": int(sys.argv[4]),
    "unchanged": int(sys.argv[5]),
    "items": items,
}, indent=2))
PY
  else
    while IFS=$'\t' read -r st_tag src dst; do
      [ "$st_tag" = "UNCHANGED" ] && continue
      echo "[${st_tag}] ${dst}"
    done < "$_s_log"
    echo "[h3-stack] sync-remote-client (apply=${apply}): changed=${changed}, synced=${synced}, unchanged=${unchanged}"
  fi
  rm -f "$_s_log"
  trap - EXIT RETURN
  if [ "$apply" = "1" ] && [ "$as_json" != "1" ]; then
    cmd_verify_deploy
  fi
}

cmd_clean_tmp() {
  local apply="0" as_json="0"
  shift || true
  for arg in "$@"; do
    case "$arg" in
      --apply) apply="1" ;;
      --json) as_json="1" ;;
      "") ;;
      *) echo "ERROR: unknown clean-tmp flag '$arg' (want --apply|--json)" >&2; exit 2 ;;
    esac
  done
  if [ "$apply" = "1" ]; then
    acquire_stack_op_lock
    check_comfy_idle
  fi
  python3 - "${COMFY_DIR}/input" "$SHM_DIR" "$apply" "$as_json" <<'PY'
import json, os, re, stat, sys, time
comfy_in = sys.argv[1]
shm_dir = sys.argv[2]
apply = sys.argv[3] == "1"
as_json = sys.argv[4] == "1"
now = time.time()
my_uid = os.getuid()
targets = [
    ("/tmp", re.compile(r"^(?:h3_stream_|_h3api_res_)[A-Za-z0-9._-]+\.mp4$"), 600.0),
    (comfy_in, re.compile(r"^_h3api_[A-Za-z0-9._-]+$"), 600.0),
    (shm_dir, re.compile(r"^h3_qwen3vl_resp_[A-Za-z0-9._-]+\.bin$"), 3600.0),
]
found = 0
removed = 0
bytes_matched = 0
bytes_reclaimed = 0
items = []
for base_dir, pat, min_age_s in targets:
    if not os.path.isdir(base_dir) or os.path.islink(base_dir):
        continue
    dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    dfd = -1
    try:
        dfd = os.open(base_dir, dflags)
        for name in sorted(os.listdir(dfd)):
            if not pat.match(name):
                continue
            try:
                st = os.lstat(name, dir_fd=dfd)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_uid != my_uid:
                continue
            age = now - float(st.st_mtime)
            if age < min_age_s:
                continue
            sz = int(st.st_size)
            found += 1
            bytes_matched += sz
            rec = {"path": f"{base_dir}/{name}", "age_s": round(age, 1), "bytes": sz, "removed": False}
            if apply:
                try:
                    os.unlink(name, dir_fd=dfd)
                    removed += 1
                    bytes_reclaimed += sz
                    rec["removed"] = True
                    if not as_json:
                        print(f"  [REMOVED] {base_dir}/{name} (age={age:.0f}s, {sz} B)")
                except OSError as exc:
                    rec["error"] = str(exc)
                    if not as_json:
                        print(f"  [ERR] {base_dir}/{name}: {exc}")
            elif not as_json:
                print(f"  [DRY-RUN] {base_dir}/{name} (age={age:.0f}s, {sz} B)")
            items.append(rec)
    finally:
        if dfd >= 0:
            os.close(dfd)
mode = "applied" if apply else "dry-run"
if as_json:
    print(json.dumps({
        "mode": mode,
        "matched": found,
        "removed": removed,
        "bytes_matched": bytes_matched,
        "bytes_reclaimed": bytes_reclaimed,
        "items": items,
    }, indent=2, sort_keys=True))
else:
    print(f"[h3-stack] clean-tmp ({mode}): matched={found}, removed={removed}, bytes_reclaimed={bytes_reclaimed} B")
PY
}

cmd_maintain() {
  local apply="0" idle_only="0" as_json="0" force="0"
  shift || true
  for arg in "$@"; do
    case "$arg" in
      --apply) apply="1" ;;
      --idle-only) idle_only="1" ;;
      --json) as_json="1" ;;
      --force) force="1" ;;
      "") ;;
      *) echo "ERROR: unknown maintain flag '$arg' (want --apply|--idle-only|--json|--force)" >&2; exit 2 ;;
    esac
  done
  if [ "$force" = "1" ]; then
    FLAG="--force"
  else
    FLAG=""
  fi
  if [ "$apply" = "1" ]; then
    if [ "$idle_only" = "1" ]; then
      mkdir -p "$(dirname "$STACK_OP_FLOCK")" 2>/dev/null || true
      if [ -L "$STACK_OP_FLOCK" ]; then
        echo "ERROR: refusing symlink lock file: $STACK_OP_FLOCK" >&2
        exit 4
      fi
      if [ "$OP_LOCK_HELD" != "1" ]; then
        exec 9>>"$STACK_OP_FLOCK"
        if ! flock -n 9; then
          if [ "$as_json" = "1" ]; then
            echo '{"ok": true, "mode": "applied", "skipped": "lock_held"}'
          else
            echo "[h3-stack] maintain skipped: another operation holds $STACK_OP_FLOCK"
          fi
          return 0
        fi
        OP_LOCK_HELD="1"
      fi
      if ! ( check_stack_lock ) >/dev/null 2>&1 || ! ( check_comfy_idle ) >/dev/null 2>&1; then
        if [ "$as_json" = "1" ]; then
          echo '{"ok": true, "mode": "applied", "skipped": "busy_or_locked"}'
        else
          echo "[h3-stack] maintain skipped: stack locked or cards busy"
        fi
        return 0
      fi
    else
      acquire_stack_op_lock
      check_stack_lock
      check_comfy_idle
    fi
  fi

  local tmp_out="" tmp_rc=0 cache_out="" cache_rc=0 vd_out="" vd_rc=0
  if [ "$apply" = "1" ]; then
    tmp_out="$(cmd_clean_tmp clean-tmp --apply --json)" || tmp_rc=$?
    if [ "$idle_only" = "1" ] && [ "$tmp_rc" -eq 3 ]; then
      if [ "$as_json" = "1" ]; then
        echo '{"ok": true, "mode": "applied", "skipped": "busy_or_locked"}'
      else
        echo "[h3-stack] maintain skipped mid-run: cards became busy"
      fi
      return 0
    fi
    cache_out="$(cmd_cache cache --prune-stale --prune-metal-cache --json)" || cache_rc=$?
    if [ "$idle_only" = "1" ] && [ "$cache_rc" -eq 3 ]; then
      if [ "$as_json" = "1" ]; then
        echo '{"ok": true, "mode": "applied", "skipped": "busy_or_locked"}'
      else
        echo "[h3-stack] maintain skipped mid-run: cards became busy"
      fi
      return 0
    fi
  else
    tmp_out="$(cmd_clean_tmp clean-tmp --json)" || tmp_rc=$?
    cache_out="$(cmd_cache cache --json)" || cache_rc=$?
  fi
  vd_out="$(cmd_verify_deploy verify-deploy --json)" || vd_rc=$?

  python3 - "$apply" "$as_json" "$tmp_rc" "$tmp_out" "$cache_rc" "$cache_out" "$vd_rc" "$vd_out" <<'PY'
import json, sys
apply = sys.argv[1] == "1"
as_json = sys.argv[2] == "1"
tmp_rc, tmp_raw = int(sys.argv[3]), sys.argv[4]
cache_rc, cache_raw = int(sys.argv[5]), sys.argv[6]
vd_rc, vd_raw = int(sys.argv[7]), sys.argv[8]

def _parse_json(raw, rc):
    try:
        return json.loads(raw)
    except Exception:
        return {"ok": rc == 0, "rc": rc, "raw": raw.strip()[:512]}

clean_tmp = _parse_json(tmp_raw, tmp_rc)
cache_rep = _parse_json(cache_raw, cache_rc)
vd_rep = _parse_json(vd_raw, vd_rc)
ok = (tmp_rc == 0) and (cache_rc == 0) and (vd_rc == 0) and bool(vd_rep.get("ok", vd_rc == 0))
out = {
    "ok": ok,
    "mode": "applied" if apply else "dry-run",
    "clean_tmp": clean_tmp,
    "cache": cache_rep,
    "verify_deploy": vd_rep,
    "rcs": {"clean_tmp": tmp_rc, "cache": cache_rc, "verify_deploy": vd_rc},
}
if as_json:
    print(json.dumps(out, indent=2, sort_keys=True))
else:
    mc = cache_rep.get("tt_metal_cache") if isinstance(cache_rep, dict) else {}
    print(
        f"[h3-stack] maintain ({out['mode']}): ok={ok} "
        f"clean_tmp(removed={clean_tmp.get('removed', 0)}) "
        f"metal_cache(pruned={mc.get('pruned_entries', 0)}, reclaimed={mc.get('reclaimed_bytes', 0)} B) "
        f"verify_deploy(ok={vd_rep.get('ok')})"
    )
sys.exit(0 if ok else 1)
PY
}

reset_cards_safely() {
  local use_dmc="${1:-0}"
  acquire_stack_op_lock
  if [ ! -x "$TT_RESET_BIN" ]; then
    echo "ERROR: reset helper not executable: $TT_RESET_BIN" >&2
    exit 1
  fi
  check_stack_lock
  check_comfy_idle
  if [ "${2:-0}" = "1" ]; then
    record_auto_reset_ts
  fi

  local prev_stack=""
  local st_img st_flux
  st_img="$(systemctl --user is-active "$UNIT_H3IMG" 2>/dev/null || true)"
  st_flux="$(systemctl --user is-active "$UNIT_FLUX3" 2>/dev/null || true)"
  if [ "$st_img" = "active" ] || [ "$st_img" = "activating" ] || [ "$st_img" = "reloading" ]; then
    prev_stack="h3image"
  elif [ "$st_flux" = "active" ] || [ "$st_flux" = "activating" ] || [ "$st_flux" = "reloading" ]; then
    prev_stack="flux3"
  else
    prev_stack="$(read_last_stack)"
  fi
  if [ -n "$prev_stack" ]; then
    save_last_stack "$prev_stack"
  fi
  stop_unit_unconditional "$UNIT_H3IMG"
  stop_unit_unconditional "$UNIT_FLUX3"
  wait_refcnt_zero

  if [ "$use_dmc" = "1" ]; then
    echo "[h3-stack] Running synchronized ASIC+DMC card reset (--dmc --arc-settle 20 --restore-fan 80)..."
    "$TT_RESET_BIN" --dmc --arc-settle 20 --restore-fan 80
  else
    echo "[h3-stack] Running synchronized ASIC card reset (--arc-settle 15 --restore-fan 80)..."
    "$TT_RESET_BIN" --arc-settle 15 --restore-fan 80
  fi
  write_aer_baseline

  if [ "$prev_stack" = "h3image" ]; then
    switch_to "$UNIT_H3IMG" "$UNIT_FLUX3" "h3image (Video + MiniMax-H3-Image)" "minimax-h3-image-4p150" "1"
  elif [ "$prev_stack" = "flux3" ]; then
    switch_to "$UNIT_FLUX3" "$UNIT_H3IMG" "flux3 (Video + FLUX 3)" "h3-flux3-tp4-coresident" "1"
  fi
}

check_auto_reset_cooldown() {
  if [ "$FLAG" = "--force" ] || [ "${AUTO_RESET_COOLDOWN_S}" = "0" ]; then
    return 0
  fi
  python3 - "$AUTO_RESET_STATE_FILE" "$AUTO_RESET_COOLDOWN_S" <<'PY'
import math, os, stat, sys, time
path, cd_s = sys.argv[1], max(0.0, float(sys.argv[2]))
if cd_s <= 0.0:
    sys.exit(0)
flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
try:
    fd = os.open(path, flags)
except FileNotFoundError:
    sys.exit(0)
except OSError as exc:
    print(f"[h3-stack] AUTO-RESET COOLDOWN state unreadable ({exc}); refusing auto-reset.", file=sys.stderr)
    sys.exit(3)
try:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        print(f"[h3-stack] AUTO-RESET COOLDOWN state non-regular ({path}); refusing auto-reset.", file=sys.stderr)
        sys.exit(3)
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
        raw = fh.read(64).strip()
    if not raw:
        print(f"[h3-stack] AUTO-RESET COOLDOWN state empty/corrupt ({path}); refusing auto-reset.", file=sys.stderr)
        sys.exit(3)
    last_ts = float(raw)
    if not math.isfinite(last_ts) or last_ts <= 0.0:
        print(f"[h3-stack] AUTO-RESET COOLDOWN state invalid timestamp ({raw!r}); refusing auto-reset.", file=sys.stderr)
        sys.exit(3)
    rem = cd_s - (time.time() - last_ts)
    if rem > 0.0:
        print(f"[h3-stack] AUTO-RESET COOLDOWN ACTIVE ({rem:.0f}s remaining; pass --force to override).", file=sys.stderr)
        sys.exit(3)
except SystemExit:
    raise
except Exception as exc:
    print(f"[h3-stack] AUTO-RESET COOLDOWN state corrupt ({exc}); refusing auto-reset.", file=sys.stderr)
    sys.exit(3)
PY
}

record_auto_reset_ts() {
  python3 - "$AUTO_RESET_STATE_FILE" <<'PY'
import os, stat, sys, tempfile, time
path = sys.argv[1]
parent = os.path.dirname(os.path.abspath(path))
if os.path.islink(parent) or not os.path.isdir(parent):
    sys.exit(0)
try:
    lst = os.lstat(path)
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        sys.exit(0)
except FileNotFoundError:
    pass
data = f"{int(time.time())}\n".encode("utf-8")
fd, tmp = tempfile.mkstemp(prefix=".h3_autoreset_", dir=parent)
try:
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
except Exception:
    try:
        os.unlink(tmp)
    except OSError:
        pass
    raise
PY
}

cmd_check_cards() {
  local auto_reset="0" as_json="0"
  shift || true
  for arg in "$@"; do
    case "$arg" in
      --auto-reset) auto_reset="1" ;;
      --force) FLAG="--force" ;;
      --json) as_json="1" ;;
      "") ;;
      *) echo "ERROR: unknown check-cards flag '$arg' (want --auto-reset|--force|--json)" >&2; exit 2 ;;
    esac
  done

  if [ "$auto_reset" = "1" ]; then
    acquire_stack_op_lock
  fi

  local rc=0
  local out_json=""
  out_json="$(python3 - "$H3_DIR" "$SYSFS_TT_DIR" "$HEARTBEAT_SAMPLE_S" "$EDAC_GLOB" "$EXPECTED_CARDS" "$EDAC_SYSFS_DIR" "$AER_BASELINE_FILE" "$EDAC_CE_STATE_FILE" <<'PY'
import glob, json, os, stat, sys, tempfile, time
sys.path.insert(0, sys.argv[1])
import h3_weight_cache as wc

sysfs_dir = sys.argv[2]
sample_s = float(sys.argv[3])
edac_glob = sys.argv[4]
expected = int(sys.argv[5])
edac_dir = sys.argv[6]
base_path = sys.argv[7]
ce_state_path = sys.argv[8]

t0 = wc.collect_passive_pcie_telemetry(sysfs_dir)
if sample_s > 0.0 and t0["pcie_links"]:
    time.sleep(sample_s)
    t1 = wc.collect_passive_pcie_telemetry(sysfs_dir)
    prev = t0
else:
    t1 = t0
    prev = None

edac_ue = 0
for p in glob.glob(edac_glob):
    try:
        with open(p, encoding="utf-8") as efh:
            edac_ue += int(efh.read().strip())
    except (OSError, ValueError):
        pass
edac_info = wc.collect_edac_counts(edac_dir) if os.path.isdir(edac_dir) else {"ce_total": 0, "ue_total": edac_ue}
aer_baseline = None
try:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(base_path, flags)
    try:
        st = os.fstat(fd)
        if stat.S_ISREG(st.st_mode) and st.st_size <= 65536:
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                cand = json.load(fh)
            if isinstance(cand, dict):
                aer_baseline = cand
    finally:
        if fd >= 0:
            os.close(fd)
except Exception:
    aer_baseline = None

ce_total = int(edac_info.get("ce_total", 0) or 0)
base_ce = int(aer_baseline.get("edac_ce_total", ce_total) or 0) if isinstance(aer_baseline, dict) else ce_total
ce_delta = max(0, ce_total - base_ce) if ce_total >= base_ce else ce_total

# Track EDAC CE delta rate across check-cards runs
now_s = time.time()
ce_rate_per_hour = 0.0
try:
    sfd = os.open(ce_state_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        sst = os.fstat(sfd)
        if stat.S_ISREG(sst.st_mode) and sst.st_size <= 4096:
            with os.fdopen(sfd, "r", encoding="utf-8") as sfh:
                sfd = -1
                prev_st = json.load(sfh)
            if isinstance(prev_st, dict):
                dt_s = max(1.0, now_s - float(prev_st.get("ts", now_s)))
                prev_ce = int(prev_st.get("ce_total", ce_total))
                if ce_total > prev_ce:
                    ce_rate_per_hour = round((ce_total - prev_ce) * 3600.0 / dt_s, 2)
    finally:
        if sfd >= 0:
            os.close(sfd)
except Exception:
    pass
try:
    st_parent = os.path.dirname(os.path.abspath(ce_state_path))
    if os.path.isdir(st_parent) and not os.path.islink(st_parent):
        tfd, tmp_p = tempfile.mkstemp(prefix=".h3_edac_ce_", dir=st_parent)
        try:
            with os.fdopen(tfd, "w", encoding="utf-8") as tfh:
                json.dump({"ts": now_s, "ce_total": ce_total}, tfh)
                tfh.flush()
            os.chmod(tmp_p, 0o600)
            os.replace(tmp_p, ce_state_path)
        except Exception:
            try:
                os.unlink(tmp_p)
            except OSError:
                pass
except Exception:
    pass

verdict = wc.evaluate_passive_card_faults(
    t1,
    prev_telemetry=prev,
    edac_ue=edac_ue,
    edac_ce_delta=ce_delta,
    aer_baseline=aer_baseline,
    expected_cards=expected,
)
if ce_rate_per_hour >= 100.0:
    warns = list(verdict.get("warnings") or [])
    warns.append(f"edac_ce_rate_high:{ce_rate_per_hour}/hr")
    verdict["warnings"] = warns
print(json.dumps({
    "telemetry": t1,
    "edac_ue": edac_ue,
    "edac_ce": ce_total,
    "edac_ce_rate_per_hour": ce_rate_per_hour,
    "verdict": verdict,
}))
PY
)"
  if [ "$as_json" = "1" ]; then
    echo "$out_json"
    python3 -c 'import json,sys; sys.exit(0 if json.loads(sys.argv[1])["verdict"]["ok"] else 3)' "$out_json" || rc=$?
  else
    python3 - "$out_json" <<'PY' || rc=$?
import json, sys
obj = json.loads(sys.argv[1])
tel = obj["telemetry"]
v = obj["verdict"]
for lk in tel["pcie_links"]:
    rpm = tel["fan_rpms"].get(str(lk["dev_id"]))
    rpm_s = f"{rpm} RPM" if rpm is not None else "n/a"
    temp_s = f"{lk['temp_c']}C" if lk.get("temp_c") is not None else "n/a"
    print(
        f"  card {lk['dev_id']} ({lk.get('card_type') or 'n/a'}): temp={temp_s} fan={rpm_s} "
        f"link={lk['current_link_speed']} x{lk['current_link_width']} "
        f"therm_trip={lk.get('therm_trip_count')} hb={lk.get('heartbeat')} "
        f"aer_nf={lk['aer_nonfatal']} aer_f={lk.get('aer_fatal', 0)}"
    )
if v.get("warnings"):
    print(f"CARD HEALTH WARNINGS: {', '.join(v['warnings'])}")
if v["ok"]:
    print(
        f"CARD HEALTH: OK ({v['card_count']} card(s), edac_ue={obj['edac_ue']}, "
        f"edac_ce={obj.get('edac_ce', 0)}, ce_rate={obj.get('edac_ce_rate_per_hour', 0.0)}/hr)"
    )
    sys.exit(0)
mode_hint = "--dmc" if v["needs_dmc_reset"] else ""
print(f"CARD HEALTH: FAULT ({', '.join(v['faults'])}) | needs_reset={v['needs_reset']} needs_dmc_reset={v['needs_dmc_reset']}")
if v["needs_reset"]:
    print(f"  Suggested recovery: ./scripts/h3-stack reset-cards {mode_hint}".rstrip())
sys.exit(3)
PY
  fi
  if [ "$rc" -eq 0 ]; then
    return 0
  fi
  if [ "$auto_reset" = "1" ]; then
    acquire_stack_op_lock
    local needs_reset needs_dmc
    needs_reset="$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1])["verdict"]["needs_reset"] else "0")' "$out_json")"
    needs_dmc="$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1])["verdict"]["needs_dmc_reset"] else "0")' "$out_json")"
    if [ "$needs_reset" = "1" ]; then
      check_auto_reset_cooldown
      if [ "$as_json" = "1" ]; then
        reset_cards_safely "$needs_dmc" "1" >&2
      else
        reset_cards_safely "$needs_dmc" "1"
      fi
      return 0
    fi
  fi
  exit "$rc"
}

cmd_reset_cards() {
  local use_dmc="0"
  shift || true
  for arg in "$@"; do
    case "$arg" in
      --dmc) use_dmc="1" ;;
      --force) FLAG="--force" ;;
      "") ;;
      *) echo "ERROR: unknown reset-cards flag '$arg' (want --dmc|--force)" >&2; exit 2 ;;
    esac
  done
  reset_cards_safely "$use_dmc"
}

case "$CMD" in
  status)
    show_status "$@"
    ;;
  check-cards)
    cmd_check_cards "$@"
    ;;
  reset-cards)
    cmd_reset_cards "$@"
    ;;
  flux3)
    shift || true
    for arg in "$@"; do
      case "$arg" in
        --force) FLAG="--force" ;;
        "") ;;
        *) echo "ERROR: unknown flux3 flag '$arg' (want --force)" >&2; exit 2 ;;
      esac
    done
    switch_to "$UNIT_FLUX3" "$UNIT_H3IMG" "flux3 (Video + FLUX 3)" "h3-flux3-tp4-coresident"
    ;;
  h3image)
    shift || true
    for arg in "$@"; do
      case "$arg" in
        --force) FLAG="--force" ;;
        "") ;;
        *) echo "ERROR: unknown h3image flag '$arg' (want --force)" >&2; exit 2 ;;
      esac
    done
    switch_to "$UNIT_H3IMG" "$UNIT_FLUX3" "h3image (Video + MiniMax-H3-Image)" "minimax-h3-image-4p150"
    ;;
  lock)
    cmd_lock "$@"
    ;;
  unlock)
    shift || true
    if [ "$#" -gt 0 ]; then
      echo "ERROR: unlock takes no arguments (got '$*')" >&2
      exit 2
    fi
    cmd_unlock
    ;;
  cache)
    cmd_cache "$@"
    ;;
  verify-deploy)
    cmd_verify_deploy "$@"
    ;;
  sync-remote-client)
    cmd_sync_remote_client "$@"
    ;;
  clean-tmp)
    cmd_clean_tmp "$@"
    ;;
  maintain)
    cmd_maintain "$@"
    ;;
  -h|--help)
    echo "Usage: $(basename "$0") {flux3|h3image|lock [reason]|unlock|status|check-cards|reset-cards|cache|maintain|verify-deploy|sync-remote-client|clean-tmp} [--force|--deep|--json|--auto-reset|--dmc|--prune-stale|--prune-dormant|--prune-metal-cache|--apply|--idle-only]"
    ;;
  *)
    echo "ERROR: unknown command '$CMD' (want flux3|h3image|lock|unlock|status|check-cards|reset-cards|cache|maintain|verify-deploy|sync-remote-client|clean-tmp)" >&2
    exit 2
    ;;
esac
