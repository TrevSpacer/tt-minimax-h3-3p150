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
#   - cache         : inspect h3_tt_weights/ + h3_ref_nvme/ sizes (pass --prune-stale to remove stale flatbuffer dirs)
#   - verify-deploy : deterministically check byte parity across local & remote ComfyUI nodes/templates + anchor dimensions
#   - clean-tmp     : inspect expired /tmp/h3_stream_*.mp4 & _h3api_* temp orphans (dry-run by default; pass --apply when idle)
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
FRIEND_DIR="${H3_COMFYFRIEND_DIR:-./comfy_remote}"
READY="${H3_READY_FILE:-${H3_DIR}/h6.ready}"
SOCK="${H3_SOCK_FILE:-${H3_DIR}/h6.sock}"
LOCK_FILE="${H3_STACK_LOCK_FILE:-${H3_DIR}/h3_stack.lock}"
STACK_OP_FLOCK="${H3_STACK_OP_FLOCK:-${H3_DIR}/.h3_stack_op.flock}"
LAST_STACK_FILE="${H3_LAST_STACK_FILE:-${H3_DIR}/.h3_last_stack}"
AER_BASELINE_FILE="${H3_AER_BASELINE_FILE:-${H3_DIR}/.h3_aer_baseline.json}"
VIDEO_METRICS_URL="${H3_VIDEO_METRICS_URL:-http://127.0.0.1:8197/metrics}"
QWEN_HEALTH_URL="${H3_QWEN_HEALTH_URL:-http://127.0.0.1:8198/health}"
IMAGE_HEALTH_URL="${H3_IMAGE_HEALTH_URL:-http://127.0.0.1:8199/health}"
IMAGE_METRICS_URL="${H3_IMAGE_METRICS_URL:-http://127.0.0.1:8199/metrics}"
EDAC_CE_STATE_FILE="${H3_EDAC_CE_STATE_FILE:-${H3_DIR}/.h3_edac_ce_state.json}"
METAL_CACHE_DIR="${H3_METAL_CACHE_DIR:-${HOME}/.cache/tt-metal-cache}"
UV_CACHE_DIR="${H3_UV_CACHE_DIR:-${HOME}/.cache/uv}"
METAL_CACHE_MAX_AGE_DAYS="${H3_METAL_CACHE_MAX_AGE_DAYS:-3}"
METAL_CACHE_MAX_GIB="${H3_METAL_CACHE_MAX_GIB:-20}"
CKPT_BIN="${H3_CKPT_BIN:-h3-ckpt}"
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
  exec 9>"$STACK_OP_FLOCK"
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
    "$EDAC_SYSFS_DIR" "$AER_BASELINE_FILE" "$EDAC_CE_STATE_FILE" "$SOCK" <<'PY'
import glob, json, os, socket, stat, struct, sys, time, urllib.request
(
    s_flux, s_img, refcnt, lock_file, ready_file,
    qwen_url, img_health_url, vid_metrics_url, img_metrics_url,
    deep_s, h3_dir, sysfs_dir, sample_s_str, edac_glob, exp_cards_str,
    edac_dir, base_path, ce_state_path, sock_path,
) = sys.argv[1:20]
deep = deep_s == "1"

def _get_json(url, timeout=2.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None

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

out = {
    "services": {"flux3": s_flux, "h3image": s_img},
    "lock": lock_state,
    "refcnt": refcnt,
    "ready_file": ready_file,
    "ready": ready_obj,
    "qwen_health": _get_json(qwen_url),
    "image_health": _get_json(img_health_url),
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
                edac_ue += int(open(p, encoding="utf-8").read().strip())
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
            tag = "DEGRADED" if c["degraded"] else ("TRIP" if c.get("therm_trip_count", 0) > 0 else "OK")
            print(
                f"  card {c['dev_id']} [{tag}] type={c.get('card_type') or 'n/a'} temp={temp_s} "
                f"link={c['current_link_speed']} x{c['current_link_width']} (max={c['max_link_speed']}) "
                f"aer_cor={c['aer_cor']} aer_nf={c['aer_nonfatal']} aer_f={c.get('aer_fatal', 0)} "
                f"therm_trip={c.get('therm_trip_count', 0)} hb={c.get('heartbeat')} fan={rpm_s}"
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
  python3 - "$comfy_url" "$IMAGE_HEALTH_URL" "$IMAGE_METRICS_URL" "$VIDEO_METRICS_URL" <<'PY'
import json, sys, urllib.error, urllib.request
comfy_url, img_health, img_metrics, vid_metrics = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], sys.argv[4]

def _is_refused(exc):
    cur = exc
    seen = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ConnectionRefusedError):
            return True
        if isinstance(cur, urllib.error.URLError) and isinstance(cur.reason, ConnectionRefusedError):
            return True
        cur = getattr(cur, "reason", None) or cur.__cause__ or cur.__context__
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
  local prune="0" prune_metal="0" as_json="0"
  shift || true
  for arg in "$@"; do
    case "$arg" in
      --prune-stale) prune="1" ;;
      --prune-metal-cache) prune_metal="1" ;;
      --force) FLAG="--force" ;;
      --json) as_json="1" ;;
      "") ;;
      *) echo "ERROR: unknown cache flag '$arg' (want --prune-stale|--prune-metal-cache|--force|--json)" >&2; exit 2 ;;
    esac
  done
  if [ "$prune" = "1" ] || [ "$prune_metal" = "1" ]; then
    acquire_stack_op_lock
    check_comfy_idle
  fi
  python3 - "$H3_DIR" "$prune" "$prune_metal" "$as_json" "$METAL_CACHE_DIR" "$UV_CACHE_DIR" "${COMFY_DIR}/input" "$METAL_CACHE_MAX_AGE_DAYS" "$METAL_CACHE_MAX_GIB" <<'PY'
import fnmatch, json, math, os, shutil, stat, sys, time
sys.path.insert(0, sys.argv[1])
import h3_weight_cache as wc
prune = sys.argv[2] == "1"
prune_metal = sys.argv[3] == "1"
as_json = sys.argv[4] == "1"
metal_dir, uv_dir, comfy_in = sys.argv[5], sys.argv[6], sys.argv[7]
try:
    max_age_days = float(sys.argv[8])
    max_gib = float(sys.argv[9])
except ValueError as exc:
    print(f"ERROR: invalid metal cache limit: {exc}", file=sys.stderr)
    sys.exit(2)
if not math.isfinite(max_age_days) or max_age_days < 0.0:
    print(f"ERROR: H3_METAL_CACHE_MAX_AGE_DAYS must be finite >= 0, got {sys.argv[8]!r}", file=sys.stderr)
    sys.exit(2)
if not math.isfinite(max_gib) or max_gib < 0.0:
    print(f"ERROR: H3_METAL_CACHE_MAX_GIB must be finite >= 0, got {sys.argv[9]!r}", file=sys.stderr)
    sys.exit(2)
rep = wc.inspect_and_prune_weight_caches(prune_stale=prune)

def _tree_bytes_and_mtime(root):
    total = 0
    count = 0
    newest = 0.0
    if not os.path.isdir(root) or os.path.islink(root):
        return 0, 0, 0.0
    try:
        newest = float(os.lstat(root).st_mtime)
    except OSError:
        newest = 0.0
    for dp, _dn, fns in os.walk(root, followlinks=False):
        for fn in fns:
            fp = os.path.join(dp, fn)
            try:
                st = os.lstat(fp)
                if stat.S_ISREG(st.st_mode):
                    total += int(st.st_size)
                    count += 1
                    mt = float(st.st_mtime)
                    if mt > newest:
                        newest = mt
            except OSError:
                pass
    return total, count, newest

def _tree_bytes(root):
    total, count, _newest = _tree_bytes_and_mtime(root)
    return total, count

metal_pruned_dirs = 0
metal_reclaimed_bytes = 0
if prune_metal and os.path.isdir(metal_dir) and not os.path.islink(metal_dir):
    now_s = time.time()
    cutoff = now_s - max_age_days * 86400.0
    protect_cutoff = now_s - 3600.0
    my_uid = os.getuid()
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
                    candidates.append((float(cst.st_mtime), int(cst.st_size), cp, False, cur_dir))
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

    for top in sorted(os.listdir(metal_dir)):
        top_p = os.path.join(metal_dir, top)
        try:
            tst = os.lstat(top_p)
        except OSError:
            continue
        if not stat.S_ISDIR(tst.st_mode) or tst.st_uid != my_uid:
            continue
        _collect_cands(top_p, 0)

    def _delete_cand(entry):
        _mt, sz, path_c, is_dir, parent_c = entry
        try:
            if is_dir:
                shutil.rmtree(path_c)
            else:
                os.unlink(path_c)
            if parent_c != metal_dir and os.path.dirname(parent_c) != metal_dir:
                try:
                    if not os.listdir(parent_c):
                        os.rmdir(parent_c)
                except OSError:
                    pass
            return sz
        except OSError:
            return None

    remaining = []
    for cand in candidates:
        if cand[0] < cutoff and cand[0] < protect_cutoff:
            reclaimed = _delete_cand(cand)
            if reclaimed is not None:
                metal_pruned_dirs += 1
                metal_reclaimed_bytes += reclaimed
            else:
                remaining.append(cand)
        else:
            remaining.append(cand)

    if max_gib > 0.0:
        budget_b = int(max_gib * (1024 ** 3))
        rem_bytes = sum(c[1] for c in remaining)
        if rem_bytes > budget_b:
            for cand in sorted(remaining, key=lambda c: c[0]):
                if rem_bytes <= budget_b:
                    break
                if cand[0] >= protect_cutoff:
                    continue
                reclaimed = _delete_cand(cand)
                if reclaimed is not None:
                    metal_pruned_dirs += 1
                    metal_reclaimed_bytes += reclaimed
                    rem_bytes -= reclaimed

metal_bytes, metal_files = _tree_bytes(metal_dir)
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

rep["tt_metal_cache"] = {
    "root": metal_dir, "bytes": metal_bytes, "files": metal_files,
    "pruned_entries": metal_pruned_dirs, "reclaimed_bytes": metal_reclaimed_bytes,
}
rep["uv_cache"] = {"root": uv_dir, "bytes": uv_bytes, "files": uv_files}
rep["comfy_input_non_anchors"] = {"root": comfy_in, "bytes": non_anchor_bytes, "files": non_anchor_count}

if as_json:
    print(json.dumps(rep, indent=2, sort_keys=True))
    sys.exit(0)

gib = 1024 ** 3
mib = 1024 ** 2
print(f"Weight cache ({rep['weight_root']}): {rep['weight_bytes'] / gib:.2f} GiB across {len(rep['active_weight_dirs'])} active + {len(rep['stale_weight_dirs'])} stale dir(s)")
for d in rep["active_weight_dirs"]:
    print(f"  [ACTIVE] {d['name']} ({d['bytes'] / gib:.2f} GiB) -> {d['source_real']}")
for d in rep["stale_weight_dirs"]:
    tag = "PRUNED" if d["name"] in rep["pruned_weight_dirs"] else "STALE(dry-run)"
    print(f"  [{tag}] {d['name']} ({d['bytes'] / gib:.2f} GiB, {d['reason']}) -> {d['source_real']}")
rn = rep["ref_nvme"]
print(f"Ref NVMe cache ({rn['root']}): {rn['bytes'] / mib:.1f} MiB across {rn['entries']} entry(s)")
for ns, info in sorted(rn["by_namespace"].items()):
    print(f"  [{ns}] {info['entries']} entries, {info['bytes'] / mib:.1f} MiB")
print(f"tt-metal-cache ({metal_dir}): {metal_bytes / gib:.2f} GiB ({metal_files} files; pruned={metal_pruned_dirs}, reclaimed={metal_reclaimed_bytes / gib:.2f} GiB)")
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
  _cmp_pair "${COMFY_DIR}/custom_nodes/tt_minimax_h3/nodes.py" "${FRIEND_DIR}/custom_nodes/tt_minimax_h3/nodes.py" "tt_minimax_h3/nodes.py"
  _cmp_pair "${COMFY_DIR}/custom_nodes/tt_minimax_h3/__init__.py" "${FRIEND_DIR}/custom_nodes/tt_minimax_h3/__init__.py" "tt_minimax_h3/__init__.py"
  if [ -f "${COMFY_DIR}/custom_nodes/tt_flux3_ultra/nodes.py" ]; then
    _cmp_pair "${COMFY_DIR}/custom_nodes/tt_flux3_ultra/nodes.py" "${FRIEND_DIR}/custom_nodes/tt_flux3_ultra/nodes.py" "tt_flux3_ultra/nodes.py"
  fi
  if [ "$H3_DIR" = "./tt_minimax_h3" ] || [ -n "${H3_CKPT_BIN:-}" ]; then
    if [ -x "$CKPT_BIN" ]; then
      _record_chk "OK" "h3-ckpt" "present & executable (${CKPT_BIN})"
    else
      _record_chk "FAIL" "h3-ckpt" "missing or not executable (${CKPT_BIN})"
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
forbidden = {"TTMiniMaxH3StackLoader", "TTMiniMaxH3CinemaSampler", "TTMiniMaxH3DecodeAV"}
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
            d = json.loads(open(p, encoding="utf-8").read())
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
        edac_ue += int(open(p, encoding="utf-8").read().strip())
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
  clean-tmp)
    cmd_clean_tmp "$@"
    ;;
  -h|--help)
    echo "Usage: $(basename "$0") {flux3|h3image|lock [reason]|unlock|status|check-cards|reset-cards|cache|verify-deploy|clean-tmp} [--force|--deep|--json|--auto-reset|--dmc|--prune-stale|--prune-metal-cache|--apply]"
    ;;
  *)
    echo "ERROR: unknown command '$CMD' (want flux3|h3image|lock|unlock|status|check-cards|reset-cards|cache|verify-deploy|clean-tmp)" >&2
    exit 2
    ;;
esac
