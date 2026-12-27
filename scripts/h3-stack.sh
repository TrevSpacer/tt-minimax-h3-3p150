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
COMFY_DIR="${H3_COMFY_DIR:-./comfy}"
FRIEND_DIR="${H3_COMFYFRIEND_DIR:-./comfy_remote}"
READY="${H3_READY_FILE:-${H3_DIR}/h6.ready}"
SOCK="${H3_SOCK_FILE:-${H3_DIR}/h6.sock}"
LOCK_FILE="${H3_STACK_LOCK_FILE:-${H3_DIR}/h3_stack.lock}"
STACK_OP_FLOCK="${H3_STACK_OP_FLOCK:-${H3_DIR}/.h3_stack_op.flock}"
LAST_STACK_FILE="${H3_LAST_STACK_FILE:-${H3_DIR}/.h3_last_stack}"
AER_BASELINE_FILE="${H3_AER_BASELINE_FILE:-${H3_DIR}/.h3_aer_baseline.json}"
VIDEO_METRICS_URL="${H3_VIDEO_METRICS_URL:-http://127.0.0.1:8197/metrics}"
IMAGE_HEALTH_URL="${H3_IMAGE_HEALTH_URL:-http://127.0.0.1:8199/health}"
IMAGE_METRICS_URL="${H3_IMAGE_METRICS_URL:-http://127.0.0.1:8199/metrics}"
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
  local s_flux s_img refcnt
  s_flux="$(systemctl --user is-active "$UNIT_FLUX3" 2>/dev/null || true)"
  s_img="$(systemctl --user is-active "$UNIT_H3IMG" 2>/dev/null || true)"
  refcnt="$(cat "$REFCNT_FILE" 2>/dev/null || echo NA)"
  echo "h6-card-fast.service     (flux3)   : ${s_flux}"
  echo "h6-card-h3family.service (h3image) : ${s_img}"
  show_lock_line
  echo "tenstorrent refcnt                 : ${refcnt}"
  if [ -f "$READY" ]; then
    echo "ready ($READY):"
    cat "$READY"
    echo ""
  else
    echo "ready: none"
  fi
  for port in 8198 8199; do
    if H="$(curl -sf --max-time 2 "http://127.0.0.1:${port}/health" 2>/dev/null)"; then
      echo ":${port}/health -> ${H}"
    else
      echo ":${port}/health -> down"
    fi
  done
  if [ "$FLAG" = "--deep" ]; then
    echo "--- deep passive hwmon, PCIe/AER, fan RPM & EDAC (zero tt-smi) ---"
    for d in /sys/class/hwmon/hwmon*; do
      local hname
      hname="$(cat "$d/name" 2>/dev/null || true)"
      if [ "$hname" = "blackhole" ] && [ -f "$d/temp1_input" ]; then
        echo "  $(basename "$d") blackhole temp1=$(($(cat "$d/temp1_input") / 1000))C"
      fi
    done
    python3 - "$H3_DIR" "$SYSFS_TT_DIR" <<'PY' 2>/dev/null || true
import json, sys
sys.path.insert(0, sys.argv[1])
import h3_weight_cache as wc
tel = wc.collect_passive_pcie_telemetry(sys.argv[2])
for lk in tel["pcie_links"]:
    rpm = tel["fan_rpms"].get(str(lk["dev_id"]))
    rpm_s = f"{rpm} RPM" if rpm is not None else "n/a"
    tag = "DEGRADED" if lk["degraded"] else ("TRIP" if lk.get("therm_trip_count", 0) > 0 else "OK")
    print(
        f"  card {lk['dev_id']} [{tag}] type={lk.get('card_type') or 'n/a'} link={lk['current_link_speed']} x{lk['current_link_width']} "
        f"(max={lk['max_link_speed']}) aer_cor={lk['aer_cor']} aer_nf={lk['aer_nonfatal']} aer_f={lk.get('aer_fatal', 0)} "
        f"therm_trip={lk.get('therm_trip_count', 0)} hb={lk.get('heartbeat')} fan={rpm_s}"
    )
verdict = wc.evaluate_passive_card_faults(tel)
print(
    f"  pcie_summary degraded_links={tel['degraded_links']} "
    f"aer_cor_total={tel['aer_cor_total']} aer_nonfatal_total={tel['aer_nonfatal_total']} "
    f"aer_fatal_total={tel.get('aer_fatal_total', 0)} therm_trip_total={tel.get('therm_trip_total', 0)} "
    f"card_health={'OK' if verdict['ok'] else 'FAULT(' + ','.join(verdict['faults']) + ')'}"
)
PY
    for u in /sys/devices/system/edac/mc/mc*/ue_count; do
      [ -f "$u" ] && echo "  edac $(basename "$(dirname "$u")") ue_count=$(cat "$u")"
    done
    if [ -S "$SOCK" ]; then
      python3 - "$SOCK" <<'PY' 2>/dev/null || true
import json, socket, struct, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(2.0)
try:
    s.connect(sys.argv[1])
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
    ack = json.loads(_rn(hl).decode("utf-8"))
    if bl: _rn(bl)
    print("h6.sock stats ->", json.dumps(ack))
finally:
    s.close()
PY
    fi
    for port in 8197 8199; do
      if M="$(curl -sf --max-time 2 "http://127.0.0.1:${port}/metrics" 2>/dev/null)"; then
        echo ":${port}/metrics -> ${M}"
      else
        echo ":${port}/metrics -> down"
      fi
    done
  fi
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
    local host
    host="$(grep -E '^COMFY_LISTEN=' "$HOME/.config/comfyui-node.env" 2>/dev/null | cut -d= -f2 || echo 127.0.0.1)"
    [ -z "$host" ] && host="127.0.0.1"
    [ "$host" = "0.0.0.0" ] && host="127.0.0.1"
    comfy_url="http://${host}:8188"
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

  acquire_stack_op_lock

  if systemctl --user is-active --quiet "$target_unit" && [ -f "$READY" ] && is_8199_matching "$expected_svc"; then
    echo "[h3-stack] Already running ${label} (${target_unit})."
    show_status
    exit 0
  fi

  check_stack_lock
  check_comfy_idle

  stop_unit_unconditional "$other_unit"
  stop_unit_unconditional "$target_unit"
  wait_refcnt_zero

  if [ "$target_unit" = "$UNIT_H3IMG" ]; then
    save_last_stack "h3image"
  else
    save_last_stack "flux3"
  fi
  echo "[h3-stack] Starting ${target_unit} (${label})..."
  systemctl --user daemon-reload
  systemctl --user start "$target_unit"

  local i
  for i in $(seq 1 210); do
    if [ -f "$READY" ] && systemctl --user is-active --quiet "$target_unit" && is_8199_matching "$expected_svc"; then
      echo "[h3-stack] READY (${i}x2s): ${label} (${target_unit}) is live!"
      show_status
      exit 0
    fi
    if ! systemctl --user is-active --quiet "$target_unit"; then
      echo "ERROR: ${target_unit} failed to start!" >&2
      journalctl --user -u "$target_unit" -n 50 --no-pager >&2
      exit 1
    fi
    sleep 2
  done
  echo "ERROR: timed out waiting for $READY and :8199/health (${expected_svc}) from ${target_unit}" >&2
  exit 1
}

cmd_cache() {
  local prune="0"
  if [ "$FLAG" = "--prune-stale" ]; then
    prune="1"
  elif [ -n "$FLAG" ]; then
    echo "ERROR: unknown cache flag '$FLAG' (want --prune-stale)" >&2
    exit 2
  fi
  python3 - "$H3_DIR" "$prune" <<'PY'
import json, sys
sys.path.insert(0, sys.argv[1])
import h3_weight_cache as wc
prune = sys.argv[2] == "1"
rep = wc.inspect_and_prune_weight_caches(prune_stale=prune)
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
PY
}

cmd_verify_deploy() {
  local fail=0
  _cmp_pair() {
    local a="$1" b="$2" label="$3"
    if [ ! -f "$a" ]; then
      echo "[FAIL] ${label}: missing $a"
      fail=1
      return
    fi
    if cmp -s "$a" "$b" 2>/dev/null; then
      echo "[OK]   ${label}: byte-identical"
    elif sudo -n cmp -s "$a" "$b" 2>/dev/null; then
      echo "[OK]   ${label}: byte-identical (sudo)"
    else
      echo "[FAIL] ${label}: MISMATCH or missing ($a vs $b)"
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
    if ! "${_py_cmd[@]}" - "$_friend_ex" "$_friend_user_wf" <<'PY'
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
    print(f"[FAIL] remote-client/example_workflows: 0 remote template(s) found in {ex_dir}")
    sys.exit(1)
if bad:
    for name, reason in bad:
        print(f"[FAIL] remote-client/{name}: direct-card node(s) forbidden on remote client ({reason})")
    sys.exit(1)
print(
    f"[OK]   remote-client workflows ({checked_ex} example + {checked_user} user template(s), 0 direct-card nodes)"
)
PY
    then
      fail=1
    fi
  else
    echo "[FAIL] remote-client/example_workflows missing: ${_friend_ex}"
    fail=1
  fi

  if [ -f "${H3_DIR}/h3_fast_media.abi3.so" ]; then
    if [ "${H3_VERIFY_FAST_MEDIA_IMPORT:-0}" = "1" ] || [ "$H3_DIR" = "./tt_minimax_h3" ]; then
      local _fm_py="./comfyvenv-050/bin/python"
      [ -x "$_fm_py" ] || _fm_py="python3"
      if "$_fm_py" -c 'import sys; sys.path.insert(0, sys.argv[1]); import h3_fast_media' "${H3_DIR}" 2>/dev/null; then
        echo "[OK]   h3_fast_media.abi3.so present & importable"
      else
        echo "[FAIL] h3_fast_media.abi3.so failed import check in ${H3_DIR}"
        fail=1
      fi
    else
      echo "[OK]   h3_fast_media.abi3.so present"
    fi
  else
    echo "[FAIL] h3_fast_media.abi3.so missing in ${H3_DIR}"
    fail=1
  fi

  if ! python3 - "${COMFY_DIR}/input" <<'PY'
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
if bad:
    for name, dim in bad:
        print(f"[FAIL] anchor {name}: expected 1280x704, got {dim}")
    sys.exit(1)
print(f"[OK]   anchors ({checked} canonical PNGs verified 1280x704)")
PY
  then
    fail=1
  fi

  if [ "$fail" -ne 0 ]; then
    echo "[h3-stack] verify-deploy FAILED" >&2
    exit 1
  fi
  echo "[h3-stack] verify-deploy PASSED"
}

cmd_clean_tmp() {
  local apply="0"
  if [ "$FLAG" = "--apply" ]; then
    apply="1"
    acquire_stack_op_lock
    check_comfy_idle
  elif [ -n "$FLAG" ]; then
    echo "ERROR: unknown clean-tmp flag '$FLAG' (want --apply)" >&2
    exit 2
  fi
  python3 - "${COMFY_DIR}/input" "$apply" <<'PY'
import os, re, stat, sys, time
comfy_in = sys.argv[1]
apply = sys.argv[2] == "1"
min_age_s = 600.0
now = time.time()
my_uid = os.getuid()
targets = [
    ("/tmp", re.compile(r"^h3_stream_[A-Za-z0-9._-]+\.mp4$")),
    (comfy_in, re.compile(r"^_h3api_[A-Za-z0-9._-]+$")),
]
found = 0
removed = 0
for base_dir, pat in targets:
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
            found += 1
            if apply:
                try:
                    os.unlink(name, dir_fd=dfd)
                    removed += 1
                    print(f"  [REMOVED] {base_dir}/{name} (age={age:.0f}s, {st.st_size} B)")
                except OSError as exc:
                    print(f"  [ERR] {base_dir}/{name}: {exc}")
            else:
                print(f"  [DRY-RUN] {base_dir}/{name} (age={age:.0f}s, {st.st_size} B)")
    finally:
        if dfd >= 0:
            os.close(dfd)
mode = "applied" if apply else "dry-run"
print(f"[h3-stack] clean-tmp ({mode}): matched={found}, removed={removed}")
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
    switch_to "$UNIT_H3IMG" "$UNIT_FLUX3" "h3image (Video + MiniMax-H3-Image)" "minimax-h3-image-4p150"
  elif [ "$prev_stack" = "flux3" ]; then
    switch_to "$UNIT_FLUX3" "$UNIT_H3IMG" "flux3 (Video + FLUX 3)" "h3-flux3-tp4-coresident"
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
  local auto_reset="0"
  shift || true
  for arg in "$@"; do
    case "$arg" in
      --auto-reset) auto_reset="1" ;;
      --force) FLAG="--force" ;;
      "") ;;
      *) echo "ERROR: unknown check-cards flag '$arg' (want --auto-reset|--force)" >&2; exit 2 ;;
    esac
  done

  local rc=0
  local out_json=""
  out_json="$(python3 - "$H3_DIR" "$SYSFS_TT_DIR" "$HEARTBEAT_SAMPLE_S" "$EDAC_GLOB" "$EXPECTED_CARDS" "$EDAC_SYSFS_DIR" "$AER_BASELINE_FILE" <<'PY'
import glob, json, os, stat, sys, time
sys.path.insert(0, sys.argv[1])
import h3_weight_cache as wc

sysfs_dir = sys.argv[2]
sample_s = float(sys.argv[3])
edac_glob = sys.argv[4]
expected = int(sys.argv[5])
edac_dir = sys.argv[6]
base_path = sys.argv[7]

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
    except OSError:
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

verdict = wc.evaluate_passive_card_faults(
    t1,
    prev_telemetry=prev,
    edac_ue=edac_ue,
    edac_ce_delta=ce_delta,
    aer_baseline=aer_baseline,
    expected_cards=expected,
)
print(json.dumps({"telemetry": t1, "edac_ue": edac_ue, "edac_ce": ce_total, "verdict": verdict}))
PY
)"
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
    print(f"CARD HEALTH: OK ({v['card_count']} card(s), edac_ue={obj['edac_ue']}, edac_ce={obj.get('edac_ce', 0)})")
    sys.exit(0)
mode_hint = "--dmc" if v["needs_dmc_reset"] else ""
print(f"CARD HEALTH: FAULT ({', '.join(v['faults'])}) | needs_reset={v['needs_reset']} needs_dmc_reset={v['needs_dmc_reset']}")
if v["needs_reset"]:
    print(f"  Suggested recovery: ./scripts/h3-stack reset-cards {mode_hint}".rstrip())
sys.exit(3)
PY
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
      reset_cards_safely "$needs_dmc" "1"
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
    show_status
    ;;
  check-cards)
    cmd_check_cards "$@"
    ;;
  reset-cards)
    cmd_reset_cards "$@"
    ;;
  flux3)
    switch_to "$UNIT_FLUX3" "$UNIT_H3IMG" "flux3 (Video + FLUX 3)" "h3-flux3-tp4-coresident"
    ;;
  h3image)
    switch_to "$UNIT_H3IMG" "$UNIT_FLUX3" "h3image (Video + MiniMax-H3-Image)" "minimax-h3-image-4p150"
    ;;
  lock)
    cmd_lock "$@"
    ;;
  unlock)
    cmd_unlock
    ;;
  cache)
    cmd_cache
    ;;
  verify-deploy)
    cmd_verify_deploy
    ;;
  clean-tmp)
    cmd_clean_tmp
    ;;
  -h|--help)
    echo "Usage: $(basename "$0") {flux3|h3image|lock [reason]|unlock|status|check-cards|reset-cards|cache|verify-deploy|clean-tmp} [--force|--deep|--auto-reset|--dmc|--prune-stale|--apply]"
    ;;
  *)
    echo "ERROR: unknown command '$CMD' (want flux3|h3image|lock|unlock|status|check-cards|reset-cards|cache|verify-deploy|clean-tmp)" >&2
    exit 2
    ;;
esac
