#!/usr/bin/env bash
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
# h3-stack — Cleanly manage & switch host 4x Blackhole P150 K4 H3-Family / FLUX 3 stacks:
#   - flux3         : h6-card-fast.service     (MiniMax H3 Video + FLUX 3 + 9B PUP)
#   - h3image       : h6-card-h3family.service (MiniMax H3 Video + MiniMax H3 Image 16-Ref 4-16MP)
#   - lock [reason] : pin active stack against non-forced / remote switches (atomic 0644 JSON lock)
#   - unlock        : release operator stack pin
#   - status        : show active stack, lock state, h6.ready, :8198/:8199 health (--deep adds passive sysfs PCIe/AER/fan/EDAC, live stats RPC, /metrics)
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
IMAGE_HEALTH_URL="${H3_IMAGE_HEALTH_URL:-http://127.0.0.1:8199/health}"
IMAGE_METRICS_URL="${H3_IMAGE_METRICS_URL:-http://127.0.0.1:8199/metrics}"
REFCNT_FILE="/sys/module/tenstorrent/refcnt"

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
    python3 - "$H3_DIR" <<'PY' 2>/dev/null || true
import json, sys
sys.path.insert(0, sys.argv[1])
import h3_weight_cache as wc
tel = wc.collect_passive_pcie_telemetry()
for lk in tel["pcie_links"]:
    rpm = tel["fan_rpms"].get(str(lk["dev_id"]))
    rpm_s = f"{rpm} RPM" if rpm is not None else "n/a"
    tag = "DEGRADED" if lk["degraded"] else "OK"
    print(
        f"  card {lk['dev_id']} [{tag}] link={lk['current_link_speed']} x{lk['current_link_width']} "
        f"(max={lk['max_link_speed']}) aer_cor={lk['aer_cor']} aer_nf={lk['aer_nonfatal']} fan={rpm_s}"
    )
print(
    f"  pcie_summary degraded_links={tel['degraded_links']} "
    f"aer_cor_total={tel['aer_cor_total']} aer_nonfatal_total={tel['aer_nonfatal_total']}"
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
  local comfy_url="${H3_COMFY_URL:-}"
  if [ -z "$comfy_url" ]; then
    local host
    host="$(grep -E '^COMFY_LISTEN=' "$HOME/.config/comfyui-node.env" 2>/dev/null | cut -d= -f2 || echo 127.0.0.1)"
    [ -z "$host" ] && host="127.0.0.1"
    [ "$host" = "0.0.0.0" ] && host="127.0.0.1"
    comfy_url="http://${host}:8188"
  fi
  python3 - "$comfy_url" "$IMAGE_HEALTH_URL" "$IMAGE_METRICS_URL" <<'PY'
import json, sys, urllib.error, urllib.request
comfy_url, img_health, img_metrics = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]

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

  if systemctl --user is-active --quiet "$target_unit" && [ -f "$READY" ] && is_8199_matching "$expected_svc"; then
    echo "[h3-stack] Already running ${label} (${target_unit})."
    show_status
    exit 0
  fi

  check_stack_lock
  check_comfy_idle

  if systemctl --user is-active --quiet "$other_unit"; then
    echo "[h3-stack] Stopping ${other_unit} gracefully..."
    systemctl --user stop "$other_unit"
  fi
  wait_refcnt_zero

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
  local _py_cmd=(python3)
  if [ ! -r "$_friend_ex" ] && sudo -n test -d "$_friend_ex" 2>/dev/null; then
    _py_cmd=(sudo -n python3)
  fi
  if [ -d "$_friend_ex" ] || sudo -n test -d "$_friend_ex" 2>/dev/null; then
    if ! "${_py_cmd[@]}" - "$_friend_ex" <<'PY'
import glob, json, os, sys
ex_dir = sys.argv[1]
forbidden = {"TTMiniMaxH3StackLoader", "TTMiniMaxH3CinemaSampler", "TTMiniMaxH3DecodeAV"}
bad = []
checked = 0
for p in sorted(glob.glob(os.path.join(ex_dir, "*.json"))):
    checked += 1
    try:
        d = json.loads(open(p, encoding="utf-8").read())
    except Exception as exc:
        bad.append((os.path.basename(p), f"invalid-json:{exc}"))
        continue
    found = sorted({n.get("type", "") for n in d.get("nodes", []) if n.get("type", "") in forbidden})
    if found:
        bad.append((os.path.basename(p), ",".join(found)))
if bad:
    for name, reason in bad:
        print(f"[FAIL] remote-client/example_workflows/{name}: direct-card node(s) forbidden on remote client ({reason})")
    sys.exit(1)
print(f"[OK]   remote-client/example_workflows ({checked} remote template(s), 0 direct-card nodes)")
PY
    then
      fail=1
    fi
  fi

  if [ -f "${H3_DIR}/h3_fast_media.abi3.so" ]; then
    echo "[OK]   h3_fast_media.abi3.so present"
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

case "$CMD" in
  status)
    show_status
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
    echo "Usage: $(basename "$0") {flux3|h3image|lock [reason]|unlock|status|cache|verify-deploy|clean-tmp} [--force|--deep|--prune-stale|--apply]"
    ;;
  *)
    echo "ERROR: unknown command '$CMD' (want flux3|h3image|lock|unlock|status|cache|verify-deploy|clean-tmp)" >&2
    exit 2
    ;;
esac
