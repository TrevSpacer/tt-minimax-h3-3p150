#!/usr/bin/env bash
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
# h3_switch_ckpt.sh — Safely switch h6-card-h3family.service / h6-card-fast.service between fl2va and ref2va checkpoints.
#
# Usage:
#   h3_switch_ckpt.sh status
#   h3_switch_ckpt.sh fl2va [bfp8_fast|bfp8_turbo|bfp8_sparse|bfp8_sparse_hi|pristine|pristine_hifi4|pristine_bf16|pristine_bf16_hifi4] [--force] [--restart]
#   h3_switch_ckpt.sh ref2va [bfp8_fast|bfp8_turbo|bfp8_sparse|bfp8_sparse_hi|pristine|pristine_hifi4|pristine_bf16|pristine_bf16_hifi4] [--force] [--restart]
#
# Fast path (default when hot_swap_ckpt=true and profile matches running service):
#   Switches fl2va <-> ref2va in-process via h6.sock `switch_ckpt` RPC (~0.57s, 0.0 MiB DRAM loss)
#   without restarting systemd or rewriting 10-ckpt.conf.
# Drop-in + restart path (profile changes, hot_swap_ckpt=false, or explicit --restart):
#   Updates ~/.config/systemd/user/<unit>.d/10-ckpt.conf atomically and restarts the service.
set -euo pipefail

MODE="${1:-status}"
shift || true
PROFILE=""
PROFILE_EXPLICIT="0"
FORCE=""
RESTART=""
AS_JSON="0"
for arg in "$@"; do
  case "$arg" in
    "") ;;
    --force) FORCE="--force" ;;
    --restart) RESTART="--restart" ;;
    --json) AS_JSON="1" ;;
    bfp8_fast|bfp8_turbo|bfp8_sparse|bfp8_sparse_hi|pristine|pristine_hifi4|pristine_bf16|pristine_bf16_hifi4)
      PROFILE="$arg"
      PROFILE_EXPLICIT="1"
      ;;
    *) echo "ERROR: unknown argument '$arg' (want bfp8_fast|bfp8_turbo|bfp8_sparse|bfp8_sparse_hi|pristine|pristine_hifi4|pristine_bf16|pristine_bf16_hifi4|--force|--restart|--json)" >&2; exit 2 ;;
  esac
done
REFCNT_FILE="${H3_REFCNT_FILE:-/sys/module/tenstorrent/refcnt}"
READY="${H3_READY_FILE:-/tmp/tt_minimax_h3_h6.ready}"
SOCK="${H3_SOCK_FILE:-/tmp/tt_minimax_h3_h6.sock}"
H3_DIR="${H3_DIR:-$(dirname "$READY")}"
H3_PYTHON_BIN="${H3_PYTHON_BIN:-python3}"
LOCK_FILE="${H3_STACK_LOCK_FILE:-${H3_DIR}/h3_stack.lock}"
STACK_OP_FLOCK="${H3_STACK_OP_FLOCK:-${H3_DIR}/.h3_stack_op.flock}"
LAST_STACK_FILE="${H3_LAST_STACK_FILE:-${H3_DIR}/.h3_last_stack}"
VIDEO_METRICS_URL="${H3_VIDEO_METRICS_URL:-http://127.0.0.1:8197/metrics}"
IMAGE_HEALTH_URL="${H3_IMAGE_HEALTH_URL:-http://127.0.0.1:8199/health}"
IMAGE_METRICS_URL="${H3_IMAGE_METRICS_URL:-http://127.0.0.1:8199/metrics}"

ready_matches() {
  local want_ckpt="$1" want_profile="$2" require_hotswap="${3:-0}"
  [ -f "$READY" ] || return 1
  python3 - "$READY" "$want_ckpt" "$want_profile" "$require_hotswap" <<'PY'
import json, sys
ready_p, want_ckpt, want_prof, req_hs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
try:
    with open(ready_p, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
except Exception:
    sys.exit(1)
if not isinstance(obj, dict):
    sys.exit(1)
if want_ckpt and str(obj.get("ckpt") or "") != want_ckpt:
    sys.exit(1)
if want_prof and str(obj.get("profile") or "") != want_prof:
    sys.exit(1)
if req_hs and not bool(obj.get("hot_swap_ckpt", False)):
    sys.exit(1)
sys.exit(0)
PY
}

read_active_profile() {
  [ -f "$READY" ] || { echo "bfp8_sparse"; return 0; }
  python3 - "$READY" <<'PY'
import json, sys
VALID = {"bfp8_fast", "bfp8_turbo", "bfp8_sparse", "bfp8_sparse_hi", "pristine", "pristine_hifi4", "pristine_bf16", "pristine_bf16_hifi4"}
try:
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    prof = str(obj.get("profile") or "").strip() if isinstance(obj, dict) else ""
    print(prof if prof in VALID else "bfp8_sparse")
except Exception:
    print("bfp8_sparse")
PY
}

emit_json_outcome() {
  local ok_flag="$1" method="$2" unit="$3" detail="$4" extra_json="${5:-}"
  python3 - "$ok_flag" "$MODE" "$PROFILE" "$unit" "$method" "$detail" "$READY" "$extra_json" <<'PY'
import json, os, sys
ok_f, mode, prof, unit, method, detail, ready_p, extra_raw = sys.argv[1:9]
out = {
    "ok": ok_f == "1",
    "mode": mode,
    "profile": prof,
    "unit": unit,
    "method": method,
    "detail": detail,
}
if extra_raw:
    try:
        out["rpc"] = json.loads(extra_raw)
    except Exception:
        out["rpc_raw"] = extra_raw
if ok_f == "1" and os.path.isfile(ready_p):
    try:
        with open(ready_p, "r", encoding="utf-8") as fh:
            out["ready"] = json.load(fh)
    except Exception:
        pass
print(json.dumps(out, indent=2))
PY
}

fail_switch() {
  local rc="$1" method="$2" unit="$3" msg="$4"
  if [ "$AS_JSON" = "1" ]; then
    emit_json_outcome "0" "$method" "$unit" "$msg"
  fi
  echo "ERROR: $msg" >&2
  exit "$rc"
}

resolve_target_unit() {
  if [ -n "${H3_STACK_UNIT:-}" ]; then
    case "$H3_STACK_UNIT" in
      h6-card-h3family.service|h6-card-fast.service)
        echo "$H3_STACK_UNIT"
        return 0
        ;;
      *)
        echo "ERROR: invalid H3_STACK_UNIT '$H3_STACK_UNIT' (want h6-card-h3family.service|h6-card-fast.service)" >&2
        return 1
        ;;
    esac
  fi
  if systemctl --user is-active --quiet h6-card-h3family.service 2>/dev/null; then
    echo "h6-card-h3family.service"
    return 0
  fi
  if systemctl --user is-active --quiet h6-card-fast.service 2>/dev/null; then
    echo "h6-card-fast.service"
    return 0
  fi
  local st_img st_flux
  st_img="$(systemctl --user is-active h6-card-h3family.service 2>/dev/null || true)"
  st_flux="$(systemctl --user is-active h6-card-fast.service 2>/dev/null || true)"
  if [ "$st_img" = "activating" ] || [ "$st_img" = "reloading" ]; then
    echo "h6-card-h3family.service"
    return 0
  fi
  if [ "$st_flux" = "activating" ] || [ "$st_flux" = "reloading" ]; then
    echo "h6-card-fast.service"
    return 0
  fi
  if [ -f "$LAST_STACK_FILE" ]; then
    local saved
    saved="$(tr -d '[:space:]' < "$LAST_STACK_FILE" 2>/dev/null || true)"
    case "$saved" in
      h3image|h6-card-h3family.service) echo "h6-card-h3family.service"; return 0 ;;
      flux3|h6-card-fast.service) echo "h6-card-fast.service"; return 0 ;;
    esac
  fi
  if [ "$MODE" = "status" ]; then
    echo "h6-card-h3family.service"
    return 0
  fi
  echo "ERROR: neither h6-card-h3family.service (${st_img:-unknown}) nor h6-card-fast.service (${st_flux:-unknown}) is active, and no ${LAST_STACK_FILE} exists. Pass H3_STACK_UNIT=<unit> or start a stack via h3-stack." >&2
  return 1
}

MODEL_DIR="${H3_MODEL_DIR:-./models/diffusion_models}"
CKPT_FL2VA="$MODEL_DIR/minimax_h3_fl2va_pruned_bf16.safetensors"
CKPT_REF2VA="$MODEL_DIR/minimax_h3_ref2va_pruned_bf16.safetensors"

show_status() {
  local u st
  u="$(resolve_target_unit)"
  st="$(systemctl --user is-active "$u" 2>/dev/null || true)"
  if [ "$AS_JSON" = "1" ]; then
    python3 - "$u" "$st" "$READY" <<'PY'
import json, os, sys
unit, state, ready_p = sys.argv[1], sys.argv[2], sys.argv[3]
ready_obj = None
if os.path.isfile(ready_p):
    try:
        with open(ready_p, "r", encoding="utf-8") as fh:
            ready_obj = json.load(fh)
    except Exception:
        ready_obj = None
print(json.dumps({"unit": unit, "service_state": state, "ready_file": ready_p, "ready": ready_obj}, indent=2))
PY
    return 0
  fi
  echo "Service: ${u} (${st})"
  if [ -f "$READY" ]; then
    cat "$READY"
    echo ""
  else
    echo "No $READY file present."
  fi
}

case "$MODE" in
  status)
    show_status
    exit 0
    ;;
  fl2va)
    TARGET_CKPT="$CKPT_FL2VA"
    ;;
  ref2va)
    TARGET_CKPT="$CKPT_REF2VA"
    ;;
  -h|--help)
    echo "Usage: $(basename "$0") {status|fl2va|ref2va} [bfp8_fast|bfp8_turbo|bfp8_sparse|bfp8_sparse_hi|pristine|pristine_hifi4|pristine_bf16|pristine_bf16_hifi4] [--force] [--restart] [--json]"
    exit 0
    ;;
  *)
    echo "ERROR: unknown mode '$MODE' (want status|fl2va|ref2va)" >&2
    exit 2
    ;;
esac

if [ ! -f "$TARGET_CKPT" ]; then
  fail_switch 1 "preflight" "" "checkpoint not found: $TARGET_CKPT"
fi

# Serialize against concurrent h3-stack switches / card resets BEFORE resolving target unit (prevents dual-daemon race).
mkdir -p "$(dirname "$STACK_OP_FLOCK")" 2>/dev/null || true
if [ -L "$STACK_OP_FLOCK" ]; then
  fail_switch 4 "flock" "" "refusing symlink lock file: $STACK_OP_FLOCK"
fi
exec 9>>"$STACK_OP_FLOCK"
if ! flock -w 30 9; then
  fail_switch 4 "flock" "" "another h3-stack / h3-ckpt operation holds $STACK_OP_FLOCK"
fi

if ! UNIT="$(resolve_target_unit)"; then
  fail_switch 1 "resolve_unit" "" "failed to resolve target systemd unit"
fi
if [ "$PROFILE_EXPLICIT" = "0" ]; then
  PROFILE="$(read_active_profile)"
fi
DROPIN_DIR="$HOME/.config/systemd/user/${UNIT}.d"
DROPIN="$DROPIN_DIR/10-ckpt.conf"

if [ -z "$RESTART" ] && ready_matches "$TARGET_CKPT" "$PROFILE" 0 && systemctl --user is-active --quiet "$UNIT"; then
  if [ "$AS_JSON" = "1" ]; then
    emit_json_outcome "1" "noop" "$UNIT" "${UNIT} is already serving $MODE ($PROFILE)."
  else
    echo "[h3-ckpt] ${UNIT} is already serving $MODE ($PROFILE)."
  fi
  exit 0
fi

# Fail-closed guard against interrupting active renders (:8188, :8197, :8199), booting units, or operator lock unless --force is passed.
if [ "$FORCE" != "--force" ]; then
  ST_IMG_CHK="$(systemctl --user is-active h6-card-h3family.service 2>/dev/null || true)"
  ST_FLUX_CHK="$(systemctl --user is-active h6-card-fast.service 2>/dev/null || true)"
  if [ "$ST_IMG_CHK" = "activating" ] || [ "$ST_IMG_CHK" = "reloading" ] || [ "$ST_FLUX_CHK" = "activating" ] || [ "$ST_FLUX_CHK" = "reloading" ]; then
    fail_switch 3 "guard" "$UNIT" "Card service is currently starting/reloading (h6-card-h3family.service=${ST_IMG_CHK}, h6-card-fast.service=${ST_FLUX_CHK}). Wait or pass --force."
  fi
  COMFY_URL="${H3_COMFY_URL:-}"
  if [ -z "$COMFY_URL" ]; then
    COMFY_URL="$(python3 - "$HOME/.config/comfyui-node.env" <<'PY'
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
  set +e
  GUARD_ERR="$(python3 - "$LOCK_FILE" "$COMFY_URL" "$VIDEO_METRICS_URL" "$IMAGE_HEALTH_URL" "$IMAGE_METRICS_URL" 2>&1 <<'PY'
import json, os, stat, sys, urllib.error, urllib.request
lock_file, comfy_url, vid_metrics, img_health, img_metrics = (
    sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3], sys.argv[4], sys.argv[5]
)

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

# 1. Fail-closed operator lock file check
flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
try:
    fd = os.open(lock_file, flags)
except FileNotFoundError:
    fd = -1
except OSError as exc:
    print(f"ERROR: Stack lock file unsafe/unreadable ({exc}). Fix or pass --force.", file=sys.stderr)
    sys.exit(4)
if fd >= 0:
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            print("ERROR: Stack lock path is not a regular file. Fix or pass --force.", file=sys.stderr)
            sys.exit(4)
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            obj = json.loads(fh.read(8192))
        if not isinstance(obj, dict) or obj.get("locked", True):
            reason = str(obj.get("reason") or "operator lock") if isinstance(obj, dict) else "corrupt non-object lock file"
            print(f"ERROR: Stack locked by operator: {reason}. Run 'h3-stack unlock' or pass --force.", file=sys.stderr)
            sys.exit(4)
    except SystemExit:
        raise
    except Exception as exc:
        print(f"ERROR: Stack lock file corrupt ({exc}). Fix or pass --force.", file=sys.stderr)
        sys.exit(4)
    finally:
        if fd >= 0:
            os.close(fd)

# 2. ComfyUI :8188 queue check (fail-closed on timeout/parse error; ignore ConnectionRefusedError)
try:
    with urllib.request.urlopen(f"{comfy_url}/api/queue", timeout=3.0) as r:
        q = json.loads(r.read().decode("utf-8"))
    if not isinstance(q, dict):
        raise ValueError("non-dict queue response")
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

# 3. Video API :8197 metrics check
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

# 4. Image backend :8199 health/metrics check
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
)"
  GUARD_RC=$?
  set -e
  if [ "$GUARD_RC" -ne 0 ]; then
    if [ "$AS_JSON" = "1" ]; then
      emit_json_outcome "0" "guard" "$UNIT" "${GUARD_ERR#ERROR: }"
    fi
    printf '%s\n' "$GUARD_ERR" >&2
    exit "$GUARD_RC"
  fi
fi

# Sub-0.6s RPC fast-path when hot_swap_ckpt=true and profile already matches running service.
if [ -z "$RESTART" ] && [ -S "$SOCK" ] && ready_matches "" "$PROFILE" 1 && systemctl --user is-active --quiet "$UNIT"; then
  RPC_ERR_FILE="$(mktemp "${TMPDIR:-/tmp}/.h3_ckpt_rpc_err.XXXXXX")"
  if RPC_OUT="$(python3 - "$SOCK" "$MODE" 2>"$RPC_ERR_FILE" <<'PY'
import json, socket, struct, sys, time
MAX_HDR_BYTES = 1 * 1024 * 1024
MAX_BODY_BYTES = 16 * 1024 * 1024
sock_path, target = sys.argv[1], sys.argv[2]
t0 = time.perf_counter()
hdr = json.dumps({"op": "switch_ckpt", "target": target}).encode("utf-8")
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(30.0)
try:
    s.connect(sock_path)
    s.sendall(struct.pack("<I", len(hdr)) + struct.pack("<Q", 0) + hdr)
    def _recvn(n: int) -> bytes:
        buf = bytearray(n)
        mv = memoryview(buf)
        got = 0
        while got < n:
            k = s.recv_into(mv[got:], n - got)
            if not k:
                raise EOFError("socket closed")
            got += k
        return bytes(buf)
    hl = struct.unpack("<I", _recvn(4))[0]
    bl = struct.unpack("<Q", _recvn(8))[0]
    if hl > MAX_HDR_BYTES or bl > MAX_BODY_BYTES:
        raise ValueError(f"oversized RPC frame (hl={hl}, bl={bl})")
    ack = json.loads(_recvn(hl).decode("utf-8"))
    if bl:
        _recvn(bl)
    dt = time.perf_counter() - t0
    ack["rpc_wall_s"] = round(dt, 4)
    print(json.dumps(ack))
    sys.exit(0 if ack.get("ok") else 1)
finally:
    s.close()
PY
)"; then
    rm -f "$RPC_ERR_FILE"
    if [ "$AS_JSON" = "1" ]; then
      emit_json_outcome "1" "rpc_hotswap" "$UNIT" "RPC hot-swap OK (${UNIT} -> $MODE, $PROFILE)" "$RPC_OUT"
    else
      echo "[h3-ckpt] RPC hot-swap OK (${UNIT} -> $MODE, $PROFILE): ${RPC_OUT}"
    fi
    exit 0
  else
    RPC_ERR_MSG="$(tr '\n' ' ' < "$RPC_ERR_FILE" 2>/dev/null | head -c 240 || true)"
    rm -f "$RPC_ERR_FILE"
    echo "[h3-ckpt] WARN: RPC hot-swap failed (${RPC_OUT:-${RPC_ERR_MSG:-unknown}}); falling back to systemd restart..." >&2
  fi
fi

if [ "$AS_JSON" = "1" ]; then
  echo "[h3-ckpt] Switching ${UNIT} -> $MODE ($PROFILE, $TARGET_CKPT)..." >&2
else
  echo "[h3-ckpt] Switching ${UNIT} -> $MODE ($PROFILE, $TARGET_CKPT)..."
fi
systemctl --user stop "$UNIT" || true
for _w in $(seq 1 45); do
  _rc="$(cat "$REFCNT_FILE" 2>/dev/null || echo 0)"
  if [ "$_rc" = "0" ]; then
    break
  fi
  sleep 2
done
_rc_final="$(cat "$REFCNT_FILE" 2>/dev/null || echo 0)"
if [ "$_rc_final" != "0" ]; then
  fail_switch 1 "systemd_restart" "$UNIT" "timed out waiting for $REFCNT_FILE == 0 before restarting ${UNIT} (current=${_rc_final})"
fi

EXEC_PY="$H3_PYTHON_BIN"
case "$EXEC_PY" in
  /*) ;;
  *) EXEC_PY="$(command -v "$EXEC_PY" 2>/dev/null || echo "$EXEC_PY")" ;;
esac
EXEC_H3_DIR="$(realpath -m "$H3_DIR" 2>/dev/null || echo "$H3_DIR")"
mkdir -p "$DROPIN_DIR"
TMP_CONF="$(mktemp "${DROPIN_DIR}/.10-ckpt.conf.XXXXXX")"
trap 'rm -f "$TMP_CONF"' EXIT
cat > "$TMP_CONF" <<EOF
# Managed by h3_switch_ckpt.sh — active checkpoint: ${MODE} (${PROFILE})
[Service]
ExecStart=
ExecStart=${EXEC_PY} -u ${EXEC_H3_DIR}/h6_server_fast.py --ckpt "${TARGET_CKPT}" --profile "${PROFILE}" --oncard both --sock "${SOCK}" --ready "${READY}" \$H3_EXTRA_ARGS
EOF
chmod 0644 "$TMP_CONF"
mv -f "$TMP_CONF" "$DROPIN"
trap - EXIT

systemctl --user daemon-reload
if [ -f "$READY" ] && [ ! -L "$READY" ]; then
  rm -f "$READY"
fi
systemctl --user start "$UNIT"

for i in $(seq 1 240); do
  _st_u="$(systemctl --user is-active "$UNIT" 2>/dev/null || true)"
  if [ "$_st_u" = "active" ] && ready_matches "$TARGET_CKPT" "$PROFILE" 0; then
    if [ "$AS_JSON" = "1" ]; then
      emit_json_outcome "1" "systemd_restart" "$UNIT" "READY (${i}x2s): ${UNIT} serving $MODE ($PROFILE)"
    else
      echo "[h3-ckpt] READY (${i}x2s): ${UNIT} serving $MODE ($PROFILE)!"
      cat "$READY"
      echo ""
    fi
    exit 0
  fi
  if [ "$_st_u" != "active" ] && [ "$_st_u" != "activating" ] && [ "$_st_u" != "reloading" ]; then
    journalctl --user -u "$UNIT" -n 40 --no-pager >&2 || true
    fail_switch 1 "systemd_restart" "$UNIT" "${UNIT} failed while switching to $MODE (state=${_st_u:-unknown})"
  fi
  sleep 2
done

fail_switch 1 "systemd_restart" "$UNIT" "timed out waiting for $READY to confirm $MODE"
