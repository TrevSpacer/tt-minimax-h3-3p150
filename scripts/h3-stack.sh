#!/usr/bin/env bash
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
# h3-stack — Cleanly switch a 4x Blackhole P150 K4 host between:
#   - flux3   : h6-card-fast.service     (MiniMax H3 Video + FLUX 3 + 9B PUP)
#   - h3image : h6-card-h3family.service (MiniMax H3 Video + MiniMax H3 Image 16-Ref 4-16MP)
#   - status  : show active stack, ${H3_READY_FILE:-/tmp/tt_minimax_h3_h6.ready}, and :8198/:8199 health.
#
# Never touches h6-card-fast.service config; waits for /sys/module/tenstorrent/refcnt == 0
# between stops and starts so KMD/UMD transitions cleanly without card resets.
set -euo pipefail

CMD="${1:-status}"
FORCE="${2:-}"
UNIT_FLUX3="h6-card-fast.service"
UNIT_H3IMG="h6-card-h3family.service"
READY="${H3_READY_FILE:-/tmp/tt_minimax_h3_h6.ready}"
REFCNT_FILE="/sys/module/tenstorrent/refcnt"

show_status() {
  local s_flux s_img refcnt
  s_flux="$(systemctl --user is-active "$UNIT_FLUX3" 2>/dev/null || true)"
  s_img="$(systemctl --user is-active "$UNIT_H3IMG" 2>/dev/null || true)"
  refcnt="$(cat "$REFCNT_FILE" 2>/dev/null || echo NA)"
  echo "h6-card-fast.service     (flux3)   : ${s_flux}"
  echo "h6-card-h3family.service (h3image) : ${s_img}"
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
  if [ "$FORCE" = "--deep" ]; then
    echo "--- deep passive hwmon & EDAC (zero tt-smi) ---"
    for d in /sys/class/hwmon/hwmon*; do
      local hname
      hname="$(cat "$d/name" 2>/dev/null || true)"
      if [ "$hname" = "blackhole" ] && [ -f "$d/temp1_input" ]; then
        echo "  $(basename "$d") blackhole temp1=$(($(cat "$d/temp1_input") / 1000))C"
      fi
    done
    for u in /sys/devices/system/edac/mc/mc*/ue_count; do
      [ -f "$u" ] && echo "  edac $(basename "$(dirname "$u")") ue_count=$(cat "$u")"
    done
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
  if [ "$FORCE" = "--force" ]; then
    return 0
  fi
  local host
  host="$(grep -E '^COMFY_LISTEN=' "$HOME/.config/comfyui-node.env" 2>/dev/null | cut -d= -f2 || echo 127.0.0.1)"
  [ "$host" = "0.0.0.0" ] && host="127.0.0.1"
  if Q="$(curl -sf --max-time 3 "http://${host}:8188/queue" 2>/dev/null)"; then
    if ! echo "$Q" | grep -q '"queue_running": \[\]' || ! echo "$Q" | grep -q '"queue_pending": \[\]'; then
      echo "ERROR: ComfyUI :8188 has active/pending jobs ($Q). Wait for idle or pass --force." >&2
      exit 3
    fi
  fi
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

  if systemctl --user is-active --quiet "$target_unit" && [ -f "$READY" ]; then
    echo "[h3-stack] Already running ${label} (${target_unit})."
    show_status
    exit 0
  fi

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
    if [ -f "$READY" ] && systemctl --user is-active --quiet "$target_unit"; then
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
  echo "ERROR: timed out waiting for $READY from ${target_unit}" >&2
  exit 1
}

case "$CMD" in
  status)
    show_status
    ;;
  flux3)
    switch_to "$UNIT_FLUX3" "$UNIT_H3IMG" "flux3 (Video + FLUX 3)"
    ;;
  h3image)
    switch_to "$UNIT_H3IMG" "$UNIT_FLUX3" "h3image (Video + MiniMax-H3-Image)"
    ;;
  -h|--help)
    echo "Usage: $(basename "$0") {flux3|h3image|status} [--force|--deep]"
    ;;
  *)
    echo "ERROR: unknown stack '$CMD' (want flux3|h3image|status)" >&2
    exit 2
    ;;
esac
