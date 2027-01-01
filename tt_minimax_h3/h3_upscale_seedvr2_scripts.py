#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_upscale_seedvr2_scripts.py -- SeedVR2-7B remote shell script builders, TP=4 chunk & window planners."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from h3_upscale_fusion import UpscaleError  # noqa: E402



def validate_checkpoint_id(up_mod: Any, ckpt_id) -> str:
    clean = str(ckpt_id or "").strip()
    if not up_mod.SAFE_CKPT_ID_RE.fullmatch(clean):
        raise UpscaleError(f"unsafe checkpoint_id {ckpt_id!r}; expected [A-Za-z0-9][A-Za-z0-9._-]{{0,63}}")
    return clean


def plan_seedvr2_tp4_chunks(up_mod: Any, frames, cards) -> list[tuple[int, int]]:
    """Split single long clips (>= 85f) across cards in tp4-resident mode for ~4x VAE encode/decode speed."""
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1 or (frames % up_mod.SEEDVR2_FRAME_MOD) != up_mod.SEEDVR2_FRAME_REM:
        raise UpscaleError(f"SeedVR2 tp4 chunks require frames >= 1 with frames == 1 (mod 4), got {frames!r}")
    if isinstance(cards, bool) or not isinstance(cards, int) or cards not in up_mod.SEEDVR2_VALID_CARDS:
        raise UpscaleError(f"cards must be one of {up_mod.SEEDVR2_VALID_CARDS}, got {cards!r}")
    if cards > 1 and frames >= up_mod.SEEDVR2_TP4_SPLIT_MIN_FRAMES:
        return up_mod.plan_temporal_chunks(frames, cards)
    return [(0, frames)]


def resolve_seedvr2_dit_mode(up_mod: Any, backend, *, cards, dit_mode) -> str:
    """Resolve effective SeedVR2 DiT mode: 'auto' on seedvr2-7b + 4 cards selects 'tp4-resident'."""
    if dit_mode not in up_mod.SEEDVR2_DIT_MODES:
        raise UpscaleError(f"dit_mode must be one of {up_mod.SEEDVR2_DIT_MODES}, got {dit_mode!r}")
    if dit_mode == "tp4-resident":
        if backend != "seedvr2-7b":
            raise UpscaleError(f"dit_mode='tp4-resident' requires backend='seedvr2-7b', got {backend!r}")
        return "tp4-resident"
    if dit_mode == "auto" and backend == "seedvr2-7b" and cards == max(up_mod.SEEDVR2_VALID_CARDS):
        return "tp4-resident"
    return "dp"


def _seedvr2_sched_prelude(up_mod: Any) -> list[str]:
    return [
        'SCHED_ID="upscale-$(basename "$WORK")"',
        "SCHED_DONE=0",
        'sched_post() { curl -sf -m 3 -H "Content-Type: application/json" -d "$2" '
        + up_mod.shlex.quote(up_mod.REMOTE_SCHEDULER_URL)
        + '"$1" >/dev/null 2>&1 || true; }',
    ]


def _seedvr2_sched_register_line(up_mod: Any, label, *, model) -> str:
    body = up_mod.json.dumps({
        "task_id": "__TID__",
        "name": label,
        "tenant": "operator",
        "source": "seedvr2",
        "model": model,
        "resumable": False,
        "progress": "encode",
    })
    shell_arg = up_mod.shlex.quote(body).replace("__TID__", "'\"$SCHED_ID\"'")
    return f'sched_post "/scheduler/tasks/register" {shell_arg}'


def _seedvr2_sched_hb_line(up_mod: Any, stage) -> str:
    body = up_mod.shlex.quote(up_mod.json.dumps({"progress": stage}))
    return f'sched_post "/scheduler/tasks/${{SCHED_ID}}/heartbeat" {body}'


def _seedvr2_sched_done_lines(up_mod: Any) -> list[str]:
    body = up_mod.shlex.quote(up_mod.json.dumps({"state": "done", "progress": "complete"}))
    return [
        "SCHED_DONE=1",
        f'sched_post "/scheduler/tasks/${{SCHED_ID}}/state" {body}',
    ]


def _seedvr2_sched_restore_line(up_mod: Any) -> str:
    body = up_mod.shlex.quote(up_mod.json.dumps({"state": "failed", "progress": "aborted"}))
    return f'  if [ "$SCHED_DONE" = "0" ]; then sched_post "/scheduler/tasks/${{SCHED_ID}}/state" {body}; fi'


def compute_effective_window_size(up_mod: Any, max_frames, src_w, src_h, res_w, res_h, *, cards, window_size, max_remote_gib) -> int:
    """Compute bounded prep+encode streaming window size so host NVMe stays under max_remote_gib (always >= cards)."""
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 0:
        raise UpscaleError(f"window_size must be non-negative int, got {window_size!r}")
    if isinstance(max_remote_gib, bool) or not isinstance(max_remote_gib, (int, float)) or not up_mod.math.isfinite(max_remote_gib) or float(max_remote_gib) < 0.0:
        raise UpscaleError(f"max_remote_gib must be non-negative finite number, got {max_remote_gib!r}")
    if window_size == 0:
        return 0
    cap_g = float(max_remote_gib)
    if cap_g <= 0.0:
        return int(window_size)
    raw_b = int(max_frames) * int(src_w) * int(src_h) * up_mod.RGB_CHANNELS
    prep_b = int(max_frames) * int(res_w) * int(res_h) * up_mod.RGB_CHANNELS * up_mod.PREP_ELEM_BYTES
    clip_peak = max(1, raw_b + prep_b)
    fit = max(int(cards), int((cap_g * up_mod.GIB_BYTES) // clip_peak))
    return min(int(window_size), fit)


def build_seedvr2_job_remote_script(up_mod: Any, *, remote_work, jobs, mode, backend, cards, tp, weight_dtype, oncard_gather, fast_host, gc_intermediates, window_size, max_remote_gib, seed, scheduler_url, task_name) -> str:
    """Build remote launcher invoking h3_seedvr2_job.py (scheduler-registered, cooperative pause/resume, checkpointed)."""
    if mode == "tp4-resident" and backend != "seedvr2-7b":
        raise UpscaleError(f"tp4-resident mode is only supported for 'seedvr2-7b', got {backend!r}")
    if weight_dtype not in up_mod.SEEDVR2_WEIGHT_DTYPES:
        raise UpscaleError(f"weight_dtype must be one of {up_mod.SEEDVR2_WEIGHT_DTYPES}, got {weight_dtype!r}")
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 0:
        raise UpscaleError(f"window_size must be a non-negative int, got {window_size!r}")
    if isinstance(max_remote_gib, bool) or not isinstance(max_remote_gib, (int, float)) or not up_mod.math.isfinite(float(max_remote_gib)) or float(max_remote_gib) < 0.0:
        raise UpscaleError(f"max_remote_gib must be a finite non-negative number, got {max_remote_gib!r}")
    if not jobs:
        raise UpscaleError("build_seedvr2_job_remote_script requires at least 1 job")
    up_mod._reject_bad_path_chars(remote_work, "remote_work")

    clean_jobs: list[dict[str, Any]] = []
    for idx, jb in enumerate(jobs):
        jid = str(jb.get("job_id") or f"s{idx:03d}")
        raw_n = str(jb["raw_name"])
        mp4_n = str(jb.get("mp4_name") or "")
        out_n = str(jb["out_name"])
        if not up_mod.SAFE_NAME_RE.fullmatch(jid) or not up_mod.SAFE_NAME_RE.fullmatch(raw_n) or not up_mod.SAFE_NAME_RE.fullmatch(out_n):
            raise UpscaleError(f"unsafe SeedVR2 job identifier/filename in job {idx}: {jb!r}")
        if mp4_n and not up_mod.SAFE_NAME_RE.fullmatch(mp4_n):
            raise UpscaleError(f"unsafe SeedVR2 mp4_name in job {idx}: {mp4_n!r}")
        sw, sh = up_mod.validate_dims(int(jb["src_w"]), int(jb["src_h"]))
        rw, rh = up_mod.validate_dims(int(jb["res_w"]), int(jb["res_h"]))
        nf = int(jb["frames"])
        if isinstance(jb["frames"], bool) or nf < 1 or (nf % up_mod.SEEDVR2_FRAME_MOD) != up_mod.SEEDVR2_FRAME_REM:
            raise UpscaleError(f"SeedVR2 job {jid} requires frames == 1 (mod 4), got {nf}")
        row_c: dict[str, Any] = {"job_id": jid, "raw_name": raw_n, "out_name": out_n, "src_w": sw, "src_h": sh, "res_w": rw, "res_h": rh, "frames": nf}
        if mp4_n:
            row_c["mp4_name"] = mp4_n
        clean_jobs.append(row_c)

    spec_obj = {
        "work_dir": remote_work,
        "mode": mode,
        "backend": backend,
        "tenant": "operator",
        "model": backend.replace("-", "_"),
        "cards": int(cards),
        "tp": int(tp),
        "weight_dtype": weight_dtype,
        "oncard_gather": bool(oncard_gather),
        "fast_host": bool(fast_host),
        "gc_intermediates": bool(gc_intermediates),
        "window_size": int(window_size),
        "max_remote_gib": float(max_remote_gib),
        "seed": int(seed),
        "scheduler_url": scheduler_url,
        "task_name": task_name or f"SeedVR2 {backend} {mode} ({len(clean_jobs)} clips, {clean_jobs[0]['res_w']}x{clean_jobs[0]['res_h']})",
        "jobs": clean_jobs,
    }
    q_work = up_mod.shlex.quote(remote_work)
    q_spec = up_mod.shlex.quote(up_mod.json.dumps(spec_obj, indent=2))
    return "\n".join([
        "set -euo pipefail",
        f"WORK={q_work}",
        'mkdir -p "$WORK"',
        f'printf "%s\\n" {q_spec} > "$WORK/job_spec.json"',
        'python3 "$WORK/h3_seedvr2_job.py" --spec "$WORK/job_spec.json"',
        "",
    ])


def build_seedvr2_tp4_remote_script(up_mod: Any, *, remote_work, jobs, backend, weight_dtype, oncard_gather, seed) -> str:
    """Build hardened remote bash script pairing exact causal VAE with on-card resident TP=4 SeedVR2-7B."""
    if backend != "seedvr2-7b":
        raise UpscaleError(f"tp4-resident mode is only supported for 'seedvr2-7b', got {backend!r}")
    if weight_dtype not in up_mod.SEEDVR2_WEIGHT_DTYPES:
        raise UpscaleError(f"weight_dtype must be one of {up_mod.SEEDVR2_WEIGHT_DTYPES}, got {weight_dtype!r}")
    if not jobs:
        raise UpscaleError("build_seedvr2_tp4_remote_script requires at least 1 job")
    up_mod._reject_bad_path_chars(remote_work, "remote_work")

    clean_jobs: list[dict[str, Any]] = []
    for idx, jb in enumerate(jobs):
        jid = str(jb.get("job_id") or f"s{idx:03d}")
        raw_n = str(jb["raw_name"])
        out_n = str(jb["out_name"])
        if not up_mod.SAFE_NAME_RE.fullmatch(jid) or not up_mod.SAFE_NAME_RE.fullmatch(raw_n) or not up_mod.SAFE_NAME_RE.fullmatch(out_n):
            raise UpscaleError(f"unsafe TP4 job identifier/filename in job {idx}: {jb!r}")
        sw, sh = up_mod.validate_dims(int(jb["src_w"]), int(jb["src_h"]))
        rw, rh = up_mod.validate_dims(int(jb["res_w"]), int(jb["res_h"]))
        nf = int(jb["frames"])
        if nf < 1 or (nf % up_mod.SEEDVR2_FRAME_MOD) != up_mod.SEEDVR2_FRAME_REM:
            raise UpscaleError(f"SeedVR2 job {jid} requires frames == 1 (mod 4), got {nf}")
        clean_jobs.append({"job_id": jid, "raw_name": raw_n, "out_name": out_n, "src_w": sw, "src_h": sh, "res_w": rw, "res_h": rh, "frames": nf})

    meta = up_mod.UPSCALE_BACKENDS[backend]
    q_work = up_mod.shlex.quote(remote_work)
    q_svr = up_mod.shlex.quote(up_mod.REMOTE_SEEDVR_DIR)
    q_py = up_mod.shlex.quote(up_mod.REMOTE_TTNN_PY)
    q_tmh = up_mod.shlex.quote(up_mod.REMOTE_TT_METAL_HOME)
    q_stack = up_mod.shlex.quote(up_mod.REMOTE_H3_STACK)
    q_ckpt = up_mod.shlex.quote(f"{up_mod.REMOTE_SEEDVR_DIR}/{meta['ckpt_rel']}")
    q_reason = up_mod.shlex.quote(f"h3-upscale-{backend}-tp4-resident")
    gather_flag = "" if oncard_gather else " --no-oncard-gather"

    lines = [
        "set -euo pipefail",
        f"WORK={q_work}",
        f"SVR={q_svr}",
        f"PY={q_py}",
        'BASE_HOME="$HOME"',
        f'JIT_DP="$BASE_HOME/{up_mod.REMOTE_JIT_DP_SUBDIR}/$(basename "$WORK")"',
        'mkdir -p "$WORK/extra_deps"',
        'for pkg in einops rotary_embedding_torch beartype; do ln -sfn "$SVR/pydeps/$pkg" "$WORK/extra_deps/$pkg"; done',
        'for pkg in omegaconf antlr4 yaml _yaml; do ln -sfn "$SVR/pydeps2/$pkg" "$WORK/extra_deps/$pkg"; done',
        f"export TT_METAL_HOME={q_tmh}",
        "export TT_METAL_LOGGER_LEVEL=WARNING",
        'PY_CLIP="$WORK/extra_deps:$SVR/e2ekit:$SVR/s5a:./tt_metal_src:$HOME/ttm-2610:$HOME/ttm-2610/models"',
        'PY_TP4="$WORK:./tt_metal_src:$HOME/ttm-2610"',
    ]
    for jb in clean_jobs:
        jid = jb["job_id"]
        lines.append(
            f'PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" prep '
            f'--raw "$WORK/{jb["raw_name"]}" --out "$WORK/prep_{jid}.pt" '
            f'--src-w {jb["src_w"]} --src-h {jb["src_h"]} --frames {jb["frames"]} '
            f'--res-w {jb["res_w"]} --res-h {jb["res_h"]} --expect-size {jb["res_w"]}x{jb["res_h"]}'
        )
    lines.extend([
        f'q_json=$(curl -sf {up_mod.shlex.quote(up_mod.REMOTE_COMFY_QUEUE_URL)} || echo "{{}}")',
        f'h_json=$(curl -sf {up_mod.shlex.quote(up_mod.REMOTE_IMAGE_HEALTH_URL)} || echo "{{}}")',
        '"$PY" -c \'import json,sys; q=json.loads(sys.argv[1]); h=json.loads(sys.argv[2]); sys.exit(1) if (q.get("queue_running") or q.get("queue_pending") or h.get("busy")) else print("IDLE_CONFIRMED")\' "$q_json" "$h_json"',
        "PIDS=()",
        *up_mod._seedvr2_sched_prelude(),
        "wait_refcnt_zero() {",
        f"  for _i in $(seq 1 {up_mod.REMOTE_STOP_WAIT_S}); do",
        '    [ "$(cat /sys/module/tenstorrent/refcnt 2>/dev/null || echo 0)" = "0" ] && return 0',
        "    sleep 1",
        "  done",
        "}",
        "restore() {",
        '  for _pid in "${PIDS[@]}"; do',
        '    pkill -TERM -P "$_pid" 2>/dev/null || true',
        '    kill -TERM "$_pid" 2>/dev/null || true',
        "  done",
        "  wait 2>/dev/null || true",
        '  rm -rf "$JIT_DP" || true',
        "  systemctl --user start h6-card-h3family.service || true",
        f"  for _i in $(seq 1 {up_mod.REMOTE_RESTORE_WAIT_S}); do",
        f'    if [ -f {up_mod.shlex.quote(up_mod.REMOTE_READY_FILE)} ] && curl -sf {up_mod.shlex.quote(up_mod.REMOTE_IMAGE_HEALTH_URL)} | grep -q \'"ok": true\'; then break; fi',
        "    sleep 1",
        "  done",
        up_mod._seedvr2_sched_restore_line(),
        f"  {q_stack} unlock || true",
        "}",
        "trap restore EXIT",
        f"{q_stack} lock {q_reason}",
        up_mod._seedvr2_sched_register_line(
            f"SeedVR2 {backend} TP4 ({len(clean_jobs)} clip(s))",
            model=backend.replace("-", "_"),
        ),
        "systemctl --user stop h6-card-h3family.service",
        "wait_refcnt_zero",
    ])
    if len(clean_jobs) == 1:
        jb = clean_jobs[0]
        jid = jb["job_id"]
        lines.extend([
            f'TT_VISIBLE_DEVICES=0 PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" encode '
            f'--input "$WORK/prep_{jid}.pt" --out "$WORK/lat_in_{jid}.pt" '
            f'--src-w {jb["src_w"]} --src-h {jb["src_h"]} --frames {jb["frames"]} '
            f'--res-w {jb["res_w"]} --res-h {jb["res_h"]} '
            f'--ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk 4 --stop-file "$WORK/STOP"',
            "wait_refcnt_zero",
            up_mod._seedvr2_sched_hb_line("dit"),
            f'TT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH="$PY_TP4" "$PY" "$WORK/h3_seedvr2_tp4.py" '
            f'--ckpt {q_ckpt} --pos-emb "$SVR/ckpt/pos_emb.pt" --extra-path "$WORK/extra_deps" '
            f'--input "$WORK/lat_in_{jid}.pt" --out "$WORK/lat_out_{jid}.pt" '
            f'--weight-dtype {up_mod.shlex.quote(weight_dtype)} --cache-dir "$BASE_HOME/{up_mod.REMOTE_TP4_CACHE_SUBDIR}" '
            f'--seed {int(seed)} --stop-file "$WORK/STOP"{gather_flag}',
            "wait_refcnt_zero",
            f'TT_VISIBLE_DEVICES=0 PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" decode '
            f'--input "$WORK/lat_out_{jid}.pt" --out "$WORK/{jb["out_name"]}" '
            f'--src-w {jb["src_w"]} --src-h {jb["src_h"]} --frames {jb["frames"]} '
            f'--res-w {jb["res_w"]} --res-h {jb["res_h"]} '
            f'--ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 '
            f'--chunk {up_mod.REMOTE_VAE_CHUNK} --first-extra {up_mod.REMOTE_VAE_FIRST_EXTRA} --stop-file "$WORK/STOP"',
        ])
    else:
        eff_vae_cards = min(max(up_mod.SEEDVR2_VALID_CARDS), len(clean_jobs))
        manifest_rows = [
            {"input": f"{remote_work}/lat_in_{jb['job_id']}.pt", "out": f"{remote_work}/lat_out_{jb['job_id']}.pt", "seed": int(seed)}
            for jb in clean_jobs
        ]
        manifest_json = up_mod.shlex.quote(up_mod.json.dumps(manifest_rows))
        lines.extend([
            f'EFF_CARDS={eff_vae_cards}',
            f'OMP_PER_CARD=$(( {up_mod.SEEDVR2_HOST_CPU_BUDGET} / EFF_CARDS ))',
            'export OMP_NUM_THREADS="$OMP_PER_CARD" MKL_NUM_THREADS="$OMP_PER_CARD" OPENBLAS_NUM_THREADS="$OMP_PER_CARD"',
            'for c in $(seq 0 $((EFF_CARDS - 1))); do',
            '  mkdir -p "$JIT_DP/c${c}/.cache"',
            f'  if [ -d "$BASE_HOME/{up_mod.REMOTE_JIT_SRC_SUBDIR}" ]; then cp -a --reflink=auto "$BASE_HOME/{up_mod.REMOTE_JIT_SRC_SUBDIR}" "$JIT_DP/c${{c}}/.cache/tt-metal-cache"; fi',
            "done",
            "JOBS=(",
        ])
        for jb in clean_jobs:
            lines.append(f'  "{jb["job_id"]}:{jb["src_w"]}:{jb["src_h"]}:{jb["frames"]}:{jb["res_w"]}:{jb["res_h"]}:{jb["out_name"]}"')
        lines.extend([
            ")",
            'run_vae_phase() {',
            '  local phase="$1"',
            "  PIDS=()",
            '  for c in $(seq 0 $((EFF_CARDS - 1))); do',
            "    (",
            '      local w_home="$JIT_DP/c${c}"',
            '      cd "$w_home"',
            '      idx="$c"',
            '      while [ "$idx" -lt "${#JOBS[@]}" ]; do',
            '        IFS=":" read -r jid sw sh nf rw rh outn <<< "${JOBS[$idx]}"',
            '        if [ "$phase" = "encode" ]; then',
            '          HOME="$w_home" TT_VISIBLE_DEVICES="$c" PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" encode '
            '--input "$WORK/prep_${jid}.pt" --out "$WORK/lat_in_${jid}.pt" --src-w "$sw" --src-h "$sh" --frames "$nf" '
            '--res-w "$rw" --res-h "$rh" --ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk 4 --stop-file "$WORK/STOP_c${c}"',
            "        else",
            '          HOME="$w_home" TT_VISIBLE_DEVICES="$c" PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" decode '
            '--input "$WORK/lat_out_${jid}.pt" --out "$WORK/${outn}" --src-w "$sw" --src-h "$sh" --frames "$nf" '
            f'--res-w "$rw" --res-h "$rh" --ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk {up_mod.REMOTE_VAE_CHUNK} --first-extra {up_mod.REMOTE_VAE_FIRST_EXTRA} --stop-file "$WORK/STOP_c${{c}}"',
            "        fi",
            '        idx=$((idx + EFF_CARDS))',
            "      done",
            '    ) > "$WORK/vae_${phase}_c${c}.log" 2>&1 &',
            "    PIDS+=($!)",
            "  done",
            "  local rc=0",
            '  for c in $(seq 0 $((EFF_CARDS - 1))); do',
            '    if ! wait "${PIDS[$c]}"; then tail -n 30 "$WORK/vae_${phase}_c${c}.log" >&2 || true; rc=1; fi',
            "  done",
            '  PIDS=()',
            '  return "$rc"',
            "}",
            "run_vae_phase encode",
            "wait_refcnt_zero",
            up_mod._seedvr2_sched_hb_line("dit"),
            f'printf "%s\\n" {manifest_json} > "$WORK/tp4_batch.json"',
            f'TT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH="$PY_TP4" "$PY" "$WORK/h3_seedvr2_tp4.py" '
            f'--ckpt {q_ckpt} --pos-emb "$SVR/ckpt/pos_emb.pt" --extra-path "$WORK/extra_deps" '
            f'--batch-manifest "$WORK/tp4_batch.json" '
            f'--weight-dtype {up_mod.shlex.quote(weight_dtype)} --cache-dir "$BASE_HOME/{up_mod.REMOTE_TP4_CACHE_SUBDIR}" '
            f'--seed {int(seed)} --stop-file "$WORK/STOP"{gather_flag}',
            "wait_refcnt_zero",
            up_mod._seedvr2_sched_hb_line("decode"),
            "run_vae_phase decode",
        ])
    lines.extend(up_mod._seedvr2_sched_done_lines())
    lines.append("")
    return "\n".join(lines)


def build_seedvr2_dp_remote_script(up_mod: Any, *, remote_work, jobs, backend, cards, seed, fast_host) -> str:
    """Build hardened 4-card DP remote bash script with per-card CoW JIT caches & single lock/restore cycle."""
    if backend not in up_mod.UPSCALE_BACKENDS or up_mod.UPSCALE_BACKENDS[backend]["kind"] != "seedvr2":
        raise UpscaleError(f"backend {backend!r} is not a SeedVR2 backend")
    if isinstance(cards, bool) or not isinstance(cards, int) or cards not in up_mod.SEEDVR2_VALID_CARDS:
        raise UpscaleError(f"cards must be one of {up_mod.SEEDVR2_VALID_CARDS}, got {cards!r}")
    if not jobs:
        raise UpscaleError("build_seedvr2_dp_remote_script requires at least 1 job")
    up_mod._reject_bad_path_chars(remote_work, "remote_work")

    clean_jobs: list[dict[str, Any]] = []
    for idx, jb in enumerate(jobs):
        jid = str(jb.get("job_id") or f"j{idx}")
        raw_n = str(jb["raw_name"])
        out_n = str(jb["out_name"])
        if not up_mod.SAFE_NAME_RE.fullmatch(jid) or not up_mod.SAFE_NAME_RE.fullmatch(raw_n) or not up_mod.SAFE_NAME_RE.fullmatch(out_n):
            raise UpscaleError(f"unsafe DP job identifier/filename in job {idx}: {jb!r}")
        sw, sh = up_mod.validate_dims(int(jb["src_w"]), int(jb["src_h"]))
        rw, rh = up_mod.validate_dims(int(jb["res_w"]), int(jb["res_h"]))
        nf = int(jb["frames"])
        if nf < 1 or (nf % up_mod.SEEDVR2_FRAME_MOD) != up_mod.SEEDVR2_FRAME_REM:
            raise UpscaleError(f"SeedVR2 job {jid} requires frames == 1 (mod 4), got {nf}")
        clean_jobs.append({"job_id": jid, "raw_name": raw_n, "out_name": out_n, "src_w": sw, "src_h": sh, "res_w": rw, "res_h": rh, "frames": nf})

    meta = up_mod.UPSCALE_BACKENDS[backend]
    variant = meta["variant"]
    ckpt_rel = meta["ckpt_rel"]
    q_work = up_mod.shlex.quote(remote_work)
    q_svr = up_mod.shlex.quote(up_mod.REMOTE_SEEDVR_DIR)
    q_py = up_mod.shlex.quote(up_mod.REMOTE_TTNN_PY)
    q_tmh = up_mod.shlex.quote(up_mod.REMOTE_TT_METAL_HOME)
    q_stack = up_mod.shlex.quote(up_mod.REMOTE_H3_STACK)
    q_ckpt = up_mod.shlex.quote(f"{up_mod.REMOTE_SEEDVR_DIR}/{ckpt_rel}")
    q_reason = up_mod.shlex.quote(f"h3-upscale-{backend}-dp{cards}")
    fast_flags = " --host-dtype bf16 --bucket-gather direct" if fast_host else ""

    lines = [
        "set -euo pipefail",
        f"WORK={q_work}",
        f"SVR={q_svr}",
        f"PY={q_py}",
        'BASE_HOME="$HOME"',
        f'JIT_DP="$BASE_HOME/{up_mod.REMOTE_JIT_DP_SUBDIR}/$(basename "$WORK")"',
        'mkdir -p "$WORK/extra_deps"',
        'for pkg in einops rotary_embedding_torch beartype; do ln -sfn "$SVR/pydeps/$pkg" "$WORK/extra_deps/$pkg"; done',
        'for pkg in omegaconf antlr4 yaml _yaml; do ln -sfn "$SVR/pydeps2/$pkg" "$WORK/extra_deps/$pkg"; done',
        f"export TT_METAL_HOME={q_tmh}",
        "export TT_METAL_LOGGER_LEVEL=WARNING",
        'PY_CLIP="$WORK/extra_deps:$SVR/e2ekit:$SVR/s5a:./tt_metal_src:$HOME/ttm-2610:$HOME/ttm-2610/models"',
        'PY_DIT="./tt_metal_src:$HOME/ttm-2610"',
    ]
    # 1. CPU prep ALL jobs BEFORE checking idle / stopping resident services
    for jb in clean_jobs:
        jid = jb["job_id"]
        lines.append(
            f'PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" prep '
            f'--raw "$WORK/{jb["raw_name"]}" --out "$WORK/prep_{jid}.pt" '
            f'--src-w {jb["src_w"]} --src-h {jb["src_h"]} --frames {jb["frames"]} '
            f'--res-w {jb["res_w"]} --res-h {jb["res_h"]} --expect-size {jb["res_w"]}x{jb["res_h"]}'
        )
    # 2. Strict idle check, lock/stop resident stack, THEN read post-stop MemAvailable for EFF_CARDS
    lines.extend([
        f'q_json=$(curl -sf {up_mod.shlex.quote(up_mod.REMOTE_COMFY_QUEUE_URL)} || echo "{{}}")',
        f'h_json=$(curl -sf {up_mod.shlex.quote(up_mod.REMOTE_IMAGE_HEALTH_URL)} || echo "{{}}")',
        '"$PY" -c \'import json,sys; q=json.loads(sys.argv[1]); h=json.loads(sys.argv[2]); sys.exit(1) if (q.get("queue_running") or q.get("queue_pending") or h.get("busy")) else print("IDLE_CONFIRMED")\' "$q_json" "$h_json"',
        "PIDS=()",
        *up_mod._seedvr2_sched_prelude(),
        "restore() {",
        '  for _pid in "${PIDS[@]}"; do',
        '    pkill -TERM -P "$_pid" 2>/dev/null || true',
        '    kill -TERM "$_pid" 2>/dev/null || true',
        "  done",
        "  wait 2>/dev/null || true",
        '  rm -rf "$JIT_DP" || true',
        "  systemctl --user start h6-card-h3family.service || true",
        f"  for _i in $(seq 1 {up_mod.REMOTE_RESTORE_WAIT_S}); do",
        f'    if [ -f {up_mod.shlex.quote(up_mod.REMOTE_READY_FILE)} ] && curl -sf {up_mod.shlex.quote(up_mod.REMOTE_IMAGE_HEALTH_URL)} | grep -q \'"ok": true\'; then break; fi',
        "    sleep 1",
        "  done",
        up_mod._seedvr2_sched_restore_line(),
        f"  {q_stack} unlock || true",
        "}",
        "trap restore EXIT",
        f"{q_stack} lock {q_reason}",
        up_mod._seedvr2_sched_register_line(
            f"SeedVR2 {backend} DP{cards} ({len(clean_jobs)} clip(s))",
            model=backend.replace("-", "_"),
        ),
        "systemctl --user stop h6-card-h3family.service",
        f"for _i in $(seq 1 {up_mod.REMOTE_STOP_WAIT_S}); do",
        '  [ "$(cat /sys/module/tenstorrent/refcnt 2>/dev/null || echo 0)" = "0" ] && break',
        "  sleep 1",
        "done",
        'AVAIL_GIB=$(awk \'/MemAvailable:/ {print int($2/1048576)}\' /proc/meminfo)',
        f'MEM_CAP=$(( (AVAIL_GIB - {up_mod.SEEDVR2_RAM_RESERVE_GIB}) / {up_mod.SEEDVR2_WORKER_RAM_GIB} ))',
        'if [ "$MEM_CAP" -lt 1 ]; then MEM_CAP=1; fi',
        'EFF_CARDS={min_cards}'.format(min_cards=min(cards, len(clean_jobs))),
        'if [ "$EFF_CARDS" -gt "$MEM_CAP" ]; then EFF_CARDS="$MEM_CAP"; fi',
        f'OMP_PER_CARD=$(( {up_mod.SEEDVR2_HOST_CPU_BUDGET} / EFF_CARDS ))',
        'if [ "$OMP_PER_CARD" -lt 1 ]; then OMP_PER_CARD=1; fi',
        'export OMP_NUM_THREADS="$OMP_PER_CARD" MKL_NUM_THREADS="$OMP_PER_CARD" OPENBLAS_NUM_THREADS="$OMP_PER_CARD"',
        'echo "[dp] avail=${AVAIL_GIB}GiB eff_cards=${EFF_CARDS} omp=${OMP_PER_CARD}"',
        # 3. Seed isolated CoW JIT cache per active card (zero concurrent writer corruption, 100% warm hits)
        'for c in $(seq 0 $((EFF_CARDS - 1))); do',
        '  mkdir -p "$JIT_DP/c${c}/.cache"',
        f'  if [ -d "$BASE_HOME/{up_mod.REMOTE_JIT_SRC_SUBDIR}" ]; then cp -a --reflink=auto "$BASE_HOME/{up_mod.REMOTE_JIT_SRC_SUBDIR}" "$JIT_DP/c${{c}}/.cache/tt-metal-cache"; fi',
        "done",
        # 4. Run job manifest via per-card round-robin worker function
        "run_one_job() {",
        '  local card="$1" jid="$2" sw="$3" sh="$4" nf="$5" rw="$6" rh="$7" outn="$8"',
        '  local w_home="$JIT_DP/c${card}"',
        '  local stopf="$WORK/STOP_c${card}"',
        '  cd "$w_home"',
        '  HOME="$w_home" TT_VISIBLE_DEVICES="$card" PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" encode '
        '--input "$WORK/prep_${jid}.pt" --out "$WORK/lat_in_${jid}.pt" '
        '--src-w "$sw" --src-h "$sh" --frames "$nf" --res-w "$rw" --res-h "$rh" '
        '--ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk 4 --stop-file "$stopf"',
        f'  HOME="$w_home" TT_VISIBLE_DEVICES="$card" PYTHONPATH="$PY_DIT" "$PY" "$SVR/s7b/tools/e2e_dit.py" '
        f'--variant {up_mod.shlex.quote(variant)} --repo "$SVR/SeedVR" --shim "$SVR/s7b/shim" --tools "$SVR/s7b/tools" '
        f'--models "$SVR/s7b/models" --extra-path "$WORK/extra_deps" --ckpt {q_ckpt} --pos-emb "$SVR/ckpt/pos_emb.pt" '
        f'--input "$WORK/lat_in_${{jid}}.pt" --out "$WORK/lat_out_${{jid}}.pt" --seed {int(seed)} --tp 1 '
        f'--gather host --ack-host-gather --mesh-hoist 1{fast_flags} --stop-file "$stopf"',
        '  HOME="$w_home" TT_VISIBLE_DEVICES="$card" PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" decode '
        '--input "$WORK/lat_out_${jid}.pt" --out "$WORK/${outn}" '
        '--src-w "$sw" --src-h "$sh" --frames "$nf" --res-w "$rw" --res-h "$rh" '
        f'--ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk {up_mod.REMOTE_VAE_CHUNK} --first-extra {up_mod.REMOTE_VAE_FIRST_EXTRA} --stop-file "$stopf"',
        "}",
        "JOBS=(",
    ])
    for jb in clean_jobs:
        lines.append(f'  "{jb["job_id"]}:{jb["src_w"]}:{jb["src_h"]}:{jb["frames"]}:{jb["res_w"]}:{jb["res_h"]}:{jb["out_name"]}"')
    lines.extend([
        ")",
        'for c in $(seq 0 $((EFF_CARDS - 1))); do',
        "  (",
        '    idx="$c"',
        '    while [ "$idx" -lt "${#JOBS[@]}" ]; do',
        '      IFS=":" read -r jid sw sh nf rw rh outn <<< "${JOBS[$idx]}"',
        '      run_one_job "$c" "$jid" "$sw" "$sh" "$nf" "$rw" "$rh" "$outn"',
        '      idx=$((idx + EFF_CARDS))',
        "    done",
        '  ) > "$WORK/card_${c}.log" 2>&1 &',
        "  PIDS+=($!)",
        "done",
        "RC=0",
        'for c in $(seq 0 $((EFF_CARDS - 1))); do',
        '  if ! wait "${PIDS[$c]}"; then',
        '    echo "[dp] card ${c} FAILED:" >&2',
        '    tail -n 40 "$WORK/card_${c}.log" >&2 || true',
        "    RC=1",
        "  fi",
        "done",
        'if [ "$RC" = "0" ]; then',
        *[f"  {ln}" for ln in up_mod._seedvr2_sched_done_lines()],
        "fi",
        'exit "$RC"',
        "",
    ])
    return "\n".join(lines)


def build_seedvr2_remote_script(up_mod: Any, *, remote_work, raw_name, src_w, src_h, frames, res_w, res_h, backend, tp, seed, fast_host) -> str:
    """Build hardened remote bash script for host SeedVR2-7B / 3B execution.

    Invariants enforced:
      1. Frames must satisfy `frames % 4 == 1` (R-HLEN-8).
      2. CPU-only `e2e_clip.py prep` runs BEFORE checking/stopping cards.
      3. Strict `:8188/api/queue` + `:8199/health` idle check aborts untouched if busy.
      4. `h3-stack lock` + `trap restore EXIT` guarantees `h6-card-h3family.service` restore & unlock.
      5. Clean `extra_deps` overlay (including `beartype`) avoids shadowing venv `huggingface_hub`.
      6. VAE decode enforces `--chunk 1 --first-extra 0` to avoid the 8.82 GB `--chunk 4` DRAM OOM.
    """
    if backend not in up_mod.UPSCALE_BACKENDS or up_mod.UPSCALE_BACKENDS[backend]["kind"] != "seedvr2":
        raise UpscaleError(f"backend {backend!r} is not a SeedVR2 backend")
    if tp not in up_mod.SEEDVR2_VALID_TP:
        raise UpscaleError(f"tp must be one of {up_mod.SEEDVR2_VALID_TP}, got {tp!r}")
    up_mod.validate_dims(src_w, src_h)
    up_mod.validate_dims(res_w, res_h)
    if frames < 1 or (frames % up_mod.SEEDVR2_FRAME_MOD) != up_mod.SEEDVR2_FRAME_REM:
        raise UpscaleError(f"SeedVR2 requires frames == 1 (mod 4) (R-HLEN-8), got {frames}")
    if not up_mod.SAFE_NAME_RE.fullmatch(raw_name):
        raise UpscaleError(f"unsafe raw filename: {raw_name!r}")
    up_mod._reject_bad_path_chars(remote_work, "remote_work")

    meta = up_mod.UPSCALE_BACKENDS[backend]
    variant = meta["variant"]
    ckpt_rel = meta["ckpt_rel"]
    vis_devs = ",".join(str(i) for i in range(tp))
    q_work = up_mod.shlex.quote(remote_work)
    q_raw = up_mod.shlex.quote(f"{remote_work}/{raw_name}")
    q_svr = up_mod.shlex.quote(up_mod.REMOTE_SEEDVR_DIR)
    q_py = up_mod.shlex.quote(up_mod.REMOTE_TTNN_PY)
    q_tmh = up_mod.shlex.quote(up_mod.REMOTE_TT_METAL_HOME)
    q_stack = up_mod.shlex.quote(up_mod.REMOTE_H3_STACK)
    q_ckpt = up_mod.shlex.quote(f"{up_mod.REMOTE_SEEDVR_DIR}/{ckpt_rel}")
    q_reason = up_mod.shlex.quote(f"h3-upscale-{backend}")
    fast_flags = " --host-dtype bf16 --bucket-gather direct" if fast_host else ""

    return "\n".join([
        "set -euo pipefail",
        f"WORK={q_work}",
        f"SVR={q_svr}",
        f"PY={q_py}",
        'mkdir -p "$WORK/extra_deps"',
        'for pkg in einops rotary_embedding_torch beartype; do ln -sfn "$SVR/pydeps/$pkg" "$WORK/extra_deps/$pkg"; done',
        'for pkg in omegaconf antlr4 yaml _yaml; do ln -sfn "$SVR/pydeps2/$pkg" "$WORK/extra_deps/$pkg"; done',
        f"export TT_METAL_HOME={q_tmh}",
        "export TT_METAL_LOGGER_LEVEL=WARNING",
        'PYTHONPATH="$WORK/extra_deps:$SVR/e2ekit:$SVR/s5a:./tt_metal_src:$HOME/ttm-2610:$HOME/ttm-2610/models" \\',
        f'"$PY" "$SVR/e2ekit/e2e_clip.py" prep --raw {q_raw} --out "$WORK/prep.pt" --src-w {src_w} --src-h {src_h} --frames {frames} --res-w {res_w} --res-h {res_h} --expect-size {res_w}x{res_h}',
        f'q_json=$(curl -sf {up_mod.shlex.quote(up_mod.REMOTE_COMFY_QUEUE_URL)} || echo "{{}}")',
        f'h_json=$(curl -sf {up_mod.shlex.quote(up_mod.REMOTE_IMAGE_HEALTH_URL)} || echo "{{}}")',
        '"$PY" -c \'import json,sys; q=json.loads(sys.argv[1]); h=json.loads(sys.argv[2]); sys.exit(1) if (q.get("queue_running") or q.get("queue_pending") or h.get("busy")) else print("IDLE_CONFIRMED")\' "$q_json" "$h_json"',
        *up_mod._seedvr2_sched_prelude(),
        "restore() {",
        up_mod._seedvr2_sched_restore_line(),
        "  systemctl --user start h6-card-h3family.service || true",
        f"  for _i in $(seq 1 {up_mod.REMOTE_RESTORE_WAIT_S}); do",
        f'    if [ -f {up_mod.shlex.quote(up_mod.REMOTE_READY_FILE)} ] && curl -sf {up_mod.shlex.quote(up_mod.REMOTE_IMAGE_HEALTH_URL)} | grep -q \'"ok": true\'; then break; fi',
        "    sleep 1",
        "  done",
        f"  {q_stack} unlock || true",
        "}",
        "trap restore EXIT",
        f"{q_stack} lock {q_reason}",
        up_mod._seedvr2_sched_register_line(
            f"SeedVR2 {backend} ({frames}f)",
            model=backend.replace("-", "_"),
        ),
        "systemctl --user stop h6-card-h3family.service",
        f"for _i in $(seq 1 {up_mod.REMOTE_STOP_WAIT_S}); do",
        '  [ "$(cat /sys/module/tenstorrent/refcnt 2>/dev/null || echo 0)" = "0" ] && break',
        "  sleep 1",
        "done",
        f"export TT_VISIBLE_DEVICES={up_mod.shlex.quote(vis_devs)}",
        'PYTHONPATH="$WORK/extra_deps:$SVR/e2ekit:$SVR/s5a:./tt_metal_src:$HOME/ttm-2610:$HOME/ttm-2610/models" \\',
        f'"$PY" "$SVR/e2ekit/e2e_clip.py" encode --input "$WORK/prep.pt" --out "$WORK/lat_in.pt" --src-w {src_w} --src-h {src_h} --frames {frames} --res-w {res_w} --res-h {res_h} --ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk 4',
        'PYTHONPATH="./tt_metal_src:$HOME/ttm-2610" \\',
        f'"$PY" "$SVR/s7b/tools/e2e_dit.py" --variant {up_mod.shlex.quote(variant)} --repo "$SVR/SeedVR" --shim "$SVR/s7b/shim" --tools "$SVR/s7b/tools" --models "$SVR/s7b/models" --extra-path "$WORK/extra_deps" --ckpt {q_ckpt} --pos-emb "$SVR/ckpt/pos_emb.pt" --input "$WORK/lat_in.pt" --out "$WORK/lat_out.pt" --seed {int(seed)} --tp {int(tp)} --gather host --ack-host-gather --mesh-hoist 1{fast_flags}',
        'PYTHONPATH="$WORK/extra_deps:$SVR/e2ekit:$SVR/s5a:./tt_metal_src:$HOME/ttm-2610:$HOME/ttm-2610/models" \\',
        up_mod._seedvr2_sched_hb_line("decode"),
        f'"$PY" "$SVR/e2ekit/e2e_clip.py" decode --input "$WORK/lat_out.pt" --out "$WORK/out_sr.rgb24" --src-w {src_w} --src-h {src_h} --frames {frames} --res-w {res_w} --res-h {res_h} --ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk {up_mod.REMOTE_VAE_CHUNK} --first-extra {up_mod.REMOTE_VAE_FIRST_EXTRA}',
        *up_mod._seedvr2_sched_done_lines(),
        "",
    ])
