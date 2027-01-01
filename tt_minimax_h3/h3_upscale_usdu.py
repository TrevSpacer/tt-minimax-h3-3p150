#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_upscale_usdu.py -- Native 4x P150 TT-USDU still (:8199) and TT-USDU-Video (:8197) orchestration."""
from __future__ import annotations

import base64
from pathlib import Path
import sys
import threading
from typing import TYPE_CHECKING, Any
import urllib.error
import urllib.parse
import urllib.request

if TYPE_CHECKING:
    import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import h3_core_io as _core_io  # noqa: E402
from h3_upscale_fusion import UpscaleError  # noqa: E402



def _default_usdu_http_post(up_mod: Any, url, payload, timeout_s) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise UpscaleError(f"unsafe TT-USDU endpoint URL: {url!r}")
    body = up_mod.json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            raw = resp.read(up_mod.USDU_MAX_HTTP_RESP_BYTES + 1)
    except urllib.error.HTTPError as exc:
        try:
            err_txt = exc.read(up_mod.STDERR_TAIL_CHARS).decode("utf-8", errors="replace")
        finally:
            exc.close()
        raise UpscaleError(f"TT-USDU HTTP {exc.code} from {url}: {err_txt}") from exc
    except Exception as exc:
        raise UpscaleError(f"TT-USDU request failed on {url}: {exc}") from exc
    if len(raw) > up_mod.USDU_MAX_HTTP_RESP_BYTES:
        raise UpscaleError(f"TT-USDU response from {url} exceeded {up_mod.USDU_MAX_HTTP_RESP_BYTES} bytes")
    try:
        data = up_mod.json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise UpscaleError(f"invalid JSON from {url}: {exc}") from exc
    if not isinstance(data, dict):
        raise UpscaleError(f"unexpected TT-USDU response payload from {url}")
    return data


def upscale_still_usdu(up_mod: Any, input_path, output_path, *, width, height, denoise, tile_size, tile_padding, prompt, steps, seed, seam_fix, host, image_port, timeout_s, dry_run, http_post_fn) -> dict[str, Any]:
    """Upscale a PNG/JPG/WebP still via host :8199 Rectified-Flow tiled Ultimate SD Upscale (zero CUDA)."""
    from PIL import Image
    import tt_minimax_h3.nodes as usdu_nodes

    if not up_mod.SAFE_HOST_RE.fullmatch(host) or "@" in host:
        raise UpscaleError(f"unsafe TT-USDU host name: {host!r}")
    if isinstance(image_port, bool) or not isinstance(image_port, int) or not (up_mod.USDU_MIN_PORT <= image_port <= up_mod.USDU_MAX_PORT):
        raise UpscaleError(f"image_port must be in [{up_mod.USDU_MIN_PORT}..{up_mod.USDU_MAX_PORT}], got {image_port!r}")
    if isinstance(denoise, bool) or not isinstance(denoise, (int, float)) or not up_mod.math.isfinite(float(denoise)) or not (up_mod.USDU_MIN_DENOISE <= float(denoise) <= up_mod.USDU_MAX_DENOISE):
        raise UpscaleError(f"denoise must be finite in [{up_mod.USDU_MIN_DENOISE}..{up_mod.USDU_MAX_DENOISE}], got {denoise!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or not (up_mod.USDU_MIN_STEPS <= steps <= up_mod.USDU_MAX_STEPS):
        raise UpscaleError(f"steps must be in [{up_mod.USDU_MIN_STEPS}..{up_mod.USDU_MAX_STEPS}], got {steps!r}")
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
        raise UpscaleError(f"TT-USDU size must be integers, got {width!r}x{height!r}")
    if width < up_mod.USDU_CANVAS_ALIGN or height < up_mod.USDU_CANVAS_ALIGN or width > up_mod.USDU_MAX_DIM_PX or height > up_mod.USDU_MAX_DIM_PX or (width % up_mod.USDU_CANVAS_ALIGN) != 0 or (height % up_mod.USDU_CANVAS_ALIGN) != 0:
        raise UpscaleError(f"TT-USDU output size must be multiples of {up_mod.USDU_CANVAS_ALIGN} in [{up_mod.USDU_CANVAS_ALIGN}..{up_mod.USDU_MAX_DIM_PX}], got {width}x{height}")
    clean_prompt = str(prompt or "").strip()
    if not clean_prompt:
        raise UpscaleError("TT-USDU requires a non-empty --prompt")

    in_p, out_p = up_mod.validate_upscale_paths(input_path, output_path, master_ffv1=False)
    try:
        tiles = usdu_nodes.plan_usdu_tiles(width, height, tile_size=tile_size, tile_padding=tile_padding, seam_fix=seam_fix)
    except ValueError as exc:
        raise UpscaleError(str(exc)) from exc

    endpoint = f"http://{host}:{image_port}/v1/images/edits"
    plan_info: dict[str, Any] = {
        "input": str(in_p),
        "output": str(out_p),
        "backend": "tt-usdu",
        "width": width,
        "height": height,
        "denoise": float(denoise),
        "tile_size": int(tile_size),
        "tile_padding": int(tile_padding),
        "steps": int(steps),
        "seed": int(seed),
        "seam_fix": bool(seam_fix),
        "tiles": len(tiles),
        "endpoint": endpoint,
        "dry_run": bool(dry_run),
    }
    if dry_run:
        plan_info["ok"] = True
        return plan_info

    t0 = up_mod.time.monotonic()
    post_fn = http_post_fn if http_post_fn is not None else up_mod._default_usdu_http_post
    with Image.open(in_p) as src_im:
        src_w, src_h = src_im.size
        if src_w <= 0 or src_h <= 0 or (src_w * src_h) > up_mod.USDU_MAX_INPUT_PIXELS:
            raise UpscaleError(f"input image {src_w}x{src_h} exceeds max {up_mod.USDU_MAX_INPUT_PIXELS} pixels")
        src_rgb = src_im.convert("RGB")
        base_rgb = up_mod.np.asarray(src_rgb.resize((width, height), Image.Resampling.LANCZOS), dtype=up_mod.np.uint8)

    usdu_tag = f"usdu_{up_mod.os.urandom(up_mod.USDU_TAG_RAND_BYTES).hex()}"

    def _post_tile(spec: dict[str, Any], canvas_rgb: np.ndarray, tile_den: float, tile_seed: int) -> np.ndarray:
        x, y, tw, th = int(spec["x"]), int(spec["y"]), int(spec["w"]), int(spec["h"])
        crop = canvas_rgb[y : y + th, x : x + tw]
        png_bytes = usdu_nodes._encode_usdu_tile_png_bytes(crop)
        payload = {
            "prompt": clean_prompt,
            "model": "tt_usdu_stills",
            "batch_id": usdu_tag,
            "atomic_group": usdu_tag,
            "init_image_b64": base64.b64encode(png_bytes).decode("ascii"),
            "denoise": float(tile_den),
            "size": f"{tw}x{th}",
            "min_generation_area": int(tw * th),
            "num_inference_steps": int(steps),
            "seed": int(tile_seed) % up_mod.USDU_SEED_MODULUS,
        }
        resp = post_fn(endpoint, payload, int(timeout_s))
        data = resp.get("data") or []
        if not data or "b64_json" not in data[0]:
            raise UpscaleError(f"TT-USDU tile response missing data[0].b64_json: {resp}")
        try:
            return usdu_nodes._decode_usdu_tile_b64(str(data[0]["b64_json"]), tw, th)
        except ValueError as exc:
            raise UpscaleError(str(exc)) from exc

    grid_specs = [t for t in tiles if t["pass"] == "grid"]
    seam_specs = [t for t in tiles if t["pass"] == "seam"]
    grid_pairs = [(sp, _post_tile(sp, base_rgb, float(denoise), int(seed) + idx)) for idx, sp in enumerate(grid_specs)]
    merged = usdu_nodes.blend_usdu_tiles(width, height, grid_pairs, feather_px=tile_padding)
    if seam_specs:
        seam_den = max(up_mod.USDU_MIN_DENOISE, round(float(denoise) * up_mod.USDU_SEAM_DENOISE_RATIO, up_mod.USDU_ROUND_DIGITS))
        seam_pairs = [
            (sp, _post_tile(sp, merged, seam_den, int(seed) + len(grid_specs) + idx))
            for idx, sp in enumerate(seam_specs)
        ]
        merged = usdu_nodes._composite_seam_tiles(merged, seam_pairs, feather_px=tile_padding)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_p.suffix or ".png"
    if suffix.lower() == ".png":
        _core_io.write_bytes_atomic(
            out_p,
            usdu_nodes._encode_usdu_tile_png_bytes(merged),
            mode=_core_io.SHARED_FILE_MODE,
        )
    else:
        tmp_out = out_p.with_name(f".{out_p.stem}.tmp_{up_mod.os.getpid()}{suffix}")
        try:
            Image.fromarray(merged, mode="RGB").save(tmp_out)
            up_mod.os.replace(tmp_out, out_p)
        except BaseException:
            tmp_out.unlink(missing_ok=True)
            raise

    return {
        **plan_info,
        "src_width": src_w,
        "src_height": src_h,
        "md5": up_mod._md5_file(out_p),
        "elapsed_s": round(up_mod.time.monotonic() - t0, up_mod.USDU_ROUND_DIGITS),
        "ok": True,
    }


def _build_vusdu_remote_submit_py(up_mod: Any, gateway_url, timeout_s) -> str:
    max_resp = int(up_mod.VUSDU_MAX_RESP_BYTES)
    return (
        "import json, re, sys, time, urllib.error, urllib.request\n"
        f"base = {gateway_url!r}.rstrip('/')\n"
        "def _open_read(req_or_url, timeout, limit=None):\n"
        "    try:\n"
        "        with urllib.request.urlopen(req_or_url, timeout=timeout) as r:\n"
        "            return r.read() if limit is None else r.read(limit)\n"
        "    except urllib.error.HTTPError as exc:\n"
        "        try:\n"
        "            raise\n"
        "        finally:\n"
        "            exc.close()\n"
        "req_bytes = sys.stdin.buffer.read()\n"
        "req = urllib.request.Request(base + '/jobs', data=req_bytes, headers={'Content-Type': 'application/json'}, method='POST')\n"
        "job = json.loads(_open_read(req, 60, 65536).decode('utf-8'))\n"
        "jid = str(job.get('job_id', ''))\n"
        "if not re.fullmatch(r'[0-9a-f]{12}', jid):\n"
        "    raise SystemExit(f'invalid job_id from gateway: {jid!r}')\n"
        f"deadline = time.monotonic() + {int(timeout_s)}\n"
        "while True:\n"
        "    if time.monotonic() > deadline:\n"
        "        try:\n"
        "            creq = urllib.request.Request(base + '/jobs/' + jid + '/cancel', data=b'{}', headers={'Content-Type': 'application/json'}, method='POST')\n"
        "            with urllib.request.urlopen(creq, timeout=10) as _cr:\n"
        "                pass\n"
        "        except urllib.error.HTTPError as exc:\n"
        "            try:\n"
        "                pass\n"
        "            finally:\n"
        "                exc.close()\n"
        "        except Exception:\n"
        "            pass\n"
        "        raise SystemExit(f'video_usdu job {jid} timed out')\n"
        "    st = json.loads(_open_read(base + '/jobs/' + jid, 30, 65536).decode('utf-8'))\n"
        "    state = st.get('status') or st.get('state')\n"
        "    if state == 'done':\n"
        "        break\n"
        "    if state in ('failed', 'cancelled', 'error'):\n"
        "        raise SystemExit(f'video_usdu job {jid} {state}: {st.get(\"error\")}')\n"
        "    time.sleep(0.5)\n"
        f"out_bytes = _open_read(base + '/jobs/' + jid + '/result', 120, {max_resp} + 1)\n"
        f"if len(out_bytes) > {max_resp}:\n"
        f"    raise SystemExit(f'video_usdu result exceeded {max_resp} B limit')\n"
        "sys.stdout.buffer.write(out_bytes)\n"
    )


def build_stream_copy_remux_argv(up_mod: Any, video_src, audio_src, out_path, *, audio_codec) -> list[str]:
    """Build zero-reencode ffmpeg remux argv copying host CRF-14 video + compatible original audio."""
    argv = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
        "-i", str(video_src),
    ]
    if audio_src is not None:
        argv.extend(["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a:0?"])
    else:
        argv.extend(["-map", "0:v:0", "-an"])
    ac_clean = str(audio_codec or "").strip().lower() or None
    a_args = (
        (["-c:a", "copy"] if (ac_clean is None or ac_clean in up_mod.MP4_SAFE_AUDIO_CODECS) else ["-c:a", "aac", "-b:a", "192k"])
        if audio_src is not None
        else []
    )
    argv.extend([
        "-c:v", "copy",
        *a_args,
        "-movflags", "+faststart",
        str(out_path),
    ])
    return argv


def upscale_video_usdu(up_mod: Any, input_path, output_path, *, width, height, fusion, bit_depth, crf, grain_sigma, master_ffv1, tile_w, tile_h, tile_padding, denoise, steps, cfg_video, shift_video, prompt, profile, seed, seam_fix, host, scheduler_url, batch_id, qc_gate, dry_run) -> dict[str, Any]:
    """Upscale a MiniMax-H3 video via resident 4x P150 3D Video-DiT USDU :8197 (zero service stop)."""
    import tt_minimax_h3.video_usdu as vusdu

    clean_batch_id: str | None = None
    if batch_id is not None and str(batch_id) != "":
        if not isinstance(batch_id, str) or not up_mod.SAFE_BATCH_TAG_RE.fullmatch(batch_id.strip()):
            raise UpscaleError(f"invalid batch_id: {batch_id!r}")
        clean_batch_id = batch_id.strip()

    eff_fusion = fusion or str(up_mod.UPSCALE_BACKENDS["tt-usdu-video"]["default_fusion"])
    if eff_fusion not in up_mod.FUSION_MODES:
        raise UpscaleError(f"unknown fusion {eff_fusion!r}; expected one of {sorted(up_mod.FUSION_MODES)}")
    if not up_mod.SAFE_HOST_RE.fullmatch(host):
        raise UpscaleError(f"unsafe remote host name: {host!r}")
    parsed_gw = urllib.parse.urlparse(str(scheduler_url or up_mod.DEFAULT_SCHEDULER_URL).strip())
    if parsed_gw.scheme != "http" or parsed_gw.hostname not in ("127.0.0.1", "localhost"):
        raise UpscaleError(f"scheduler_url must be a loopback http:// URL, got {scheduler_url!r}")
    if isinstance(denoise, bool) or not up_mod.math.isfinite(float(denoise)) or not (up_mod.VUSDU_MIN_DENOISE <= float(denoise) <= up_mod.VUSDU_MAX_DENOISE):
        raise UpscaleError(f"tt-usdu-video denoise must be in [{up_mod.VUSDU_MIN_DENOISE}..{up_mod.VUSDU_MAX_DENOISE}], got {denoise!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or not (up_mod.VUSDU_MIN_STEPS <= steps <= up_mod.VUSDU_MAX_STEPS):
        raise UpscaleError(f"tt-usdu-video steps must be in [{up_mod.VUSDU_MIN_STEPS}..{up_mod.VUSDU_MAX_STEPS}], got {steps!r}")
    if isinstance(cfg_video, bool) or not up_mod.math.isfinite(float(cfg_video)) or not (up_mod.VUSDU_MIN_CFG_VIDEO <= float(cfg_video) <= up_mod.VUSDU_MAX_CFG_VIDEO):
        raise UpscaleError(f"cfg_video must be in [{up_mod.VUSDU_MIN_CFG_VIDEO}..{up_mod.VUSDU_MAX_CFG_VIDEO}], got {cfg_video!r}")
    if isinstance(shift_video, bool) or not up_mod.math.isfinite(float(shift_video)) or not (up_mod.VUSDU_MIN_SHIFT_VIDEO <= float(shift_video) <= up_mod.VUSDU_MAX_SHIFT_VIDEO):
        raise UpscaleError(f"shift_video must be in [{up_mod.VUSDU_MIN_SHIFT_VIDEO}..{up_mod.VUSDU_MAX_SHIFT_VIDEO}], got {shift_video!r}")

    in_p, out_p = up_mod.validate_upscale_paths(input_path, output_path, master_ffv1=master_ffv1)
    try:
        tiles = vusdu.plan_video_usdu_tiles(width, height, tile_w=tile_w, tile_h=tile_h, tile_padding=tile_padding, seam_fix=seam_fix)
    except vusdu.VideoUSDUError as exc:
        raise UpscaleError(str(exc)) from exc
    meta = up_mod.probe_video_meta(in_p)
    clean_prompt = str(prompt or vusdu.DEFAULT_PROMPT).strip() or vusdu.DEFAULT_PROMPT

    plan_info: dict[str, Any] = {
        "input": str(in_p),
        "output": str(out_p),
        "backend": "tt-usdu-video",
        "fusion": eff_fusion,
        "profile": str(profile),
        "src_width": meta["width"],
        "src_height": meta["height"],
        "width": width,
        "height": height,
        "frames": meta["frames"],
        "fps": round(float(meta["fps"]), up_mod.FPS_ROUND_DIGITS),
        "has_audio": bool(meta["has_audio"]),
        "tile_w": int(tiles[0]["w"]),
        "tile_h": int(tiles[0]["h"]),
        "tile_padding": int(tile_padding),
        "tiles": len(tiles),
        "denoise": float(denoise),
        "steps": int(steps),
        "cfg_video": float(cfg_video),
        "shift_video": float(shift_video),
        "seam_fix": bool(seam_fix),
        "seed": int(seed),
        "host": host,
        "scheduler_url": str(scheduler_url),
        **({"batch_id": clean_batch_id} if clean_batch_id is not None else {}),
        "dry_run": bool(dry_run),
    }
    if dry_run:
        plan_info["ok"] = True
        return plan_info

    in_size = in_p.stat().st_size
    if in_size > up_mod.VUSDU_MAX_INPUT_BYTES:
        raise UpscaleError(f"input clip {in_p.name} ({in_size} B) exceeds :8197 limit {up_mod.VUSDU_MAX_INPUT_BYTES} B")
    src_bytes = in_p.read_bytes()

    payload = {
        "mode": "video_usdu",
        "profile": str(profile),
        "width": int(width),
        "height": int(height),
        "length": int(meta["frames"]),
        "tile_w": int(tile_w),
        "tile_h": int(tile_h),
        "tile_padding": int(tile_padding),
        "denoise": float(denoise),
        "steps": int(steps),
        "cfg_video": float(cfg_video),
        "shift_video": float(shift_video),
        "seam_fix": bool(seam_fix),
        "seed": int(seed),
        "positive_prompt": clean_prompt,
        "quality_gate": False,
        **({"batch_id": clean_batch_id} if clean_batch_id is not None else {}),
        "source_video_b64": base64.b64encode(src_bytes).decode("ascii"),
    }
    t0 = up_mod.time.monotonic()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_p.suffix or ".mp4"
    tid = threading.get_ident()
    tmp_out = out_p.with_name(f".{out_p.stem}.tmp_{up_mod.os.getpid()}_{tid}{suffix}")
    if tmp_out.is_symlink():
        raise UpscaleError(f"refusing symlink temp output path: {tmp_out}")
    rep_p = out_p.with_suffix(".report.json")
    if rep_p.is_symlink():
        raise UpscaleError(f"refusing symlink report path: {rep_p}")


    try:
        py_src = up_mod._build_vusdu_remote_submit_py(str(scheduler_url), up_mod.VUSDU_REMOTE_TIMEOUT_S)
        py_b64 = base64.b64encode(py_src.encode("utf-8")).decode("ascii")
        remote_cmd = f"python3 -c 'import base64; exec(base64.b64decode(\"{py_b64}\"))'"
        proc = up_mod.subprocess.run(
            ["ssh", "--", host, remote_cmd],
            input=up_mod.json.dumps(payload).encode("utf-8"),
            capture_output=True,
            timeout=up_mod.VUSDU_REMOTE_TIMEOUT_S + up_mod.PROBE_TIMEOUT_S,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise UpscaleError(
                f"remote tt-usdu-video failed on {host} (rc={proc.returncode}): {proc.stderr.decode('utf-8', errors='replace')[-up_mod.STDERR_TAIL_CHARS:]}"
            )
        ret = proc.stdout
        valid_magic = (
            (len(ret) >= up_mod.VUSDU_MAGIC_MIN_BYTES and ret[up_mod.VUSDU_MAGIC_FOURCC_START:up_mod.VUSDU_MAGIC_FOURCC_END] == b"ftyp")
            or ret.startswith(b"\x1a\x45\xdf\xa3")
            or (
                len(ret) >= up_mod.VUSDU_MAGIC_MIN_BYTES
                and ret[:up_mod.VUSDU_MAGIC_FOURCC_START] == b"RIFF"
                and ret[up_mod.VUSDU_MAGIC_FOURCC_END:up_mod.VUSDU_MAGIC_MIN_BYTES] == b"AVI "
            )
        )
        if not valid_magic:
            raise UpscaleError(f"remote tt-usdu-video returned non-video payload ({len(ret)} B)")
        is_mp4_payload = len(ret) >= up_mod.VUSDU_MAGIC_MIN_BYTES and ret[up_mod.VUSDU_MAGIC_FOURCC_START:up_mod.VUSDU_MAGIC_FOURCC_END] == b"ftyp"
        use_stream_copy = eff_fusion == "raw" and not master_ffv1 and is_mp4_payload and out_p.suffix.lower() == ".mp4"
        with up_mod.tempfile.TemporaryDirectory(prefix=".h3_vusdu_", dir=str(out_p.parent)) as tdir:
            srv_mp4 = Path(tdir) / "srv_vusdu.mp4"
            srv_mp4.write_bytes(ret)
            if use_stream_copy:
                argv_rmx = up_mod.build_stream_copy_remux_argv(
                    srv_mp4,
                    in_p if meta["has_audio"] else None,
                    tmp_out,
                    audio_codec=meta.get("audio_codec"),
                )
                up_mod.subprocess.run(argv_rmx, stdin=up_mod.subprocess.DEVNULL, check=True, timeout=up_mod.ENCODE_TIMEOUT_S)
            else:
                srv_raw = Path(tdir) / "srv_vusdu.rgb24"
                up_mod.subprocess.run(
                    ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(srv_mp4),
                     "-f", "rawvideo", "-pix_fmt", "rgb24", str(srv_raw)],
                    stdin=up_mod.subprocess.DEVNULL, check=True, timeout=up_mod.ENCODE_TIMEOUT_S,
                )
                up_mod.fuse_video_files(
                    in_p, srv_raw, tmp_out,
                    width=width, height=height, fps=float(meta["fps"]), frames=int(meta["frames"]),
                    audio_source=in_p if meta["has_audio"] else None,
                    fusion=eff_fusion, bit_depth=bit_depth, crf=crf,
                    grain_sigma=grain_sigma if eff_fusion != "raw" else 0.0,
                    master_ffv1=master_ffv1,
                )

        out_meta = up_mod.probe_video_meta(tmp_out)
        if meta["has_audio"] and not out_meta["has_audio"]:
            raise UpscaleError("audio stream dropped during tt-usdu-video upscale")
        fg_dict: dict[str, Any] | None = None
        ag_dict: dict[str, Any] | None = None
        qc_ok = True
        if qc_gate:
            fg_dict, ag_dict = up_mod._run_qc_gates(
                tmp_out, expect_audio=bool(meta["has_audio"]), expected_sample_rate=meta.get("audio_sample_rate")
            )
            qc_ok = bool(fg_dict.get("passed")) and (ag_dict is None or bool(ag_dict.get("passed")))
        report = {
            **plan_info,
            "stream_copy_remux": bool(use_stream_copy),
            "md5": up_mod._md5_file(tmp_out),
            "out_frames": out_meta["frames"],
            "elapsed_s": round(up_mod.time.monotonic() - t0, up_mod.USDU_ROUND_DIGITS),
            "frame_gate": fg_dict,
            "audio_gate": ag_dict,
            "ok": bool(qc_ok),
        }
        _core_io.write_json_atomic(rep_p, report, mode=_core_io.SHARED_FILE_MODE, indent=2, trailing_newline=True, fsync=True)
        if not qc_ok:
            raise UpscaleError(f"QC gate failed on {out_p}; see {rep_p}")
        up_mod.os.replace(tmp_out, out_p)
        return report
    except BaseException:
        try:
            if tmp_out.exists():
                tmp_out.unlink()
        except OSError:
            pass
        raise
