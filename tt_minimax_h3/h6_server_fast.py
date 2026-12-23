# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""Drop-in native ttnn 0.81.1 resident card server for MiniMax H3 on 2x Blackhole P150 (TT_VISIBLE_DEVICES=0,1).

Protocol-compatible with h6_server.py / h6_nodes.py / h6_submit.py:
  - Unix domain socket framing: 4-byte uint32 JSON header len, 8-byte uint64 payload len, JSON header, payload
  - Supports ops: ctx, octx, run (raw, pickle, oncard final/both), vae, vae_batch (DP=2), vae_encode_batch (DP=2), set_profile, stat, stop
  - Control files alongside <sock>: <stem>.stop (clean release), <stem>.profile (pristine|pristine_bf16)
  - Optional --heartbeat driver-liveness watchdog + clean SIGTERM/SIGINT device close
"""

from __future__ import annotations

import argparse
import io
import json
import os
import selectors
import signal
import socket
import struct
import time

import torch

from h6_stack_fast import (
    CTX_CACHE_MAX,
    DEFAULT_RS_NUM_LINKS,
    ONCARD_MODES,
    PROFILES,
    H3FastStack,
)
from h7_vae_enc_fast import H3FastVAEEncoder
from h7_vae_fast import H3FastVAEDecoder

HDR_LEN_STRUCT = "<I"
BLOB_LEN_STRUCT = "<Q"
HDR_LEN_BYTES = 4
BLOB_LEN_BYTES = 8
RAW_ALIGN_BYTES = 64
SOCKET_TIMEOUT_S = 5.0
SERVER_TORCH_CPU_THREADS = 8
FRAME_READ_TIMEOUT_S = 60.0
MAX_HDR_BYTES = 16 * 1024 * 1024
MAX_BLOB_BYTES = 8 * 1024 * 1024 * 1024
SOCKET_PERMS = 0o777
DEFAULT_HEARTBEAT_TIMEOUT_S = 60.0
DEFAULT_HEARTBEAT_GRACE_S = 180.0
DEFAULT_BLOCKS = 50
DEFAULT_TP = 2
SOCKET_BACKLOG = 4
ROUND_SEAM_DIGITS = 4
ROUND_SUMMARY_DIGITS = 3
GIB_DIV = 2**30


def _send(sock: socket.socket, header: dict, blob: bytes = b"") -> None:
    hb = json.dumps(header).encode()
    sock.sendall(struct.pack(HDR_LEN_STRUCT, len(hb)) + struct.pack(BLOB_LEN_STRUCT, len(blob)) + hb)
    if blob:
        sock.sendall(blob)


def _recvn(sock: socket.socket, n: int, allow_idle_timeout: bool = False) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        try:
            k = sock.recv_into(mv[got:], n - got)
        except socket.timeout:
            if allow_idle_timeout and got == 0:
                raise
            raise ConnectionError(f"partial frame read timed out ({got}/{n} bytes)") from None
        if not k:
            raise EOFError("peer closed")
        got += k
    return bytes(buf)


def _recvn_into(sock: socket.socket, n: int) -> torch.Tensor:
    buf = torch.empty(n, dtype=torch.uint8)
    mv = memoryview(buf.numpy())
    got = 0
    while got < n:
        try:
            k = sock.recv_into(mv[got:], n - got)
        except socket.timeout:
            raise ConnectionError(f"partial frame body timed out ({got}/{n} bytes)") from None
        if not k:
            raise EOFError("peer closed")
        got += k
    return buf


def _recv(sock: socket.socket):
    """Receive one framed message matching h6_nodes._Card wire format: <u32 hdr_len><u64 blob_len><hdr><blob>."""
    t0 = time.perf_counter()
    h4 = _recvn(sock, HDR_LEN_BYTES, allow_idle_timeout=True)
    t1 = time.perf_counter()
    prev_to = sock.gettimeout()
    sock.settimeout(FRAME_READ_TIMEOUT_S)
    try:
        hl = struct.unpack(HDR_LEN_STRUCT, h4)[0]
        if hl == 0 or hl > MAX_HDR_BYTES:
            raise ValueError(f"invalid frame header length {hl}")
        bl = struct.unpack(BLOB_LEN_STRUCT, _recvn(sock, BLOB_LEN_BYTES))[0]
        if bl > MAX_BLOB_BYTES:
            raise ValueError(f"invalid frame blob length {bl}")
        h = json.loads(_recvn(sock, hl))
        if bl == 0:
            blob = b""
        elif h.get("raw"):
            blob = _recvn_into(sock, bl)
        else:
            blob = _recvn(sock, bl)
    finally:
        sock.settimeout(prev_to)
    t2 = time.perf_counter()
    return h, blob, t1 - t0, t2 - t1


def _blob_of(d: dict) -> bytes:
    b = io.BytesIO()
    torch.save(d, b)
    return b.getvalue()


def _send_raw(sock: socket.socket, header: dict, tensors: dict[str, torch.Tensor]) -> int:
    """Zero-copy raw tensor frame matching h6_nodes._Card._send_raw (64-byte aligned uint8 views)."""
    tensors = {k: t.detach().contiguous() for k, t in tensors.items()}
    spec = []
    off = 0
    for k, t in tensors.items():
        nb = t.numel() * t.element_size()
        spec.append([k, str(t.dtype).replace("torch.", ""), list(t.shape), off, nb])
        off += -(-nb // RAW_ALIGN_BYTES) * RAW_ALIGN_BYTES
    hb = json.dumps(dict(header, raw=spec)).encode()
    sock.sendall(struct.pack(HDR_LEN_STRUCT, len(hb)) + struct.pack(BLOB_LEN_STRUCT, off) + hb)
    for (_, _, _, _, nb), t in zip(spec, tensors.values()):
        if nb:
            sock.sendall(t.reshape(-1).view(torch.uint8).numpy())
        pad = -nb % RAW_ALIGN_BYTES
        if pad:
            sock.sendall(bytes(pad))
    return off


def _raw_views(spec: list, buf: torch.Tensor) -> dict[str, torch.Tensor]:
    """Reconstruct zero-copy tensor views matching h6_nodes._Card._raw_views."""
    out = {}
    for k, dt_name, shape, off, nb in spec:
        dt = getattr(torch, dt_name)
        out[k] = buf[off : off + nb].view(dt).reshape(shape) if nb else torch.empty(shape, dtype=dt)
    return out


def _atomic_write_json(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="MiniMax H3 native ttnn 0.81.1 Blackhole P150 card server")
    ap.add_argument("--ckpt", default=os.environ.get("H3_DIT_CKPT", "models/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors"))
    ap.add_argument("--vae-ckpt", default=os.environ.get("H3_VAE_CKPT", "models/vae/minimax_h3_video_vae_fp16.safetensors"))
    ap.add_argument("--sock", default=os.environ.get("H3_H6_SOCK", "/tmp/tt_minimax_h3_h6.sock"))
    ap.add_argument("--ready", default=os.environ.get("H3_READY_FILE", "/tmp/tt_minimax_h3_h6.ready"))
    ap.add_argument("--stats", default=os.environ.get("H3_STATS_FILE", "/tmp/tt_minimax_h3_stats.json"))
    ap.add_argument("--profile", default=os.environ.get("H6_PROFILE", "pristine"), choices=list(PROFILES))
    ap.add_argument("--oncard", default=os.environ.get("H6_ONCARD_SRV", "both"), choices=list(ONCARD_MODES))
    ap.add_argument("--tp", type=int, default=DEFAULT_TP)
    ap.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS)
    ap.add_argument("--num-links", type=int, default=DEFAULT_RS_NUM_LINKS)
    ap.add_argument("--sdpa-q-chunk", type=int, default=None)
    ap.add_argument("--sdpa-k-chunk", type=int, default=None)
    ap.add_argument("--no-vae", action="store_true")
    ap.add_argument("--no-vae-enc", action="store_true")
    ap.add_argument("--heartbeat", default=None)
    ap.add_argument("--heartbeat-timeout", type=float, default=DEFAULT_HEARTBEAT_TIMEOUT_S)
    ap.add_argument("--heartbeat-grace", type=float, default=DEFAULT_HEARTBEAT_GRACE_S)
    a = ap.parse_args()
    torch.set_num_threads(SERVER_TORCH_CPU_THREADS)

    stop_flag = [False]

    def _on_sig(signum, _frame):
        print(f"[h6-fast] signal {signum} received; draining and closing cleanly", flush=True)
        stop_flag[0] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    os.makedirs(os.path.dirname(os.path.abspath(a.sock)), exist_ok=True)
    for p in (a.sock, a.ready):
        if os.path.exists(p):
            os.unlink(p)

    t0 = time.perf_counter()
    print(f"[h6-fast] loading 50-block H3 DiT ({a.profile}) from {a.ckpt} ...", flush=True)
    eng = H3FastStack(
        a.ckpt,
        tp=a.tp,
        blocks=a.blocks,
        profile=a.profile,
        oncard=a.oncard,
        rs_num_links=a.num_links,
        sdpa_q_chunk=a.sdpa_q_chunk,
        sdpa_k_chunk=a.sdpa_k_chunk,
    )
    vae = None
    vae_enc = None
    if not a.no_vae:
        print(f"[h6-fast] loading 36-block DP=2 Video VAE Decoder from {a.vae_ckpt} ...", flush=True)
        vae = H3FastVAEDecoder(a.vae_ckpt, mesh=eng.mesh)
        if not a.no_vae_enc:
            print(f"[h6-fast] loading DP=2 Video VAE Encoder (1f+17f) from {a.vae_ckpt} ...", flush=True)
            vae_enc = H3FastVAEEncoder(a.vae_ckpt, mesh=eng.mesh, load_video_encoder=True)
    load_s = time.perf_counter() - t0
    dram_free_mib = eng.dram_free_mib()
    print(
        f"[h6-fast] READY in {load_s:.1f}s | profile={eng.profile} | "
        f"vae_dec={'DP=2' if vae else 'off'} | vae_enc={'DP=2(1f+17f)' if vae_enc else 'off'} | "
        f"DRAM free/card={dram_free_mib:.0f} MiB",
        flush=True,
    )

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(a.sock)
    os.chmod(a.sock, SOCKET_PERMS)
    srv.listen(SOCKET_BACKLOG)
    srv.settimeout(SOCKET_TIMEOUT_S)

    ready_info = {
        "engine": "h6_stack_fast_081",
        "load_s": round(load_s, 2),
        "tp": a.tp,
        "blocks": a.blocks,
        "profile": eng.profile,
        "ckpt": a.ckpt,
        "vae": "dp2_bf16" if vae else None,
        "vae_enc": "dp2_bf16_1f_17f" if vae_enc else None,
        "dram_free_mib_per_card": round(dram_free_mib, 1),
        "wire": eng.wire,
        "frame": "raw",
        "oncard": eng.oc_level,
        "token_refiner": bool(eng.tr_w),
    }
    _atomic_write_json(a.ready, ready_info)
    print(f"[h6-fast] listening on {a.sock}", flush=True)

    stem = os.path.splitext(a.sock)[0]
    stop_file = stem + ".stop"
    profile_file = stem + ".profile"
    profile_out = stem + "_profile.json"
    for f in (stop_file, profile_file, profile_out):
        if os.path.exists(f):
            os.unlink(f)

    hb_t0 = [time.time()]
    hb_seen = [False]

    def _heartbeat_dead() -> bool:
        if not a.heartbeat:
            return False
        try:
            age = time.time() - os.stat(a.heartbeat).st_mtime
        except FileNotFoundError:
            if hb_seen[0]:
                return (time.time() - hb_t0[0]) > a.heartbeat_timeout
            return (time.time() - hb_t0[0]) > a.heartbeat_grace
        hb_seen[0] = True
        hb_t0[0] = time.time()
        return age > a.heartbeat_timeout

    def _poll_control() -> bool:
        if stop_flag[0]:
            return True
        if os.path.exists(stop_file):
            os.unlink(stop_file)
            print("[h6-fast] stop file seen; releasing", flush=True)
            return True
        if _heartbeat_dead():
            print("[h6-fast] heartbeat stale; releasing", flush=True)
            return True
        if os.path.exists(profile_file):
            want = (open(profile_file).read() or "").strip()
            os.unlink(profile_file)
            prev = eng.profile
            try:
                eng.set_profile(want)
                ready_info["profile"] = eng.profile
                _atomic_write_json(a.ready, ready_info)
                ack = {"ok": True, "previous": prev, "applied": eng.profile}
            except ValueError as exc:
                ack = {"ok": False, "previous": prev, "applied": eng.profile, "error": str(exc)}
            _atomic_write_json(profile_out, ack)
            print(f"[h6-fast] profile switch: {json.dumps(ack)}", flush=True)
        return False

    steps, tot_dit_s = 0, 0.0
    v_tiles, tot_vae_s = 0, 0.0
    e_tiles, tot_enc_s = 0, 0.0
    seam = []
    sel = selectors.DefaultSelector()
    sel.register(srv, selectors.EVENT_READ, data="accept")
    clients: set[socket.socket] = set()

    def _drop_client(c: socket.socket) -> None:
        clients.discard(c)
        try:
            sel.unregister(c)
        except (KeyError, ValueError):
            pass
        try:
            c.close()
        except OSError:
            pass
        print("[h6-fast] client disconnected; ready for next", flush=True)

    try:
        while not _poll_control():
            events = sel.select(timeout=SOCKET_TIMEOUT_S)
            if not events:
                continue
            for key, _mask in events:
                if key.data == "accept":
                    try:
                        conn, _ = srv.accept()
                    except OSError:
                        continue
                    conn.settimeout(SOCKET_TIMEOUT_S)
                    clients.add(conn)
                    sel.register(conn, selectors.EVENT_READ, data="client")
                    continue

                conn = key.fileobj
                assert isinstance(conn, socket.socket)
                try:
                    h, blob, t_wait, t_wire = _recv(conn)
                except socket.timeout:
                    continue
                except (ConnectionError, EOFError, OSError):
                    _drop_client(conn)
                    continue
                except Exception as exc:
                    print(f"[h6-fast] malformed client frame ({exc}); dropping client", flush=True)
                    _drop_client(conn)
                    continue

                op = h.get("op")
                try:
                    if op == "ctx":
                        if h.get("raw") is not None:
                            d_raw = _raw_views(h["raw"], blob) if h["raw"] else {}
                            rope_t = d_raw.get("rope")
                            segs_in = [tuple(s) for s in h["segs"]]
                            n_rows_in = int(h["n_rows"])
                            s_in = int(h["S"])
                            rope_hash_in = str(h.get("rope_hash") or "")
                        else:
                            d = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
                            rope_t = d["rope"]
                            segs_in = [tuple(s) for s in d["segs"]]
                            n_rows_in = int(d["n_rows"])
                            s_in = int(d["S"])
                            rope_hash_in = str(h.get("rope_hash") or d.get("rope_hash") or "")
                        try:
                            eng.set_context(rope_t, segs_in, n_rows_in, s_in, rope_hash=rope_hash_in)
                        except ValueError as exc:
                            _send(conn, {"ok": False, "error": str(exc)})
                            continue
                        rp = eng.sparse_plan
                        rp_str = (
                            f"n_k={rp['n_k']} n_q={rp['q_num_chunks']} K={rp['k_early']}/{rp['k_mid']}"
                            if rp else "none"
                        )
                        print(
                            f"[h6-fast] ctx: S={eng.S} (tile={eng.S_tile}, pad={eng.S_pad}) "
                            f"n_rows={eng.n_rows} tilerow={eng.use_tilerow} sdpa={eng.sdpa_chunks} sparse=({rp_str})",
                            flush=True,
                        )
                        _send(
                            conn,
                            {
                                "ok": True,
                                "wire": eng.wire,
                                "frame": "raw",
                                "ctx_raw": True,
                                "oncard": eng.oc_level,
                                "ctx_lru": CTX_CACHE_MAX,
                                "vae_batch": bool(vae),
                                "vae_batch_z": bool(vae),
                                "vae_encode_batch": bool(vae_enc),
                                "token_refiner": bool(eng.tr_w),
                            },
                        )
                    elif op == "octx":
                        if h.get("info") is not None:
                            d = h["info"]
                        else:
                            d = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
                        try:
                            s_exp = int(h["S"]) if "S" in h else eng.S
                            eng.set_oncard(d, s_exp)
                            rp = eng.sparse_plan
                            rp_str = (
                                f"imgs={rp['n_img_segs']} vids={rp['n_vid_segs']} quota={rp['img_quota']} K={rp['k_early']}/{rp['k_mid']}"
                                if rp else "none"
                            )
                            print(
                                f"[h6-fast] octx: kinds={len(eng.oc_kinds or [])} "
                                f"vseg={eng.oc_vseg} aseg={eng.oc_aseg} (oncard={eng.oc_level}, {rp_str})",
                                flush=True,
                            )
                            _send(conn, {"ok": True, "oncard": eng.oc_level})
                        except ValueError as exc:
                            _send(conn, {"ok": False, "error": str(exc)})
                    elif op == "run":
                        t2 = time.perf_counter()
                        raw = bool(h.get("raw"))
                        io_mode = h.get("io")
                        sigma_raw = h.get("sigma_v")
                        sigma_v = float(sigma_raw) if sigma_raw is not None else None
                        d = _raw_views(h["raw"], blob) if raw else torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
                        t_deser = time.perf_counter() - t2
                        t1 = time.perf_counter()
                        try:
                            out_dict = (
                                eng.run_io(d, io_mode, sigma_v=sigma_v)
                                if io_mode
                                else {"x": eng.run(d["x"], d["t_emb"], sigma_v=sigma_v)}
                            )
                        except ValueError as exc:
                            _send(conn, {"ok": False, "error": str(exc)})
                            continue
                        dt = time.perf_counter() - t1
                        steps += 1
                        tot_dit_s += dt
                        t3 = time.perf_counter()
                        if raw:
                            n_out = _send_raw(conn, {"ok": True, "s": dt}, out_dict)
                        else:
                            ob = _blob_of(out_dict)
                            _send(conn, {"ok": True, "s": dt}, ob)
                            n_out = len(ob)
                        t_send = time.perf_counter() - t3
                        mode_tag = (
                            f"{eng.profile}/dense" if getattr(eng, "last_step_dense_early", False) else eng.profile
                        )
                        sig_tag = f" σ={sigma_v:.3f}" if sigma_v is not None else ""
                        seam.append({
                            "step": steps, "profile": mode_tag, "io": io_mode or "host",
                            "sigma_v": round(sigma_v, ROUND_SEAM_DIGITS) if sigma_v is not None else None,
                            "eng_s": round(dt, ROUND_SEAM_DIGITS),
                            "wait_s": round(t_wait, ROUND_SEAM_DIGITS), "wire_in_s": round(t_wire, ROUND_SEAM_DIGITS),
                            "deser_s": round(t_deser, ROUND_SEAM_DIGITS), "wire_out_s": round(t_send, ROUND_SEAM_DIGITS),
                            "S": eng.S,
                        })
                        print(
                            f"[h6-fast] step {steps} ({mode_tag}{sig_tag}, io={io_mode or 'host'}): 50 blocks in {dt:.2f}s "
                            f"(mean {tot_dit_s / steps:.2f}s) | wire {t_wire:.2f}/{t_send:.2f}s | "
                            f"{len(blob) / GIB_DIV:.3f} GiB in {n_out / GIB_DIV:.3f} GiB out",
                            flush=True,
                        )
                    elif op == "vae":
                        if vae is None:
                            _send(conn, {"ok": False, "error": "server started with --no-vae"})
                            continue
                        raw_v1 = bool(h.get("raw"))
                        d = _raw_views(h["raw"], blob) if raw_v1 else torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
                        t1 = time.perf_counter()
                        out = vae.run(d["x"], d["rope"])
                        dt = time.perf_counter() - t1
                        v_tiles += 1
                        tot_vae_s += dt
                        print(f"[h6-fast] vae tile {v_tiles}: S={d['x'].shape[0]} in {dt*1000:.1f} ms", flush=True)
                        if raw_v1:
                            _send_raw(conn, {"ok": True, "s": dt}, {"x": out})
                        else:
                            _send(conn, {"ok": True, "s": dt}, _blob_of({"x": out}))
                    elif op == "vae_batch":
                        if vae is None:
                            _send(conn, {"ok": False, "error": "server started with --no-vae"})
                            continue
                        raw_v = bool(h.get("raw"))
                        if raw_v:
                            d_raw = _raw_views(h["raw"], blob)
                            n_t = int(h["n"])
                            shared_r = d_raw.get("r_shared")
                            tiles = [
                                (d_raw[f"x{i}"], shared_r if shared_r is not None else d_raw[f"r{i}"])
                                for i in range(n_t)
                            ]
                        else:
                            d = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
                            tiles = list(zip(d["xs"], d["ropes"]))
                        t1 = time.perf_counter()
                        outs = vae.run_batch(tiles)
                        dt = time.perf_counter() - t1
                        v_tiles += len(tiles)
                        tot_vae_s += dt
                        print(
                            f"[h6-fast] vae_batch ({len(tiles)} tiles DP=2, raw={raw_v}): {dt:.2f}s "
                            f"({dt*1000/max(1, len(tiles)):.1f} ms/tile eff!)",
                            flush=True,
                        )
                        if raw_v:
                            _send_raw(conn, {"ok": True, "s": dt, "n": len(outs)}, {f"o{i}": o for i, o in enumerate(outs)})
                        else:
                            _send(conn, {"ok": True, "s": dt}, _blob_of({"xs": outs}))
                    elif op == "vae_batch_z":
                        if vae is None:
                            _send(conn, {"ok": False, "error": "server started with --no-vae"})
                            continue
                        d_raw = _raw_views(h["raw"], blob)
                        z_packed = d_raw["z_packed"]
                        r_shared = d_raw["r_shared"]
                        n_t = int(z_packed.shape[0])
                        t1 = time.perf_counter()
                        out_packed = vae.run_batch_z(z_packed, r_shared)
                        dt = time.perf_counter() - t1
                        v_tiles += n_t
                        tot_vae_s += dt
                        print(
                            f"[h6-fast] vae_batch_z ({n_t} tiles DP=2 packed): {dt:.2f}s "
                            f"({dt*1000/max(1, n_t):.1f} ms/tile eff!)",
                            flush=True,
                        )
                        _send_raw(conn, {"ok": True, "s": dt, "n": n_t}, {"o_packed": out_packed})
                    elif op == "vae_encode_batch":
                        if vae_enc is None:
                            _send(conn, {"ok": False, "error": "server started without VAE encoder"})
                            continue
                        raw_e = bool(h.get("raw"))
                        packed_e = False
                        if raw_e:
                            d_raw = _raw_views(h["raw"], blob)
                            if "t_packed" in d_raw:
                                packed_e = True
                                tiles = d_raw["t_packed"]
                                n_t = int(tiles.shape[0])
                                t_fr = int(tiles.shape[2]) if n_t else 0
                            else:
                                n_t = int(h["n"])
                                tiles = [d_raw[f"t{i}"] for i in range(n_t)]
                                t_fr = int(tiles[0].shape[2]) if tiles else 0
                        else:
                            d = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
                            tiles = d["tiles"]
                            n_t = len(tiles)
                            t_fr = int(tiles[0].shape[2]) if tiles else 0
                        t1 = time.perf_counter()
                        moments = vae_enc.encode_tiles_batch(tiles)
                        dt = time.perf_counter() - t1
                        e_tiles += n_t
                        tot_enc_s += dt
                        print(
                            f"[h6-fast] vae_encode_batch ({n_t}x{t_fr}f DP=2, raw={raw_e}, packed={packed_e}): {dt:.2f}s "
                            f"({dt*1000/max(1, n_t):.1f} ms/tile eff!)",
                            flush=True,
                        )
                        if packed_e:
                            m_packed = torch.cat(moments, dim=0).contiguous() if moments else torch.empty((0, 48, 1, 16, 16))
                            _send_raw(conn, {"ok": True, "s": dt, "n": len(moments)}, {"m_packed": m_packed})
                        elif raw_e:
                            _send_raw(
                                conn,
                                {"ok": True, "s": dt, "n": len(moments)},
                                {f"m{i}": m for i, m in enumerate(moments)},
                            )
                        else:
                            _send(conn, {"ok": True, "s": dt}, _blob_of({"moments": moments}))
                    elif op == "refine_text":
                        if not eng.tr_w:
                            _send(conn, {"ok": False, "error": "card token_refiner not loaded"})
                            continue
                        raw_tr = bool(h.get("raw"))
                        d = _raw_views(h["raw"], blob) if raw_tr else torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
                        x_in = d["x"]
                        t1 = time.perf_counter()
                        out = eng.refine_text(x_in)
                        dt = time.perf_counter() - t1
                        print(f"[h6-fast] refine_text (L={int(x_in.shape[-2])}): {dt*1000:.1f} ms", flush=True)
                        if raw_tr:
                            _send_raw(conn, {"ok": True, "s": dt}, {"x": out})
                        else:
                            _send(conn, {"ok": True, "s": dt}, _blob_of({"x": out}))
                    elif op == "set_profile":
                        want = str(h.get("profile", "")).strip()
                        prev = eng.profile
                        try:
                            eng.set_profile(want)
                            ready_info["profile"] = eng.profile
                            _atomic_write_json(a.ready, ready_info)
                            ack = {"ok": True, "previous": prev, "applied": eng.profile}
                        except ValueError as exc:
                            ack = {"ok": False, "previous": prev, "applied": eng.profile, "error": str(exc)}
                        print(f"[h6-fast] profile switch (rpc): {json.dumps(ack)}", flush=True)
                        _send(conn, ack)
                    elif op == "stat":
                        _send(
                            conn,
                            {
                                "ok": True,
                                "profile": eng.profile,
                                "ckpt": a.ckpt,
                                "steps": steps,
                                "total_s": tot_dit_s,
                                "mean_s": tot_dit_s / steps if steps else None,
                                "vae_tiles": v_tiles,
                                "vae_total_s": tot_vae_s,
                                "vae_enc_tiles": e_tiles,
                                "vae_enc_total_s": tot_enc_s,
                                "load_s": load_s,
                                "dram_free_mib_per_card": round(eng.dram_free_mib(), 1),
                            },
                        )
                    elif op == "stop":
                        _send(conn, {"ok": True})
                        stop_flag[0] = True
                        break
                    else:
                        _send(conn, {"ok": False, "error": f"unknown op {op!r}"})
                except (ConnectionError, EOFError, OSError):
                    _drop_client(conn)
                except Exception as exc:
                    import traceback
                    print(f"[h6-fast] request error (op={op!r}): {exc}\n{traceback.format_exc()}", flush=True)
                    try:
                        _send(conn, {"ok": False, "error": str(exc)})
                    except OSError:
                        _drop_client(conn)
    finally:
        for c in list(clients):
            _drop_client(c)
        sel.close()
        summary = {
            "engine": "h6_stack_fast_081",
            "profile": eng.profile,
            "steps": steps,
            "total_dit_s": round(tot_dit_s, ROUND_SUMMARY_DIGITS),
            "mean_step_s": round(tot_dit_s / steps, ROUND_SUMMARY_DIGITS) if steps else None,
            "vae_tiles": v_tiles,
            "vae_total_s": round(tot_vae_s, ROUND_SUMMARY_DIGITS),
            "vae_enc_tiles": e_tiles,
            "vae_enc_total_s": round(tot_enc_s, ROUND_SUMMARY_DIGITS),
            "load_s": round(load_s, 2),
            "seam": seam,
        }
        _atomic_write_json(a.stats, summary)
        print(f"[h6-fast] shutdown summary: {json.dumps(summary)}", flush=True)
        try:
            srv.close()
        except OSError:
            pass
        for p in (a.sock, a.ready):
            if os.path.exists(p):
                os.unlink(p)
        if vae_enc is not None:
            vae_enc.close()
        if vae is not None:
            vae.close()
        eng.close()


if __name__ == "__main__":
    main()
