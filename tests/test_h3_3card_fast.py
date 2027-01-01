# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Card-free unit and wire-protocol parity tests for the 3-card MiniMax H3 upgrade.

Verifies:
  1. Byte-for-byte wire compatibility between h6_server_fast (_send/_recv/_send_raw/_raw_views)
     and h6_nodes._Card (<u32 hdr><u64 blob>, 64-byte aligned raw tensor frames, pickle frames).
  2. TTMiniMaxH3Qwen3VLCard2 / _TTCard2CLIP contract for t2va, fl2va (images=), and ref2va
     (Blender video + image + audio ref_items with timestamps), plus loud failure on HTTP error.
  3. TTMiniMaxH3FastVAE batched tiled_decode numerical equivalence against stock single-tile
     tiled_decode (including post_quant_conv and exact overlap blend()).
  4. TTMiniMaxH3ProfileSwitch no-op on active profile, file-based hot-switch ack, and red-path refusal.
"""

from __future__ import annotations

import http.server
import io
import json
import os
import socket
import sys
import tempfile
import threading

import pytest
torch = pytest.importorskip("torch")

TOOLS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "comfyui")
ENGINE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tt_minimax_h3")
for _p in (ENGINE_DIR, TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h3_3card_nodes as nodes_3c  # noqa: E402

WIRE_S = 13
WIRE_D = 7
WIRE_T_ROWS = 3
WIRE_T_COLS = 8
MOCK_SEQ_T2V = 12
MOCK_SEQ_I2V = 48
MOCK_SEQ_REF = 96
MOCK_LM_DIM = 5120
IMG_H = 32
IMG_W = 48
RGB_C = 3
VID_FRAMES = 6
LAT_C = 4
LAT_T = 2
LAT_H = 6
LAT_W = 8
VAE_RATIO = 16
VAE_TILE_SIZE = 64
VAE_OVERLAP = 16
HTTP_OK = 200
HTTP_ERR = 500
THREAD_JOIN_S = 5.0
RAW_ALIGN = 64
APG_TEST_SHAPE = (1, 4, 2, 4, 4)
APG_TEST_SCALE = 2.5
APG_TEST_NORM = 1.5
RAW_HDR_BYTES = 4
RAW_BLOB_BYTES = 8
BAD_HDR_LEN = 32 * 1024 * 1024
BAD_BLOB_LEN = 16 * 1024 * 1024 * 1024
REFINER_DIM = 16
REFINER_SEQ_A = 6
REFINER_SEQ_B = 4
REFINER_SEQ_C = 5
STRIDE_TEST_STEPS = 6
STRIDE_TWO = 2


def _send_h6_nodes_style_raw(sock: socket.socket, header: dict, tensors: dict[str, torch.Tensor]) -> None:
    """Exact replica of h6_nodes._Card._send_raw to lock byte-for-byte wire compatibility."""
    import struct

    tensors = {k: t.detach().contiguous() for k, t in tensors.items()}
    spec, off = [], 0
    for k, t in tensors.items():
        nb = t.numel() * t.element_size()
        spec.append([k, str(t.dtype).replace("torch.", ""), list(t.shape), off, nb])
        off += -(-nb // RAW_ALIGN) * RAW_ALIGN
    hb = json.dumps(dict(header, raw=spec)).encode()
    sock.sendall(struct.pack("<I", len(hb)) + struct.pack("<Q", off) + hb)
    for (_, _, _, _, nb), t in zip(spec, tensors.values()):
        if nb:
            sock.sendall(t.reshape(-1).view(torch.uint8).numpy())
        pad = -nb % RAW_ALIGN
        if pad:
            sock.sendall(bytes(pad))


def _recv_h6_nodes_style(sock: socket.socket) -> tuple[dict, dict | bytes]:
    """Exact replica of h6_nodes._Card._recv + _raw_views."""
    import struct

    hl = struct.unpack("<I", nodes_3c._recvn(sock, RAW_HDR_BYTES))[0]
    bl = struct.unpack("<Q", nodes_3c._recvn(sock, RAW_BLOB_BYTES))[0]
    hdr = json.loads(nodes_3c._recvn(sock, hl))
    if not bl:
        return hdr, b""
    raw_bytes = nodes_3c._recvn(sock, bl)
    if hdr.get("raw"):
        buf = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
        out = {}
        for k, dt, shape, off, nb in hdr["raw"]:
            out[k] = buf[off : off + nb].view(getattr(torch, dt)).reshape(shape) if nb else torch.empty(shape, dtype=getattr(torch, dt))
        return hdr, out
    return hdr, torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)


def test_h6_server_fast_wire_matches_h6_nodes() -> None:
    """Pin exact wire compatibility between h6_server_fast and h6_nodes._Card (pickle + 64B raw)."""
    import importlib.util

    # Import only the pure socket helpers from h6_server_fast without requiring ttnn on CPU host
    spec = importlib.util.spec_from_file_location("_srv_src", os.path.join(ENGINE_DIR, "h6_server_fast.py"))
    with open(spec.origin, encoding="utf-8") as _fh:
        src = _fh.read()
    # Execute just the framing helpers block (everything before `def main`)
    ns: dict = {"__name__": "_srv_wire_test"}
    exec(
        "import io, json, socket, struct, time, torch\n"
        + src[src.index("HDR_LEN_STRUCT") : src.index("def _atomic_write_json")],
        ns,
    )

    a, b = socket.socketpair()
    try:
        x = torch.randn(WIRE_S, WIRE_D, dtype=torch.bfloat16)
        t_emb = torch.randn(WIRE_T_ROWS, WIRE_T_COLS, dtype=torch.float32)

        # Client (h6_nodes style) -> Server (h6_server_fast _recv + _raw_views)
        t_send = threading.Thread(target=_send_h6_nodes_style_raw, args=(a, {"op": "run"}, {"x": x, "t_emb": t_emb}))
        t_send.start()
        hdr, blob, _, _ = ns["_recv"](b)
        t_send.join(THREAD_JOIN_S)
        assert hdr["op"] == "run"
        got = ns["_raw_views"](hdr["raw"], blob)
        assert torch.equal(got["x"], x)
        assert torch.equal(got["t_emb"], t_emb)

        # Server (h6_server_fast _send_raw) -> Client (h6_nodes style _recv)
        out_x = (x.float() * 2.0).to(torch.bfloat16)
        t_rep = threading.Thread(target=ns["_send_raw"], args=(b, {"ok": True, "s": 1.23}, {"x": out_x}))
        t_rep.start()
        rhdr, rout = _recv_h6_nodes_style(a)
        t_rep.join(THREAD_JOIN_S)
        assert rhdr["ok"] is True
        assert torch.equal(rout["x"], out_x)

        # Pickle path round-trip via h3_3card_nodes._call_h6_pickle
        with tempfile.TemporaryDirectory() as td:
            sp = os.path.join(td, "test.sock")
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sp)
            srv.listen(1)

            def _serve_one():
                conn, _ = srv.accept()
                try:
                    h2, bl2, _, _ = ns["_recv"](conn)
                    assert h2["op"] == "vae_batch"
                    req = torch.load(io.BytesIO(bl2), map_location="cpu", weights_only=False)
                    ns["_send"](conn, {"ok": True}, ns["_blob_of"]({"xs": [t + 1.0 for t in req["xs"]]}))
                finally:
                    conn.close()
                    srv.close()

            th = threading.Thread(target=_serve_one)
            th.start()
            t1, t2 = torch.ones(2, 4), torch.full((2, 4), 2.0)
            rh, ro = nodes_3c._call_h6_pickle(sp, "vae_batch", {"xs": [t1, t2], "ropes": [t1, t2]})
            th.join(THREAD_JOIN_S)
            assert rh["ok"] is True
            assert torch.equal(ro["xs"][0], t1 + 1.0)
            assert torch.equal(ro["xs"][1], t2 + 1.0)
    finally:
        a.close()
        b.close()


def test_card2_clip_proxy_all_modes_and_errors() -> None:
    """Verify TTMiniMaxH3Qwen3VLCard2 handles t2va, fl2va, ref2va (Blender video), and fails loudly on errors."""
    captured: list[dict] = []

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/health":
                raw = json.dumps({"ok": True, "fidelity": "HiFi3", "vit_fp32": True, "dram": {"free_mib": 4514}}).encode()
                self.send_response(HTTP_OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            req = torch.load(io.BytesIO(self.rfile.read(length)), map_location="cpu", weights_only=False)
            captured.append(req)
            if req["prompt"] == "__FAIL__":
                raw = b'{"ok":false,"error":"forced"}'
                self.send_response(HTTP_ERR)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            seq = MOCK_SEQ_REF if req.get("ref_items") else (MOCK_SEQ_I2V if req.get("images") else MOCK_SEQ_T2V)
            res = {
                "cond": torch.ones(1, seq, MOCK_LM_DIM, dtype=torch.float32),
                "minimax_token_tags": torch.ones(seq, dtype=torch.int64),
                "seq_len": seq,
                "vit_s": 0.1,
                "lm_s": 0.2,
                "total_s": 0.3,
            }
            buf = io.BytesIO()
            torch.save(res, buf)
            out = buf.getvalue()
            self.send_response(HTTP_OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{port}"
        (clip,) = nodes_3c.TTMiniMaxH3Qwen3VLCard2().load(url, timeout_s=30)

        # 1. t2va
        tok_t2v = clip.tokenize("cinematic sunset")
        cond_t2v = clip.encode_from_tokens_scheduled(tok_t2v)
        assert cond_t2v[0][0].shape == (1, MOCK_SEQ_T2V, MOCK_LM_DIM)
        assert cond_t2v[0][1]["pooled_output"] is None
        assert cond_t2v[0][1]["minimax_token_tags"].shape == (MOCK_SEQ_T2V,)

        # 2. fl2va (images=)
        img = torch.rand(1, IMG_H, IMG_W, RGB_C)
        tok_i2v = clip.tokenize("duel scene", images=[img])
        cond_i2v = clip.encode_from_tokens_scheduled(tok_i2v, add_dict={"extra": 1})
        assert cond_i2v[0][0].shape == (1, MOCK_SEQ_I2V, MOCK_LM_DIM)
        assert cond_i2v[0][1]["extra"] == 1
        assert len(captured[-1]["images"]) == 1

        # 3. ref2va (Blender video + audio marker + ref image)
        vid = torch.rand(VID_FRAMES, IMG_H, IMG_W, RGB_C)
        refs = [
            {"type": "image", "data": img},
            {"type": "audio"},
            {"type": "video", "data": vid, "timestamps": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]},
        ]
        tok_ref = clip.tokenize("follow blender camera", minimax_ref_items=refs)
        cond_ref = clip.encode_from_tokens_scheduled(tok_ref)
        assert cond_ref[0][0].shape == (1, MOCK_SEQ_REF, MOCK_LM_DIM)
        assert [r["type"] for r in captured[-1]["ref_items"]] == ["image", "audio", "video"]
        assert captured[-1]["ref_items"][2]["data"].shape == (VID_FRAMES, IMG_H, IMG_W, RGB_C)

        # 4. Red path: HTTP 500 raises loudly
        with pytest.raises(RuntimeError, match="HTTP 500"):
            clip.encode_from_tokens_scheduled(clip.tokenize("__FAIL__"))
    finally:
        srv.shutdown()
        srv.server_close()


def test_profile_switch_node_noop_switch_and_red() -> None:
    """Verify TTMiniMaxH3ProfileSwitch skips write when active, switches cleanly, and rejects invalid profiles."""
    with tempfile.TemporaryDirectory() as td:
        sp = os.path.join(td, "h6.sock")
        ack_path = os.path.join(td, "h6_profile.json")
        prof_path = os.path.join(td, "h6.profile")
        active = ["pristine"]

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sp)
        srv.listen(4)
        stop = threading.Event()
        srv.settimeout(0.1)

        def _loop():
            import struct

            while not stop.is_set():
                if os.path.exists(prof_path):
                    with open(prof_path, encoding="utf-8") as _fh:
                        want = _fh.read().strip()
                    os.unlink(prof_path)
                    prev = active[0]
                    active[0] = want
                    with open(ack_path, "w", encoding="utf-8") as _fh:
                        _fh.write(json.dumps({"ok": True, "previous": prev, "applied": want}))
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                try:
                    hl = struct.unpack("<I", nodes_3c._recvn(conn, RAW_HDR_BYTES))[0]
                    bl = struct.unpack("<Q", nodes_3c._recvn(conn, RAW_BLOB_BYTES))[0]
                    hdr = json.loads(nodes_3c._recvn(conn, hl))
                    if bl:
                        nodes_3c._recvn(conn, bl)
                    if hdr["op"] == "stat":
                        rh = json.dumps({"ok": True, "profile": active[0]}).encode()
                    elif hdr["op"] == "set_profile":
                        prev = active[0]
                        active[0] = hdr["profile"]
                        rh = json.dumps({"ok": True, "previous": prev, "applied": active[0]}).encode()
                    else:
                        rh = json.dumps({"ok": False, "error": f"unknown op {hdr['op']!r}"}).encode()
                    conn.sendall(struct.pack("<I", len(rh)) + struct.pack("<Q", 0) + rh)
                finally:
                    conn.close()
            srv.close()

        th = threading.Thread(target=_loop, daemon=True)
        th.start()
        try:
            node = nodes_3c.TTMiniMaxH3ProfileSwitch()
            sentinel = object()
            # No-op when already pristine
            assert node.switch(sentinel, sp, "pristine") == (sentinel,)
            assert not os.path.exists(ack_path)
            # Switch pristine -> pristine_bf16
            assert node.switch(sentinel, sp, "pristine_bf16") == (sentinel,)
            assert active[0] == "pristine_bf16"
            # Red path: invalid profile
            with pytest.raises(ValueError, match="Unsupported profile"):
                node.switch(sentinel, sp, "bogus")
        finally:
            stop.set()
            th.join(THREAD_JOIN_S)


def test_fast_vae_tiled_encode_matches_vendor_blend() -> None:
    """Verify TTMiniMaxH3FastVAE.tiled_encode batches 256x256 tiles via vae_encode_batch and matches vendor blend."""
    import struct

    tile_hw = nodes_3c.VAE_ENC_TILE_HW
    vae_ratio = VAE_RATIO
    full_h, full_w = tile_hw + 128, tile_hw + 128
    overlap_px = 128

    class _ToyVAEModel:
        def __init__(self):
            self.vae_ratio = vae_ratio
            self.tile_size = tile_hw
            self.decoder = type("_Dec", (), {"transformer_blocks": [None] * 36})()
            self.fallback_calls = 0

        def split_tiles(self, length):
            if length <= tile_hw:
                return [0], [length], []
            return [0, length - tile_hw], [tile_hw, tile_hw], [tile_hw - (length - tile_hw)]

        def blend(self, a, b, blend_extent, dim):
            blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
            pos = torch.arange(blend_extent, dtype=b.dtype)
            wa = (1 - pos / blend_extent).view([blend_extent if d == (dim % b.ndim) else 1 for d in range(b.ndim)])
            wb = (pos / blend_extent).view([blend_extent if d == (dim % b.ndim) else 1 for d in range(b.ndim)])
            sa = [slice(None)] * b.ndim
            sb = [slice(None)] * b.ndim
            sa[dim] = slice(-blend_extent, None)
            sb[dim] = slice(0, blend_extent)
            blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
            if blend_extent < b.shape[dim]:
                sr = [slice(None)] * b.ndim
                sr[dim] = slice(blend_extent, None)
                return torch.cat([blended, b[tuple(sr)]], dim=dim)
            return blended

        def _encode_moments(self, tile):
            # Deterministic 16x spatial pool -> [1, 4, T, H/16, W/16]
            b, c, t, h, w = tile.shape
            return tile.reshape(b, c, t, h // vae_ratio, vae_ratio, w // vae_ratio, vae_ratio).mean(dim=(4, 6))

        def tiled_encode(self, x):
            self.fallback_calls += 1
            y_idx, y_len, y_ov = self.split_tiles(x.shape[-2])
            x_idx, x_len, x_ov = self.split_tiles(x.shape[-1])
            rows = [
                [self._encode_moments(x[..., ip : ip + il, jp : jp + jl]) for jp, jl in zip(x_idx, x_len)]
                for ip, il in zip(y_idx, y_len)
            ]
            ly, lx = [o // vae_ratio for o in y_ov], [o // vae_ratio for o in x_ov]
            row_strips = []
            for row in rows:
                out_row = []
                for j, tile in enumerate(row):
                    if j > 0:
                        tile = self.blend(row[j - 1], tile, lx[j - 1], dim=-1)
                    if j < len(row) - 1:
                        tile = tile[..., :, : -lx[j]]
                    out_row.append(tile)
                row_strips.append(torch.cat(out_row, dim=-1))
            out_rows = []
            for i, strip in enumerate(row_strips):
                if i > 0:
                    strip = self.blend(row_strips[i - 1], strip, ly[i - 1], dim=-2)
                if i < len(row_strips) - 1:
                    strip = strip[..., : -ly[i], :]
                out_rows.append(strip)
            return torch.cat(out_rows, dim=-2)

    ref_model = _ToyVAEModel()
    x_bf16 = torch.randn(1, RGB_C, 1, full_h, full_w, dtype=torch.bfloat16)
    expected = ref_model.tiled_encode(x_bf16)

    with tempfile.TemporaryDirectory() as td:
        sp = os.path.join(td, "h6.sock")
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sp)
        srv.listen(2)
        seen_batch = []

        def _serve():
            conn, _ = srv.accept()
            try:
                hdr, req_raw = _recv_h6_nodes_style(conn)
                assert hdr["op"] == "vae_encode_batch"
                if hdr.get("raw"):
                    if "t_packed" in req_raw:
                        tp = req_raw["t_packed"]
                        tiles_in = [tp[i : i + 1] for i in range(int(tp.shape[0]))]
                    else:
                        tiles_in = [req_raw[f"t{i}"] for i in range(int(hdr["n"]))]
                else:
                    tiles_in = req_raw["tiles"]
                seen_batch.append(len(tiles_in))
                moms = [ref_model._encode_moments(t) for t in tiles_in]
                if "t_packed" in req_raw:
                    _send_h6_nodes_style_raw(conn, {"ok": True, "n": len(moms)}, {"m_packed": torch.cat(moms, dim=0).contiguous()})
                else:
                    _send_h6_nodes_style_raw(conn, {"ok": True, "n": len(moms)}, {f"m{i}": m for i, m in enumerate(moms)})
            finally:
                conn.close()
                srv.close()

        th = threading.Thread(target=_serve)
        th.start()

        toy_wrap = type("_Wrap", (), {"first_stage_model": _ToyVAEModel()})()
        (patched_wrap,) = nodes_3c.TTMiniMaxH3FastVAE().run(toy_wrap, sp)
        got = patched_wrap.first_stage_model.tiled_encode(x_bf16)
        th.join(THREAD_JOIN_S)
        assert seen_batch == [4]
        assert patched_wrap.first_stage_model.fallback_calls == 0
        assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)

        # Fallback path: unsupported frame count T=5 falls back cleanly to CPU tiled_encode
        x_small = torch.randn(1, RGB_C, 5, full_h, full_w, dtype=torch.bfloat16)
        _ = patched_wrap.first_stage_model.tiled_encode(x_small)
        assert patched_wrap.first_stage_model.fallback_calls == 1
        _ = overlap_px


def test_av_guider_apg_and_cfg_math() -> None:
    """Verify _apg_combine exact CFG, APG orthogonal projection, norm clamping, and scale=1 no-op."""
    torch.manual_seed(0)
    cond = torch.randn(*APG_TEST_SHAPE)
    uncond = torch.randn(*APG_TEST_SHAPE)

    # 1. scale == 1.0 returns cond identically
    same = nodes_3c._apg_combine(cond, uncond, 1.0, "apg", 0.0, APG_TEST_NORM)
    assert torch.equal(same, cond)

    # 2. mode == "cfg" matches uncond + scale * (cond - uncond)
    got_cfg = nodes_3c._apg_combine(cond, uncond, APG_TEST_SCALE, "cfg", 0.0, 0.0)
    exp_cfg = uncond + APG_TEST_SCALE * (cond - uncond)
    assert torch.allclose(got_cfg, exp_cfg, atol=1e-5, rtol=1e-5)

    # 3. mode == "apg" with apg_eta=0 removes parallel component (delta orthogonal to cond!)
    got_apg = nodes_3c._apg_combine(cond, uncond, APG_TEST_SCALE, "apg", 0.0, 0.0)
    delta = (got_apg - cond).reshape(-1)
    dot = float((delta * cond.reshape(-1)).sum().abs())
    assert dot < 1e-4, f"APG eta=0 delta should be orthogonal to cond, got |dot|={dot}"

    # 4. APG RMS threshold caps RMS(diff) <= norm_thresh regardless of tensor volume
    got_clamped = nodes_3c._apg_combine(cond, uncond, APG_TEST_SCALE, "apg", 0.0, APG_TEST_NORM)
    eff_rms = float((got_clamped - cond).reshape(-1).pow(2).mean().sqrt()) / (APG_TEST_SCALE - 1.0)
    assert eff_rms <= APG_TEST_NORM + 1e-4


def test_h6_server_recv_rejects_malformed_frame_lengths() -> None:
    """Verify h6_server_fast._recv rejects zero/oversized hdr or blob lengths instead of hanging."""
    import importlib.util
    import struct

    spec = importlib.util.spec_from_file_location("_srv_src_guard", os.path.join(ENGINE_DIR, "h6_server_fast.py"))
    with open(spec.origin, encoding="utf-8") as _fh:
        src = _fh.read()
    ns: dict = {"__name__": "_srv_guard_test"}
    exec(
        "import io, json, socket, struct, time, torch\n"
        + src[src.index("HDR_LEN_STRUCT") : src.index("def _atomic_write_json")],
        ns,
    )

    for payload, match in [
        (struct.pack("<I", 0), "invalid frame header length"),
        (struct.pack("<I", BAD_HDR_LEN), "invalid frame header length"),
        (struct.pack("<I", RAW_HDR_BYTES) + struct.pack("<Q", BAD_BLOB_LEN), "invalid frame blob length"),
    ]:
        a, b = socket.socketpair()
        try:
            a.sendall(payload)
            with pytest.raises(ValueError, match=match):
                ns["_recv"](b)
        finally:
            a.close()
            b.close()


def test_profile_choices_include_bfp8_fast_and_turbo() -> None:
    """Verify bfp8_fast and bfp8_turbo are exposed in PROFILE_CHOICES and TTMiniMaxH3ProfileSwitch."""
    assert "bfp8_fast" in nodes_3c.PROFILE_CHOICES
    assert "bfp8_turbo" in nodes_3c.PROFILE_CHOICES
    input_spec = nodes_3c.TTMiniMaxH3ProfileSwitch.INPUT_TYPES()["required"]["profile"][0]
    assert "bfp8_fast" in input_spec and "bfp8_turbo" in input_spec


def test_av_guider_uncond_reuse_stride_and_reset() -> None:
    """Verify uncond_reuse_stride=2 skips uncond on odd guided evals and resets cleanly on new clips."""
    import types

    calls: list[int] = []

    class _FakeCFGGuider:
        def __init__(self, mp):
            self.inner_model = mp
            self.model_options = {}
            self.conds = {}
            self.cfg = 1.0

        def set_conds(self, pos, neg):
            self.conds = {"positive": pos, "negative": neg}

        def set_cfg(self, c):
            self.cfg = c

    def _fake_calc_cond_batch(_model, conds, x, timestep, _opts):
        calls.append(len(conds))
        sig = float(timestep[0].item())
        return [x + sig + idx for idx in range(len(conds))]

    def _fake_sampling_fn(_model, x, _timestep, _neg, _pos, _cfg, **_kw):
        calls.append(0)
        return x

    fake_samplers = types.ModuleType("comfy.samplers")
    fake_samplers.CFGGuider = _FakeCFGGuider
    fake_samplers.calc_cond_batch = _fake_calc_cond_batch
    fake_samplers.sampling_function = _fake_sampling_fn
    fake_utils = types.ModuleType("comfy.utils")
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.samplers = fake_samplers
    fake_comfy.utils = fake_utils

    saved = {k: sys.modules.get(k) for k in ("comfy", "comfy.samplers", "comfy.utils")}
    sys.modules["comfy"] = fake_comfy
    sys.modules["comfy.samplers"] = fake_samplers
    sys.modules["comfy.utils"] = fake_utils
    try:
        guider = nodes_3c._make_av_guider(
            object(), "pos", "neg",
            mode="apg", cfg_video=1.6, cfg_audio=1.0,
            sigma_min=0.80, sigma_max=1.0, apg_eta=0.0, apg_norm_threshold=0.0,
            uncond_reuse_stride=STRIDE_TWO,
        )
        x = torch.zeros(1, 4)
        # Clip 1: 6 descending guided sigmas -> calls should alternate [2, 1, 2, 1, 2, 1]
        for step in range(STRIDE_TEST_STEPS):
            sig = torch.tensor([1.0 - step * 0.03])
            _ = guider.predict_noise(x, sig)
        assert calls == [2, 1, 2, 1, 2, 1], f"unexpected call counts: {calls}"

        # Clip 2: sigma resets back to 1.0 -> must recompute uncond (len=2) on first eval!
        calls.clear()
        _ = guider.predict_noise(x, torch.tensor([1.0]))
        _ = guider.predict_noise(x, torch.tensor([0.97]))
        assert calls == [2, 1], f"new clip did not reset uncond cache: {calls}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_h6_nodes_step_invariant_lru_cache_bit_exact() -> None:
    """Verify _oc_install 2-entry LRU caches condition_proj, token_refiner, and rope_freqs bit-exactly."""
    import h6_nodes  # noqa: E402

    counts = {"proj": 0, "ref": 0, "rope": 0}

    class _LinearLike:
        out_features = REFINER_DIM

        def __init__(self, key):
            self._key = key

        def forward(self, x, **_kw):
            counts[self._key] += 1
            return x * 2.0 + 1.0

        def __call__(self, x, **kw):
            return self.forward(x, **kw)

    class _ToyDiT:
        def __init__(self):
            self.video_patch_proj = _LinearLike("proj")
            self.audio_patch_proj = _LinearLike("proj")
            self.final_layer = _LinearLike("proj")
            self.condition_proj = _LinearLike("proj")
            self.token_refiner = _LinearLike("ref")

        def _forward(self, *_a, **_kw):
            return None

        def rope_freqs(self, pos_ids, device):
            counts["rope"] += 1
            return pos_ids + 0.5

    dit = _ToyDiT()
    h6_nodes._oc_install(dit)

    ctx_pos = torch.randn(1, REFINER_SEQ_A, REFINER_DIM)
    ctx_neg = torch.randn(1, REFINER_SEQ_B, REFINER_DIM)
    pos_ids = torch.arange(REFINER_SEQ_A * 3, dtype=torch.float32).reshape(REFINER_SEQ_A, 3)

    # Repeated views (context[0]) across 4 steps alternate pos/neg -> only 2 real computes!
    ref_pos0 = dit.token_refiner(dit.condition_proj(ctx_pos[0]))
    ref_neg0 = dit.token_refiner(dit.condition_proj(ctx_neg[0]))
    rope0 = dit.rope_freqs(pos_ids, "cpu")
    for _ in range(3):
        assert torch.equal(dit.token_refiner(dit.condition_proj(ctx_pos[0])), ref_pos0)
        assert torch.equal(dit.token_refiner(dit.condition_proj(ctx_neg[0])), ref_neg0)
        assert torch.equal(dit.rope_freqs(pos_ids, "cpu"), rope0)
    assert counts == {"proj": 2, "ref": 2, "rope": 1}

    # In-place mutation bumps _version -> cache miss and exact recompute
    ctx_pos.add_(1.0)
    ref_pos_mut = dit.token_refiner(dit.condition_proj(ctx_pos[0]))
    assert not torch.equal(ref_pos_mut, ref_pos0)
    assert counts["proj"] == 3 and counts["ref"] == 3

    # 3rd tensor evicts oldest entry without crashing
    ctx_other = torch.randn(1, REFINER_SEQ_C, REFINER_DIM)
    _ = dit.token_refiner(dit.condition_proj(ctx_other[0]))
    assert counts["proj"] == 4


def test_fast_bong_iter_matches_exact_100_iter() -> None:
    """Red-first gate: verify scalar-basis bong_iter matches 100-iter fixed-point solver to <1e-5."""
    torch.manual_seed(42)
    shape = (1, 4, 8, 8)
    cols = 2
    row = 1
    row_offset = 1
    x_init = torch.randn(row + row_offset + 1, *shape)
    data = torch.randn(row + row_offset + 1, *shape)
    eps = torch.randn(cols, *shape)
    eps_prev = torch.randn(cols, *shape)
    sigma = torch.tensor(0.85)
    s_sub = torch.tensor([0.85, 0.72])
    h = torch.tensor(-0.18)
    A = torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.25, 0.75]])
    U = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])

    def _ref_bong(anchor_x0: float):
        x_ = x_init.clone()
        e_ = eps.clone()
        x0 = x_[0].clone()
        for _ in range(100):
            x0 = x_[row + row_offset] - h * torch.einsum("i,i...->...", A[row + row_offset], e_)
            for rr in range(row + row_offset):
                x_[rr] = x0 + h * torch.einsum("i,i...->...", A[rr], e_)
            for rr in range(row + row_offset):
                ea = (x0 - data[rr]) / sigma
                eu = (x_[rr] - data[rr]) / s_sub[rr]
                e = eu + anchor_x0 * (ea - eu)
                d = x0 - sigma * e
                e_[rr] = d - x0
        return x0, x_, e_

    for anchor in (0.0, 0.5, 1.0):
        rx0, rx_, re_ = _ref_bong(anchor)
        gx0, gx_, ge_ = nodes_3c._solve_bong_iter_basis(
            x_init.clone(), eps.clone(), eps_prev, data, sigma, s_sub, h,
            A=A, B=None, U=U, V=None, rows=3, cols=cols,
            row=row, row_offset=row_offset, linear_anchor_x0=anchor, exp2lin=False,
        )
        assert (rx0 - gx0).abs().max().item() < 1e-5
        assert (rx_ - gx_).abs().max().item() < 1e-5
        assert (re_ - ge_).abs().max().item() < 1e-5


def test_async_pipelined_decode_temporal_exact() -> None:
    """Red-first gate: verify async CPU-overlapped decode_temporal matches stock sequential decode_temporal."""
    torch.manual_seed(7)

    class _ToyTemporalVAE:
        def __init__(self):
            self.tokens_chunk_size = 5
            self.token_overlap = 2
            self.token_drop = 3
            self.vae_ratio_t = 4
            self.frame_pre_padding = 3
            self.frame_overlap = 5
            self.calls = 0

        def decode_output_shape(self, z_shape):
            return (z_shape[0], 3, 41, z_shape[3] * 2, z_shape[4] * 2)

        def _decode_temporal_chunks(self, z_len):
            return 0, 3

        def _adaptive_decode(self, clip_z):
            self.calls += 1
            return clip_z[:, :3].repeat_interleave(4, dim=2).repeat_interleave(2, dim=3).repeat_interleave(2, dim=4)

        def blend(self, a, b, ext, dim):
            ext = min(a.shape[dim], b.shape[dim], ext)
            pos = torch.arange(ext, dtype=b.dtype)
            wa = (1 - pos / ext).view([ext if d == (dim % b.ndim) else 1 for d in range(b.ndim)])
            wb = (pos / ext).view([ext if d == (dim % b.ndim) else 1 for d in range(b.ndim)])
            sa = [slice(None)] * b.ndim; sb = [slice(None)] * b.ndim
            sa[dim] = slice(-ext, None); sb[dim] = slice(0, ext)
            bl = a[tuple(sa)] * wa + b[tuple(sb)] * wb
            if ext < b.shape[dim]:
                sr = [slice(None)] * b.ndim; sr[dim] = slice(ext, None)
                return torch.cat([bl, b[tuple(sr)]], dim=dim)
            return bl

        def _finalize_pixels(self, x):
            return (x * 0.5 + 0.5).clamp(0.0, 1.0)

    z = torch.randn(1, 4, 17, 4, 6, dtype=torch.float32)
    m_seq = _ToyTemporalVAE()
    ref = nodes_3c._decode_temporal_pipelined(m_seq, z, sync_mode=True)
    m_async = _ToyTemporalVAE()
    got = nodes_3c._decode_temporal_pipelined(m_async, z, sync_mode=False)
    assert m_async.calls == 3
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)
    with torch.inference_mode():
        m_inf = _ToyTemporalVAE()
        buf_inf = torch.empty(m_inf.decode_output_shape(z.shape), dtype=torch.float32)
        got_inf = nodes_3c._decode_temporal_pipelined(m_inf, z, output_buffer=buf_inf, sync_mode=False)
        assert torch.allclose(got_inf, ref, atol=1e-6, rtol=1e-6)


def test_ref_conditioning_parallel_batch_and_lru_cache() -> None:
    """Red-first gate: verify 3-way parallel ref2va conditioning, batched image/video VAE enc, and content-hashed LRU."""
    import time

    nodes_3c.clear_ref_conditioning_caches()

    tile_hw = nodes_3c.VAE_ENC_TILE_HW
    vae_ratio = VAE_RATIO
    img_h, img_w = tile_hw, tile_hw + 128  # 256x384 -> 2 tiles/image
    vid_frames = 22  # 2 clips of 17f -> 2 * 2 = 4 video tiles

    class _ToyEncModel:
        def __init__(self, sock_path: str):
            self.vae_ratio = vae_ratio
            self.tile_size = tile_hw
            self.tiling = True
            self.clip_length = 17
            self.token_drop = 3
            self.latents_mean = torch.zeros(24)
            self.latents_std = torch.ones(24)
            self.pixel_mean = torch.full((1, 3, 1, 1, 1), 0.5)
            self.pixel_std = torch.full((1, 3, 1, 1, 1), 0.5)
            self._h3_fast_sock = sock_path
            self._h3_fast_patched = True

        def _normalize_pixels(self, x):
            return x.add(1.0).mul_(0.5).sub_(self.pixel_mean.to(x)).div_(self.pixel_std.to(x))

        def split_tiles(self, length):
            if length <= tile_hw:
                return [0], [length], []
            return [0, length - tile_hw], [tile_hw, tile_hw], [tile_hw - (length - tile_hw)]

        def blend(self, a, b, blend_extent, dim):
            blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
            pos = torch.arange(blend_extent, dtype=b.dtype)
            wa = (1 - pos / blend_extent).view([blend_extent if d == (dim % b.ndim) else 1 for d in range(b.ndim)])
            wb = (pos / blend_extent).view([blend_extent if d == (dim % b.ndim) else 1 for d in range(b.ndim)])
            sa = [slice(None)] * b.ndim
            sb = [slice(None)] * b.ndim
            sa[dim] = slice(-blend_extent, None)
            sb[dim] = slice(0, blend_extent)
            blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
            if blend_extent < b.shape[dim]:
                sr = [slice(None)] * b.ndim
                sr[dim] = slice(blend_extent, None)
                return torch.cat([blended, b[tuple(sr)]], dim=dim)
            return blended

        def _mock_moments(self, tile):
            b, _c, t, h, w = tile.shape
            t_out = 1 if t == 1 else 5
            base = tile.float().mean(dim=(1, 2), keepdim=False)
            pooled = base.reshape(b, h // vae_ratio, vae_ratio, w // vae_ratio, vae_ratio).mean(dim=(2, 4))
            return pooled.unsqueeze(1).unsqueeze(2).expand(b, 48, t_out, h // vae_ratio, w // vae_ratio).contiguous()

    class _ToyVAEWrapper:
        def __init__(self, sock_path: str):
            self.first_stage_model = _ToyEncModel(sock_path)
            self.vae_dtype = torch.float32
            self.device = torch.device("cpu")
            self.output_device = torch.device("cpu")
            self.format_encoded = None
            self.serial_calls = 0

        def process_input(self, x):
            return x * 2.0 - 1.0

        def vae_output_dtype(self):
            return torch.float32

        def encode(self, pixel_samples):
            self.serial_calls += 1
            x = pixel_samples.movedim(-1, 1).movedim(1, 0).unsqueeze(0)
            x = self.first_stage_model._normalize_pixels(self.process_input(x))
            m = self.first_stage_model._mock_moments(x[..., :tile_hw, :tile_hw])
            return torch.chunk(m.float(), 2, dim=1)[0]

    class _ToyAudioVAE:
        def __init__(self):
            self.audio_sample_rate = 32000
            self.calls = 0

        def encode(self, wav):
            self.calls += 1
            time.sleep(0.12)
            t_out = max(1, wav.shape[1] // 800)
            return torch.full((1, 32, 2, t_out), float(wav.mean().item()))

    qwen_calls = [0]

    class _MockCard2Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            req = torch.load(io.BytesIO(self.rfile.read(length)), map_location="cpu", weights_only=False)
            qwen_calls[0] += 1
            time.sleep(0.18)
            if req["prompt"] == "__BOOM__":
                raw = b'{"ok":false,"error":"boom"}'
                self.send_response(HTTP_ERR)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            seq = 16 + len(req["prompt"])
            res = {
                "cond": torch.full((1, seq, MOCK_LM_DIM), float(len(req["prompt"])), dtype=torch.float32),
                "minimax_token_tags": torch.ones(seq, dtype=torch.int64),
                "seq_len": seq,
                "vit_s": 0.05,
                "lm_s": 0.13,
                "total_s": 0.18,
            }
            buf = io.BytesIO()
            torch.save(res, buf)
            out = buf.getvalue()
            self.send_response(HTTP_OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    rpc_batches: list[tuple[int, int]] = []
    with tempfile.TemporaryDirectory() as td:
        sp = os.path.join(td, "h6.sock")
        srv_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv_sock.bind(sp)
        srv_sock.listen(8)
        stop_ev = threading.Event()
        srv_sock.settimeout(0.05)
        toy_m = _ToyEncModel(sp)

        def _serve_h6():
            while not stop_ev.is_set():
                try:
                    conn, _ = srv_sock.accept()
                except socket.timeout:
                    continue
                try:
                    hdr, req_raw = _recv_h6_nodes_style(conn)
                    assert hdr["op"] == "vae_encode_batch"
                    if "t_packed" in req_raw:
                        tp = req_raw["t_packed"]
                        tiles_in = [tp[i : i + 1] for i in range(int(tp.shape[0]))]
                        packed = True
                    else:
                        tiles_in = [req_raw[f"t{i}"] for i in range(int(hdr["n"]))]
                        packed = False
                    t_fr = int(tiles_in[0].shape[2])
                    rpc_batches.append((len(tiles_in), t_fr))
                    time.sleep(0.09)
                    moms = [toy_m._mock_moments(t) for t in tiles_in]
                    if packed:
                        _send_h6_nodes_style_raw(conn, {"ok": True, "n": len(moms)}, {"m_packed": torch.cat(moms, dim=0).contiguous()})
                    else:
                        _send_h6_nodes_style_raw(conn, {"ok": True, "n": len(moms)}, {f"m{i}": m for i, m in enumerate(moms)})
                finally:
                    conn.close()
            srv_sock.close()

        http_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockCard2Handler)
        http_port = http_srv.server_address[1]
        th_h6 = threading.Thread(target=_serve_h6, daemon=True)
        th_http = threading.Thread(target=http_srv.serve_forever, daemon=True)
        th_h6.start()
        th_http.start()
        try:
            clip = nodes_3c._TTCard2CLIP(f"http://127.0.0.1:{http_port}", timeout_s=30)
            vae = _ToyVAEWrapper(sp)
            aud_vae = _ToyAudioVAE()

            torch.manual_seed(11)
            imgs = [torch.rand(1, img_h, img_w, RGB_C) for _ in range(4)]
            vid = torch.rand(vid_frames, img_h, img_w, RGB_C)
            aud1 = {"waveform": torch.randn(1, 2, 16000), "sample_rate": 32000}
            aud2 = {"waveform": torch.randn(1, 2, 16000), "sample_rate": 32000}

            ref_items = (
                [{"type": "image", "data": im} for im in imgs]
                + [{"type": "audio"}, {"type": "video", "data": vid[::12], "timestamps": [0.0, 0.5]}]
                + [{"type": "audio"}]
            )
            img_specs = [(im, img_h, img_w) for im in imgs]
            vid_specs = [(vid, img_h, img_w, aud1)]
            aud_specs = [aud2]

            t0 = time.perf_counter()
            cond1, blocks1 = nodes_3c._run_ref2va_conditioning_parallel(
                clip, vae, aud_vae, "prompt A", ref_items, img_specs, vid_specs, aud_specs
            )
            dt_cold = time.perf_counter() - t0
            assert dt_cold < 0.48, f"expected parallel overlap (<0.48s), got {dt_cold:.3f}s"
            assert rpc_batches == [(8, 1), (4, 17)], f"expected 1 image batch + 1 video batch, got {rpc_batches}"
            assert vae.serial_calls == 0
            assert aud_vae.calls == 2
            assert qwen_calls[0] == 1
            assert [b["kind"] for b in blocks1] == ["image", "image", "image", "image", "video_audio", "audio"]
            assert blocks1[4]["latent_t"] == 7  # 2*5 - 3 token_drop = 7

            cond2, blocks2 = nodes_3c._run_ref2va_conditioning_parallel(
                clip, vae, aud_vae, "prompt B edited", ref_items, img_specs, vid_specs, aud_specs
            )
            assert len(rpc_batches) == 2, f"expected 0 new VAE RPCs on prompt edit, got {rpc_batches}"
            assert aud_vae.calls == 2
            assert qwen_calls[0] == 2
            assert torch.equal(blocks1[0]["latent"], blocks2[0]["latent"])
            assert torch.equal(blocks1[4]["latent"], blocks2[4]["latent"])

            cond3, blocks3 = nodes_3c._run_ref2va_conditioning_parallel(
                clip, vae, aud_vae, "prompt B edited", ref_items, img_specs, vid_specs, aud_specs
            )
            assert len(rpc_batches) == 2
            assert aud_vae.calls == 2
            assert qwen_calls[0] == 2
            assert torch.equal(cond2[0][0], cond3[0][0])

            imgs_mut = [imgs[0].clone()] + imgs[1:]
            imgs_mut[0][0, 0, 0, 0] = 1.0 - imgs_mut[0][0, 0, 0, 0]
            ref_items_mut = [{"type": "image", "data": im} for im in imgs_mut] + ref_items[4:]
            _, blocks4 = nodes_3c._run_ref2va_conditioning_parallel(
                clip, vae, aud_vae, "prompt B edited", ref_items_mut, [(im, img_h, img_w) for im in imgs_mut], vid_specs, aud_specs
            )
            assert rpc_batches[-1] == (2, 1), f"expected only 1 mutated image (2 tiles) re-encoded, got {rpc_batches}"
            assert qwen_calls[0] == 3
            assert torch.equal(blocks1[1]["latent"], blocks4[1]["latent"])

            with pytest.raises(RuntimeError, match="HTTP 500"):
                nodes_3c._run_ref2va_conditioning_parallel(
                    clip, vae, aud_vae, "__BOOM__", ref_items, img_specs, vid_specs, aud_specs
                )
        finally:
            stop_ev.set()
            http_srv.shutdown()
            http_srv.server_close()
            th_h6.join(THREAD_JOIN_S)
            nodes_3c.clear_ref_conditioning_caches()


def test_fast_vae_batch_z_packed_decode_and_fallback() -> None:
    """Verify vae_batch_z folded z_packed decode matches legacy vae_batch and falls back cleanly on unknown op."""
    import types

    vae_ratio = 2
    tile_hw = 4
    n_reg = 4
    c_in = 6
    d_model = 8
    out_c = 3
    pt, ph, pw = 2, 2, 2
    out_dim = out_c * pt * ph * pw

    fake_vae_mod = types.ModuleType("comfy.ldm.minimax.vae")

    def _fake_token_ids(shape, device, dtype):
        lt, lh, lw = shape
        n = lt * lh * lw
        return torch.arange(n * 3, device=device, dtype=dtype).reshape(1, n, 3)

    fake_vae_mod.create_token_ids = _fake_token_ids
    fake_ops = types.ModuleType("comfy.ops")
    fake_ops.cast_to_input = lambda t, ref: t.to(device=ref.device, dtype=ref.dtype)

    fake_comfy = types.ModuleType("comfy")
    fake_ldm = types.ModuleType("comfy.ldm")
    fake_mm = types.ModuleType("comfy.ldm.minimax")
    fake_comfy.ops = fake_ops
    fake_comfy.ldm = fake_ldm
    fake_ldm.minimax = fake_mm
    fake_mm.vae = fake_vae_mod

    saved = {k: sys.modules.get(k) for k in ("comfy", "comfy.ops", "comfy.ldm", "comfy.ldm.minimax", "comfy.ldm.minimax.vae")}
    sys.modules.update({
        "comfy": fake_comfy,
        "comfy.ops": fake_ops,
        "comfy.ldm": fake_ldm,
        "comfy.ldm.minimax": fake_mm,
        "comfy.ldm.minimax.vae": fake_vae_mod,
    })

    torch.manual_seed(42)
    pqc = torch.nn.Conv3d(c_in, c_in, kernel_size=1)
    xe = torch.nn.Linear(c_in, d_model)
    proj = torch.nn.Linear(d_model, out_dim)
    reg_tok = torch.randn(1, n_reg, d_model)
    fold_w = (xe.weight.double() @ pqc.weight.double().reshape(c_in, c_in)).float()
    fold_b = (xe.weight.double() @ pqc.bias.double() + xe.bias.double()).float()

    class _ToyDec:
        def __init__(self):
            self.x_embedder = xe
            self.register_tokens = reg_tok
            self.num_register_tokens = n_reg
            self.out_channels = out_c
            self.patch_size_t = pt
            self.patch_size = ph
            self.transformer_blocks = [None] * 2

        def pos_embed(self, ids):
            return ids.float() * 0.01

    class _ToyModel:
        def __init__(self):
            self.vae_ratio = vae_ratio
            self.tile_size = tile_hw
            self.post_quant_conv = pqc
            self.decoder = _ToyDec()

        def split_tiles(self, length):
            if length <= tile_hw:
                return [0], [length], []
            return [0, length - tile_hw], [tile_hw, tile_hw], [tile_hw - (length - tile_hw)]

        def blend(self, a, b, ext, dim):
            ext = min(a.shape[dim], b.shape[dim], ext)
            pos = torch.arange(ext, dtype=b.dtype)
            wa = (1 - pos / ext).view([ext if d == (dim % b.ndim) else 1 for d in range(b.ndim)])
            wb = (pos / ext).view([ext if d == (dim % b.ndim) else 1 for d in range(b.ndim)])
            sa = [slice(None)] * b.ndim
            sb = [slice(None)] * b.ndim
            sa[dim] = slice(-ext, None)
            sb[dim] = slice(0, ext)
            blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
            if ext < b.shape[dim]:
                sr = [slice(None)] * b.ndim
                sr[dim] = slice(ext, None)
                return torch.cat([blended, b[tuple(sr)]], dim=dim)
            return blended

        def tiled_encode(self, x):
            return x

    try:
        z_in = torch.randn(1, c_in, 2, 3, 3, dtype=torch.float32)
        seen_ops: list[str] = []

        def _run_with_server(support_batch_z: bool) -> torch.Tensor:
            with tempfile.TemporaryDirectory() as td:
                sp = os.path.join(td, "h6.sock")
                srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                srv.bind(sp)
                srv.listen(4)
                stop = threading.Event()
                srv.settimeout(0.05)

                def _loop():
                    while not stop.is_set():
                        try:
                            conn, _ = srv.accept()
                        except socket.timeout:
                            continue
                        try:
                            hdr, raw = _recv_h6_nodes_style(conn)
                            seen_ops.append(hdr["op"])
                            if hdr["op"] == "vae_batch_z":
                                if not support_batch_z:
                                    _send_h6_nodes_style_raw(conn, {"ok": False, "error": "unknown op 'vae_batch_z'"}, {})
                                else:
                                    zp = raw["z_packed"]
                                    h = torch.nn.functional.linear(zp.float(), fold_w, fold_b).to(torch.bfloat16)
                                    out_p = proj(h.float()).to(torch.bfloat16)
                                    _send_h6_nodes_style_raw(conn, {"ok": True, "n": int(zp.shape[0])}, {"o_packed": out_p})
                            elif hdr["op"] == "vae_batch":
                                n_t = int(hdr["n"])
                                outs = {}
                                for i in range(n_t):
                                    xh = raw[f"x{i}"]
                                    outs[f"o{i}"] = proj(xh.float()).to(torch.bfloat16)
                                _send_h6_nodes_style_raw(conn, {"ok": True, "n": n_t}, outs)
                        finally:
                            conn.close()
                    srv.close()

                th = threading.Thread(target=_loop, daemon=True)
                th.start()
                try:
                    wrap = type("_Wrap", (), {"first_stage_model": _ToyModel()})()
                    (patched,) = nodes_3c.TTMiniMaxH3FastVAE().run(wrap, sp, tile_size=tile_hw)
                    return patched.first_stage_model.tiled_decode(z_in)
                finally:
                    stop.set()
                    th.join(THREAD_JOIN_S)

        out_packed = _run_with_server(support_batch_z=True)
        out_legacy = _run_with_server(support_batch_z=False)
        assert seen_ops == ["vae_batch_z", "vae_batch_z", "vae_batch"], f"unexpected ops: {seen_ops}"
        assert out_packed.shape == out_legacy.shape
        assert torch.allclose(out_packed, out_legacy, atol=2e-2, rtol=2e-2)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_fast_audio_vae_snake_kaiser_and_par3_exact() -> None:
    """Verify SnakeBeta cache, Kaiser filter cache, and PAR-3RES BigVGAN match stock FP32 under inference_mode."""
    import types
    import torch.nn as nn
    import torch.nn.functional as F

    class _SnakeBeta(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.alpha = nn.Parameter(torch.randn(ch) * 0.2)
            self.beta = nn.Parameter(torch.randn(ch) * 0.2)

        def forward(self, x):
            a = torch.exp(self.alpha.to(device=x.device, dtype=x.dtype)).view(1, -1, 1)
            b = torch.exp(self.beta.to(device=x.device, dtype=x.dtype)).view(1, -1, 1)
            t = torch.sin(a * x)
            return t.mul_(t).mul_((b + 1e-9).reciprocal()).add_(x)

    class _UpSample1d(nn.Module):
        def __init__(self):
            super().__init__()
            self.ratio = 2
            self.stride = 2
            self.pad = 5
            self.pad_left = 15
            self.pad_right = 15
            self.register_buffer("filter", torch.ones(1, 1, 12) / 12.0)

        def forward(self, x):
            _, c, _ = x.shape
            x = F.pad(x, (self.pad, self.pad), mode="replicate")
            x = F.conv_transpose1d(x, self.filter.to(x).expand(c, -1, -1), stride=self.stride, groups=c).mul_(self.ratio)
            return x[..., self.pad_left : -self.pad_right]

    class _LowPassFilter1d(nn.Module):
        def __init__(self):
            super().__init__()
            self.pad_left = 5
            self.pad_right = 6
            self.stride = 2
            self.register_buffer("filter", torch.ones(1, 1, 12) / 12.0)

        def forward(self, x):
            _, c, _ = x.shape
            x = F.pad(x, (self.pad_left, self.pad_right), mode="replicate")
            return F.conv1d(x, self.filter.to(x).expand(c, -1, -1), stride=self.stride, groups=c)

    class _ResBlock(nn.Module):
        def __init__(self, ch, k):
            super().__init__()
            self.up = _UpSample1d()
            self.act = _SnakeBeta(ch)
            self.lp = _LowPassFilter1d()
            self.conv = nn.Conv1d(ch, ch, k, padding=k // 2)

        def forward(self, x):
            return self.conv(self.lp(self.act(self.up(x)))) + x

    class _BigVGAN(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_upsamples = 2
            self.num_kernels = 3
            self.conv_pre = nn.Conv1d(8, 16, 3, padding=1)
            self.ups = nn.ModuleList([
                nn.ModuleList([nn.ConvTranspose1d(16, 8, 4, stride=2, padding=1)]),
                nn.ModuleList([nn.ConvTranspose1d(8, 4, 4, stride=2, padding=1)]),
            ])
            self.resblocks = nn.ModuleList(
                [_ResBlock(8, k) for k in (3, 5, 7)] + [_ResBlock(4, k) for k in (3, 5, 7)]
            )
            self.activation_post = _SnakeBeta(4)
            self.conv_post = nn.Conv1d(4, 1, 3, padding=1, bias=False)

        def forward(self, x):
            x = self.conv_pre(x)
            for i in range(self.num_upsamples):
                for u in self.ups[i]:
                    x = u(x)
                xs = None
                for j in range(self.num_kernels):
                    r = self.resblocks[i * self.num_kernels + j](x)
                    xs = r if xs is None else (xs + r)
                x = xs.div_(self.num_kernels)
            return self.conv_post(self.activation_post(x)).clamp_(-1.0, 1.0)

    torch.manual_seed(7)
    x = torch.randn(2, 8, 32)
    bv = _BigVGAN().eval()
    with torch.inference_mode(True):
        ref = bv(x).clone()

    fake_mod = types.SimpleNamespace(
        SnakeBeta=_SnakeBeta,
        UpSample1d=_UpSample1d,
        LowPassFilter1d=_LowPassFilter1d,
        BigVGAN=_BigVGAN,
    )
    assert nodes_3c._patch_audio_vae_module_classes(fake_mod) is True
    assert nodes_3c._patch_audio_vae_module_classes(fake_mod) is False  # idempotent!

    with torch.inference_mode(True):
        got1 = bv(x).clone()
        got2 = bv(x).clone()  # hits SnakeBeta & Kaiser caches!
    with torch.no_grad():
        got3 = bv(x).clone()  # works outside inference_mode after caching inside inference_mode!
    assert (got1 - ref).abs().max().item() < 1e-5
    assert (got2 - ref).abs().max().item() < 1e-5
    assert (got3 - ref).abs().max().item() < 1e-5

    # In-place weight mutation invalidates cached SnakeBeta params cleanly
    with torch.no_grad():
        bv.activation_post.alpha.add_(0.5)
        got_mut = bv(x).clone()
    assert (got_mut - got1).abs().max().item() > 1e-4


def test_server_and_audio_vae_thread_partition_no_oversubscription() -> None:
    """Verify h6_server_fast + Video VAE stitch + Audio PAR-3RES stay cleanly within EPYC physical core budget."""
    with open(os.path.join(ENGINE_DIR, "h6_server_fast.py"), "r", encoding="utf-8") as _fh:
        srv_src = _fh.read()
    with open(os.path.join(ENGINE_DIR, "h7_vae_fast.py"), "r", encoding="utf-8") as _fh:
        vae_src = _fh.read()
    with open(os.path.join(TOOLS_DIR, "h6_nodes.py"), "r", encoding="utf-8") as _fh:
        h6n_src = _fh.read()
    assert "SERVER_TORCH_CPU_THREADS = 8" in srv_src
    assert "torch.set_num_threads(SERVER_TORCH_CPU_THREADS)" in srv_src
    assert "x_all = torch.zeros(self.tp, b_card, self.S_pad, VAE_DIM, dtype=torch.bfloat16)" in vae_src
    assert "def _fast_both_fwd(" in h6n_src
    assert 'S = int(_OC["cap"].get("S", h.shape[0]))' in h6n_src
    total_threads = (
        8
        + nodes_3c.VAE_DECODE_CPU_THREADS
        + nodes_3c.AUDIO_VAE_RESBLOCK_WORKERS * nodes_3c.AUDIO_VAE_RESBLOCK_OMP_THREADS
    )
    assert total_threads <= 32, f"thread budget too high for concurrent decode: {total_threads}"


def test_card_token_refiner_rpc_and_content_hashed_lru(monkeypatch) -> None:
    """Verify preprocess_text_embeds dispatches to Cards 0,1 refine_text RPC, caches by content hash, and falls back."""
    import types
    import h6_nodes

    class _FakeDiT:
        def __init__(self):
            self.hidden_size = 5376
            self.cpu_calls = 0
            self.video_patch_proj = types.SimpleNamespace(forward=lambda r: r, out_features=5376)
            self.audio_patch_proj = types.SimpleNamespace(forward=lambda r: r, out_features=5376)
            self.final_layer = types.SimpleNamespace(forward=lambda *a, **k: a)
            self.condition_proj = types.SimpleNamespace(forward=lambda r: r)
            self.token_refiner = types.SimpleNamespace(forward=lambda r, **k: r)

        def _forward(self, *a, **k):
            return a

        def preprocess_text_embeds(self, text_states):
            self.cpu_calls += 1
            return torch.full((1, text_states.shape[1], self.hidden_size), 3.0, dtype=text_states.dtype)

    dit = _FakeDiT()
    rpc_calls = []
    monkeypatch.setitem(h6_nodes._OC, "sock", "/tmp/fake_tr.sock")
    monkeypatch.setattr(h6_nodes._Card, "connect", classmethod(lambda cls, p, timeout_s=1800: None))
    monkeypatch.setattr(h6_nodes._Card, "srv_token_refiner", True)

    def _fake_call(cls, path, op, payload=None, hdr=None):
        rpc_calls.append((op, tuple(payload["x"].shape)))
        return {"ok": True}, {"x": torch.full((payload["x"].shape[0], 5376), 7.0, dtype=torch.bfloat16)}

    monkeypatch.setattr(h6_nodes._Card, "call", classmethod(_fake_call))
    h6_nodes._oc_install(dit)

    x1 = torch.randn(1, 37, 5120, dtype=torch.bfloat16)
    x1_clone = x1.clone()  # distinct storage, identical bytes!
    y1 = dit.preprocess_text_embeds(x1)
    y2 = dit.preprocess_text_embeds(x1_clone)
    assert y1.shape == (1, 37, 5376) and float(y1[0, 0, 0]) == 7.0
    assert torch.equal(y1, y2)
    assert len(rpc_calls) == 1 and rpc_calls[0] == ("refine_text", (37, 5120))
    assert dit.cpu_calls == 0

    # Already-refined input bypasses RPC & CPU completely
    y_skip = dit.preprocess_text_embeds(y1)
    assert y_skip is y1 and len(rpc_calls) == 1

    # Server without token_refiner falls back cleanly to CPU and still caches by content hash
    monkeypatch.setattr(h6_nodes._Card, "srv_token_refiner", False)
    x2 = torch.randn(1, 19, 5120, dtype=torch.bfloat16)
    y3 = dit.preprocess_text_embeds(x2)
    y4 = dit.preprocess_text_embeds(x2.clone())
    assert float(y3[0, 0, 0]) == 3.0 and torch.equal(y3, y4)
    assert dit.cpu_calls == 1


def test_audio_vae_caches_survive_inference_mode_parameters() -> None:
    """ComfyUI VAELoader creates parameters/buffers inside torch.inference_mode(); ._version must not crash."""
    import torch.nn as nn

    class _FakeSnake(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.alpha = nn.Parameter(torch.zeros(4), requires_grad=False)
            self.beta = nn.Parameter(torch.zeros(4), requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _FakeUp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("filter", torch.ones(1, 1, 3))
            self.stride = 2
            self.ratio = 2
            self.pad = 1
            self.pad_left = 1
            self.pad_right = 1

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _FakeLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("filter", torch.ones(1, 1, 3))
            self.stride = 1
            self.pad_left = 1
            self.pad_right = 1

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _FakeMod:
        SnakeBeta = _FakeSnake
        UpSample1d = _FakeUp
        LowPassFilter1d = _FakeLP

    assert nodes_3c._patch_audio_vae_module_classes(_FakeMod) is True
    with torch.inference_mode():
        sb = _FakeSnake().eval()
        up = _FakeUp().eval()
        lp = _FakeLP().eval()
        x = torch.randn(1, 4, 8)
        y1 = sb(x)
        y2 = up(y1)
        y3 = lp(y2)
        assert y1.shape == x.shape
        assert y3.shape[1] == 4


def test_cpu_thread_cap_nested_restores_outer_cap():
    """Red-first gate (P2 #10): nested _CpuThreadCap(8) -> _CpuThreadCap(4) must restore 8 on inner exit and original on outer exit."""
    orig = torch.get_num_threads()
    try:
        torch.set_num_threads(max(orig, 12))
        base = torch.get_num_threads()
        if base < 8:
            pytest.skip(f"host torch max threads {base} < 8")
        with nodes_3c._CpuThreadCap(8):
            assert torch.get_num_threads() == 8
            with nodes_3c._CpuThreadCap(4):
                assert torch.get_num_threads() == 4
            assert torch.get_num_threads() == 8, f"inner exit failed to restore outer cap 8 (got {torch.get_num_threads()})"
        assert torch.get_num_threads() == base
    finally:
        torch.set_num_threads(orig)


def test_vae_decoder_dp4_batch_and_batch_z_no_garbage():
    """Red-first gate (4-card DP=4): H3FastVAEDecoder must populate all 4 shards cleanly on DP=4 waves,
    zero-pad unused tail shards (no uninitialized memory), and match exact tile indices for N=1,3,4,7,13,28."""
    import importlib.util
    import types
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)

    class _FakeTT:
        def __init__(self, arr: torch.Tensor):
            self.arr = arr

    captured_batches: list[torch.Tensor] = []

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.__path__ = []
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8"
    fake_ttnn.float32 = "f32"
    fake_ttnn.int32 = "i32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.Topology = types.SimpleNamespace(Linear="L", Ring="R")
    fake_ttnn.FabricConfig = types.SimpleNamespace(FABRIC_1D="1D", FABRIC_1D_RING="1DR", DISABLED="OFF")
    fake_ttnn.MathFidelity = types.SimpleNamespace(LoFi="LoFi", HiFi2="HiFi2", HiFi4="HiFi4")
    fake_ttnn.MeshDevice = object
    fake_ttnn.Tensor = _FakeTT
    fake_ttnn.SDPAProgramConfig = object
    fake_ttnn.MinimalMatmulConfig = lambda **kw: kw
    fake_ttnn.ShardTensorToMesh = lambda m, dim=0: ("shard", dim)
    fake_ttnn.ReplicateTensorToMesh = lambda m: ("rep",)
    fake_ttnn.from_torch = lambda t, **kw: (captured_batches.append(t.clone()) or _FakeTT(t.clone()))
    fake_ttnn.get_device_tensors = lambda tt: [_FakeTT(tt.arr[i : i + 1]) for i in range(tt.arr.shape[0])]
    fake_ttnn.to_torch = lambda tt: tt.arr
    fake_ttnn.deallocate = lambda tt: None
    fake_mods = {
        "ttnn": fake_ttnn,
        "models": types.ModuleType("models"),
        "models.tt_dit": types.ModuleType("models.tt_dit"),
        "models.tt_dit.models": types.ModuleType("models.tt_dit.models"),
        "models.tt_dit.models.transformers": types.ModuleType("models.tt_dit.models.transformers"),
        "models.tt_dit.models.transformers.minimax_h3": types.ModuleType("models.tt_dit.models.transformers.minimax_h3"),
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": types.SimpleNamespace(
            prepare_rope_tables=lambda *a, **k: (None, None)
        ),
        "models.tt_dit.models.vae": types.ModuleType("models.tt_dit.models.vae"),
        "models.tt_dit.models.vae.minimax_h3": types.ModuleType("models.tt_dit.models.vae.minimax_h3"),
        "models.tt_dit.models.vae.minimax_h3.rope_minimax_h3": types.SimpleNamespace(
            head_lane_permutation=lambda *a, **k: None
        ),
        "models.tt_dit.utils": types.ModuleType("models.tt_dit.utils"),
        "models.tt_dit.utils.mochi": types.SimpleNamespace(get_rot_transformation_mat=lambda: torch.eye(32)),
        "models.tt_dit.utils.tensor": types.SimpleNamespace(prepare_for_fused_swiglu=lambda w, **k: w),
        "h3_bh_kernels": types.SimpleNamespace(H3BlackholeKernels=object),
    }
    saved = {k: sys.modules.get(k) for k in fake_mods}
    try:
        sys.modules.update(fake_mods)
        spec = importlib.util.spec_from_file_location("_h7_dp4_test", str(eng_dir / "h7_vae_fast.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        dec = object.__new__(mod.H3FastVAEDecoder)
        dec.tp = 4
        dec.mesh = object()
        dec.out_dim = 8
        dec.S = 6
        dec.S_pad = 32
        dec.z_fold_w = torch.zeros(mod.VAE_DIM, 24, dtype=torch.float32)
        dec.z_fold_w[:8, :8] = torch.eye(8)
        dec.z_fold_b = torch.zeros(mod.VAE_DIM, dtype=torch.float32)
        dec.suf_tokens_bf16 = torch.zeros(mod.VAE_NUM_SUFFIX_TOKENS, mod.VAE_DIM, dtype=torch.bfloat16)
        dec._set_context = lambda rp, s: None
        dec._rep = lambda t: _FakeTT(t.repeat(4, 1, 1, 1))
        dec._run_mesh_tensor = lambda x_tt, b_card=1: _FakeTT(x_tt.arr[:, :, :, : dec.out_dim].clone())

        rope = torch.zeros(1, 6, 1, 32, 2, 2)
        for n_tiles in (1, 3, 4, 7, 13, 28):
            captured_batches.clear()
            z = torch.zeros(n_tiles, 4, 24, dtype=torch.bfloat16)
            for idx in range(n_tiles):
                z[idx, :, 0] = float(idx + 1)
                z[idx, :, 1] = float(idx * 2 + 3)
            out = dec.run_batch_z(z, rope)
            assert out.shape == (n_tiles, 4, dec.out_dim)
            for idx in range(n_tiles):
                assert torch.allclose(out[idx, :, 0].float(), torch.full((4,), float(idx + 1)))
                assert torch.allclose(out[idx, :, 1].float(), torch.full((4,), float(idx * 2 + 3)))
            if n_tiles == 4:
                assert len(captured_batches) == 1, f"4 tiles on DP=4 must run in 1 wave, took {len(captured_batches)}"
            for batch in captured_batches:
                assert torch.isfinite(batch).all(), "Uninitialized NaN/Inf in DP=4 VAE staging tensor!"
                if n_tiles == 3:
                    assert float(batch[3].abs().max()) == 0.0, "Unused card 3 on 3-tile wave must be zero-filled!"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_vae_batch_max_s_covers_1280x704_tiles_and_single_wave_dp4():
    """Wave 1A red-first: real 1280x704 VAE tiles have n_patch=2048 + 5 suffix = S=2053;
    VAE_BATCH_MAX_S must allow 1-wave b_card=7 DP=4 execution for 28 tiles."""
    import importlib.util
    import types
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)

    class _FakeTT:
        def __init__(self, arr: torch.Tensor):
            self.arr = arr

    captured_b_cards: list[int] = []
    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.__path__ = []
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8"
    fake_ttnn.float32 = "f32"
    fake_ttnn.int32 = "i32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.Topology = types.SimpleNamespace(Linear="L", Ring="R")
    fake_ttnn.FabricConfig = types.SimpleNamespace(FABRIC_1D="1D", FABRIC_1D_RING="1DR", DISABLED="OFF")
    fake_ttnn.MathFidelity = types.SimpleNamespace(LoFi="LoFi", HiFi2="HiFi2", HiFi4="HiFi4")
    fake_ttnn.MeshDevice = object
    fake_ttnn.Tensor = _FakeTT
    fake_ttnn.SDPAProgramConfig = object
    fake_ttnn.MinimalMatmulConfig = lambda **kw: kw
    fake_ttnn.ShardTensorToMesh = lambda m, dim=0: ("shard", dim)
    fake_ttnn.ReplicateTensorToMesh = lambda m: ("rep",)
    fake_ttnn.from_torch = lambda t, **kw: _FakeTT(t)
    fake_ttnn.get_device_tensors = lambda tt: [_FakeTT(tt.arr[i : i + 1]) for i in range(tt.arr.shape[0])]
    fake_ttnn.to_torch = lambda tt: tt.arr
    fake_ttnn.deallocate = lambda tt: None
    fake_mods = {
        "ttnn": fake_ttnn,
        "models": types.ModuleType("models"),
        "models.tt_dit": types.ModuleType("models.tt_dit"),
        "models.tt_dit.models": types.ModuleType("models.tt_dit.models"),
        "models.tt_dit.models.transformers": types.ModuleType("models.tt_dit.models.transformers"),
        "models.tt_dit.models.transformers.minimax_h3": types.ModuleType("models.tt_dit.models.transformers.minimax_h3"),
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": types.SimpleNamespace(
            prepare_rope_tables=lambda *a, **k: (None, None)
        ),
        "models.tt_dit.models.vae": types.ModuleType("models.tt_dit.models.vae"),
        "models.tt_dit.models.vae.minimax_h3": types.ModuleType("models.tt_dit.models.vae.minimax_h3"),
        "models.tt_dit.models.vae.minimax_h3.rope_minimax_h3": types.SimpleNamespace(
            head_lane_permutation=lambda *a, **k: None
        ),
        "models.tt_dit.utils": types.ModuleType("models.tt_dit.utils"),
        "models.tt_dit.utils.mochi": types.SimpleNamespace(get_rot_transformation_mat=lambda: torch.eye(32)),
        "models.tt_dit.utils.tensor": types.SimpleNamespace(prepare_for_fused_swiglu=lambda w, **k: w),
        "h3_bh_kernels": types.SimpleNamespace(H3BlackholeKernels=object),
    }
    saved = {k: sys.modules.get(k) for k in fake_mods}
    try:
        sys.modules.update(fake_mods)
        spec = importlib.util.spec_from_file_location("_h7_wave1a_test", str(eng_dir / "h7_vae_fast.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        assert mod.VAE_BATCH_MAX_S >= 2053, f"VAE_BATCH_MAX_S={mod.VAE_BATCH_MAX_S} blocks S=2053 b_card=7!"
        dec = object.__new__(mod.H3FastVAEDecoder)
        dec.tp = 4
        dec.mesh = object()
        dec.out_dim = 4
        dec.S = 2053
        dec.S_pad = 2080
        dec.z_fold_w = torch.zeros(mod.VAE_DIM, 24, dtype=torch.float32)
        dec.z_fold_b = torch.zeros(mod.VAE_DIM, dtype=torch.float32)
        dec.suf_tokens_bf16 = torch.zeros(mod.VAE_NUM_SUFFIX_TOKENS, mod.VAE_DIM, dtype=torch.bfloat16)
        dec._set_context = lambda rp, s: None

        def _fake_run_mesh(x_tt, b_card=1):
            captured_b_cards.append(int(b_card))
            return _FakeTT(torch.zeros(4, 1, b_card * dec.S_pad, dec.out_dim, dtype=torch.bfloat16))

        dec._run_mesh_tensor = _fake_run_mesh
        z_28 = torch.zeros(28, 2048, 24, dtype=torch.bfloat16)
        out = dec.run_batch_z(z_28, torch.zeros(1, 2053, 1, 32, 2, 2))
        assert out.shape == (28, 2048, dec.out_dim)
        assert captured_b_cards == [7], f"Expected 1 single DP=4 wave with b_card=7, got {captured_b_cards}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_decode_av_node_overlaps_video_and_audio_exact():
    """Wave 1A red-first: TTMiniMaxH3DecodeAV must decode video and audio concurrently."""
    import time
    import h3_3card_nodes as n3

    assert "TTMiniMaxH3DecodeAV" in n3.NODE_CLASS_MAPPINGS
    node = n3.TTMiniMaxH3DecodeAV()
    sleep_s = 0.08
    img_out = torch.ones((5, 16, 16, 3), dtype=torch.float32)
    aud_btc = torch.full((1, 320, 2), 0.1, dtype=torch.float32)

    class _FakeVideoVAE:
        def decode(self, samples):
            time.sleep(sleep_s)
            assert samples is expected_v
            return img_out

    class _FakeAudioVAE:
        audio_sample_rate = 32000
        def decode(self, samples):
            time.sleep(sleep_s)
            assert samples is expected_a
            return aud_btc

    expected_v = torch.zeros((1, 24, 2, 1, 1))
    expected_a = torch.zeros((1, 32, 10))
    samples = {"samples": expected_v, "audio_samples": expected_a}

    t0 = time.perf_counter()
    vid, imgs, aud = node.decode(samples, _FakeVideoVAE(), _FakeAudioVAE(), fps=24.0)
    dt = time.perf_counter() - t0
    assert dt < sleep_s * 1.65, f"Video and Audio decode ran sequentially ({dt:.3f}s >= {sleep_s * 1.65:.3f}s)!"
    assert torch.equal(imgs, img_out)
    assert aud["waveform"].shape == (1, 2, 320)
    assert torch.allclose(aud["waveform"], aud_btc.movedim(-1, 1))
    assert aud["sample_rate"] == 32000


def test_install_fast_video_save_contract():
    """Wave 1A/2C red-first: _install_fast_video_save must exist and expose fast x264 options + fallback."""
    import h3_3card_nodes as n3

    assert callable(getattr(n3, "_install_fast_video_save", None))
    assert n3.FAST_MP4_PRESET in ("ultrafast", "veryfast", "superfast", "faster")
    assert 14 <= int(n3.FAST_MP4_CRF) <= 21
    assert int(n3.FAST_MP4_THREADS) >= 8


def test_wave2_vae_dev_embed_untilize_and_parallel_d2h():
    """Wave 2 red-first: H3FastVAEDecoder supports on-device K=32 z_embed, multicore untilize, and parallel D2H."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)

    class _FakeTT:
        def __init__(self, arr, layout="TILE"):
            self.arr = arr
            self.layout = layout
            self.dtype = "bf16"

    events = []
    fake_ttnn = types.SimpleNamespace(
        bfloat16="bf16",
        bfloat8_b="bfp8",
        float32="f32",
        int32="i32",
        TILE_LAYOUT="TILE",
        ROW_MAJOR_LAYOUT="RM",
        ShardTensorToMesh=lambda mesh, dim: ("shard", dim),
        ReplicateTensorToMesh=lambda mesh: ("rep",),
        from_torch=lambda arr, **kw: _FakeTT(arr.clone()),
        linear=lambda a, b, **kw: (events.append("linear"), _FakeTT(torch.matmul(a.arr.float(), b.arr.float())))[1],
        typecast=lambda x, dt: _FakeTT(x.arr.to(torch.bfloat16)),
        untilize=lambda x, **kw: (events.append(("untilize", kw.get("use_multicore"))), _FakeTT(x.arr.clone(), layout="RM"))[1],
        get_device_tensors=lambda x: [x.arr[i : i + 1] for i in range(x.arr.shape[0])],
        to_torch=lambda x: x,
        deallocate=lambda x: None,
    )
    fake_mods = {
        "ttnn": fake_ttnn,
        "models": types.ModuleType("models"),
        "models.tt_dit": types.ModuleType("models.tt_dit"),
        "models.tt_dit.models": types.ModuleType("models.tt_dit.models"),
        "models.tt_dit.models.transformers": types.ModuleType("models.tt_dit.models.transformers"),
        "models.tt_dit.models.transformers.minimax_h3": types.ModuleType("models.tt_dit.models.transformers.minimax_h3"),
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": types.SimpleNamespace(
            prepare_rope_tables=lambda c, s, hd: (c, s)
        ),
        "models.tt_dit.models.vae": types.ModuleType("models.tt_dit.models.vae"),
        "models.tt_dit.models.vae.minimax_h3": types.ModuleType("models.tt_dit.models.vae.minimax_h3"),
        "models.tt_dit.models.vae.minimax_h3.rope_minimax_h3": types.SimpleNamespace(
            head_lane_permutation=lambda hd, r: torch.arange(hd)
        ),
        "models.tt_dit.utils": types.ModuleType("models.tt_dit.utils"),
        "models.tt_dit.utils.mochi": types.SimpleNamespace(get_rot_transformation_mat=lambda: torch.eye(32)),
        "models.tt_dit.utils.tensor": types.SimpleNamespace(prepare_for_fused_swiglu=lambda w, **k: w),
        "h3_bh_kernels": types.SimpleNamespace(H3BlackholeKernels=object),
    }
    saved = {k: sys.modules.get(k) for k in fake_mods}
    try:
        sys.modules.update(fake_mods)
        spec = importlib.util.spec_from_file_location("_h7_wave2_test", str(eng_dir / "h7_vae_fast.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        dec = object.__new__(mod.H3FastVAEDecoder)
        dec.tp = 4
        dec.mesh = object()
        dec.ck_hifi4 = "hifi4"
        dec.out_dim = 8
        dec.S = 9
        dec.S_pad = 32
        torch.manual_seed(0)
        dec.z_fold_w = torch.randn(mod.VAE_DIM, 24, dtype=torch.float32) * 0.1
        dec.z_fold_b = torch.randn(mod.VAE_DIM, dtype=torch.float32) * 0.1
        dec.suf_tokens_bf16 = torch.randn(mod.VAE_NUM_SUFFIX_TOKENS, mod.VAE_DIM, dtype=torch.bfloat16)
        w_ext = mod.build_vae_z_embed_weight(dec.z_fold_w, dec.z_fold_b, dec.suf_tokens_bf16)
        assert w_ext.shape == (1, 1, 32, mod.VAE_DIM)
        dec.z_ext_w_f32 = _FakeTT(w_ext)
        dec._set_context = lambda rp, s: None
        dec._rep = lambda t, dt=None: _FakeTT(t.repeat(4, 1, 1, 1))
        dec._run_mesh_tensor = lambda x_tt, b_card=1: _FakeTT(x_tt.arr[:, :, :, : dec.out_dim].clone())

        z = torch.randn(8, 4, 24, dtype=torch.bfloat16)
        rope = torch.zeros(1, 9, 1, 32, 2, 2)
        out = dec.run_batch_z(z, rope)
        ref = torch.nn.functional.linear(z.float(), dec.z_fold_w, dec.z_fold_b).to(torch.bfloat16)[:, :, : dec.out_dim]
        assert out.shape == (8, 4, dec.out_dim)
        assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
        assert "linear" in events, "run_batch_z must use on-device K=32 linear when z_ext_w_f32 is present"
        assert ("untilize", True) in events, "run_batch_z must call ttnn.untilize(..., use_multicore=True)"
        if getattr(dec, "_d2h_pool", None) is not None:
            dec._d2h_pool.shutdown(wait=True)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_wave2_host_superfast_mp4_audio_low_contention_and_packed_noise():
    """Wave 2/2C red-first: ultrafast CRF18 per-frame MP4, low-contention concurrent Audio VAE, enc cache, PackedNoise prefetch."""
    import types
    import h3_3card_nodes as n3

    assert n3.FAST_MP4_PRESET == "veryfast"
    assert n3.FAST_MP4_CRF == 14
    assert hasattr(n3, "AUDIO_VAE_CONCURRENT_OMP_THREADS")
    assert int(n3.AUDIO_VAE_CONCURRENT_OMP_THREADS) >= 2
    assert hasattr(n3, "_VAE_TILE_ENC_CACHE")

    class _FakeGen:
        def __init__(self, size, dtype, layout, device, seed, generator):
            self.size = size
            self.dtype = dtype
            self.layout = layout
            self.device = device
            self.seed = seed
            self.last_seed = seed
            self.generator = generator

        def __call__(self, **kw):
            return self.generate(**kw)

        def generate(self, *, mean=None, std=None, **kw):
            self.last_seed += 1
            n = torch.randn(self.size, dtype=self.dtype, layout=self.layout, device=self.device, generator=self.generator)
            return (n - n.mean()) / n.std()

    class _FakePacked:
        def __init__(self, shapes, seed):
            self.size = (1, 1, sum(int(torch.tensor(s).prod()) for s in shapes))
            self.dtype = torch.float32
            self.layout = torch.strided
            self.device = torch.device("cpu")
            self.seed = seed
            self.generator = torch.Generator(device="cpu").manual_seed(seed)
            self.streams = [_FakeGen(s, self.dtype, self.layout, self.device, seed, self.generator) for s in shapes]

        def __call__(self, **kw):
            return torch.cat([s(**kw).reshape(1, 1, -1) for s in self.streams], dim=-1)

    shapes = [(1, 4, 8, 8), (1, 2, 16)]
    ref_p = _FakePacked(shapes, seed=7919)
    ref_outs = [ref_p() for _ in range(4)]

    fake_mod = types.ModuleType("fake_res4lyf_noise_classes")
    fake_mod.GaussianNoiseGenerator = _FakeGen
    fake_mod.PackedNoiseGenerator = _FakePacked
    assert n3._patch_noise_generator_module(fake_mod) is True
    fast_p = _FakePacked(shapes, seed=7919)
    # RES4LYF passes sigma/sigma_next kwargs on every step; prefetch must stay active AND bit-exact!
    fast_outs = [fast_p(sigma=torch.tensor(0.9 - 0.1 * i), sigma_next=torch.tensor(0.8 - 0.1 * i)) for i in range(4)]
    assert getattr(fast_p, "_h3_pf_state", None) is not None, "PackedNoiseGenerator prefetch skipped sigma/sigma_next kwargs!"
    for i, (r, f) in enumerate(zip(ref_outs, fast_outs)):
        assert torch.equal(r, f), f"PackedNoiseGenerator prefetch step {i} diverged!"


def test_floor4_wave0_dense_early_target_vid_audio_par3_and_papercuts():
    """Floor 4 Wave 0 red-first: target_vid_tokens dense_early gate, Audio BigVGAN PAR-3RES during concurrent AV,
    verbose=False default, reusable r_full pack, Block-0/rest AdaLN overlap, and t_packed VAE encode RPC."""
    import importlib
    import inspect
    import socket
    import tempfile
    import threading
    import types
    from pathlib import Path

    # 1. Target-video-token dense_early gate + verbose=False + oncard_pack(out=...) + blk0 AdaLN helper
    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = lambda x, y: (x, y)
    fake_ttnn.MathFidelity = types.SimpleNamespace(LoFi=0, HiFi2=1, HiFi4=2)
    fake_ttnn.DataType = types.SimpleNamespace(BFLOAT16=0, BFLOAT8_B=1, FLOAT32=2)
    fake_ttnn.bfloat16, fake_ttnn.bfloat8_b, fake_ttnn.float32 = 0, 1, 2
    fake_mochi = types.ModuleType("models.tt_dit.utils.mochi")
    fake_mochi.get_rot_transformation_mat = lambda: None
    fake_tensor = types.ModuleType("models.tt_dit.utils.tensor")
    fake_tensor.prepare_for_fused_swiglu = lambda *a, **kw: None
    fake_adaln = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.adaln_tilerow")
    fake_adaln.tilerow_remap = lambda *a, **kw: None
    fake_attn = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3")
    fake_attn.prepare_rope_tables = lambda *a, **kw: None
    fake_attn.rope_channel_permutation = lambda *a, **kw: None
    fake_models = types.ModuleType("models")
    fake_tt_dit = types.ModuleType("models.tt_dit")
    fake_utils = types.ModuleType("models.tt_dit.utils")
    fake_dit_models = types.ModuleType("models.tt_dit.models")
    fake_dit_tf = types.ModuleType("models.tt_dit.models.transformers")
    fake_dit_h3 = types.ModuleType("models.tt_dit.models.transformers.minimax_h3")
    fake_models.tt_dit = fake_tt_dit
    fake_tt_dit.utils = fake_utils
    fake_tt_dit.models = fake_dit_models
    fake_dit_models.transformers = fake_dit_tf
    fake_dit_tf.minimax_h3 = fake_dit_h3
    fake_dit_h3.adaln_tilerow = fake_adaln
    fake_dit_h3.attention_minimax_h3 = fake_attn
    fake_utils.mochi = fake_mochi
    fake_utils.tensor = fake_tensor
    fake_h3k = types.ModuleType("h3_bh_kernels")
    for name, val in (
        ("H3BlackholeKernels", object),
        ("SPARSE_ADAPTIVE_DELTA_LOGIT", 2.0),
        ("SPARSE_HDIM_SQRT", 128.0 ** 0.5),
        ("adaptive_k_min_for_plan", lambda *a, **kw: 32),
        ("build_multiref_route_plan", lambda *a, **kw: {}),
    ):
        setattr(fake_h3k, name, val)
    injected = {
        "ttnn": fake_ttnn, "models": fake_models, "models.tt_dit": fake_tt_dit,
        "models.tt_dit.utils": fake_utils, "models.tt_dit.utils.mochi": fake_mochi,
        "models.tt_dit.utils.tensor": fake_tensor, "models.tt_dit.models": fake_dit_models,
        "models.tt_dit.models.transformers": fake_dit_tf,
        "models.tt_dit.models.transformers.minimax_h3": fake_dit_h3,
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": fake_adaln,
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": fake_attn,
        "h3_bh_kernels": fake_h3k,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    sys.modules.update(injected)
    try:
        import h6_stack_fast as h6s
        importlib.reload(h6s)
        # B2 ref2va 141f (S=72,960, target_vid=36,960) and B1 ref2va 141f (S=62,188, target_vid=36,960) MUST NOT dense_early
        assert h6s.should_use_dense_early("bfp8_sparse", 72960, 1.0, target_vid_tokens=36960) is False
        assert h6s.should_use_dense_early("bfp8_sparse", 62188, 0.95, target_vid_tokens=36960) is False
        # 243f (target_vid=62,208 >= 50,000) MUST dense_early on high sigma
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 0.95, target_vid_tokens=62208) is True
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 0.70, target_vid_tokens=62208) is False
        # Default verbose=False eliminates mid-eval synchronize_device
        sig = inspect.signature(h6s.H3FastStack.__init__)
        assert sig.parameters["verbose"].default is False
        # Reusable r_full zero-alloc packing matches oncard_pack bit-for-bit
        kinds = [(0, 4, "text"), (4, 6, "audio"), (6, 10, "video")]
        v = torch.randn(4, 16)
        a = torch.randn(2, 8)
        ref_r = h6s.oncard_pack(kinds, v, a)
        r_full = torch.ones(1, 1, 16, ref_r.shape[1], dtype=torch.float32) * 99.0
        h6s.oncard_pack_into(kinds, v, a, r_full, s_pad=16)
        assert torch.equal(r_full[0, 0, :4], torch.zeros(4, ref_r.shape[1]))
        assert torch.equal(r_full[0, 0, 4:10], ref_r)
        assert torch.equal(r_full[0, 0, 10:16], torch.zeros(6, ref_r.shape[1]))
        assert hasattr(h6s.H3FastStack, "_stage_step_mods_rm_blk0")
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    # 2. Audio BigVGAN PAR-3RES runs during _CONCURRENT_AV_STATE.active = True (dead-code bug fixed)
    class _ToyBigVGAN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_upsamples = 1
            self.num_kernels = 3
            self.conv_pre = torch.nn.Identity()
            self.ups = torch.nn.ModuleList([torch.nn.ModuleList([torch.nn.Identity()])])
            self.resblocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
            self.activation_post = torch.nn.Identity()
            self.conv_post = torch.nn.Identity()
            self.orig_called = 0

        def forward(self, x):
            self.orig_called += 1
            return x

    fake_aud_mod = types.SimpleNamespace(BigVGAN=_ToyBigVGAN)
    assert nodes_3c._patch_audio_vae_module_classes(fake_aud_mod) is True
    bv = _ToyBigVGAN().eval()
    nodes_3c._CONCURRENT_AV_STATE.active = True
    try:
        with torch.inference_mode():
            out = bv(torch.zeros(1, 2, 8))
        assert out.shape == (1, 2, 8)
        assert bv.orig_called == 0, "BigVGAN bailed out to orig_bv_fwd during concurrent AV!"
    finally:
        nodes_3c._CONCURRENT_AV_STATE.active = False

    # 3. _call_vae_encode_chunks sends t_packed and unpacks m_packed
    with tempfile.TemporaryDirectory() as td:
        sp = os.path.join(td, "h6.sock")
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sp)
        srv.listen(2)
        seen_keys = []

        def _serve():
            conn, _ = srv.accept()
            try:
                hdr, req_raw = _recv_h6_nodes_style(conn)
                seen_keys.extend(sorted(req_raw.keys()))
                tp = req_raw["t_packed"]
                _send_h6_nodes_style_raw(conn, {"ok": True, "n": tp.shape[0]}, {"m_packed": tp * 2.0})
            finally:
                conn.close()
                srv.close()

        th = threading.Thread(target=_serve)
        th.start()
        tiles = [torch.ones(1, 3, 1, 8, 8, dtype=torch.bfloat16) * (i + 1) for i in range(3)]
        got = nodes_3c._call_vae_encode_chunks(sp, tiles, max_batch_tiles=4)
        th.join(5.0)
        assert seen_keys == ["t_packed"]
        assert len(got) == 3 and all(torch.equal(g, t * 2.0) for g, t in zip(got, tiles))


def test_floor5_wave4_rust_fast_media_nodes_wiring():
    """Floor 5 Wave 4 red-first: h3_3card_nodes wires h3_fast_media stitch + YUV420P with pure-Python fallback."""
    from pathlib import Path
    import h3_3card_nodes as nodes

    src = (
        (Path(TOOLS_DIR) / "h3_3card_nodes.py").read_text(encoding="utf-8")
        + (Path(ENGINE_DIR) / "h3_3card_vae_fast.py").read_text(encoding="utf-8")
    )
    assert hasattr(nodes, "_try_import_fast_media")
    assert "unpatchify_and_stitch_ptr" in src
    assert "frames_f32_to_yuv420p_ptr" in src
    assert "H3_RUST_STITCH" in src
    assert "H3_RUST_YUV" in src


def test_floor7_stream_pipe_and_fast_save_cleanup_on_error(tmp_path, monkeypatch):
    """Floor 7 Track 3 red-first: _StreamH264Pipe and fast_save_to never leak temp MP4s on mid-init errors."""
    import types
    import pytest
    import h3_3card_nodes as nodes

    monkeypatch.setenv("H3_FAST_MP4", "1")
    monkeypatch.setenv("H3_STREAM_MP4", "1")
    monkeypatch.setenv("H3_RUST_YUV", "1")
    monkeypatch.setenv("H3_FAST_MP4_TMPFS_DIR", str(tmp_path))

    # Case 1: _StreamH264Pipe.__init__ fails inside add_stream AFTER mkstemp & av.open -> must close & unlink
    closed = []

    class _FakeOut:
        def add_stream(self, *_a, **_kw):
            raise RuntimeError("boom_add_stream")

        def close(self):
            closed.append(True)

    fake_av = types.ModuleType("av")
    fake_av.container = types.SimpleNamespace(
        OutputContainer=types.SimpleNamespace(add_stream_from_template=lambda *a, **kw: None)
    )
    fake_av.open = lambda *_a, **_kw: _FakeOut()
    monkeypatch.setitem(sys.modules, "av", fake_av)
    monkeypatch.setattr(nodes, "_try_import_fast_media", lambda: types.SimpleNamespace(frames_f32_to_yuv420p_ptr=lambda *a: b""))

    pipe = nodes._StreamH264Pipe(4, 32, 32)
    assert not pipe.active
    assert closed == [True], "open av container must be closed on __init__ failure"
    assert list(tmp_path.glob("h3_stream_v_*.mp4")) == [], "temp stream file must be unlinked on __init__ failure"

    # Case 2: fast_save_to fails in mp4_output_open_kwargs AFTER mkstemp -> must unlink h3_mp4_*.mp4
    fake_types = types.SimpleNamespace(
        VideoContainer=types.SimpleNamespace(AUTO="auto", MP4="mp4"),
        VideoCodec=types.SimpleNamespace(AUTO="auto", H264="h264"),
    )

    class _FakeVFC:
        def get_bit_depth(self):
            return 8

        def get_components(self):
            return types.SimpleNamespace(
                images=torch.zeros((4, 32, 32, 3), dtype=torch.float32),
                audio=None,
                frame_rate=24.0,
            )

        def save_to(self, *args, **kwargs):
            return None

    def _boom_open_kwargs(*_a, **_kw):
        raise RuntimeError("boom_open_kwargs")

    fake_vt = types.ModuleType("comfy_api.latest._input_impl.video_types")
    fake_vt.VideoFromComponents = _FakeVFC
    fake_vt.mp4_output_open_kwargs = _boom_open_kwargs

    fake_latest = types.ModuleType("comfy_api.latest")
    fake_latest.Types = fake_types
    fake_api = types.ModuleType("comfy_api")
    fake_api.latest = fake_latest
    fake_input_impl = types.ModuleType("comfy_api.latest._input_impl")
    fake_input_impl.video_types = fake_vt

    fake_av = types.ModuleType("av")
    fake_av.container = types.SimpleNamespace(
        OutputContainer=types.SimpleNamespace(add_stream_from_template=lambda *a, **kw: None)
    )
    monkeypatch.setitem(sys.modules, "av", fake_av)
    monkeypatch.setitem(sys.modules, "comfy_api", fake_api)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", fake_latest)
    monkeypatch.setitem(sys.modules, "comfy_api.latest._input_impl", fake_input_impl)
    monkeypatch.setitem(sys.modules, "comfy_api.latest._input_impl.video_types", fake_vt)
    monkeypatch.setattr(nodes, "_is_remote_fs", lambda _p: True)

    assert nodes._install_fast_video_save() is True
    with pytest.raises(RuntimeError, match="boom_open_kwargs"):
        _FakeVFC().save_to(str(tmp_path / "remote_out.mp4"))
    assert list(tmp_path.glob("h3_mp4_*.mp4")) == [], "staged temp mp4 must be unlinked on early failure"


def test_audio_audit_h6_nodes_cond_audio_denoise_mask_and_7arg_final(monkeypatch):
    """Track 1 red-first: h6_nodes _fast_both_fwd handles cond_audio + denoise_mask fallback; final() accepts 7 args."""
    from pathlib import Path
    import types
    import h6_nodes as hn

    # 1. Source contract for cond_audio + denoise_mask fallback in _fast_both_fwd
    src = (Path(TOOLS_DIR) / "h6_nodes.py").read_text(encoding="utf-8")
    fb_start = src.index("def _fast_both_fwd(")
    fb_end = src.index("def fwd(", fb_start)
    fb_body = src[fb_start:fb_end]
    assert '"cond_audio"' in fb_body, "_fast_both_fwd missing cond_audio in seg_t / seg_tag / has_aud_cond"
    fwd_start = fb_end
    fwd_end = src.index("dit._forward = fwd", fwd_start)
    fwd_body = src[fwd_start:fwd_end]
    assert "denoise_mask" in fwd_body and "audio_denoise_mask" in fwd_body, "fwd must bypass _fast_both_fwd on denoise masks"

    # 2. Live 7-arg FinalLayer.forward fallback (ComfyUI 0.50 passes sigma, sample_sigmas, grids)
    got_final_args = []

    class _FakeFinal:
        def forward(self, x, t_emb, video_seg, audio_seg, sigma=None, sample_sigmas=None, grids=None):
            got_final_args.append((sigma, sample_sigmas, grids))
            return "v_fallback", "a_fallback"

    class _FakeProj:
        out_features = 8

        def forward(self, rows):
            return rows

    class _FakeDiT:
        def __init__(self):
            self.video_patch_proj = _FakeProj()
            self.audio_patch_proj = _FakeProj()
            self.final_layer = _FakeFinal()

        def _forward(self, *a, **kw):
            return "orig"

    dit = _FakeDiT()
    saved_ok = hn._OC["ok"]
    saved_res = hn._OC["res"]
    try:
        hn._OC["ok"] = True
        hn._OC["res"] = None
        hn._oc_install(dit)
        v_out, a_out = dit.final_layer.forward("x", "t", (0, 1, 0), (1, 2, 0), 0.5, [1.0, 0.5], ["g"])
        assert (v_out, a_out) == ("v_fallback", "a_fallback")
        assert got_final_args == [(0.5, [1.0, 0.5], ["g"])]
    finally:
        hn._OC["ok"] = saved_ok
        hn._OC["res"] = saved_res


def test_audio_audit_ref_audio_mono_stereo_optional_vaes_and_fast_save_kwargs(tmp_path, monkeypatch):
    """Track 1 red-first: mono/multich ref audio normalized to stereo, optional vae/audio_vae, fast_save_to 0.50 kwargs & AAC bitrate."""
    import types
    import h3_3card_nodes as nodes

    # 1. _encode_ref_audio_cached normalizes mono [1, 1, L] and 4-ch [1, 4, L] -> stereo [1, 2, L]
    seen_shapes = []

    class _FakeAudioVAE:
        audio_sample_rate = 32000

        def encode(self, wav_blc):
            seen_shapes.append(tuple(wav_blc.shape))
            # ComfyUI audio_vae.encode expects [B, L, C=2] -> [B, 32, 2, T]
            return torch.zeros((1, 32, int(wav_blc.shape[-1]), 10), dtype=torch.float32)

    nodes._REF_AUD_LATENT_CACHE.clear()
    fake_avae = _FakeAudioVAE()
    z_mono, t_mono = nodes._encode_ref_audio_cached(
        fake_avae, {"waveform": torch.ones((1, 1, 3200), dtype=torch.float32), "sample_rate": 32000}
    )
    assert seen_shapes[-1] == (1, 3200, 2), f"Mono ref_audio was not normalized to stereo: {seen_shapes[-1]}"
    assert z_mono.shape == (1, 32, 2, 10) and t_mono == 10

    z_quad, _ = nodes._encode_ref_audio_cached(
        fake_avae, {"waveform": torch.ones((1, 4, 3200), dtype=torch.float32), "sample_rate": 32000}
    )
    assert seen_shapes[-1] == (1, 3200, 2), f"4-ch ref_audio was not normalized to stereo: {seen_shapes[-1]}"
    assert z_quad.shape == (1, 32, 2, 10)

    # 2. _decode_audio_latent_exact checks first_stage_model.output_sample_rate before 44100 fallback
    class _FakeDecodeAVAE:
        first_stage_model = types.SimpleNamespace(output_sample_rate=32000)

        def decode(self, z):
            return torch.zeros((1, 640, 2), dtype=torch.float32)

    dec = nodes._decode_audio_latent_exact(_FakeDecodeAVAE(), {"audio_samples": torch.zeros((1, 32, 2, 4))})
    assert dec["sample_rate"] == 32000

    # 3. Transparent AAC bitrate constant >= 192000 and discard_preencoded_streams cleans cached files
    assert getattr(nodes, "FAST_MP4_AAC_BITRATE", 0) >= 192000
    assert callable(getattr(nodes, "discard_preencoded_streams", None))
    dummy_v = tmp_path / "h3_stream_v_dummy.mp4"
    dummy_a = tmp_path / "h3_stream_a_dummy.mp4"
    dummy_v.write_bytes(b"v")
    dummy_a.write_bytes(b"a")
    with nodes._PREENCODED_VIDEO_LOCK:
        nodes._PREENCODED_VIDEO_CACHE[("dummy_v",)] = str(dummy_v)
    with nodes._PREENCODED_AUDIO_LOCK:
        nodes._PREENCODED_AUDIO_CACHE[("dummy_a",)] = str(dummy_a)
    nodes.discard_preencoded_streams()
    assert not dummy_v.exists() and not dummy_a.exists()

    # 4. fast_save_to accepts ComfyUI 0.50 kwargs (color_space, preset, chroma_subsampling) and falls back cleanly
    orig_called = []
    fake_types = types.SimpleNamespace(
        VideoContainer=types.SimpleNamespace(AUTO="auto", MP4="mp4"),
        VideoCodec=types.SimpleNamespace(AUTO="auto", H264="h264"),
    )

    class _FakeVFC2:
        def get_bit_depth(self):
            return 8

        def get_components(self):
            return types.SimpleNamespace(images=torch.zeros((4, 32, 32, 3)), audio=None, frame_rate=24.0)

        def save_to(self, path, format="auto", codec="auto", metadata=None, bit_depth=None, crf=None,
                    color_space=None, preset=None, chroma_subsampling=None):
            orig_called.append((color_space, preset, chroma_subsampling))
            return "orig_ok"

    fake_vt = types.ModuleType("comfy_api.latest._input_impl.video_types")
    fake_vt.VideoFromComponents = _FakeVFC2
    fake_latest = types.ModuleType("comfy_api.latest")
    fake_latest.Types = fake_types
    fake_api = types.ModuleType("comfy_api")
    fake_api.latest = fake_latest
    fake_input_impl = types.ModuleType("comfy_api.latest._input_impl")
    fake_input_impl.video_types = fake_vt
    fake_av = types.ModuleType("av")
    fake_av.container = types.SimpleNamespace(
        OutputContainer=types.SimpleNamespace(add_stream_from_template=lambda *a, **kw: None)
    )
    monkeypatch.setitem(sys.modules, "av", fake_av)
    monkeypatch.setitem(sys.modules, "comfy_api", fake_api)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", fake_latest)
    monkeypatch.setitem(sys.modules, "comfy_api.latest._input_impl", fake_input_impl)
    monkeypatch.setitem(sys.modules, "comfy_api.latest._input_impl.video_types", fake_vt)

    assert nodes._install_fast_video_save() is True
    res = _FakeVFC2().save_to(
        str(tmp_path / "x.mp4"),
        color_space="bt2020",
        preset="slow",
        chroma_subsampling="444",
    )
    assert res == "orig_ok" and orig_called == [("bt2020", "slow", "444")]

    # 5. fast_ref_execute matches upstream signature with optional vae=None, audio_vae=None
    fake_nmh3 = types.ModuleType("comfy_extras.nodes_minimax_h3")
    fake_nmh3.CANVAS_MULTIPLE = 32
    fake_nmh3.REF_IMAGE_SHORT_EDGE = 704
    fake_nmh3.FPS = 24
    fake_nmh3._empty_av_latent = lambda w, h, l: ({"samples": None}, l)
    fake_nmh3._resize = lambda img, tw, th, _m: img
    fake_nmh3.adapt_canvas = lambda vw, vh: (vw, vh)

    class _FakeRefNode:
        @classmethod
        def execute(cls, clip, prompt, width, height, length, ref_image_size="match", vae=None, audio_vae=None,
                    ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None):
            return None

    fake_nmh3.MiniMaxH3ReferenceToVideo = _FakeRefNode
    fake_ce = types.ModuleType("comfy_extras")
    fake_ce.nodes_minimax_h3 = fake_nmh3
    fake_nh = types.ModuleType("node_helpers")
    fake_nh.conditioning_set_values = lambda c, v: (c, v)
    fake_cio = types.SimpleNamespace(NodeOutput=lambda *a: a)
    fake_latest.io = fake_cio
    monkeypatch.setitem(sys.modules, "comfy_extras", fake_ce)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_minimax_h3", fake_nmh3)
    monkeypatch.setitem(sys.modules, "node_helpers", fake_nh)

    assert nodes._install_parallel_ref_conditioning() is True

    class _FakeClip:
        def tokenize(self, prompt, minimax_ref_items=None):
            return (prompt, minimax_ref_items)

        def encode_from_tokens_scheduled(self, tokens):
            return [("cond", tokens)]

    out_cond, _out_lat = _FakeRefNode.execute(
        clip=_FakeClip(),
        prompt="hello",
        width=1280,
        height=704,
        length=39,
        vae=None,
        audio_vae=None,
        ref_audios={"ref_audio_0": {"waveform": torch.zeros((1, 2, 1600)), "sample_rate": 32000}},
    )
    assert out_cond[0][0] == "cond"


def test_audio_audit_av_guider_applies_independent_cfg_audio_on_3d_packed_and_nested(monkeypatch):
    """Track 1 red-first: ComfyUI pack_latents returns 3D [B,1,N]; AVGuider MUST unpack & apply cfg_audio + audio_mode!"""
    import types
    import h3_3card_nodes as nodes

    def _pack(latents):
        shapes = [t.shape for t in latents]
        return torch.cat([t.reshape(t.shape[0], 1, -1) for t in latents], dim=-1), shapes

    def _unpack(comb, shapes):
        out = []
        rem = comb
        for sh in shapes:
            cut = 1
            for d in sh[1:]:
                cut *= d
            out.append(rem[:, :, :cut].reshape([rem.shape[0]] + list(sh)[1:]))
            rem = rem[:, :, cut:]
        return out

    v_c = torch.full((1, 2, 2, 2), 1.0)
    a_c = torch.full((1, 2, 4), 2.0)
    v_u = torch.full((1, 2, 2, 2), 0.5)
    a_u = torch.full((1, 2, 4), 0.2)
    packed_c, shapes = _pack([v_c, a_c])
    packed_u, _ = _pack([v_u, a_u])
    assert packed_c.ndim == 3

    class _FakeCFGGuider:
        def __init__(self, mp):
            self.model_patcher = mp
            self.inner_model = types.SimpleNamespace(latent_shapes=shapes)
            self.model_options = {}
            self.conds = {}
            self.cfg = 1.0

        def set_conds(self, pos, neg):
            self.conds = {"positive": pos, "negative": neg}

        def set_cfg(self, c):
            self.cfg = c

    fake_samplers = types.ModuleType("comfy.samplers")
    fake_samplers.CFGGuider = _FakeCFGGuider
    fake_samplers.calc_cond_batch = lambda _m, conds, _x, _t, _o: [packed_c, packed_u][: len(conds)]
    fake_samplers.sampling_function = lambda _m, _x, _t, _n, _p, _cfg, **_kw: packed_c
    fake_utils = types.ModuleType("comfy.utils")
    fake_utils.pack_latents = _pack
    fake_utils.unpack_latents = _unpack
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.samplers = fake_samplers
    fake_comfy.utils = fake_utils
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.samplers", fake_samplers)
    monkeypatch.setitem(sys.modules, "comfy.utils", fake_utils)

    # 1. cfg_video=2.0, cfg_audio=1.0 -> audio MUST equal a_c (unmodified!), NOT guided by cfg_video=2.0!
    g1 = nodes._make_av_guider(
        None, "P", "N",
        mode="cfg", cfg_video=2.0, cfg_audio=1.0,
        sigma_min=0.0, sigma_max=1.0, apg_eta=0.0, apg_norm_threshold=2.5,
    )
    out1 = g1.predict_noise(packed_c, torch.tensor([0.85]))
    v1, a1 = _unpack(out1, shapes)
    assert torch.allclose(v1, v_u + 2.0 * (v_c - v_u), atol=1e-5)
    assert torch.allclose(a1, a_c, atol=1e-5), f"Audio was guided by cfg_video instead of cfg_audio=1.0! got={a1.mean():.3f}"

    # 2. cfg_video=1.6 (apg), cfg_audio=3.0 (audio_mode='cfg') -> audio MUST equal a_u + 3.0 * (a_c - a_u)!
    g2 = nodes._make_av_guider(
        None, "P", "N",
        mode="apg", cfg_video=1.6, cfg_audio=3.0,
        sigma_min=0.0, sigma_max=1.0, apg_eta=0.0, apg_norm_threshold=2.5,
        audio_mode="cfg",
    )
    out2 = g2.predict_noise(packed_c, torch.tensor([0.85]))
    v2, a2 = _unpack(out2, shapes)
    expected_a2 = a_u + 3.0 * (a_c - a_u)
    assert torch.allclose(a2, expected_a2, atol=1e-5), f"Audio CFG failed: got={a2.mean():.3f}, expected={expected_a2.mean():.3f}"
    # Video APG must NOT be polluted by audio norm either
    expected_v2 = nodes._apg_combine(v_c, v_u, 1.6, "apg", 0.0, 2.5)
    assert torch.allclose(v2, expected_v2, atol=1e-5)


def test_floor11_parallel_ref_cond_patches_comfy050_node_mappings(monkeypatch) -> None:
    """Floor 11 Track 1.2 red-first: _install_parallel_ref_conditioning patches live ComfyUI 0.50.0 NODE_CLASS_MAPPINGS module too."""
    import types
    import h3_3card_nodes as c3

    # Simulate ComfyUI 0.50.0 loading comfy_extras/nodes_minimax_h3.py under its full-path module key
    fake_mod_name = "./comfy/comfy_extras/nodes_minimax_h3"
    fake_mod = types.ModuleType(fake_mod_name)
    fake_mod.CANVAS_MULTIPLE = 32
    fake_mod.REF_IMAGE_SHORT_EDGE = 2048
    fake_mod.FPS = 24
    fake_mod._empty_av_latent = lambda w, h, l: ({}, l)
    fake_mod._resize = lambda img, w, h, m: img
    fake_mod.adapt_canvas = lambda w, h: (w, h)

    class _LiveRefNode:
        __module__ = fake_mod_name

        @classmethod
        def execute(cls, *a, **kw):
            return "UNPATCHED_REF"

    class _LiveImgNode:
        __module__ = fake_mod_name

        @classmethod
        def execute(cls, *a, **kw):
            return "UNPATCHED_IMG"

    fake_mod.MiniMaxH3ReferenceToVideo = _LiveRefNode
    fake_mod.MiniMaxH3ImageToVideo = _LiveImgNode

    fake_nodes = types.ModuleType("nodes")
    fake_nodes.NODE_CLASS_MAPPINGS = {
        "MiniMaxH3ReferenceToVideo": _LiveRefNode,
        "MiniMaxH3ImageToVideo": _LiveImgNode,
    }
    fake_nh = types.ModuleType("node_helpers")
    fake_nh.conditioning_set_values = lambda c, v: c
    fake_cio = types.ModuleType("comfy_api.latest")
    fake_cio.io = types.SimpleNamespace(NodeOutput=lambda *a: a)

    monkeypatch.setitem(sys.modules, fake_mod_name, fake_mod)
    monkeypatch.setitem(sys.modules, "nodes", fake_nodes)
    monkeypatch.setitem(sys.modules, "node_helpers", fake_nh)
    monkeypatch.setitem(sys.modules, "comfy_api", types.ModuleType("comfy_api"))
    monkeypatch.setitem(sys.modules, "comfy_api.latest", fake_cio)

    ok = c3._install_parallel_ref_conditioning()
    assert ok is True
    assert getattr(_LiveRefNode.execute, "_h3_parallel_cond", False) is True
    assert getattr(_LiveImgNode.execute, "_h3_parallel_cond", False) is True


def test_floor12_h7_vae_enc_persistent_prep_pool_and_d2h_key_hw() -> None:
    """Floor 12 Item 9 red-first: H3FastVAEEncoder reuses persistent _prep_pool and includes (h, w) in d2h_key."""
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src = (eng_dir / "h7_vae_enc_fast.py").read_text(encoding="utf-8")
    assert "_prep_pool" in src
    assert "with ThreadPoolExecutor(max_workers=1)" not in src
    assert "d2h_key = (int(b_t), int(b_h), int(b_w), int(frames_per_card))" in src


def test_floor13_vae_shm_mmap_copy_zero_warning_and_wave_overwrite_parity() -> None:
    """Floor 13 Track 1 Item 4 red-first: _open_vae_shm_view uses ACCESS_COPY (0 PyTorch UserWarning) with max_abs==0.0 across SHM wave overwrites."""
    import warnings
    from pathlib import Path
    import h3_3card_nodes as n3

    shm_name = f"{n3.VAE_SHM_PREFIX}test_f13_mmap_{os.getpid()}.bin"
    shm_path = Path(n3.VAE_SHM_DIR) / shm_name
    t1 = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    t2 = (torch.arange(32, dtype=torch.bfloat16) * 2.0 + 3.0).reshape(4, 8)
    b1 = t1.view(torch.uint8).numpy().tobytes()
    b2 = t2.view(torch.uint8).numpy().tobytes()
    try:
        shm_path.write_bytes(b1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            v1 = n3._open_vae_shm_view({"name": shm_name, "shape": [4, 8], "dtype": "bfloat16", "nbytes": len(b1)})
        non_writable_warns = [w for w in caught if "not writable" in str(w.message)]
        assert not non_writable_warns, f"Unexpected non-writable UserWarning: {non_writable_warns}"
        assert float((v1 - t1).abs().max().item()) == 0.0

        # Simulate h6_server_fast reusing the exact same SHM slot (same inode) for Wave 2 via in-place write
        with open(shm_path, "r+b") as fh:
            fh.seek(0)
            fh.write(b2)
            fh.flush()
        with warnings.catch_warnings(record=True) as caught2:
            warnings.simplefilter("always")
            v2 = n3._open_vae_shm_view({"name": shm_name, "shape": [4, 8], "dtype": "bfloat16", "nbytes": len(b2)})
        assert not [w for w in caught2 if "not writable" in str(w.message)]
        assert float((v2 - t2).abs().max().item()) == 0.0
    finally:
        with n3._VAE_SHM_LOCK:
            entry = n3._VAE_SHM_MAP.pop(str(shm_path), None)
            if entry is not None:
                try:
                    entry[1].close()
                except Exception:
                    pass
                try:
                    os.close(entry[0])
                except OSError:
                    pass
        try:
            shm_path.unlink()
        except OSError:
            pass


def test_floor13_vae_weights_skip_lean_loader_guard_and_lazy_encoder_fallback(tmp_path: Path, monkeypatch) -> None:
    """Floor 13 Track 3 Item 9 red-first: H3_VAE_WEIGHTS=skip skips decoder.transformer_blocks + encoder, guards blocks, and lazy-hydrates encoder."""
    import safetensors.torch as st
    import torch.nn as nn
    import h3_3card_nodes as n3

    # 1. Mode parser: default 'load', accepts 'skip', refuses typos loudly
    monkeypatch.delenv("H3_VAE_WEIGHTS", raising=False)
    assert n3._vae_weight_mode() == "load"
    monkeypatch.setenv("H3_VAE_WEIGHTS", "skip")
    assert n3._vae_weight_mode() == "skip"
    monkeypatch.setenv("H3_VAE_WEIGHTS", "lite")
    with pytest.raises(ValueError, match="H3_VAE_WEIGHTS"):
        n3._vae_weight_mode()
    monkeypatch.delenv("H3_VAE_WEIGHTS", raising=False)

    # 2. Header classification: Video VAE True, Image VAE (proj_out=768) False, other False
    vae_path = tmp_path / "minimax_h3_video_vae_fp16.safetensors"
    tensors = {
        "decoder.transformer_blocks.0.scale1": torch.ones(4, dtype=torch.float16),
        "decoder.transformer_blocks.0.attn.to_qkv.weight": torch.zeros((12, 4), dtype=torch.float16),
        "encoder.conv_in.weight": torch.full((4, 3, 1, 1, 1), 0.5, dtype=torch.float16),
        "encoder.conv_in.bias": torch.full((4,), 0.25, dtype=torch.float16),
        "decoder.proj_out.weight": torch.ones((12288, 4), dtype=torch.float16),
        "decoder.x_embedder.weight": torch.ones((4, 24), dtype=torch.float16),
        "post_quant_conv.weight": torch.ones((24, 24, 1, 1, 1), dtype=torch.float16),
        "quant_conv.weight": torch.ones((48, 48, 1, 1, 1), dtype=torch.float16),
        "latents_mean": torch.zeros(24, dtype=torch.float16),
        "latents_std": torch.ones(24, dtype=torch.float16),
    }
    st.save_file(tensors, str(vae_path))
    hdr = n3._read_safetensors_header(str(vae_path))
    assert n3._is_h3_video_vae_header(hdr) is True

    img_vae_hdr = dict(hdr, **{"decoder.proj_out.weight": {"dtype": "F16", "shape": [768, 1024], "data_offsets": [0, 10]}})
    assert n3._is_h3_video_vae_header(img_vae_hdr) is False
    assert n3._is_h3_video_vae_header({"audio.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}) is False

    # 3. Lean state dict loads small host tensors on CPU and puts skipped blocks/encoder on meta
    sd, _meta, skipped, nbytes = n3._lean_h3_video_vae_sd(str(vae_path))
    assert sd["post_quant_conv.weight"].device.type == "cpu"
    assert sd["latents_mean"].device.type == "cpu"
    assert sd["decoder.transformer_blocks.0.attn.to_qkv.weight"].device.type == "meta"
    assert sd["encoder.conv_in.weight"].device.type == "meta"
    assert "decoder.transformer_blocks.0.attn.to_qkv.weight" in skipped
    assert "encoder.conv_in.weight" in skipped
    assert nbytes > 0

    # 4. Forward guards refuse skipped decoder blocks AND lazy hydration restores encoder.* cleanly!
    class _ToyBlk(nn.Module):
        def forward(self, x):
            return x

    class _ToyEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_in = nn.Conv3d(3, 4, kernel_size=1)
            with torch.no_grad():
                self.conv_in.weight.zero_()
                self.conv_in.bias.zero_()

        def forward(self, x):
            return self.conv_in(x)

    class _ToyVae(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = nn.Module()
            self.decoder.transformer_blocks = nn.ModuleList([_ToyBlk()])
            self.encoder = _ToyEnc()

    toy = _ToyVae()
    toy._h3_vae_skipped_path = str(vae_path)
    toy._h3_vae_encoder_loaded = False
    n3._arm_vae_skip_guards(toy, "H3_VAE_WEIGHTS=skip")
    with pytest.raises(RuntimeError, match="H3_VAE_WEIGHTS=load"):
        toy.decoder.transformer_blocks[0](torch.zeros(1))
    with pytest.raises(RuntimeError, match="H3_VAE_WEIGHTS=load"):
        toy.encoder(torch.zeros((1, 3, 1, 1, 1)))

    # Hydrate encoder on demand for unsupported CPU encode shape fallback -> guard removed, exact weights loaded!
    n3._hydrate_skipped_vae_encoder(toy)
    assert toy._h3_vae_encoder_loaded is True
    assert float((toy.encoder.conv_in.weight - 0.5).abs().max().item()) == 0.0
    assert float((toy.encoder.conv_in.bias - 0.25).abs().max().item()) == 0.0
    out_enc = toy.encoder(torch.ones((1, 3, 1, 1, 1)))
    assert out_enc.shape == (1, 4, 1, 1, 1)


def test_polish_h3_3card_nodes_split_proxy_and_exports(monkeypatch) -> None:
    """Wave 3 red-first: h3_3card_nodes splits cleanly into h3_3card_{vae_fast,ref_cond}, works under spec_from_file_location, and propagates monkeypatches."""
    import importlib.util
    from pathlib import Path

    pytest.importorskip("torch")
    import h3_3card_nodes as n3

    # Both leaf modules exist and are imported cleanly via facade without circular cross-imports
    import h3_3card_vae_fast as vae_mod
    import h3_3card_ref_cond as ref_mod

    assert not hasattr(vae_mod, "h3_3card_ref_cond")
    assert not hasattr(ref_mod, "h3_3card_vae_fast")

    # Key extracted classes/functions stay exported on facade h3_3card_nodes
    for sym in (
        "_CpuThreadCap",
        "_StreamH264Pipe",
        "_try_import_fast_media",
        "_stitch_decoded_tiles_fast",
        "TTMiniMaxH3FastVAE",
        "_install_fast_video_save",
        "_read_safetensors_header",
        "_lean_h3_video_vae_sd",
        "_reload_lean_vae_patcher",
        "_stitch_encoded_tiles",
        "_batch_encode_ref_images",
        "_batch_encode_ref_videos",
        "_encode_ref_audio_cached",
        "_install_parallel_ref_conditioning",
        "_install_async_gaussian_noise_prefetch",
    ):
        assert hasattr(n3, sym), f"Missing facade export: {sym}"

    # Loading h3_3card_nodes via spec_from_file_location WITHOUT sys.modules registration must not raise KeyError
    nodes_path = Path(TOOLS_DIR) / "h3_3card_nodes.py"
    spec = importlib.util.spec_from_file_location("_test_h3_3card_isolated", str(nodes_path))
    assert spec is not None and spec.loader is not None
    iso = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(iso)
    assert "_test_h3_3card_isolated" not in sys.modules
    assert hasattr(iso, "TTMiniMaxH3FastVAE") and hasattr(iso, "_StreamH264Pipe")

    # Monkeypatching _try_import_fast_media on facade reaches thin _StreamH264Pipe subclass
    seen = []

    def _spy_fm():
        seen.append(1)
        return None

    monkeypatch.setattr(n3, "_try_import_fast_media", _spy_fm)
    cap_obj = n3._CpuThreadCap(2)
    assert cap_obj is not None
    pipe = n3._StreamH264Pipe(4, 32, 32)
    assert pipe._n3_mod is not None
    assert len(seen) == 1
    assert pipe._n3_mod._try_import_fast_media() is None and len(seen) == 2

    # VULN-1: loading a second isolated copy under the same module name "h3_3card_nodes" must NOT alias sys.modules["h3_3card_nodes"]
    spec_same = importlib.util.spec_from_file_location("h3_3card_nodes", str(nodes_path))
    assert spec_same is not None and spec_same.loader is not None
    dup = importlib.util.module_from_spec(spec_same)
    spec_same.loader.exec_module(dup)
    orig_tried = n3._FAST_MEDIA_TRIED
    dup._FAST_MEDIA_TRIED = not orig_tried
    assert dup._FACADE._FAST_MEDIA_TRIED == (not orig_tried)
    dup._FACADE._FAST_MEDIA_TRIED = not orig_tried
    assert n3._FAST_MEDIA_TRIED == orig_tried
    assert dup._FAST_MEDIA_TRIED == (not orig_tried)

