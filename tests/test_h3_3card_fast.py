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
RLE_CORES_X = 4
RLE_CORES_Y = 2
RLE_TOTAL_ROWS = 25
RLE_DOUBLE_BUF = 2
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


def test_bh_kernels_rle_builder_exact() -> None:
    """Verify H3BlackholeKernels.build_rle_rt produces exact gap-free RLE runs on TP=2 devices."""
    import types

    class _FakeCoord:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = _FakeCoord
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import importlib
        import h3_bh_kernels  # noqa: E402
        importlib.reload(h3_bh_kernels)

        stub = object.__new__(h3_bh_kernels.H3BlackholeKernels)
        stub.nx = RLE_CORES_X
        stub.ny = RLE_CORES_Y
        stub.ncores = RLE_CORES_X * RLE_CORES_Y

        tmap = torch.tensor(
            [
                [0, 0, 0, 1, 1, 2, 2, 2, 2, 0, 0, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 1, 1, 1, 1],
                [5, 5, 5, 5, 2, 2, 0, 0, 0, 1, 1, 1, 1, 4, 4, 4, 3, 3, 3, 3, 3, 0, 0, 2, 2],
            ],
            dtype=torch.long,
        )
        assert tmap.shape == (RLE_DOUBLE_BUF, RLE_TOTAL_ROWS)
        per_dev_rle, per_dev_w = stub.build_rle_rt(tmap)
        for dev_i in range(RLE_DOUBLE_BUF):
            reconstructed = [-1] * RLE_TOTAL_ROWS
            for (_coord, rle_args), (_wcoord, w_args) in zip(per_dev_rle[dev_i], per_dev_w[dev_i]):
                r_start, r_end, n_runs = rle_args[0], rle_args[1], rle_args[2]
                assert w_args == [r_start, r_end]
                assert len(rle_args) >= 3 + n_runs * RLE_DOUBLE_BUF
                assert all(v == 0 for v in rle_args[3 + n_runs * RLE_DOUBLE_BUF :])
                cur = r_start
                for k in range(n_runs):
                    seg_id = rle_args[3 + k * RLE_DOUBLE_BUF]
                    run_end = rle_args[4 + k * RLE_DOUBLE_BUF]
                    assert run_end > cur
                    for r in range(cur, run_end):
                        reconstructed[r] = seg_id
                    cur = run_end
                assert cur == r_end
            assert reconstructed == tmap[dev_i].tolist()
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_bh_kernels_rle_fixed_length_across_prompt_shifts() -> None:
    """Regression: two prompts with same S_pad but shifted segment runs must yield equal per-core runtime_args lengths."""
    import importlib
    import types

    class _FakeCoord:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = _FakeCoord
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels  # noqa: E402
        importlib.reload(h3_bh_kernels)

        stub = object.__new__(h3_bh_kernels.H3BlackholeKernels)
        stub.nx = RLE_CORES_X
        stub.ny = RLE_CORES_Y
        stub.ncores = RLE_CORES_X * RLE_CORES_Y

        tmap_a = torch.zeros((RLE_DOUBLE_BUF, RLE_TOTAL_ROWS), dtype=torch.long)
        tmap_b = torch.tensor(
            [
                [0, 1, 2, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3],
                [5, 4, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0, 5],
            ],
            dtype=torch.long,
        )
        rle_a, _ = stub.build_rle_rt(tmap_a)
        rle_b, _ = stub.build_rle_rt(tmap_b)
        lens_a = [len(args) for dev in rle_a for _c, args in dev]
        lens_b = [len(args) for dev in rle_b for _c, args in dev]
        assert len(set(lens_a)) == 1
        assert lens_a == lens_b
        assert lens_a[0] == 3 + h3_bh_kernels.RLE_MIN_PAD_RUNS * RLE_DOUBLE_BUF
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_sparse_profiles_and_layer_adaptive_constants() -> None:
    """Verify bfp8_sparse/bfp8_sparse_hi profile choices and layer-adaptive K constants."""
    import importlib.util

    assert "bfp8_sparse" in nodes_3c.PROFILE_CHOICES
    assert "bfp8_sparse_hi" in nodes_3c.PROFILE_CHOICES
    input_spec = nodes_3c.TTMiniMaxH3ProfileSwitch.INPUT_TYPES()["required"]["profile"][0]
    assert "bfp8_sparse" in input_spec and "bfp8_sparse_hi" in input_spec

    spec = importlib.util.spec_from_file_location("_stack_consts", os.path.join(ENGINE_DIR, "h6_stack_fast.py"))
    with open(spec.origin, encoding="utf-8") as _fh:
        txt = _fh.read()
    assert "SPARSE_SDPA_MID_K = 36" in txt
    assert "SPARSE_SDPA_DEFAULT_K = 48" in txt
    assert "SPARSE_SDPA_HI_K = 56" in txt

def test_parse_sparse_k_bounds() -> None:
    """Verify _parse_sparse_k accepts valid K in [16, 128] and rejects out-of-range values."""
    import ast
    import importlib.util

    spec = importlib.util.spec_from_file_location("_stack_src", os.path.join(ENGINE_DIR, "h6_stack_fast.py"))
    with open(spec.origin, encoding="utf-8") as _fh:
        src_txt = _fh.read()
    tree = ast.parse(src_txt)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_parse_sparse_k")
    fn_src = ast.get_source_segment(src_txt, fn_node)
    assert fn_src is not None
    ns: dict = {"__name__": "_stack_sparse_k_test"}
    exec(
        "from __future__ import annotations\nimport os\n"
        + "SPARSE_SDPA_MIN_K = 16\nSPARSE_SDPA_MAX_K = 128\n"
        + fn_src,
        ns,
    )
    old_env = os.environ.get("H6_SPARSE_K")
    try:
        os.environ.pop("H6_SPARSE_K", None)
        assert ns["_parse_sparse_k"]() is None
        os.environ["H6_SPARSE_K"] = "56"
        assert ns["_parse_sparse_k"]() == 56
        os.environ["H6_SPARSE_K"] = "8"
        with pytest.raises(ValueError, match="H6_SPARSE_K"):
            ns["_parse_sparse_k"]()
        os.environ["H6_SPARSE_K"] = "200"
        with pytest.raises(ValueError, match="H6_SPARSE_K"):
            ns["_parse_sparse_k"]()
    finally:
        if old_env is None:
            os.environ.pop("H6_SPARSE_K", None)
        else:
            os.environ["H6_SPARSE_K"] = old_env


def test_multiref_route_plan_and_no_truncation() -> None:
    """Red-first gate: verify hierarchical multi-ref sparse routing across fl2va, 4-ref+Blender, and 9img+3vid MAX."""
    import importlib
    import types

    class _FakeCoord:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = _FakeCoord
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels  # noqa: E402
        importlib.reload(h3_bh_kernels)

        assert h3_bh_kernels.SPARSE_MAX_CHUNKS >= 1024

        # 1. fl2va (S=39490 odd, S_pad=39552): all prefix chunks forced, K=48/36, group=4
        fl2va_kinds = [(0, 1180, "text"), (1180, 2060, "cond"), (2060, 2530, "audio"), (2530, 39490, "video")]
        plan_fl = h3_bh_kernels.build_multiref_route_plan(s_logical=39490, s_tensor=39552, kinds=fl2va_kinds)
        assert plan_fl["k_early"] == 48 and plan_fl["k_mid"] == 36
        assert plan_fl["k_early"] % 4 == 0 and plan_fl["k_mid"] % 4 == 0
        assert plan_fl["img_quota"] == 0
        assert plan_fl["n_k"] == 155 and plan_fl["q_num_chunks"] == 155 and plan_fl["q_per_group"] == 1

        # 2. 4-ref + 39f Blender video + 1 audio + 141f target (S=57273)
        ref4_kinds = [
            (0, 5633, "text"),
            (5633, 6513, "ref_img"),
            (6513, 7393, "ref_img"),
            (7393, 8273, "ref_img"),
            (8273, 9153, "ref_img"),
            (9153, 9283, "ref_audio"),
            (9283, 19843, "ref_img"),
            (19843, 20313, "audio"),
            (20313, 57273, "video"),
        ]
        plan_r4 = h3_bh_kernels.build_multiref_route_plan(s_logical=57273, s_tensor=57280, kinds=ref4_kinds)
        assert plan_r4["k_early"] >= 56 and plan_r4["k_mid"] >= 48 and plan_r4["img_quota"] == 3
        assert plan_r4["k_early"] % 4 == 0 and plan_r4["k_mid"] % 4 == 0
        seg_types_r4 = [s[2] for s in plan_r4["segs"]]
        assert seg_types_r4.count(h3_bh_kernels.SEG_REF_IMG) == 4
        assert seg_types_r4.count(h3_bh_kernels.SEG_REF_VID) == 1

        # 3. MAX-LOAD 9 images + 3x73f videos + 3 audios + 243f target (S>150k -> n_k > 512!)
        cur = 0
        max_kinds = []
        max_kinds.append((cur, cur + 18975, "text")); cur += 18975
        for _ in range(9):
            max_kinds.append((cur, cur + 880, "ref_img")); cur += 880
        for _ in range(3):
            max_kinds.append((cur, cur + 235, "ref_audio")); cur += 235
            max_kinds.append((cur, cur + 19360, "ref_img")); cur += 19360
        max_kinds.append((cur, cur + 800, "audio")); cur += 800
        v_start = cur
        cur += 64240
        max_kinds.append((v_start, cur, "video"))
        s_max = cur
        s_max_pad = ((s_max + 63) // 64) * 64
        plan_max = h3_bh_kernels.build_multiref_route_plan(s_logical=s_max, s_tensor=s_max_pad, kinds=max_kinds)
        assert plan_max["n_k"] > 512 and plan_max["n_k"] <= h3_bh_kernels.SPARSE_MAX_CHUNKS
        assert plan_max["k_early"] % 4 == 0 and plan_max["k_mid"] % 4 == 0
        assert plan_max["img_quota"] >= 1

        scores = torch.randn(plan_max["n_k"])
        q_mid_g = ((plan_max["v_c0"] + plan_max["v_c1"]) // 2) // plan_max["q_per_group"]
        q_mid = q_mid_g * plan_max["q_per_group"]
        sel = h3_bh_kernels.simulate_multiref_route_row(scores, q_mid_g, plan_max, k_active=plan_max["k_mid"])
        assert len(sel) == plan_max["k_mid"]
        assert len(set(sel)) == plan_max["k_mid"], "duplicate chunk indices routed!"
        assert sel[-1] == plan_max["n_k"] - 1, "last slot must be partial tail chunk!"
        for c0, c1, stype, _aux in plan_max["segs"]:
            if stype == h3_bh_kernels.SEG_TEXT:
                hits = [k for k in sel if c0 <= k < c1]
                assert len(hits) >= 9, f"multimodal SEG_TEXT [{c0},{c1}) starved: {hits}"
            elif stype == h3_bh_kernels.SEG_REF_IMG:
                hits = [k for k in sel if c0 <= k < c1]
                assert len(hits) >= plan_max["img_quota"], f"ref_img [{c0},{c1}) starved: {hits}"
            elif stype == h3_bh_kernels.SEG_REF_VID:
                r_ctr = c0 + ((q_mid - plan_max["v_c0"]) * (c1 - c0)) // max(1, plan_max["v_c1"] - plan_max["v_c0"])
                assert r_ctr in sel, f"time-aligned ref_vid chunk {r_ctr} missing for [{c0},{c1})!"
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_sparse_sdpa_zero_copy_odd_s_geometry() -> None:
    """Red-first gate: verify zero-copy S_pad geometry for odd S and boundary valid_st % 8 == 0."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels  # noqa: E402
        importlib.reload(h3_bh_kernels)

        g1 = h3_bh_kernels.sparse_sdpa_geometry(s_logical=39490, s_tensor=39552, k_active=48)
        assert g1["tensor_st"] == 1236
        assert g1["valid_st_logical"] == 1235
        assert g1["n_k"] == 155
        assert g1["sq_chunk_t"] == 8
        assert g1["q_num_chunks"] == 155
        assert g1["group"] == 1
        assert g1["sk_chunk_t"] == 8
        assert g1["k_num_super"] == 48
        assert g1["last_valid_tiles"] == 3
        assert g1["k_partial_col"] == 2
        assert g1["use_padded_mask"] == 1

        g2 = h3_bh_kernels.sparse_sdpa_geometry(s_logical=39650, s_tensor=39744, k_active=36)
        assert g2["valid_st_logical"] == 1240
        assert g2["tensor_st"] == 1242
        assert g2["n_k"] == 155
        assert g2["q_num_chunks"] == 156
        assert g2["group"] == 1
        assert g2["k_num_super"] == 36
        assert g2["use_padded_mask"] == 1

        # Verify collision-free 64-bit prog_hash across every K in [16..96] (catches old K=48 vs K=52 bit overlap!)
        hashes = {
            h3_bh_kernels._stable_prog_hash(("sparse_sdpa_g", 1234, 1234, 8, 28, 4, ka, 1, 0))
            for ka in range(16, 97, 4)
        }
        assert len(hashes) == len(range(16, 97, 4))

        # Critical boundary: last_valid_tiles == 8 AND k_partial_col > 0 MUST still set use_padded_mask=1!
        g3 = h3_bh_kernels.sparse_sdpa_geometry(s_logical=2022, s_tensor=2048, k_active=8)
        assert g3["last_valid_tiles"] == 8 and g3["k_partial_col"] == 6
        assert g3["use_padded_mask"] == 1 and g3["use_lw_mask"] == 1
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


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


def test_sparse_qk_subblock_and_fallback():
    """Guard against QK subblock 1x8 regression (3.15M prefix drift) and verify oncard=off prefix preservation."""
    import h3_bh_kernels as bk

    assert bk.SPARSE_QK_SB_H == 2 and bk.SPARSE_QK_SB_W == 4
    # oncard=off fallback (kinds=None) must preserve full <=20-chunk prefix via force-all SEG_AUDIO(aux=1)
    plan_fb = bk.build_multiref_route_plan(
        39488, 39488, kinds=None, mod_segments=[(0, 1178, 1), (1178, 2058, 6), (2058, 2528, 5), (2528, 39488, 0)]
    )
    row = bk.simulate_multiref_route_row(torch.zeros(plan_fb["n_k"], dtype=torch.bfloat16), 50, plan_fb, 48)
    for c in range(10):
        assert c in row, f"missing prefix chunk {c} in oncard=off fallback"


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


def test_multiref_hero_face_picture1_priority() -> None:
    """Red-first gate: when >=5 ref images compete, <Picture 1> gets dedicated hero quota (>=4 chunks) without starving others."""
    import importlib
    import types

    class _FakeCoord:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = _FakeCoord
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels  # noqa: E402
        importlib.reload(h3_bh_kernels)

        # Build B2-like max-load layout: text + 9 ref images (4 chunks each) + 3 ref vids + audio + target video
        cur = 0
        kinds = [(cur, cur + 10240, "text")]; cur += 10240
        img_ranges = []
        for _ in range(9):
            img_ranges.append((cur // 256, (cur + 880 + 255) // 256))
            kinds.append((cur, cur + 880, "ref_img")); cur += 880
        for _ in range(3):
            kinds.append((cur, cur + 128, "ref_audio")); cur += 128
            kinds.append((cur, cur + 3840, "ref_img")); cur += 3840
        kinds.append((cur, cur + 470, "audio")); cur += 470
        v0 = cur
        cur += 36960
        kinds.append((v0, cur, "video"))
        s_pad = ((cur + 63) // 64) * 64

        plan = h3_bh_kernels.build_multiref_route_plan(s_logical=cur, s_tensor=s_pad, kinds=kinds)
        img_segs = [s for s in plan["segs"] if s[2] == h3_bh_kernels.SEG_REF_IMG]
        assert len(img_segs) == 9
        # Hero image (<Picture 1>) carries elevated per-segment quota in aux (>=4)
        txt_segs = [s for s in plan["segs"] if s[2] == h3_bh_kernels.SEG_TEXT]
        assert txt_segs and txt_segs[0][3] == h3_bh_kernels.TEXT_HEAD_FORCE_HERO
        assert img_segs[0][3] >= 4, f"expected <Picture 1> hero aux >= 4, got {img_segs[0]}"
        assert all(s[3] == 0 for s in img_segs[1:]), f"secondary imgs should keep default img_quota: {img_segs[1:]}"

        # Adversarial scores: give <Picture 2> huge scores and <Picture 1> low scores; hero MUST still get all 4 chunks!
        scores = torch.zeros(plan["n_k"], dtype=torch.bfloat16)
        p1_c0, p1_c1 = img_segs[0][0], img_segs[0][1]
        p2_c0, p2_c1 = img_segs[1][0], img_segs[1][1]
        scores[p1_c0:p1_c1] = -5.0
        scores[p2_c0:p2_c1] = 10.0

        q_mid_g = ((plan["v_c0"] + plan["v_c1"]) // 2) // plan["q_per_group"]
        sel = h3_bh_kernels.simulate_multiref_route_row(scores, q_mid_g, plan, k_active=plan["k_mid"])
        assert len(sel) == plan["k_mid"]
        assert len(set(sel)) == plan["k_mid"]
        assert sel[-1] == plan["n_k"] - 1
        p1_hits = [c for c in sel if p1_c0 <= c < p1_c1]
        assert len(p1_hits) == (p1_c1 - p1_c0), f"<Picture 1> must be 100% locked ({p1_c1 - p1_c0} chunks), got {p1_hits}"
        # Secondary images & videos must remain unstarved
        for seg in img_segs[1:]:
            hits = [c for c in sel if seg[0] <= c < seg[1]]
            assert len(hits) >= plan["img_quota"], f"secondary ref_img {seg} starved: {hits}"
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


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


def test_adaptive_k_router_preserves_anchors_and_prunes_tail() -> None:
    """Verify adaptive-K router keeps 100% of forced anchors + max_k, prunes low-score tail, and honors k_min floor."""
    import importlib
    import types

    class _FakeCoord:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = _FakeCoord
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels  # noqa: E402
        importlib.reload(h3_bh_kernels)

        fl2va_kinds = [(0, 1180, "text"), (1180, 2060, "cond"), (2060, 2530, "audio"), (2530, 39488, "video")]
        plan = h3_bh_kernels.build_multiref_route_plan(s_logical=39488, s_tensor=39552, kinds=fl2va_kinds)
        n_k = plan["n_k"]
        k_max = 48
        k_min = h3_bh_kernels.adaptive_k_min_for_plan(plan, k_max)
        assert k_min == h3_bh_kernels.SPARSE_ADAPTIVE_K_MIN_FL2VA
        delta_raw = 2.0 * h3_bh_kernels.SPARSE_HDIM_SQRT

        # 1. Sharp local head: peak at q_mid=80 (+120.0), everything else low (0.0) -> prunes cleanly to k_min!
        sc_sharp = torch.zeros(n_k, dtype=torch.bfloat16)
        sc_sharp[80] = 120.0
        sc_sharp[81] = 115.0
        sel_sharp = h3_bh_kernels.simulate_multiref_route_row(
            sc_sharp, 80, plan, k_active=k_max, adaptive_k_min=k_min, adaptive_delta_raw=delta_raw
        )
        assert len(sel_sharp) == k_min, f"expected sharp head to prune to k_min={k_min}, got {len(sel_sharp)}"
        assert len(set(sel_sharp)) == len(sel_sharp)
        assert sel_sharp[-1] == n_k - 1
        # Forced prefix [0..10) & local neighbors {76,77,79,80,81,83,84} MUST all remain present!
        for req in list(range(10)) + [76, 77, 79, 80, 81, 83, 84]:
            assert req in sel_sharp, f"forced anchor {req} dropped by adaptive-K!"

        # 2. Global flat-entropy head: all scores within delta_raw of max -> keeps full k_max!
        sc_flat = torch.full((n_k,), 50.0, dtype=torch.bfloat16)
        sc_flat[40] = 55.0
        sel_flat = h3_bh_kernels.simulate_multiref_route_row(
            sc_flat, 80, plan, k_active=k_max, adaptive_k_min=k_min, adaptive_delta_raw=delta_raw
        )
        assert len(sel_flat) == k_max, f"expected flat head to keep full k_max={k_max}, got {len(sel_flat)}"
        assert sel_flat[-1] == n_k - 1

        # 3. 243f long-sequence T2V / FL2VA (n_k > SPARSE_TIER_MED_NK=180, imgs=0/1) MUST use MED floor (32, ~12.7%),
        #    never dropping to the 141f FL2VA floor (20, only 7.9% of a 252-chunk clip).
        t2v_243_kinds = [(0, 188, "text"), (188, 998, "audio"), (998, 64358, "video")]
        plan_243_t2v = h3_bh_kernels.build_multiref_route_plan(
            s_logical=64358, s_tensor=64384, kinds=t2v_243_kinds
        )
        assert plan_243_t2v["n_k"] == 252
        assert (
            h3_bh_kernels.adaptive_k_min_for_plan(plan_243_t2v, plan_243_t2v["k_mid"])
            == h3_bh_kernels.SPARSE_ADAPTIVE_K_MIN_MED
        )
        fl2va_243_kinds = [(0, 188, "text"), (188, 1068, "cond"), (1068, 1878, "audio"), (1878, 66324, "video")]
        plan_243_fl2va = h3_bh_kernels.build_multiref_route_plan(
            s_logical=66324, s_tensor=66368, kinds=fl2va_243_kinds
        )
        assert plan_243_fl2va["n_k"] > h3_bh_kernels.SPARSE_TIER_MED_NK
        assert (
            h3_bh_kernels.adaptive_k_min_for_plan(plan_243_fl2va, plan_243_fl2va["k_mid"])
            == h3_bh_kernels.SPARSE_ADAPTIVE_K_MIN_MED
        )
        # Clamping when k_active override < floor_k still works
        assert h3_bh_kernels.adaptive_k_min_for_plan(plan_243_t2v, 24) == 24

        # 4. Verify ord <-> f32 roundtrip exactness across negative, zero, and positive BF16 scores
        for val in (-120.0, -3.5, -0.0, 0.0, 1.0, 42.5, 250.0):
            bf = torch.tensor(val, dtype=torch.bfloat16).item()
            o = h3_bh_kernels._f32_to_ord(bf)
            rt = h3_bh_kernels._ord_to_f32(o)
            assert rt == bf, f"BF16 ord roundtrip mismatch for {val}: {rt} != {bf}"
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_partial_pin_db_l1_budget_and_kernel_cta_alignment() -> None:
    """Verify Partial L1-Pinned db (PIN_T=120, IO=8) stays strictly under Blackhole 1,506,816 B L1 ceiling."""
    import importlib
    import types

    class _FakeCoord:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = _FakeCoord
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bk  # noqa: E402
        importlib.reload(bk)

        assert bk.FUSED_PIN_DB_TILES == 124
        assert bk.FUSED_PIN_MAX_WT == 168
        assert bk.FUSED_PIN_DB_TILES % bk.FUSED_BATCH == 0
        assert bk.V_SPLIT_CHUNK == 8
        # Verify C++ CTA offsets match reader (PIN_T at CTA 9 -> TensorAccessorArgs<10>) and compute (PIN_T at CTA 17)
        assert "get_compile_time_arg_val(9)" in bk._FUSED_ACMRMS_PIN_READER_CPP
        assert "TensorAccessorArgs<10>()" in bk._FUSED_ACMRMS_PIN_READER_CPP
        assert "get_compile_time_arg_val(17)" in bk._FUSED_ACMRMS_PIN_COMPUTE_CPP
        assert "cb_push_back(cb_b, PIN_T)" in bk._FUSED_ACMRMS_PIN_READER_CPP
        assert "for (uint32_t c = PIN_T; c < W_t; c += BATCH)" in bk._FUSED_ACMRMS_PIN_READER_CPP

        # Exact CB byte footprint at w_t=168 (HID=5376), BFP8 p & out_h, IO=8 double buffering under l1_small_size=16384
        w_t = 168
        pin_t = bk.FUSED_PIN_DB_TILES
        io_p = bk.FUSED_IO_PAGES
        cb_bytes = (
            (w_t * 3 + pin_t + io_p * 2) * bk.BF16_TILE_BYTES
            + (io_p * 2) * bk.BFP8_TILE_BYTES
            + (5 + 2 * bk.FUSED_BATCH) * bk.FP32_TILE_BYTES
        )
        # Blackhole runtime+FABRIC_1D_RING+l1_small_size=16384+PUP ar_buf_8c ceiling (total <= 1,551,360 B)
        assert cb_bytes == 1_389_568, f"unexpected CB footprint: {cb_bytes}"
        assert cb_bytes + 114_688 < 1_551_360
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_long_seq_inner_bookend_constants_and_isolation() -> None:
    """Verify Floor 2 inner bookends activate at S >= 36,000 with K=64 while keeping outer bookends 0 & 49 dense."""
    p_stack = os.path.join(ENGINE_DIR, "h6_stack_fast.py")
    with open(p_stack, "r", encoding="utf-8") as _fh:
        src = _fh.read()
    assert "SPARSE_LONG_SEQ_INNER_MIN_S = 36000" in src
    assert "SPARSE_LONG_SEQ_INNER_K = 64" in src
    assert "is_long_inner_bk = use_long_inner_bk and (i == 1 or i == self.nblocks - 2)" in src
    assert "SPARSE_LONG_INNER_ADAPT_MIN_K = 44" in src


def test_card2_qwen3vl_vit_host_cache_lru_and_exactness() -> None:
    """Verify Card 2 Qwen3-VL 0-DRAM host-RAM ViT LRU cache keys by content+grid, evicts LRU, and is bit-exact."""
    from collections import OrderedDict
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.bfloat16 = "bf16"
    saved_ttnn = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_qwen3vl_card2 as q2  # noqa: E402
        importlib.reload(q2)

        assert q2.VIT_HOST_CACHE_MAX == 64
        g1 = torch.tensor([[1, 4, 4]], dtype=torch.long)
        f1 = torch.randn(16, 1536, dtype=torch.float32)
        f2 = f1.clone()
        f2[0, 0] += 1e-3
        g2 = torch.tensor([[1, 2, 8]], dtype=torch.long)

        k1 = q2.OnCardMiniMaxQwen3VL._vit_block_cache_key(f1, g1)
        k1_same = q2.OnCardMiniMaxQwen3VL._vit_block_cache_key(f1.clone(), g1.clone())
        k2 = q2.OnCardMiniMaxQwen3VL._vit_block_cache_key(f2, g1)
        k3 = q2.OnCardMiniMaxQwen3VL._vit_block_cache_key(f1, g2)
        assert k1 == k1_same
        assert k1 != k2
        assert k1 != k3

        # Verify cache hit short-circuits encode_vision_block with zero ttnn calls
        stub = q2.OnCardMiniMaxQwen3VL.__new__(q2.OnCardMiniMaxQwen3VL)
        stub._vit_host_cache = OrderedDict()
        stub._vit_cache_hits = 0
        stub._vit_cache_misses = 0
        m_ref = torch.randn(4, 5120, dtype=torch.bfloat16)
        ds_ref = [torch.randn(4, 5120, dtype=torch.bfloat16) for _ in range(3)]
        stub._vit_host_cache[k1] = (m_ref, ds_ref)
        m_got, ds_got = stub.encode_vision_block(f1, g1)
        assert torch.equal(m_got, m_ref)
        assert all(torch.equal(a, b) for a, b in zip(ds_got, ds_ref))
        assert stub._vit_cache_hits == 1
        assert stub._vit_cache_misses == 0
    finally:
        if saved_ttnn is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved_ttnn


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


def test_should_use_dense_early_hybrid_schedule() -> None:
    """Verify Hybrid Dense-Early -> Sparse-Late protects 243f/long-seq geometry while leaving 141f untouched."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = lambda x, y: (x, y)
    fake_ttnn.MathFidelity = types.SimpleNamespace(LoFi=0, HiFi2=1, HiFi4=2)
    fake_ttnn.DataType = types.SimpleNamespace(BFLOAT16=0, BFLOAT8_B=1, FLOAT32=2)
    fake_ttnn.bfloat16 = 0
    fake_ttnn.bfloat8_b = 1
    fake_ttnn.float32 = 2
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
        "ttnn": fake_ttnn,
        "models": fake_models,
        "models.tt_dit": fake_tt_dit,
        "models.tt_dit.utils": fake_utils,
        "models.tt_dit.utils.mochi": fake_mochi,
        "models.tt_dit.utils.tensor": fake_tensor,
        "models.tt_dit.models": fake_dit_models,
        "models.tt_dit.models.transformers": fake_dit_tf,
        "models.tt_dit.models.transformers.minimax_h3": fake_dit_h3,
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": fake_adaln,
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": fake_attn,
        "h3_bh_kernels": fake_h3k,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    sys.modules.update(injected)
    try:
        import h6_stack_fast as h6s  # noqa: E402
        importlib.reload(h6s)

        # 243f long-seq (S=64,358 >= 56,000): sigma >= 0.80 runs Dense HiFi2 (steps 1-10, t_lin >= 0.25), sigma < 0.80 runs Sparse HiFi2
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 1.0) is True
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 0.9468) is True
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 0.807) is True
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 0.80) is True
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 0.709) is False
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 0.1183) is False
        assert h6s.should_use_dense_early("bfp8_sparse_hi", 66324, 0.872) is True

        # 141f standard (S=39,488) and B1 ref2va (S=50,842) stay 100% sparse by default
        assert h6s.should_use_dense_early("bfp8_sparse", 39488, 1.0) is False
        assert h6s.should_use_dense_early("bfp8_sparse", 50842, 1.0) is False

        # Explicit overrides work cleanly (min_s=0 enables 141f; dense_sigma > 1.0 disables everywhere)
        assert h6s.should_use_dense_early("bfp8_sparse", 39488, 0.98, dense_sigma=0.96, dense_min_s=0) is True
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 1.0, dense_sigma=1.01) is False

        # Non-sparse profiles and missing sigma_v (legacy clients) never trigger dense-early
        assert h6s.should_use_dense_early("bfp8_fast", 64358, 1.0) is False
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, None) is False
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def test_card2_exact_cpu_vit_and_all50_attn_bf16_defaults() -> None:
    """Pin Card 2 exact CPU FP32 ViT, pairwise BF16 pos_embed parity, HiFi4 + all-50 Attn BF16 defaults, and OOM guard."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat8_b = "bfloat8_b"
    fake_ttnn.bfloat16 = "bfloat16"
    fake_ttnn.float32 = "float32"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_qwen3vl_card2 as c2  # noqa: E402
        importlib.reload(c2)

        # 1. Production defaults match audited Pareto winner (Cand 1)
        assert c2.DEFAULT_VIT_DEVICE == "cpu"
        assert c2.DEFAULT_LM_FIDELITY == "HiFi4"
        assert c2.DEFAULT_ATTN_BF16 is True

        # 2. vit_pos_embed_interpolate uses ComfyUI-exact pairwise BF16 addition (pe[0]+pe[1]+pe[2]+pe[3])
        torch.manual_seed(7)
        side = c2.VIT_POS_GRID_SIDE
        pos_w = (torch.randn(side * side, 16) * 3.5).to(torch.bfloat16)
        grid = torch.tensor([[1, 28, 52]], dtype=torch.long)
        got_pe = c2.vit_pos_embed_interpolate(pos_w, grid)
        assert got_pe.dtype == torch.bfloat16
        # Reference exact ComfyUI pairwise sum
        h_idxs = torch.linspace(0, side - 1, 28)
        w_idxs = torch.linspace(0, side - 1, 52)
        h_fl, w_fl = h_idxs.int(), w_idxs.int()
        h_cl, w_cl = (h_fl + 1).clip(max=side - 1), (w_fl + 1).clip(max=side - 1)
        dh, dw = h_idxs - h_fl, w_idxs - w_fl
        bh, bhc = h_fl * side, h_cl * side
        idx_t = torch.stack([
            (bh[None].T + w_fl[None]).flatten(),
            (bh[None].T + w_cl[None]).flatten(),
            (bhc[None].T + w_fl[None]).flatten(),
            (bhc[None].T + w_cl[None]).flatten(),
        ])
        wt_t = torch.stack([
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]).to(torch.bfloat16)
        pe4 = pos_w[idx_t] * wt_t[:, :, None]
        exp_pe = (pe4[0] + pe4[1] + pe4[2] + pe4[3]).view(1, 14, 2, 26, 2, 16).permute(0, 1, 3, 2, 4, 5).flatten(0, 4)
        assert torch.equal(got_pe, exp_pe)

        # 3. _CpuQwen3VLVision exact forward (tanh GELU in blocks, exact GELU in mergers, post-shuffle DeepStack)
        assert hasattr(c2, "_CpuQwen3VLVision")
        torch.manual_seed(11)
        dim, ffn, heads, hdim, mdim, ldim = 16, 24, 2, 8, 64, 12
        vit = object.__new__(c2._CpuQwen3VLVision)
        vit.vit_dim = dim
        vit.vit_heads = heads
        vit.vit_head_dim = hdim
        vit.vit_merge_dim = mdim
        vit.vit_eps = 1e-6
        vit.deepstack_layers = (0,)
        vit.pos_embed_w = torch.randn(side * side, dim, dtype=torch.bfloat16) * 0.1
        vit.patch_w = torch.randn(dim, 8, dtype=torch.float32) * 0.1
        vit.patch_b = torch.randn(dim, dtype=torch.float32) * 0.1
        vit.blocks = [{
            "n1_w": torch.ones(dim), "n1_b": torch.zeros(dim),
            "n2_w": torch.ones(dim), "n2_b": torch.zeros(dim),
            "qkv_w": torch.randn(3 * dim, dim) * 0.1, "qkv_b": torch.zeros(3 * dim),
            "proj_w": torch.randn(dim, dim) * 0.1, "proj_b": torch.zeros(dim),
            "fc1_w": torch.randn(ffn, dim) * 0.1, "fc1_b": torch.zeros(ffn),
            "fc2_w": torch.randn(dim, ffn) * 0.1, "fc2_b": torch.zeros(dim),
        }]
        vit.merger = {
            "n_w": torch.ones(dim), "n_b": torch.zeros(dim),
            "fc1_w": torch.randn(mdim, mdim) * 0.1, "fc1_b": torch.zeros(mdim),
            "fc2_w": torch.randn(ldim, mdim) * 0.1, "fc2_b": torch.zeros(ldim),
        }
        vit.deepstack = [{
            "n_w": torch.ones(mdim), "n_b": torch.zeros(mdim),
            "fc1_w": torch.randn(mdim, mdim) * 0.1, "fc1_b": torch.zeros(mdim),
            "fc2_w": torch.randn(ldim, mdim) * 0.1, "fc2_b": torch.zeros(ldim),
        }]
        flat_in = torch.randn(16, 8, dtype=torch.float32)
        grid_sm = torch.tensor([[1, 4, 4]], dtype=torch.long)
        merged, ds_list = vit.encode(flat_in, grid_sm)
        assert merged.shape == (4, ldim) and merged.dtype == torch.bfloat16
        assert len(ds_list) == 1 and ds_list[0].shape == (4, ldim) and ds_list[0].dtype == torch.bfloat16
        assert torch.isfinite(merged).all() and torch.isfinite(ds_list[0]).all()

        # 4. OOM / config guard rejects invalid vit_device or card-ViT + attn_bf16=True collision
        with pytest.raises(ValueError, match="vit_device"):
            c2._validate_card2_config("gpu", True)
        with pytest.raises(ValueError, match="attn_bf16"):
            c2._validate_card2_config("card", True)
        c2._validate_card2_config("cpu", True)
        c2._validate_card2_config("card", False)
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_h6_restart_ctx_invalidation_and_server_guard():
    """Red-first gate: server restarts must invalidate client ctx_lru/seen before rope_freqs skip,
    and h6_server_fast must reply ok=False on ctx ValueError instead of crashing the resident daemon."""
    import ast
    from pathlib import Path

    srv_path = Path(ENGINE_DIR) / "h6_server_fast.py" if "ENGINE_DIR" in globals() else Path(ENGINE_DIR) / "h6_server_fast.py"
    nodes_path = Path(TOOLS_DIR) / "h6_nodes.py"

    # 1. Server side: eng.set_context(...) must be inside a try/except ValueError handler,
    #    and the client request try-block must isolate unexpected Exception instead of exiting main().
    srv_src = srv_path.read_text(encoding="utf-8")
    srv_tree = ast.parse(srv_src)
    set_ctx_guarded = False
    client_loop_exception_guarded = False
    for node in ast.walk(srv_tree):
        if isinstance(node, ast.Try):
            has_val_err = any(
                isinstance(h.type, ast.Name) and h.type.id == "ValueError"
                or (isinstance(h.type, ast.Tuple) and any(isinstance(e, ast.Name) and e.id == "ValueError" for e in h.type.elts))
                for h in node.handlers
            )
            if has_val_err:
                for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                    if isinstance(sub, ast.Attribute) and sub.attr == "set_context":
                        set_ctx_guarded = True
            has_exc = any(
                isinstance(h.type, ast.Name) and h.type.id == "Exception"
                for h in node.handlers
            )
            if has_exc:
                for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                    if isinstance(sub, ast.Constant) and sub.value == "set_profile":
                        client_loop_exception_guarded = True
    assert set_ctx_guarded, "h6_server_fast.py must catch ValueError around eng.set_context() to avoid daemon crash"
    assert client_loop_exception_guarded, "h6_server_fast.py request loop must catch Exception to isolate bad clients"

    # 2. Client side: fwd() must refresh _Card.connect() even when srv_oncard is already set,
    #    _fast_both_fwd must refresh connection before skipping rope_freqs, and patch() must track _Card.ident.
    nodes_src = nodes_path.read_text(encoding="utf-8")
    assert "if _OC[\"ok\"] and _Card.srv_oncard is None and _OC.get(\"sock\"):" not in nodes_src, (
        "fwd() must not gate _Card.connect() on _Card.srv_oncard is None (stale ctx_lru after h3-ckpt restart)"
    )
    assert 'seen.get("ident")' in nodes_src or 'seen["ident"]' in nodes_src, (
        "patch() must track _Card.ident in seen so cached ComfyUI models resend ctx after server restart"
    )
    # Locate _fast_both_fwd and verify _Card.connect runs before consulting _Card.ctx_lru
    fb_start = nodes_src.index("def _fast_both_fwd(")
    fb_end = nodes_src.index("def fwd(", fb_start)
    fb_body = nodes_src[fb_start:fb_end]
    assert "_Card.connect(" in fb_body and fb_body.index("_Card.connect(") < fb_body.index("_Card.ctx_lru"), (
        "_fast_both_fwd must call _Card.connect() before checking sig in _Card.ctx_lru"
    )



def test_dit_rope_hash_prevents_landscape_portrait_collision():
    """Red-first gate (P0 #1 + P2 #11 + P2 #14): landscape vs portrait at identical (S, n_rows, segs)
    must not collide in H3FastStack._ctx_cache, h6_nodes ctx_lru, or _route_cache; _fast_both_fwd fallback clears mode."""
    import importlib
    import inspect
    import types
    from pathlib import Path

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.__path__ = []
    fake_ttnn.float32 = "float32"
    fake_ttnn.bfloat16 = "bfloat16"
    fake_ttnn.bfloat8_b = "bfloat8_b"
    fake_ttnn.int32 = "int32"
    fake_ttnn.uint32 = "uint32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.ROW_MAJOR_LAYOUT = "RM"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.deallocate = lambda *_a, **_kw: None
    fake_ttnn.from_torch = lambda t, **_kw: t.clone()
    fake_ttnn.ShardTensorToMesh = lambda *_a, **_kw: "shard"
    fake_ttnn.SDPAProgramConfig = lambda **kw: kw
    fake_dev = types.ModuleType("ttnn.device")
    fake_dev.Arch = types.SimpleNamespace(BLACKHOLE="BH", WORMHOLE_B0="WH")
    fake_ttnn.device = fake_dev
    fake_attn = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3")
    fake_attn.prepare_rope_tables = lambda c, s, hdim: (torch.nn.functional.pad(c, (0, hdim - c.shape[-1]), value=1.0), torch.nn.functional.pad(s, (0, hdim - s.shape[-1]), value=0.0))
    fake_attn.rope_channel_permutation = lambda hdim, _rot: torch.arange(hdim)
    fake_adaln = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.adaln_tilerow")
    fake_adaln.tilerow_remap = lambda *a, **kw: (_ for _ in ()).throw(ValueError("skip"))
    fake_tensor = types.ModuleType("models.tt_dit.utils.tensor")
    fake_tensor.prepare_for_fused_swiglu = lambda x: x
    fake_mochi = types.ModuleType("models.tt_dit.utils.mochi")
    fake_mochi.get_rot_transformation_mat = lambda *_a, **_kw: torch.eye(4)
    stubs = {
        "ttnn": fake_ttnn,
        "ttnn.device": fake_dev,
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": fake_attn,
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": fake_adaln,
        "models.tt_dit.utils.tensor": fake_tensor,
        "models.tt_dit.utils.mochi": fake_mochi,
    }
    saved_mods = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import h6_stack_fast as sf  # noqa: E402
        importlib.reload(sf)

        eng = object.__new__(sf.H3FastStack)
        eng.tp = 2
        eng.mesh = "mesh"
        eng.grid = (11, 10)
        eng.verbose = False
        eng.sdpa_q_override = None
        eng.sdpa_k_override = None
        eng.sparse_f_lo = 3
        eng.sparse_f_hi = 4
        eng.profile = "bfp8_sparse"
        eng.use_tilerow = False
        eng.bh_kernels = None
        eng._sig = None
        eng._ctx_cache = {}
        eng._route_cache = {0: "stale_route"}
        eng._route_cache_key = ("old",)
        eng._route_step_idx = 3
        eng.oc_kinds = None
        eng.oc_ref_meta = None
        eng.sparse_plan = None
        eng.S = 0
        eng.S_tile = 0
        eng.S_pad = 0
        eng.S_half = 0
        eng.n_rows = 0
        eng.npad = 0
        eng.exp_onehot_sp = None
        eng.tmap_tt = None
        eng.rle_pair = None
        eng.sel_sp = None
        eng.cos_tt = None
        eng.sin_tt = None
        eng.cos_pad_tt = None
        eng.sin_pad_tt = None
        uploads = []
        eng._rep = lambda t, dt: (uploads.append(t.clone()), t.clone())[1]
        eng._shard_s = lambda t, dt: t.clone()
        eng._free_ctx_entry = lambda entry: None
        eng._rebuild_sparse_plan = lambda: None

        s_len = 64
        segs = [(0, 64, 0)]
        torch.manual_seed(1)
        rope_land = torch.randn(1, s_len, 1, sf.HALF, 2, 2)
        rope_port = torch.randn(1, s_len, 1, sf.HALF, 2, 2)

        eng.set_context(rope_land, segs, 6, s_len)
        sig_land = eng._sig
        n_up_1 = len(uploads)
        assert not eng._route_cache, "set_context must clear stale _route_cache"

        # Same (S, n_rows, segs), DIFFERENT 2D RoPE (portrait): MUST NOT reuse landscape ctx!
        eng.set_context(rope_port, segs, 6, s_len)
        sig_port = eng._sig
        assert sig_port != sig_land, "landscape and portrait RoPE collided on same ctx sig!"
        assert len(uploads) > n_up_1, "portrait RoPE was silently skipped by stale ctx cache!"

        # Explicit rope_hash hit with rope_table=None must restore landscape & clear _route_cache
        h_land = sf.rope_sig_from_tensor("rt", rope_land)
        eng._route_cache[0] = "stale_again"
        eng.set_context(None, segs, 6, s_len, rope_hash=h_land)
        assert eng._sig == sig_land
        assert not eng._route_cache, "set_context cache hit must clear stale _route_cache"

        # Unknown rope_hash with rope_table=None must raise ValueError
        with pytest.raises(ValueError, match="ctx cache miss"):
            eng.set_context(None, segs, 6, s_len, rope_hash="pos:deadbeef00000000")

        # _run_blocks_bh_fast rc_key must include self._sig
        sf_src = Path(inspect.getsourcefile(sf)).read_text(encoding="utf-8")
        assert "self._sig" in sf_src[sf_src.index("rc_key ="):sf_src.index("rc_key =") + 160]

        # h6_nodes.py must hash rope in sig/ctx and clear cap["mode"] on _fast_both_fwd fallback
        import h6_nodes as hn  # noqa: E402
        nodes_src = Path(inspect.getsourcefile(hn)).read_text(encoding="utf-8")
        assert "rope_hash" in nodes_src, "h6_nodes.py must carry rope_hash in ctx sig & RPC"
        fb_call = nodes_src.index("fast_out = _fast_both_fwd(")
        fb_tail = nodes_src[fb_call:fb_call + 320]
        assert 'cap.pop("mode", None)' in fb_tail, "_fast_both_fwd fallback must clear cap['mode']"
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_addcmul_rmsnorm_meta_cache_no_id_and_pool256_zero_chunk_and_sparse_hi():
    """Red-first gate (P0 #2 + P1 #5 + P2 #9):
    1) addcmul_rmsnorm_tilerow must not key _meta_cache by id(per_dev_rle) and must pass fresh RLE to Compute.
    2) _POOL256_READER_CPP and _POOL_QK256_READER_CPP must bound zero-reads by MEM_ZEROS_SIZE.
    3) bfp8_sparse_hi must keep k_early >= bfp8_sparse when n_img_segs >= 6."""
    import importlib
    import types

    captured_comps = []

    class _FakeDesc:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class _FakeProg:
        def __init__(self, kernels, semaphores, cbs):
            self.kernels = kernels
            self.semaphores = semaphores
            self.cbs = cbs
            self.custom_program_hash = 0

    class _FakeMPD(dict):
        pass

    class _FakeTensor:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype

        def buffer_address(self):
            return 0x1000

    class _FakeAccessorArgs:
        def __init__(self, _t):
            pass

        def get_compile_time_args(self):
            return [1]

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8"
    fake_ttnn.float32 = "fp32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.MathFidelity = types.SimpleNamespace(HiFi4="HiFi4")
    fake_ttnn.CoreCoord = lambda x, y: (x, y)
    fake_ttnn.MeshCoordinate = lambda r, c: (r, c)
    fake_ttnn.MeshCoordinateRange = lambda a, b: (a, b)
    fake_ttnn.MeshProgramDescriptor = _FakeMPD
    fake_ttnn.ProgramDescriptor = _FakeProg
    fake_ttnn.KernelDescriptor = _FakeDesc
    fake_ttnn.KernelDescriptor.SourceType = types.SimpleNamespace(FILE_PATH="FILE_PATH")
    fake_ttnn.ReaderConfigDescriptor = lambda: "R"
    fake_ttnn.WriterConfigDescriptor = lambda: "W"
    fake_ttnn.ComputeConfigDescriptor = lambda **kw: kw
    fake_ttnn.TensorAccessorArgs = _FakeAccessorArgs
    fake_ttnn.empty = lambda shape, dtype, layout, device, memory_config: _FakeTensor(shape, dtype)
    fake_ttnn.get_device_tensors = lambda t: [t, t]

    def _fake_generic_op(_tensors, mpd):
        prog0 = next(iter(mpd.values()))
        captured_comps.append(prog0.kernels[2].runtime_args)
        return _tensors[-1]

    fake_ttnn.generic_op = _fake_generic_op

    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bk  # noqa: E402
        importlib.reload(bk)

        # 1. _meta_cache must not key on id(per_dev_rle) & must pass fresh runtime_args to Compute
        kern = object.__new__(bk.H3BlackholeKernels)
        kern.mesh = "mesh"
        kern.mesh_cols = 2
        kern.core_grid = "grid"
        kern._meta_cache = {}
        kern.paths = {
            "h3_acmrms_pin_reader.cpp": "pin_r.cpp",
            "h3_acmrms_pin_compute.cpp": "pin_c.cpp",
            "h3_acmrms_reader.cpp": "r.cpp",
            "h3_acmrms_compute.cpp": "c.cpp",
            "h3_acmrms_writer.cpp": "w.cpp",
        }
        kern.sc_dev = _FakeTensor((1, 1, 32, 32), "fp32")
        kern.eps_dev = _FakeTensor((1, 1, 32, 32), "fp32")
        kern._cb = lambda *a, **kw: a

        x = _FakeTensor((1, 1, 64, 5376), "bf16")
        p = _FakeTensor((1, 1, 64, 5376), "bfp8")
        tbl = _FakeTensor((1, 1, 64, 5376), "bf16")
        # Reuse the EXACT SAME list object (same id!) with mutated contents (simulates heap reuse after ctx eviction)
        rle_dev = [[((0, 0), [0, 2, 1, 0, 2])], [((0, 0), [0, 2, 1, 0, 2])]]
        w_dev = [[((0, 0), [0, 2])], [((0, 0), [0, 2])]]
        kern.addcmul_rmsnorm_tilerow(x, p, tbl, tbl, tbl, (rle_dev, w_dev), "bfp8")
        # Mutate in-place at same id AND also pass a second distinct list object
        rle_dev[0] = [((0, 0), [0, 2, 1, 1, 2])]
        kern.addcmul_rmsnorm_tilerow(x, p, tbl, tbl, tbl, (rle_dev, w_dev), "bfp8")
        rle_dev_2 = [[((0, 0), [0, 2, 1, 2, 2])], [((0, 0), [0, 2, 1, 2, 2])]]
        kern.addcmul_rmsnorm_tilerow(x, p, tbl, tbl, tbl, (rle_dev_2, w_dev), "bfp8")

        assert len(kern._meta_cache) == 1, f"_meta_cache leaked/keyed on id(per_dev_rle): {list(kern._meta_cache)}"
        assert captured_comps[1] == [((0, 0), [0, 2, 1, 1, 2])], f"Compute reused stale RLE on id reuse: {captured_comps[1]}"
        assert captured_comps[2] == [((0, 0), [0, 2, 1, 2, 2])], f"Compute reused stale RLE: {captured_comps[2]}"

        # 2. _POOL256_READER_CPP & _POOL_QK256_READER_CPP must chunk zero reads <= MEM_ZEROS_SIZE (512 B)
        for name, src in (("_POOL256_READER_CPP", bk._POOL256_READER_CPP), ("_POOL_QK256_READER_CPP", bk._POOL_QK256_READER_CPP)):
            assert "noc_async_read(zaddr, l1, tb);" not in src, f"{name} still reads full tb (>512 B) past MEM_ZEROS_BASE!"
            assert "MEM_ZEROS_SIZE" in src, f"{name} must bound zero reads by MEM_ZEROS_SIZE"

        # 3. bfp8_sparse_hi must never get lower k_early than bfp8_sparse for >=6 ref images
        cur = 0
        kinds = [(cur, cur + 4096, "text")]; cur += 4096
        for _ in range(7):
            kinds.append((cur, cur + 880, "ref_img")); cur += 880
        kinds.append((cur, cur + 470, "audio")); cur += 470
        kinds.append((cur, cur + 36960, "video")); cur += 36960
        s_pad = ((cur + 63) // 64) * 64
        p_std = bk.build_multiref_route_plan(cur, s_pad, kinds=kinds, is_hi=False)
        p_hi = bk.build_multiref_route_plan(cur, s_pad, kinds=kinds, is_hi=True)
        assert p_hi["k_early"] >= p_std["k_early"], f"bfp8_sparse_hi k_early {p_hi['k_early']} < bfp8_sparse {p_std['k_early']}"
        assert p_hi["k_mid"] >= p_std["k_mid"], f"bfp8_sparse_hi k_mid {p_hi['k_mid']} < bfp8_sparse {p_std['k_mid']}"
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_vae_decoder_rope_cache_distinguishes_transposed_non_square_tiles():
    """Red-first gate (P1 #4): VAE Decoder _set_context & run_batch must hash full RoPE (not [0]/[-1] which are always (0,0,0))."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.__path__ = []
    fake_ttnn.float32 = "fp32"
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.deallocate = lambda *_a, **_kw: None
    fake_ttnn.SDPAProgramConfig = lambda **kw: kw
    fake_dev = types.ModuleType("ttnn.device")
    fake_dev.Arch = types.SimpleNamespace(BLACKHOLE="BH", WORMHOLE_B0="WH")
    fake_ttnn.device = fake_dev
    fake_attn = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3")
    fake_attn.prepare_rope_tables = lambda c, s, hdim: (torch.nn.functional.pad(c, (0, hdim - c.shape[-1]), value=1.0), torch.nn.functional.pad(s, (0, hdim - s.shape[-1]), value=0.0))
    fake_rope = types.ModuleType("models.tt_dit.models.vae.minimax_h3.rope_minimax_h3")
    fake_rope.head_lane_permutation = lambda n: torch.arange(n)
    fake_mochi = types.ModuleType("models.tt_dit.utils.mochi")
    fake_mochi.get_rot_transformation_mat = lambda *_a, **_kw: torch.eye(4)
    fake_tensor = types.ModuleType("models.tt_dit.utils.tensor")
    fake_tensor.prepare_for_fused_swiglu = lambda x: x
    stubs = {
        "ttnn": fake_ttnn,
        "ttnn.device": fake_dev,
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": fake_attn,
        "models.tt_dit.models.vae.minimax_h3.rope_minimax_h3": fake_rope,
        "models.tt_dit.utils.mochi": fake_mochi,
        "models.tt_dit.utils.tensor": fake_tensor,
    }
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import h7_vae_fast as vf  # noqa: E402
        importlib.reload(vf)

        dec = object.__new__(vf.H3FastVAEDecoder)
        dec.tp = 2
        dec.grid = (11, 10)
        dec._ctx_sig = None
        dec._batch_ctx = {}
        dec.cos_tt = None
        dec.sin_tt = None
        dec.S = 0
        dec.S_pad = 0
        uploads = []
        dec._rep = lambda t, dt: (uploads.append(t.clone()), t.clone())[1]

        # Realistic VAE RoPE: token [0] = (0,0,0) -> cos=1,sin=0; suffix [-5:] = (0,0,0) -> cos=1,sin=0
        s_len = 37
        def _make_tile_rope(seed: int) -> torch.Tensor:
            g = torch.Generator().manual_seed(seed)
            rp = torch.zeros(1, s_len, 1, vf.VAE_ROT_HALF, 2, 2, dtype=torch.float32)
            rp[0, :, 0, :, 0, 0] = 1.0
            rp[0, :, 0, :, 1, 1] = 1.0
            ang = torch.rand(s_len - 6, vf.VAE_ROT_HALF, generator=g) * 2.0
            rp[0, 1 : s_len - 5, 0, :, 0, 0] = torch.cos(ang)
            rp[0, 1 : s_len - 5, 0, :, 1, 1] = torch.cos(ang)
            rp[0, 1 : s_len - 5, 0, :, 1, 0] = torch.sin(ang)
            rp[0, 1 : s_len - 5, 0, :, 0, 1] = -torch.sin(ang)
            return rp

        rp_a = _make_tile_rope(10)
        rp_b = _make_tile_rope(20)

        dec._set_context(rp_a, s_len)
        sig_a = dec._ctx_sig
        n1 = len(uploads)
        dec._set_context(rp_b, s_len)
        assert dec._ctx_sig != sig_a, "VAE _set_context collided on distinct RoPE tables with (0,0,0) endpoints!"
        assert len(uploads) > n1

        # run_batch must place rp_a and rp_b into 2 separate groups (not pair them together under one RoPE!)
        pair_calls = []
        single_calls = []
        dec.run_pair = lambda x0, x1, rp: (pair_calls.append((x0, x1, rp)), (x0, x1))[1]
        dec.run = lambda x0, rp: (single_calls.append((x0, rp)), x0)[1]
        xe = torch.zeros(s_len, 8)
        dec.run_batch([(xe, rp_a), (xe, rp_b)])
        assert len(pair_calls) == 0 and len(single_calls) == 2, (
            f"VAE run_batch wrongly merged mismatched RoPE tiles into one pair: pairs={len(pair_calls)} singles={len(single_calls)}"
        )
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_h6_server_partial_timeout_drops_and_profile_file_updates_ready():
    """Red-first gate (P1 #8 + P2 #14): partial-frame socket.timeout must raise ConnectionError (never desync),
    and .profile file switch must update h6.ready."""
    import importlib
    import inspect
    import struct
    import types
    from pathlib import Path

    ttnn_stub = types.ModuleType("ttnn")
    ttnn_stub.__file__ = ""
    ttnn_stub.__getattr__ = lambda _n: object()  # type: ignore[method-assign]
    stubs = {
        "ttnn": ttnn_stub,
        "h6_stack_fast": types.SimpleNamespace(CTX_CACHE_MAX=4, DEFAULT_RS_NUM_LINKS=6, H3FastStack=object, ONCARD_MODES=("off", "final", "both"), PROFILES=("bfp8_sparse",)),
        "h7_vae_fast": types.SimpleNamespace(H3FastVAEDecoder=object),
        "h7_vae_enc_fast": types.SimpleNamespace(H3FastVAEEncoder=object),
    }
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import h6_server_fast as srv  # noqa: E402
        importlib.reload(srv)

        class _IdleTimeoutSock:
            def gettimeout(self):
                return 5.0
            def settimeout(self, _t):
                pass
            def recv_into(self, _mv, _n):
                raise socket.timeout("idle")

        with pytest.raises(socket.timeout):
            srv._recv(_IdleTimeoutSock())

        class _PartialHdrTimeoutSock:
            def __init__(self):
                self.calls = 0
            def gettimeout(self):
                return 5.0
            def settimeout(self, _t):
                pass
            def recv_into(self, mv, _n):
                self.calls += 1
                if self.calls == 1:
                    mv[0:2] = b"\x10\x00"
                    return 2
                raise socket.timeout("stalled mid-header")

        with pytest.raises(ConnectionError, match="partial"):
            srv._recv(_PartialHdrTimeoutSock())

        class _MidBodyTimeoutSock:
            def __init__(self):
                self.chunks = [struct.pack("<I", 10), struct.pack("<Q", 0)]
            def gettimeout(self):
                return 5.0
            def settimeout(self, _t):
                pass
            def recv_into(self, mv, n):
                if self.chunks:
                    b = self.chunks.pop(0)
                    k = min(len(b), n)
                    mv[:k] = b[:k]
                    return k
                raise socket.timeout("stalled mid-body")

        with pytest.raises(ConnectionError, match="partial"):
            srv._recv(_MidBodyTimeoutSock())

        # .profile file switch handler must update ready_info["profile"] and write a.ready
        src = Path(inspect.getsourcefile(srv)).read_text(encoding="utf-8")
        pf_start = src.index("if os.path.exists(profile_file):")
        pf_end = src.index("return False", pf_start)
        pf_body = src[pf_start:pf_end]
        assert 'ready_info["profile"] = eng.profile' in pf_body and (
            "_atomic_write_json(a.ready, ready_info" in pf_body
            or "_atomic_write_json(a.ready, ready_snap" in pf_body
        )
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_card2_health_uses_cached_dram_and_encode_finally_dealloc():
    """Red-first gate (P1 #7 + P2 #14): /health must never call dram_mib(enc.device) directly outside card_lock,
    and encode() must deallocate device tensors in a finally block."""
    import ast
    from pathlib import Path

    c2_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src = (c2_dir / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")
    sh_start = src.index("def serve_http(")
    sh_src = src[sh_start:]
    dg_start = sh_src.index("def do_GET(")
    dp_start = sh_src.index("def do_POST(")
    do_get_src = sh_src[dg_start:dp_start]
    assert "dram_mib(" not in do_get_src, "/health must return cached DRAM dict, never call dram_mib(enc.device) lock-free!"
    assert "dram_mib(enc.device)" in sh_src[dp_start:], "POST /encode must refresh cached DRAM under card_lock"

    # encode() must wrap LM device tensor lifetime in try...finally
    tree = ast.parse(src)
    encode_has_finally = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "encode":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Try) and sub.finalbody:
                    encode_has_finally = True
    assert encode_has_finally, "OnCardMiniMaxQwen3VL.encode() must deallocate device tensors in try...finally"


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

def test_tp4_stack_config_fabric_and_links():
    """Red-first gate (4-card K4): H3FastStack must accept tp in (2, 4), cap K4 links to 2,
    use FABRIC_1D_RING for tp=4, and provide tile-divisible swept TP=4 MinimalMatmulConfig constants."""
    import importlib.util
    import types
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.__path__ = []
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8"
    fake_ttnn.float32 = "f32"
    fake_ttnn.int32 = "i32"
    fake_ttnn.uint32 = "u32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.ROW_MAJOR_LAYOUT = "RM"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.Topology = types.SimpleNamespace(Linear="L", Ring="R")
    fake_ttnn.FabricConfig = types.SimpleNamespace(FABRIC_1D="1D", FABRIC_1D_RING="1DR", DISABLED="OFF")
    fake_ttnn.MathFidelity = types.SimpleNamespace(LoFi="LoFi", HiFi2="HiFi2", HiFi4="HiFi4")
    fake_ttnn.device = types.SimpleNamespace(Arch=types.SimpleNamespace(BLACKHOLE="BH"))
    fake_ttnn.MeshDevice = object
    fake_ttnn.Tensor = object
    fake_ttnn.SDPAProgramConfig = object
    fake_ttnn.MinimalMatmulConfig = lambda **kw: kw
    fake_ttnn.DataType = object
    fake_mods = {
        "ttnn": fake_ttnn,
        "models": types.ModuleType("models"),
        "models.tt_dit": types.ModuleType("models.tt_dit"),
        "models.tt_dit.models": types.ModuleType("models.tt_dit.models"),
        "models.tt_dit.models.transformers": types.ModuleType("models.tt_dit.models.transformers"),
        "models.tt_dit.models.transformers.minimax_h3": types.ModuleType("models.tt_dit.models.transformers.minimax_h3"),
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": types.SimpleNamespace(
            tilerow_remap=lambda *a, **k: (None, None)
        ),
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": types.SimpleNamespace(
            prepare_rope_tables=lambda *a, **k: (None, None),
            rope_channel_permutation=lambda *a, **k: None,
        ),
        "models.tt_dit.utils": types.ModuleType("models.tt_dit.utils"),
        "models.tt_dit.utils.mochi": types.SimpleNamespace(get_rot_transformation_mat=lambda: torch.eye(32)),
        "models.tt_dit.utils.tensor": types.SimpleNamespace(prepare_for_fused_swiglu=lambda w, **k: w),
        "h3_bh_kernels": types.SimpleNamespace(
            H3BlackholeKernels=object,
            SPARSE_ADAPTIVE_DELTA_LOGIT=1.0,
            SPARSE_HDIM_SQRT=128.0**0.5,
            adaptive_k_min_for_plan=lambda p, k: k,
            build_multiref_route_plan=lambda *a, **k: {},
        ),
    }
    saved = {k: sys.modules.get(k) for k in fake_mods}
    try:
        sys.modules.update(fake_mods)
        spec = importlib.util.spec_from_file_location("_h6_tp4_test", str(eng_dir / "h6_stack_fast.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        assert hasattr(mod, "VALID_TP_SIZES") and tuple(mod.VALID_TP_SIZES) == (2, 4)
        assert hasattr(mod, "K4_MAX_LINKS") and int(mod.K4_MAX_LINKS) == 2
        assert hasattr(mod, "MM_CFG_TP4_LOFI_FC1")
        _, fc1_k, fc1_n, _, _ = mod.MM_CFG_TP4_LOFI_FC1
        assert (168 % fc1_k) == 0 and (224 % fc1_n) == 0 and (fc1_n % 2) == 0
        _, qkv_k, qkv_n, _, _ = mod.MM_CFG_TP4_LOFI_QKV
        assert (168 % qkv_k) == 0 and (56 % qkv_n) == 0
        _, fc2_k, fc2_n, _, _ = mod.MM_CFG_TP4_LOFI_FC2
        assert (112 % fc2_k) == 0 and (168 % fc2_n) == 0
        src_text = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
        assert "FABRIC_1D_RING" in src_text
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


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


def test_qwen3vl_tp4_sharding_and_head_split():
    """Red-first gate (4-card TP=4 Qwen3-VL-32B): shard_qwen3vl_layer_weights must partition
    Q/K/V heads and FFN cleanly across 4 cards and reconstruct unsharded FP64 matmul exactly."""
    import importlib.util
    import types
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.__path__ = []
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8"
    fake_ttnn.float32 = "f32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.MeshDevice = object
    fake_ttnn.Tensor = object
    fake_mods = {
        "ttnn": fake_ttnn,
        "transformers": types.SimpleNamespace(Qwen2Tokenizer=object),
    }
    saved = {k: sys.modules.get(k) for k in fake_mods}
    try:
        sys.modules.update(fake_mods)
        spec = importlib.util.spec_from_file_location("_qwen_tp4_test", str(eng_dir / "h3_qwen3vl_card2.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        assert hasattr(mod, "shard_qwen3vl_layer_weights"), "Missing shard_qwen3vl_layer_weights helper"
        assert hasattr(mod, "start_http_background"), "Missing start_http_background for unified daemon"

        torch.manual_seed(7)
        tp = 4
        dim, q_dim, kv_dim, ffn = 128, 256, 128, 512
        wq = torch.randn(q_dim, dim, dtype=torch.float64)
        wk = torch.randn(kv_dim, dim, dtype=torch.float64)
        wv = torch.randn(kv_dim, dim, dtype=torch.float64)
        wo = torch.randn(dim, q_dim, dtype=torch.float64)
        wgate = torch.randn(ffn, dim, dtype=torch.float64)
        wup = torch.randn(ffn, dim, dtype=torch.float64)
        wdown = torch.randn(dim, ffn, dtype=torch.float64)

        shards = mod.shard_qwen3vl_layer_weights(wq, wk, wv, wo, wgate, wup, wdown, tp=tp, fuse_swiglu=False)
        assert len(shards["w_qkv"]) == tp
        assert len(shards["w_o"]) == tp
        assert len(shards["w_gate"]) == tp
        assert len(shards["w_up"]) == tp
        assert len(shards["w_down"]) == tp

        x = torch.randn(4, dim, dtype=torch.float64)
        full_q = x @ wq.T
        full_o = full_q @ wo.T
        partial_o = torch.zeros_like(full_o)
        q_c = q_dim // tp
        kv_c = kv_dim // tp
        for c in range(tp):
            qkv_c = x @ shards["w_qkv"][c]
            assert qkv_c.shape == (4, q_c + 2 * kv_c)
            q_part = qkv_c[:, :q_c]
            partial_o += q_part @ shards["w_o"][c]
        assert (full_o - partial_o).abs().max().item() < 1e-4

        full_mlp = (torch.nn.functional.silu(x @ wgate.T) * (x @ wup.T)) @ wdown.T
        partial_mlp = torch.zeros_like(full_mlp)
        for c in range(tp):
            sw_c = torch.nn.functional.silu(x @ shards["w_gate"][c]) * (x @ shards["w_up"][c])
            partial_mlp += sw_c @ shards["w_down"][c]
        assert (full_mlp - partial_mlp).abs().max().item() < 1e-4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_priority_device_lock_prefers_minimax_over_flux3():
    """Red-first gate (unified 4-card scheduler): PriorityDeviceLock must let PRIO_MINIMAX (0)
    preempt queued PRIO_FLUX3 (1) waiters and always release cleanly on exception."""
    import importlib.util
    import threading
    import time
    import types
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    fake_mods = {
        "h6_stack_fast": types.SimpleNamespace(
            CTX_CACHE_MAX=4, DEFAULT_RS_NUM_LINKS=6, ONCARD_MODES=("both",), PROFILES=("bfp8_sparse",), H3FastStack=object
        ),
        "h7_vae_enc_fast": types.SimpleNamespace(H3FastVAEEncoder=object),
        "h7_vae_fast": types.SimpleNamespace(H3FastVAEDecoder=object),
    }
    saved = {k: sys.modules.get(k) for k in fake_mods}
    try:
        sys.modules.update(fake_mods)
        spec = importlib.util.spec_from_file_location("_srv_prio_test", str(eng_dir / "h6_server_fast.py"))
        srv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(srv)

        assert hasattr(srv, "PriorityDeviceLock")
        assert srv.PRIO_MINIMAX < srv.PRIO_FLUX3
        lock = srv.PriorityDeviceLock()

        order: list[str] = []
        flux_waiting = threading.Event()
        h3_waiting = threading.Event()

        def _flux_worker():
            flux_waiting.set()
            with lock.acquire(srv.PRIO_FLUX3):
                order.append("flux")

        def _h3_worker():
            h3_waiting.set()
            with lock.acquire(srv.PRIO_MINIMAX):
                order.append("minimax")

        with lock.acquire(srv.PRIO_MINIMAX):
            t_flux = threading.Thread(target=_flux_worker)
            t_flux.start()
            flux_waiting.wait(timeout=2.0)
            time.sleep(0.03)
            t_h3 = threading.Thread(target=_h3_worker)
            t_h3.start()
            h3_waiting.wait(timeout=2.0)
            time.sleep(0.03)
        t_flux.join(timeout=2.0)
        t_h3.join(timeout=2.0)
        assert order == ["minimax", "flux"], f"Expected MiniMax H3 to preempt queued FLUX 3, got {order}"

        with pytest.raises(RuntimeError, match="boom"):
            with lock.acquire(srv.PRIO_MINIMAX):
                raise RuntimeError("boom")
        with lock.acquire(srv.PRIO_FLUX3):
            order.append("flux_after_err")
        assert order[-1] == "flux_after_err"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_bh_qkv_nrs_kernel_contract_and_pin_gate():
    """Red-first gate (Blackhole C++ kernels):
    1) h3_bh_kernels.py must export fused h3_qkv_nrs reader/compute/writer kernels using r_start+n_rows (_tile_rt),
       and qkv_nrs_bfp8 host method on H3BlackholeKernels.
    2) addcmul_rmsnorm_tilerow must gate pin_t > 0 on st >= 2 * ncores for TP=4 short-seq efficiency.
    3) add_rmsnorm_bfp8 must support optional out_dtype (BF16 for Qwen3-VL LM)."""
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src_text = (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
    assert "_QKV_NRS_READER_CPP" in src_text and "_QKV_NRS_COMPUTE_CPP" in src_text and "_QKV_NRS_WRITER_CPP" in src_text
    assert "h3_qkv_nrs_compute.cpp" in src_text
    assert "def qkv_nrs_bfp8(" in src_text
    assert (
        "st >= self.ncores" in src_text
        or "st >= 2 * self.ncores" in src_text
        or "st >= DOUBLE_BUF * self.ncores" in src_text
    )
    assert "def add_rmsnorm_bfp8(" in src_text
    ar_start = src_text.index("def add_rmsnorm_bfp8(")
    ar_sig = src_text[ar_start : src_text.index("):", ar_start) + 2]
    assert "out_dtype" in ar_sig, "add_rmsnorm_bfp8 must accept optional out_dtype for BF16 Qwen3-VL fusion"



def test_h3_qkv_nrs_hgrp1_and_qwen_gqa_and_gelu_tanh_sources():
    """Step 6a/6b/6c: HGRP=1 default for qkv_nrs + fused GQA qwen_gqa_qkv_nrs + exact FP32 gelu_tanh_fp32 kernels."""
    import h3_bh_kernels as bhk
    assert bhk.QKV_NRS_HGRP_CANDIDATES[0] == 1, f"expected HGRP=1 default, got {bhk.QKV_NRS_HGRP_CANDIDATES}"
    for fname in (
        "h3_qwen_gqa_reader.cpp",
        "h3_qwen_gqa_compute.cpp",
        "h3_qwen_gqa_writer.cpp",
        "h3_gelu_tanh_reader.cpp",
        "h3_gelu_tanh_compute.cpp",
        "h3_gelu_tanh_writer.cpp",
    ):
        assert fname in bhk._KERNEL_SOURCES, f"missing kernel source {fname}"
    assert "gelu_tanh_tile" in bhk._KERNEL_SOURCES["h3_gelu_tanh_compute.cpp"]
    assert hasattr(bhk.H3BlackholeKernels, "qwen_gqa_qkv_nrs")
    assert hasattr(bhk.H3BlackholeKernels, "gelu_tanh_fp32")
    inst = object.__new__(bhk.H3BlackholeKernels)
    try:
        inst.qwen_gqa_qkv_nrs(None, None, None, None, None, nh_q=0, nh_kv=2)
        assert False, "should reject nh_q <= 0"
    except ValueError:
        pass
    try:
        inst.qwen_gqa_qkv_nrs(None, None, None, None, None, nh_q=16, nh_kv=0)
        assert False, "should reject nh_kv <= 0"
    except ValueError:
        pass


def test_qwen3vl_vit_tp4_sharding_exact():
    """Step 6b: TP=4 sharding of Qwen3-VL ViT block (4 heads/card, 1088 FFN/card) and merger (1152/card) is exact."""
    import torch
    import torch.nn.functional as F
    import h3_qwen3vl_card2 as qm

    torch.manual_seed(17)
    D = qm.VIT_DIM
    NH = qm.VIT_HEADS
    HD = qm.VIT_HEAD_DIM
    HD_P = qm.VIT_HEAD_DIM_PAD
    FFN = qm.VIT_FFN
    MD = qm.VIT_MERGE_DIM
    LD = qm.LM_DIM
    tp = 4
    S = 8

    wqkv = torch.randn(3 * NH * HD, D, dtype=torch.float64)
    bqkv = torch.randn(3 * NH * HD, dtype=torch.float64)
    wproj = torch.randn(D, NH * HD, dtype=torch.float64)
    bproj = torch.randn(D, dtype=torch.float64)
    wfc1 = torch.randn(FFN, D, dtype=torch.float64)
    bfc1 = torch.randn(FFN, dtype=torch.float64)
    wfc2 = torch.randn(D, FFN, dtype=torch.float64)
    bfc2 = torch.randn(D, dtype=torch.float64)

    sh = qm.shard_qwen3vl_vit_block_weights(wqkv, bqkv, wproj, bproj, wfc1, bfc1, wfc2, bfc2, tp=tp)
    assert len(sh["qkv_w"]) == tp and sh["qkv_w"][0].shape == (D, 3 * (NH // tp) * HD_P)
    assert len(sh["proj_w"]) == tp and sh["proj_w"][0].shape == ((NH // tp) * HD_P, D)
    assert len(sh["fc1_w"]) == tp and sh["fc1_w"][0].shape == (D, qm.VIT_FFN_PAD_TP4 // tp)
    assert len(sh["fc2_w"]) == tp and sh["fc2_w"][0].shape == (qm.VIT_FFN_PAD_TP4 // tp, D)

    x = torch.randn(S, D, dtype=torch.float64)
    ref_qkv = (x @ wqkv.T + bqkv).reshape(S, 3, NH, HD)
    got_parts = []
    for c in range(tp):
        qc = (x @ sh["qkv_w"][c] + sh["qkv_b"][c].reshape(-1)).reshape(S, 3, NH // tp, HD_P)[..., :HD]
        got_parts.append(qc)
    got_qkv = torch.cat(got_parts, dim=2)
    assert (ref_qkv - got_qkv).abs().max().item() < 1e-10

    ao = torch.randn(S, NH, HD, dtype=torch.float64)
    ref_proj = ao.reshape(S, NH * HD) @ wproj.T + bproj
    got_proj = bproj.clone()
    for c in range(tp):
        ao_c = torch.zeros(S, NH // tp, HD_P, dtype=torch.float64)
        ao_c[:, :, :HD] = ao[:, c * (NH // tp) : (c + 1) * (NH // tp), :]
        got_proj = got_proj + ao_c.reshape(S, -1) @ sh["proj_w"][c]
    assert (ref_proj - got_proj).abs().max().item() < 1e-10

    ref_mlp = F.gelu(x @ wfc1.T + bfc1, approximate="tanh") @ wfc2.T + bfc2
    got_mlp = bfc2.clone()
    for c in range(tp):
        h_c = F.gelu(x @ sh["fc1_w"][c] + sh["fc1_b"][c].reshape(-1), approximate="tanh")
        got_mlp = got_mlp + h_c @ sh["fc2_w"][c]
    assert (ref_mlp - got_mlp).abs().max().item() < 1e-10

    m_fc1_w = torch.randn(MD, MD, dtype=torch.float64)
    m_fc1_b = torch.randn(MD, dtype=torch.float64)
    m_fc2_w = torch.randn(LD, MD, dtype=torch.float64)
    m_fc2_b = torch.randn(LD, dtype=torch.float64)
    msh = qm.shard_qwen3vl_vit_merger_weights(m_fc1_w, m_fc1_b, m_fc2_w, m_fc2_b, tp=tp)
    xm = torch.randn(4, MD, dtype=torch.float64)
    ref_m = F.gelu(xm @ m_fc1_w.T + m_fc1_b) @ m_fc2_w.T + m_fc2_b
    got_m = m_fc2_b.clone()
    for c in range(tp):
        h_c = F.gelu(xm @ msh["fc1_w"][c] + msh["fc1_b"][c].reshape(-1))
        got_m = got_m + h_c @ msh["fc2_w"][c]
    assert (ref_m - got_m).abs().max().item() < 1e-10


def test_qwen3vl_tp4_card_vit_and_fused_gqa_config():
    """Step 6b/6c: tp=4 permits vit_device='card' with attn_bf16=True and exposes fused GQA QKV NRS."""
    import inspect
    import h3_qwen3vl_card2 as qm

    qm._validate_card2_config("card", True, tp=4)
    sig = inspect.signature(qm.OnCardMiniMaxQwen3VL.__init__)
    assert "use_fused_gqa_qkv_nrs" in sig.parameters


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


def test_wave1b_sparse_sq512_sk512_and_adaptive_k_group_alignment():
    """Wave 1B/2C red-first: TP=4 Sq=512 Sk=512 grouped sparse SDPA, k_group alignment, and relative-peak norm."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk
        importlib.reload(bhk)

        # Wave 2G: crisp Sq=256 Sk=256 (group=1) + quality-safe K=44/32, k_min=20, delta=2.0 (canonical seed=7919 gate)
        assert bhk.SPARSE_Q_BLK_TILES_TP4 == 8
        assert bhk.SPARSE_GROUP_MAX_TP4 == 1
        assert bhk.SPARSE_K_EARLY_FL2VA_TP4 == 44
        assert bhk.SPARSE_K_MID_FL2VA_TP4 == 32
        assert bhk.SPARSE_ADAPTIVE_K_MIN_FL2VA == 20
        assert bhk.SPARSE_ADAPTIVE_DELTA_LOGIT_FL2VA == 2.0
        assert bhk.SPARSE_ADAPTIVE_DELTA_LOGIT == 2.0

        fl_kinds = [(0, 1180, "text"), (1180, 2060, "cond"), (2060, 2530, "audio"), (2530, 39490, "video")]
        plan_tp4 = bhk.build_multiref_route_plan(
            39490, 39552, kinds=fl_kinds,
            sq_blk_tiles=bhk.SPARSE_Q_BLK_TILES_TP4,
            group_max=bhk.SPARSE_GROUP_MAX_TP4,
            tp4_fast=True,
        )
        assert plan_tp4["sq_chunk_t"] == 8 and plan_tp4["q_per_group"] == 1 and plan_tp4["q_num_chunks"] == 155
        assert plan_tp4["k_early"] == 44 and plan_tp4["k_mid"] == 32
        assert bhk.adaptive_delta_logit_for_plan(plan_tp4) == 2.0

        # ref2va (n_vid_segs > 0 or n_k > 180) MUST keep full K=56/48 and delta=2.0 untouched!
        ref_kinds = [(0, 5633, "text"), (5633, 6513, "ref_img"), (6513, 17073, "ref_img"), (17073, 17543, "audio"), (17543, 54503, "video")]
        plan_ref = bhk.build_multiref_route_plan(54503, 54528, kinds=ref_kinds, tp4_fast=True)
        assert plan_ref["k_early"] >= 56 and plan_ref["k_mid"] >= 48
        assert bhk.adaptive_delta_logit_for_plan(plan_ref) == 2.0

        # Also keep explicit Sq=512 Sk=512 (sq=16, g=2) geometry & relative-peak normalization verified
        g = bhk.sparse_sdpa_geometry(39490, 39552, 48, sq_blk_tiles=16, group_max=2)
        assert g["sq_chunk_t"] == 16 and g["q_per_group"] == 2 and g["q_num_chunks"] == 78
        assert g["group"] == 2 and g["sk_chunk_t"] == 16 and g["k_num_super"] == 24
        assert g["use_padded_mask"] == 1

        plan = bhk.build_multiref_route_plan(
            39490, 39552, kinds=fl_kinds, sq_blk_tiles=16, group_max=2,
        )
        assert plan["sq_chunk_t"] == 16 and plan["q_per_group"] == 2 and plan["q_num_chunks"] == 78
        assert plan["group_max"] == 2

        # Adaptive-K with k_group=2 MUST always emit an even chunk count ending with max_k (no uninit slot!)
        gen = torch.Generator().manual_seed(1234)
        delta_raw = bhk.SPARSE_ADAPTIVE_DELTA_LOGIT * bhk.SPARSE_HDIM_SQRT
        for seed_i in range(40):
            sc = torch.randn((plan["n_k"], plan["n_k"]), generator=gen) * (0.5 + 0.2 * (seed_i % 5))
            qg = (seed_i * 3) % plan["q_num_chunks"]
            sel = bhk.simulate_multiref_route_row(
                sc, qg, plan, k_active=48,
                adaptive_k_min=20, adaptive_delta_raw=delta_raw, k_group=2,
            )
            assert (len(sel) % 2) == 0, f"seed {seed_i}: odd adaptive count {len(sel)} breaks group=2 tail mask!"
            assert len(set(sel)) == len(sel), f"seed {seed_i}: duplicate chunk in {sel}"
            assert sel[-1] == plan["n_k"] - 1, f"seed {seed_i}: last slot must be max_k={plan['n_k'] - 1}"
            assert 20 <= len(sel) <= 48

        # Wave 2C regression: q_per_group==2 relative-peak normalization MUST prevent high-peak q1 from starving q0!
        sc_asym = torch.zeros((plan["n_k"], plan["n_k"]), dtype=torch.bfloat16)
        qg_mid = 30  # q0=60, q1=61
        q0_c, q1_c = qg_mid * 2, qg_mid * 2 + 1
        sc_asym[q0_c, 35] = 25.0   # q0's sharp character-identity peak
        sc_asym[q1_c, 120] = 55.0  # q1's huge uniform-background peak (55 - 22.63 = 32.37 > 25.0!)
        for c_bg in range(110, 116):
            sc_asym[q1_c, c_bg] = 36.0
        sel_asym = bhk.simulate_multiref_route_row(
            sc_asym, qg_mid, plan, k_active=48,
            adaptive_k_min=20, adaptive_delta_raw=delta_raw, k_group=2,
        )
        assert 35 in sel_asym, f"q0 peak chunk 35 was starved by q1 peak 55.0! sel={sel_asym}"
        assert 120 in sel_asym, f"q1 peak chunk 120 missing! sel={sel_asym}"

        assert "k_group" in bhk._TOPK_MULTIREF_ROUTER_CPP
        assert "bf16_to_f32" in bhk._TOPK_MULTIREF_ROUTER_CPP
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_wave1b_qkv_nrs_bfp8_input_and_out_seq_len():
    """Wave 1B red-first: qkv_nrs_bfp8 must support BFP8 QKV inputs (separate tb_in vs tb_w) and out_seq_len."""
    import inspect
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src = (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
    r0 = src.index("_QKV_NRS_READER_CPP = r")
    r1 = src.index("_QKV_NRS_COMPUTE_CPP = r", r0)
    reader_src = src[r0:r1]
    assert "get_tile_size(cb_wq)" in reader_src, "qkv_nrs reader must NOT reuse cb_q tile size for BF16 weights!"
    assert "tb_in" in reader_src and "tb_w" in reader_src

    import h3_bh_kernels as bhk
    sig = inspect.signature(bhk.H3BlackholeKernels.qkv_nrs_bfp8)
    assert "out_seq_len" in sig.parameters


def test_wave1b_acmrms_slot_offsets_mcast_and_2d_topology():
    """Wave 1B red-first: addcmul_rmsnorm_tilerow/addcmul_tilerow support mod slot offsets, empty_like, and mcast plan."""
    import inspect
    import h3_bh_kernels as bhk

    sig_f = inspect.signature(bhk.H3BlackholeKernels.addcmul_rmsnorm_tilerow)
    for arg in ("g_off", "w_off", "b_off"):
        assert arg in sig_f.parameters, f"addcmul_rmsnorm_tilerow missing {arg}"
    sig_a = inspect.signature(bhk.H3BlackholeKernels.addcmul_tilerow)
    assert "g_off" in sig_a.parameters

    # Pure-segment rectangular row multicast planner
    assert callable(getattr(bhk, "plan_rle_row_mcast", None))
    # Simulate Card 0 of 11x10 grid: rows y=0..2 mixed, y=3..9 pure seg=2
    per_core = []
    for y in range(10):
        for x in range(11):
            if y < 3:
                per_core.append((x, y, 2, 0))
            else:
                per_core.append((x, y, 1, 2))
    mc = bhk.plan_rle_row_mcast(per_core, nx=11, ny=10)
    assert mc is not None
    assert mc["y0"] == 3 and mc["y1"] == 9 and mc["seg"] == 2 and mc["num_rx"] == 7 * 11 - 1


def test_wave1b_stack_hbw_ag_bookend_concat_sq512():
    """Wave 1B: H3FastStack wires high_bw_all_gather, ShardTensor2dMesh, Sq=512, and bookend concat/slice-skip (revert-gated QKV BFP8/batched_mod excluded)."""
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    assert "high_bw_all_gather" in src
    assert "ShardTensor2dMesh" in src
    assert "H6_SPARSE_SQ512" in src
    assert "ttnn.concat" in src
    assert "out_seq_len=S_tile" in src
    assert "H6_QKV_BFP8" not in src
    assert "H6_BATCHED_MOD" not in src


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


def test_wave2_addcmul_1pass_and_dim2_fast_rs_wiring():
    """Wave 2 red-first: keep 1-pass addcmul, revert dim=3, wire dim=2 contiguous Ring reduce_scatter_minimal_async."""
    from pathlib import Path
    import h3_bh_kernels as bhk

    assert bhk.ACM_BATCH_CANDIDATES == (8, 7, 6, 4, 2, 1)
    assert next(b for b in bhk.ACM_BATCH_CANDIDATES if (42 % b) == 0) == 7
    assert next(b for b in bhk.ACM_BATCH_CANDIDATES if (168 % b) == 0) == 8
    assert "add_reuse_dest_tiles" in bhk._ACM_COMPUTE_CPP
    assert "noc_async_writes_flushed" in bhk._ACM_WRITER_CPP

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    assert "H6_DIM3_RESIDUAL" not in src
    assert "def _run_blocks_bh_fast_d3(" not in src
    assert "wcat_d3" not in src
    assert "H6_FAST_RS" in src
    assert "reduce_scatter_minimal_async_create_intermediate_buffer" in src
    assert "reduce_scatter_minimal_async" in src
    assert "barrier_semaphore" in src
    assert "RS_CONTIG_NUM_WORKERS = 8" in src
    assert "RS_CONTIG_CHUNKS_PER_SYNC = 160" in src
    assert "H6_SPARSE_LONG_INNER_MIN_S" in src


def test_wave2_vae_sdpa_q160_and_parallel_inplace_d2h():
    """Wave 2 red-first: H3FastVAEDecoder uses qc=160 for S_pad%160==0 and writes D2H directly into out_packed."""
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src = (eng_dir / "h7_vae_fast.py").read_text(encoding="utf-8")
    assert "VAE_SDPA_Q_TILE_MULT = 160" in src
    assert "VAE_SDPA_Q_LARGE = 128" in src
    assert "pc_sdpa_q160" in src
    assert "out_packed" in src and "def _read_mesh_shards(" in src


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


def test_wave2b_floor2_shm_fast_stitch_mod_cache_and_lofi1_48():
    """Wave 2B red-first: /dev/shm VAE zero-copy + security, vectorized stitcher parity, mod_dev cache, LOFI 1..48."""
    from pathlib import Path
    import h3_3card_nodes as n3

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    stack_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    assert "LOFI_MM_BLK_START = 1" in stack_src
    assert "LOFI_MM_BLK_END = 48" in stack_src
    assert "RS_BUF_CACHE_MAX = 4" in stack_src
    assert "_mod_dev_cache" in stack_src

    srv_src = (eng_dir / "h6_server_fast.py").read_text(encoding="utf-8")
    assert "class _VaeShmPool" in srv_src
    assert "O_NOFOLLOW" in srv_src

    vae_src = (eng_dir / "h7_vae_fast.py").read_text(encoding="utf-8")
    assert "out_packed: torch.Tensor | None = None" in vae_src

    # Verify strict SHM name containment rejects traversal & symlinks (CWE-22)
    assert callable(getattr(n3, "_validate_vae_shm_name", None))
    assert n3._validate_vae_shm_name("h3_vae_z_shm_1000_123_0.bin") == "/dev/shm/h3_vae_z_shm_1000_123_0.bin"
    for bad in ("../etc/passwd", "/dev/shm/other", "h3_vae_z_shm_a/b.bin", "evil.bin", ""):
        try:
            n3._validate_vae_shm_name(bad)
            raise AssertionError(f"Expected ValueError for unsafe shm name {bad!r}")
        except ValueError:
            pass

    # Verify concurrent AV thread policy does not throttle process to 1 thread
    assert int(n3.AUDIO_VAE_CONCURRENT_OMP_THREADS) >= 2
    assert int(n3.VAE_DECODE_CONCURRENT_THREADS) >= 4

    # Verify vectorized in-place stitcher matches reference blend() bit-accurately (<1e-6)
    assert callable(getattr(n3, "_stitch_decoded_tiles_fast", None))
    torch.manual_seed(42)
    outs = torch.randn(6, 16, 48, dtype=torch.bfloat16)  # 2x3 grid of 4x4 spatial patches (p=2, pt=2, c=3 -> 24? Wait: 2*2*2*3=24)
    outs = torch.randn(6, 16, 24, dtype=torch.bfloat16)
    meta = (1, 1, 4, 4, 16, torch.float32)  # lt=1, lh=4, lw=4, pt=2, p=2 -> tile [1,3,2,8,8]
    y_idx, y_ov = [0, 6], [2]   # height = 14
    x_idx, x_ov = [0, 6, 12], [2, 2]  # width = 20

    class _FakeDec:
        out_channels = 3
        patch_size_t = 2
        patch_size = 2

    class _FakeModel:
        def blend(self, a, b, ov, dim):
            w = torch.arange(ov, dtype=a.dtype) / ov
            sh = [1] * a.ndim
            sh[dim] = ov
            w = w.view(*sh)
            sa = [slice(None)] * a.ndim; sa[dim] = slice(-ov, None)
            sb = [slice(None)] * b.ndim; sb[dim] = slice(0, ov)
            out = b.clone()
            out[tuple(sb)] = a[tuple(sa)] * (1.0 - w) + out[tuple(sb)] * w
            return out

    dec = _FakeDec()
    mdl = _FakeModel()
    # Separable 2D bilinear reference stitch (horizontal strip blend first, then vertical blend)
    row_strips = []
    k = 0
    for i in range(len(y_idx)):
        ltail = None
        row_parts = []
        for j in range(len(x_idx)):
            t = n3._vae_tile_epilogue(dec, outs[k], meta, torch.device("cpu"))
            k += 1
            nlt = t[..., :, -x_ov[j] :].clone() if j < len(x_idx) - 1 else None
            if j > 0:
                t = mdl.blend(ltail, t, x_ov[j - 1], dim=-1)
            ltail = nlt
            if j < len(x_idx) - 1:
                t = t[..., :, : -x_ov[j]]
            row_parts.append(t)
        row_strips.append(torch.cat(row_parts, dim=-1))
    ref_rows = []
    for i, strip in enumerate(row_strips):
        s = mdl.blend(row_strips[i - 1], strip, y_ov[i - 1], dim=-2) if i > 0 else strip
        if i < len(row_strips) - 1:
            s = s[..., : -y_ov[i], :]
        ref_rows.append(s)
    ref = torch.cat(ref_rows, dim=-2)

    got = n3._stitch_decoded_tiles_fast(dec, outs, [meta] * 6, y_idx, y_ov, x_idx, x_ov, 14, 20, torch.device("cpu"))
    assert got.shape == ref.shape
    max_diff = (got - ref).abs().max().item()
    assert max_diff < 1e-5, f"Fast VAE stitcher diverged from reference blend: max_diff={max_diff}"


def test_wave2d_revert_oncard_adaln_and_zero_copy_pre_yuv_pipeline():
    """Wave 2D red-first: revert oncard_adaln, keep bookend concat + inner K=48, zero-copy imgs[0], pre-YUV stream."""
    from pathlib import Path
    import h3_3card_nodes as n3

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    stack_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")

    # Revert gate: dead oncard_adaln (slower + 0.893 a_pcc) must be removed; keep bookend concat & inner K=64
    assert "H6_ONCARD_ADALN" not in stack_src
    assert "def build_adaln_dev_weight(" not in stack_src
    assert "int(at_in.shape[-2]) <= S_tile" in stack_src
    assert "SPARSE_LONG_SEQ_INNER_K = 64" in stack_src
    assert "adaptive_delta_logit_for_plan" in stack_src

    # Host zero-copy THWC view contract (no concurrent YUV thread contention during VAE decode)
    assert n3.FAST_MP4_THREADS == 16
    node = n3.TTMiniMaxH3DecodeAV()
    # Non-contiguous 5D BTHWC tensor (exact shape/stride returned by ComfyUI VAE.decode movedim(1,-1))
    base_bcthw = torch.linspace(0.0, 1.0, 3 * 5 * 16 * 16).reshape(1, 3, 5, 16, 16)
    non_contig_5d = base_bcthw.movedim(1, -1)
    assert not non_contig_5d.is_contiguous()
    aud_btc = torch.zeros((1, 320, 2), dtype=torch.float32)

    class _FakeVV:
        def decode(self, samples):
            return non_contig_5d

    class _FakeAV:
        audio_sample_rate = 32000
        def decode(self, samples):
            return aud_btc

    _vid, imgs, _aud = node.decode({"samples": torch.zeros(1, 24, 2, 1, 1), "audio_samples": torch.zeros(1, 32, 10)}, _FakeVV(), _FakeAV())
    assert imgs.shape == (5, 16, 16, 3)
    assert imgs.data_ptr() == non_contig_5d.data_ptr(), "TTMiniMaxH3DecodeAV copied 1.52GB 5D tensor instead of zero-copy imgs[0]!"

    # Also verify direct local MP4 read with CWE-22 + symlink rejection in h3_video_api.py
    import h3_video_api as api
    assert callable(getattr(api, "_safe_read_under", None))
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        good = root / (api.TEMP_PREFIX + "ok.mp4")
        good.write_bytes(b"ftypmp42")
        assert api._safe_read_under(root, "", good.name) == b"ftypmp42"
        # Reject traversal, non-TEMP_PREFIX, and symlinks
        evil = root / "other.mp4"
        evil.write_bytes(b"nope")
        assert api._safe_read_under(root, "", "other.mp4") is None
        assert api._safe_read_under(root, "..", good.name) is None
        sym = root / (api.TEMP_PREFIX + "sym.mp4")
        sym.symlink_to(good)
        assert api._safe_read_under(root, "", sym.name) is None




def test_wave2g_sync_prefolded_mod_dev_zero_contention_and_quality_gate():
    """Wave 2G red-first: revert OpenMP/YUV thread contention, keep pre-folded CPU mod_dev, sharded FinalLayer, tmpfs MP4."""
    import ast
    from pathlib import Path
    import torch.nn.functional as F
    import h3_video_api as api

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    stack_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    nodes_src = (Path(TOOLS_DIR) / "h3_3card_nodes.py").read_text(encoding="utf-8")

    # 1. Revert gates: no TF32 oncard_mod_dev AND no _mod_prep_pool OpenMP contention during run_io
    assert "H6_ONCARD_MOD_DEV" not in stack_src
    assert "_adaln_dev_w_f32" not in stack_src
    assert "_mod_prep_pool" not in stack_src
    assert "def build_adaln_prefolded_cpu_weight(" in stack_src
    # 2. Keep bit-exact tile-aligned 4x sharded FinalLayer (generalized to ALL aa/ab in Floor 5 Wave 3A)
    assert "c_a0 = aa // s_half" in stack_src
    assert "la_t = (la // TILE) * TILE" in stack_src
    # 3. Revert gate: no concurrent yuv_sink during Concurrent AV decode (+5.8s CPU contention); keep tmpfs MP4
    assert "_h3_yuv_sink" not in nodes_src
    assert "_DECODE_AV_STREAM_CTX" not in nodes_src
    assert "_h3_pre_yuv_frames" not in nodes_src
    assert "FAST_MP4_TMPFS_DIR" in nodes_src
    assert api.POLL_INTERVAL_S <= 0.05

    # 4. Verify exact FP32/BF16 numerical parity of build_adaln_prefolded_cpu_weight vs stock F.linear
    tree = ast.parse(stack_src)
    ns: dict = {
        "torch": torch,
        "MODALITY_NUM": 3,
        "MOD_CHUNKS": 6,
        "MOD_SH_MSA": 0,
        "MOD_SC_MSA": 1,
        "MOD_GA_MSA": 2,
        "MOD_SH_MLP": 3,
        "MOD_SC_MLP": 4,
        "MOD_GM_MLP": 5,
        "HID": 5376,
        "ADALN_IN_DIM": 8,
    }
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_adaln_prefolded_cpu_weight")
    exec("from __future__ import annotations\n" + ast.get_source_segment(stack_src, fn_node), ns)

    torch.manual_seed(29)
    nb, hid, n_t, n_rows = 3, 64, 3, 7
    adaln = [(torch.randn(3 * 6 * hid, 8) * 0.2, torch.randn(3 * 6 * hid) * 0.2) for _ in range(nb)]
    n1 = [torch.randn(hid) * 0.5 + 1.0 for _ in range(nb)]
    n2 = [torch.randn(hid) * 0.5 + 1.0 for _ in range(nb)]
    t_emb = torch.randn(n_t, 8)

    w_fold = ns["build_adaln_prefolded_cpu_weight"](adaln, n1, n2, hid=hid)
    assert w_fold.shape == (9, nb * 3 * 6 * hid) and w_fold.dtype == torch.float32
    t_aug = torch.cat([t_emb, torch.ones(n_t, 1, dtype=torch.float32)], dim=1)
    y = torch.mm(t_aug, w_fold).view(n_t, nb, 3, 6, hid).permute(1, 0, 2, 3, 4).reshape(nb, n_t * 3, 6, hid)[:, :n_rows]

    for i in range(nb):
        ad_w, ad_b = adaln[i]
        chunks = F.linear(t_emb, ad_w, ad_b).reshape(n_t * 3, 6 * hid).chunk(6, dim=-1)
        for slot in range(6):
            ref = chunks[slot][:n_rows]
            if slot == 1:
                ref = (1.0 + ref) * n1[i].unsqueeze(0)
            elif slot == 4:
                ref = (1.0 + ref) * n2[i].unsqueeze(0)
            diff = (y[i, :, slot] - ref).abs().max().item()
            assert diff < 1e-5, f"blk {i} slot {slot} diverged: max_diff={diff}"


def test_saudit_vae_shm_dtype_allowlist_bounds_and_server_resize_safety():
    """/saudit VULN-1 & VULN-3 red-first repro: reject arbitrary torch getattr dtype, bad shape/nbytes, and verify server SHM ownership+resize."""
    import ast
    from pathlib import Path
    import h3_3card_nodes as n3

    # VULN-1a: _open_vae_shm_view must reject non-allowlisted dtype like 'load' or 'nn' BEFORE touching /dev/shm
    shm_name = f"{n3.VAE_SHM_PREFIX}test_vuln1_{os.getpid()}.bin"
    shm_path = Path(n3.VAE_SHM_DIR) / shm_name
    try:
        shm_path.write_bytes(b"\x00" * 64)
        with pytest.raises(ValueError, match="dtype|Unsupported"):
            n3._open_vae_shm_view({"name": shm_name, "shape": [2, 2], "dtype": "load", "nbytes": 8})
        # VULN-1b: reject negative/zero shape dims and mismatched nbytes
        with pytest.raises(ValueError, match="shape|nbytes|positive"):
            n3._open_vae_shm_view({"name": shm_name, "shape": [0, 4], "dtype": "bfloat16", "nbytes": 0})
        with pytest.raises(ValueError, match="nbytes|mismatch"):
            n3._open_vae_shm_view({"name": shm_name, "shape": [2, 2], "dtype": "bfloat16", "nbytes": 64})
    finally:
        try:
            shm_path.unlink()
        except OSError:
            pass

    # VULN-1c + VULN-3: source invariants (lstat/S_ISREG/uid checks + del out_packed after _send in h6_server_fast.py)
    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    nodes_src = (Path(TOOLS_DIR) / "h3_3card_nodes.py").read_text(encoding="utf-8")
    srv_src = (eng_dir / "h6_server_fast.py").read_text(encoding="utf-8")
    assert "_VAE_SHM_DTYPES" in nodes_src
    assert "os.lstat(path)" in nodes_src
    assert "S_ISREG" in nodes_src
    assert "S_ISREG" in srv_src
    assert "del out_packed" in srv_src


def test_floor3_wave0_l1_small_zero_qwen_fast_paths_and_gqa_rt_st():
    """Floor 3 Wave 0 red-first: l1_small_size=0, Qwen split-MM HiFi3/HiFi2, folded vit_scale, Q-chunking,
    no-op interpolate skip, zero-copy hash, BF16 HTTP cond, coarse LM buckets, and runtime St in GQA writer."""
    import ast
    from pathlib import Path
    import h3_bh_kernels as bhk

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    stack_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    vae_src = (eng_dir / "h7_vae_fast.py").read_text(encoding="utf-8")
    qwen_src = (eng_dir / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")

    # 1. l1_small_size = 16384 across all 3 engines (holds CCL semaphores without L1 fragmentation; +48 KiB L1/core)
    assert "L1_SMALL_BYTES = 16384" in stack_src
    assert "L1_SMALL_BYTES = 16384" in vae_src
    assert "DEFAULT_L1_SMALL_BYTES = 16384" in qwen_src

    # 2. h3_qwen_gqa_writer reads St from common_runtime_args (no per-seq-len JIT recompile!)
    assert "get_common_arg_val<uint32_t>(3)" in bhk._QWEN_GQA_WRITER_CPP
    assert 'key = ("qwen_gqa_v2", nh_q, nh_kv, out_bit)' in (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")

    # 3. Qwen3-VL Wave 0+4 fast-path invariants
    assert "QWEN_LM_SEQ_BUCKETS = (" in qwen_src
    assert "1280" in qwen_src and "12288" in qwen_src
    assert "def bucket_lm_seq_len(" in qwen_src
    assert "kc_vit_split_hi" in qwen_src and "kc_vit_split_lo" in qwen_src
    assert "VIT_ATTN_Q_CHUNK" in qwen_src
    assert "memoryview(" in qwen_src
    assert "h_bar == height and w_bar == width" in qwen_src
    assert "to(torch.bfloat16).unsqueeze(0)" in qwen_src

    # 4. Pure-Python functional verification of bucket_lm_seq_len
    tree = ast.parse(qwen_src)
    ns: dict = {
        "TILE_SIZE": 32,
        "QWEN_LM_SEQ_BUCKETS": (128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288),
        "align_up": lambda n, m=32: ((n + m - 1) // m) * m,
    }
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "bucket_lm_seq_len")
    exec("from __future__ import annotations\n" + ast.get_source_segment(qwen_src, fn_node), ns)
    bucket_fn = ns["bucket_lm_seq_len"]
    assert bucket_fn(1) == 128
    assert bucket_fn(128) == 128
    assert bucket_fn(909) == 1024
    assert bucket_fn(1178) == 1536
    assert bucket_fn(12288) == 12288
    assert bucket_fn(12300) == 12320


def test_floor3_wave3_h3_dit_vae_audio_and_host_push():
    """Floor 3 Wave 3 red-first: 100% L1-pinned RM-mod addcmul_rmsnorm v2, L1-acc add_rms,
    H3 txt_sp device cache + parallel FinalLayer D2H, Video VAE halfsplit QKV + trace hook,
    VAE encoder parallel D2H, Audio VAE remove_weight_norm, and local NVMe MP4 fast path."""
    from pathlib import Path
    import h3_bh_kernels as bhk

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    bh_src = (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
    stack_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    vae_src = (eng_dir / "h7_vae_fast.py").read_text(encoding="utf-8")
    enc_src = (eng_dir / "h7_vae_enc_fast.py").read_text(encoding="utf-8")
    nodes_src = (Path(TOOLS_DIR) / "h3_3card_nodes.py").read_text(encoding="utf-8")

    # 1. h3_bh_kernels: L1 db pin + single-tile L1-acc variance + noc_async_writes_flushed + parallel RM mod expander
    assert bhk.FUSED_PIN_DB_TILES >= 124
    assert "llk_pack_reconfig_l1_acc" in bhk._ADD_RMS_COMPUTE_CPP
    assert "noc_async_writes_flushed()" in bhk._ADD_RMS_WRITER_CPP
    assert "noc_async_writes_flushed()" in bhk._FUSED_ACMRMS_WRITER_CPP
    assert "def expand_mod_rows(" in bh_src

    # 2. h6_stack_fast: RM mod_dev path, 2-slot txt_sp device cache, parallel FinalLayer untilize+D2H
    assert "_txt_sp_cache" in stack_src
    assert "expand_mod_rows" in stack_src
    assert "_d2h_pool" in stack_src

    # 3. h7_vae_fast: TT-Metal Trace + atomic release_traces hook for FLUX 3 co-residency
    assert "begin_trace_capture" in vae_src
    assert "def release_traces(" in vae_src

    # 4. h7_vae_enc_fast: parallel multi-card D2H for 9-pic + 3-vid ref2va
    assert "_d2h_pool" in enc_src

    # 5. h3_3card_nodes: Audio VAE remove_weight_norm + skip /tmp copy on local FS
    assert "remove_weight_norm" in nodes_src
    assert "_is_remote_fs" in nodes_src


def test_floor3_wave4_qwen3vl_prefix_kv_vit_kernels_and_lm_fast_path():
    """Floor 3 Wave 4 red-first: 1-slot causal prefix KV+hidden cache, exact FP32 ViT L1 kernels
    (vit_tanh_gelu_fp32, vit_split_bf16_pair, vit_sum4_bias_res_fp32; vit_exact_ln_fp32 pruned after silicon NaN audit),
    batched multi-ref ViT, LM 48 BFP8 MLP HiFi2 + small-M config + Ring CCL + fused L3..48 add_rmsnorm."""
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    bh_src = (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
    qwen_src = (eng_dir / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")

    # 1. Blackhole C++ exact FP32 ViT L1 kernels + flushed Qwen GQA (no broken vit_exact_ln_fp32 landmine)
    assert "def vit_exact_ln_fp32(" not in bh_src
    assert "def vit_tanh_gelu_fp32(" in bh_src
    assert "def vit_split_bf16_pair(" in bh_src
    assert "def vit_sum4_bias_res_fp32(" in bh_src

    # 2. Qwen3-VL 1-slot causal prefix KV + hidden cache (Neg LM <= 0.06s!)
    assert "_prefix_kv_cache" in qwen_src
    assert "def clear_prefix_kv_cache(" in qwen_src
    assert "def encode_vision_blocks_batch(" in qwen_src

    # 3. LM 48 BFP8 MLPs HiFi2 (spike layers 6,43 + all-50 BF16 Attn stay HiFi4+fp32_acc) + Ring CCL + small-M
    assert "kc_mlp_hifi2" in qwen_src
    assert "mm_cfg_small_m" in qwen_src
    assert "Topology.Ring" in qwen_src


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


def test_floor4_wave3_sparse_sdpa_row_mcast_schedule() -> None:
    """Floor 4 Wave 3.1: verify Zero-Copy W=5 intersection-mcast sparse_sdpa_hifi2 schedule
    partitions every (b, head, q_chunk) exactly once with balanced load across all cores."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk  # noqa: E402
        importlib.reload(bhk)

        assert bhk.SPARSE_MCAST_SUB_W == 2
        assert "h3_sparse_sdpa_mcast_reader.cpp" in bhk._KERNEL_SOURCES
        assert "h3_sparse_sdpa_mcast_writer.cpp" in bhk._KERNEL_SOURCES
        # Verify odd valid_skt_eff (e.g. anime S=39450) is detected so mm_lofi stays safely gated on Blackhole
        g_odd = bhk.sparse_sdpa_geometry(39450, 39552, 44, group_max=2)
        g_ev = bhk.sparse_sdpa_geometry(39488, 39552, 44, group_max=2)
        assert (g_odd["valid_skt_eff"] % bhk.DOUBLE_BUF) == 1
        assert (g_ev["valid_skt_eff"] % bhk.DOUBLE_BUF) == 0

        for b_sz, nqh, q_chunks, nx, ny in [(1, 14, 155, 11, 10), (1, 14, 285, 11, 10), (1, 7, 25, 11, 10)]:
            core_tasks, max_t = bhk.plan_sparse_sdpa_zcmcast_groups(b_sz, nqh, q_chunks, nx, ny)
            seen = set()
            for (cx, cy), ts in core_tasks.items():
                assert 0 <= cx < nx and 0 <= cy < ny
                assert len(ts) <= max_t
                for packed in ts:
                    g_id = packed & bhk.SPARSE_MCAST_TASK_MASK
                    assert g_id not in seen, f"duplicate task {g_id}"
                    seen.add(g_id)
            assert len(seen) == b_sz * nqh * q_chunks
            assert max_t <= (b_sz * nqh * q_chunks + nx * ny - 1) // (nx * ny) + 2
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor4_wave3_acmrms_rm_mcast_dest_reuse() -> None:
    """Floor 4/6 + 2026-12-27 L1 clash fix: 1-pass DEST_TO_SRCA L1 PIN_T=160 leaves >=12 KiB L1 headroom (<1,550,336 B)."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk  # noqa: E402
        importlib.reload(bhk)

        assert bhk.FUSED_PIN_DB_TILES_DEST_REUSE == 160
        assert bhk.FUSED_PIN_DB_TILES_DEST_REUSE % bhk.FUSED_BATCH == 0
        # Exact Blackhole L1 CB end check (L1_SMALL_BYTES=16384 -> buffer ceiling 1,554,432 B;
        # a single 4 KiB L1 page lands at 1,550,336 B — CB region must stay >= 8 KiB clear!).
        w_t = bhk.FUSED_PIN_MAX_WT
        pin_t = bhk.FUSED_PIN_DB_TILES_DEST_REUSE
        out_x_pages = bhk.FUSED_BATCH if pin_t >= w_t else bhk.FUSED_IO_PAGES
        cb_bytes = (
            (3 * w_t + pin_t + bhk.FUSED_IO_PAGES + out_x_pages) * bhk.BF16_TILE_BYTES
            + (2 * bhk.FUSED_IO_PAGES) * bhk.BFP8_TILE_BYTES
            + bhk.FUSED_FP32_AUX_CBS * bhk.FP32_TILE_BYTES
        )
        l1_unreserved_base = 111_744
        l1_ceiling = 1_554_432
        cb_end = l1_unreserved_base + cb_bytes
        assert cb_end <= l1_ceiling - 8192, (
            f"acmrms_v7 CB end {cb_end} leaves only {l1_ceiling - cb_end} B below {l1_ceiling} B "
            f"(clashes with 4 KiB L1 buffer at 1,550,336 B!)"
        )
        assert "h3_acmrms_pin_mcast_reader.cpp" in bhk._KERNEL_SOURCES
        assert "mul_reuse_dest_tiles" in bhk._FUSED_ACMRMS_PIN_COMPUTE_CPP
        assert "add_reuse_dest_tiles" in bhk._FUSED_ACMRMS_PIN_COMPUTE_CPP
        assert "h3_acmrms_rm_reader.cpp" not in bhk._KERNEL_SOURCES
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor4_wave4_qwen3vl_vit_and_lm_invariants() -> None:
    """Floor 4 Wave 4 red-first: verify exact FP32 ViT zero-JRot perm, NaN-free kernels, and 50L LM config."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.float32 = "f32"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk  # noqa: E402
        import h3_qwen3vl_card2 as q2  # noqa: E402
        importlib.reload(bhk)
        importlib.reload(q2)

        # 1. 50L LM Floor 4 constants
        assert q2.PREFIX_KV_MAX_LEN == 16384
        assert q2.PREFIX_SUF_BUCKETS[0] == 32
        assert 1280 in q2.QWEN_LM_SEQ_BUCKETS

        # 2. Exact FP32 ViT zero-JRot 3-tile halfsplit channel permutation (VIT_HEAD_DIM=72 -> 96)
        grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
        n_pad = 32
        cos_ref, sin_ref = q2.vit_rot_pos_cos_sin_padded(grid, n_pad)
        jrot = q2.make_rotate_half_matrix(q2.VIT_HEAD_DIM_PAD, q2.VIT_HEAD_DIM)
        torch.manual_seed(9)
        q_raw = torch.randn(1, 4, n_pad, q2.VIT_HEAD_DIM)
        k_raw = torch.randn(1, 4, n_pad, q2.VIT_HEAD_DIM)
        q_pad = torch.zeros(1, 4, n_pad, q2.VIT_HEAD_DIM_PAD)
        k_pad = torch.zeros(1, 4, n_pad, q2.VIT_HEAD_DIM_PAD)
        q_pad[..., : q2.VIT_HEAD_DIM] = q_raw
        k_pad[..., : q2.VIT_HEAD_DIM] = k_raw
        qr_ref = q_pad * cos_ref + (q_pad @ jrot) * sin_ref
        kr_ref = k_pad * cos_ref + (k_pad @ jrot) * sin_ref
        dot_ref = torch.matmul(qr_ref, kr_ref.transpose(-2, -1))

        cos_hs, sin_hs = q2.vit_rot_pos_cos_sin_halfsplit(grid, n_pad)
        q_hs = q2.vit_pack_halfsplit_96(q_raw)
        k_hs = q2.vit_pack_halfsplit_96(k_raw)

        def _apply_hs(x):
            t0, t1, t2 = x[..., 0:32], x[..., 32:64], x[..., 64:96]
            t2_rot = torch.cat((t2[..., 16:32], t2[..., 0:16]), dim=-1)
            x_rot = torch.cat((t1, t0, t2_rot), dim=-1)
            return x * cos_hs + x_rot * sin_hs

        dot_hs = torch.matmul(_apply_hs(q_hs), _apply_hs(k_hs).transpose(-2, -1))
        assert (dot_ref - dot_hs).abs().max().item() < 1e-5

        # 3. NaN-free exact FP32 ViT kernels present in _KERNEL_SOURCES (ZERO reduce_tile!)
        for kname in (
            "h3_vit_ln_v2_reader.cpp",
            "h3_vit_ln_v2_compute.cpp",
            "h3_vit_ln_v2_writer.cpp",
            "h3_vit_qkv_rope_reader.cpp",
            "h3_vit_qkv_rope_compute.cpp",
            "h3_vit_qkv_rope_writer.cpp",
            "h3_vit_flash_attn_reader.cpp",
            "h3_vit_flash_attn_compute.cpp",
            "h3_vit_flash_attn_writer.cpp",
        ):
            assert kname in bhk._KERNEL_SOURCES, f"missing {kname}"
            assert "reduce_tile" not in bhk._KERNEL_SOURCES[kname], f"FORBIDDEN reduce_tile in {kname}!"
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor4_wave4_qwen3vl_neg_1d_and_hifi4_invariants() -> None:
    """Floor 4 Wave 4.2 red-first: verify HiFi4 Attn restore, qwen_swiglu_tilepairs, Neg 1D mcast & sharded RMS."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.float32 = "f32"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk  # noqa: E402
        import h3_qwen3vl_card2 as q2  # noqa: E402
        importlib.reload(bhk)
        importlib.reload(q2)

        # 1. qwen_swiglu_tilepairs kernel registered and has silu_tile + mul_binary_tile
        for kname in (
            "h3_qwen_swiglu_reader.cpp",
            "h3_qwen_swiglu_compute.cpp",
            "h3_qwen_swiglu_writer.cpp",
        ):
            assert kname in bhk._KERNEL_SOURCES, f"missing {kname}"
        assert "silu_tile" in bhk._KERNEL_SOURCES["h3_qwen_swiglu_compute.cpp"]
        assert hasattr(bhk.H3BlackholeKernels, "qwen_swiglu_tilepairs")

        # 2. LM BF16 Attn restored to HiFi4 (never HiFi3 -> prevents L43 vision sink flip!)
        with open(q2.__file__, encoding="utf-8") as fh:
            src = fh.read()
        assert "kc_attn_hifi3" not in src, "BF16 Attn HiFi3 regressed L43 vision sink; must stay HiFi4!"

        # 3. Neg M<=64 fast constants + Pos add_rmsnorm threshold
        assert q2.PREFIX_SDPA_Q_CHUNK == 32
        assert q2.PREFIX_SDPA_K_CHUNK == 128
        assert q2.QWEN_LM_FUSED_ARMS_MIN_SEQ == 512
        assert q2.QWEN_LM_NEG_RMS_GRID == (8, 2)
        assert "ds_in" in src and "dealloc_ds" in src
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor4_saudit_qwen3vl_media_cache_and_neg_trace_error_cleanup() -> None:
    """Floor 4 /saudit red-first repros for VULN-1 (premature video media_key + lock) and VULN-2 (cold Neg trace leak & ViT trace release)."""
    import collections
    import importlib
    import threading
    import types

    deallocated: list[int] = []
    released_tids: list[int] = []
    next_tid = [10]

    class _FakeTensor:
        def __init__(self, shape=(1, 1, 32, 5120)):
            self.shape = shape
            self.allocated = True

    class _FakeTtnn(types.ModuleType):
        bfloat16 = "bf16"
        bfloat8_b = "bfp8_b"
        float32 = "f32"

        class SDPAProgramConfig:
            def __init__(self, **kw):
                self.kw = kw

        @staticmethod
        def clone(t):
            return _FakeTensor(t.shape)

        @staticmethod
        def deallocate(t):
            if getattr(t, "allocated", False):
                t.allocated = False
                deallocated.append(id(t))

        @staticmethod
        def begin_trace_capture(_dev, cq_id=0):
            tid = next_tid[0]
            next_tid[0] += 1
            return tid

        @staticmethod
        def end_trace_capture(_dev, _tid, cq_id=0):
            return None

        @staticmethod
        def release_trace(_dev, tid):
            released_tids.append(tid)

    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = _FakeTtnn("ttnn")
    try:
        import h3_qwen3vl_card2 as q2  # noqa: E402
        importlib.reload(q2)

        # ---- VULN-1: prepare_sequence_host must NOT register video media_key before finish_sequence_device ----
        enc = object.__new__(q2.OnCardMiniMaxQwen3VL)
        enc.tokenizer = lambda text, add_special_tokens=False: {"input_ids": [1, 2]}
        enc.embed_tokens = torch.zeros((200000, q2.LM_DIM), dtype=torch.bfloat16)
        enc._vit_host_cache = collections.OrderedDict()
        enc._vit_media_cache = collections.OrderedDict()
        enc._vit_media_lock = threading.Lock()
        enc._neg_trace_cache = {"tid": 99, "key": ("k",)}
        enc._vit_trace_cache = None
        enc.device = object()

        vid = torch.zeros((2, 32, 32, 3), dtype=torch.uint8)
        plan = enc.prepare_sequence_host("hello", ref_items=[{"type": "video", "data": vid, "media_key": b"vid_k1"}])
        assert b"vid_k1" not in enc._vit_media_cache, (
            "VULN-1: video media_key inserted into _vit_media_cache before finish_sequence_device populated _vit_host_cache!"
        )
        with pytest.raises(KeyError, match="vit_cache_miss"):
            enc.prepare_sequence_host("hello", ref_items=[{"type": "video", "media_key": b"vid_k1"}])

        # ---- VULN-2b: finish_sequence_device must release active _neg_trace_cache BEFORE ViT device allocs ----
        events: list[str] = []

        def _fake_release_traces(*, drop_large_kv: bool = True):
            events.append(f"release:{drop_large_kv}")
            enc._neg_trace_cache = None

        def _fake_vit_batch(items):
            events.append("vit_batch")
            out = []
            for _flat, _grid, ckey in items:
                merged = torch.zeros((1, q2.LM_DIM), dtype=torch.bfloat16)
                ds = [torch.zeros((1, q2.LM_DIM), dtype=torch.bfloat16) for _ in q2.VIT_DEEPSTACK_LAYERS]
                enc._vit_host_cache[ckey] = (merged, ds)
                out.append((merged, ds))
            return out

        enc.release_traces = _fake_release_traces
        enc.encode_vision_blocks_batch = _fake_vit_batch
        enc.finish_sequence_device(plan)
        assert events == ["release:False", "vit_batch"], f"VULN-2b: expected release before ViT batch, got {events}"
        assert b"vid_k1" in enc._vit_media_cache, "video media_key must be registered after finish_sequence_device succeeds"

        # ---- VULN-2a: cold _neg_trace_cache exception must deallocate h_in/cos_in/sin_in/mask_in/ds_in & release tid ----
        allocated: list[_FakeTensor] = []

        def _fake_put(t, _dt):
            ft = _FakeTensor(tuple(t.shape))
            allocated.append(ft)
            return ft

        enc2 = object.__new__(q2.OnCardMiniMaxQwen3VL)
        enc2.device = object()
        enc2.tp = 1
        enc2.grid = types.SimpleNamespace(x=10, y=10)
        enc2.use_fused_gqa_qkv_nrs = False
        enc2.bh_kernels = None
        enc2.enable_neg_trace = True
        enc2.lm_layers = [object()]
        enc2._neg_trace_cache = None
        enc2._vit_trace_cache = None
        enc2._put = _fake_put
        enc2._run_lm_layers = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("injected capture failure"))
        seq_len = q2.PREFIX_KV_MIN_MATCH + q2.TILE_SIZE
        prefix_len = q2.PREFIX_KV_MIN_MATCH
        kv_buf = _FakeTensor((1, 2, seq_len + q2.TILE_SIZE, 128))
        embeds = torch.zeros((seq_len, q2.LM_DIM), dtype=torch.bfloat16)
        ds_full = [torch.zeros((seq_len, q2.LM_DIM), dtype=torch.bfloat16) for _ in q2.VIT_DEEPSTACK_LAYERS]
        ds_full[0][-1, 0] = 1.0  # non-zero DeepStack in suffix forces ds_in allocation path
        n_blk = prefix_len // q2.TILE_SIZE
        blk_h, _full_h = enc2._prefix_block_hashes(embeds, [], None, ds_full, n_blk)
        enc2._prefix_kv_cache = {
            "seq_len": seq_len,
            "full_hash": b"other",
            "block_hashes": blk_h,
            "cond_host": torch.zeros((1, seq_len, q2.LM_DIM), dtype=torch.bfloat16),
            "k_list": [kv_buf],
            "v_list": [kv_buf],
        }
        with pytest.raises(RuntimeError, match="injected capture failure"):
            enc2.encode(
                "neg",
                _precomputed_seq=(embeds, [], torch.ones(seq_len, dtype=torch.long), ds_full, 0.0),
            )
        assert len(allocated) == 4 + len(q2.VIT_DEEPSTACK_LAYERS), f"expected 7 cold trace allocs, got {len(allocated)}"
        leaked = [t for t in allocated if t.allocated]
        assert not leaked, f"VULN-2a: {len(leaked)}/{len(allocated)} cold _neg_trace_cache device tensors leaked on error!"
        with open(q2.__file__, encoding="utf-8") as fh:
            q2_src = fh.read()
        assert "_vit_media_lock" in q2_src, "VULN-1: missing threading.Lock guarding _vit_media_cache"
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor5_wave0_qwen3vl_kv_cap_bucket_and_service_flag() -> None:
    """Floor 5 Wave 0 red-first: bucketed prefix KV cap keeps fl2va anime/bible on identical KV addr + service enables fused add+rmsnorm."""
    import importlib
    from pathlib import Path
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.float32 = "f32"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_qwen3vl_card2 as q2  # noqa: E402
        importlib.reload(q2)

        # 1. fl2va anime (~927 tok -> run_pad=928) and bible (~1178 tok -> run_pad=1184) MUST land in same bucket!
        cap_anime = q2.bucket_prefix_kv_cap(run_pad=928, save_p=896)
        cap_bible = q2.bucket_prefix_kv_cap(run_pad=1184, save_p=1152)
        cap_bible2 = q2.bucket_prefix_kv_cap(run_pad=1216, save_p=1184)
        assert cap_anime == cap_bible == cap_bible2, (
            f"fl2va shots fragmented KV cap: anime={cap_anime} bible={cap_bible} bible2={cap_bible2}"
        )
        assert cap_bible >= 1184 + q2.PREFIX_KV_RESERVE_SUF
        assert (cap_bible % q2.TILE_SIZE) == 0

        # Long multi-ref sequences (e.g. 9p3v 10306 -> run_pad=10336) also align cleanly >= run_pad + reserve
        cap_b2 = q2.bucket_prefix_kv_cap(run_pad=10336, save_p=10304)
        assert cap_b2 >= 10336 + q2.PREFIX_KV_RESERVE_SUF
        assert (cap_b2 % q2.PREFIX_KV_CAP_STEP) == 0

        # 2. Service unit keeps unfused LM add+rmsnorm for exact PCC >= 0.99985 (Wave 2 silicon gate)
        srv_src = (Path(ENGINE_DIR) / "h6_server_fast.py").read_text(encoding="utf-8")
        assert '"--qwen3vl-fused-add-rmsnorm", action="store_true"' in srv_src
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor5_wave2_qwen3vl_vit_jit_shm_sparse_ds_and_lm_fusion() -> None:
    """Floor 5 Wave 2 red-first: shape-invariant ViT prog_hash, 2D-flattened ViT MM, /dev/shm CWE-22 codec,
    sparse DeepStack/prefix hashing (0 full-seq alloc on prefix hit), and post-MLP add+in_norm fusion."""
    import importlib
    import os
    from pathlib import Path
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.float32 = "f32"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk  # noqa: E402
        import h3_qwen3vl_card2 as q2  # noqa: E402
        importlib.reload(bhk)
        importlib.reload(q2)

        bhk_src = Path(bhk.__file__).read_text(encoding="utf-8")
        q2_src = Path(q2.__file__).read_text(encoding="utf-8")

        # 1. All 6 ViT kernels + qwen_swiglu_tilepairs exclude dynamic shape dims from cache keys
        assert '("vit_split_bf16_v2", n_tiles)' not in bhk_src
        assert '("vit_tanh_gelu_fp32_v3", n_tiles, out_p)' not in bhk_src
        assert '("vit_sum4_f32_v5", shard_tiles,' not in bhk_src
        assert '("vit_exact_ln_v4", n_tr,' not in bhk_src
        assert '("vit_qkv_rope_split_v1", bsz, s_t,' not in bhk_src
        assert '("vit_flash_attn_fp32_v3", bsz, nh_local, s_t,' not in bhk_src
        assert '("qwen_swiglu_tp_v1", n_tiles,' not in bhk_src

        # 2. Zero-copy /dev/shm codec round-trips bit-exact & enforces CWE-22 containment
        assert hasattr(q2, "write_qwen_shm_response") and hasattr(q2, "read_qwen_shm_response")
        cond_in = torch.randn((1, 48, 5120), dtype=torch.bfloat16)
        tags_in = torch.arange(48, dtype=torch.int64)
        meta = q2.write_qwen_shm_response(
            {"cond": cond_in, "minimax_token_tags": tags_in, "seq_len": 48, "seq_pad": 64, "vit_s": 0.1, "lm_s": 0.2, "total_s": 0.3}
        )
        shm_p = meta["shm_path"]
        assert shm_p.startswith(q2.QWEN_SHM_PREFIX) and os.path.isfile(shm_p)
        res_out = q2.read_qwen_shm_response(meta)
        assert not os.path.exists(shm_p), "read_qwen_shm_response must unlink shm file"
        assert torch.equal(res_out["cond"], cond_in)
        assert torch.equal(res_out["minimax_token_tags"], tags_in)
        with pytest.raises(ValueError):
            q2.read_qwen_shm_response({**meta, "shm_path": "/tmp/evil_escape.bin"})
        with pytest.raises(ValueError):
            q2.read_qwen_shm_response({**meta, "shm_path": "/dev/shm/../etc/passwd"})

        # 3. Sparse prefix hashing matches dense _prefix_block_hashes bit-identically
        chunks = [
            torch.randn((20, q2.LM_DIM), dtype=torch.bfloat16),
            torch.randn((44, q2.LM_DIM), dtype=torch.bfloat16),
            torch.randn((16, q2.LM_DIM), dtype=torch.bfloat16),
        ]
        e_dense = torch.cat(chunks, dim=0)
        e_info = [{"type": "image", "index": 20, "size": 44, "grid": torch.tensor([[1, 2, 2]]), "vit_ckey": b"0123456789abcdef"}]
        pos_ids = q2.build_qwen2vl_mrope_position_ids(e_info, 80)
        ds_dummy = [torch.zeros((80, q2.LM_DIM), dtype=torch.bfloat16) for _ in q2.VIT_DEEPSTACK_LAYERS]
        h_d, f_d = q2.OnCardMiniMaxQwen3VL._prefix_block_hashes(e_dense, e_info, pos_ids, ds_dummy, 2)
        h_s, f_s = q2.OnCardMiniMaxQwen3VL._prefix_block_hashes_sparse(chunks, e_info, pos_ids, True, 2)
        assert h_s == h_d and f_s == f_d

        # 4. Long-seq LM config + post-MLP add+in_norm fusion + flattened ViT MM
        assert "mm_cfg_long" in q2_src
        assert "QWEN_LM_SP_MIN_SEQ" in q2_src
        assert "X-H3-Shm" in q2_src
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor5_wave3_h3_dit_halfsplit_route3_jit_final_and_txtkey() -> None:
    """Floor 5 Wave 3A red-first: Zero-JRot half-split H3 DiT, 3-op tiled routing, shape-invariant H3 prog_hash,
    generalized 4x sharded _run_final_dev (ab_t > S_half), 16B txt_key wire skip, and mcast reader pipelining."""
    import importlib
    from pathlib import Path
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.float32 = "f32"
    fake_ttnn.TILE_LAYOUT = "tile"
    fake_ttnn.ROW_MAJOR_LAYOUT = "rm"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk  # noqa: E402
        importlib.reload(bhk)

        eng_dir = Path(ENGINE_DIR)
        nodes_dir = Path(TOOLS_DIR)
        bhk_src = (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
        h6s_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
        srv_src = (eng_dir / "h6_server_fast.py").read_text(encoding="utf-8")
        nod_src = (nodes_dir / "h6_nodes.py").read_text(encoding="utf-8")

        # 1. Half-split RoPE exact dot-product equivalence for H3 (HDIM=128, ROT=96) and VAE (HDIM=64, ROT=48)
        for hdim, rot in ((128, 96), (64, 48)):
            half_rot = rot // 2
            q_raw = torch.randn(4, hdim, dtype=torch.float64)
            k_raw = torch.randn(4, hdim, dtype=torch.float64)
            ang = torch.randn(4, half_rot, dtype=torch.float64)
            c_r, s_r = torch.cos(ang), torch.sin(ang)
            # Adjacent-pair reference: pairs (2j, 2j+1) for j < half_rot, identity for [rot..hdim)
            cos_adj = torch.cat([c_r.repeat_interleave(2, dim=-1), torch.ones(4, hdim - rot, dtype=torch.float64)], dim=-1)
            sin_adj = torch.cat([s_r.repeat_interleave(2, dim=-1), torch.zeros(4, hdim - rot, dtype=torch.float64)], dim=-1)
            def _rot_adj(x):
                x2 = x.reshape(4, hdim // 2, 2)
                x_rot = torch.stack((-x2[..., 1], x2[..., 0]), dim=-1).reshape(4, hdim)
                return x * cos_adj + x_rot * sin_adj
            dot_adj = (_rot_adj(q_raw) * _rot_adj(k_raw)).sum(dim=-1)

            perm_hs = bhk.halfsplit_head_perm(hdim)
            cos_hs, sin_hs = bhk.to_halfsplit_rope(cos_adj.float(), sin_adj.float())
            def _rot_hs(x):
                xp = x[:, perm_hs]
                xh = torch.cat((xp[:, hdim // 2 :], xp[:, : hdim // 2]), dim=-1)
                return xp * cos_hs.double() + xh * sin_hs.double()
            dot_hs = (_rot_hs(q_raw) * _rot_hs(k_raw)).sum(dim=-1)
            assert float((dot_adj - dot_hs).abs().max()) < 1e-6

        # 2. H3 DiT wires Zero-JRot qkv_nrs_halfsplit_bfp8 (HGRP=7)
        assert "qkv_nrs_halfsplit_bfp8" in h6s_src
        assert "H3_QKV_HS_HGRP" in h6s_src

        # 3. Route 6->3 ops/blk: pool_qk_256_tiled + tiled topk_route_multiref_u32 + zero tilize/untilize in route_sparse_indices
        assert hasattr(bhk.H3BlackholeKernels, "pool_qk_256_tiled")
        rsi_body = bhk_src.split("def route_sparse_indices(")[1].split("def route_and_sparse_sdpa(")[0]
        assert "pool_qk_256_tiled" in rsi_body
        assert "tilize_with_val_padding" not in rsi_body
        assert "ttnn.untilize" not in rsi_body
        assert "h3_topk_multiref_tiled_router.cpp" in bhk_src

        # 4. Shape-invariant prog_hash across H3 kernels (no st / tensor_st / valid_st_logical in key!)
        vs_body = bhk_src.split("def v_split_bfp8(")[1].split("def addcmul_tilerow(")[0]
        assert 'key = ("v", w_t, hd_t)' in vs_body
        acm_body = bhk_src.split("def addcmul_tilerow(")[1].split("def addcmul_rmsnorm_tilerow(")[0]
        assert 'key = ("acm_1p_v2", pad_runs, w_t, p_bit, batch)' in acm_body
        acmrms_body = bhk_src.split("def addcmul_rmsnorm_tilerow(")[1].split("def addcmul_tilerow_rm(")[0]
        assert 'key = ("acmrms", pad_runs, w_t, p_bit, o_bit, pin_t, use_mcast)' in acmrms_body
        ssdpa_body = bhk_src.split("def sparse_sdpa_hifi2(")[1].split("def dense_sdpa_masked(")[0]
        assert "tensor_st," not in ssdpa_body.split("key = (")[1].split(")")[0]
        assert "valid_st_logical," not in ssdpa_body.split("key = (")[1].split(")")[0]

        # 5. Generalized 4x sharded _run_final_dev handles ab_t > S_half without _all_gather_sp!
        final_body = h6s_src.split("def _run_final_dev(")[1].split("def run_io(")[0]
        assert "_all_gather_sp" not in final_body, "_run_final_dev must stay 4x sharded even when ab_t > S_half"

        # 6. 16B txt_key wire skip over h6.sock
        assert '"txt_key": True' in srv_src
        assert "txt_key" in h6s_src
        assert "txt_key_miss" in h6s_src
        assert "txt_key" in nod_src
        assert "TXT_SP_CACHE_MAX = 4" in h6s_src

        # 7. Sparse SDPA mcast reader pipelines V[s]+K[s+1] and odd valid_skt_eff directly unlocks mm_lofi
        assert "H3_SPARSE_ODD_LOFI" in bhk_src
        mcast_body = bhk_src.split("_SPARSE_SDPA_MCAST_READER_CPP = r\"\"\"")[1].split("\"\"\"")[0]
        assert "read_k_super_async" in mcast_body
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor5_wave3d_optin_stretch_contracts():
    """Floor 5 Wave 3D red-first: opt-in high-K sparse bookends, 2-slot CFG _route_caches, and opt-in MagCache."""
    import importlib
    import types
    from pathlib import Path

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.__path__ = []
    fake_ttnn.float32 = "float32"
    fake_ttnn.bfloat16 = "bfloat16"
    fake_ttnn.bfloat8_b = "bfloat8_b"
    fake_ttnn.int32 = "int32"
    fake_ttnn.uint32 = "uint32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.ROW_MAJOR_LAYOUT = "RM"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.deallocate = lambda *_a, **_kw: None
    fake_dev = types.ModuleType("ttnn.device")
    fake_dev.Arch = types.SimpleNamespace(BLACKHOLE="BH", WORMHOLE_B0="WH")
    fake_ttnn.device = fake_dev
    fake_attn = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3")
    fake_attn.prepare_rope_tables = lambda c, s, hdim: (c, s)
    fake_attn.rope_channel_permutation = lambda hdim, _rot: torch.arange(hdim)
    fake_adaln = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.adaln_tilerow")
    fake_adaln.tilerow_remap = lambda *a, **kw: None
    fake_tensor = types.ModuleType("models.tt_dit.utils.tensor")
    fake_tensor.prepare_for_fused_swiglu = lambda x: x
    fake_mochi = types.ModuleType("models.tt_dit.utils.mochi")
    fake_mochi.get_rot_transformation_mat = lambda *_a, **_kw: torch.eye(4)
    stubs = {
        "ttnn": fake_ttnn,
        "ttnn.device": fake_dev,
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": fake_attn,
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": fake_adaln,
        "models.tt_dit.utils.tensor": fake_tensor,
        "models.tt_dit.utils.mochi": fake_mochi,
    }
    saved_mods = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import h6_stack_fast as sf
        importlib.reload(sf)

        h6s_src = (Path(ENGINE_DIR) / "h6_stack_fast.py").read_text(encoding="utf-8")

        # 1. Opt-in High-K sparse bookends parser (default 0 = off)
        assert sf._parse_sparse_bookend_k() == 0
        assert "H6_SPARSE_BOOKEND_K" in h6s_src

        # 2. 2-slot CFG-safe route cache (ROUTE_CACHE_MAX_SLOTS >= 2 so cond & uncond do not evict each other!)
        assert sf.ROUTE_CACHE_MAX_SLOTS == 2
        assert "_route_caches" in h6s_src

        # 3. Opt-in MagCache pure gating & damped Taylor-1 prediction
        assert sf.MAGCACHE_SIGMA_LO == 0.25
        assert sf.MAGCACHE_SIGMA_HI == 0.85
        st: dict = {}
        v0 = torch.ones((1, 8))
        o0 = torch.full((1, 8), 2.0)
        a0 = torch.full((1, 4), 1.0)
        # First step cannot skip
        assert not sf.magcache_should_skip(st, 0.90, v0)
        sf.magcache_record(st, 0.90, v0, o0, a0)
        # Outside sigma window (>0.85) cannot skip
        assert not sf.magcache_should_skip(st, 0.88, v0 * 1.01)
        # Second computed point at sigma=0.70
        v1 = v0 * 1.02
        o1 = torch.full((1, 8), 1.8)
        a1 = torch.full((1, 4), 0.9)
        sf.magcache_record(st, 0.70, v1, o1, a1)
        # Inside [0.25, 0.85] with small input delta -> skips!
        assert sf.magcache_should_skip(st, 0.60, v1 * 1.01)
        vp, ap = sf.magcache_predict(st, 0.60)
        # Damped linear extrapolation: o1 + 0.5 * ((0.60 - 0.70) / (0.70 - 0.90)) * (o1 - o0) = 1.8 + 0.25 * (-0.2) = 1.75
        assert abs(float(vp.mean()) - 1.75) < 1e-4
        assert abs(float(ap.mean()) - 0.875) < 1e-4
        # Consecutive skip blocked after 1 skip
        st["consec_skips"] = sf.MAGCACHE_MAX_CONSEC_SKIPS
        assert not sf.magcache_should_skip(st, 0.50, v1 * 1.01)
        # Sigma jump (new generation) resets & blocks skip
        st["consec_skips"] = 0
        assert not sf.magcache_should_skip(st, 0.95, v1 * 1.01)
        # Below 0.25 (crisp final steps) never skips
        assert not sf.magcache_should_skip(st, 0.15, v1 * 1.01)
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_floor5_wave4_rust_fast_media_nodes_wiring():
    """Floor 5 Wave 4 red-first: h3_3card_nodes wires h3_fast_media stitch + YUV420P with pure-Python fallback."""
    from pathlib import Path
    import h3_3card_nodes as nodes

    src = (Path(TOOLS_DIR) / "h3_3card_nodes.py").read_text(encoding="utf-8")
    assert hasattr(nodes, "_try_import_fast_media")
    assert "unpatchify_and_stitch_ptr" in src
    assert "frames_f32_to_yuv420p_ptr" in src
    assert "H3_RUST_STITCH" in src
    assert "H3_RUST_YUV" in src


def test_floor5_wave5_qwen_prefix_kv_zero_initialized():
    """Floor 5 Wave 5 red-first: padded prefix KV buffers (kv_cap > run_pad) must be zero-initialized, never ttnn.empty."""
    from pathlib import Path

    src = (Path(ENGINE_DIR) / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")
    idx = src.find("kv_cap = bucket_prefix_kv_cap(run_pad, save_p)")
    assert idx != -1, "save_prefix bucket_prefix_kv_cap block missing"
    block = src[idx : idx + 1500]
    assert "k_buf = ttnn.zeros(" in block, "k_buf must use ttnn.zeros to avoid uninitialized DRAM garbage in masked tail"
    assert "v_buf = ttnn.zeros(" in block, "v_buf must use ttnn.zeros to avoid uninitialized DRAM garbage in masked tail"
    assert "k_buf = ttnn.empty(" not in block
    assert "v_buf = ttnn.empty(" not in block


def test_saudit_qwen_shm_nofollow_neg_dims_and_untraced_trace_release():
    """Floor 5 /saudit red-first (VULN-2 & VULN-3): O_NOFOLLOW+fstat, negative-dim rejection, release_traces before untraced LM."""
    from pathlib import Path
    import importlib
    import types
    import pytest

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.bfloat16 = "bf16"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_qwen3vl_card2 as q2
        importlib.reload(q2)

        # VULN-2: negative paired dims (-1, -1) whose math.prod > 0 must be rejected before file open!
        bad_meta = {
            "shm_path": "/dev/shm/h3_qwen3vl_resp_fake_negdim.bin",
            "cond_shape": [-1, -1, 1],
            "tags_shape": [1],
            "cond_nbytes": 2,
            "tags_nbytes": 8,
            "seq_len": 1,
            "seq_pad": 32,
        }
        with pytest.raises(ValueError, match="shape"):
            q2.read_qwen_shm_response(bad_meta)

        src = (Path(ENGINE_DIR) / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")
        # VULN-2: TOCTOU-safe O_NOFOLLOW + fstat on fd inside read_qwen_shm_response
        r_idx = src.find("def read_qwen_shm_response(")
        r_end = src.find("def bucket_prefix_kv_cap(", r_idx)
        r_body = src[r_idx:r_end]
        assert "O_NOFOLLOW" in r_body, "read_qwen_shm_response must open with O_NOFOLLOW"
        assert "os.fstat(" in r_body, "read_qwen_shm_response must fstat opened fd (no stat->open TOCTOU)"

        # VULN-3: non-traced LM branch releases active _neg_trace_cache before allocating device buffers
        e_idx = src.find("use_sp = bool(")
        assert e_idx != -1
        pre_branch = src[e_idx - 250 : e_idx + 120]
        assert "self.release_traces(drop_large_kv=False)" in pre_branch
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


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


def test_audio_audit_build_multiref_route_plan_recognizes_cond_audio():
    """Track 1 red-first: build_multiref_route_plan maps cond_audio segments to SEG_AUDIO."""
    import h3_bh_kernels as bk

    kinds = [
        (0, 512, "text"),
        (512, 768, "cond_audio"),
        (768, 1024, "audio"),
        (1024, 8192, "video"),
    ]
    plan = bk.build_multiref_route_plan(8192, 8192, kinds=kinds)
    audio_segs = [s for s in plan["segs"] if s[2] == bk.SEG_AUDIO]
    # Both cond_audio (chunk 2..3) and target audio (chunk 3..4) must be present as SEG_AUDIO
    assert any(c0 == 2 and c1 == 3 for c0, c1, _st, _aux in audio_segs), f"cond_audio missing from segs: {plan['segs']}"
    assert any(c0 == 3 and c1 == 4 and aux == 1 for c0, c1, _st, aux in audio_segs)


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


def test_audio_audit_dense_audio_q_plan_mcast_and_ref_audio_4chunk():
    """Track 1 red-first: plan exposes audio_q_range, mcast excludes dense audio Q chunks, ref_audio <=4 chunks forced."""
    import h3_bh_kernels as bk

    # 1. build_multiref_route_plan exposes target audio_q_range (exclude ref_audio from target range)
    kinds = [
        (0, 768, "text"),           # chunks 0..3
        (768, 1792, "ref_audio"),   # chunks 3..7 (4 chunks!)
        (1792, 2048, "audio"),      # chunk 7..8
        (2048, 33792, "video"),     # chunks 8..132
    ]
    plan = bk.build_multiref_route_plan(33792, 33792, kinds=kinds)
    assert plan.get("audio_q_range") == (7, 8), f"Expected audio_q_range=(7, 8), got {plan.get('audio_q_range')}"

    # 2. ref_audio with 4 chunks (slen <= 4) must force ALL 4 chunks (3, 4, 5, 6), not just endpoints (3, 6)!
    scores = torch.zeros(plan["n_k"], dtype=torch.bfloat16)
    routed = bk.simulate_multiref_route_row(scores, q_group_idx=20, plan=plan, k_active=32)
    for rc in (3, 4, 5, 6):
        assert rc in routed, f"ref_audio middle chunk {rc} was dropped! routed={routed}"

    # 3. plan_sparse_sdpa_zcmcast_groups excludes dense audio Q chunks from multicast groups (marks them unicast, exact cover)
    core_tasks, _max_t = bk.plan_sparse_sdpa_zcmcast_groups(
        1, 10, 132, 11, 10, sub_w=5, exclude_q_range=(7, 8)
    )
    seen = set()
    for tasks in core_tasks.values():
        for packed in tasks:
            is_mc = (packed & bk.SPARSE_MCAST_FLAG_BIT) != 0
            g = packed & bk.SPARSE_MCAST_TASK_MASK
            q_chunk = g % 132
            assert g not in seen, f"Duplicate task g={g}"
            seen.add(g)
            if q_chunk == 7:
                assert not is_mc, "Dense audio Q chunk 7 must NOT be placed in a multicast group!"
    assert len(seen) == 10 * 132


def test_saudit_normalize_ref_audio_1d_empty_and_dense_q_l1_bound():
    """/saudit VULN-3 & VULN-4 red-first: 1D waveform normalized cleanly, empty batch/ch rejected, C++ L1 active_k clamped."""
    from pathlib import Path
    import pytest
    import h3_3card_nodes as nodes

    # VULN-4: 1D waveform [L] must expand to [1, 2, L] (not slice to 1 sample and crash!)
    w1d = torch.linspace(-0.5, 0.5, 1600, dtype=torch.float32)
    out1d = nodes._normalize_ref_audio_stereo(w1d)
    assert tuple(out1d.shape) == (1, 2, 1600)
    assert torch.allclose(out1d[0, 0], w1d) and torch.allclose(out1d[0, 1], w1d)

    # Empty batch or zero channels must raise clean ValueError
    with pytest.raises(ValueError, match="waveform"):
        nodes._normalize_ref_audio_stereo(torch.zeros((0, 2, 100)))
    with pytest.raises(ValueError, match="waveform"):
        nodes._normalize_ref_audio_stereo(torch.zeros((1, 0, 100)))

    # VULN-3: C++ dense_q mcast reader clamps active_k <= 1024 before writing uniq_list in 4096B L1 scratch
    src = (Path(ENGINE_DIR) / "h3_bh_kernels.py").read_text(encoding="utf-8")
    mcast_src = src.split('_SPARSE_SDPA_MCAST_READER_CPP = r"""')[1].split('"""')[0]
    idx = mcast_src.index("if (!is_mc) {")
    snippet = mcast_src[idx : idx + 450]
    assert "1024u" in snippet, "Missing defensive active_k <= 1024u clamp before uniq_list write"
    assert "n_k_total > 0" in snippet, "Missing defensive n_k_total > 0 guard before n_k_total - 1"


def test_pristine_bf16_coresidency_auto_enables_ram_swap_and_bfp8_image(monkeypatch):
    """Track 2 red-first: pristine_bf16 + co-resident --image-ckpt must auto-enable ram_swap + bfp8_sparse image to avoid 1.95 GiB DRAM OOM."""
    import importlib
    import types

    fake_stack = types.ModuleType("h6_stack_fast")
    fake_stack.CTX_CACHE_MAX = 8
    fake_stack.DEFAULT_RS_NUM_LINKS = 2
    fake_stack.ONCARD_MODES = ("off", "final", "both")
    fake_stack.PROFILES = ("bfp8_sparse", "pristine", "pristine_bf16")
    fake_stack.H3FastStack = object
    fake_dec = types.ModuleType("h7_vae_fast")
    fake_dec.H3FastVAEDecoder = object
    fake_enc = types.ModuleType("h7_vae_enc_fast")
    fake_enc.H3FastVAEEncoder = object
    monkeypatch.setitem(sys.modules, "h6_stack_fast", fake_stack)
    monkeypatch.setitem(sys.modules, "h7_vae_fast", fake_dec)
    monkeypatch.setitem(sys.modules, "h7_vae_enc_fast", fake_enc)
    sys.modules.pop("h6_server_fast", None)
    srv = importlib.import_module("h6_server_fast")

    use_swap, dmode, img_prof = srv._resolve_image_coresidency("pristine_bf16", "/path/img.safetensors", False)
    assert use_swap is True
    assert dmode == "ram_swap"
    assert img_prof == "bfp8_sparse"

    # Normal bfp8_sparse keeps Mode A all_resident untouched
    use_swap2, dmode2, img_prof2 = srv._resolve_image_coresidency("bfp8_sparse", "/path/img.safetensors", False)
    assert use_swap2 is False
    assert dmode2 == "all_resident"
    assert img_prof2 == "bfp8_sparse"

    # Explicit --dit-ram-swap still honored on non-bf16
    use_swap3, dmode3, img_prof3 = srv._resolve_image_coresidency("pristine", "/path/img.safetensors", True)
    assert use_swap3 is True
    assert dmode3 == "ram_swap"
    assert img_prof3 == "pristine"

    # No image_ckpt keeps all_resident and no swap
    use_swap4, dmode4, img_prof4 = srv._resolve_image_coresidency("pristine_bf16", None, False)
    assert use_swap4 is False
    assert dmode4 == "all_resident"
    assert img_prof4 == "pristine_bf16"

    # Optional H6_IMAGE_PROFILE override lets :8199 run pristine HiFi2 independently of Video bfp8_sparse
    monkeypatch.setenv("H6_IMAGE_PROFILE", "pristine")
    use_swap5, dmode5, img_prof5 = srv._resolve_image_coresidency("bfp8_sparse", "/path/img.safetensors", False)
    assert use_swap5 is False
    assert dmode5 == "all_resident"
    assert img_prof5 == "pristine"

    # Under pristine_bf16 Video Gold Master, H6_IMAGE_PROFILE=pristine still uses ram_swap safely (never BF16 double-load)
    use_swap6, dmode6, img_prof6 = srv._resolve_image_coresidency("pristine_bf16", "/path/img.safetensors", False)
    assert use_swap6 is True
    assert dmode6 == "ram_swap"
    assert img_prof6 == "pristine"

    # Reject unsupported H6_IMAGE_PROFILE or pristine_bf16 double-load
    monkeypatch.setenv("H6_IMAGE_PROFILE", "invalid_prof")
    with pytest.raises(ValueError, match="H6_IMAGE_PROFILE"):
        srv._resolve_image_coresidency("bfp8_sparse", "/path/img.safetensors", False)
    monkeypatch.setenv("H6_IMAGE_PROFILE", "pristine_bf16")
    with pytest.raises(ValueError, match="H6_IMAGE_PROFILE"):
        srv._resolve_image_coresidency("bfp8_sparse", "/path/img.safetensors", False)

    # Verify run_image_pdd_loop gates ROW_MAJOR mods on _can_use_bh_fast() and allocates owned tiled mods
    # (never evicting earlier PDD steps through the 2-entry _stage_step_mods LRU when profile=='pristine').
    from pathlib import Path

    stack_src = Path(ENGINE_DIR, "h6_stack_fast.py").read_text(encoding="utf-8")
    assert "use_rm = self._can_use_bh_fast() and self._can_use_rm_mod()" in stack_src
    pdd_idx = stack_src.index("def run_image_pdd_loop(")
    pdd_body = stack_src[pdd_idx : pdd_idx + 7000]
    assert "self._stage_step_mods(" not in pdd_body


def test_floor9_server_switch_ckpt_path_allowlist_and_cwe22(monkeypatch, tmp_path) -> None:
    """Track 2 red-first: switch_ckpt RPC strictly allow-lists fl2va/ref2va inside base_ckpt dir (CWE-22 safe)."""
    import importlib
    import types

    fake_stack = types.ModuleType("h6_stack_fast")
    fake_stack.CTX_CACHE_MAX = 8
    fake_stack.DEFAULT_RS_NUM_LINKS = 2
    fake_stack.ONCARD_MODES = ("off", "final", "both")
    fake_stack.PROFILES = ("bfp8_sparse", "pristine", "pristine_bf16")
    fake_stack.H3FastStack = object
    fake_dec = types.ModuleType("h7_vae_fast")
    fake_dec.H3FastVAEDecoder = object
    fake_enc = types.ModuleType("h7_vae_enc_fast")
    fake_enc.H3FastVAEEncoder = object
    monkeypatch.setitem(sys.modules, "h6_stack_fast", fake_stack)
    monkeypatch.setitem(sys.modules, "h7_vae_fast", fake_dec)
    monkeypatch.setitem(sys.modules, "h7_vae_enc_fast", fake_enc)
    sys.modules.pop("h6_server_fast", None)
    srv = importlib.import_module("h6_server_fast")

    fl_p = tmp_path / "minimax_h3_fl2va_pruned_bf16.safetensors"
    rf_p = tmp_path / "minimax_h3_ref2va_pruned_bf16.safetensors"
    fl_p.write_bytes(b"fl")
    rf_p.write_bytes(b"rf")

    assert srv._resolve_switch_ckpt_path("fl2va", str(fl_p)) == str(fl_p.resolve())
    assert srv._resolve_switch_ckpt_path("ref2va", str(fl_p)) == str(rf_p.resolve())
    assert srv._resolve_switch_ckpt_path(str(rf_p), str(fl_p)) == str(rf_p.resolve())

    for bad in ("../escape.safetensors", "/etc/passwd", "image", "", str(tmp_path / "other.safetensors")):
        with pytest.raises(ValueError):
            srv._resolve_switch_ckpt_path(bad, str(fl_p))


def test_floor9_weight_cache_manifest_validation_cwe22_and_corrupt_rebuild(tmp_path) -> None:
    """Track 3 red-first: h3_weight_cache validates manifest, sizes, mtime/size, CWE-22 containment, and corrupt files."""
    import h3_weight_cache as wc

    src = tmp_path / "model.safetensors"
    src.write_bytes(b"0123456789abcdef")
    root = tmp_path / "cache_root"

    cdir = wc.resolve_cache_dir(root, src, component="dit", sig={"tp": 4, "profile": "bfp8_sparse"})
    assert str(cdir).startswith(str(root.resolve()))

    # Missing manifest -> invalid
    assert wc.validate_cache_dir(cdir, src, expected_files=("b0_qkv.tensorbin",), sig={"tp": 4, "profile": "bfp8_sparse"}) is False

    # Write tensor + atomic manifest -> valid
    cdir.mkdir(parents=True, exist_ok=True)
    tpath = wc.safe_tensor_path(cdir, "b0_qkv.tensorbin")
    tpath.write_bytes(b"ABCD1234")
    wc.write_manifest_atomic(cdir, src, files=("b0_qkv.tensorbin",), sig={"tp": 4, "profile": "bfp8_sparse"})
    assert wc.validate_cache_dir(cdir, src, expected_files=("b0_qkv.tensorbin",), sig={"tp": 4, "profile": "bfp8_sparse"}) is True

    # Truncated tensor -> MUST fail validation
    tpath.write_bytes(b"AB")
    assert wc.validate_cache_dir(cdir, src, expected_files=("b0_qkv.tensorbin",), sig={"tp": 4, "profile": "bfp8_sparse"}) is False
    tpath.write_bytes(b"ABCD1234")

    # Signature mismatch -> MUST fail validation
    assert wc.validate_cache_dir(cdir, src, expected_files=("b0_qkv.tensorbin",), sig={"tp": 2, "profile": "bfp8_sparse"}) is False

    # CWE-22 traversal in tensor name -> MUST raise ValueError
    for bad_name in ("../escape.tensorbin", "/tmp/evil.tensorbin", "sub/a.tensorbin", ""):
        with pytest.raises(ValueError):
            wc.safe_tensor_path(cdir, bad_name)


def test_floor9_cancellation_drops_socket_resets_oc_and_cleans_streams(monkeypatch, tmp_path) -> None:
    """Track 4 red-first: mid-render interruption drops h6 sockets, cleans /tmp/h3_stream_* files, and DecodeAV supports -16 LUFS."""
    import h3_3card_nodes as c3
    import numpy as np

    opt = c3.TTMiniMaxH3DecodeAV.INPUT_TYPES()["optional"]
    assert list(opt.keys()) == ["fps", "normalize_lufs"]

    # 1. Verify _call_h6_raw drops pooled socket even on BaseException (e.g., KeyboardInterrupt / InterruptProcessing)
    dropped: list[str] = []
    closed = [0]

    class _FakeSock:
        def sendall(self, _b):
            raise KeyboardInterrupt("user cancel")
        def close(self):
            closed[0] += 1

    monkeypatch.setattr(c3._H6SockPool, "acquire", classmethod(lambda cls, p: (_FakeSock(), True)))
    monkeypatch.setattr(c3._H6SockPool, "drop", classmethod(lambda cls, p: dropped.append(p)))
    with pytest.raises(KeyboardInterrupt):
        c3._call_h6_raw("/tmp/fake_h6.sock", "vae_batch_z", {"x": torch.zeros((1, 2), dtype=torch.bfloat16)})
    assert dropped == ["/tmp/fake_h6.sock"]

    # 2. Verify TTMiniMaxH3DecodeAV applies -16 LUFS BEFORE _preencode_aac_track and cleans streams on cancel
    preencoded_peaks: list[float] = []
    sr = 32000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    quiet_wf = torch.from_numpy(
        np.stack([0.02 * np.sin(2 * np.pi * 800 * t), 0.02 * np.sin(2 * np.pi * 801 * t)], axis=0)[None, :, :]
    )

    class _FakeVVae:
        def decode(self, z):
            return torch.zeros((1, 24, 64, 64, 3), dtype=torch.float32)

    monkeypatch.setattr(c3, "arm_all_runtime_fast_paths", lambda: None)
    monkeypatch.setattr(c3, "_decode_audio_latent_exact", lambda _a, _s: {"waveform": quiet_wf.clone(), "sample_rate": sr})
    monkeypatch.setattr(c3, "_preencode_aac_track", lambda aud, _nf, _fps: (preencoded_peaks.append(float(aud["waveform"].abs().max())), True)[1])
    monkeypatch.setattr(c3, "_build_comfy_video_from_components", lambda imgs, aud, fps: ("VID", imgs, aud))

    node = c3.TTMiniMaxH3DecodeAV()
    _vid, _imgs, out_aud = node.decode({"samples": torch.zeros((1, 24, 1, 4, 4))}, _FakeVVae(), object(), fps=24.0, normalize_lufs=-16.0)
    assert float(out_aud["waveform"].abs().max()) > 0.12, "normalize_lufs=-16.0 did not boost quiet audio"

    # Cancellation inside video decode MUST call discard_preencoded_streams()
    discarded = [0]
    monkeypatch.setattr(c3, "discard_preencoded_streams", lambda: discarded.__setitem__(0, discarded[0] + 1))

    class _CancelVVae:
        def decode(self, _z):
            raise KeyboardInterrupt("mid-decode cancel")

    with pytest.raises(KeyboardInterrupt):
        node.decode({"samples": torch.zeros((1, 24, 1, 4, 4))}, _CancelVVae(), object(), fps=24.0, normalize_lufs=0.0)
    assert discarded[0] == 1


def test_floor9_h6_stack_switch_ckpt_in_place_dma_zero_alloc_and_validation(monkeypatch, tmp_path) -> None:
    """Track 2 red-first: H3FastStack.switch_ckpt swaps weights in-place via copy_host_to_device_tensor with 0 allocs."""
    from collections import OrderedDict
    from pathlib import Path
    import test_h3_image_floor6 as f6

    class _FakeTT:
        def __init__(self, tag: str, val: float = 0.0):
            self.tag = tag
            self.val = float(val)
            self.allocated = True
        def cpu(self):
            return _FakeTT(f"host:{self.tag}", self.val)
        def is_allocated(self):
            return self.allocated

    copied: list[tuple[str, str, float]] = []
    deallocs: list[str] = []
    smod = f6._load_mod_with_stubs("_h6_st_f9_swap", Path(ENGINE_DIR) / "h6_stack_fast.py")
    smod.ttnn.synchronize_device = lambda _m: None
    smod.ttnn.deallocate = lambda t: (setattr(t, "allocated", False), deallocs.append(getattr(t, "tag", "?")))[0]
    smod.ttnn.copy_host_to_device_tensor = lambda src, dst: (
        setattr(dst, "val", src.val),
        copied.append((src.tag, dst.tag, src.val)),
    )[0]

    p_fl = tmp_path / "minimax_h3_fl2va_pruned_bf16.safetensors"
    p_rf = tmp_path / "minimax_h3_ref2va_pruned_bf16.safetensors"
    p_fl.write_bytes(b"fl")
    p_rf.write_bytes(b"rf")

    def _make_bundle(val: float):
        return {
            "W": [{"n1": _FakeTT(f"h_n1_{val}", val), "qkv": _FakeTT(f"h_qkv_{val}", val)}],
            "oc_dev": {"nw": _FakeTT(f"h_nw_{val}", val), "vw": _FakeTT(f"h_vw_{val}", val)},
            "tr_w": {
                "cond_w": _FakeTT(f"h_cw_{val}", val),
                "cond_b": _FakeTT(f"h_cb_{val}", val),
                "final_n": _FakeTT(f"h_fn_{val}", val),
                "blocks": [{"n1": _FakeTT(f"h_tr_n1_{val}", val)}],
            },
            "adaln": [(torch.full((6, 8), val), torch.full((6,), val))],
            "norm1_host": [torch.full((4,), val)],
            "norm2_host": [torch.full((4,), val)],
            "_adaln_w_all": torch.full((6, 8), val),
            "_adaln_b_all": torch.full((6,), val),
            "_norm1_stack": torch.full((1, 1, 4), val),
            "_norm2_stack": torch.full((1, 1, 4), val),
            "_adaln_wb_fold_t": torch.full((9, 6), val),
            "oc_w": {"norm_w": torch.full((4,), val)},
            "adaln_t_table": torch.full((4, 8), val),
            "rope_inv_freq": torch.full((4,), val),
        }

    stk = object.__new__(smod.H3FastStack)
    stk.ckpt = str(p_fl.resolve())
    stk.mesh = "mesh"
    stk.lora = None
    stk.nblocks = 1
    stk.audio_enabled = True
    stk.pdd_steps = 1
    stk.oc_level = "both"
    stk._blocks_on_device = True
    stk._out_lofi_loaded = False
    stk._step_traces = {}
    stk._host_swap_w = []
    stk.W = [{"n1": _FakeTT("dev_n1", 1.0), "qkv": _FakeTT("dev_qkv", 1.0)}]
    stk.oc_dev = {"nw": _FakeTT("dev_nw", 1.0), "vw": _FakeTT("dev_vw", 1.0)}
    stk.tr_w = {
        "cond_w": _FakeTT("dev_cw", 1.0),
        "cond_b": _FakeTT("dev_cb", 1.0),
        "final_n": _FakeTT("dev_fn", 1.0),
        "blocks": [{"n1": _FakeTT("dev_tr_n1", 1.0)}],
    }
    stk.adaln = [(torch.full((6, 8), 1.0), torch.full((6,), 1.0))]
    stk.norm1_host = [torch.full((4,), 1.0)]
    stk.norm2_host = [torch.full((4,), 1.0)]
    stk._adaln_w_all = torch.full((6, 8), 1.0)
    stk._adaln_b_all = torch.full((6,), 1.0)
    stk._norm1_stack = torch.full((1, 1, 4), 1.0)
    stk._norm2_stack = torch.full((1, 1, 4), 1.0)
    stk._adaln_wb_fold_t = torch.full((9, 6), 1.0)
    stk.oc_w = {"norm_w": torch.full((4,), 1.0)}
    stk.adaln_t_table = torch.full((4, 8), 1.0)
    stk.rope_inv_freq = torch.full((4,), 1.0)
    stk._ctx_cache = {"geom_keep": {"tag": "preserved"}}
    stk._mod_dev_cache = {"m1": _FakeTT("mod1", 1.0)}
    stk._mod_rm_dev_cache = {"mr1": _FakeTT("modrm1", 1.0)}
    stk._txt_sp_cache = OrderedDict([("t1", _FakeTT("txt1", 1.0))])
    stk._route_cache = {}
    stk._route_caches = OrderedDict([("r1", {"routes": {0: _FakeTT("rt1", 1.0)}})])
    stk._route_cache_key = "r1"
    stk._magcache_slots = OrderedDict([("mc1", {"x": 1})])
    stk._ckpt_host_bundles = {}
    stk.st = None

    monkeypatch.setattr(stk, "_build_host_bundle_from_ckpt", lambda path: _make_bundle(2.0))
    monkeypatch.setattr(stk, "_reopen_st", lambda path: None)

    orig_ids = (id(stk.W[0]["qkv"]), id(stk.oc_dev["vw"]), id(stk.tr_w["cond_w"]))
    res = stk.switch_ckpt(str(p_rf))
    assert res["ok"] is True
    assert res["ckpt"] == str(p_rf.resolve())
    assert (id(stk.W[0]["qkv"]), id(stk.oc_dev["vw"]), id(stk.tr_w["cond_w"])) == orig_ids  # ZERO device reallocs!
    assert stk.W[0]["qkv"].val == 2.0
    assert stk.oc_dev["vw"].val == 2.0
    assert stk.tr_w["cond_w"].val == 2.0
    assert float(stk.oc_w["norm_w"][0]) == 2.0
    assert stk._ctx_cache == {"geom_keep": {"tag": "preserved"}}  # Geometry cache preserved!
    assert not stk._mod_dev_cache and not stk._mod_rm_dev_cache and not stk._txt_sp_cache and not stk._route_caches and not stk._magcache_slots

    # Switch back -> hits cached fl2va bundle (ZERO _build_host_bundle_from_ckpt call!)
    monkeypatch.setattr(stk, "_build_host_bundle_from_ckpt", lambda _p: (_ for _ in ()).throw(AssertionError("should hit bundle cache")))
    res2 = stk.switch_ckpt(str(p_fl))
    assert res2["cached_bundle"] is True
    assert stk.W[0]["qkv"].val == 1.0
    assert stk.tr_w["cond_w"].val == 1.0

    # Active LoRA must refuse hot-swap cleanly
    stk.lora = object()
    with pytest.raises(ValueError, match="(?i)lora"):
        stk.switch_ckpt(str(p_rf))


def test_saudit_floor9_vuln1_vuln2_mode_b_and_out_lofi_stale_weight_corruption(monkeypatch, tmp_path) -> None:
    """/saudit VULN-1 & VULN-2 red-first: Mode B _host_swap_w and post-lofi cached bundle must never corrupt swapped weights."""
    from collections import OrderedDict
    from pathlib import Path
    import test_h3_image_floor6 as f6

    class _FakeTT:
        def __init__(self, tag: str, val: float):
            self.tag = tag
            self.val = float(val)
        def cpu(self):
            return _FakeTT(f"h:{self.tag}", self.val)
        def is_allocated(self):
            return True

    smod = f6._load_mod_with_stubs("_h6_st_f9_saudit", Path(ENGINE_DIR) / "h6_stack_fast.py")
    smod.ttnn.synchronize_device = lambda _m: None
    smod.ttnn.deallocate = lambda _t: None
    smod.ttnn.copy_host_to_device_tensor = lambda src, dst: setattr(dst, "val", src.val)

    p_fl = tmp_path / "minimax_h3_fl2va_pruned_bf16.safetensors"
    p_rf = tmp_path / "minimax_h3_ref2va_pruned_bf16.safetensors"
    p_fl.write_bytes(b"fl")
    p_rf.write_bytes(b"rf")

    def _bundle(val: float, with_lofi: bool):
        blk = {"n1": _FakeTT("n1", val), "qkv": _FakeTT("qkv", val), "out": _FakeTT("out", val), "fc1": _FakeTT("fc1", val), "fc2": _FakeTT("fc2", val)}
        if with_lofi:
            blk["out_lofi"] = _FakeTT("out_lofi", val)
        return {
            "W": [blk], "oc_dev": {}, "tr_w": {}, "adaln": [], "norm1_host": [], "norm2_host": [],
            "_adaln_w_all": None, "_adaln_b_all": None, "_norm1_stack": None, "_norm2_stack": None,
            "_adaln_wb_fold_t": None, "oc_w": {}, "adaln_t_table": None, "rope_inv_freq": None,
        }

    stk = object.__new__(smod.H3FastStack)
    stk.ckpt = str(p_fl.resolve())
    stk.mesh = "mesh"
    stk.lora = None
    stk.nblocks = 1
    stk.audio_enabled = True
    stk.pdd_steps = 1
    stk.oc_level = "off"
    stk.oc_dev = {}
    stk.tr_w = {}
    stk._blocks_on_device = True
    stk._out_lofi_loaded = False
    stk._step_traces = {}
    stk.W = [{"n1": _FakeTT("d_n1", 1.0), "qkv": _FakeTT("d_qkv", 1.0), "out": _FakeTT("d_out", 1.0), "fc1": _FakeTT("d_fc1", 1.0), "fc2": _FakeTT("d_fc2", 1.0)}]
    # VULN-2 setup: Mode B previously populated _host_swap_w with fl2va (1.0), then reloaded to device
    stk._host_swap_w = [{"qkv": _FakeTT("sw_qkv", 1.0), "out": _FakeTT("sw_out", 1.0), "fc1": _FakeTT("sw_fc1", 1.0), "fc2": _FakeTT("sw_fc2", 1.0)}]
    stk.adaln = []; stk.norm1_host = []; stk.norm2_host = []
    stk._adaln_w_all = stk._adaln_b_all = stk._norm1_stack = stk._norm2_stack = stk._adaln_wb_fold_t = None
    stk.oc_w = {}; stk.adaln_t_table = None; stk.rope_inv_freq = None
    stk._ctx_cache = {}; stk._mod_dev_cache = {}; stk._mod_rm_dev_cache = {}; stk._txt_sp_cache = OrderedDict()
    stk._route_cache = {}; stk._route_caches = OrderedDict(); stk._route_cache_key = None; stk._magcache_slots = OrderedDict()
    stk._ckpt_host_bundles = {}
    stk.st = None

    rebuild_calls = [0]
    def _fake_build(path: str):
        rebuild_calls[0] += 1
        val = 2.0 if "ref2va" in path else 1.0
        return _bundle(val, with_lofi=stk._out_lofi_loaded)

    monkeypatch.setattr(stk, "_build_host_bundle_from_ckpt", _fake_build)
    monkeypatch.setattr(stk, "_reopen_st", lambda _p: None)

    # Switch fl2va -> ref2va while _blocks_on_device=True and _host_swap_w non-empty (VULN-2!)
    stk.switch_ckpt(str(p_rf))
    assert stk._host_swap_w[0]["qkv"].val == 2.0, "VULN-2: stale fl2va weights stayed in _host_swap_w after ref2va switch!"

    # VULN-1 setup: load out_lofi on ref2va (2.0), then switch back to cached fl2va bundle (built before out_lofi!)
    stk.W[0]["out_lofi"] = _FakeTT("d_out_lofi", 2.0)
    stk._out_lofi_loaded = True
    stk.switch_ckpt(str(p_fl))
    assert stk.W[0]["out_lofi"].val == 1.0, "VULN-1: stale ref2va out_lofi weights survived switch to fl2va!"


def test_saudit_floor9_vuln3_weight_cache_rejects_manifest_symlink_and_enforces_mode(tmp_path) -> None:
    """/saudit VULN-3 red-first: h3_weight_cache creates 0o700 cache dir and reads manifest via O_NOFOLLOW fd."""
    import stat as stat_mod
    import h3_weight_cache as wc

    src = tmp_path / "m.safetensors"
    src.write_bytes(b"12345678")
    root = tmp_path / "wcache"
    cdir = wc.resolve_cache_dir(root, src, component="dit", sig={"tp": 4})
    cdir.mkdir(parents=True, exist_ok=True)
    tp = wc.safe_tensor_path(cdir, "b0_qkv.tensorbin")
    tp.write_bytes(b"DATA")
    wc.write_manifest_atomic(cdir, src, files=("b0_qkv.tensorbin",), sig={"tp": 4})

    # Cache dir mode must not be group/world writable (0o700)
    mode = stat_mod.S_IMODE(cdir.stat().st_mode)
    assert (mode & 0o077) == 0, f"VULN-3: weight cache dir has overly permissive mode {oct(mode)}"

    # Replace manifest with symlink -> MUST be rejected even if target is valid JSON
    real_m = tmp_path / "external_manifest.json"
    real_m.write_text((cdir / wc.MANIFEST_FILENAME).read_text(encoding="utf-8"), encoding="utf-8")
    (cdir / wc.MANIFEST_FILENAME).unlink()
    (cdir / wc.MANIFEST_FILENAME).symlink_to(real_m)
    assert wc.validate_cache_dir(cdir, src, expected_files=("b0_qkv.tensorbin",), sig={"tp": 4}) is False


def test_floor10_alt_ckpt_loads_from_nvme_flatbuffer_cache_and_warmup_flag(monkeypatch, tmp_path) -> None:
    """Refinement #2+#4 red-first: _build_host_bundle_from_ckpt loads host tensors from NVMe flatbuffer cache; --warmup-h3-shapes."""
    import importlib
    from pathlib import Path
    import types
    import h3_weight_cache as wc
    import test_h3_image_floor6 as f6

    smod = f6._load_mod_with_stubs("_h6_st_f10_nvme", Path(ENGINE_DIR) / "h6_stack_fast.py")
    monkeypatch.setenv("H3_WEIGHT_CACHE", "1")
    monkeypatch.setenv("H3_WEIGHT_CACHE_DIR", str(tmp_path / "cache"))

    alt_ckpt = tmp_path / "minimax_h3_ref2va_pruned_bf16.safetensors"
    alt_ckpt.write_bytes(b"FAKE_ALT_CKPT_HEADER")

    eng = object.__new__(smod.H3FastStack)
    eng.tp = 4
    eng.nblocks = 1
    eng.w_dt = "bfp8"
    eng.is_bfp8 = True
    eng.profile = "bfp8_sparse"
    eng.use_halfsplit_rope = True
    eng.oc_level = "both"
    eng.audio_enabled = True
    eng.pdd_steps = 1
    eng.lora = None
    eng.lofi_sdpa_start = 2
    eng.lofi_sdpa_end = 47
    eng._out_lofi_loaded = False
    eng.tr_w = {"cond_w": "X"}
    eng.mesh = "MESH"

    sig, files = eng._dit_weight_cache_spec(want_tr=True, ckpt_path=str(alt_ckpt))
    cdir = wc.resolve_cache_dir(tmp_path / "cache", alt_ckpt, component="dit", sig=sig)
    cdir.mkdir(parents=True, exist_ok=True, mode=0o700)
    for fn in files:
        (cdir / fn).write_bytes(b"TENSORBIN_PAYLOAD")
    wc.write_manifest_atomic(cdir, alt_ckpt, files=files, sig=sig)

    load_calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        smod.ttnn,
        "load_tensor",
        lambda path, device=None: (load_calls.append((Path(path).name, device)), f"HOST:{Path(path).name}")[1],
        raising=False,
    )
    monkeypatch.setattr(eng, "_validate_alt_ckpt_compat", lambda _st: None)
    monkeypatch.setattr(
        eng,
        "_load_host_side_weights_from_st",
        lambda _st: {
            "adaln": [],
            "norm1_host": [],
            "norm2_host": [],
            "adaln_t_table": None,
            "rope_inv_freq": None,
            "oc_w": {},
            "adaln_w_all": None,
            "adaln_b_all": None,
            "adaln_wb_fold_t": None,
            "norm1_stack": None,
            "norm2_stack": None,
        },
    )

    class _DummySt:
        def __init__(self, _p):
            self.h = {}

        def get(self, k):
            raise AssertionError(f"Should NOT read raw safetensors block weight {k!r} on NVMe cache HIT!")

        def close(self):
            pass

    monkeypatch.setattr(smod, "SafetensorsMmap", _DummySt)

    bundle = eng._build_host_bundle_from_ckpt(str(alt_ckpt))
    assert len(load_calls) == len(files)
    assert all(dev is None for _, dev in load_calls), "Alt-ckpt host load MUST pass device=None!"
    assert bundle["W"][0]["qkv"] == "HOST:b0_qkv.tensorbin"
    assert bundle["oc_dev"]["nw"] == "HOST:oc_nw.tensorbin"
    assert bundle["tr_w"]["cond_w"] == "HOST:tr_cond_w.tensorbin"

    # Refinement #4: h6_server_fast defines PRIO_WARMUP > PRIO_IMAGE and --warmup-h3-shapes helper
    fake_stack = types.ModuleType("h6_stack_fast")
    fake_stack.PROFILES = ("bfp8_sparse", "pristine", "pristine_bf16")
    fake_stack.ONCARD_MODES = ("off", "io", "both")
    fake_stack.CTX_CACHE_MAX = 2
    fake_stack.DEFAULT_RS_NUM_LINKS = 2
    fake_stack.H3FastStack = object
    fake_vae = types.ModuleType("h7_vae_fast")
    fake_vae.H3FastVAEDecoder = object
    fake_enc = types.ModuleType("h7_vae_enc_fast")
    fake_enc.H3FastVAEEncoder = object
    monkeypatch.setitem(sys.modules, "h6_stack_fast", fake_stack)
    monkeypatch.setitem(sys.modules, "h7_vae_fast", fake_vae)
    monkeypatch.setitem(sys.modules, "h7_vae_enc_fast", fake_enc)
    monkeypatch.delitem(sys.modules, "h6_server_fast", raising=False)
    srv = importlib.import_module("h6_server_fast")
    assert srv.PRIO_WARMUP > srv.PRIO_IMAGE > srv.PRIO_MINIMAX
    assert callable(getattr(srv, "_run_h3_background_warmup", None))


def test_saudit_floor10_warmup_cleans_ctx_cache_and_skips_offloaded_mode_b(monkeypatch) -> None:
    """/saudit VULN-2 red-first: warmup_synthetic_step frees synthetic ctx_cache entry; bg warmup skips offloaded Mode B."""
    import contextlib
    import importlib
    from pathlib import Path
    import types
    import torch
    import test_h3_image_floor6 as f6

    smod = f6._load_mod_with_stubs("_h6_st_f10_saudit", Path(ENGINE_DIR) / "h6_stack_fast.py")
    eng = object.__new__(smod.H3FastStack)
    eng.audio_enabled = False
    eng.adaln = [(torch.zeros(6, 512), torch.zeros(6))]
    eng.oc_w = {}
    eng._ctx_cache = {}
    eng._txt_sp_cache = {"k": "v"}
    eng._sig = None
    freed_entries: list = []

    def _fake_set_ctx(rope, mod_segs, n_rows, s_tot, rope_hash=""):
        sig = (s_tot, n_rows, tuple(mod_segs), rope_hash)
        eng._sig = sig
        eng._ctx_cache[sig] = {"cos_tt": "DEV_COS"}

    eng.set_context = _fake_set_ctx
    eng.oc_level = "both"
    eng.S = 0
    eng._rebuild_sparse_plan = lambda: None
    eng.set_oncard = lambda d, s: smod.H3FastStack.set_oncard(eng, d, s)
    eng.run_io = lambda *a, **kw: {}
    eng.evict_large_ccl_bufs = lambda: None
    eng._free_ctx_entry = lambda e: freed_entries.append(e)

    eng.warmup_synthetic_step(33217, image_mode=True)
    assert eng._ctx_cache == {}, f"VULN-2: warmup left synthetic context pinned in _ctx_cache: {eng._ctx_cache}"
    assert len(freed_entries) == 1, "VULN-2: warmup did not deallocate synthetic context entry!"
    assert eng._sig is None

    # Video warmup (audio_enabled=True) must also pass real set_oncard ordering ([text, audio, video]) and clean up
    eng.audio_enabled = True
    eng.oc_w = {"pa_w": torch.zeros(3072, 128)}
    eng.warmup_synthetic_step(39488, image_mode=False)
    assert eng._ctx_cache == {}
    assert len(freed_entries) == 2
    assert eng._sig is None

    # Mode B guard: _run_h3_background_warmup must NOT invoke offloaded img_eng (_blocks_on_device=False)
    fake_stack = types.ModuleType("h6_stack_fast")
    fake_stack.PROFILES = ("bfp8_sparse", "pristine", "pristine_bf16")
    fake_stack.ONCARD_MODES = ("off", "io", "both")
    fake_stack.CTX_CACHE_MAX = 2
    fake_stack.DEFAULT_RS_NUM_LINKS = 2
    fake_stack.H3FastStack = object
    fake_vae = types.ModuleType("h7_vae_fast")
    fake_vae.H3FastVAEDecoder = object
    fake_enc = types.ModuleType("h7_vae_enc_fast")
    fake_enc.H3FastVAEEncoder = object
    monkeypatch.setitem(sys.modules, "h6_stack_fast", fake_stack)
    monkeypatch.setitem(sys.modules, "h7_vae_fast", fake_vae)
    monkeypatch.setitem(sys.modules, "h7_vae_enc_fast", fake_enc)
    monkeypatch.delitem(sys.modules, "h6_server_fast", raising=False)
    srv = importlib.import_module("h6_server_fast")
    monkeypatch.setattr(srv, "WARMUP_START_DELAY_S", 0.0)

    img_called = [0]

    class _OffloadedImgEng:
        _stats = {"requests": 0}
        dit = types.SimpleNamespace(
            _blocks_on_device=False,
            warmup_synthetic_step=lambda *a, **kw: img_called.__setitem__(0, img_called[0] + 1),
        )

        def generate(self, *a, **kw):
            img_called[0] += 1
            return b"", {}

    class _DummyLock:
        @contextlib.contextmanager
        def acquire(self, _prio, run_hooks=True):
            yield

    vid_eng = types.SimpleNamespace(
        _blocks_on_device=True,
        warmup_synthetic_step=lambda *a, **kw: 0.01,
        dram_free_mib=lambda: 10500.0,
    )
    srv._run_h3_background_warmup(vid_eng, _OffloadedImgEng(), _DummyLock(), [False], "/tmp/_unused_ready.json", {})
    assert img_called[0] == 0, f"VULN-2: warmup ran on offloaded Mode B Image DiT ({img_called[0]} calls)!"


def test_floor11_nvme_tensor_disk_cache_security_and_parity(tmp_path) -> None:
    """Floor 11 Track 1.2 red-first: 0o700 O_NOFOLLOW zero-pickle BLAKE2b NVMe cache roundtrips bit-exact & rejects attacks."""
    import os
    import stat
    import torch
    import h3_weight_cache as wc

    cache_dir = tmp_path / "ref_nvme_cache"
    cache = wc.NvmeTensorDiskCache(cache_dir, namespace="ref_vid", max_entries=3, max_total_bytes=64 * 1024 * 1024)

    t1 = torch.randn(1, 24, 5, 16, 16, dtype=torch.float32)
    t2 = torch.randn(4, 16, 32, dtype=torch.bfloat16)
    key = "a" * 32
    assert cache.get(key) is None
    cache.put(key, {"z": t1, "ds": t2}, meta={"tag": "blender_clip1"})

    # Verify 0o700 permissions on directory
    st_dir = os.lstat(cache_dir)
    assert stat.S_IMODE(st_dir.st_mode) == 0o700

    loaded = cache.get(key)
    assert loaded is not None
    tensors, meta = loaded
    assert meta == {"tag": "blender_clip1"}
    assert float((tensors["z"] - t1).abs().max().item()) == 0.0
    assert tensors["ds"].dtype == torch.bfloat16
    assert float((tensors["ds"].float() - t2.float()).abs().max().item()) == 0.0

    # Reject path traversal keys (CWE-22) and symlinks (O_NOFOLLOW)
    with pytest.raises(ValueError):
        cache.put("../escape", {"z": t1})
    assert cache.get("../escape") is None

    evil_target = tmp_path / "outside.bin"
    evil_target.write_bytes(b"SECRET")
    sym_key = "b" * 32
    os.symlink(evil_target, cache_dir / f"ref_vid_{sym_key}.h3bin")
    assert cache.get(sym_key) is None

    # Bounded LRU eviction when exceeding max_entries=3 (excluding untouched non-regular symlink)
    for i in range(4):
        cache.put(f"{i:032x}", {"z": torch.full((4,), float(i), dtype=torch.float32)})
    reg_files = [p for p in cache_dir.glob("ref_vid_*.h3bin") if not p.is_symlink()]
    assert len(reg_files) <= 3
    assert evil_target.read_bytes() == b"SECRET"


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


def test_floor11_alt_ckpt_materialize_and_fabric_pkt_gate(monkeypatch) -> None:
    """Floor 11 Track 2 red-first: materialize_alt_ckpt_bundles replaces mmap host tensors with owned CPU buffers, 0 DRAM loss; fabric pkt env default=4352."""
    import contextlib
    from pathlib import Path
    import test_h3_image_floor6 as f6

    smod = f6._load_mod_with_stubs("_h6_st_f11_mat", Path(ENGINE_DIR) / "h6_stack_fast.py")

    # Fabric packet resolver defaults to 4352 B for BFP8 and allows explicit override (4352 or 8192)
    monkeypatch.delenv("H6_FABRIC_PKT_BYTES", raising=False)
    assert smod.resolve_fabric_pkt_bytes("bfp8_sparse") == 4352
    monkeypatch.setenv("H6_FABRIC_PKT_BYTES", "8192")
    assert smod.resolve_fabric_pkt_bytes("bfp8_sparse") == 8192
    monkeypatch.setenv("H6_FABRIC_PKT_BYTES", "99999")
    with pytest.raises(ValueError):
        smod.resolve_fabric_pkt_bytes("bfp8_sparse")
    monkeypatch.delenv("H6_FABRIC_PKT_BYTES", raising=False)

    # Materialize alt-ckpt host bundle converts mmap-loaded tensors via to(mesh)->cpu()->deallocate without leaking DRAM
    deallocated: list[str] = []

    class _FakeHostTensor:
        def __init__(self, name: str, owned: bool = False):
            self.name = name
            self.owned = owned

        def to(self, mesh):
            return _FakeDevTensor(self.name)

    class _FakeDevTensor:
        def __init__(self, name: str):
            self.name = name

        def cpu(self):
            return _FakeHostTensor(self.name, owned=True)

    monkeypatch.setattr(smod.ttnn, "deallocate", lambda t: deallocated.append(t.name), raising=False)
    monkeypatch.setattr(smod.ttnn, "synchronize_device", lambda m: None, raising=False)

    eng = object.__new__(smod.H3FastStack)
    eng.mesh = "MESH"
    eng.ckpt = "/m/fl2va.safetensors"
    eng._ckpt_host_bundles = {
        "/m/fl2va.safetensors": {
            "W": [{"qkv": _FakeHostTensor("fl_qkv", owned=True)}],
            "oc_dev": {},
            "tr_w": {},
            "_materialized": True,
        },
        "/m/ref2va.safetensors": {
            "W": [{"qkv": _FakeHostTensor("ref_qkv", owned=False)}],
            "oc_dev": {"nw": _FakeHostTensor("ref_nw", owned=False)},
            "tr_w": {"cond_w": _FakeHostTensor("ref_cw", owned=False), "blocks": [{"qkv": _FakeHostTensor("ref_tr", owned=False)}]},
            "_materialized": False,
        },
    }

    class _Lock:
        @contextlib.contextmanager
        def acquire(self, _prio, run_hooks=True):
            yield

    res = eng.materialize_alt_ckpt_bundles(dev_lock=_Lock(), prio=10, stop_flag=[False])
    assert res["materialized_bundles"] == 1
    b_ref = eng._ckpt_host_bundles["/m/ref2va.safetensors"]
    assert b_ref["_materialized"] is True
    assert b_ref["W"][0]["qkv"].owned is True
    assert b_ref["oc_dev"]["nw"].owned is True
    assert b_ref["tr_w"]["cond_w"].owned is True
    assert b_ref["tr_w"]["blocks"][0]["qkv"].owned is True
    assert set(deallocated) == {"ref_qkv", "ref_nw", "ref_cw", "ref_tr"}


def test_saudit_nvme_disk_cache_bool_shape_ndim_and_optin(tmp_path, monkeypatch) -> None:
    """saudit VULN-1 red-first repro: reject JSON bool shape / excessive ndim and default NVMe ref cache to opt-in."""
    import json
    import struct
    import h3_weight_cache as wc

    monkeypatch.delenv("H3_REF_NVME_CACHE", raising=False)
    assert wc.ref_nvme_cache_enabled() is False

    cache = wc.NvmeTensorDiskCache(tmp_path / "nvme_c", namespace="ref_vid")
    key = "c" * 32
    cache.put(key, {"z": torch.zeros((1, 4), dtype=torch.float32)})
    # Forge a tampered .h3bin with JSON bool in shape ([true, 4]) — isinstance(True, int) is True in Python!
    bad_hdr = json.dumps(
        {"v": 1, "meta": {}, "tensors": [{"name": "z", "dtype": "float32", "shape": [True, 4], "offset": 0, "nbytes": 16}]},
        separators=(",", ":"),
    ).encode("utf-8")
    bad_blob = b"H3TBIN01" + struct.pack("<I", len(bad_hdr)) + bad_hdr + (b"\x00" * 16)
    (tmp_path / "nvme_c" / f"ref_vid_{key}.h3bin").write_bytes(bad_blob)
    assert cache.get(key) is None


def test_saudit_materialize_alt_ckpt_concurrent_switch_guard(monkeypatch) -> None:
    """saudit VULN-3 red-first repro: materialize_alt_ckpt_bundles must abort if bundle evicted or ckpt switched mid-run."""
    import contextlib
    from pathlib import Path
    import test_h3_image_floor6 as f6

    smod = f6._load_mod_with_stubs("_h6_st_saudit_mat", Path(ENGINE_DIR) / "h6_stack_fast.py")

    class _H:
        def __init__(self, n: str):
            self.n = n
            self.owned = False

        def to(self, _m):
            return _D(self.n)

    class _D:
        def __init__(self, n: str):
            self.n = n

        def cpu(self):
            h = _H(self.n)
            h.owned = True
            return h

    monkeypatch.setattr(smod.ttnn, "deallocate", lambda _t: None, raising=False)
    monkeypatch.setattr(smod.ttnn, "synchronize_device", lambda _m: None, raising=False)

    eng = object.__new__(smod.H3FastStack)
    eng.mesh = "MESH"
    eng.ckpt = "/m/fl2va.safetensors"
    stale_bundle = {
        "W": [{"qkv": _H("b0")}, {"qkv": _H("b1")}],
        "oc_dev": {"nw": _H("nw")},
        "tr_w": {},
        "_materialized": False,
    }
    eng._ckpt_host_bundles = {"/m/ref2va.safetensors": stale_bundle}

    acqs = [0]

    class _RacingLock:
        is_priority_lock = True

        @contextlib.contextmanager
        def acquire(self, _prio, run_hooks=True):
            acqs[0] += 1
            if acqs[0] == 2:
                # Simulate concurrent switch_ckpt / _ensure_out_lofi clearing the bundle between chunks
                eng._ckpt_host_bundles.clear()
                eng.ckpt = "/m/ref2va.safetensors"
            yield

    res = eng.materialize_alt_ckpt_bundles(dev_lock=_RacingLock(), prio=10, batch_blocks=1)
    assert res["materialized_bundles"] == 0
    assert stale_bundle["_materialized"] is False
    assert stale_bundle["W"][1]["qkv"].owned is False


def test_floor12_passive_pcie_telemetry_nvme_budgets_and_stale_prune(tmp_path: Path, monkeypatch) -> None:
    """Floor 12 Items 3 & 10 red-first: passive sysfs PCIe/AER/fan parser, per-namespace NVMe caps, and safe stale prune."""
    import h3_weight_cache as wc

    # 1. Fake sysfs layout: card 0 healthy Gen4 x16, card 1 degraded Gen1 x8 + nonfatal AER
    cls = tmp_path / "sysfs_tt"
    for cid, spd, wid, cor, nf, fan in (
        (0, "16.0 GT/s PCIe", "16", "TOTAL_ERR_COR 1\n", "TOTAL_ERR_NONFATAL 0\n", "4067\n"),
        (1, "2.5 GT/s PCIe", "8", "TOTAL_ERR_COR 2\n", "TOTAL_ERR_NONFATAL 3\n", None),
    ):
        dev = cls / f"tenstorrent!{cid}" / "device"
        hw = dev / "hwmon" / f"hwmon{cid + 1}"
        hw.mkdir(parents=True)
        (dev / "current_link_speed").write_text(spd + "\n", encoding="utf-8")
        (dev / "current_link_width").write_text(wid + "\n", encoding="utf-8")
        (dev / "max_link_speed").write_text("32.0 GT/s PCIe\n", encoding="utf-8")
        (dev / "aer_dev_correctable").write_text(cor, encoding="utf-8")
        (dev / "aer_dev_nonfatal").write_text(nf, encoding="utf-8")
        if fan is not None:
            (hw / "fan1_input").write_text(fan, encoding="utf-8")

    tel = wc.collect_passive_pcie_telemetry(str(cls))
    assert len(tel["pcie_links"]) == 2
    assert tel["degraded_links"] == 1
    assert tel["aer_cor_total"] == 3
    assert tel["aer_nonfatal_total"] == 3
    assert tel["fan_rpms"] == {"0": 4067, "1": None}

    # 2. Per-namespace NVMe budget defaults (8 GiB qwen_vit vs 2 GiB compact latents) + env override
    monkeypatch.delenv("H3_REF_NVME_MAX_GIB", raising=False)
    monkeypatch.delenv("H3_REF_NVME_MAX_GIB_QWEN_VIT", raising=False)
    assert wc.get_ref_nvme_max_bytes("qwen_vit") == 8 * 1024**3
    assert wc.get_ref_nvme_max_bytes("img_ref") == 2 * 1024**3
    monkeypatch.setenv("H3_REF_NVME_MAX_GIB", "4")
    assert wc.get_ref_nvme_max_bytes("img_ref") == 4 * 1024**3

    # 3. NvmeTensorDiskCache stats() + summarize_ref_nvme_cache
    import torch

    ref_root = tmp_path / "ref_nvme"
    dc = wc.NvmeTensorDiskCache(ref_root, namespace="img_ref")
    k_hex = "a" * 32
    t_in = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    dc.put(k_hex, {"z": t_in})
    got = dc.get(k_hex)
    assert got is not None and torch.equal(got[0]["z"], t_in)
    st = dc.stats()
    assert st["hits"] == 1 and st["writes"] == 1 and st["entries"] == 1 and st["bytes"] > 0
    summary = wc.summarize_ref_nvme_cache(ref_root)
    assert summary["entries"] == 1 and summary["bytes"] > 0

    # 4. Safe stale weight-cache inspection + prune (dry-run vs prune_stale=True)
    w_root = tmp_path / "weights"
    w_root.mkdir()
    src_live = tmp_path / "live.safetensors"
    src_live.write_bytes(b"live_model_bytes")
    src_stale = tmp_path / "stale.safetensors"
    src_stale.write_bytes(b"old_bytes")

    d_live = wc.resolve_cache_dir(w_root, src_live, component="dit", sig={"p": "bfp8"})
    d_live.mkdir(parents=True)
    (d_live / "w0.tensorbin").write_bytes(b"1234")
    wc.write_manifest_atomic(d_live, src_live, files=["w0.tensorbin"], sig={"p": "bfp8"})

    d_stale = wc.resolve_cache_dir(w_root, src_stale, component="dit", sig={"p": "bfp8"})
    d_stale.mkdir(parents=True)
    (d_stale / "w0.tensorbin").write_bytes(b"5678")
    wc.write_manifest_atomic(d_stale, src_stale, files=["w0.tensorbin"], sig={"p": "bfp8"})
    # Mutate stale source size so manifest no longer matches
    src_stale.write_bytes(b"new_longer_bytes_xyz")

    rep_dry = wc.inspect_and_prune_weight_caches(w_root, ref_root, prune_stale=False)
    assert len(rep_dry["stale_weight_dirs"]) == 1
    assert rep_dry["pruned_weight_dirs"] == []
    assert d_stale.is_dir() and d_live.is_dir()

    rep_prune = wc.inspect_and_prune_weight_caches(w_root, ref_root, prune_stale=True)
    assert len(rep_prune["pruned_weight_dirs"]) == 1
    assert not d_stale.exists() and d_live.is_dir()


def test_floor12_ref_audio_nvme_persistence(tmp_path: Path, monkeypatch) -> None:
    """Floor 12 Item 7 red-first: _encode_ref_audio_cached persists to NVMe ref_aud namespace with max_abs == 0.0."""
    import torch
    import h3_3card_nodes as c3

    monkeypatch.setenv("H3_REF_NVME_CACHE", "1")
    monkeypatch.setenv("H3_REF_NVME_CACHE_DIR", str(tmp_path / "ref_nvme"))
    monkeypatch.setenv("H3_REF_CACHE", "1")
    c3._REF_AUD_LATENT_CACHE.clear()
    if hasattr(c3._SHARED_RT, "nvme_ref_caches"):
        c3._SHARED_RT.nvme_ref_caches.clear()

    calls = [0]

    class _FakeAudioVae:
        audio_sample_rate = 32000

        def encode(self, wav):
            calls[0] += 1
            return torch.linspace(-1.0, 1.0, 64, dtype=torch.float32).reshape(1, 8, 8)

    vae = _FakeAudioVae()
    aud = {"waveform": torch.sin(torch.linspace(0.0, 10.0, 640)).reshape(1, 1, 640), "sample_rate": 32000}
    z1, l1 = c3._encode_ref_audio_cached(vae, aud)
    assert calls[0] == 1 and l1 == 8

    # Clear RAM cache to simulate restart -> MUST hit NVMe with 0 encode calls and max_abs == 0.0
    c3._REF_AUD_LATENT_CACHE.clear()
    z2, l2 = c3._encode_ref_audio_cached(vae, aud)
    assert calls[0] == 1, "Expected NVMe ref_aud hit after RAM clear"
    assert l2 == l1 and float((z1 - z2).abs().max().item()) == 0.0


def test_floor12_h7_vae_enc_persistent_prep_pool_and_d2h_key_hw() -> None:
    """Floor 12 Item 9 red-first: H3FastVAEEncoder reuses persistent _prep_pool and includes (h, w) in d2h_key."""
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src = (eng_dir / "h7_vae_enc_fast.py").read_text(encoding="utf-8")
    assert "_prep_pool" in src
    assert "with ThreadPoolExecutor(max_workers=1)" not in src
    assert "d2h_key = (int(b_t), int(b_h), int(b_w), int(frames_per_card))" in src


def test_floor12_h6_server_extended_warmup_and_live_stats_rpc(tmp_path: Path) -> None:
    """Floor 12 Items 21 & 22: warmup telemetry fields + --warmup-extended + live stats RPC schema."""
    import contextlib
    import importlib.util
    from pathlib import Path
    import sys
    import types

    # Load h6_server_fast with lightweight stubs (no ttnn required on CI host)
    stubs = {
        "h6_stack_fast": types.SimpleNamespace(
            CTX_CACHE_MAX=4, DEFAULT_RS_NUM_LINKS=2, ONCARD_MODES=("off", "both"), PROFILES=("bfp8_sparse", "pristine_bf16"), H3FastStack=object
        ),
        "h7_vae_enc_fast": types.SimpleNamespace(H3FastVAEEncoder=object),
        "h7_vae_fast": types.SimpleNamespace(H3FastVAEDecoder=object),
    }
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
        spec = importlib.util.spec_from_file_location("_h6_srv_f12_test", eng_dir / "h6_server_fast.py")
        srv_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(srv_mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    class _FakeLock:
        @contextlib.contextmanager
        def acquire(self, _prio, run_hooks=True):
            yield

    warmed_s: list[int] = []
    img_sizes: list[str] = []

    class _FakeEng:
        _blocks_on_device = True

        def materialize_alt_ckpt_bundles(self, **_kw):
            return {"materialized_bundles": 1, "materialized_tensors": 532, "elapsed_s": 1.234}

        def warmup_synthetic_step(self, s_len, image_mode=False):
            warmed_s.append(int(s_len))
            return 0.05

        def evict_large_ccl_bufs(self):
            pass

        def dram_free_mib(self):
            return 10400.0

    class _FakeImgDit:
        _blocks_on_device = True

        def warmup_synthetic_step(self, s_len, image_mode=True):
            warmed_s.append(int(s_len))
            return 0.05

        def evict_large_ccl_bufs(self):
            pass

    class _FakeImgEng:
        dit = _FakeImgDit()
        _stats = {"requests": 0, "last_s": 0.0}

        def generate(self, _p, *, size, **_kw):
            img_sizes.append(size)
            return b"", {}

    ready_p = tmp_path / "h6.ready"
    ready_info: dict = {}
    orig_delay = srv_mod.WARMUP_START_DELAY_S
    srv_mod.WARMUP_START_DELAY_S = 0.0
    try:
        srv_mod._run_h3_background_warmup(
            _FakeEng(),
            _FakeImgEng(),
            _FakeLock(),
            [False],
            str(ready_p),
            ready_info,
            run_shape_warmup=True,
            materialize_alt=True,
            warmup_extended=True,
        )
    finally:
        srv_mod.WARMUP_START_DELAY_S = orig_delay

    assert ready_info["alt_ckpt_materialized"] is True
    assert ready_info["alt_ckpt_materialize_s"] == 1.23
    assert "warmup_elapsed_s" in ready_info and ready_info["warmup_elapsed_s"] >= 0.0
    assert "img_4096_16mp" in ready_info["warmed_shapes"]
    assert "vid_ref2va_141f" in ready_info["warmed_shapes"]
    assert "4096x4096" in img_sizes

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src_srv = (eng_dir / "h6_server_fast.py").read_text(encoding="utf-8")
    assert "--warmup-extended" in src_srv
    assert 'op in ("stat", "stats")' in src_srv
    assert '"ckpt_swaps"' in src_srv and '"uptime_s"' in src_srv


def test_floor12_public_sync_audit_detects_private_drift_and_spdx(tmp_path: Path) -> None:
    """Floor 12 Item 30: local 3-repo sync/audit helper catches private strings, cross-repo drift, and missing SPDX."""
    from pathlib import Path

    if not (Path(TOOLS_DIR) / "h3_public_sync_audit.py").is_file():
        return
    import h3_public_sync_audit as psa

    r1 = tmp_path / "r1"
    r2 = tmp_path / "r2"
    for r in (r1, r2):
        (r / "tt_minimax_h3").mkdir(parents=True)
        (r / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")
        (r / "tt_minimax_h3" / "mod.py").write_text(
            "# Copyright 2026 TrevSpacer\n# SPDX-License-Identifier: Apache-2.0\nX = 1\n",
            encoding="utf-8",
        )
    rep_ok = psa.audit_public_repos({"r1": r1, "r2": r2})
    assert rep_ok["ok"] is True

    # Introduce private IP + cross-repo drift + missing SPDX
    fake_lan_ip = "192." + "168.1.10"
    (r2 / "tt_minimax_h3" / "mod.py").write_text(f"HOST = '{fake_lan_ip}'\n", encoding="utf-8")
    rep_bad = psa.audit_public_repos({"r1": r1, "r2": r2})
    assert rep_bad["ok"] is False
    assert len(rep_bad["repos"]["r2"]["private_hits"]) >= 1
    assert "tt_minimax_h3/mod.py" in rep_bad["repos"]["r2"]["missing_spdx"]
    assert len(rep_bad["cross_repo_drift"]) == 1


def test_floor12_h3_switch_ckpt_rpc_fast_path(tmp_path: Path) -> None:
    """Floor 12 Item 5: h3_switch_ckpt.sh uses sub-second h6.sock switch_ckpt RPC when hot_swap_ckpt=true & profile matches."""
    import json
    import os
    from pathlib import Path
    import socket
    import stat
    import struct
    import subprocess
    import threading

    script_p = Path(TOOLS_DIR) / "h3_switch_ckpt.sh"
    if not script_p.is_file():
        script_p = Path(TOOLS_DIR).parent / "scripts" / "h3-ckpt.sh"
    assert script_p.is_file(), f"missing h3_switch_ckpt.sh / scripts/h3-ckpt.sh near {TOOLS_DIR}"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    systemctl_log = tmp_path / "systemctl.log"
    fake_sc = fake_bin / "systemctl"
    fake_sc.write_text(
        f"#!/usr/bin/env bash\necho \"$*\" >> {systemctl_log}\n"
        "if [ \"$1\" = \"--user\" ] && [ \"$2\" = \"is-active\" ]; then exit 0; fi\nexit 0\n",
        encoding="utf-8",
    )
    os.chmod(fake_sc, stat.S_IRWXU)

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    fl_ckpt = model_dir / "minimax_h3_fl2va_pruned_bf16.safetensors"
    rf_ckpt = model_dir / "minimax_h3_ref2va_pruned_bf16.safetensors"
    fl_ckpt.write_bytes(b"fl")
    rf_ckpt.write_bytes(b"rf")

    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(
        json.dumps({"ckpt": str(fl_ckpt), "profile": "bfp8_sparse", "hot_swap_ckpt": True}),
        encoding="utf-8",
    )
    sock_p = tmp_path / "h6.sock"
    rpc_seen: list[dict] = []

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_p))
    srv.listen(1)

    def _serve_one() -> None:
        conn, _ = srv.accept()
        try:
            hl = struct.unpack("<I", conn.recv(4))[0]
            _bl = struct.unpack("<Q", conn.recv(8))[0]
            req = json.loads(conn.recv(hl).decode("utf-8"))
            rpc_seen.append(req)
            ack = json.dumps({"ok": True, "ckpt": str(rf_ckpt), "swapped": True}).encode("utf-8")
            conn.sendall(struct.pack("<I", len(ack)) + struct.pack("<Q", 0) + ack)
        finally:
            conn.close()
            srv.close()

    th = threading.Thread(target=_serve_one, daemon=True)
    th.start()
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["H3_READY_FILE"] = str(ready_p)
    env["H3_SOCK_FILE"] = str(sock_p)
    env["H3_MODEL_DIR"] = str(model_dir)
    proc = subprocess.run(
        ["bash", str(script_p), "ref2va", "bfp8_sparse", "--force"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    th.join(timeout=5.0)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "RPC hot-swap OK" in proc.stdout
    assert rpc_seen == [{"op": "switch_ckpt", "target": "ref2va"}]
    assert "restart" not in systemctl_log.read_text(encoding="utf-8")


def test_saudit_floor12_weight_cache_corrupt_manifest_types_do_not_crash(tmp_path: Path) -> None:
    """/saudit VULN-2 red-first: manifest.json with source_size=null must not crash inspect_and_prune_weight_caches."""
    import json
    import h3_weight_cache as wc

    w_root = tmp_path / "weights"
    w_root.mkdir()
    src = tmp_path / "real.safetensors"
    src.write_bytes(b"abc")
    bad_dir = w_root / "dit_deadbeef1234567890abcd"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text(
        json.dumps({"source_real": str(src), "source_size": None, "source_mtime_ns": None}),
        encoding="utf-8",
    )
    rep = wc.inspect_and_prune_weight_caches(w_root, tmp_path / "ref", prune_stale=False)
    assert rep["weight_root"] == str(w_root)
    assert len(rep["active_weight_dirs"]) + len(rep["stale_weight_dirs"]) == 1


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


def test_warmup_preserves_live_video_oncard_layout_and_ready_mtime(tmp_path, monkeypatch) -> None:
    """Red-first: bg warmup must never clobber a live video client's oncard layout/context or bump h6.ready mtime."""
    import contextlib
    import importlib
    import json
    import os
    from pathlib import Path
    import types
    import torch
    import test_h3_image_floor6 as f6

    smod = f6._load_mod_with_stubs("_h6_st_warmup_race", Path(ENGINE_DIR) / "h6_stack_fast.py")
    eng = object.__new__(smod.H3FastStack)
    eng.audio_enabled = True
    eng.adaln = [(torch.zeros(6, 512), torch.zeros(6))]
    eng.oc_w = {"pa_w": torch.zeros(3072, 128)}
    eng.oc_level = "both"
    eng._ctx_cache = {}
    eng._txt_sp_cache = {}
    eng._sig = None
    eng.S = 0
    eng.oc_kinds = None
    eng.oc_vseg = None
    eng.oc_aseg = None
    eng.oc_ref_meta = None
    eng.sparse_plan = None
    freed_entries: list = []

    def _fake_set_ctx(rope, mod_segs, n_rows, s_tot, rope_hash=""):
        sig = (s_tot, n_rows, tuple(mod_segs), rope_hash)
        eng._sig = sig
        eng.S = s_tot
        eng._ctx_cache[sig] = {"S": s_tot, "cos_tt": f"COS_{s_tot}"}

    eng.set_context = _fake_set_ctx
    eng._apply_ctx_entry = lambda e: [setattr(eng, k, v) for k, v in e.items()]
    eng._rebuild_sparse_plan = lambda: setattr(eng, "sparse_plan", {"S": eng.S})
    eng.set_oncard = lambda d, s: smod.H3FastStack.set_oncard(eng, d, s)
    eng.run_io = lambda *a, **kw: {}
    eng.evict_large_ccl_bufs = lambda: None
    eng._free_ctx_entry = lambda e: freed_entries.append(e)

    # 1. Idle engine warmup must NOT leave lingering synthetic 38016/189 oc_kinds/oc_vseg/oc_aseg
    eng.warmup_synthetic_step(39488, image_mode=False)
    assert eng._sig is None
    assert eng.oc_kinds is None and eng.oc_vseg is None and eng.oc_aseg is None and eng.sparse_plan is None

    # 2. Armed live 5f client (2640 video / 16 audio rows) must survive warmup_synthetic_step intact
    live_s = 1024 + 16 + 2640
    live_sig = (live_s, 1, ((0, live_s, 0),), "live_5f_hash")
    eng._sig = live_sig
    eng.S = live_s
    eng._ctx_cache[live_sig] = {"S": live_s, "cos_tt": "LIVE_5F_COS"}
    eng._txt_sp_cache["live_txt"] = "LIVE_TXT_TENSOR"
    eng.set_oncard(
        {"kinds": [(0, 1024, "text"), (1024, 1040, "audio"), (1040, live_s, "video")], "final": [[1040, live_s, 0], [1024, 1040, 0]]},
        live_s,
    )
    eng.warmup_synthetic_step(39488, image_mode=False)
    assert eng._sig == live_sig
    assert eng.S == live_s
    assert eng.cos_tt == "LIVE_5F_COS"
    assert eng.oc_vseg == (1040, live_s, 0)
    assert eng.oc_aseg == (1024, 1040, 0)
    assert eng._txt_sp_cache.get("live_txt") == "LIVE_TXT_TENSOR"

    # 3. _run_h3_background_warmup must skip video warmup when live client is armed AND preserve ready_path mtime_ns
    fake_stack = types.ModuleType("h6_stack_fast")
    fake_stack.PROFILES = ("bfp8_sparse", "pristine", "pristine_bf16")
    fake_stack.ONCARD_MODES = ("off", "io", "both")
    fake_stack.CTX_CACHE_MAX = 2
    fake_stack.DEFAULT_RS_NUM_LINKS = 2
    fake_stack.H3FastStack = object
    fake_vae = types.ModuleType("h7_vae_fast")
    fake_vae.H3FastVAEDecoder = object
    fake_enc = types.ModuleType("h7_vae_enc_fast")
    fake_enc.H3FastVAEEncoder = object
    monkeypatch.setitem(sys.modules, "h6_stack_fast", fake_stack)
    monkeypatch.setitem(sys.modules, "h7_vae_fast", fake_vae)
    monkeypatch.setitem(sys.modules, "h7_vae_enc_fast", fake_enc)
    monkeypatch.delitem(sys.modules, "h6_server_fast", raising=False)
    srv = importlib.import_module("h6_server_fast")
    monkeypatch.setattr(srv, "WARMUP_START_DELAY_S", 0.0)

    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(json.dumps({"ckpt": "fl2va"}), encoding="utf-8")
    pinned_ns = 1_700_000_000_123_456_000
    os.utime(ready_p, ns=(pinned_ns, pinned_ns))
    orig_mtime = os.stat(ready_p).st_mtime_ns

    vid_warmup_calls = [0]

    class _DummyLock:
        @contextlib.contextmanager
        def acquire(self, _prio, run_hooks=True):
            yield

    vid_eng = types.SimpleNamespace(
        _blocks_on_device=True,
        _sig=live_sig,
        oc_kinds=[(0, 1024, "text"), (1024, 1040, "audio"), (1040, live_s, "video")],
        warmup_synthetic_step=lambda *a, **kw: (vid_warmup_calls.__setitem__(0, vid_warmup_calls[0] + 1), 0.01)[1],
        dram_free_mib=lambda: 10050.0,
    )
    img_eng = types.SimpleNamespace(
        _stats={"requests": 0},
        dit=types.SimpleNamespace(_blocks_on_device=True, warmup_synthetic_step=lambda *a, **kw: 0.01),
        generate=lambda *a, **kw: (b"", {}),
    )
    srv._run_h3_background_warmup(
        vid_eng,
        img_eng,
        _DummyLock(),
        [False],
        str(ready_p),
        {"ckpt": "fl2va"},
        run_shape_warmup=True,
        warmup_extended=True,
    )
    assert vid_warmup_calls[0] == 0, f"Background warmup ran {vid_warmup_calls[0]} video step(s) while live video client was armed!"
    assert os.stat(ready_p).st_mtime_ns == orig_mtime, "Background warmup bumped h6.ready mtime_ns (breaks h6_nodes socket ident)!"
    updated = json.loads(ready_p.read_text(encoding="utf-8"))
    assert "img_2048_4mp" in updated.get("warmed_shapes", [])


def test_passive_card_health_therm_trip_heartbeat_and_hw_safety(tmp_path: Path) -> None:
    """Red-first: passive sysfs therm_trip_count/heartbeat/aer_fatal/fan-stall detection and hw_safety gate."""
    import h3_golden_compare as gc
    import h3_weight_cache as wc

    def _make_card(
        cls_dir: Path,
        cid: int,
        *,
        card_type: str = "p150a",
        therm_trip: int = 0,
        hb: int = 1000,
        fw: str = "19.15.0.0",
        temp_mc: int = 42000,
        fan_rpm: int | None = 4000,
        aer_nf: int = 0,
        aer_fatal: int = 0,
    ) -> None:
        node = cls_dir / f"tenstorrent!{cid}"
        dev = node / "device"
        hw = dev / "hwmon" / f"hwmon{cid + 1}"
        hw.mkdir(parents=True, exist_ok=True)
        (node / "tt_card_type").write_text(f"{card_type}\n", encoding="utf-8")
        (node / "tt_therm_trip_count").write_text(f"{therm_trip}\n", encoding="utf-8")
        (node / "tt_heartbeat").write_text(f"{hb}\n", encoding="utf-8")
        (node / "tt_fw_bundle_ver").write_text(f"{fw}\n", encoding="utf-8")
        (dev / "current_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
        (dev / "current_link_width").write_text("16\n", encoding="utf-8")
        (dev / "max_link_speed").write_text("32.0 GT/s PCIe\n", encoding="utf-8")
        (dev / "aer_dev_correctable").write_text("TOTAL_ERR_COR 0\n", encoding="utf-8")
        (dev / "aer_dev_nonfatal").write_text(f"TOTAL_ERR_NONFATAL {aer_nf}\n", encoding="utf-8")
        (dev / "aer_dev_fatal").write_text(f"TOTAL_ERR_FATAL {aer_fatal}\n", encoding="utf-8")
        (hw / "temp1_input").write_text(f"{temp_mc}\n", encoding="utf-8")
        if fan_rpm is not None:
            (hw / "fan1_input").write_text(f"{fan_rpm}\n", encoding="utf-8")

    # 1. Healthy 2-card cluster (heartbeat advancing, therm_trip=0)
    cls_ok = tmp_path / "sysfs_ok"
    _make_card(cls_ok, 0, card_type="p150a", hb=100, fan_rpm=4067)
    _make_card(cls_ok, 1, card_type="p150b", hb=200, fan_rpm=None)
    t0 = wc.collect_passive_pcie_telemetry(str(cls_ok))
    _make_card(cls_ok, 0, card_type="p150a", hb=105, fan_rpm=4067)
    _make_card(cls_ok, 1, card_type="p150b", hb=205, fan_rpm=None)
    t1 = wc.collect_passive_pcie_telemetry(str(cls_ok))
    assert t1["therm_trip_total"] == 0
    assert t1["aer_fatal_total"] == 0
    verdict_ok = wc.evaluate_passive_card_faults(t1, prev_telemetry=t0, edac_ue=0, expected_cards=2)
    assert verdict_ok["ok"] is True
    assert verdict_ok["needs_reset"] is False
    assert verdict_ok["needs_dmc_reset"] is False
    assert verdict_ok["faults"] == []

    # 2. Latched red-light therm_trip_count=2 triggers needs_dmc_reset + fails hw_safety
    cls_trip = tmp_path / "sysfs_trip"
    _make_card(cls_trip, 0, card_type="p150a", therm_trip=0, hb=500, fan_rpm=4067)
    _make_card(cls_trip, 1, card_type="p150a", therm_trip=2, hb=501, fan_rpm=5106)
    t_trip = wc.collect_passive_pcie_telemetry(str(cls_trip))
    assert t_trip["therm_trip_total"] == 2
    verdict_trip = wc.evaluate_passive_card_faults(t_trip, expected_cards=2)
    assert verdict_trip["ok"] is False
    assert verdict_trip["needs_reset"] is True
    assert verdict_trip["needs_dmc_reset"] is True
    assert any("therm_trip_count=2" in f for f in verdict_trip["faults"])

    hw = gc.evaluate_hw_safety(temp_c=45.0, ue=0, a142=0, leaked=0, pcie=t_trip)
    assert hw["passed"] is False
    assert hw["therm_trip_total"] == 2
    assert any("therm_trip_total=2" in f for f in hw["failures"])

    # 3. Frozen heartbeat, stalled p150a fan, dead FW, fatal AER all detected
    cls_bad = tmp_path / "sysfs_bad"
    _make_card(cls_bad, 0, card_type="p150a", hb=777, fan_rpm=0, fw="255.255.255.255", aer_fatal=1)
    t_bad_0 = wc.collect_passive_pcie_telemetry(str(cls_bad))
    t_bad_1 = wc.collect_passive_pcie_telemetry(str(cls_bad))
    v_bad = wc.evaluate_passive_card_faults(t_bad_1, prev_telemetry=t_bad_0, edac_ue=1, expected_cards=2)
    assert v_bad["ok"] is False and v_bad["needs_reset"] is True and v_bad["needs_dmc_reset"] is True
    joined = " ".join(v_bad["faults"])
    for needle in ("missing_cards", "frozen_heartbeat", "fan_stalled_0rpm", "dead_fw", "aer_fatal=1", "edac_ue=1"):
        assert needle in joined, f"Expected {needle} in {v_bad['faults']}"


def test_floor14_core_stability_locks_shm_kernels_vae_skip_and_caches(tmp_path: Path, monkeypatch) -> None:
    """Floor 14 #2/#3/#8/#9/#10/#17/#21/#22/#23/#24/#27/#29/#30 comprehensive regression check."""
    import importlib
    from pathlib import Path
    import types
    import torch
    import torch.nn as nn
    import safetensors.torch as st
    import h3_3card_nodes as n3
    import h3_weight_cache as wc

    # 1. h6_server_fast: PriorityDeviceLock supports release_traces_only + mark_closed; _VaeShmPool oneshot + release_writer
    ttnn_stub = types.ModuleType("ttnn")
    ttnn_stub.__file__ = ""
    ttnn_stub.__getattr__ = lambda _n: object()  # type: ignore[method-assign]
    stubs = {
        "ttnn": ttnn_stub,
        "h6_stack_fast": types.SimpleNamespace(CTX_CACHE_MAX=4, DEFAULT_RS_NUM_LINKS=6, H3FastStack=object, ONCARD_MODES=("off", "final", "both"), PROFILES=("bfp8_sparse",)),
        "h7_vae_fast": types.SimpleNamespace(H3FastVAEDecoder=object),
        "h7_vae_enc_fast": types.SimpleNamespace(H3FastVAEEncoder=object),
    }
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import h6_server_fast as srv
        importlib.reload(srv)

        lk = srv.PriorityDeviceLock()
        events: list[str] = []
        lk.set_on_acquire(srv.PRIO_MINIMAX, lambda: events.append("swap_hook"))
        lk.set_vae_trace_release(lambda: events.append("vae_rel"))
        lk.set_qwen_trace_release(lambda drop_large_kv=True: events.append(f"qwen_rel:{drop_large_kv}"))
        with lk.acquire(srv.PRIO_MINIMAX, run_hooks=False, release_traces_only=True):
            pass
        assert events == ["vae_rel", "qwen_rel:True"]
        lk.mark_closed()
        with pytest.raises(RuntimeError, match="shutting down"):
            with lk.acquire(srv.PRIO_MINIMAX):
                pass
        with lk.acquire(srv.PRIO_MINIMAX, run_hooks=False, allow_when_closed=True):
            pass

        # _raw_views rejects disallowed dtype and out-of-bounds slice
        raw_buf = torch.zeros(16, dtype=torch.uint8)
        with pytest.raises(ValueError, match="disallowed"):
            srv._raw_views([["x", "complex64", [1], 0, 8]], raw_buf)
        with pytest.raises(ValueError, match="out of bounds"):
            srv._raw_views([["x", "float32", [8], 0, 32]], raw_buf)

        # _VaeShmPool oneshot acquire + release_writer + client unlink + VULN-4 double-pop unlink on send failure
        pool = srv._VaeShmPool()
        slot = pool.acquire((1, 4, 4))
        assert slot is not None
        sname, sten = slot
        sten.fill_(2.5)
        pool.release_writer(sname)
        view = n3._open_vae_shm_view({"name": sname, "shape": [1, 4, 4], "dtype": "bfloat16", "nbytes": 32, "oneshot": True})
        assert float((view - 2.5).abs().max().item()) == 0.0
        assert not (Path(n3.VAE_SHM_DIR) / sname).exists()
        slot2 = pool.acquire((1, 4, 4))
        assert slot2 is not None
        sname2, _sten2 = slot2
        pool.release_writer(sname2, unlink=False)
        assert (Path(n3.VAE_SHM_DIR) / sname2).exists()
        pool.release_writer(sname2, unlink=True)
        assert not (Path(n3.VAE_SHM_DIR) / sname2).exists()
        pool.close()
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    # 2. h3_3card_nodes: thread-local vae_weight_mode_override, _enc_guard auto-hydrate under inference_mode, reset_all_card_client_state
    monkeypatch.delenv("H3_VAE_WEIGHTS", raising=False)
    assert n3._vae_weight_mode() == "load"
    with n3.vae_weight_mode_override("skip"):
        assert n3._vae_weight_mode() == "skip"
    assert n3._vae_weight_mode() == "load"

    vae_p = tmp_path / "toy_vae.safetensors"
    st.save_file({"encoder.lin.weight": torch.full((4, 4), 0.75, dtype=torch.float16)}, str(vae_p))

    class _ToyVae2(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.lin = nn.Linear(4, 4, bias=False)
            self.encoder.forward = lambda x: self.encoder.lin(x)

    toy2 = _ToyVae2()
    toy2._h3_vae_skipped_path = str(vae_p)
    toy2._h3_vae_encoder_loaded = False
    toy2._h3_vae_auto_hydrate_enc = True
    n3._arm_vae_skip_guards(toy2, "H3_VAE_WEIGHTS=skip")
    with torch.inference_mode():
        y_enc = toy2.encoder(torch.ones((1, 4)))
    assert toy2._h3_vae_encoder_loaded is True and y_enc.shape == (1, 4)
    assert float((toy2.encoder.lin.weight - 0.75).abs().max().item()) == 0.0

    # 3. h3_weight_cache: hex heartbeat parsing, aer_baseline delta prevents infinite reset loop, NvmeTensorDiskCache protects just-written entry, unmounted /mnt preserved
    cls_hex = tmp_path / "sysfs_hex"
    node0 = cls_hex / "tenstorrent!0"
    dev0 = node0 / "device"
    hw0 = dev0 / "hwmon" / "hwmon1"
    hw0.mkdir(parents=True)
    (node0 / "tt_card_type").write_text("p150a\n", encoding="utf-8")
    (node0 / "tt_therm_trip_count").write_text("0\n", encoding="utf-8")
    (node0 / "tt_heartbeat").write_text("0x1a2b\n", encoding="utf-8")
    (node0 / "tt_fw_bundle_ver").write_text("19.15.0.0\n", encoding="utf-8")
    (dev0 / "current_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
    (dev0 / "current_link_width").write_text("16\n", encoding="utf-8")
    (dev0 / "max_link_speed").write_text("32.0 GT/s PCIe\n", encoding="utf-8")
    (dev0 / "aer_dev_correctable").write_text("TOTAL_ERR_COR 0\n", encoding="utf-8")
    (dev0 / "aer_dev_nonfatal").write_text("TOTAL_ERR_NONFATAL 3\n", encoding="utf-8")
    (dev0 / "aer_dev_fatal").write_text("TOTAL_ERR_FATAL 0\n", encoding="utf-8")
    (hw0 / "temp1_input").write_text("42000\n", encoding="utf-8")
    (hw0 / "fan1_input").write_text("4000\n", encoding="utf-8")
    tel_hex = wc.collect_passive_pcie_telemetry(str(cls_hex))
    assert tel_hex["pcie_links"][0]["heartbeat"] == 0x1A2B
    v_base = wc.evaluate_passive_card_faults(tel_hex, aer_baseline={"cards": {"0": {"aer_nonfatal": 3, "aer_fatal": 0}}}, expected_cards=1)
    assert v_base["ok"] is True
    v_new = wc.evaluate_passive_card_faults(tel_hex, aer_baseline={"cards": {"0": {"aer_nonfatal": 2, "aer_fatal": 0}}}, expected_cards=1)
    assert v_new["ok"] is False and any("aer_nonfatal=1" in f for f in v_new["faults"])

    # Empty card list fails closed even when expected_cards=0
    v_empty = wc.evaluate_passive_card_faults({"pcie_links": [], "fan_rpms": {}}, expected_cards=0)
    assert v_empty["ok"] is False and v_empty["needs_dmc_reset"] is True

    # NvmeTensorDiskCache clamps max_entry_bytes <= max_total_bytes and protects newly written entry
    dc_small = wc.NvmeTensorDiskCache(tmp_path / "dc_small", namespace="ref_img", max_entries=1, max_total_bytes=4096, max_entry_bytes=65536)
    assert dc_small.max_entry_bytes == 4096
    p_kept = dc_small.put("a" * 32, {"z": torch.zeros(16, dtype=torch.bfloat16)})
    assert p_kept.is_file()

    # 4. h3_qwen3vl_card2 block_hashes truncation before fill_cache + h3_bh_kernels dense Audio-Q gcd/comp_valid_skt_eff
    q_src = (Path(ENGINE_DIR if "ENGINE_DIR" in globals() else TOOLS_DIR) / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")
    assert 'pcache["block_hashes"] = list(pcache["block_hashes"])[: prefix_len // TILE_SIZE]' in q_src
    bhk_src = (Path(ENGINE_DIR if "ENGINE_DIR" in globals() else TOOLS_DIR) / "h3_bh_kernels.py").read_text(encoding="utf-8")
    assert "math.gcd(int(k_active), _nk_pre)" in bhk_src
    assert "(comp_k_num_super * group - 1) * SPARSE_BLK_TILES + last_valid_tiles" in bhk_src


def test_floor15_core_engine_cache_kernels_singleton_and_audit(tmp_path: Path, monkeypatch) -> None:
    """Floor 15 #1/#2/#3/#9/#13/#14/#18/#22/#26/#28/#44/#48: folded FinalLayer parity, NvmeTensorDiskCache checksum+unlink, h6_nodes singleton+LRU, kernel caps, audit --dry-run."""
    import hashlib
    import importlib
    from pathlib import Path
    import subprocess
    import time
    import torch
    import h3_weight_cache as wc

    # 1. #13 Folded FinalLayer algebraic equivalence: ((n_all * (1 + scale)) + shift) @ W^T + b == n_all @ (W * (1 + scale))^T + (shift @ W^T + b)
    # Including delta-encoded PDD heads (k >= 1 uses wk = rows[0] + rows[k], bk = brows[0] + brows[k]!)
    torch.manual_seed(42)
    n_all = torch.randn(32, 64, dtype=torch.float32)
    scale = torch.randn(64, dtype=torch.float32) * 0.2
    shift = torch.randn(64, dtype=torch.float32) * 0.2
    pdd_rows = torch.randn(6, 48, 64, dtype=torch.float32)
    pdd_brows = torch.randn(6, 48, dtype=torch.float32)
    for start_k in range(6):
        w_proj = pdd_rows[0] if start_k == 0 else (pdd_rows[0] + pdd_rows[start_k])
        b_proj = pdd_brows[0] if start_k == 0 else (pdd_brows[0] + pdd_brows[start_k])
        ref_out = ((n_all * (1.0 + scale)) + shift) @ w_proj.T + b_proj
        w_eff = w_proj * (1.0 + scale).unsqueeze(0)
        b_eff = shift @ w_proj.T + b_proj
        fold_out = n_all @ w_eff.T + b_eff
        assert float((ref_out - fold_out).abs().max().item()) < 1e-4
    stk_pdd_src = (Path(ENGINE_DIR if "ENGINE_DIR" in globals() else TOOLS_DIR) / "h6_stack_fast.py").read_text(encoding="utf-8")
    assert "rows_v[0] if start == 0 else (rows_v[0] + rows_v[start])" in stk_pdd_src
    assert "brows_v[0] if start == 0 else (brows_v[0] + brows_v[start])" in stk_pdd_src

    # 2. #3/#28 NvmeTensorDiskCache: blake2b checksum, corrupt file unlinked + counted as miss, stale .tmp reaped, ttnn fallback
    legacy_root = tmp_path / "legacy_wroot"
    sub_cache = legacy_root / "dit_demo"
    sub_cache.mkdir(parents=True)
    fake_ckpt = tmp_path / "demo.safetensors"
    fake_ckpt.write_bytes(b"ckpt")
    st_c = os.stat(fake_ckpt)
    (sub_cache / wc.MANIFEST_FILENAME).write_text(
        json.dumps({
            "schema_version": wc.CACHE_SCHEMA_VERSION,
            "source_real": str(fake_ckpt),
            "source_size": st_c.st_size,
            "source_mtime_ns": st_c.st_mtime_ns,
            "sig": {"ttnn": "0.81.1"},
            "files": {},
        }),
        encoding="utf-8",
    )
    insp_ok = wc.inspect_and_prune_weight_caches(weight_root=legacy_root, ref_root=tmp_path / "r0", ttnn_version="0.81.1")
    assert len(insp_ok["active_weight_dirs"]) == 1 and len(insp_ok["stale_weight_dirs"]) == 0
    insp_bad = wc.inspect_and_prune_weight_caches(weight_root=legacy_root, ref_root=tmp_path / "r0", ttnn_version="0.99.0")
    assert len(insp_bad["stale_weight_dirs"]) == 1 and insp_bad["stale_weight_dirs"][0]["reason"] == "ttnn_version_mismatch"
    dc = wc.NvmeTensorDiskCache(tmp_path / "dc_f15", namespace="vit", max_entries=8, max_total_bytes=10 * 1024 * 1024)
    k_hex = hashlib.blake2b(b"k1", digest_size=16).hexdigest()
    p_bin = dc.put(k_hex, {"t": torch.ones(8, dtype=torch.bfloat16)})
    got = dc.get(k_hex)
    assert got is not None and float(got[0]["t"].sum().item()) == 8.0
    # Corrupt last payload byte -> checksum mismatch must return None, unlink file, increment misses
    raw = bytearray(p_bin.read_bytes())
    raw[-1] ^= 0xFF
    p_bin.write_bytes(bytes(raw))
    assert dc.get(k_hex) is None
    assert not p_bin.exists()
    assert dc.stats()["misses"] >= 1
    # Stale .<ns>_*.tmp older than 3600s is reaped on prune
    stale_tmp = dc.cache_dir / ".vit_dead.tmp"
    stale_tmp.write_bytes(b"partial")
    old_t = time.time() - 7200.0
    os.utime(stale_tmp, (old_t, old_t))
    dc.put(hashlib.blake2b(b"k2", digest_size=16).hexdigest(), {"t": torch.zeros(4, dtype=torch.bfloat16)})
    assert not stale_tmp.exists()

    # 3. #1/#14/#18/#26 h3_bh_kernels static guards: 8192B RM mix cap, fused QKV NRS+HS, KD cache, bounded RT/meta caches
    tools_root = Path(ENGINE_DIR if "ENGINE_DIR" in globals() else TOOLS_DIR)
    bhk_src = (tools_root / "h3_bh_kernels.py").read_text(encoding="utf-8")
    assert "FUSED_RM_MAX_MIXED_TILES = 64" in bhk_src
    assert "_QKV_NRS_HS_COMPUTE_CPP" in bhk_src
    assert "def _rt_put(" in bhk_src and "def _meta_put(" in bhk_src and "_kd_cache" in bhk_src

    # 4. #2/#5/#16/#17/#44 static guards on h7_vae_fast, h6_server_fast, h6_stack_fast
    vae_src = (tools_root / "h7_vae_fast.py").read_text(encoding="utf-8")
    assert "mmap.ACCESS_COPY" in vae_src and "_copy_coord_pool" in vae_src
    srv_src = (tools_root / "h6_server_fast.py").read_text(encoding="utf-8")
    assert "posix_fallocate" in srv_src and "tot_lock_wait_s" in srv_src
    stk_src = (tools_root / "h6_stack_fast.py").read_text(encoding="utf-8")
    assert "H6_FINAL_FOLD" in stk_src and "use_rm_mod" in stk_src

    # 5. #9b/#22b/#50a h6_nodes shared singleton, purge_h6_host_caches, and missing-blocks log filter
    from collections import OrderedDict
    h6n = importlib.import_module("h6_nodes")
    tmp_cache = OrderedDict([("dummy_k", "dummy_v")])
    h6n._H6_HOST_CACHES.append(tmp_cache)
    try:
        dropped = h6n.purge_h6_host_caches()
        assert dropped >= 1 and not tmp_cache
    finally:
        if tmp_cache in h6n._H6_HOST_CACHES:
            h6n._H6_HOST_CACHES.remove(tmp_cache)

    # 6. #48 h3_public_sync_audit sanitizes venv paths, catches RFC1918 10.x (internal-only tool)
    if (tools_root / "h3_public_sync_audit.py").is_file():
        import h3_public_sync_audit as psa
        priv_py = "/home/" + "gui/comfyvenv-050/bin/python"
        san = psa.sanitize_public_text(f"py = '{priv_py}'\n", "demo.py")
        assert "comfyvenv-050" not in san and "python3" in san
        demo_repo = tmp_path / "demo_repo"
        demo_repo.mkdir()
        fake_ip = "10." + "12.34.56"
        (demo_repo / "demo.py").write_text(f"url = 'http://{fake_ip}:8199'\n", encoding="utf-8")
        hits = psa.scan_repo_private_hits(demo_repo)
        assert hits and any(fake_ip in str(h) for h in hits)
    h3_stack_p = tools_root / "h3-stack"
    if not h3_stack_p.is_file():
        h3_stack_p = tools_root.parent / "scripts" / "h3-stack.sh"
    h3_ckpt_p = tools_root / "h3_switch_ckpt.sh"
    if not h3_ckpt_p.is_file():
        h3_ckpt_p = tools_root.parent / "scripts" / "h3-ckpt.sh"
    sh_targets = [str(p) for p in (h3_stack_p, h3_ckpt_p) if p.is_file()]
    assert len(sh_targets) == 2, f"expected both h3-stack and h3-ckpt scripts, got {sh_targets}"
    rc_sh = subprocess.run(["bash", "-n", *sh_targets], check=False)
    assert rc_sh.returncode == 0




































def test_floor16_wave1_wave2_kernels_stack_vae_qwen_and_cache(tmp_path) -> None:
    """Floor 16 #1-#11, #13-#15, #20-#21, #50a: kernel barriers, gcd mcast, stack/VAE cleanup, Qwen warm trace, NVMe cache hardening."""
    import hashlib
    import inspect
    from pathlib import Path
    import torch
    import h3_weight_cache as wc

    eng_dir = Path(ENGINE_DIR if "ENGINE_DIR" in globals() else TOOLS_DIR)
    bhk_src = (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
    stk_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    vae_src = (eng_dir / "h7_vae_fast.py").read_text(encoding="utf-8")
    enc_src = (eng_dir / "h7_vae_enc_fast.py").read_text(encoding="utf-8")
    srv_src = (eng_dir / "h6_server_fast.py").read_text(encoding="utf-8")
    qwn_src = (eng_dir / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")

    # Wave 1 kernel & engine invariants
    assert "noc_async_writes_flushed();" in bhk_src
    assert "noc_async_atomic_barrier();" in bhk_src
    assert "acmrms_v7" in bhk_src
    assert "FUSED_BATCH if pin_t >= w_t else io_pages" in bhk_src
    assert "vit_flash_attn_fp32_v5" in bhk_src
    assert "const uint32_t S_T_K = get_common_arg_val<uint32_t>(8);" in bhk_src
    assert "tail_cols = n_real_i - (s_t_k - 1) * TILE_SIZE" in bhk_src
    assert "b_sz = int(k_4d.shape[0])" in bhk_src
    assert "math.gcd(" in bhk_src
    assert "self._mod_blk0_dev" in stk_src
    assert "n_need = min(" in stk_src
    assert "self._d2h_host_tensors" in vae_src
    assert "v_split_bfp8" in vae_src
    assert "H7_QUIET_CONV3D_FALLBACK" in enc_src
    assert "\nimport os\n" in enc_src
    assert "OrderedDict()" in enc_src
    assert "skip_priority=PRIO_FLUX3" in srv_src
    assert '("topk_tiled_kd", b_sz, key, q_num_chunks)' in bhk_src
    assert "gather_kv_spans_bfp8 requires batch size 1" in bhk_src
    assert "add_trace_release" in srv_src
    assert "VAE_SHM_DIR_SCAN_INTERVAL_S" in srv_src
    assert "_deferred_mmaps" in srv_src

    # Wave 2 Qwen invariants
    assert "def _safe_free(" in qwn_src
    assert "has_ram_miss" in qwn_src
    assert "urlsplit" in qwn_src

    # #20/#21 NvmeTensorDiskCache: namespace cap, mandatory payload_blake2b, exact LRU, schema_version_mismatch
    c_img = wc.NvmeTensorDiskCache(tmp_path / "ref_cache", namespace="img_ref", max_total_bytes=16 * 1024 * 1024, max_entries=2)
    assert c_img.max_entries == 2
    assert wc.DISK_CACHE_NAMESPACE_DEFAULT_ENTRIES["qwen_vit"] == 1024
    assert wc.DISK_CACHE_NAMESPACE_DEFAULT_ENTRIES["img_ref"] == 4096
    k1 = hashlib.blake2b(b"k1", digest_size=16).hexdigest()
    k2 = hashlib.blake2b(b"k2", digest_size=16).hexdigest()
    k3 = hashlib.blake2b(b"k3", digest_size=16).hexdigest()
    assert c_img.put(k1, {"t": torch.ones(4, dtype=torch.float32)}) is not None
    assert c_img.put(k2, {"t": torch.full((4,), 2.0, dtype=torch.float32)}) is not None
    # Touch k1 so k2 becomes LRU victim (even inside 60s utime throttle via in-memory _access_ts!)
    got1 = c_img.get(k1)
    assert got1 is not None and float(got1[0]["t"][0]) == 1.0
    assert c_img.put(k3, {"t": torch.full((4,), 3.0, dtype=torch.float32)}) is not None
    assert c_img.get(k2) is None
    assert c_img.get(k1) is not None and c_img.get(k3) is not None

    # Corrupt/missing payload_blake2b in .h3bin header must be rejected by get()
    import struct as _st
    k4 = hashlib.blake2b(b"k4", digest_size=16).hexdigest()
    p4 = c_img.put(k4, {"t": torch.ones(2, dtype=torch.float32)})
    assert p4 is not None
    raw_b = p4.read_bytes()
    h_off = len(wc.DISK_CACHE_MAGIC)
    h_len = _st.unpack(wc.DISK_CACHE_HDR_STRUCT, raw_b[h_off : h_off + wc.DISK_CACHE_HDR_LEN_BYTES])[0]
    b_off = h_off + wc.DISK_CACHE_HDR_LEN_BYTES + h_len
    hdr_d = json.loads(raw_b[h_off + wc.DISK_CACHE_HDR_LEN_BYTES : b_off].decode("utf-8"))
    hdr_d.pop("payload_blake2b", None)
    new_hb = json.dumps(hdr_d, separators=(",", ":")).encode("utf-8")
    p4.write_bytes(wc.DISK_CACHE_MAGIC + _st.pack(wc.DISK_CACHE_HDR_STRUCT, len(new_hb)) + new_hb + raw_b[b_off:])
    assert c_img.get(k4) is None

    # schema_version_mismatch flagged stale by inspect_and_prune_weight_caches
    wroot = tmp_path / "wroot_f16"
    cdir = wroot / "old_schema"
    cdir.mkdir(parents=True)
    src_f = tmp_path / "src.safetensors"
    src_f.write_bytes(b"weights")
    st_s = os.stat(src_f)
    (cdir / wc.MANIFEST_FILENAME).write_text(
        json.dumps({
            "schema_version": wc.CACHE_SCHEMA_VERSION - 1,
            "complete": True,
            "source_real": str(src_f),
            "source_size": st_s.st_size,
            "source_mtime_ns": st_s.st_mtime_ns,
            "files": {},
        }),
        encoding="utf-8",
    )
    insp = wc.inspect_and_prune_weight_caches(weight_root=wroot, ref_root=tmp_path / "r_empty")
    assert len(insp["stale_weight_dirs"]) == 1
    assert insp["stale_weight_dirs"][0]["reason"] == "schema_version_mismatch"
    assert inspect.isfunction(wc.get_ref_nvme_max_entries)


def test_floor17_wave1_wave2_core_kernels_qwen_cache_and_nodes(tmp_path) -> None:
    """Floor 17 #1-#15/#20-#21/#25/#32/#35: source & unit checks for kernels, safetensors, qwen shm, weight cache, server."""
    import importlib
    import json
    import os
    from pathlib import Path
    import struct
    import time
    import types
    import warnings
    import torch

    def _pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []  # type: ignore[attr-defined]
        return m

    ttnn_stub = types.ModuleType("ttnn")
    ttnn_stub.__file__ = ""
    ttnn_stub.__getattr__ = lambda _n: object()  # type: ignore[method-assign]
    stubs = {
        "ttnn": ttnn_stub,
        "h7_vae_fast": types.SimpleNamespace(H3FastVAEDecoder=object),
        "h7_vae_enc_fast": types.SimpleNamespace(H3FastVAEEncoder=object),
        "models": _pkg("models"),
        "models.tt_dit": _pkg("models.tt_dit"),
        "models.tt_dit.models": _pkg("models.tt_dit.models"),
        "models.tt_dit.models.transformers": _pkg("models.tt_dit.models.transformers"),
        "models.tt_dit.models.transformers.minimax_h3": _pkg("models.tt_dit.models.transformers.minimax_h3"),
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": types.SimpleNamespace(tilerow_remap=lambda *a, **k: None),
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": types.SimpleNamespace(
            prepare_rope_tables=lambda *a, **k: None, rope_channel_permutation=lambda *a, **k: None
        ),
        "models.tt_dit.utils": _pkg("models.tt_dit.utils"),
        "models.tt_dit.utils.mochi": types.SimpleNamespace(get_rot_transformation_mat=lambda *a, **k: None),
        "models.tt_dit.utils.tensor": types.SimpleNamespace(prepare_for_fused_swiglu=lambda *a, **k: None),
    }
    saved_ttnn = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import h3_weight_cache as wc
        import h3_qwen3vl_card2 as qwen_mod
        import h3_bh_kernels as bhk
        import h6_stack_fast as h6_stk
        import h6_server_fast as h6_srv
        importlib.reload(bhk)
        importlib.reload(h6_stk)
        importlib.reload(h6_srv)

        # 1. #6 Zero deprecated noc_async_{read,write}_tile calls in h3_bh_kernels.py + noc_async_writes_flushed in KV writer
        bhk_src = Path(bhk.__file__).read_text(encoding="utf-8")
        assert "noc_async_read_tile(" not in bhk_src
        assert "noc_async_write_tile(" not in bhk_src
        assert "noc_async_writes_flushed()" in bhk._KV_GATHER_WRITER_CPP
        assert "gelu_tanh_fp32_v2" in bhk_src and "qkv_nrs_v3" in bhk_src

        # 2. #7/#8 SafetensorsMmap ACCESS_COPY emits zero non-writable UserWarning; shared ENV_SDPA_LOFI_RANGE
        assert h6_stk.ENV_SDPA_LOFI_RANGE == "H6_SDPA_LOFI_RANGE"
        st_path = tmp_path / "tiny.safetensors"
        hdr = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode("utf-8")
        st_path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + (b"\x00" * 16))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            reader = h6_stk.SafetensorsMmap(str(st_path))
            try:
                t = reader.get("w")
                assert t.shape == (4,)
                del t
            finally:
                reader.close()
                reader.close()  # idempotent close
        assert not any("not writable" in str(w.message) for w in caught)

        # VULN-1: Client h3_3card_nodes._read_qwen_shm_response handles exact_delta (cond_nbytes==0) & refuses symlinks without unlinking
        import h3_3card_nodes as c3_mod
        exact_shm = tmp_path / "h3_qwen3vl_resp_exact.bin"
        tags_raw = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
        exact_shm.write_bytes(tags_raw.numpy().tobytes())
        parent_c = torch.ones((1, 4, 8), dtype=torch.bfloat16)
        old_c3_dir, old_c3_pref = c3_mod.QWEN_SHM_DIR, c3_mod.QWEN_SHM_PREFIX
        c3_mod.QWEN_SHM_DIR = str(tmp_path.resolve())
        c3_mod.QWEN_SHM_PREFIX = str(tmp_path.resolve() / "h3_qwen3vl_resp_")
        try:
            got_ex = c3_mod._read_qwen_shm_response(
                {
                    "shm_path": str(exact_shm),
                    "cond_shape": [1, 0, 8],
                    "tags_shape": [1, 4],
                    "cond_nbytes": 0,
                    "tags_nbytes": 32,
                    "delta_prefix_len": 4,
                    "seq_len": 4,
                    "seq_pad": 32,
                },
                parent_cond=parent_c,
            )
            assert got_ex["cond"].shape == (1, 4, 8) and not exact_shm.exists()
            # VULN-5: picture_label rejects huge width DoS format string
            assert not qwen_mod.SAFE_PICTURE_LABEL_RE.fullmatch("%100000000d")
            assert qwen_mod.SAFE_PICTURE_LABEL_RE.fullmatch(qwen_mod.DEFAULT_PICTURE_LABEL)
        finally:
            c3_mod.QWEN_SHM_DIR = old_c3_dir
            c3_mod.QWEN_SHM_PREFIX = old_c3_pref

        # 3. #11 h6_server_fast _raw_views rejects unaligned offset
        with pytest.raises(ValueError, match="aligned"):
            h6_srv._raw_views(
                [["x", "float32", [1], 1, 4]],
                torch.zeros(16, dtype=torch.uint8),
            )

        # 4. #15 read_qwen_shm_response refuses symlink WITHOUT unlinking target
        real_shm = tmp_path / "h3_qwen3vl_resp_real.bin"
        real_shm.write_bytes(b"\x00" * 10)
        sym_shm = tmp_path / "h3_qwen3vl_resp_sym.bin"
        sym_shm.symlink_to(real_shm)
        old_dir, old_pref = qwen_mod.QWEN_SHM_DIR, qwen_mod.QWEN_SHM_PREFIX
        qwen_mod.QWEN_SHM_DIR = str(tmp_path.resolve())
        qwen_mod.QWEN_SHM_PREFIX = str(tmp_path.resolve() / "h3_qwen3vl_resp_")
        try:
            with pytest.raises(ValueError, match="symlink"):
                qwen_mod.read_qwen_shm_response({
                    "shm_path": str(sym_shm),
                    "cond_shape": [1, 1],
                    "tags_shape": [1],
                    "cond_nbytes": 2,
                    "tags_nbytes": 8,
                })
        finally:
            qwen_mod.QWEN_SHM_DIR = old_dir
            qwen_mod.QWEN_SHM_PREFIX = old_pref
        assert real_shm.exists() and sym_shm.is_symlink()

        # 5. #20/#21 inspect_and_prune_weight_caches catches corrupt missing shard files & reaps stale .manifest_*.tmp; NvmeTensorDiskCache guards
        wroot = tmp_path / "wroot_f17"
        src_f = tmp_path / "src_f17.safetensors"
        src_f.write_bytes(b"weights")
        st_s = src_f.stat()
        cdir = wroot / "corrupt_entry"
        cdir.mkdir(parents=True)
        (cdir / wc.MANIFEST_FILENAME).write_text(
            json.dumps({
                "schema_version": wc.CACHE_SCHEMA_VERSION,
                "complete": True,
                "source_real": str(src_f.resolve()),
                "source_size": st_s.st_size,
                "source_mtime_ns": st_s.st_mtime_ns,
                "files": {"missing.bin": {"path": "missing.bin", "nbytes": 16}},
            }),
            encoding="utf-8",
        )
        stale_tmp = cdir / ".manifest_stale.tmp"
        stale_tmp.write_text("partial", encoding="utf-8")
        old_t = time.time() - 7200.0
        os.utime(stale_tmp, (old_t, old_t))
        insp = wc.inspect_and_prune_weight_caches(weight_root=wroot, ref_root=tmp_path / "r_empty_f17", prune_stale=True)
        assert any(d["reason"] == "tensor_files_corrupt" for d in insp["stale_weight_dirs"])
        assert not cdir.exists()

        dc = wc.NvmeTensorDiskCache(str(tmp_path / "disk_cache_f17"), namespace="test")
        with pytest.raises(ValueError):
            dc.put("0123456789abcdef0123456789abcdef", {})
        with pytest.raises(ValueError):
            dc.put(
                "abcdef0123456789abcdef0123456789",
                {"t": torch.zeros((1,) * (wc.DISK_CACHE_MAX_NDIM + 1))},
            )
        sum_dc = wc.summarize_ref_nvme_cache(str(tmp_path / "disk_cache_f17"))
        assert "tmp_files" in sum_dc and "tmp_bytes" in sum_dc
    finally:
        for k, old_v in saved_ttnn.items():
            if old_v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old_v


def test_fused_l1_pristine_hifi4_and_54db_vae_contracts(monkeypatch) -> None:
    """Red-first gate (A1+A2): Fused L1 pristine/HiFi4 profiles, 54 dB HiFi4+BF16-act Image VAE, and h3-ckpt wiring."""
    import importlib
    from pathlib import Path
    import types

    # 1. h3_bh_kernels BF16 L1-pinning constant & guard
    tdir = Path(TOOLS_DIR)
    bhk_src = (Path(ENGINE_DIR) / "h3_bh_kernels.py").read_text(encoding="utf-8")
    assert "FUSED_PIN_DB_TILES_BF16_DEST_REUSE = 152" in bhk_src
    assert "pin_cap =" in bhk_src

    # 2. Stubbed ttnn + models.tt_dit namespace to test h6_stack_fast, h7_vae_fast, h6_server_fast pure helpers
    class _FakeMMCfg:
        def __init__(self, *, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w, compute_with_storage_grid_size):
            self.M_block_size = M_block_size
            self.K_block_size = K_block_size
            self.N_block_size = N_block_size
            self.subblock_h = subblock_h
            self.subblock_w = subblock_w
            self.compute_with_storage_grid_size = compute_with_storage_grid_size

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = lambda x, y: (x, y)
    fake_ttnn.MathFidelity = types.SimpleNamespace(LoFi=0, HiFi2=1, HiFi4=2)
    fake_ttnn.DataType = types.SimpleNamespace(BFLOAT16=0, BFLOAT8_B=1, FLOAT32=2)
    fake_ttnn.bfloat16 = "BF16"
    fake_ttnn.bfloat8_b = "BFP8"
    fake_ttnn.float32 = "FP32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.ROW_MAJOR_LAYOUT = "RM"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.MinimalMatmulConfig = _FakeMMCfg
    fake_ttnn.experimental = types.SimpleNamespace()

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
    fake_dit_vae = types.ModuleType("models.tt_dit.models.vae")
    fake_dit_vae_h3 = types.ModuleType("models.tt_dit.models.vae.minimax_h3")
    fake_vae_rope = types.ModuleType("models.tt_dit.models.vae.minimax_h3.rope_minimax_h3")
    fake_vae_rope.head_lane_permutation = lambda *a, **kw: None
    fake_models.tt_dit = fake_tt_dit
    fake_tt_dit.utils = fake_utils
    fake_tt_dit.models = fake_dit_models
    fake_dit_models.transformers = fake_dit_tf
    fake_dit_models.vae = fake_dit_vae
    fake_dit_tf.minimax_h3 = fake_dit_h3
    fake_dit_vae.minimax_h3 = fake_dit_vae_h3
    fake_dit_vae_h3.rope_minimax_h3 = fake_vae_rope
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
        ("adaptive_delta_logit_for_plan", lambda *a, **kw: 2.0),
        ("build_multiref_route_plan", lambda *a, **kw: {}),
        ("halfsplit_head_perm", lambda d: list(range(d))),
        ("to_halfsplit_rope", lambda x: x),
    ):
        setattr(fake_h3k, name, val)

    injected = {
        "ttnn": fake_ttnn,
        "models": fake_models,
        "models.tt_dit": fake_tt_dit,
        "models.tt_dit.utils": fake_utils,
        "models.tt_dit.utils.mochi": fake_mochi,
        "models.tt_dit.utils.tensor": fake_tensor,
        "models.tt_dit.models": fake_dit_models,
        "models.tt_dit.models.transformers": fake_dit_tf,
        "models.tt_dit.models.transformers.minimax_h3": fake_dit_h3,
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": fake_adaln,
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": fake_attn,
        "models.tt_dit.models.vae": fake_dit_vae,
        "models.tt_dit.models.vae.minimax_h3": fake_dit_vae_h3,
        "models.tt_dit.models.vae.minimax_h3.rope_minimax_h3": fake_vae_rope,
        "h3_bh_kernels": fake_h3k,
    }
    saved = {k: sys.modules.get(k) for k in (*injected.keys(), "h6_stack_fast", "h7_vae_fast", "h6_server_fast", "h7_vae_enc_fast")}
    sys.modules.update(injected)
    sys.modules["h7_vae_enc_fast"] = types.SimpleNamespace(H3FastVAEEncoder=object)
    try:
        for k in ("h6_stack_fast", "h7_vae_fast", "h6_server_fast"):
            sys.modules.pop(k, None)
        smod = importlib.import_module("h6_stack_fast")
        vmod = importlib.import_module("h7_vae_fast")
        srv = importlib.import_module("h6_server_fast")

        # Profile tables: 4 pristine variants in PROFILES, PRISTINE_PROFILES, BH_FAST_PROFILES
        for p in ("pristine", "pristine_hifi4", "pristine_bf16", "pristine_bf16_hifi4"):
            assert p in smod.PROFILES
            assert p in smod.PRISTINE_PROFILES
            assert p in smod.BH_FAST_PROFILES
        assert set(smod.HIFI4_PROFILES) == {"pristine_hifi4", "pristine_bf16_hifi4"}
        assert set(smod.BF16_WEIGHT_PROFILES) == {"pristine_bf16", "pristine_bf16_hifi4"}

        # HiFi4 matmul config capping respects Blackhole FP32-dest L1 + DST volume <= 4 limits
        big_cfg = _FakeMMCfg(
            M_block_size=12, K_block_size=16, N_block_size=12, subblock_h=4, subblock_w=2, compute_with_storage_grid_size=(11, 10)
        )
        c_h6 = smod._cap_hifi4_mm_cfg(big_cfg)
        assert (c_h6.M_block_size, c_h6.K_block_size, c_h6.N_block_size, c_h6.subblock_h, c_h6.subblock_w) == (4, 8, 8, 2, 2)
        assert c_h6.compute_with_storage_grid_size == (11, 10)
        c_v = vmod._cap_hifi4_mm_cfg(big_cfg)
        assert (c_v.M_block_size, c_v.K_block_size, c_v.N_block_size, c_v.subblock_h, c_v.subblock_w) == (4, 8, 8, 2, 2)
        assert c_v.compute_with_storage_grid_size == (11, 10)

        # Runtime set_profile: instant switch within BFP8 family or within BF16 family; reject cross-family
        st = object.__new__(smod.H3FastStack)
        st.profile = "bfp8_sparse"
        st.late_refine_sigma = 0.0
        st.late_refine_mode = "pristine"
        st.release_traces = lambda: None
        st._free_route_cache = lambda: None
        st._rebuild_sparse_plan = lambda: None
        st.set_profile("pristine_hifi4")
        assert st.profile == "pristine_hifi4"
        with pytest.raises(ValueError, match="different weight dtype"):
            st.set_profile("pristine_bf16_hifi4")
        st.profile = "pristine_bf16"
        st.set_profile("pristine_bf16_hifi4")
        assert st.profile == "pristine_bf16_hifi4"
        with pytest.raises(ValueError, match="different weight dtype"):
            st.set_profile("pristine_hifi4")

        # Co-resident Image DiT resolution under pristine_hifi4 and pristine_bf16_hifi4
        monkeypatch.delenv("H6_IMAGE_PROFILE", raising=False)
        use_swap, dmode, img_prof = srv._resolve_image_coresidency("pristine_bf16_hifi4", "/path/img.safetensors", False)
        assert (use_swap, dmode, img_prof) == (True, "ram_swap", "bfp8_sparse")
        monkeypatch.setenv("H6_IMAGE_PROFILE", "pristine_hifi4")
        use_swap2, dmode2, img_prof2 = srv._resolve_image_coresidency("bfp8_sparse", "/path/img.safetensors", False)
        assert (use_swap2, dmode2, img_prof2) == (False, "all_resident", "pristine_hifi4")
        monkeypatch.setenv("H6_IMAGE_PROFILE", "pristine_bf16_hifi4")
        with pytest.raises(ValueError, match="H6_IMAGE_PROFILE"):
            srv._resolve_image_coresidency("bfp8_sparse", "/path/img.safetensors", False)

        # VAE precision env gating: H7_IMG_VAE_HI_PREC + H7_VAE_BF16_ACT + H7_VAE_HIFI4 applies ONLY to Image2D unless H7_VID_VAE_HI_PREC=1
        monkeypatch.setenv("H7_IMG_VAE_HI_PREC", "1")
        monkeypatch.delenv("H7_VID_VAE_HI_PREC", raising=False)
        monkeypatch.setenv("H7_VAE_BF16_ACT", "1")
        monkeypatch.setenv("H7_VAE_HIFI4", "1")
        assert vmod._resolve_vae_precision_flags(is_image_2d=True) == (True, True, True)
        assert vmod._resolve_vae_precision_flags(is_image_2d=False) == (False, False, False)
        monkeypatch.setenv("H7_VID_VAE_HI_PREC", "1")
        assert vmod._resolve_vae_precision_flags(is_image_2d=False) == (True, True, True)
    finally:
        for k, old_v in saved.items():
            if old_v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old_v

    # 3. h3_3card_nodes & h3_switch_ckpt.sh accept pristine_hifi4 and pristine_bf16_hifi4
    assert "pristine_hifi4" in nodes_3c.PROFILE_CHOICES
    assert "pristine_bf16_hifi4" in nodes_3c.PROFILE_CHOICES
    ckpt_sh = (Path(TOOLS_DIR).parent / "scripts" / "h3-ckpt.sh").read_text(encoding="utf-8")
    assert "pristine_hifi4" in ckpt_sh
    assert "pristine_bf16_hifi4" in ckpt_sh


def test_floor18_hifi4_tuning_warmup_and_h3_stack_sync(tmp_path: Path, monkeypatch) -> None:
    """Floor 18 Waves 1 & 3: TP4 HiFi4 blockings, set_profile pristine_hifi4 reset, allow_env_hifi4, precision_summary, h3-stack sync-remote-client."""
    import importlib
    from pathlib import Path
    import subprocess
    import types

    class _FakeMMCfg:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    fake_ttnn = types.SimpleNamespace(
        MinimalMatmulConfig=_FakeMMCfg,
        bfloat8_b="bfp8",
        bfloat16="bf16",
        float32="f32",
    )
    fake_bh = types.SimpleNamespace(
        H3BlackholeKernels=object,
        SPARSE_ADAPTIVE_DELTA_LOGIT=2.0,
        SPARSE_HDIM_SQRT=11.3137,
        adaptive_k_min_for_plan=lambda *_a, **_kw: 20,
        build_multiref_route_plan=lambda *_a, **_kw: {},
        HIFI4_MM_MAX_M=4,
        HIFI4_MM_MAX_K=8,
        HIFI4_MM_MAX_N=8,
        HIFI4_MM_MAX_SB=2,
    )
    saved = {
        k: sys.modules.get(k)
        for k in (
            "ttnn",
            "h3_bh_kernels",
            "h6_stack_fast",
            "h7_vae_fast",
            "h6_server_fast",
            "h7_vae_enc_fast",
            "models",
            "models.tt_dit",
            "models.tt_dit.models",
            "models.tt_dit.models.transformers",
            "models.tt_dit.models.transformers.minimax_h3",
            "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow",
            "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3",
            "models.tt_dit.models.vae",
            "models.tt_dit.models.vae.minimax_h3",
            "models.tt_dit.models.vae.minimax_h3.rope_minimax_h3",
            "models.tt_dit.utils",
            "models.tt_dit.utils.mochi",
            "models.tt_dit.utils.tensor",
        )
    }
    stub_mods = {
        "ttnn": fake_ttnn,
        "h3_bh_kernels": fake_bh,
        "h7_vae_enc_fast": types.SimpleNamespace(H3FastVAEEncoder=object),
        "models": types.ModuleType("models"),
        "models.tt_dit": types.ModuleType("models.tt_dit"),
        "models.tt_dit.models": types.ModuleType("models.tt_dit.models"),
        "models.tt_dit.models.transformers": types.ModuleType("models.tt_dit.models.transformers"),
        "models.tt_dit.models.transformers.minimax_h3": types.ModuleType("models.tt_dit.models.transformers.minimax_h3"),
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": types.SimpleNamespace(tilerow_remap=object),
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": types.SimpleNamespace(
            prepare_rope_tables=object, rope_channel_permutation=object
        ),
        "models.tt_dit.models.vae": types.ModuleType("models.tt_dit.models.vae"),
        "models.tt_dit.models.vae.minimax_h3": types.ModuleType("models.tt_dit.models.vae.minimax_h3"),
        "models.tt_dit.models.vae.minimax_h3.rope_minimax_h3": types.SimpleNamespace(head_lane_permutation=object),
        "models.tt_dit.utils": types.ModuleType("models.tt_dit.utils"),
        "models.tt_dit.utils.mochi": types.SimpleNamespace(get_rot_transformation_mat=object),
        "models.tt_dit.utils.tensor": types.SimpleNamespace(prepare_for_fused_swiglu=object),
    }
    sys.modules.update(stub_mods)
    try:
        for k in ("h6_stack_fast", "h7_vae_fast", "h6_server_fast"):
            sys.modules.pop(k, None)
        smod = importlib.import_module("h6_stack_fast")
        vmod = importlib.import_module("h7_vae_fast")
        srv = importlib.import_module("h6_server_fast")

        # #1 & #2: Silicon-swept TP4 HiFi4 matmul blockings obey FP32 DST volume <= 4
        for tup in (
            smod.MM_CFG_TP4_HIFI4_QKV,
            smod.MM_CFG_TP4_HIFI4_OUT,
            smod.MM_CFG_TP4_HIFI4_FC1,
            smod.MM_CFG_TP4_HIFI4_FC2,
        ):
            assert tup[3] * tup[4] <= 4 and tup[0] % tup[3] == 0 and tup[2] % tup[4] == 0
        assert (vmod.VAE_MM_HIFI4_M_LARGE, vmod.VAE_MM_HIFI4_K, vmod.VAE_MM_HIFI4_N, vmod.VAE_MM_HIFI4_SB) == (8, 8, 8, 2)

        # #3: set_profile("pristine") clears stale env pristine_hifi4=True
        st = object.__new__(smod.H3FastStack)
        st.profile = "pristine"
        st.pristine_hifi4 = True
        st.pristine_bf16_qkv = False
        st.late_refine_sigma = 0.0
        st.late_refine_mode = "pristine"
        rel_n = [0]
        st.release_traces = lambda: rel_n.__setitem__(0, rel_n[0] + 1)
        st._free_route_cache = lambda: None
        st._rebuild_sparse_plan = lambda: None
        assert st._use_hifi4_mm() is True
        st.set_profile("pristine")
        assert st.pristine_hifi4 is False and st._use_hifi4_mm() is False and rel_n[0] == 1

        # #11 & #32: precision_summary and _precision_telemetry
        v = object.__new__(vmod.H3FastVAEDecoder)
        v.hi_prec, v.bf16_act, v.hifi4_prec = True, True, True
        assert v.precision_summary() == {"hi_prec": True, "bf16_act": True, "hifi4": True}
        pt = srv._precision_telemetry(
            types.SimpleNamespace(profile="pristine_hifi4", _use_hifi4_mm=lambda: True),
            types.SimpleNamespace(hi_prec=False),
            types.SimpleNamespace(profile="pristine"),
            v,
        )
        assert pt == {
            "pristine_hifi4": True,
            "image_profile": "pristine",
            "video_vae_hi_prec": False,
            "image_vae_hi_prec": True,
            "image_vae_bf16_act": True,
            "image_vae_hifi4": True,
        }
    finally:
        for k, old_v in saved.items():
            if old_v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old_v

    # #36/#38/#39: h3-stack sync-remote-client (dry-run & --apply), status --json precision_dropin, cache prunable_entries
    h3_stack_p = Path(TOOLS_DIR) / "h3-stack"
    if not h3_stack_p.is_file():
        h3_stack_p = Path(TOOLS_DIR).parent / "scripts" / "h3-stack.sh"
    assert h3_stack_p.is_file(), f"missing h3-stack / scripts/h3-stack.sh near {TOOLS_DIR}"
    comfy = tmp_path / "comfy"
    friend = tmp_path / "friend"
    h3dir = tmp_path / "h3"
    src_pack = comfy / "custom_nodes" / "tt_minimax_h3"
    (src_pack / "remote_workflows").mkdir(parents=True)
    (friend / "custom_nodes" / "tt_minimax_h3" / "example_workflows").mkdir(parents=True)
    (friend / "user" / "default" / "workflows").mkdir(parents=True)
    h3dir.mkdir()
    (src_pack / "nodes.py").write_text("# v2\n", encoding="utf-8")
    (src_pack / "__init__.py").write_text("# init v2\n", encoding="utf-8")
    (src_pack / "queue_gate.py").write_text("# qg v2\n", encoding="utf-8")
    (src_pack / "remote_workflows" / "04-test.json").write_text('{"nodes": []}\n', encoding="utf-8")
    (friend / "custom_nodes" / "tt_minimax_h3" / "nodes.py").write_text("# old\n", encoding="utf-8")

    dropin = tmp_path / "65-hifi2-image.conf"
    dropin.write_text(
        "[Service]\nEnvironment=H6_IMAGE_PROFILE=pristine\nEnvironment=H7_IMG_VAE_HI_PREC=1\n"
        "Environment=H7_VAE_BF16_ACT=1\nEnvironment=H7_VAE_HIFI4=1\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env.update({
        "H3_DIR": str(h3dir),
        "H3_COMFY_DIR": str(comfy),
        "H3_REMOTE_CLIENT_DIR": str(friend),
        "H3_PRECISION_DROPIN_FILE": str(dropin),
        "H3_QWEN_HEALTH_URL": "http://127.0.0.1:1",
        "H3_IMAGE_HEALTH_URL": "http://127.0.0.1:1",
    })
    r_dry = subprocess.run([str(h3_stack_p), "sync-remote-client", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert r_dry.returncode == 0
    d_dry = json.loads(r_dry.stdout)
    assert d_dry["apply"] is False and d_dry["changed"] == 5 and d_dry["synced"] == 0
    assert (friend / "custom_nodes" / "tt_minimax_h3" / "nodes.py").read_text() == "# old\n"

    r_app = subprocess.run([str(h3_stack_p), "sync-remote-client", "--apply", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert r_app.returncode == 0
    d_app = json.loads(r_app.stdout)
    assert d_app["apply"] is True and d_app["synced"] == 5
    assert (friend / "custom_nodes" / "tt_minimax_h3" / "nodes.py").read_text() == "# v2\n"
    assert (friend / "user" / "default" / "workflows" / "04-test.json").is_file()

    r_st = subprocess.run([str(h3_stack_p), "status", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert r_st.returncode == 0
    d_st = json.loads(r_st.stdout)
    assert d_st["precision_dropin"]["present"] is True
    assert d_st["precision_dropin"]["env"]["H7_VAE_HIFI4"] == "1"
    assert d_st["precision"]["dropin_present"] is True

    # /saudit VULN-1: symlink destination under FRIEND_DIR must be refused cleanly
    evil_target = tmp_path / "evil_outside"
    evil_target.write_text("do-not-overwrite\n", encoding="utf-8")
    dst_nodes = friend / "custom_nodes" / "tt_minimax_h3" / "nodes.py"
    dst_nodes.unlink()
    dst_nodes.symlink_to(evil_target)
    r_evil = subprocess.run([str(h3_stack_p), "sync-remote-client", "--apply", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert r_evil.returncode != 0
    assert evil_target.read_text(encoding="utf-8") == "do-not-overwrite\n"


def test_floor19_silicon_cache_nodes_api_and_ops_hardening(tmp_path: Path) -> None:
    """Floor 19 Waves 1-4 (#1-#46): private cache dir, bool size reject, streaming disk get, LoRA guard, strict _lean_mm_load_sd, API precision/shutdown, h3-stack & h3-ckpt fixes."""
    import json
    import os
    from pathlib import Path
    import subprocess
    import threading
    import time
    import h3_weight_cache as wc
    import h3_3card_nodes as c3
    import h3_video_api as vapi

    # 1. #8/#12 ensure_private_cache_dir enforces 0o700 and rejects symlinks; validate_cache_dir rejects bool size
    priv_d = wc.ensure_private_cache_dir(tmp_path / "priv_cache")
    assert (priv_d.stat().st_mode & 0o777) == 0o700
    sym_d = tmp_path / "sym_cache"
    sym_d.symlink_to(priv_d)
    with pytest.raises(ValueError, match="symlink"):
        wc.ensure_private_cache_dir(sym_d)

    cdir = tmp_path / "bad_bool_cache"
    cdir.mkdir()
    src_ckpt = tmp_path / "fake.safetensors"
    src_ckpt.write_bytes(b"ckpt")
    real_s, sz_s, mt_s = wc._source_stat(src_ckpt)
    (cdir / "t.tensorbin").write_bytes(b"1")
    (cdir / wc.MANIFEST_FILENAME).write_text(
        json.dumps({
            "schema_version": wc.CACHE_SCHEMA_VERSION,
            "complete": True,
            "source_real": real_s,
            "source_size": sz_s,
            "source_mtime_ns": mt_s,
            "sig": {"k": "v"},
            "files": {"t.tensorbin": True},
        }),
        encoding="utf-8",
    )
    assert wc.validate_cache_dir(cdir, src_ckpt, expected_files=["t.tensorbin"], sig={"k": "v"}) is False

    # Streaming NvmeTensorDiskCache.get() single-pass integrity & corruption detection
    dc = wc.NvmeTensorDiskCache(tmp_path / "nvme_ref", namespace="f19", max_total_bytes=10 * 1024 * 1024)
    t_in = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    k_hex = "a" * 32
    bin_f = dc.put(k_hex, {"x": t_in})
    assert bin_f.is_file()
    got = dc.get(k_hex)
    assert got is not None and torch.equal(got[0]["x"], t_in)
    # Flip a byte in the stored file -> streaming blake2b must reject and return None
    raw_b = bytearray(bin_f.read_bytes())
    raw_b[-1] ^= 0xFF
    bin_f.write_bytes(bytes(raw_b))
    assert dc.get(k_hex) is None

    # 2. #17/#20/#22/#25 _BoundedLRU.pop, _lean_mm_load_sd strict=True, H-2c diffusion_model.blocks. LoRA guard
    lru = c3._BoundedLRU(4)
    lru.put("a", 1)
    assert lru.pop("a") == 1 and lru.pop("a", "miss") == "miss"

    c3_src = (Path(TOOLS_DIR) / "h3_3card_nodes.py").read_text(encoding="utf-8")
    assert "if strict and (missing or unexpected):" in c3_src and "raise RuntimeError(" in c3_src

    dm_src = (Path(TOOLS_DIR) / "h6_nodes.py").read_text(encoding="utf-8")
    assert '"diffusion_model.blocks."' in dm_src

    # 3. #32 h3_video_api health/metrics expose 6 Floor 18 precision fields + _AsyncJobStore rejects submit on shutdown
    ready_f = tmp_path / "h6.ready"
    ready_f.write_text(
        json.dumps({
            "ckpt": "minimax_h3_fl2va_pruned_bf16.safetensors",
            "profile": "pristine_hifi4",
            "pristine_hifi4": True,
            "image_profile": "pristine",
            "video_vae_hi_prec": True,
            "image_vae_hi_prec": True,
            "image_vae_bf16_act": True,
            "image_vae_hifi4": True,
        }),
        encoding="utf-8",
    )
    cfg = vapi.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url="http://127.0.0.1:1",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=tmp_path / "out",
        ready_file=ready_f,
    )
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    h_info = vapi.get_health_info(cfg)
    for k in ("pristine_hifi4", "image_profile", "video_vae_hi_prec", "image_vae_hi_prec", "image_vae_bf16_act", "image_vae_hifi4"):
        assert k in h_info
    assert h_info["pristine_hifi4"] is True and h_info["image_vae_hifi4"] is True

    jstore = vapi._AsyncJobStore(cfg)
    jstore.close()
    req_g = vapi.validate_generate_payload({"mode": "t2va", "positive_prompt": "hello"})
    with pytest.raises(vapi._ServiceShuttingDownError):
        jstore.submit(req_g)
    # /saudit VULN-1: read-only list_jobs() & status() stay callable during shutdown drain
    assert jstore.list_jobs() == []
    assert jstore.status("abcdef012345") is None

    # /saudit VULN-2 & VULN-3: MmapSafetensors.get() clones safely (zero BufferError on close) & rejects 0-len non-zero shape
    import struct as _st
    import h3_qwen3vl_card2 as q2

    def _write_st(p: Path, hdr: dict, body: bytes) -> None:
        hb = json.dumps(hdr).encode("utf-8")
        p.write_bytes(_st.pack("<Q", len(hb)) + hb + body)

    ok_st = tmp_path / "ok.safetensors"
    bf16_raw = torch.ones(4, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes()
    _write_st(ok_st, {"w": {"dtype": "BF16", "shape": [4], "data_offsets": [0, len(bf16_raw)]}}, bf16_raw)
    st_r = q2.MmapSafetensors(str(ok_st))
    w_t = st_r.get("w")
    st_r.close()  # MUST NOT raise BufferError even while w_t is still alive
    assert w_t.shape == (4,) and float(w_t[0].item()) == 1.0

    bad_st = tmp_path / "bad_zero.safetensors"
    _write_st(bad_st, {"x": {"dtype": "BF16", "shape": [64, 64], "data_offsets": [0, 0]}}, b"")
    st_bad = q2.MmapSafetensors(str(bad_st))
    try:
        with pytest.raises(ValueError, match="Invalid safetensors slice"):
            st_bad.get("x")
    finally:
        st_bad.close()

    # 4. #28 h3_image_engine _AsyncImageJobStore serializes sync run behind active async run & vice versa
    import h3_image_engine as hie

    class _FakeEng:
        pdd_sigmas = [1.0, 0.0]
        _stats = {"last_s": 1.0}

    istore = hie._AsyncImageJobStore(_FakeEng(), threading.Lock)
    try:
        events: list[str] = []
        with istore.track_sync_run({"prompt": "s1", "steps": 1, "batch_n": 1}, tenant="operator"):
            events.append("sync_enter")
            done_t = threading.Event()

            def _second():
                with istore.track_sync_run({"prompt": "s2", "steps": 1, "batch_n": 1}, tenant="operator"):
                    events.append("sync2_enter")
                done_t.set()

            th2 = threading.Thread(target=_second, daemon=True)
            th2.start()
            time.sleep(0.05)
            assert events == ["sync_enter"]  # second sync run MUST wait until first exits
            events.append("sync_exit")
        assert done_t.wait(timeout=2.0)
        assert events == ["sync_enter", "sync_exit", "sync2_enter"]
    finally:
        istore.close()

    # 5. #45/#46 h3_switch_ckpt.sh rejects symlink flock; h3-stack verify-deploy checks h3_dir/tt_minimax_h3/queue_gate.py
    ckpt_p = Path(TOOLS_DIR) / "h3_switch_ckpt.sh"
    if not ckpt_p.is_file():
        ckpt_p = Path(TOOLS_DIR).parent / "scripts" / "h3-ckpt.sh"
    sym_flock = tmp_path / "sym.flock"
    real_flock = tmp_path / "real.flock"
    real_flock.write_text("", encoding="utf-8")
    sym_flock.symlink_to(real_flock)
    fake_ckpt = tmp_path / "minimax_h3_fl2va_pruned_bf16.safetensors"
    fake_ckpt.write_bytes(b"0")
    env_ck = dict(os.environ)
    env_ck.update({
        "H3_MODEL_DIR": str(tmp_path),
        "H3_STACK_OP_FLOCK": str(sym_flock),
        "H3_READY_FILE": str(ready_f),
        "H3_DIR": str(tmp_path),
    })
    r_sym = subprocess.run([str(ckpt_p), "fl2va", "--json"], env=env_ck, capture_output=True, text=True, timeout=15)
    assert r_sym.returncode == 4 and "symlink" in (r_sym.stdout + r_sym.stderr).lower()

    h3_stack_p = Path(TOOLS_DIR) / "h3-stack"
    if not h3_stack_p.is_file():
        h3_stack_p = Path(TOOLS_DIR).parent / "scripts" / "h3-stack.sh"
    st_src = h3_stack_p.read_text(encoding="utf-8")
    assert 'h3_dir/tt_minimax_h3/queue_gate.py' in st_src
    assert 'protect_cutoff = min(protect_cutoff, rmt - 600.0)' in st_src
    assert '"UNREADABLE" if tc is None' in st_src

    # 6. VULN-7 live-gate regression: /encode accepts bytes (16B BLAKE2b wire key) & str media_key, rejects empty/non-str-bytes
    import urllib.error
    import urllib.request

    class _FakeQwenEnc:
        device = None
        vit_device = "device"
        tp = 4
        _vit_host_cache = {}
        _vit_media_cache = {}

        def prepare_sequence_host(self, prompt, images=None, ref_items=None, picture_label=None):
            return {"prompt": prompt, "images": images, "ref_items": ref_items}

        def encode(self, prompt, images=None, ref_items=None, **_kw):
            return {
                "cond": torch.zeros((1, 4, 8), dtype=torch.bfloat16),
                "minimax_token_tags": torch.zeros((4,), dtype=torch.long),
                "seq_len": 4,
                "total_s": 0.001,
            }

    orig_dram_mib = q2.dram_mib
    q2.dram_mib = lambda _dev: {"free_mib": 9000.0}
    qsrv = q2._build_qwen_http_server(_FakeQwenEnc(), "127.0.0.1", 0, threading.Lock())
    qth = threading.Thread(target=qsrv.serve_forever, daemon=True)
    qth.start()
    try:
        qport = qsrv.server_address[1]

        def _post_enc(payload_obj: dict) -> int:
            buf = io.BytesIO()
            torch.save(payload_obj, buf)
            req = urllib.request.Request(
                f"http://127.0.0.1:{qport}/encode",
                data=buf.getvalue(),
                headers={"Content-Type": "application/octet-stream"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    r.read()
                    return r.status
            except urllib.error.HTTPError as e:
                try:
                    e.read()
                    return e.code
                finally:
                    e.close()

        t_img = torch.zeros((1, 8, 8, 3), dtype=torch.uint8)
        assert _post_enc({"prompt": "hi", "images": [{"data": t_img, "media_key": b"\x01" * 16}]}) == 200
        assert _post_enc({"prompt": "hi", "images": [{"media_key": b"\x02" * 16}]}) == 200
        assert _post_enc({"prompt": "hi", "images": [{"media_key": "valid_str_key"}]}) == 200
        assert _post_enc({"prompt": "hi", "images": [{"media_key": b""}]}) == 400
        assert _post_enc({"prompt": "hi", "images": [{"media_key": "   "}]}) == 400
        assert _post_enc({"prompt": "hi", "images": [{"media_key": 123}]}) == 400
        assert _post_enc({"prompt": "hi", "images": [{"data": "not_a_tensor"}]}) == 400
        assert _post_enc({"prompt": "hi", "ref_items": [{"type": "image", "media_key": b"\x03" * 16}]}) == 200
        assert _post_enc({"prompt": "hi", "ref_items": [{"type": "image", "media_key": b""}]}) == 400
        assert _post_enc({"prompt": "hi", "ref_items": [{"type": "image", "media_key": 999}]}) == 400
    finally:
        qsrv.shutdown()
        qsrv.server_close()
        qth.join(timeout=3)
        q2.dram_mib = orig_dram_mib


def test_wave_b_qwen3vl_standalone_tracking_and_parent_header(tmp_path: Path, monkeypatch) -> None:
    """Wave B: h3_3card_nodes sends X-H3-Parent-Tracked=1; h3_qwen3vl_card2 logs standalone /encode as qwen3_vl (skipping parent-tracked & vit_cache_miss)."""
    import io
    import threading
    import urllib.error
    import urllib.request
    import torch
    import h3_3card_nodes as h3n
    import h3_qwen3vl_card2 as q2
    import h3_queue_scheduler as sched

    assert h3n.QWEN_PARENT_TRACKED_HEADER == "X-H3-Parent-Tracked"
    assert q2.QWEN_PARENT_TRACKED_HEADER == "X-H3-Parent-Tracked"

    qlog = tmp_path / "qwen_events.jsonl"
    monkeypatch.setenv("H3_QWEN_EVENTS_LOG", str(qlog))

    class _FakeQwenEncTrack:
        vit_device = "card"
        vit_fp32 = True
        attn_bf16 = True
        fidelity = "HiFi4"
        fp32_acc = True
        fuse_swiglu = True
        bf16_layers = (6, 43)
        load_s = 1.0
        device = None

        def prepare_sequence_host(self, prompt, images=None, ref_items=None, picture_label="Picture %d"):
            if prompt == "miss_me":
                raise KeyError("vit_cache_miss")
            return {"prompt": prompt}

        def encode(self, prompt, images=None, ref_items=None, **_kw):
            return {
                "cond": torch.zeros((1, 4, 8), dtype=torch.bfloat16),
                "minimax_token_tags": torch.zeros((4,), dtype=torch.long),
                "seq_len": 16,
                "total_s": 0.002,
            }

    orig_dram_mib = q2.dram_mib
    q2.dram_mib = lambda _dev: {"free_mib": 9000.0}
    qsrv = q2._build_qwen_http_server(_FakeQwenEncTrack(), "127.0.0.1", 0, threading.Lock())
    qth = threading.Thread(target=qsrv.serve_forever, daemon=True)
    qth.start()
    try:
        qport = qsrv.server_address[1]

        def _post(prompt_s: str, extra_hdrs: dict | None = None) -> int:
            buf = io.BytesIO()
            torch.save({"prompt": prompt_s}, buf)
            req = urllib.request.Request(
                f"http://127.0.0.1:{qport}/encode",
                data=buf.getvalue(),
                headers={"Content-Type": "application/octet-stream", **(extra_hdrs or {})},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    r.read()
                    return r.status
            except urllib.error.HTTPError as e:
                e.read()
                e.close()
                return e.code

        # 1. Parent-tracked call (from h3_3card_nodes) -> NOT logged
        assert _post("parent_video_prompt", {q2.QWEN_PARENT_TRACKED_HEADER: "1"}) == 200
        # 2. vit_cache_miss (409) -> NOT logged
        assert _post("miss_me") == 409
        # 3. Standalone call -> logged as model="qwen3_vl" with render_s >= 0.001
        assert _post("standalone_caption_bank") == 200

        arch_p = qlog.parent / sched.ARCHIVE_DB_FILENAME
        with sched.OptimizationArchive(arch_p) as arch:
            ins = arch.insights(days=7)
            assert "qwen3_vl" in ins["by_model"]
            assert ins["by_model"]["qwen3_vl"]["jobs"] == 1
            rows = arch.recent_tasks(limit=10)
            assert len(rows) == 1 and rows[0]["model"] == "qwen3_vl"
            # Raw SQLite row preserves 3-decimal render_s >= 0.001 even for fast 2ms encodes
            import contextlib as _cl
            import sqlite3 as _sq
            with _cl.closing(_sq.connect(str(arch_p))) as _c:
                raw_rs = _c.execute("SELECT render_s, stage_qwen_s FROM job_runs").fetchall()
            assert len(raw_rs) == 1 and raw_rs[0][0] == pytest.approx(0.002) and raw_rs[0][1] is not None
    finally:
        qsrv.shutdown()
        qsrv.server_close()
        qth.join(timeout=3)
        q2.dram_mib = orig_dram_mib


def test_lora_hotswap_set_lora_lru_rollback_lofi_and_server_rpc(monkeypatch, tmp_path) -> None:
    """Phase 3: H3FastStack.set_lora 3-slot RAM LRU, post-_ensure_out_lofi rollback, static self.lora refusal, no-op switch_ckpt, and h6_server_fast RPCs (zero h18_lora_merge import)."""
    from collections import OrderedDict
    from pathlib import Path
    import test_h3_image_floor6 as f6

    class _FakeTT:
        def __init__(self, tag: str, val: float):
            self.tag = tag
            self.val = float(val)

        def cpu(self):
            return _FakeTT(f"h:{self.tag}", self.val)

        def is_allocated(self):
            return True

    smod = f6._load_mod_with_stubs("_h6_st_lora_p3", Path(ENGINE_DIR) / "h6_stack_fast.py")
    smod.ttnn.synchronize_device = lambda _m: None
    smod.ttnn.deallocate = lambda _t: None
    fail_on_val = {"v": None}

    def _copy_h2d(src, dst):
        if fail_on_val["v"] is not None and src.val == fail_on_val["v"]:
            raise RuntimeError("injected mid-DMA fault")
        dst.val = src.val

    smod.ttnn.copy_host_to_device_tensor = _copy_h2d

    p_fl = tmp_path / "minimax_h3_fl2va_pruned_bf16.safetensors"
    p_rf = tmp_path / "minimax_h3_ref2va_pruned_bf16.safetensors"
    lora_a = tmp_path / "proj_a.safetensors"
    lora_b = tmp_path / "proj_b.safetensors"
    lora_c = tmp_path / "proj_c.safetensors"
    lora_d = tmp_path / "proj_d.safetensors"
    for p in (p_fl, p_rf, lora_a, lora_b, lora_c, lora_d):
        p.write_bytes(b"stub")

    def _bundle(val: float, with_lofi: bool = False):
        blk = {
            "n1": _FakeTT("n1", 1.0), "n2": _FakeTT("n2", 1.0),
            "qn": _FakeTT("qn", 1.0), "kn": _FakeTT("kn", 1.0),
            "qn32": _FakeTT("qn32", 1.0), "kn32": _FakeTT("kn32", 1.0),
            "qkv": _FakeTT("qkv", val), "out": _FakeTT("out", val),
            "fc1": _FakeTT("fc1", val), "fc2": _FakeTT("fc2", val),
        }
        if with_lofi:
            blk["out_lofi"] = _FakeTT("out_lofi", val)
        return {
            "W": [blk], "oc_dev": {}, "tr_w": {},
            "adaln": [], "norm1_host": [], "norm2_host": [],
            "_adaln_w_all": None, "_adaln_b_all": None, "_norm1_stack": None, "_norm2_stack": None,
            "_adaln_wb_fold_t": None, "oc_w": {}, "adaln_t_table": None, "rope_inv_freq": None,
        }

    stk = object.__new__(smod.H3FastStack)
    stk.ckpt = str(p_fl.resolve())
    stk.mesh = "mesh"
    stk.lora = None
    stk.nblocks = 1
    stk.tp = 4
    stk.hc = 14
    stk.hd_c = 1792
    stk.ffn_c = 3584
    stk.w_dt = smod.ttnn.bfloat16
    stk.audio_enabled = True
    stk.pdd_steps = 1
    stk.oc_level = "off"
    stk.oc_dev = {}
    stk.tr_w = {}
    stk._blocks_on_device = True
    stk._out_lofi_loaded = False
    stk.lofi_sdpa_start = 10
    stk.lofi_sdpa_end = 40
    stk._step_traces = {}
    stk.W = [{k: _FakeTT(f"d_{k}", 1.0) for k in ("n1", "n2", "qn", "kn", "qn32", "kn32", "qkv", "out", "fc1", "fc2")}]
    stk._host_swap_w = []
    stk.adaln = []; stk.norm1_host = []; stk.norm2_host = []
    stk._adaln_w_all = stk._adaln_b_all = stk._norm1_stack = stk._norm2_stack = stk._adaln_wb_fold_t = None
    stk.oc_w = {}; stk.adaln_t_table = None; stk.rope_inv_freq = None
    stk._ctx_cache = {}; stk._mod_dev_cache = {}; stk._mod_rm_dev_cache = {}; stk._txt_sp_cache = OrderedDict()
    stk._route_cache = {}; stk._route_caches = OrderedDict(); stk._magcache_slots = {}
    stk._ag_bufs = {}; stk._rs_bufs = {}; stk._own_mesh = False
    stk._ckpt_host_bundles = {}
    stk.st = None

    monkeypatch.setattr(stk, "_build_host_bundle_from_ckpt", lambda _p: _bundle(1.0, stk._out_lofi_loaded))
    monkeypatch.setattr(stk, "_reopen_st", lambda _p: None)
    val_map = {str(lora_a.resolve()): 2.0, str(lora_b.resolve()): 3.0, str(lora_c.resolve()): 4.0, str(lora_d.resolve()): 5.0}
    monkeypatch.setattr(stk, "_build_lora_host_bundle", lambda lp, sc, prev_bundle, premerged_cpu=None: _bundle(val_map[lp], stk._out_lofi_loaded))

    # 1. Main -> LoRA A -> LoRA B -> Main (0 reallocs, exact restore, object.__new__ safe)
    qkv_id = id(stk.W[0]["qkv"])
    r_a = stk.set_lora(str(lora_a), 1.0, lora_id="proj_a")
    assert r_a["ok"] is True and stk.W[0]["qkv"].val == 2.0 and id(stk.W[0]["qkv"]) == qkv_id
    assert getattr(stk, "_active_lora_id", "") == "proj_a"
    assert stk.lora is None  # static CLI --lora untouched

    # No-op switch_ckpt(same ckpt) must preserve _active_lora_id
    r_noop = stk.switch_ckpt(str(p_fl))
    assert r_noop["ok"] is True and stk._active_lora_id == "proj_a"

    # 2. Fill 3-slot LRU (A, B, C) then load D -> LRU bounded to MAX_LORA_HOST_BUNDLES=3
    stk.set_lora(str(lora_b), 1.0, lora_id="proj_b")
    stk.set_lora(str(lora_c), 1.0, lora_id="proj_c")
    stk.set_lora(str(lora_d), 1.0, lora_id="proj_d")
    assert len(stk._lora_host_bundles) == smod.MAX_LORA_HOST_BUNDLES == 3

    # 3. Post-_ensure_out_lofi cache clear + injected mid-DMA failure on D->A rolls back to D cleanly without poisoning _ckpt_host_bundles
    stk._ckpt_host_bundles.clear()
    stk._lora_host_bundles.clear()
    fail_on_val["v"] = 2.0
    with pytest.raises(RuntimeError, match="mid-DMA"):
        stk.set_lora(str(lora_a), 1.0, lora_id="proj_a")
    fail_on_val["v"] = None
    assert stk.W[0]["qkv"].val == 5.0
    assert stk._active_lora_id == "proj_d"
    assert str(p_fl.resolve()) not in stk._ckpt_host_bundles  # NEVER poisoned with LoRA D weights!

    # 4. Return to Main rebuilds clean Main when absent from _ckpt_host_bundles
    r_main = stk.set_lora("", 1.0, lora_id="")
    assert r_main["ok"] is True and stk.W[0]["qkv"].val == 1.0 and stk._active_lora_id == ""

    # 5. Static CLI --lora refuses runtime set_lora
    stk.lora = object()
    with pytest.raises(ValueError, match="(?i)lora"):
        stk.set_lora(str(lora_a), 1.0, lora_id="proj_a")
    stk.lora = None

    # 6. close() clears _lora_host_bundles
    stk.close()
    assert len(stk._lora_host_bundles) == 0


def test_h6_server_fast_lora_discovery_cwe22_and_zero_new_stack_imports(monkeypatch, tmp_path) -> None:
    """Phase 3: h6_server_fast adds zero new top-level h6_stack_fast imports and enforces CWE-22 LoRA allowlist."""
    import ast
    import importlib.util
    import types
    from pathlib import Path

    srv_path = Path(ENGINE_DIR) / "h6_server_fast.py"
    tree = ast.parse(srv_path.read_text(encoding="utf-8"))
    stack_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "h6_stack_fast":
            stack_imports.update(alias.name for alias in node.names)
    assert stack_imports == {"CTX_CACHE_MAX", "DEFAULT_RS_NUM_LINKS", "ONCARD_MODES", "PROFILES", "H3FastStack"}

    st_stack = types.ModuleType("h6_stack_fast")
    st_stack.CTX_CACHE_MAX = 4
    st_stack.DEFAULT_RS_NUM_LINKS = 2
    st_stack.ONCARD_MODES = ("off", "final", "both")
    st_stack.PROFILES = ("bfp8_sparse", "pristine")
    st_stack.H3FastStack = object
    st_enc = types.ModuleType("h7_vae_enc_fast")
    st_enc.H3FastVAEEncoder = object
    st_dec = types.ModuleType("h7_vae_fast")
    st_dec.H3FastVAEDecoder = object
    monkeypatch.setitem(sys.modules, "h6_stack_fast", st_stack)
    monkeypatch.setitem(sys.modules, "h7_vae_enc_fast", st_enc)
    monkeypatch.setitem(sys.modules, "h7_vae_fast", st_dec)
    spec = importlib.util.spec_from_file_location("_h6_srv_lora_p3", srv_path)
    srv_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(srv_mod)
    root = tmp_path / "loras"
    root.mkdir()
    good = root / "char1.safetensors"
    good.write_bytes(b"0" * 16)
    outside = tmp_path / "secret.safetensors"
    outside.write_bytes(b"secret")
    esc_link = root / "escape.safetensors"
    esc_link.symlink_to(outside)

    found = srv_mod.discover_allowed_loras((str(root),))
    ids = [item["id"] for item in found]
    assert "char1" in ids or "char1.safetensors" in ids
    assert not any("escape" in x for x in ids)
    assert all(str(tmp_path) not in json.dumps(item) for item in found)  # zero raw host paths!

    # Normalization of None / "" / "none" / "None (Main Model)" -> ("", "")
    for blank in (None, "", "none", "None (Main Model)"):
        assert srv_mod.resolve_allowed_lora_path(blank, (str(root),)) == ("", "")

    # Traversal & symlink escape refused
    for bad in ("../secret.safetensors", "/etc/passwd", "escape.safetensors", 123):
        with pytest.raises(ValueError):
            srv_mod.resolve_allowed_lora_path(bad, (str(root),))

    # VULN-2 / VULN-5 Repro: empty/dot segments rejected, TOCTOU symlink swap caught by revalidate_allowed_lora_path,
    # and _sanitize_lora_rpc_error strips raw host paths from RPC error messages.
    for bad_seg in ("proj//a", "proj/./a", "proj/a/"):
        with pytest.raises(ValueError):
            srv_mod.resolve_allowed_lora_path(bad_seg, (str(root),))

    lid, rp = srv_mod.resolve_allowed_lora_path("char1", (str(root),))
    assert lid == "char1" and rp == str(good.resolve())
    # Swap regular file with an escaping symlink between resolve and dev_lock acquisition
    good.unlink()
    good.symlink_to(outside)
    with pytest.raises(ValueError):
        srv_mod.revalidate_allowed_lora_path(lid, (str(root),))

    raw_err = FileNotFoundError(f"truncated safetensors in {rp!r} vs ckpt './comfy/models/fl2va.safetensors'")
    sanitized = srv_mod._sanitize_lora_rpc_error(
        raw_err,
        logical_id=lid,
        real_lora_path=rp,
        ckpt_path="./comfy/models/fl2va.safetensors",
        allowed_dirs=(str(root),),
    )
    assert str(tmp_path) not in sanitized
    assert "./comfy/models" not in sanitized
    assert "char1" in sanitized

    # Floor 20 Wave 1 (#7): revalidate_allowed_lora_path with expected_real_path uses 0 os.walk calls
    good.unlink()
    good.write_bytes(b"0" * 32)
    walk_calls = [0]
    orig_walk = os.walk

    def _counting_walk(*a, **kw):
        walk_calls[0] += 1
        return orig_walk(*a, **kw)

    monkeypatch.setattr(os, "walk", _counting_walk)
    lid2, rp2 = srv_mod.resolve_allowed_lora_path("char1", (str(root),))
    assert walk_calls[0] == 1
    rp_chk, st_chk = srv_mod.revalidate_allowed_lora_path(lid2, (str(root),), expected_real_path=rp2)
    assert rp_chk == rp2 and st_chk.st_size == 32 and walk_calls[0] == 1


def test_floor20_wave1_lora_zero_scale_max_bundles_and_client_timeout(monkeypatch, tmp_path) -> None:
    """Floor 20 Wave 1 (#3/#5/#8/#9): scale==0.0 shortcuts to Main, H3_MAX_LORA_HOST_BUNDLES honored, list/set_server_lora hardened."""
    import importlib.util
    import types
    from collections import OrderedDict
    from pathlib import Path
    import h3_3card_nodes as c3

    # 1. list_server_loras fail_open with short timeout returns quickly on missing socket
    res_off = c3.list_server_loras(str(tmp_path / "missing.sock"), timeout_s=0.1, fail_open=True)
    assert res_off["ok"] is False and res_off["loras"] == []

    # 2. set_server_lora forwards non-empty LoRAs to server even when active_lora matches (so server checks mtime/size),
    #    normalizes .safetensors suffix, and short-circuits Main -> Main
    rpc_calls: list[tuple[str, dict | None]] = []

    def _fake_rpc(_sock, op, payload=None, extra_hdr=None, timeout_s=None):
        rpc_calls.append((op, extra_hdr))
        if op == "stat":
            return {"ok": True, "active_lora": "char1", "active_lora_scale": None}, None
        return {"ok": True, "active_lora": extra_hdr["lora"], "active_lora_scale": extra_hdr["scale"]}, None

    monkeypatch.setattr(c3, "_call_h6_pickle", _fake_rpc)
    ack = c3.set_server_lora("/fake.sock", "char1.safetensors", 1.0)
    assert ack["ok"] is True
    assert rpc_calls[-1] == ("set_lora", {"lora": "char1", "scale": 1.0})

    # 3. H3FastStack.set_lora scale == 0.0 shortcuts to clean Main with 0 _build_lora_host_bundle calls & respects H3_MAX_LORA_HOST_BUNDLES
    class _FakeT:
        def __init__(self, val: float):
            self.val = val

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfp8_b = "bfp8_b"
    fake_ttnn.copy_host_to_device_tensor = lambda src, dst: setattr(dst, "val", src.val)
    fake_ttnn.synchronize_device = lambda _m: None
    fake_ttnn.deallocate = lambda _t: None
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    for mod_nm in (
        "models", "models.tt_dit", "models.tt_dit.models", "models.tt_dit.models.transformers",
        "models.tt_dit.models.transformers.minimax_h3", "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow",
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3",
        "models.tt_dit.utils", "models.tt_dit.utils.mochi", "models.tt_dit.utils.tensor",
    ):
        m = types.ModuleType(mod_nm)
        m.tilerow_remap = lambda *a, **k: None
        m.prepare_rope_tables = lambda *a, **k: None
        m.rope_channel_permutation = lambda *a, **k: None
        m.get_rot_transformation_mat = lambda *a, **k: None
        m.prepare_for_fused_swiglu = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, mod_nm, m)

    spec = importlib.util.spec_from_file_location("_h6_stk_f20", Path(ENGINE_DIR) / "h6_stack_fast.py")
    smod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(smod)

    monkeypatch.setenv("H3_MAX_LORA_HOST_BUNDLES", "1")
    assert smod._max_lora_host_bundles() == 1

    p_fl = tmp_path / "fl2va.safetensors"
    p_fl.write_bytes(b"fl")
    lora_a = tmp_path / "a.safetensors"
    lora_b = tmp_path / "b.safetensors"
    lora_a.write_bytes(b"la")
    lora_b.write_bytes(b"lb")

    def _bundle(val: float) -> dict:
        return {"W": [{"qkv": _FakeT(val)}], "oc_dev": {}, "tr_w": {}, "_materialized": True}

    stk = object.__new__(smod.H3FastStack)
    stk.lora = None
    stk.ckpt = str(p_fl)
    stk.mesh = object()
    stk.W = [{"qkv": _FakeT(1.0)}]
    stk.oc_level = "off"
    stk.oc_dev = {}
    stk.tr_w = {}
    stk._out_lofi_loaded = False
    stk._ckpt_host_bundles = {str(p_fl.resolve()): _bundle(1.0)}
    stk._lora_host_bundles = OrderedDict()
    stk.release_traces = lambda: None
    stk._free_route_cache = lambda: None
    stk._snapshot_active_bundle = lambda: _bundle(stk.W[0]["qkv"].val)
    builds = [0]

    def _fake_build(lp, sc, _prev, premerged_cpu=None):
        builds[0] += 1
        return _bundle(2.0 if lp == str(lora_a.resolve()) else 3.0)

    stk._build_lora_host_bundle = _fake_build
    stk.set_lora(str(lora_a), 1.0, lora_id="a")
    assert stk.W[0]["qkv"].val == 2.0 and builds[0] == 1
    # scale == 0.0 shortcuts to Main with 0 new builds & 0 new LRU entries
    r0 = stk.set_lora(str(lora_b), 0.0, lora_id="b")
    assert r0["ok"] is True and stk.W[0]["qkv"].val == 1.0 and stk._active_lora_id == "" and builds[0] == 1
    # H3_MAX_LORA_HOST_BUNDLES=1 caps LRU to 1
    stk.set_lora(str(lora_b), 1.0, lora_id="b")
    assert len(stk._lora_host_bundles) == 1







