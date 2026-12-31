# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Red-first card-free tests for Phase 2 on-card DP=4 VAE prep in MinimaxH3/tools/h3_lora_data.py."""
from __future__ import annotations

import json
import socket
import struct
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tt_minimax_h3"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import h3_lora_data as ld  # noqa: E402


# ---- Pure-Python Tests (run on Main without torch) ----------------------------------------------
def test_h3_lora_data_lazy_imports_defaults_and_zero_resource_warnings(tmp_path: Path):
    # 1. Defaults point to ./comfy/models (not stale /home/host)
    assert "/home/host/" not in ld.DEFAULT_CKPT
    assert "/home/host/" not in ld.DEFAULT_VAE
    assert "./models/diffusion_models/" in ld.DEFAULT_CKPT
    assert "./models/vae/" in ld.DEFAULT_VAE

    # 2. write_manifest / verify_manifest leak zero open file handles under -W error::ResourceWarning
    f = tmp_path / "sample.bin"
    f.write_bytes(b"abc123" * 32)
    mf = tmp_path / "manifest.json"
    ld.write_manifest(str(mf), {"sample": str(f)})
    assert ld.verify_manifest(str(mf)) == []

    # 3. _vae_stat replaces per-photo 9.7 GiB md5_file(a.vae)
    st = ld.vae_file_stat(str(f))
    assert st["size"] == f.stat().st_size and st["mtime_ns"] == f.stat().st_mtime_ns


def test_batch_encode_refuses_symlinks(tmp_path: Path):
    victim = tmp_path / "victim"
    victim.mkdir()
    sym_in = tmp_path / "sym_in"
    sym_in.symlink_to(victim)
    out_dir = tmp_path / "out"
    with pytest.raises(ValueError, match="symlink"):
        ld.iter_batch_photos(sym_in)
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        ld.validate_output_dir(sym_out)


# ---- Torch + Mock Unix Socket Tests (host/host CPU venv) ----------------------------------------
def _start_mock_h6_vae_server(sock_path: Path, seen_calls: list[dict[str, Any]]):
    torch = pytest.importorskip("torch")
    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(4)
    srv.settimeout(0.5)
    stop_ev = threading.Event()

    def _recvn(conn: socket.socket, n: int) -> bytes:
        buf = bytearray(n)
        mv = memoryview(buf)
        got = 0
        while got < n:
            k = conn.recv_into(mv[got:])
            if k == 0:
                raise EOFError
            got += k
        return bytes(buf)

    def _send_raw(conn: socket.socket, hdr: dict[str, Any], tensors: dict[str, Any]) -> None:
        spec = []
        off = 0
        chunks = []
        for k, t in tensors.items():
            t = t.detach().contiguous()
            nb = t.numel() * t.element_size()
            spec.append([k, str(t.dtype).replace("torch.", ""), list(t.shape), off, nb])
            chunks.append(t.reshape(-1).view(torch.uint8).numpy().tobytes())
            pad = -nb % 64
            if pad:
                chunks.append(bytes(pad))
            off += nb + pad
        hdr_out = dict(hdr)
        hdr_out["raw"] = spec
        hb = json.dumps(hdr_out).encode("utf-8")
        conn.sendall(struct.pack("<I", len(hb)) + struct.pack("<Q", off) + hb + b"".join(chunks))

    def _serve() -> None:
        while not stop_ev.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(5.0)
                try:
                    hl = struct.unpack("<I", _recvn(conn, 4))[0]
                    bl = struct.unpack("<Q", _recvn(conn, 8))[0]
                    hdr = json.loads(_recvn(conn, hl).decode("utf-8"))
                    blob = _recvn(conn, bl) if bl else b""
                    tensors = {}
                    for k, dt_name, shape, roff, rnb in hdr.get("raw") or ():
                        dt = getattr(torch, dt_name)
                        arr = torch.frombuffer(bytearray(blob[roff : roff + rnb]), dtype=torch.uint8)
                        tensors[k] = arr.view(dt).reshape(shape)
                    op = hdr.get("op")
                    seen_calls.append({"op": op, "hdr": hdr, "shapes": {k: tuple(v.shape) for k, v in tensors.items()}, "tensors": {k: v.clone() for k, v in tensors.items()}})
                    if op == "vae_encode_batch":
                        t_in = tensors["t_packed"]
                        n_tiles, _c, t_f, th, tw = t_in.shape
                        lt = 1 if t_f == 1 else (1 + (t_f - 1) // 4)
                        # Deterministic non-trivial moments encoding tile spatial structure
                        m = torch.zeros((n_tiles, 48, lt, th // 16, tw // 16), dtype=torch.float32)
                        m[:, :24] = 0.25
                        _send_raw(conn, {"ok": True}, {"m_packed": m})
                    elif op == "vae_batch_z":
                        z_p = tensors["z_packed"]
                        n_tiles = int(z_p.shape[0])
                        # Return [n_tiles, lt*16*16, 4*16*16*3] or patch tokens matching decoder output
                        # For 256x256 tile: zl0=16, zw0=16, lt = n_patch // 256
                        n_patch = int(z_p.shape[1])
                        o = torch.full((n_tiles, n_patch, 4 * 16 * 16 * 3), 0.1, dtype=torch.float32)
                        _send_raw(conn, {"ok": True}, {"o_packed": o})
                    else:
                        _send_raw(conn, {"ok": False, "error": f"unexpected op {op}"}, {})
                except EOFError:
                    pass

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    return srv, stop_ev, th


def test_encode_via_h6_card_f1_f5_small_guard_and_z_unnorm(tmp_path: Path, monkeypatch):
    torch = pytest.importorskip("torch")
    sock_p = tmp_path / "h6.sock"
    seen: list[dict[str, Any]] = []
    srv, stop_ev, th = _start_mock_h6_vae_server(sock_p, seen)
    try:
        # 1. <256px canvas fails closed on encode_via_h6_card
        small = torch.rand(1, 128, 128, 3, dtype=torch.float32)
        with pytest.raises(ValueError, match="256"):
            ld.encode_via_h6_card(small, str(sock_p), frames=1, width=128, height=128, vae_path=None, skip_decode_check=True)

        # 2. frames==1 uses enc_1f ([n, 3, 1, 256, 256]) and sets psnr=None on skip_decode_check=True
        img = torch.rand(1, 256, 256, 3, dtype=torch.float32)
        res1 = ld.encode_via_h6_card(img, str(sock_p), frames=1, width=256, height=256, vae_path=None, skip_decode_check=True)
        assert tuple(res1["latent"].shape) == (1, 24, 1, 16, 16)
        assert res1["psnr"] is None
        assert seen[-1]["op"] == "vae_encode_batch"
        assert seen[-1]["shapes"]["t_packed"] == (1, 3, 1, 256, 256)

        # 3. frames==5 pads 5 -> 17f, calls enc_17f, slices causal [:2], and unnormalizes z before vae_batch_z
        seen.clear()
        # Stub lightweight 3D RoPE builder so test runs without ComfyUI weights on disk
        monkeypatch.setattr(
            ld,
            "_build_video_vae_rope_shared",
            lambda lt, zl0, zw0: torch.zeros((1, lt * zl0 * zw0 + 5, 1, 64, 2, 2), dtype=torch.float32),
        )
        res5 = ld.encode_via_h6_card(img, str(sock_p), frames=5, width=256, height=256, vae_path=None, skip_decode_check=False)
        assert tuple(res5["latent"].shape) == (1, 24, 2, 16, 16)
        enc_call = [c for c in seen if c["op"] == "vae_encode_batch"][0]
        assert enc_call["shapes"]["t_packed"] == (1, 3, 17, 256, 256)
        dec_calls = [c for c in seen if c["op"] == "vae_batch_z"]
        assert len(dec_calls) == 2  # normal + mirrored red check
        assert dec_calls[0]["hdr"]["shm"] is False
        # Verify z_packed was UNNORMALIZED (lat * std + mean ~= 0.25 from mock moments mean)
        # and padded to full 7-token temporal chunk (tokens_chunk_size=5 + token_overlap=2)
        z_sent = dec_calls[0]["tensors"]["z_packed"]
        assert tuple(z_sent.shape) == (1, 7 * 16 * 16, 24)
        assert torch.allclose(z_sent, torch.full_like(z_sent, 0.25), atol=1e-4)
        assert isinstance(res5["psnr"], float) and isinstance(res5["psnr_red"], float)
    finally:
        stop_ev.set()
        srv.close()
        th.join(timeout=3.0)


def test_saudit_vuln3_rpc_raw_spec_and_vae_stats_bounds():
    """VULN-3 Repro: h3_lora_data must allowlist RPC dtypes and reject negative/OOB offsets and oversized frames."""
    # Allowlist rejects arbitrary torch attributes like "tensor" or "__builtins__"
    with pytest.raises(ValueError):
        ld._validate_rpc_raw_entry("tensor", [1, 4], 0, 16, blob_len=64)
    with pytest.raises(ValueError):
        ld._validate_rpc_raw_entry("float32", [1, 4], -4, 16, blob_len=64)
    with pytest.raises(ValueError):
        ld._validate_rpc_raw_entry("float32", [1, 4], 60, 16, blob_len=64)
    with pytest.raises(ValueError):
        ld._validate_rpc_raw_entry("float32", [1, 4], 0, -8, blob_len=64)
    assert ld._validate_rpc_raw_entry("float32", [1, 4], 0, 16, blob_len=64) == ("float32", [1, 4], 0, 16)

    # VAE latent stats offset validator rejects inverted (b < a) and past-EOF spans before fh.read()
    with pytest.raises(ValueError):
        ld._validate_vae_stats_span(16, 0, d0=64, file_size=256)
    with pytest.raises(ValueError):
        ld._validate_vae_stats_span(0, 500, d0=64, file_size=256)
    with pytest.raises(ValueError):
        ld._validate_vae_stats_span(0, 100_000, d0=64, file_size=200_000)
    assert ld._validate_vae_stats_span(0, 96, d0=64, file_size=256) == (0, 96)


# ---- Wave 2 Refinements (#23-#25) ----------------------------------------------------------------
def test_wave2_ref23_out_required_duplicate_stems_and_resume_matching(tmp_path: Path) -> None:
    """#23 (torch-free): refuse empty/None --out, refuse duplicate stems in batch, validate resume record matching."""
    # 1. Non-empty --out required (refuse None / empty / whitespace)
    for bad_out in (None, "", "   "):
        with pytest.raises(ValueError, match="out"):
            ld.validate_output_dir(bad_out)  # type: ignore[arg-type]

    # 2. Duplicate stems in --batch-encode refused (cat.png + cat.jpg)
    pdir = tmp_path / "photos"
    pdir.mkdir()
    (pdir / "cat.png").write_bytes(b"png")
    (pdir / "cat.jpg").write_bytes(b"jpg")
    with pytest.raises(ValueError, match="[Dd]uplicate.*stem|stem.*cat"):
        ld.iter_batch_photos(pdir)

    # 3. Resume record predicate checks photo_md5, frames, width, height, and latent shape
    class _FakeLat:
        def __init__(self, shape):
            self.shape = shape

    good_rec = {
        "latent": _FakeLat((1, 24, 2, 44, 80)),
        "photo_md5": "a" * 32,
        "frames": 5,
        "width": 1280,
        "height": 704,
    }
    assert ld._latent_record_matches(good_rec, photo_md5="a" * 32, frames=5, width=1280, height=704) is True
    assert ld._latent_record_matches(good_rec, photo_md5="b" * 32, frames=5, width=1280, height=704) is False
    assert ld._latent_record_matches(good_rec, photo_md5="a" * 32, frames=1, width=1280, height=704) is False
    assert ld._latent_record_matches(good_rec, photo_md5="a" * 32, frames=5, width=640, height=704) is False
    assert ld._latent_record_matches(good_rec, photo_md5="a" * 32, frames=5, width=1280, height=352) is False
    bad_shape = dict(good_rec, latent=_FakeLat((1, 24, 1, 44, 80)))
    assert ld._latent_record_matches(bad_shape, photo_md5="a" * 32, frames=5, width=1280, height=704) is False


def test_wave2_ref23_cmd_encode_progress_and_error_filename(tmp_path: Path, monkeypatch, capsys) -> None:
    """#23 (torch-free): cmd_encode prints [i/N] progress and failing filename on error, refuses None --out."""
    import argparse
    import types

    pdir = tmp_path / "batch"
    pdir.mkdir()
    (pdir / "a.png").write_bytes(b"a")
    (pdir / "b.png").write_bytes(b"b")
    out_dir = tmp_path / "out"

    # None --out fails before touching torch
    with pytest.raises(ValueError, match="out"):
        ld.cmd_encode(argparse.Namespace(out=None, threads=1, batch_encode=str(pdir), photo=None))

    monkeypatch.setattr(ld, "_require_torch", lambda: types.SimpleNamespace(set_num_threads=lambda _n: None))

    def _fake_enc(photo_path, _a, _box, *, batch_cache=None):
        if Path(photo_path).name == "b.png":
            raise RuntimeError("corrupt image")
        return 0

    monkeypatch.setattr(ld, "_encode_one_photo", _fake_enc)
    with pytest.raises(RuntimeError, match="corrupt image"):
        ld.cmd_encode(argparse.Namespace(out=str(out_dir), threads=1, batch_encode=str(pdir), photo=None))
    captured = capsys.readouterr()
    assert "[1/2] a.png" in captured.out
    assert "[2/2] b.png" in captured.out
    assert "b.png" in captured.err and "FAIL" in captured.err


def test_wave2_ref24_default_frames_5_and_batch_caches(monkeypatch) -> None:
    """#24 (torch-free): --frames defaults to 5, latent stats & 3D RoPE cached across a batch."""
    import inspect

    # Default --frames == 5 (VAE_CLIP_FRAMES)
    main_src = inspect.getsource(ld.main)
    assert "default=VAE_CLIP_FRAMES" in main_src or "default=5" in main_src
    assert "--resume" in main_src

    # Batch cache reuses (latents_mean, latents_std) and 3D RoPE by (lt, zl0, zw0)
    stats_calls = {"n": 0}
    rope_calls = {"n": 0}
    monkeypatch.setattr(ld, "_read_vae_latent_stats", lambda _p: (stats_calls.__setitem__("n", stats_calls["n"] + 1) or "M", "S"))
    monkeypatch.setattr(ld, "_build_video_vae_rope_shared", lambda lt, zl, zw: (rope_calls.__setitem__("n", rope_calls["n"] + 1) or (lt, zl, zw)))

    cache: dict[str, Any] = {}
    assert ld._get_cached_vae_latent_stats(None, cache) == ("M", "S")
    assert ld._get_cached_vae_latent_stats(None, cache) == ("M", "S")
    assert stats_calls["n"] == 1

    assert ld._get_cached_video_vae_rope(7, 16, 16, cache) == (7, 16, 16)
    assert ld._get_cached_video_vae_rope(7, 16, 16, cache) == (7, 16, 16)
    assert ld._get_cached_video_vae_rope(5, 16, 16, cache) == (5, 16, 16)
    assert rope_calls["n"] == 2


def test_wave2_ref25_exif_transpose_and_card_fallback_warn(tmp_path: Path) -> None:
    """#25 (torch-free PIL/numpy): EXIF Orientation=6 rotates image in _load_rgb_array_01; fallback WARN wired."""
    import inspect
    from PIL import Image

    # Build a 20x10 (width=20, height=10) RGB image with EXIF Orientation=6 (90 deg CW -> displayed 10x20)
    img = Image.new("RGB", (20, 10), (10, 20, 30))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation = Rotate 90 CW
    jpg_p = tmp_path / "rotated.jpg"
    img.save(jpg_p, format="JPEG", exif=exif)

    arr = ld._load_rgb_array_01(jpg_p)
    # After EXIF transpose, height=20, width=10 -> shape (20, 10, 3)
    assert tuple(arr.shape) == (20, 10, 3)
    assert "exif_transpose" in inspect.getsource(ld._load_rgb_array_01) or "exif_transpose" in inspect.getsource(ld.crop_photo)
    assert "[h3_lora_data] WARN: card VAE failed" in inspect.getsource(ld._encode_one_photo)
    # #21: cmd_assemble & cmd_pack_check wrap MmapST in `with`
    assert "with st:" in inspect.getsource(ld.cmd_assemble)
    assert "with st:" in inspect.getsource(ld.cmd_pack_check)


def test_wave2_ref23_ref24_torch_skip_f1_dec_flip_atomic_resume_and_persist(tmp_path: Path, monkeypatch) -> None:
    """#23 & #24 (torch): frames=1 skips wasted dec_flip, .latent.pt persists psnr_red & t_lat atomically, --resume skips valid."""
    torch = pytest.importorskip("torch")
    sock_p = tmp_path / "h6.sock"
    seen: list[dict[str, Any]] = []
    srv, stop_ev, th = _start_mock_h6_vae_server(sock_p, seen)
    try:
        rope_calls = {"n": 0}

        def _fake_rope(lt, zl0, zw0):
            rope_calls["n"] += 1
            return torch.zeros((1, lt * zl0 * zw0 + 5, 1, 64, 2, 2), dtype=torch.float32)

        monkeypatch.setattr(ld, "_build_video_vae_rope_shared", _fake_rope)
        img = torch.rand(1, 256, 256, 3, dtype=torch.float32)

        # frames=1 with skip_decode_check=False -> ONLY ONE vae_batch_z call (dec_flip skipped!) and psnr_red is None
        seen.clear()
        r1 = ld.encode_via_h6_card(img, str(sock_p), frames=1, width=256, height=256, vae_path=None, skip_decode_check=False)
        dec1 = [c for c in seen if c["op"] == "vae_batch_z"]
        assert len(dec1) == 1
        assert isinstance(r1["psnr"], float) and r1["psnr_red"] is None

        # frames=5 with shared batch_cache builds RoPE ONCE across normal+flip AND second photo!
        seen.clear()
        rope_calls["n"] = 0
        bcache: dict[str, Any] = {}
        r5a = ld.encode_via_h6_card(img, str(sock_p), frames=5, width=256, height=256, vae_path=None, skip_decode_check=False, batch_cache=bcache)
        r5b = ld.encode_via_h6_card(img, str(sock_p), frames=5, width=256, height=256, vae_path=None, skip_decode_check=False, batch_cache=bcache)
        assert rope_calls["n"] == 1
        assert isinstance(r5a["psnr_red"], float) and isinstance(r5b["psnr_red"], float)

        # Atomic save creates no leftovers
        dst = tmp_path / "x.f5.latent.pt"
        ld._save_pt_atomic(dst, {"latent": r5a["latent"], "t_lat": int(r5a["latent"].shape[2]), "psnr_red": r5a["psnr_red"]})
        loaded = torch.load(str(dst), map_location="cpu", weights_only=False)
        assert loaded["t_lat"] == 2 and loaded["psnr_red"] == r5a["psnr_red"]
        assert list(tmp_path.glob(".*tmp*")) == []
    finally:
        stop_ev.set()
        srv.close()
        th.join(timeout=3.0)


