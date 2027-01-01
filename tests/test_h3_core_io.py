#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for h3_core_io.py (pure stdlib, TORCH_MAPS=0) and h3_safetensors_mmap.py."""
from __future__ import annotations

import email.message
import io
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys
import urllib.error
import urllib.request

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tt_minimax_h3"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


def _make_headers(pairs: list[tuple[str, str]]) -> email.message.Message:
    msg = email.message.Message()
    for k, v in pairs:
        msg.add_header(k, v)
    return msg


class _TrackedBytesIO(io.BytesIO):
    def __init__(self, data: bytes = b"") -> None:
        super().__init__(data)
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        super().close()


def test_h3_core_io_import_purity_zero_torch_or_scheduler() -> None:
    """h3_core_io must remain 100% pure stdlib (TORCH_MAPS=0, zero h3_queue_scheduler dep)."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(TOOLS_DIR)!r}); "
        "import h3_core_io; "
        "assert 'torch' not in sys.modules, 'torch imported!'; "
        "assert 'h3_queue_scheduler' not in sys.modules, 'h3_queue_scheduler imported!'; "
        "print('PURE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "PURE_OK" in proc.stdout


def test_read_regular_file_bytes_safe_statuses_and_guards(tmp_path: Path) -> None:
    import h3_core_io as cio

    # 1. Missing file -> strictly "missing" (only case fail-closed lock readers treat as unlocked)
    st_tag, st_obj, raw = cio.read_regular_file_bytes_safe(tmp_path / "does_not_exist.txt", max_bytes=128)
    assert (st_tag, st_obj, raw) == ("missing", None, None)

    # 2. Valid regular file -> "ok"
    good = tmp_path / "good.txt"
    good.write_bytes(b"hello")
    good.chmod(0o600)
    st_tag, st_obj, raw = cio.read_regular_file_bytes_safe(
        good, max_bytes=128, require_uid=os.getuid(), forbidden_mode_mask=0o077
    )
    assert st_tag == "ok" and st_obj is not None and raw == b"hello"

    # 3. 0-byte regular file: "invalid" by default, "ok" when allow_empty=True
    empty = tmp_path / "empty.lock"
    empty.write_bytes(b"")
    assert cio.read_regular_file_bytes_safe(empty, max_bytes=128)[0] == "invalid"
    st_tag_e, st_obj_e, raw_e = cio.read_regular_file_bytes_safe(empty, max_bytes=128, allow_empty=True)
    assert st_tag_e == "ok" and st_obj_e is not None and raw_e == b""

    # 4. Oversized file -> "invalid"
    big = tmp_path / "big.bin"
    big.write_bytes(b"x" * 64)
    assert cio.read_regular_file_bytes_safe(big, max_bytes=32)[0] == "invalid"

    # 5. Forbidden mode mask -> "invalid"
    wide = tmp_path / "wide.tok"
    wide.write_bytes(b"secret")
    wide.chmod(0o644)
    assert cio.read_regular_file_bytes_safe(wide, max_bytes=128, forbidden_mode_mask=0o077)[0] == "invalid"

    # 6. Wrong UID -> "invalid"
    assert cio.read_regular_file_bytes_safe(good, max_bytes=128, require_uid=os.getuid() + 1)[0] == "invalid"

    # 7. Symlink -> O_NOFOLLOW -> "error" (never "missing")
    sym = tmp_path / "sym.txt"
    sym.symlink_to(good)
    st_sym, _, _ = cio.read_regular_file_bytes_safe(sym, max_bytes=128)
    assert st_sym == "error"

    # 8. FIFO (named pipe) -> O_NONBLOCK -> returns immediately with "invalid" (never hangs)
    fifo = tmp_path / "pipe.fifo"
    os.mkfifo(fifo)
    st_fifo, _, _ = cio.read_regular_file_bytes_safe(fifo, max_bytes=128, nonblock=True)
    assert st_fifo in ("invalid", "error")

    # 9. Directory -> "invalid" or "error" (never "missing")
    st_dir, _, _ = cio.read_regular_file_bytes_safe(tmp_path, max_bytes=128)
    assert st_dir in ("invalid", "error")


def test_read_json_file_safe_and_owner_token(tmp_path: Path) -> None:
    import h3_core_io as cio

    # JSON dict OK
    jp = tmp_path / "ready.json"
    jp.write_text(json.dumps({"ok": True, "profile": "bf16"}), encoding="utf-8")
    mtime, obj = cio.read_json_file_safe(jp, max_bytes=4096, require_uid=os.getuid())
    assert isinstance(mtime, int) and obj == {"ok": True, "profile": "bf16"}

    # Non-dict JSON rejected
    arr = tmp_path / "arr.json"
    arr.write_text("[1, 2, 3]", encoding="utf-8")
    assert cio.read_json_file_safe(arr, max_bytes=4096) == (None, None)

    # Symlink JSON rejected
    sym = tmp_path / "sym.json"
    sym.symlink_to(jp)
    assert cio.read_json_file_safe(sym, max_bytes=4096) == (None, None)

    # Owner token strict vs relaxed (nodes.py:2907 contract)
    tok_p = tmp_path / "owner.token"
    tok_p.write_text("0123456789abcdef_secret\n", encoding="utf-8")
    tok_p.chmod(0o600)
    assert cio.read_owner_token_file(tok_p) == "0123456789abcdef_secret"
    tok_p.chmod(0o644)
    assert cio.read_owner_token_file(tok_p) is None
    assert (
        cio.read_owner_token_file(
            tok_p, min_chars=1, require_uid=False, forbidden_mode_mask=0
        )
        == "0123456789abcdef_secret"
    )
    short_p = tmp_path / "short.token"
    short_p.write_text("abc", encoding="utf-8")
    short_p.chmod(0o600)
    assert cio.read_owner_token_file(short_p) is None
    assert cio.read_owner_token_file(short_p, min_chars=1, require_uid=False, forbidden_mode_mask=0) == "abc"
    assert cio.read_owner_token_file(None) is None


def test_parse_strict_content_length_rfc9110() -> None:
    import h3_core_io as cio

    # Absent header
    assert cio.parse_strict_content_length(_make_headers([]), allow_zero=True) == (0, None)
    length, err = cio.parse_strict_content_length(_make_headers([]), allow_zero=False)
    assert length is None and err is not None

    # Present empty Content-Length MUST be rejected even when allow_zero=True
    length, err = cio.parse_strict_content_length(_make_headers([("Content-Length", "")]), allow_zero=True)
    assert length is None and err is not None

    # Smuggling tokens rejected (incl. RFC 9110 non-OWS VT/FF/NBSP and >19-digit DoS)
    for bad in ("+10", "1_0", "-5", "10 ", "\t10\t", " 10a", "abc", "10, ", "\x0b12", "\x0c12", "\xa012", "9" * 4301):
        if bad in ("10 ", "\t10\t"):
            # Stripped ASCII SP/HTAB OWS is valid decimal "10" per RFC 9110 §5.6.3
            assert cio.parse_strict_content_length(_make_headers([("Content-Length", bad)])) == (10, None)
            continue
        length, err = cio.parse_strict_content_length(_make_headers([("Content-Length", bad)]))
        assert length is None and err is not None, f"should reject {bad!r}"

    # Identical duplicates OK; conflicting duplicates rejected
    assert cio.parse_strict_content_length(
        _make_headers([("Content-Length", "42"), ("Content-Length", "42, 42")])
    ) == (42, None)
    length, err = cio.parse_strict_content_length(
        _make_headers([("Content-Length", "42"), ("Content-Length", "43")])
    )
    assert length is None and err is not None and "conflicting" in err

    # Max bytes guard
    assert cio.parse_strict_content_length(
        _make_headers([("Content-Length", "100")]), max_bytes=100
    ) == (100, None)
    length, err = cio.parse_strict_content_length(
        _make_headers([("Content-Length", "101")]), max_bytes=100
    )
    assert length is None and err is not None


def test_http_helpers_close_http_error_and_respect_urlopen_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    import h3_core_io as cio

    # read_http_error_body_and_close reads bounded body before closing
    fp = _TrackedBytesIO(b"error-detail-payload-0123456789")
    exc = urllib.error.HTTPError("http://127.0.0.1/test", 500, "Err", {}, fp)
    body = cio.read_http_error_body_and_close(exc, max_bytes=12)
    assert body == b"error-detail"
    assert fp.closed and fp.close_calls >= 1

    # http_get_json_safe closes HTTPError and preserves urllib.request.urlopen monkeypatchability
    fp2 = _TrackedBytesIO(b"bad")
    err2 = urllib.error.HTTPError("http://127.0.0.1/fail", 400, "Bad", {}, fp2)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: (_ for _ in ()).throw(err2))
    with pytest.raises(urllib.error.HTTPError):
        cio.http_get_json_safe("http://127.0.0.1/fail", timeout_s=1.0)
    assert fp2.closed

    # http_post_json_safe round-trip via patched urllib.request.urlopen
    seen: list[tuple[str, bytes, dict[str, str]]] = []

    class _Resp(io.BytesIO):
        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *args: object) -> bool:
            self.close()
            return False

    def _fake_urlopen(req: object, timeout: float = 1.0) -> _Resp:
        assert isinstance(req, urllib.request.Request)
        seen.append((req.full_url, bytes(req.data or b""), dict(req.header_items())))
        return _Resp(b'{"ok": true, "n": 7}')

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    out = cio.http_post_json_safe("http://127.0.0.1/post", {"hello": 1}, timeout_s=2.0)
    assert out == {"ok": True, "n": 7}
    assert seen and seen[0][0] == "http://127.0.0.1/post"


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> None:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    off = 0
    for name, (dt_code, shape, raw) in tensors.items():
        header[name] = {"dtype": dt_code, "shape": shape, "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks))


def test_safetensors_mmap_all_10_dtypes_bounds_and_close(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import h3_safetensors_mmap as sm

    sample_specs = [
        ("t_bf16", "BF16", torch.tensor([1.5, -2.0], dtype=torch.bfloat16)),
        ("t_f16", "F16", torch.tensor([0.5, 3.25], dtype=torch.float16)),
        ("t_f32", "F32", torch.tensor([[1.0, 2.0]], dtype=torch.float32)),
        ("t_f64", "F64", torch.tensor([3.1415926535], dtype=torch.float64)),
        ("t_i64", "I64", torch.tensor([-7, 9], dtype=torch.int64)),
        ("t_i32", "I32", torch.tensor([10, -20], dtype=torch.int32)),
        ("t_i16", "I16", torch.tensor([3, -4], dtype=torch.int16)),
        ("t_i8", "I8", torch.tensor([1, -2], dtype=torch.int8)),
        ("t_u8", "U8", torch.tensor([0, 255], dtype=torch.uint8)),
        ("t_bool", "BOOL", torch.tensor([True, False], dtype=torch.bool)),
        ("t_empty", "F32", torch.empty((0, 4), dtype=torch.float32)),
    ]
    raw_map = {
        name: (code, list(t.shape), bytes(t.contiguous().view(torch.uint8).numpy().tobytes()))
        for name, code, t in sample_specs
    }
    st_path = tmp_path / "all10.safetensors"
    _write_safetensors(st_path, raw_map, metadata={"format": "pt"})

    # 1. clone=True mode: mv.release() lets close() succeed cleanly while tensors remain alive
    kept_clones = {}
    with sm.SafetensorsMmap(str(st_path), clone=True, access=mmap.ACCESS_COPY) as st:
        assert "__metadata__" not in st.keys()
        assert len(st.keys()) == len(sample_specs)
        for name, _code, ref_t in sample_specs:
            assert st.has(name)
            mt = st.meta_tensor(name)
            assert mt.device.type == "meta" and list(mt.shape) == list(ref_t.shape) and mt.dtype == ref_t.dtype
            got = st.get(name)
            assert torch.equal(got, ref_t)
            kept_clones[name] = got
    assert st.mm is None and st.f is None
    assert torch.equal(kept_clones["t_f32"], sample_specs[2][2])

    # 2. Zero-copy (clone=False) view read + strict_close=False BufferError resilience
    st2 = sm.SafetensorsMmap(str(st_path), clone=False, access=mmap.ACCESS_COPY, strict_close=False)
    live_view = st2.get("t_f32")
    assert float(live_view[0, 1]) == 2.0
    del live_view
    assert st2.mm is not None
    mv_hold = memoryview(st2.mm)
    try:
        st2.close()
        assert st2.mm is None and st2.f is None
    finally:
        mv_hold.release()

    # strict_close=True propagates BufferError, keeps st3.mm intact for retry, and closes cleanly on retry
    st3 = sm.SafetensorsMmap(str(st_path), clone=False, access=mmap.ACCESS_COPY, strict_close=True)
    assert st3.mm is not None
    raw_mm3 = st3.mm
    mv_hold3 = memoryview(st3.mm)
    try:
        with pytest.raises(BufferError):
            st3.close()
        assert st3.mm is raw_mm3 and not raw_mm3.closed
    finally:
        mv_hold3.release()
        st3.close()
    assert st3.mm is None and raw_mm3.closed

    # 3. Malformed headers & OOB bounds rejected cleanly without leaking fd
    trunc = tmp_path / "trunc.safetensors"
    trunc.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="truncated"):
        sm.SafetensorsMmap(str(trunc))

    non_dict = tmp_path / "nondict.safetensors"
    bad_hdr = b"[1, 2, 3]"
    non_dict.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 16)
    with pytest.raises(ValueError, match="dict"):
        sm.SafetensorsMmap(str(non_dict))

    oob = tmp_path / "oob.safetensors"
    oob_hdr = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode("utf-8")
    oob.write_bytes(struct.pack("<Q", len(oob_hdr)) + oob_hdr + b"\x00" * 8)
    with sm.SafetensorsMmap(str(oob)) as st_oob:
        with pytest.raises(ValueError, match="slice"):
            st_oob.get("w")


def test_atomic_write_bytes_text_json_and_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Atomic writers enforce mkstemp, fchmod mode, bare path, lstat preserve_mtime, ELOOP symlink guard, and BaseException cleanup."""
    import errno
    import stat
    import h3_core_io as io_mod

    # 1. Basic bytes + mode + fsync_dir + list JSON + trailing_newline
    out_b = tmp_path / "sub" / "secret.bin"
    io_mod.write_bytes_atomic(out_b, b"\x00\x01ok", mode=0o600, mkdir=True, fsync=True, fsync_dir=True)
    assert out_b.read_bytes() == b"\x00\x01ok"
    assert stat.S_IMODE(out_b.stat().st_mode) == 0o600
    assert list(out_b.parent.glob("*.tmp")) == []

    out_t = tmp_path / "hello.txt"
    io_mod.write_text_atomic(out_t, "hello\n", mode=0o640)
    assert out_t.read_text(encoding="utf-8") == "hello\n"
    assert stat.S_IMODE(out_t.stat().st_mode) == 0o640

    out_j = tmp_path / "items.json"
    io_mod.write_json_atomic(out_j, [1, {"a": 2}], indent=None, sort_keys=True, separators=(",", ":"), trailing_newline=True)
    assert out_j.read_text(encoding="utf-8") == '[1,{"a":2}]\n'

    # 2. Bare filename (no directory component) resolves safely via abspath
    monkeypatch.chdir(tmp_path)
    io_mod.write_text_atomic("bare_name.txt", "bare-ok")
    assert (tmp_path / "bare_name.txt").read_text(encoding="utf-8") == "bare-ok"

    # 3. preserve_mtime=True preserves existing st_mtime_ns via lstat + utime(fd)
    mt_target = tmp_path / "keep_mtime.json"
    mt_target.write_text('{"v": 1}', encoding="utf-8")
    pinned_ns = 1_700_000_000_123_456_000
    os.utime(mt_target, ns=(pinned_ns, pinned_ns))
    orig_ns = os.lstat(mt_target).st_mtime_ns
    io_mod.write_json_atomic(mt_target, {"v": 2}, preserve_mtime=True)
    assert json.loads(mt_target.read_text(encoding="utf-8")) == {"v": 2}
    assert os.lstat(mt_target).st_mtime_ns == orig_ns

    # 4. reject_symlink=True rejects symlink destination and symlink parent with ELOOP, leaving zero .tmp files
    real_dst = tmp_path / "real_dst.txt"
    real_dst.write_text("original", encoding="utf-8")
    sym_dst = tmp_path / "sym_dst.txt"
    sym_dst.symlink_to(real_dst)
    with pytest.raises(OSError) as exc_dst:
        io_mod.write_text_atomic(sym_dst, "pwn", reject_symlink=True)
    assert exc_dst.value.errno == errno.ELOOP
    assert real_dst.read_text(encoding="utf-8") == "original"

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(OSError) as exc_dir:
        io_mod.write_text_atomic(sym_dir / "x.txt", "pwn", reject_symlink=True)
    assert exc_dir.value.errno == errno.ELOOP
    assert list(real_dir.iterdir()) == []
    assert [p for p in tmp_path.iterdir() if ".tmp" in p.name] == []

    # 5. BaseException mid-replace unlinks temp file without corrupting destination
    keep = tmp_path / "keep.txt"
    keep.write_text("safe", encoding="utf-8")
    orig_replace = os.replace

    def _boom_replace(src, dst):
        raise KeyboardInterrupt("simulated crash before replace")

    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(KeyboardInterrupt):
        io_mod.write_text_atomic(keep, "corrupted")
    monkeypatch.setattr(os, "replace", orig_replace)
    assert keep.read_text(encoding="utf-8") == "safe"
    assert [p for p in tmp_path.iterdir() if ".tmp" in p.name] == []


def test_ffprobe_json_contract_and_check_output_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """ffprobe_json passes -v error -of json + stdin=DEVNULL, honors check_output_fn, and raises CalledProcessError with stderr."""
    import subprocess
    import h3_core_io as io_mod

    seen_run: list[tuple[list[str], dict]] = []

    def _fake_run(cmd, **kw):
        seen_run.append((list(cmd), dict(kw)))
        return subprocess.CompletedProcess(cmd, 0, stdout='{"streams": [{"width": 1280}]}', stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    res = io_mod.ffprobe_json(
        "/tmp/fake.mp4",
        select_streams="v:0",
        show_entries="stream=width,height",
        timeout_s=12.5,
    )
    assert res == {"streams": [{"width": 1280}]}
    cmd, kw = seen_run[-1]
    assert cmd[0] == "ffprobe" and "-v" in cmd and "error" in cmd and "-of" in cmd and "json" in cmd
    assert "-select_streams" in cmd and "v:0" in cmd and "-show_entries" in cmd and "stream=width,height" in cmd
    assert kw.get("stdin") == subprocess.DEVNULL and kw.get("timeout") == 12.5

    # Non-zero exit raises CalledProcessError preserving stderr
    def _fail_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="moov atom not found")

    monkeypatch.setattr(subprocess, "run", _fail_run)
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        io_mod.ffprobe_json("/tmp/bad.mp4")
    assert "moov atom not found" in str(exc_info.value.stderr)

    # Non-dict JSON rejected
    def _list_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout="[1, 2]", stderr="")

    monkeypatch.setattr(subprocess, "run", _list_run)
    with pytest.raises(ValueError):
        io_mod.ffprobe_json("/tmp/list.mp4")

    # check_output_fn hook receives text=True, stdin=DEVNULL, timeout=timeout_s and handles bytes output defensively
    seen_co: list[tuple[list[str], dict]] = []

    def _fake_co(cmd, **kw):
        seen_co.append((list(cmd), dict(kw)))
        return b'{"format": {"duration": "3.5"}}'

    res_co = io_mod.ffprobe_json("/tmp/fake.mp4", show_format=True, timeout_s=9.0, check_output_fn=_fake_co)
    assert res_co == {"format": {"duration": "3.5"}}
    assert seen_co[-1][1] == {"stdin": subprocess.DEVNULL, "text": True, "timeout": 9.0}


def test_saudit_core_io_vuln1_vuln3_vuln5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """/saudit VULN-1/3/5 red-first repros: ancestor symlink ELOOP, ffprobe -- option terminator, shared 0o644 mode."""
    import errno
    import stat
    import subprocess
    import h3_core_io as io_mod

    # VULN-1: ancestor symlink above parent MUST raise ELOOP and never create subdir/file inside victim
    victim = tmp_path / "victim"
    victim.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    (work / "lnk").symlink_to(victim)
    with pytest.raises(OSError) as exc_anc:
        io_mod.write_bytes_atomic(work / "lnk" / "sub" / "f.json", b"pwn", mkdir=True, reject_symlink=True)
    assert exc_anc.value.errno == errno.ELOOP
    assert not (victim / "sub").exists()

    # VULN-1b: existing subdir under ancestor symlink with mkdir=False MUST also raise ELOOP
    (victim / "existing").mkdir()
    with pytest.raises(OSError) as exc_anc2:
        io_mod.write_bytes_atomic(work / "lnk" / "existing" / "f.json", b"pwn", mkdir=False, reject_symlink=True)
    assert exc_anc2.value.errno == errno.ELOOP
    assert not (victim / "existing" / "f.json").exists()

    # VULN-3: ffprobe_json inserts '--' before path so '-'-prefixed filenames cannot inject ffprobe options
    seen_cmd: list[list[str]] = []

    def _cap_run(cmd, **kw):
        seen_cmd.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout='{"streams": []}', stderr="")

    monkeypatch.setattr(subprocess, "run", _cap_run)
    io_mod.ffprobe_json(Path("-sample.mp4"), show_streams=True)
    assert seen_cmd[-1][-2:] == ["--", "-sample.mp4"]

    # VULN-5: SHARED_FILE_MODE constant exists and explicit mode=SHARED_FILE_MODE produces 0o644
    assert getattr(io_mod, "SHARED_FILE_MODE", None) == 0o644
    shared_p = tmp_path / "shared_report.json"
    io_mod.write_json_atomic(shared_p, {"ok": True}, mode=io_mod.SHARED_FILE_MODE)
    assert stat.S_IMODE(shared_p.stat().st_mode) == 0o644


def test_polish_ffprobe_count_packets_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 1 red-first: ffprobe_json(count_packets=True) appends -count_packets before --."""
    import subprocess
    import h3_core_io as io_mod

    seen: list[list[str]] = []

    def _cap_run(cmd, **kw):
        seen.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout='{"streams": [{"nb_read_packets": "141"}]}', stderr="")

    monkeypatch.setattr(subprocess, "run", _cap_run)
    res = io_mod.ffprobe_json(
        Path("-dash.mp4"),
        select_streams="v:0",
        show_entries="stream=nb_read_packets",
        count_packets=True,
        timeout_s=15.0,
    )
    assert res == {"streams": [{"nb_read_packets": "141"}]}
    cmd = seen[-1]
    assert "-count_packets" in cmd
    assert cmd.index("-count_packets") < cmd.index("--")
    assert cmd[-2:] == ["--", "-dash.mp4"]


def test_polish_safetensors_header_and_qwen_mmap_subclass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 1 red-first: read_safetensors_header validates bounds & h3_qwen3vl_card2.MmapSafetensors subclasses SafetensorsMmap."""
    import json
    import struct
    import types

    torch = pytest.importorskip("torch")
    import h3_safetensors_mmap as st_mmap

    # Build a tiny valid safetensors file
    tensor_bytes = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32).numpy().tobytes()
    hdr_obj = {"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, len(tensor_bytes)]}}
    hdr_raw = json.dumps(hdr_obj).encode("utf-8")
    valid_p = tmp_path / "ok.safetensors"
    valid_p.write_bytes(struct.pack("<Q", len(hdr_raw)) + hdr_raw + tensor_bytes)

    parsed = st_mmap.read_safetensors_header(str(valid_p))
    assert parsed == hdr_obj

    # Invalid headers: truncated, 0-length, oversized, non-dict JSON
    trunc_p = tmp_path / "trunc.safetensors"
    trunc_p.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="truncated"):
        st_mmap.read_safetensors_header(str(trunc_p))

    zero_p = tmp_path / "zero.safetensors"
    zero_p.write_bytes(struct.pack("<Q", 0))
    with pytest.raises(ValueError, match="invalid safetensors header size"):
        st_mmap.read_safetensors_header(str(zero_p))

    list_raw = b"[1, 2, 3]"
    list_p = tmp_path / "list.safetensors"
    list_p.write_bytes(struct.pack("<Q", len(list_raw)) + list_raw)
    with pytest.raises(ValueError, match="expected dict"):
        st_mmap.read_safetensors_header(str(list_p))

    # Verify h3_qwen3vl_card2.MmapSafetensors subclasses SafetensorsMmap cleanly (stub missing ttnn/transformers only)
    preloaded_q2 = "h3_qwen3vl_card2" in sys.modules
    stubbed = False
    try:
        import ttnn  # noqa: F401
    except Exception:
        stubbed = True
        fake_ttnn = types.ModuleType("ttnn")
        fake_ttnn.bfloat8_b = object()
        fake_ttnn.bfloat16 = object()
        fake_ttnn.float32 = object()
        monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    try:
        from transformers import Qwen2Tokenizer  # noqa: F401
    except Exception:
        stubbed = True
        fake_tr = types.ModuleType("transformers")
        fake_tr.Qwen2Tokenizer = object
        monkeypatch.setitem(sys.modules, "transformers", fake_tr)
    try:
        import h3_qwen3vl_card2 as q2

        assert issubclass(q2.MmapSafetensors, st_mmap.SafetensorsMmap)
        with q2.MmapSafetensors(str(valid_p)) as reader:
            assert reader.header == hdr_obj
            assert reader._data_offset == st_mmap.ST_HDR_BYTES + len(hdr_raw)
            t = reader.get("w")
            assert t.shape == (2, 2) and float(t[0, 0].item()) == 1.0
    finally:
        if stubbed and not preloaded_q2:
            sys.modules.pop("h3_qwen3vl_card2", None)


def test_saudit_upscale_clip_rejects_none_tp_and_dit_mode(tmp_path: Path, monkeypatch) -> None:
    """/saudit VULN-4 red-first: upscale_clip must reject tp=None and dit_mode=None with UpscaleError before I/O."""
    import h3_upscale as up

    clip = tmp_path / "c.mp4"
    out = tmp_path / "o.mp4"
    clip.write_bytes(b"x")
    meta = {"width": 640, "height": 360, "frames": 17, "fps": 24.0, "has_audio": False}
    monkeypatch.setattr(up, "probe_video_meta", lambda _p: meta)

    with pytest.raises(up.UpscaleError, match="tp"):
        up.upscale_clip(clip, out, backend="filmic-2k", tp=None, dry_run=True)  # type: ignore[arg-type]
    with pytest.raises(up.UpscaleError, match="dit_mode"):
        up.upscale_clip(clip, out, backend="filmic-2k", dit_mode=None, dry_run=True)  # type: ignore[arg-type]


def test_saudit_h6_runtime_init_cleanup_and_ready_lock_release(tmp_path: Path, monkeypatch) -> None:
    """/saudit VULN-5 & VULN-6 red-first: _H6ServerRuntime.__init__ closes eng on failure; ready writes never hold ready_info_lock."""
    import argparse
    import importlib
    import types

    preloaded = {k: (k in sys.modules) for k in ("torch", "h6_stack_fast", "h7_vae_enc_fast", "h7_vae_fast", "h6_server_fast")}
    stubbed_names: list[str] = []
    if not preloaded["torch"]:
        try:
            import torch  # noqa: F401
        except Exception:
            fake_torch = types.ModuleType("torch")
            fake_torch.dtype = object
            for _dt in ("float32", "float16", "bfloat16", "int64", "int32", "int16", "int8", "uint8", "bool"):
                setattr(fake_torch, _dt, _dt)
            monkeypatch.setitem(sys.modules, "torch", fake_torch)
            stubbed_names.append("torch")
    for mod_name, attrs in (
        ("h6_stack_fast", {"CTX_CACHE_MAX": 4, "DEFAULT_RS_NUM_LINKS": 2, "ONCARD_MODES": ("both",), "PROFILES": ("pristine", "bfp8_sparse"), "H3FastStack": object}),
        ("h7_vae_enc_fast", {"H3FastVAEEncoder": object}),
        ("h7_vae_fast", {"H3FastVAEDecoder": object}),
    ):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            for k, v in attrs.items():
                setattr(m, k, v)
            monkeypatch.setitem(sys.modules, mod_name, m)
            stubbed_names.append(mod_name)
    try:
        h6 = importlib.import_module("h6_server_fast")

        closed_flags: list[bool] = []

        class _FakeEng:
            def __init__(self, ckpt, **_kw):
                self.ckpt = ckpt
                self.profile = "pristine"
                self.late_refine_sigma = 0.0
                self.late_refine_mode = "pristine"
                self.lora = None
                self.wire = "bf16"
                self.oc_level = "both"
                self.tr_w = True
                self.mesh = None
                self.rs_num_links = 2

            def preload_alt_ckpt(self, _p):
                raise OSError("disk read failed")

            def set_profile(self, want, **_kw):
                self.profile = want

            def switch_ckpt(self, target_path):
                self.ckpt = target_path
                return {"ok": True, "ckpt": target_path}

            def set_lora(self, _path, _scale, **_kw):
                return {"ok": True}

            def dram_free_mib(self):
                return 1000.0

            def close(self):
                closed_flags.append(True)

        monkeypatch.setattr(h6, "H3FastStack", _FakeEng)
        monkeypatch.setattr(h6, "_resolve_switch_ckpt_path", lambda target, _base: str(target))

        def _mk_args(**over):
            d = dict(
                ckpt=str(tmp_path / "base.safetensors"),
                alt_ckpt=None,
                vae_ckpt=str(tmp_path / "vae.safetensors"),
                sock=str(tmp_path / "h6.sock"),
                ready=str(tmp_path / "h6.ready"),
                stats=str(tmp_path / "h6.stats"),
                profile="pristine",
                oncard="both",
                tp=4,
                blocks=50,
                num_links=2,
                sdpa_q_chunk=None,
                sdpa_k_chunk=None,
                no_vae=True,
                no_vae_enc=True,
                heartbeat=None,
                heartbeat_timeout=60.0,
                heartbeat_grace=60.0,
                qwen3vl_ckpt=None,
                qwen3vl_tokenizer_dir="",
                qwen3vl_host="127.0.0.1",
                qwen3vl_port=0,
                qwen3vl_vit_device="auto",
                qwen3vl_fused_add_rmsnorm=False,
                qwen3vl_no_fused_gqa=False,
                flux3_model_dir=None,
                flux3_pup_dir=None,
                flux3_host="127.0.0.1",
                flux3_port=0,
                flux3_no_pup=True,
                flux3_warmup=False,
                flux3_bfp4_pup=False,
                flux3_no_trace=True,
                image_ckpt=None,
                image_vae_ckpt="",
                image_host="127.0.0.1",
                image_port=0,
                dit_ram_swap=False,
                warmup_h3_shapes=False,
                warmup_extended=False,
                lora=None,
                lora_scale=1.0,
                trace_region_bytes=0,
                cpu_threads=None,
            )
            d.update(over)
            return argparse.Namespace(**d)

        # 1. VULN-5: preload_alt_ckpt failure must close opened H3FastStack (eng)
        with pytest.raises(OSError, match="disk read failed"):
            h6._H6ServerRuntime(_mk_args(alt_ckpt="alt.safetensors"), [False])
        assert closed_flags == [True], "VULN-5: eng.close() was not called when __init__ failed after H3FastStack()"

        # 2. VULN-6: _atomic_write_json must NOT be invoked while ready_info_lock is held
        rt = h6._H6ServerRuntime(_mk_args(), [False])
        lock_states: list[bool] = []
        monkeypatch.setattr(h6, "_atomic_write_json", lambda *_a, **_kw: lock_states.append(rt.ready_info_lock.locked()))
        monkeypatch.setattr(h6, "_send", lambda *_a, **_kw: None)
        monkeypatch.setattr(h6, "parse_lora_dirs", lambda: [])
        monkeypatch.setattr(h6, "resolve_allowed_lora_path", lambda *_a, **_kw: ("", ""))

        rt._dispatch_client_op(None, {"op": "set_profile", "profile": "bfp8_sparse"}, b"", 0.0, 0.0)  # type: ignore[arg-type]
        rt._op_switch_ckpt(None, {"target": "other.safetensors"})  # type: ignore[arg-type]
        rt._op_set_lora(None, {"lora": "", "scale": 1.0})  # type: ignore[arg-type]
        assert lock_states == [False, False, False], f"VULN-6: ready_info_lock held across disk fsync: {lock_states}"
    finally:
        if stubbed_names and not preloaded["h6_server_fast"]:
            sys.modules.pop("h6_server_fast", None)



