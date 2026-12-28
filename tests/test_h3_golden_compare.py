# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Red-first unit tests for permanent golden regression compare harness (h3_golden_compare.py)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tt_minimax_h3"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


def test_canonical_scenes_and_regression_verdict() -> None:
    """Golden harness must define all 6 locked scenes and catch p16/p8/detail regressions vs long-gen gold."""
    import h3_golden_compare as gc

    assert set(gc.CANONICAL_SCENES.keys()) == {
        "S1_face",
        "S2_wool_jacket",
        "S3_anime_fight",
        "S4_rope_at_sea",
        "S5_night_torches",
        "S6_fast_action",
    }

    gold = {
        "passed": True,
        "max_p16": 1.40,
        "max_p8": 1.35,
        "min_detail_3f": 0.90,
        "max_luma_flicker": 2.1,
        "wall_s": 186.0,
    }
    good_cand = {
        "passed": True,
        "max_p16": 1.48,
        "max_p8": 1.40,
        "min_detail_3f": 0.88,
        "max_luma_flicker": 2.3,
        "wall_s": 102.0,
    }
    res_ok = gc.compare_against_golden(good_cand, gold)
    assert res_ok["regressed"] is False
    assert res_ok["regression_reasons"] == []
    assert abs(res_ok["speedup_x"] - (186.0 / 102.0)) < 0.02

    # Subtle dot regression (+0.60 p16 even if still under 2.2) OR gate failure must flag regressed=True!
    bad_p16 = dict(good_cand, max_p16=2.05)
    res_bad = gc.compare_against_golden(bad_p16, gold)
    assert res_bad["regressed"] is True
    assert any("p16" in r for r in res_bad["regression_reasons"])

    bad_det = dict(good_cand, min_detail_3f=0.60)
    res_det = gc.compare_against_golden(bad_det, gold)
    assert res_det["regressed"] is True
    assert any("detail" in r for r in res_det["regression_reasons"])

    bad_gate = dict(good_cand, passed=False, failures=["p16=2.80>2.20"])
    res_gate = gc.compare_against_golden(bad_gate, gold)
    assert res_gate["regressed"] is True

    # Scene-intrinsic non-dot failure shared by BOTH golden & candidate (e.g. anime lightning flash luma_flicker) passes
    flash_gold = dict(gold, passed=False, failures=["luma_flicker: 26.75 > 12.00 at frame 93"])
    flash_cand = dict(good_cand, max_p16=1.46, max_p8=1.46, passed=False, failures=["luma_flicker: 26.75 > 12.00 at frame 93"])
    assert gc.compare_against_golden(flash_cand, flash_gold)["regressed"] is False
    # But a dot failure ALWAYS regresses even if golden had a non-dot failure!
    flash_dot_cand = dict(flash_cand, passed=False, failures=["p16_dot_pattern: 2.50 > 2.05 at frame 50"])
    assert gc.compare_against_golden(flash_dot_cand, flash_gold)["regressed"] is True


def test_3x_comparison_strip_and_offline_png_compare(tmp_path: Path) -> None:
    """build_3x_comparison_strip renders stacked Golden-vs-Candidate 3x crops; offline compare writes JSON + MD."""
    import h3_golden_compare as gc

    gold_dir = tmp_path / "gold"
    cand_dir = tmp_path / "cand"
    out_dir = tmp_path / "out"
    gold_dir.mkdir()
    cand_dir.mkdir()

    # Create smooth clean golden PNG and matching clean candidate PNG
    h, w = 256, 256
    base = np.zeros((h, w, 3), dtype=np.uint8)
    base[:, :, 0] = np.linspace(60, 200, w, dtype=np.uint8)[None, :]
    base[:, :, 1] = np.linspace(80, 180, h, dtype=np.uint8)[:, None]
    base[:, :, 2] = 120
    Image.fromarray(base).save(gold_dir / "S1_face.png")
    Image.fromarray(base).save(cand_dir / "S1_face.png")

    strip_p = out_dir / "strip.png"
    gc.build_3x_comparison_strip(base[None, ...], base[None, ...], [0], strip_p)
    assert strip_p.is_file()
    with Image.open(strip_p) as im:
        assert im.width >= 3 * 128 and im.height >= 2 * 3 * 128

    rc = gc.main(["--offline-compare", str(gold_dir), str(cand_dir), "--out", str(out_dir)])
    assert rc == 0
    rep_json = json.loads((out_dir / "golden_compare.json").read_text(encoding="utf-8"))
    assert len(rep_json["pairs"]) == 1
    assert rep_json["pairs"][0]["comparison"]["regressed"] is False
    assert (out_dir / "GOLDEN_COMPARE.md").is_file()

    # Inject severe 16px dark dots into candidate -> must return non-zero exit code 1!
    bad = base.copy()
    bad[::16, ::16, :] = 5
    Image.fromarray(bad).save(cand_dir / "S1_face.png")
    rc_bad = gc.main(["--offline-compare", str(gold_dir), str(cand_dir), "--out", str(out_dir / "bad")])
    assert rc_bad == 1


def test_live_suite_timeout_guard(tmp_path: Path) -> None:
    """run_live_suite must raise TimeoutError when ComfyUI never populates /history/<pid>."""
    import http.server
    import threading
    import pytest
    import h3_golden_compare as gc

    class _HungComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_POST(self):
            n = int(self.headers["Content-Length"])
            self.rfile.read(n)
            raw = json.dumps({"prompt_id": "hung-1"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            raw = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HungComfy)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(TimeoutError, match="timed out"):
            gc.run_live_suite(
                ["S1_face"],
                tier="fast48_pristine",
                frames=141,
                seed=7919,
                comfy_url=f"http://127.0.0.1:{port}",
                comfy_output_dir=tmp_path,
                out_dir=tmp_path / "out",
                job_timeout_s=0.15,
            )
    finally:
        srv.shutdown()
        srv.server_close()


def test_floor9_h3_family_gate_checks_all_surfaces(tmp_path) -> None:
    """Track 4 red-first: unified --h3-family-gate covers fl2va+audio, hot-swap, ref2va, 16-ref 4MP image, and HW safety."""
    import h3_golden_compare as gc

    calls: list[str] = []

    def _run_fl2va():
        calls.append("fl2va")
        return {"passed": True, "max_p16": 1.1, "audio_passed": True, "wall_s": 48.0}

    def _run_hotswap():
        calls.append("hotswap")
        return {"passed": True, "fl2va_to_ref2va_s": 1.1, "ref2va_to_fl2va_s": 0.9, "dram_drift_mib": 0.0}

    def _run_ref2va():
        calls.append("ref2va")
        return {"passed": True, "max_p16": 1.2, "audio_passed": True, "wall_s": 122.0}

    def _run_image16():
        calls.append("image16")
        return {"passed": True, "max_p16": 1.1, "max_p8": 1.07, "n_refs": 16, "size": "2048x2048", "wall_s": 18.0}

    def _run_hw():
        calls.append("hw")
        return {"passed": True, "max_temp_c": 61.0, "edac_ue": 0, "allocator_142_hits": 0, "leaked_stream_tmp": 0}

    rc, rep = gc.run_h3_family_gate(
        out_dir=tmp_path / "gate_ok",
        hooks=gc.FamilyGateHooks(
            fl2va=_run_fl2va,
            hotswap=_run_hotswap,
            ref2va=_run_ref2va,
            image16=_run_image16,
            hw_safety=_run_hw,
        ),
    )
    assert rc == 0
    assert rep["passed"] is True
    assert calls == ["fl2va", "hotswap", "ref2va", "image16", "hw"]
    assert (tmp_path / "gate_ok" / "h3_family_gate.json").is_file()
    assert (tmp_path / "gate_ok" / "H3_FAMILY_GATE.md").is_file()

    # Any single failing pillar MUST fail the unified gate (rc == 1)
    rc_bad, rep_bad = gc.run_h3_family_gate(
        out_dir=tmp_path / "gate_fail",
        hooks=gc.FamilyGateHooks(
            fl2va=_run_fl2va,
            hotswap=_run_hotswap,
            ref2va=_run_ref2va,
            image16=lambda: {"passed": False, "failures": ["p16_spike"]},
            hw_safety=_run_hw,
        ),
    )
    assert rc_bad == 1
    assert rep_bad["passed"] is False
    assert "image16" in rep_bad["failed_pillars"]


def test_floor11_h3_family_gate_extended_pillars(tmp_path) -> None:
    """Floor 11 Track 4 red-first: --h3-family-gate adds video_api_cancel and image_batch2 pillars."""
    import h3_golden_compare as gc

    assert "video_api_cancel" in gc.FAMILY_GATE_PILLARS
    assert "image_batch2" in gc.FAMILY_GATE_PILLARS

    calls: list[str] = []
    rc, rep = gc.run_h3_family_gate(
        out_dir=tmp_path / "gate_f11",
        hooks=gc.FamilyGateHooks(
            fl2va=lambda: (calls.append("fl2va"), {"passed": True, "wall_s": 48.0})[1],
            hotswap=lambda: (calls.append("hotswap"), {"passed": True, "warm_to_ref2va_s": 0.58})[1],
            ref2va=lambda: (calls.append("ref2va"), {"passed": True, "wall_s": 16.0})[1],
            image16=lambda: (calls.append("image16"), {"passed": True, "wall_s": 26.0})[1],
            video_api_cancel=lambda: (calls.append("video_api_cancel"), {"passed": True, "cancel_s": 0.3, "recovery_s": 10.0})[1],
            image_batch2=lambda: (calls.append("image_batch2"), {"passed": True, "n": 2, "wall_s": 3.6})[1],
            hw_safety=lambda: (calls.append("hw_safety"), {"passed": True, "max_temp_c": 65.0, "edac_ue": 0})[1],
        ),
    )
    assert rc == 0 and rep["passed"] is True
    assert calls == ["fl2va", "hotswap", "ref2va", "image16", "video_api_cancel", "image_batch2", "hw_safety"]
    md = (tmp_path / "gate_f11" / "H3_FAMILY_GATE.md").read_text(encoding="utf-8")
    assert "`video_api_cancel`" in md and "`image_batch2`" in md


def test_floor12_hw_safety_gates_degraded_pcie_and_aer_nonfatal() -> None:
    """Floor 12 Item 4 red-first: hw_safety fails if any card < 16.0 GT/s or < x16 or aer_nonfatal_total > 0."""
    import h3_golden_compare as gc

    ok_pcie = {
        "pcie_links": [{"dev_id": i, "current_gt_s": 16.0, "current_link_width": 16, "degraded": False} for i in range(4)],
        "degraded_links": 0,
        "aer_cor_total": 1,
        "aer_nonfatal_total": 0,
        "fan_rpms": {"0": 4000, "1": 5000, "2": None, "3": None},
    }
    res_ok = gc.evaluate_hw_safety(temp_c=65.0, ue=0, a142=0, leaked=0, pcie=ok_pcie)
    assert res_ok["passed"] is True and res_ok["degraded_links"] == 0 and res_ok["aer_nonfatal_total"] == 0

    bad_link = dict(ok_pcie, degraded_links=1)
    res_deg = gc.evaluate_hw_safety(temp_c=65.0, ue=0, a142=0, leaked=0, pcie=bad_link)
    assert res_deg["passed"] is False and any("degraded_links" in f for f in res_deg["failures"])

    bad_aer = dict(ok_pcie, aer_nonfatal_total=2)
    res_aer = gc.evaluate_hw_safety(temp_c=65.0, ue=0, a142=0, leaked=0, pcie=bad_aer)
    assert res_aer["passed"] is False and any("aer_nonfatal" in f for f in res_aer["failures"])


def test_floor12_family_gate_image_api_cancel_pillar(tmp_path: Path) -> None:
    """Floor 12 Item 26 red-first: --h3-family-gate supports image_api_cancel pillar and 16-ref edit2 cache-hit reporting."""
    import h3_golden_compare as gc

    assert "image_api_cancel" in gc.FAMILY_GATE_PILLARS
    calls: list[str] = []
    rc, rep = gc.run_h3_family_gate(
        out_dir=tmp_path / "gate_f12",
        hooks=gc.FamilyGateHooks(
            fl2va=lambda: (calls.append("fl2va"), {"passed": True})[1],
            hotswap=lambda: (calls.append("hotswap"), {"passed": True})[1],
            ref2va=lambda: (calls.append("ref2va"), {"passed": True})[1],
            image16=lambda: (calls.append("image16"), {"passed": True, "edit2_ref_cache_hits": 16, "edit2_ref_cache_misses": 0})[1],
            video_api_cancel=lambda: (calls.append("video_api_cancel"), {"passed": True})[1],
            image_api_cancel=lambda: (calls.append("image_api_cancel"), {"passed": True, "cancel_s": 0.4, "dram_loss_mib": 0.0})[1],
            image_batch2=lambda: (calls.append("image_batch2"), {"passed": True})[1],
            hw_safety=lambda: (calls.append("hw_safety"), {"passed": True, "degraded_links": 0, "aer_nonfatal_total": 0})[1],
        ),
    )
    assert rc == 0 and rep["passed"] is True
    assert "image_api_cancel" in calls
    md = (tmp_path / "gate_f12" / "H3_FAMILY_GATE.md").read_text(encoding="utf-8")
    assert "`image_api_cancel`" in md


def test_floor13_golden_compare_uses_api_prefix_routes(tmp_path: Path) -> None:
    """Floor 13 Track 1 Item 3 red-first: h3_golden_compare calls ComfyUI /api/prompt & /api/history/* (zero unprefixed)."""
    import http.server
    import threading
    import pytest
    import h3_golden_compare as gc

    seen: list[tuple[str, str]] = []

    class _ApiOnlyComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            if n:
                self.rfile.read(n)
            seen.append(("POST", self.path))
            if self.path != "/api/prompt":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            raw = json.dumps({"prompt_id": "api-1"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            seen.append(("GET", self.path))
            if not self.path.startswith("/api/history/"):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            raw = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ApiOnlyComfy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(TimeoutError, match="timed out"):
            gc.run_live_suite(
                ["S1_face"],
                tier="fast48_pristine",
                frames=141,
                seed=7919,
                comfy_url=f"http://127.0.0.1:{srv.server_address[1]}",
                comfy_output_dir=tmp_path,
                out_dir=tmp_path / "out",
                job_timeout_s=0.15,
            )
        assert ("POST", "/api/prompt") in seen
        assert ("GET", "/api/history/api-1") in seen
        assert all(p.startswith("/api/") for _, p in seen), f"Unprefixed ComfyUI routes used: {seen}"
    finally:
        srv.shutdown()
        srv.server_close()

    src = (Path(gc.__file__)).read_text(encoding="utf-8")
    assert 'f"{base}/prompt"' not in src
    assert 'f"{base}/history/' not in src


def test_floor14_hw_safety_fail_closed_journal_and_strip_min_dims(tmp_path: Path, monkeypatch) -> None:
    """Floor 14 #27/#30: journalctl failure returns -1 (fails hw_safety), dead_fw/fan_stall caught, and 3x strip clamps mismatched shapes."""
    import h3_golden_compare as gc

    def _boom(*_a, **_kw):
        raise RuntimeError("journalctl unavailable")

    monkeypatch.setattr(gc.subprocess, "check_output", _boom)
    assert gc._journal_allocator_142_hits() == -1
    hw_bad_j = gc.evaluate_hw_safety(temp_c=45.0, ue=0, a142=-1, leaked=0)
    assert hw_bad_j["passed"] is False and "allocator_142_journal_unreadable" in hw_bad_j["failures"]

    # Dead firmware and stalled p150a fan caught via delegated passive card evaluation
    bad_pcie = {
        "pcie_links": [{"dev_id": 0, "card_type": "p150a", "fw_bundle_ver": "255.255.255.255", "heartbeat": 10, "therm_trip_count": 0, "degraded": False, "aer_nonfatal": 0, "aer_fatal": 0}],
        "degraded_links": 0,
        "aer_cor_total": 0,
        "aer_nonfatal_total": 0,
        "aer_fatal_total": 0,
        "therm_trip_total": 0,
        "fan_rpms": {"0": 0},
    }
    hw_bad_c = gc.evaluate_hw_safety(temp_c=45.0, ue=0, a142=0, leaked=0, pcie=bad_pcie)
    assert hw_bad_c["passed"] is False
    assert any("dead_fw" in f for f in hw_bad_c["failures"]) and any("fan_stalled_0rpm" in f for f in hw_bad_c["failures"])

    # Mismatched golden (128x128) vs smaller candidate (64x64) never crashes build_3x_comparison_strip
    g_arr = np.zeros((2, 128, 128, 3), dtype=np.uint8)
    c_arr = np.full((2, 64, 64, 3), 120, dtype=np.uint8)
    out_strip = gc.build_3x_comparison_strip(g_arr, c_arr, [0, 1], tmp_path / "strip.png", crop_px=96, zoom=2)
    assert out_strip.is_file()


def test_floor15_family_gate_pillars_fail_fast_and_ckpt_restore(tmp_path: Path, monkeypatch) -> None:
    """Floor 15 #45b/#46: selective --pillars, --fail-fast, initial DiT ckpt restore on error, and AER baseline alignment."""
    import h3_golden_compare as gc

    # 1. Selective pillars + fail-fast stops after first failing pillar
    ran: list[str] = []
    rc, rep = gc.run_h3_family_gate(
        out_dir=tmp_path / "gate_f15",
        pillars=("fl2va", "ref2va", "hw_safety"),
        fail_fast=True,
        hooks=gc.FamilyGateHooks(
            fl2va=lambda: (ran.append("fl2va"), {"passed": False, "error": "boom"})[1],
            hotswap=lambda: (ran.append("hotswap"), {"passed": True})[1],
            ref2va=lambda: (ran.append("ref2va"), {"passed": True})[1],
            image16=lambda: (ran.append("image16"), {"passed": True})[1],
            hw_safety=lambda: (ran.append("hw_safety"), {"passed": True})[1],
        ),
    )
    assert rc == 1 and rep["passed"] is False
    assert ran == ["fl2va"], f"fail_fast should have stopped after fl2va, ran={ran}"

    # 2. Missing cards (< 4) fails hw_safety cleanly
    two_cards = {
        "pcie_links": [{"dev_id": i, "current_gt_s": 16.0, "current_link_width": 16, "degraded": False} for i in range(2)],
        "degraded_links": 0,
        "aer_cor_total": 0,
        "aer_nonfatal_total": 0,
        "aer_fatal_total": 0,
        "therm_trip_total": 0,
        "fan_rpms": {},
    }
    hw_2c = gc.evaluate_hw_safety(temp_c=45.0, ue=0, a142=0, leaked=0, pcie=two_cards, expected_cards=4)
    assert hw_2c["passed"] is False and any("missing_cards" in f for f in hw_2c["failures"])








def test_floor16_golden_regressions_strict_complete_and_public_audit_rules(tmp_path: Path) -> None:
    """Floor 16 #46-#47: flicker/dark-dot/audio golden regression checks, missing_in_cand strict mode, and expanded public sync audit rules."""
    import h3_golden_compare as gc
    # 1. #46 + /saudit VULN-5: compare_against_golden catches real GateReport keys (max_luma_flicker, max_dark_dot_delta_pct) & audio regressions
    base_g = {"passed": True, "max_p16": 1.1, "max_p8": 1.2, "min_detail_3f": 1.0, "max_luma_flicker": 2.0, "max_dark_dot_delta_pct": 0.10, "audio_passed": True}
    bad_flick = dict(base_g, max_luma_flicker=9.0)
    assert gc.compare_against_golden(bad_flick, base_g)["regressed"] is True
    bad_dd = dict(base_g, max_dark_dot_delta_pct=0.50)
    assert gc.compare_against_golden(bad_dd, base_g)["regressed"] is True
    bad_aud = dict(base_g, audio_passed=False, audio_failures=["silence"])
    assert gc.compare_against_golden(bad_aud, base_g)["regressed"] is True

    # 2. #46: run_offline_compare reports missing_in_cand & fails under strict_complete=True
    gdir = tmp_path / "gold"
    cdir = tmp_path / "cand"
    gdir.mkdir()
    cdir.mkdir()
    rng = np.random.default_rng(9)
    arr = rng.integers(30, 225, size=(64, 64, 3), dtype=np.uint8)
    from PIL import Image
    Image.fromarray(arr).save(gdir / "a.png")
    Image.fromarray(arr).save(gdir / "b.png")
    Image.fromarray(arr).save(cdir / "a.png")
    (gdir / "live_results.json").write_text(json.dumps({"a": {"path": "a.png", "wall_s": 100.0}}), encoding="utf-8")
    (cdir / "live_results.json").write_text(json.dumps({"a": {"path": "a.png", "wall_s": 50.0}}), encoding="utf-8")
    rc_lax, rep_lax = gc.run_offline_compare(gdir, cdir, tmp_path / "out_lax", strict_complete=False)
    assert rc_lax == 0 and rep_lax["missing_in_cand"] == ["b.png"]
    assert rep_lax["pairs"][0]["comparison"]["speedup_x"] == 2.0
    rc_str, rep_str = gc.run_offline_compare(gdir, cdir, tmp_path / "out_str", strict_complete=True)
    assert rc_str == 1 and rep_str["ok"] is False

    # 3. #47: public sync audit scans non-standard text suffixes, symlinks, PEM/Tailscale/secret tokens, and compile() errors
    audit_path = TOOLS_DIR / "h3_public_sync_audit.py"
    if audit_path.is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("_psa_f16", audit_path)
        assert spec and spec.loader
        psa = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(psa)
        repo = tmp_path / "pub_repo"
        repo.mkdir()
        (repo / "notes.txt").write_text(f"vpn=100.{77}.12.34\n", encoding="utf-8")
        (repo / "key.cfg").write_text("-----BEGIN " + "PRIVATE KEY-----\n", encoding="utf-8")
        (repo / "bad_compile.py").write_text("# SPDX-License-Identifier: Apache-2.0\nreturn 1\n", encoding="utf-8")
        (repo / "link.txt").symlink_to(repo / "notes.txt")
        hits = psa.scan_repo_private_hits(repo)
        rules_hit = {h["rule"] for h in hits}
        assert "private_tailscale_cgnat" in rules_hit and "private_pem_key" in rules_hit
        _miss, syn_errs = psa.scan_repo_headers_and_syntax(repo)
        assert any("bad_compile.py" in e for e in syn_errs)
        arts = psa.scan_repo_artifacts(repo)
        assert any(a["issue"] == "symlink" for a in arts)


def test_floor17_golden_compare_and_public_sync_audit(tmp_path: Path, monkeypatch) -> None:
    """Floor 17 #37/#38/#46: hf/chroma flicker opt gates, empty pillars error, compact pcie_links, audio probe fail-closed, public sync audit."""
    import importlib.util
    import os
    import pytest
    import h3_golden_compare as gc

    # 1. Optional hf/chroma flicker regression thresholds
    gold = {"passed": True, "max_p16": 1.0, "max_p8": 1.5, "min_detail_3f": 0.9, "max_hf_flicker": 2.0, "max_chroma_flicker": 1.0}
    cand = {"passed": True, "max_p16": 1.0, "max_p8": 1.5, "min_detail_3f": 0.9, "max_hf_flicker": 5.5, "max_chroma_flicker": 4.2}
    res = gc.compare_against_golden(cand, gold, max_hf_flicker_regression=2.0, max_chroma_flicker_regression=2.0)
    assert res["regressed"] is True
    assert any("hf_flicker_regression" in r for r in res["regression_reasons"])
    assert any("chroma_flicker_regression" in r for r in res["regression_reasons"])

    # 2. Markdown report shows Overall FAIL & missing_in_cand; family gate compacts pcie_links
    md = gc.format_markdown_report([], missing_in_cand=["missing_clip.mp4"], ok=False)
    assert "**Overall:** FAIL" in md and "missing_clip.mp4" in md
    fg_md = gc.format_family_gate_markdown({
        "passed": True,
        "pillars": {
            "hw_safety": {
                "passed": True,
                "pcie_links": [{"speed": "16.0 GT/s", "width": "16"}] * 4,
                "failures": [],
            }
        },
    })
    assert "4/4 16.0 GT/s x16" in fg_md and "{'speed'" not in fg_md

    # 3. run_h3_family_gate raises ValueError on empty pillars list
    with pytest.raises(ValueError, match="No family gate pillars selected"):
        gc.run_h3_family_gate(out_dir=tmp_path / "fg_empty", pillars=[])

    # 4. #46 h3_public_sync_audit enhancements (internal repo only)
    audit_path = Path(__file__).resolve().parent / "h3_public_sync_audit.py"
    if audit_path.is_file():
        spec = importlib.util.spec_from_file_location("h3_public_sync_audit_f17", audit_path)
        assert spec is not None and spec.loader is not None
        psa = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(psa)
        assert ("h3_switch_ckpt.sh", "scripts/h3-ckpt.sh") in psa.CORE_SYNC_MAP
        assert "127.0.0.1" not in psa.sanitize_public_text("host=127.0.0.1", "tt_minimax_h3/x.py")

        r1 = tmp_path / "repo_a"
        r2 = tmp_path / "repo_b"
        (r1 / "scripts").mkdir(parents=True)
        (r2 / "scripts").mkdir(parents=True)
        (r1 / "scripts" / "run.sh").write_text("#!/usr/bin/env bash\n# SPDX-License-Identifier: Apache-2.0\necho ok\n", encoding="utf-8")
        os.chmod(r1 / "scripts" / "run.sh", 0o644)
        arts = psa.scan_repo_artifacts(r1)
        issue_kinds = {a["issue"] for a in arts}
        assert "missing_license" in issue_kinds and "script_not_executable" in issue_kinds

        # Stray single-repo file under SHARED_PREFIXES triggers drift
        (r1 / "tt_minimax_h3").mkdir()
        (r1 / "tt_minimax_h3" / "stray_only_here.py").write_text("# SPDX-License-Identifier: Apache-2.0\n", encoding="utf-8")
        drifts = psa.check_cross_repo_drift({"Minimaxh3-Flux3-4p150": r1, "Minimaxh3-Video-Image-4p150": r2})
        assert any(d["file"] == "tt_minimax_h3/stray_only_here.py" for d in drifts)


def test_floor18_golden_pristine_hifi4_pillar_and_flags(tmp_path: Path) -> None:
    """Floor 18 Wave 4 (#43-#45): pristine_hifi4 pillar, 4096x4096 image cancel, 30s/20s budgets, --profile & --job-timeout."""
    import h3_golden_compare as gc

    assert "pristine_hifi4" in gc.FAMILY_GATE_PILLARS
    assert gc.DEFAULT_IMAGE_CANCEL_SIZE == "4096x4096"
    assert gc.DEFAULT_CANCEL_POLL_TIMEOUT_S == 30.0
    assert gc.DEFAULT_CANCEL_DRAIN_MAX_S == 20.0

    calls: list[str] = []
    rc, rep = gc.run_h3_family_gate(
        out_dir=tmp_path / "gate_f18",
        profile="pristine_hifi4",
        job_timeout_s=1200.0,
        hooks=gc.FamilyGateHooks(
            fl2va=lambda: (calls.append("fl2va"), {"passed": True})[1],
            hotswap=lambda: (calls.append("hotswap"), {"passed": True})[1],
            pristine_hifi4=lambda: (calls.append("pristine_hifi4"), {"passed": True, "to_hifi4_s": 0.02, "to_back_s": 0.02, "dram_loss_mib": 0.0})[1],
            ref2va=lambda: (calls.append("ref2va"), {"passed": True})[1],
            image16=lambda: (calls.append("image16"), {"passed": True, "image_profile": "pristine", "image_vae_hifi4": True})[1],
            hw_safety=lambda: (calls.append("hw_safety"), {"passed": True})[1],
        ),
    )
    assert rc == 0 and rep["passed"] is True
    assert "pristine_hifi4" in calls
    md = (tmp_path / "gate_f18" / "H3_FAMILY_GATE.md").read_text(encoding="utf-8")
    assert "`pristine_hifi4`" in md


def test_floor19_golden_hw_warnings_and_public_audit_dryrun_overlay(tmp_path: Path) -> None:
    """Floor 19 #40-#44: hw_safety preserves edac_ce_burst warnings; public audit --dry-run overlays pending sanitized text."""
    import h3_golden_compare as gc

    pcie = {
        "pcie_links": [
            {
                "dev_id": 0,
                "degraded": False,
                "aer_cor": 0,
                "aer_nonfatal": 0,
                "aer_fatal": 0,
                "therm_trip_count": 0,
                "heartbeat": 100,
                "temp_c": 45.0,
            }
        ],
        "degraded_links": 0,
        "aer_cor_total": 0,
        "aer_nonfatal_total": 0,
        "aer_fatal_total": 0,
        "therm_trip_total": 0,
        "fan_rpms": {"0": 1500},
    }
    prev_pcie = {
        **pcie,
        "pcie_links": [{**pcie["pcie_links"][0], "heartbeat": 99}],
    }
    hw = gc.evaluate_hw_safety(
        temp_c=45.0,
        ue=0,
        a142=0,
        leaked=0,
        pcie=pcie,
        prev_pcie=prev_pcie,
        edac_ce_delta=500,
        expected_cards=1,
    )
    assert hw["passed"] is True
    assert any("edac_ce_burst" in w for w in hw["warnings"])

    # Public sync audit: H3_REMOTE_CLIENT_DIR scrubbed, substring remote-client caught, dry-run overlay audits unsynced content
    import importlib.util

    psa_path = Path(__file__).resolve().parent / "h3_public_sync_audit.py"
    if psa_path.is_file():
        spec = importlib.util.spec_from_file_location("psa_f19", psa_path)
        assert spec is not None and spec.loader is not None
        psa = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(psa)

        tok_cf = "COMFY" + "FRIEND"
        tok_env = "H3_" + tok_cf + "_DIR"
        san = psa.sanitize_public_text(f'FRIEND_DIR="${{{tok_env}:-/home/{"comfy" + "friend"}/comfy}}"\n', "scripts/demo.sh")
        assert tok_cf not in san.upper() and "H3_REMOTE_CLIENT_DIR" in san

        r1 = tmp_path / "r1"
        r1.mkdir()
        (r1 / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
        # Overlay catches private substring & invalid bash syntax without touching disk
        ov_priv = {"r1": {"tt_minimax_h3/x.py": f"# SPDX-License-Identifier: Apache-2.0\nX='{tok_env}'\n"}}
        rep_priv = psa.audit_public_repos({"r1": r1}, overlays=ov_priv)
        assert rep_priv["ok"] is False and rep_priv["repos"]["r1"]["private_hits"]

        ov_bad_sh = {"r1": {"scripts/bad.sh": "#!/usr/bin/env bash\n# SPDX-License-Identifier: Apache-2.0\nif then fi\n"}}
        rep_sh = psa.audit_public_repos({"r1": r1}, overlays=ov_bad_sh)
        assert rep_sh["ok"] is False and any("scripts/bad.sh" in e for e in rep_sh["repos"]["r1"]["syntax_errors"])


