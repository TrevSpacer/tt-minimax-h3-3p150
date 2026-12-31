#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Card-free unit tests for MinimaxH3/tools/h3_seedvr2_kernels.py."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import h3_seedvr2_kernels as ks  # noqa: E402


def test_partition_work_units_covers_exact_range() -> None:
    for total in (0, 1, 17, 110, 111, 2048, 63360):
        parts = ks.partition_work_units(total, 110)
        assert len(parts) == 110
        assert sum(cnt for _st, cnt in parts) == total
        cursor = 0
        counts = []
        for st, cnt in parts:
            assert st == cursor
            cursor += cnt
            counts.append(cnt)
        assert max(counts) - min(counts) <= 1
    with pytest.raises(ks.SeedVR2KernelError):
        ks.partition_work_units(-1, 110)
    with pytest.raises(ks.SeedVR2KernelError):
        ks.partition_work_units(10, 0)


def test_compute_gn_affine_from_partials_f64_matches_exact_groupnorm() -> None:
    rng = np.random.default_rng(42)
    t_sz, hw, c_sz, num_groups = 4, 256, 128, 32
    eps = 1e-6
    x = rng.standard_normal((t_sz, hw, c_sz), dtype=np.float32) * 3.0 + 1.25
    gamma = rng.standard_normal(c_sz, dtype=np.float32) * 0.5 + 1.0
    beta = rng.standard_normal(c_sz, dtype=np.float32) * 0.25

    # Split hw across 11 cores unevenly to mimic 110-core partial reduction
    ncores = 11
    parts = ks.partition_work_units(hw, ncores)
    partials = np.zeros((ncores, t_sz, 2, c_sz), dtype=np.float32)
    for cid, (st, cnt) in enumerate(parts):
        if cnt == 0:
            continue
        sl = x[:, st : st + cnt, :].astype(np.float64)
        partials[cid, :, 0, :] = sl.sum(axis=1)
        partials[cid, :, 1, :] = (sl * sl).sum(axis=1)

    scale_c, shift_c = ks.compute_gn_affine_from_partials_f64(
        partials, gamma, beta, num_groups=num_groups, hw=hw, eps=eps
    )
    y_got = x * scale_c[:, None, :] + shift_c[:, None, :]

    # Reference exact float64 GroupNorm per frame
    cpg = c_sz // num_groups
    xg = x.astype(np.float64).reshape(t_sz, hw, num_groups, cpg)
    mean = xg.mean(axis=(1, 3), keepdims=True)
    var = xg.var(axis=(1, 3), keepdims=True)
    y_ref = ((xg - mean) / np.sqrt(var + eps)).reshape(t_sz, hw, c_sz)
    y_ref = (y_ref * gamma.astype(np.float64)[None, None, :] + beta.astype(np.float64)[None, None, :]).astype(np.float32)

    max_abs = float(np.max(np.abs(y_got - y_ref)))
    assert max_abs < 1e-5, f"GroupNorm affine mismatch: max_abs={max_abs}"


def test_ensure_seedvr2_kernel_files_writes_and_rejects_symlinks(tmp_path: Path) -> None:
    kdir = tmp_path / "kcache"
    paths = ks.ensure_seedvr2_kernel_files(kdir)
    assert len(paths) == 9
    for fname, fpath in paths.items():
        p = Path(fpath)
        assert p.is_file()
        assert not p.is_symlink()
        assert "kernel_main" in p.read_text(encoding="utf-8")

    # Symlink directory must be refused
    sym_dir = tmp_path / "sym_dir"
    os.symlink(kdir, sym_dir)
    with pytest.raises(ks.SeedVR2KernelError):
        ks.ensure_seedvr2_kernel_files(sym_dir)

    # Symlink file inside directory must be refused
    bad_dir = tmp_path / "bad_dir"
    bad_dir.mkdir()
    target = tmp_path / "outside.cpp"
    target.write_text("x", encoding="utf-8")
    os.symlink(target, bad_dir / "seedvr_vae_gn_stats_reader.cpp")
    with pytest.raises(ks.SeedVR2KernelError):
        ks.ensure_seedvr2_kernel_files(bad_dir)


def test_vae_kernel_can_run_geometry_guard() -> None:
    inst = object.__new__(ks.SeedVRVAEBlackholeKernels)
    assert inst.can_run(4, 1056, 1920, 128, 32)
    assert inst.can_run(4, 1056, 1920, 256, 32)
    assert inst.can_run(4, 528, 960, 512, 32)
    assert inst.can_run(1, 264, 480, 512, 32)
    assert not inst.can_run(4, 1056, 1920, 32, 32)  # C=32 unsupported
    assert not inst.can_run(4, 1056, 1920, 64, 32)  # C=64 unsupported
    assert not inst.can_run(0, 1056, 1920, 128, 32)  # T=0
    assert not inst.can_run(4, 3, 5, 128, 32)  # HW % 32 != 0


def test_dit_kernel_cpp_guards_unused_mode_cbs() -> None:
    # Ensure MODE==1 never passes unallocated cb_out_x to hw_startup or writer get_tile_size
    assert "(MODE == 1) ? cb_out_h : cb_out_x" in ks._DIT_BIAS_ACMRMS_COMPUTE_CPP
    assert "if constexpr (MODE != 1)" in ks._DIT_BIAS_ACMRMS_WRITER_CPP
    assert "if constexpr (MODE != 2)" in ks._DIT_BIAS_ACMRMS_WRITER_CPP
    assert "if constexpr (MODE != 2) {\n        const uint32_t tb_fp32" in ks._DIT_BIAS_ACMRMS_READER_CPP


def test_saudit_vuln3_vuln5_active_cores_and_carry_shape_validation():
    """VULN-3 & VULN-5: stats buffer uses active_cores=min(ncores, n_trows) and carry_rm validates full (1,2,H,W,C) + layout."""
    src = Path(ks.__file__).read_text(encoding="utf-8")
    assert "active_cores = min(self.ncores, n_trows)" in src
    assert "(active_cores * t_sz * 2, c_sz)" in src
    assert ".reshape(active_cores, t_sz, 2, c_sz)" in src
    assert "exp_carry_shape = (1, CAUSAL_CARRY_FRAMES, h_sz, w_sz, c_sz)" in src
    # Verify small HW (n_trows=60 < 110 cores) only touches cores 0..59 and idle cores 60..109 get cnt=0
    parts = ks.partition_work_units(60, 110)
    assert all(cnt > 0 for _st, cnt in parts[:60])
    assert all(cnt == 0 for _st, cnt in parts[60:])


def test_wave4_f20_kernel_files_thread_unique_tmp_ancestor_symlink_and_mode_0700(tmp_path: Path) -> None:
    """Wave 4 (#58): thread-unique temp filenames, symlink ancestor refusal, and 0o700 mode on kernel root."""
    import inspect
    import stat

    # 1. Mode 0o700 enforced even if dir pre-existed with looser perms
    kdir = tmp_path / "kdir_perms"
    kdir.mkdir(mode=0o755)
    os.chmod(kdir, 0o755)
    paths = ks.ensure_seedvr2_kernel_files(kdir)
    assert len(paths) == 9
    assert stat.S_IMODE(kdir.stat().st_mode) == 0o700

    # 2. Symlink ancestor directory must be refused before mkdir
    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_parent)
    with pytest.raises(ks.SeedVR2KernelError, match="symlink"):
        ks.ensure_seedvr2_kernel_files(sym_parent / "nested" / "kcache")
    assert not (real_parent / "nested").exists()

    # 3. Temp filename incorporates pid + thread_ident + uuid nonce
    src = inspect.getsource(ks.ensure_seedvr2_kernel_files)
    assert "get_ident()" in src and "uuid" in src


