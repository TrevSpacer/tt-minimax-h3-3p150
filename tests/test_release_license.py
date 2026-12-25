# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Release license and metadata consistency verification tests."""
from __future__ import annotations

import py_compile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_AUTHOR = "TrevSpacer"
EXPECTED_REPO_URL = "https://github.com/TrevSpacer/tt-minimax-h3-3p150"
EXPECTED_LICENSE_URL = f"{EXPECTED_REPO_URL}/blob/main/LICENSE"
LICENSE_SPDX_ID = "Apache-2.0"
OLD_LICENSE_ID = "NoAnthropic"
SOURCE_HEADER_SUFFIXES = frozenset({".py", ".cpp", ".hpp", ".h", ".sh", ".rs"})
ATTRIBUTION_FILES = ("LICENSE", "NOTICE", "CITATION.cff", "README.md", "pyproject.toml")


def test_attribution_files_present() -> None:
    for rel in ATTRIBUTION_FILES:
        path = REPO_ROOT / rel
        assert path.is_file(), f"Missing {rel}"
        assert EXPECTED_AUTHOR in path.read_text(encoding="utf-8")


def test_license_is_apache_and_metadata_consistent() -> None:
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    normalized_license = " ".join(license_text.split())
    assert "Apache License Version 2.0, January 2004" in normalized_license
    assert "END OF TERMS AND CONDITIONS" in normalized_license
    assert "Anthropic" not in license_text

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = { file = "LICENSE" }' in pyproject_text
    assert '"License :: OSI Approved :: Apache Software License"' in pyproject_text

    citation_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "license: Apache-2.0" in citation_text

    notice_text = " ".join((REPO_ROOT / "NOTICE").read_text(encoding="utf-8").split())
    assert "licensed under the Apache License, Version 2.0" in notice_text

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "[Apache-2.0](LICENSE)" in readme_text

    hf_bundle = REPO_ROOT / "community" / "hf-bundle"
    hf_readme = (hf_bundle / "README.md").read_text(encoding="utf-8")
    assert "license: apache-2.0" in hf_readme
    hf_yaml = (hf_bundle / "tt-model.yaml").read_text(encoding="utf-8")
    assert f"license: {LICENSE_SPDX_ID}" in hf_yaml
    assert f"license_url: {EXPECTED_LICENSE_URL}" in hf_yaml

    for text in (notice_text, readme_text, pyproject_text, citation_text, hf_readme, hf_yaml):
        assert OLD_LICENSE_ID not in text

    for src_path in sorted(REPO_ROOT.rglob("*")):
        if ".git" in src_path.parts or "target" in src_path.parts or not src_path.is_file():
            continue
        if src_path.suffix not in SOURCE_HEADER_SUFFIXES:
            continue
        head = "\n".join(src_path.read_text(encoding="utf-8", errors="ignore").splitlines()[:6])
        assert f"SPDX-License-Identifier: {LICENSE_SPDX_ID}" in head, (
            f"Missing SPDX header in {src_path.relative_to(REPO_ROOT)}"
        )
        if src_path.suffix == ".py":
            py_compile.compile(str(src_path), doraise=True)
