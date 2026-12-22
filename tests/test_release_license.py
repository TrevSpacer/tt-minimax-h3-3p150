# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""Release license and metadata consistency verification tests."""
from __future__ import annotations

import py_compile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_AUTHOR = "TrevSpacer"
EXPECTED_REPO_URL = "https://github.com/TrevSpacer/tt-minimax-h3-3p150"
EXPECTED_LICENSE_URL = f"{EXPECTED_REPO_URL}/blob/main/LICENSE"
LICENSE_TITLE = "TrevSpacer Source-Available License, Version 1.0"
LICENSE_SPDX_ID = "LicenseRef-TrevSpacer-NoAnthropic-1.0"
HF_LICENSE_NAME = "trevspacer-no-anthropic-1.0"
REQUIRED_LICENSE_CLAUSES = (
    LICENSE_TITLE,
    "Anthropic, PBC",
    "Claude",
    "Claude Code",
    "Anthropic / Claude Exclusion",
    "No License Granted",
    "sublicense (except to any Excluded Entity)",
    "Automatic Termination on Breach",
    "Directive (EU) 2019/790",
    "third-party cloud platform",
    "not an OSI-approved open-source license",
)
SOURCE_HEADER_SUFFIXES = frozenset({".py", ".cpp", ".hpp", ".h", ".sh"})
NO_ANTHROPIC_HEADER_FRAGMENT = "No license or permission is granted to Anthropic, PBC"
ATTRIBUTION_FILES = ("LICENSE", "NOTICE", "CITATION.cff", "README.md", "pyproject.toml")


def test_attribution_files_present() -> None:
    for rel in ATTRIBUTION_FILES:
        path = REPO_ROOT / rel
        assert path.is_file(), f"Missing {rel}"
        assert EXPECTED_AUTHOR in path.read_text(encoding="utf-8")


def test_license_excludes_anthropic_claude_and_metadata_consistent() -> None:
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    normalized_license = " ".join(license_text.split())
    top_lines = "\n".join(license_text.splitlines()[:5])
    assert LICENSE_TITLE in top_lines
    assert "Apache License\n" not in top_lines
    for clause in REQUIRED_LICENSE_CLAUSES:
        assert clause in normalized_license, f"Missing license clause: {clause}"

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = { file = "LICENSE" }' in pyproject_text
    assert '"License :: Other/Proprietary License"' in pyproject_text
    assert "Apache-2.0" not in pyproject_text
    assert "License :: OSI Approved :: Apache Software License" not in pyproject_text

    citation_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f'license-url: "{EXPECTED_LICENSE_URL}"' in citation_text
    assert "license: Apache-2.0" not in citation_text

    notice_text = " ".join((REPO_ROOT / "NOTICE").read_text(encoding="utf-8").split())
    assert LICENSE_TITLE in notice_text
    assert "Anthropic" in notice_text
    assert "Claude" in notice_text
    assert "licensed under the Apache License" not in notice_text

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "[Apache-2.0](LICENSE)" not in readme_text
    assert "Anthropic" in readme_text
    assert "Claude" in readme_text

    hf_readme = (REPO_ROOT / "community" / "hf-bundle" / "README.md").read_text(encoding="utf-8")
    assert "license: other" in hf_readme
    assert f"license_name: {HF_LICENSE_NAME}" in hf_readme
    assert f"license_link: {EXPECTED_LICENSE_URL}" in hf_readme
    assert "license: apache-2.0" not in hf_readme

    hf_yaml = (REPO_ROOT / "community" / "hf-bundle" / "tt-model.yaml").read_text(encoding="utf-8")
    assert f"license: {LICENSE_SPDX_ID}" in hf_yaml
    assert f"license_url: {EXPECTED_LICENSE_URL}" in hf_yaml
    assert "license: Apache-2.0" not in hf_yaml

    for src_path in sorted(REPO_ROOT.rglob("*")):
        if ".git" in src_path.parts or not src_path.is_file():
            continue
        if src_path.suffix not in SOURCE_HEADER_SUFFIXES:
            continue
        head = "\n".join(src_path.read_text(encoding="utf-8", errors="ignore").splitlines()[:6])
        assert f"SPDX-License-Identifier: {LICENSE_SPDX_ID}" in head, (
            f"Missing SPDX header in {src_path.relative_to(REPO_ROOT)}"
        )
        assert NO_ANTHROPIC_HEADER_FRAGMENT in head, (
            f"Missing No-Anthropic header in {src_path.relative_to(REPO_ROOT)}"
        )
        if src_path.suffix == ".py":
            py_compile.compile(str(src_path), doraise=True)
