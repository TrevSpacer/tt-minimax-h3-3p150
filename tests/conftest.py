# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "tt_minimax_h3", ROOT / "comfyui", ROOT):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)
