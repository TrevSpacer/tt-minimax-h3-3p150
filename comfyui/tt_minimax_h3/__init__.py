# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""TT MiniMax H3 3-Card Blackhole P150 ComfyUI custom-node pack and native workflow templates."""

from pathlib import Path

from .nodes import (
    NODE_CLASS_MAPPINGS as _ALL_NODES,
    NODE_DISPLAY_NAME_MAPPINGS as _ALL_DISPLAY,
    REMOTE_NODE_KEYS,
)

_HAS_LOCAL_CARD_NODES = (Path(__file__).resolve().parent.parent / "h3_3card_nodes.py").is_file()

if _HAS_LOCAL_CARD_NODES:
    NODE_CLASS_MAPPINGS = dict(_ALL_NODES)
    NODE_DISPLAY_NAME_MAPPINGS = dict(_ALL_DISPLAY)
else:
    NODE_CLASS_MAPPINGS = {k: _ALL_NODES[k] for k in REMOTE_NODE_KEYS}
    NODE_DISPLAY_NAME_MAPPINGS = {k: _ALL_DISPLAY[k] for k in REMOTE_NODE_KEYS}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
