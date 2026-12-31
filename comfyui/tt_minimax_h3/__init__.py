# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""TT MiniMax H3 3-Card Blackhole P150 ComfyUI custom-node pack and native workflow templates."""

from pathlib import Path

from .nodes import (
    NODE_CLASS_MAPPINGS as _ALL_NODES,
    NODE_DISPLAY_NAME_MAPPINGS as _ALL_DISPLAY,
    REMOTE_NODE_KEYS,
)

WEB_DIRECTORY = "./web"

_HAS_LOCAL_CARD_NODES = (Path(__file__).resolve().parent.parent / "h3_3card_nodes.py").is_file()

if _HAS_LOCAL_CARD_NODES:
    NODE_CLASS_MAPPINGS = dict(_ALL_NODES)
    NODE_DISPLAY_NAME_MAPPINGS = dict(_ALL_DISPLAY)
    try:
        from . import queue_gate as _queue_gate

        _queue_gate.install_if_available()
    except Exception as _exc:
        print(f"[tt_minimax_h3] WARN queue_gate init skipped ({_exc})", flush=True)
else:
    NODE_CLASS_MAPPINGS = {k: _ALL_NODES[k] for k in REMOTE_NODE_KEYS}
    NODE_DISPLAY_NAME_MAPPINGS = {k: _ALL_DISPLAY[k] for k in REMOTE_NODE_KEYS}
    try:
        from . import queue_gate as _queue_gate

        _queue_gate.install_colleague_ui_if_available()
    except Exception as _exc:
        print(f"[tt_minimax_h3] WARN colleague control room init skipped ({_exc})", flush=True)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
