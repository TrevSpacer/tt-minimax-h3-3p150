#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_safetensors_mmap.py -- Unified safe mmap safetensors reader for H3 DiT, VAE, and LoRA loaders.

Separated from pure-stdlib h3_core_io.py so :8197 (TORCH_MAPS=0) and :8196 never import torch.
"""
from __future__ import annotations

import json
import math
import mmap
import os
import struct
from typing import Any

import torch

ST_HDR_BYTES = 8
SAFETENSORS_MAX_HEADER_BYTES = 100 * 1024 * 1024
DATA_OFFSETS_PAIR_LEN = 2

SAFETENSORS_DTYPE_MAP: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def _read_header_from_fh(fh: Any, path: str) -> tuple[dict[str, Any], int]:
    """Read and bounds-check a safetensors JSON header from an open binary file handle."""
    file_size = os.fstat(fh.fileno()).st_size
    hdr_raw = fh.read(ST_HDR_BYTES)
    if len(hdr_raw) != ST_HDR_BYTES:
        raise ValueError(f"truncated safetensors header in {path}")
    n = struct.unpack("<Q", hdr_raw)[0]
    if n == 0 or n > SAFETENSORS_MAX_HEADER_BYTES or (ST_HDR_BYTES + n) > file_size:
        raise ValueError(f"invalid safetensors header size {n} (file_size={file_size}) in {path}")
    hdr_bytes = fh.read(n)
    if len(hdr_bytes) != n:
        raise ValueError(f"truncated safetensors header payload in {path}")
    parsed = json.loads(hdr_bytes)
    if not isinstance(parsed, dict):
        raise ValueError(f"invalid safetensors header JSON (expected dict) in {path}")
    return parsed, ST_HDR_BYTES + n


def read_safetensors_header(path: str) -> dict[str, Any]:
    """Read and bounds-check a safetensors JSON header without mapping tensor payloads."""
    with open(path, "rb") as fh:
        return _read_header_from_fh(fh, path)[0]


class SafetensorsMmap:
    """Bounds-checked mmap safetensors reader supporting both zero-copy views and mv.release() clones."""

    def __init__(
        self,
        path: str,
        *,
        clone: bool = False,
        access: int = mmap.ACCESS_COPY,
        strict_close: bool = True,
    ) -> None:
        self.path = path
        self._clone = bool(clone)
        self._strict_close = bool(strict_close)
        self.f: Any = None
        self.mm: mmap.mmap | None = None
        self.h: dict[str, Any] = {}
        self.d0 = 0
        try:
            self.f = open(path, "rb")  # noqa: SIM115 — fd stays open for mmap lifetime until close()
            self.h, self.d0 = _read_header_from_fh(self.f, path)
            self.mm = mmap.mmap(self.f.fileno(), 0, access=access)
        except BaseException:
            self.close()
            raise

    def _entry(self, key: str) -> tuple[torch.dtype, list[int], int, int]:
        e = self.h[key]
        if not isinstance(e, dict):
            raise ValueError(f"Invalid safetensors entry (expected dict) for {key!r}")
        offsets = e.get("data_offsets")
        if (
            not isinstance(offsets, (list, tuple))
            or len(offsets) != DATA_OFFSETS_PAIR_LEN
            or any(isinstance(v, bool) or not isinstance(v, int) for v in offsets)
        ):
            raise ValueError(f"Invalid safetensors data_offsets {offsets!r} for {key!r}")
        a, b = int(offsets[0]), int(offsets[1])
        dt_code = e.get("dtype")
        if not isinstance(dt_code, str) or dt_code not in SAFETENSORS_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {dt_code!r} for {key!r}")
        dt = SAFETENSORS_DTYPE_MAP[dt_code]
        shape = e.get("shape")
        if not isinstance(shape, (list, tuple)) or any(
            isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape
        ):
            raise ValueError(f"Invalid safetensors shape {shape!r} for {key!r}")
        return dt, [int(d) for d in shape], a, b

    def get(self, key: str) -> torch.Tensor:
        if self.mm is None:
            raise ValueError(f"SafetensorsMmap is closed for {self.path}")
        dt, shape, a, b = self._entry(key)
        elem_size = torch.empty((), dtype=dt).element_size()
        expected_bytes = math.prod(shape) * elem_size
        if a < 0 or b < a or (self.d0 + b) > len(self.mm) or (b - a) != expected_bytes:
            raise ValueError(
                f"Invalid safetensors slice [{a}:{b}] (expected={expected_bytes}, d0={self.d0}, len={len(self.mm)}) for {key!r}"
            )
        if b == a:
            return torch.empty(shape, dtype=dt)
        if self._clone:
            mv = memoryview(self.mm)[self.d0 + a : self.d0 + b]
            try:
                return torch.frombuffer(mv, dtype=dt).reshape(shape).clone()
            finally:
                mv.release()
        numel = (b - a) // elem_size
        return torch.frombuffer(self.mm, dtype=dt, count=numel, offset=self.d0 + a).reshape(shape)

    def has(self, key: str) -> bool:
        return key in self.h

    def keys(self) -> list[str]:
        return [k for k in self.h if k != "__metadata__"]

    def meta_tensor(self, key: str) -> torch.Tensor:
        dt, shape, _a, _b = self._entry(key)
        return torch.empty(shape, dtype=dt, device="meta")

    def close(self) -> None:
        mm = getattr(self, "mm", None)
        fh = getattr(self, "f", None)
        try:
            if mm is not None:
                try:
                    mm.close()
                except BufferError:
                    if self._strict_close:
                        raise
                    self.mm = None
                else:
                    self.mm = None
        finally:
            if fh is not None:
                self.f = None
                fh.close()

    def __enter__(self) -> SafetensorsMmap:
        return self

    def __exit__(self, *exc: object) -> bool:
        self.close()
        return False
