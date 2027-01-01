# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Co-resident 4x Blackhole P150 MiniMax-H3-Image Engine & OpenAI-Compatible HTTP Server.

Shares ONE unified MeshDevice(1, 4) with MiniMax H3 Video:
  - DiT       : H3FastStack (50-block TP=4, audio_enabled=False, 6-head PDD) + on-card TP=4 TokenRefiner
  - Encoder   : Shared TP=4 Qwen3-VL-32B (27L exact FP32 ViT + 50L LM, picture_label="Picture %d: ")
  - Image VAE : DP=4 24L 2D ViT Decoder (dim=1024, 16h x 64, rot=0.5) + Shared DP=4 1f VAE Encoder
  - Host I/O  : Host-RAM BLAKE2b ref-latent LRU + Rust h3_fast_media tile stitch & fdeflate PNG

HTTP API (matching upstream MiniMax-H3-Image examples/t2i.py & examples/edit.py):
  - GET  /health
  - POST /v1/images/generations  (JSON -> {"data": [{"b64_json": ...}], "timing": ...})
  - POST /v1/images/edits        (multipart/form-data OR JSON with base64 images, 1..16 refs)
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from typing import Any, Callable

_IMG_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _IMG_TOOLS_DIR not in sys.path:
    sys.path.insert(0, _IMG_TOOLS_DIR)
import h3_core_io as _core_io  # noqa: E402

import numpy as np
from PIL import Image
import torch

import h3_image_codec as _img_codec  # noqa: E402
import h3_image_http as _img_http  # noqa: E402
from h3_image_codec import ImageJobCancelledError, ImageStoreClosedError  # noqa: E402, F401


class _EngineSelfProxy:
    def __init__(self, ns: dict[str, Any]) -> None:
        self._ns = ns

    def __getattr__(self, name: str) -> Any:
        try:
            return self._ns[name]
        except KeyError:
            raise AttributeError(name) from None


_ENG_SELF = _EngineSelfProxy(globals())

# --- Model & API Constants (Rule 2a) ---
CANVAS_MULTIPLE = 32
VAE_RATIO = 16
VAE_TILE_SIZE = 256
VAE_TILE_OVERLAP_MIN = 64
PATCH_SIZE = (1, 2, 2)
LATENT_CHANNELS = 24
IMAGE_REF_SHORT_EDGE = 1024
IMAGE_REF_VAE_MAX_SHORT_EDGE = 2048
MIN_REF_SHORT_EDGE = 256
MULTIREF_COMPACT_THRESHOLD = 5
MAX_QUALITY_GATE_RETRIES = 3
IMAGE_GATE_MAX_P16 = 2.0
IMAGE_GATE_MAX_P8 = 3.2
DEFAULT_IMAGE_SIZE = 2048
DEFAULT_MIN_GENERATION_AREA = 2048 * 2048
MIN_ALLOWED_AREA = 1024
MAX_GENERATION_AREA = 17_000_000
MAX_REF_IMAGES = 16
MAX_PROMPT_TOKENS = 4096
MAX_PROMPT_CHARS = 65536
MIN_PDD_STEPS = 1
MAX_PDD_STEPS = 12
MIN_DENOISE = 0.01
MAX_DENOISE = 1.0
DENOISE_KNOT_MIN_GAP = 0.05
MIN_BATCH_COUNT = 1
MAX_BATCH_COUNT = 4
DEFAULT_BATCH_COUNT = 1
SEED_MODULUS = 1 << 32
MAX_REF_INPUT_PIXELS = 33_554_432
VISUAL_COND_TIMESTEP = 0.999
IMAGE_ENCODE_SEED = 42
LOGVAR_CLAMP_LO = -30.0
LOGVAR_CLAMP_HI = 20.0
LATENT_STD_HALF = 0.5
MOD_ROWS_PER_TIMESTEP = 3
SEG_TAG_VIDEO = 0
SEG_TAG_TEXT = 1
FRAME_COORD_SCALE = 32.0
ROPE_TWO_PI = 2.0 * math.pi
ROPE_THETA_VAE = 100.0
ROPE_DIM_RATIO_VAE = 0.5
VAE_HEAD_DIM = 64
VAE_NUM_SUFFIX_TOKENS = 5
VAE_ROPE_NDIM = 2
POS_AXES = 3
RGB_CHANNELS = 3
PACKED_TILES_NDIM = 3
DIT_ROPE_CACHE_MAX = 8
UNPATCH_PERMUTE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
PIXEL_U8_MAX = 255.0
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_PICTURE_LABEL = "Picture %d: "
PDD_DEFAULT_SIGMAS = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)
DEFAULT_IMAGE_HOST = "0.0.0.0"
DEFAULT_IMAGE_PORT = 8199
DEFAULT_SEED = 1234
MAX_HTTP_BODY_BYTES = 256 * 1024 * 1024
HTTP_MAX_CONCURRENT_DECODES = 4
REF_LATENT_LRU_MAX = 64
REF_PREP_LRU_MAX = 64
QWEN_ENCODE_LRU_MAX = 8
REF_HASH_BYTES = 16
REF_PREP_WORKERS = 4
IMAGE_MULTIREF_MAX_AREA = 1024 * 1024
HTTP_OK = 200
HTTP_ACCEPTED = 202
HTTP_BAD_REQUEST = 400
SAFE_CONTENT_LENGTH_TOKEN_RE = _core_io.SAFE_CONTENT_LENGTH_TOKEN_RE
HTTP_FORBIDDEN = 403
HTTP_NOT_FOUND = 404
HTTP_CONFLICT = 409
HTTP_GONE = 410
HTTP_PAYLOAD_TOO_LARGE = 413
HTTP_TOO_MANY_REQUESTS = 429
HTTP_INTERNAL_ERROR = 500
ROUND_TIMING_DIGITS = 4
MIN_TILE_DIM = 256
MAX_SIDE_PX = 8192
JOB_ID_HEX_CHARS = 12
SAFE_IMAGE_JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
MAX_ACTIVE_IMAGE_JOBS = max(8, int(os.environ.get("H3_MAX_ACTIVE_IMAGE_JOBS", "64")))
MAX_STORED_IMAGE_JOBS = 128
IMAGE_OWNER_TOKEN_HEADER = "X-H3-Owner-Token"
DEFAULT_IMAGE_OWNER_TOKEN_FILE = Path.home() / ".config" / "h3-video-api" / "owner.token"
IMAGE_SCHEDULER_BODY_MAX_BYTES = 16384
IMAGE_OWNER_TOKEN_MAX_BYTES = 256
IMAGE_OWNER_TOKEN_MIN_CHARS = 16
IMAGE_OWNER_FORBIDDEN_MODE = 0o077
IMAGE_JOB_TTL_S = 600.0
IMAGE_JOB_RESULT_TTL_S = 180.0
MAX_STORED_IMAGE_RESULT_BYTES = 256 * 1024 * 1024
CANCEL_DRAIN_MAX_BYTES = 65536
PNG_OVERLAP_WORKERS = 1
MILLICELSIUS_DIV = 1000.0
TEMP_ROUND_DIGITS = 1
WH_LE_BYTES = 2
HTTP_CONN_TIMEOUT_S = 60.0
IMAGE_DISPATCHER_CLOSE_TIMEOUT_S = 5.0
PNG_META_MAX_PROMPT_CHARS = 4096
PNG_META_MAX_VALUE_CHARS = 16384
PNG_META_MAX_CHUNKS = 16
PNG_META_MAX_KEY_LEN = 79
PNG_META_MAX_SIZE_CHARS = 64
PNG_META_MAX_MODEL_CHARS = 128
PNG_META_MODEL_NAME = "MiniMax-H3-Image"
MODEL_CREATED_EPOCH = 1735171200
VALID_OUTPUT_FORMATS = frozenset({"png", "webp", "jpeg"})
VALID_IMAGE_MODELS = frozenset({"h3image", "tt_usdu_stills"})
IMAGE_MODEL_ALIASES = {
    "tt_usdu_stills": "tt_usdu_stills",
    "tt_usdu": "tt_usdu_stills",
}
DEFAULT_IMAGE_MODEL = "h3image"
DEFAULT_OUTPUT_FORMAT = "png"
MIN_OUTPUT_QUALITY = 50
MAX_OUTPUT_QUALITY = 100
DEFAULT_OUTPUT_QUALITY = 95
WEBP_ENCODE_METHOD = 4
JPEG_HIGH_QUALITY_SUBSAMPLING_THRESH = 95
JPEG_SUBSAMPLING_444 = 0
JPEG_SUBSAMPLING_420 = 2
_PNG_KW_BAD_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\xa0]+")
_PNG_KW_MULTI_SPACE_RE = re.compile(r" {2,}")


_FAST_MEDIA_MOD = None
_FAST_MEDIA_TRIED = False


def _try_fast_media():
    global _FAST_MEDIA_MOD, _FAST_MEDIA_TRIED
    if not _FAST_MEDIA_TRIED:
        _FAST_MEDIA_TRIED = True
        try:
            import h3_fast_media as _fm  # type: ignore[import-not-found]
            _FAST_MEDIA_MOD = _fm
        except Exception:
            _FAST_MEDIA_MOD = None
    return _FAST_MEDIA_MOD


EXIF_IMAGE_DESCRIPTION_TAG = 0x010E
HTTP_SERVICE_UNAVAILABLE = 503
UINT16_MAX_F32 = 65535.0
WHITE_BG_RGBA = (255, 255, 255, 255)


# ---- Codec Facade Delegates (per-module _ENG_SELF proxy) ----------------------------------------

def _passive_max_bh_temp_c() -> float | None:
    return _img_codec._passive_max_bh_temp_c(_ENG_SELF)

def _passive_edac_ue_total() -> int:
    return _img_codec._passive_edac_ue_total(_ENG_SELF)

def _raw_ref_digest(pil_img: Image.Image, raw_bytes: bytes | None = None) -> bytes:
    return _img_codec._raw_ref_digest(_ENG_SELF, pil_img, raw_bytes)

def size_short_edge(width: int, height: int, low: int, high: int) -> tuple[int, int]:
    return _img_codec.size_short_edge(_ENG_SELF, width, height, low, high)

def size_within_area(width: int, height: int, max_pixels: int = IMAGE_MULTIREF_MAX_AREA) -> tuple[int, int]:
    return _img_codec.size_within_area(_ENG_SELF, width, height, max_pixels)

def resolve_ref_target_wh(
    width: int,
    height: int,
    n_refs: int,
    *,
    ref_max_short_edge: int = 0,
) -> tuple[int, int]:
    return _img_codec.resolve_ref_target_wh(_ENG_SELF, width, height, n_refs, ref_max_short_edge=ref_max_short_edge)

def resolve_generation_size(
    size: str | None,
    *,
    fallback_size: tuple[int, int] | None = None,
    min_generation_area: int = DEFAULT_MIN_GENERATION_AREA,
) -> tuple[int, int, int, int]:
    return _img_codec.resolve_generation_size(_ENG_SELF, size, fallback_size=fallback_size, min_generation_area=min_generation_area)

def validate_ref_count(n_refs: int) -> None:
    return _img_codec.validate_ref_count(_ENG_SELF, n_refs)

def _passive_pcie_and_nvme_telemetry() -> tuple[dict[str, Any], dict[str, Any]]:
    return _img_codec._passive_pcie_and_nvme_telemetry(_ENG_SELF)

def _sanitize_png_text_value(raw: str, max_chars: int = PNG_META_MAX_VALUE_CHARS) -> str:
    return _img_codec._sanitize_png_text_value(_ENG_SELF, raw, max_chars)

def _sanitize_png_text_keyword(raw: str) -> str:
    return _img_codec._sanitize_png_text_keyword(_ENG_SELF, raw)

def _sanitize_png_text_chunks(text_chunks: list[tuple[str, str]] | None) -> list[tuple[str, str]]:
    return _img_codec._sanitize_png_text_chunks(_ENG_SELF, text_chunks)

def build_png_metadata_chunks(
    *,
    prompt: str,
    seed: int,
    size: str,
    steps: int,
    n_refs: int,
    model: str = PNG_META_MODEL_NAME,
) -> list[tuple[str, str]]:
    return _img_codec.build_png_metadata_chunks(_ENG_SELF, prompt=prompt, seed=seed, size=size, steps=steps, n_refs=n_refs, model=model)

def _parse_strict_int(raw: Any, default: int, label: str) -> int:
    return _img_codec._parse_strict_int(_ENG_SELF, raw, default, label)

def validate_pdd_steps(steps: int) -> int:
    return _img_codec.validate_pdd_steps(_ENG_SELF, steps)

def resolve_ref_vae_max_short_edge(n_refs: int, override: int = 0) -> int:
    return _img_codec.resolve_ref_vae_max_short_edge(_ENG_SELF, n_refs, override)

def validate_batch_count(n: Any) -> int:
    return _img_codec.validate_batch_count(_ENG_SELF, n)

def validate_quality_gate_retries(max_retries: int) -> int:
    return _img_codec.validate_quality_gate_retries(_ENG_SELF, max_retries)

def validate_output_format(raw: Any) -> str:
    return _img_codec.validate_output_format(_ENG_SELF, raw)

def validate_output_quality(raw: Any) -> int:
    return _img_codec.validate_output_quality(_ENG_SELF, raw)

def _normalize_pil_to_rgb(img: Image.Image) -> Image.Image:
    return _img_codec._normalize_pil_to_rgb(_ENG_SELF, img)

def _image_gate_rank(rep: Any) -> tuple[int, float]:
    return _img_codec._image_gate_rank(_ENG_SELF, rep)

def run_image_with_quality_gate(
    render_fn: Any,
    *,
    initial_seed: int,
    max_retries: int = MAX_QUALITY_GATE_RETRIES,
) -> tuple[bytes, dict[str, Any]]:
    return _img_codec.run_image_with_quality_gate(_ENG_SELF, render_fn, initial_seed=initial_seed, max_retries=max_retries)

def pdd_euler_step(
    x: torch.Tensor,
    model_output: torch.Tensor,
    sigma: float,
    sigma_next: float,
) -> torch.Tensor:
    return _img_codec.pdd_euler_step(_ENG_SELF, x, model_output, sigma, sigma_next)

def validate_denoise(denoise: Any) -> float:
    return _img_codec.validate_denoise(_ENG_SELF, denoise)

def build_denoise_sigmas(full_sigmas: tuple[float, ...] | list[float], denoise: Any) -> tuple[float, ...]:
    return _img_codec.build_denoise_sigmas(_ENG_SELF, full_sigmas, denoise)

def split_vae_tiles(
    input_len: int,
    tile_size: int = VAE_TILE_SIZE,
    tile_overlap_min: int = VAE_TILE_OVERLAP_MIN,
    vae_ratio: int = VAE_RATIO,
) -> tuple[list[int], list[int], list[int]]:
    return _img_codec.split_vae_tiles(_ENG_SELF, input_len, tile_size, tile_overlap_min, vae_ratio)

def patchify_image(latent: torch.Tensor) -> torch.Tensor:
    return _img_codec.patchify_image(_ENG_SELF, latent)

def unpatchify_image(rows: torch.Tensor, lat_h: int, lat_w: int) -> torch.Tensor:
    return _img_codec.unpatchify_image(_ENG_SELF, rows, lat_h, lat_w)

def _axis_from_sqrt_area(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    return _img_codec._axis_from_sqrt_area(_ENG_SELF, dim, patch, sqrt_area)

def _frame_grid(h: int, w: int) -> torch.Tensor:
    return _img_codec._frame_grid(_ENG_SELF, h, w)

def build_image_packed_layout(
    text_len: int,
    lat_h: int,
    lat_w: int,
    ref_shapes: list[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int, str]], torch.Tensor, list[dict[str, Any]]]:
    return _img_codec.build_image_packed_layout(_ENG_SELF, text_len, lat_h, lat_w, ref_shapes)

def build_dit_rope_table(position_ids: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    return _img_codec.build_dit_rope_table(_ENG_SELF, position_ids, inv_freq)

def build_image_vae_2d_rope(lat_h: int, lat_w: int) -> torch.Tensor:
    return _img_codec.build_image_vae_2d_rope(_ENG_SELF, lat_h, lat_w)

def build_mod_segments(
    segments: list[tuple[int, int, str]],
    t_row: dict[float, int],
    seg_t: dict[str, float],
    text_tags: torch.Tensor | None,
) -> list[tuple[int, int, int]]:
    return _img_codec.build_mod_segments(_ENG_SELF, segments, t_row, seg_t, text_tags)

def interpolate_adaln_t(adaln_t_table: torch.Tensor, unique_t: list[float]) -> torch.Tensor:
    return _img_codec.interpolate_adaln_t(_ENG_SELF, adaln_t_table, unique_t)

def encode_png_fast(
    rgb_u8: np.ndarray,
    *,
    fast: bool = True,
    text_chunks: list[tuple[str, str]] | None = None,
) -> bytes:
    return _img_codec.encode_png_fast(_ENG_SELF, rgb_u8, fast=fast, text_chunks=text_chunks)

def encode_image_output(
    rgb_u8: np.ndarray,
    *,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
    output_quality: int = DEFAULT_OUTPUT_QUALITY,
    fast_png: bool = True,
    text_chunks: list[tuple[str, str]] | None = None,
) -> bytes:
    return _img_codec.encode_image_output(_ENG_SELF, rgb_u8, output_format=output_format, output_quality=output_quality, fast_png=fast_png, text_chunks=text_chunks)

def _pil_resize_rgb(img: Image.Image, target_wh: tuple[int, int]) -> Image.Image:
    return _img_codec._pil_resize_rgb(_ENG_SELF, img, target_wh)

def _blend_axis(a: torch.Tensor, b: torch.Tensor, overlap: int, dim: int) -> torch.Tensor:
    return _img_codec._blend_axis(_ENG_SELF, a, b, overlap, dim)

def _stitch_grid_2d_separable(
    rows: list[list[torch.Tensor]],
    y_overlap: list[int],
    x_overlap: list[int],
) -> torch.Tensor:
    return _img_codec._stitch_grid_2d_separable(_ENG_SELF, rows, y_overlap, x_overlap)

def stitch_image_vae_tiles(
    outs_packed: torch.Tensor,
    y_idx: list[int],
    y_overlap: list[int],
    x_idx: list[int],
    x_overlap: list[int],
    height: int,
    width: int,
    tile_lat_hw: int = VAE_TILE_SIZE // VAE_RATIO,
    tile_lat_w: int | None = None,
) -> torch.Tensor:
    return _img_codec.stitch_image_vae_tiles(_ENG_SELF, outs_packed, y_idx, y_overlap, x_idx, x_overlap, height, width, tile_lat_hw, tile_lat_w)


class MiniMaxH3ImageEngine:
    """Co-resident 4x P150 MiniMax-H3-Image pipeline sharing Qwen3-VL, VAE Encoder, and MeshDevice."""

    def __init__(
        self,
        dit_stack,
        image_vae_dec,
        vae_enc,
        qwen_enc,
        *,
        on_before_dit=None,
    ) -> None:
        self.dit = dit_stack
        self.vae_dec = image_vae_dec
        self.vae_enc = vae_enc
        self.qwen = qwen_enc
        self._on_before_dit = on_before_dit
        self.pdd_sigmas: list[float] = list(dit_stack.pdd_sigmas or PDD_DEFAULT_SIGMAS)
        self.adaln_t_table: torch.Tensor = dit_stack.adaln_t_table
        self.rope_inv_freq: torch.Tensor = dit_stack.rope_inv_freq
        self.latents_mean = image_vae_dec.latents_mean.view(1, LATENT_CHANNELS, 1, 1, 1).float()
        self.latents_std = image_vae_dec.latents_std.view(1, LATENT_CHANNELS, 1, 1, 1).float()
        self.pixel_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(RGB_CHANNELS, 1, 1)
        self.pixel_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(RGB_CHANNELS, 1, 1)
        self._ref_latent_lru: OrderedDict[tuple[bytes, int, int], torch.Tensor] = OrderedDict()
        self._ref_prep_lru: OrderedDict[tuple[bytes, tuple[int, int], tuple[int, int]], dict[str, Any]] = OrderedDict()
        self._qwen_encode_lru: OrderedDict[bytes, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self._vae_rope_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._dit_rope_cache: OrderedDict[tuple, tuple[torch.Tensor, str]] = OrderedDict()
        self._ref_nvme_cache = self._init_ref_nvme_cache()
        self._vae_ckpt_basename = os.path.basename(
            str(getattr(vae_enc, "ckpt", "") or getattr(image_vae_dec, "ckpt", "") or "unknown")
        )
        self._stats = {
            "requests": 0,
            "last_s": 0.0,
            "ref_cache_hits": 0,
            "ref_cache_misses": 0,
            "ref_nvme_hits": 0,
            "ref_nvme_writes": 0,
        }
        self._last_ref_cache_stats = {"hits": 0, "misses": 0}
        self._last_ref_nvme_hits = 0

    @staticmethod
    def _init_ref_nvme_cache():
        tools_dir = str(Path(__file__).resolve().parent)
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        try:
            import h3_weight_cache as wc
        except Exception:
            return None
        if not wc.ref_nvme_cache_enabled():
            return None
        return wc.NvmeTensorDiskCache(
            wc.get_ref_nvme_cache_root(),
            namespace="img_ref",
            max_total_bytes=wc.get_ref_nvme_max_bytes("img_ref"),
        )

    def _img_ref_nvme_key(self, raw_digest: bytes, target_w: int, target_h: int) -> str:
        vae_base = getattr(self, "_vae_ckpt_basename", "unknown")
        h = hashlib.blake2b(digest_size=REF_HASH_BYTES)
        h.update(f"img_ref_v1|{vae_base}|{int(target_w)}|{int(target_h)}|".encode("utf-8"))
        h.update(raw_digest)
        return h.hexdigest()

    def _get_vae_rope(self, lat_h: int, lat_w: int) -> torch.Tensor:
        key = (int(lat_h), int(lat_w))
        rp = self._vae_rope_cache.get(key)
        if rp is None:
            rp = build_image_vae_2d_rope(lat_h, lat_w)
            self._vae_rope_cache[key] = rp
        return rp

    def _prepare_ref_images(
        self,
        pil_images: list[Image.Image],
        *,
        ref_max_short_edge: int = 0,
        raw_ref_bytes: list[bytes | None] | None = None,
    ) -> list[dict[str, Any]]:
        """Single-pass parallel ref prep with per-ref (blake2b_raw_bytes, target_w, target_h) LRU keying."""
        n_refs = len(pil_images)
        if not n_refs:
            return []
        validate_ref_count(n_refs)
        ov = int(ref_max_short_edge)
        compact_area = (ov == 0) and (n_refs >= MULTIREF_COMPACT_THRESHOLD)
        prep_lru = getattr(self, "_ref_prep_lru", None)
        if prep_lru is None:
            prep_lru = OrderedDict()
            self._ref_prep_lru = prep_lru
        raw_list = list(raw_ref_bytes) if raw_ref_bytes is not None and len(raw_ref_bytes) == n_refs else [None] * n_refs

        def _prep_one(item: tuple[int, Image.Image, bytes | None]) -> tuple[tuple[bytes, tuple[int, int], tuple[int, int]], dict[str, Any], bool]:
            idx_i, img_i, raw_b = item
            w_s, h_s = img_i.size
            vae_wh = resolve_ref_target_wh(w_s, h_s, n_refs, ref_max_short_edge=ov)
            vis_wh = vae_wh if compact_area else size_short_edge(w_s, h_s, IMAGE_REF_SHORT_EDGE, IMAGE_REF_SHORT_EDGE)
            raw_digest = _raw_ref_digest(img_i, raw_b)
            vae_key = (raw_digest, int(vae_wh[0]), int(vae_wh[1]))
            cache_k = (raw_digest, vis_wh, vae_wh)
            hit = prep_lru.get(cache_k)
            if hit is not None:
                return cache_k, {"idx": idx_i, "pil_img": img_i, **hit}, True
            rgb_src = _normalize_pil_to_rgb(img_i)
            vis_arr = np.asarray(_pil_resize_rgb(rgb_src, vis_wh), dtype=np.uint8)
            vis_key = (
                hashlib.blake2b(vis_arr.tobytes(), digest_size=REF_HASH_BYTES).digest()
                + vis_wh[0].to_bytes(WH_LE_BYTES, "little")
                + vis_wh[1].to_bytes(WH_LE_BYTES, "little")
            )
            meta_payload = {
                "vis_wh": vis_wh,
                "vae_wh": vae_wh,
                "vis_key": vis_key,
                "vae_key": vae_key,
            }
            return cache_k, {"idx": idx_i, "pil_img": img_i, "vis_arr": vis_arr, **meta_payload}, False

        work_items = [(i, pil_images[i], raw_list[i]) for i in range(n_refs)]
        if n_refs > 1:
            with ThreadPoolExecutor(max_workers=min(REF_PREP_WORKERS, n_refs)) as pool:
                raw_results = list(pool.map(_prep_one, work_items))
        else:
            raw_results = [_prep_one(work_items[0])]

        out: list[dict[str, Any]] = []
        for cache_k, entry, was_hit in raw_results:
            if was_hit and cache_k in prep_lru:
                prep_lru.move_to_end(cache_k)
            else:
                prep_lru[cache_k] = {
                    "vis_wh": entry["vis_wh"],
                    "vae_wh": entry["vae_wh"],
                    "vis_key": entry["vis_key"],
                    "vae_key": entry["vae_key"],
                }
                while len(prep_lru) > REF_PREP_LRU_MAX:
                    prep_lru.popitem(last=False)
            out.append(entry)
        return out

    def encode_ref_images_batched(
        self,
        pil_images: list[Image.Image],
        *,
        ref_max_short_edge: int = 0,
        raw_ref_bytes: list[bytes | None] | None = None,
        _prepped: list[dict[str, Any]] | None = None,
    ) -> list[torch.Tensor]:
        """Encode 1..16 reference images via shared DP=4 H3FastVAEEncoder with per-ref (blake2b_raw_bytes, target_w, target_h) LRU."""
        if not pil_images:
            self._last_ref_cache_stats = {"hits": 0, "misses": 0}
            return []
        validate_ref_count(len(pil_images))
        results: list[torch.Tensor | None] = [None] * len(pil_images)
        miss_specs: list[dict[str, Any]] = []
        all_tiles: list[torch.Tensor] = []

        mean_5d = self.pixel_mean.view(1, RGB_CHANNELS, 1, 1, 1)
        std_5d = self.pixel_std.view(1, RGB_CHANNELS, 1, 1, 1)

        prepped = (
            _prepped
            if _prepped is not None
            else self._prepare_ref_images(
                pil_images, ref_max_short_edge=ref_max_short_edge, raw_ref_bytes=raw_ref_bytes
            )
        )

        hits = 0
        nvme_hits = 0
        misses = 0
        nvme_cache = getattr(self, "_ref_nvme_cache", None)
        pending_by_key: dict[tuple[bytes, int, int], dict[str, Any]] = {}
        for entry in prepped:
            idx = entry["idx"]
            h_key = entry["vae_key"]
            cached = self._ref_latent_lru.get(h_key)
            if cached is not None:
                self._ref_latent_lru.move_to_end(h_key)
                self._stats["ref_cache_hits"] = self._stats.get("ref_cache_hits", 0) + 1
                hits += 1
                results[idx] = cached
                continue
            n_key = self._img_ref_nvme_key(h_key[0], h_key[1], h_key[2]) if nvme_cache is not None else None
            if n_key is not None and nvme_cache is not None:
                disk_hit = nvme_cache.get(n_key)
                if disk_hit is not None and "z" in disk_hit[0]:
                    z_disk = disk_hit[0]["z"]
                    self._ref_latent_lru[h_key] = z_disk
                    while len(self._ref_latent_lru) > REF_LATENT_LRU_MAX:
                        self._ref_latent_lru.popitem(last=False)
                    self._stats["ref_cache_hits"] = self._stats.get("ref_cache_hits", 0) + 1
                    self._stats["ref_nvme_hits"] = self._stats.get("ref_nvme_hits", 0) + 1
                    hits += 1
                    nvme_hits += 1
                    results[idx] = z_disk
                    continue
            if h_key in pending_by_key:
                pending_by_key[h_key]["idxs"].append(idx)
                self._stats["ref_cache_hits"] = self._stats.get("ref_cache_hits", 0) + 1
                hits += 1
                continue
            misses += 1
            self._stats["ref_cache_misses"] = self._stats.get("ref_cache_misses", 0) + 1
            vae_arr = entry.get("vae_arr")
            if vae_arr is None:
                if entry.get("vis_arr") is not None and entry["vae_wh"] == entry["vis_wh"]:
                    vae_arr = entry["vis_arr"]
                else:
                    src_im = entry.get("pil_img") if entry.get("pil_img") is not None else pil_images[idx]
                    rgb_src = _normalize_pil_to_rgb(src_im)
                    vae_arr = np.asarray(_pil_resize_rgb(rgb_src, entry["vae_wh"]), dtype=np.uint8)
            pix = torch.tensor(vae_arr, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).unsqueeze(2) / PIXEL_U8_MAX
            x_norm = (pix - mean_5d) / std_5d  # [1, 3, 1, H, W]
            h_px, w_px = int(x_norm.shape[-2]), int(x_norm.shape[-1])
            y_idx, y_len, y_ov = split_vae_tiles(h_px)
            x_idx, x_len, x_ov = split_vae_tiles(w_px)
            t_start = len(all_tiles)
            for i_pos, i_len in zip(y_idx, y_len):
                for j_pos, j_len in zip(x_idx, x_len):
                    all_tiles.append(x_norm[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len].to(torch.bfloat16).contiguous())
            spec = {
                "idxs": [idx],
                "h_key": h_key,
                "n_key": n_key,
                "t_start": t_start,
                "t_end": len(all_tiles),
                "y_idx": y_idx,
                "y_ov": y_ov,
                "x_idx": x_idx,
                "x_ov": x_ov,
            }
            miss_specs.append(spec)
            pending_by_key[h_key] = spec

        self._last_ref_cache_stats = {"hits": hits, "misses": misses}
        self._last_ref_nvme_hits = nvme_hits
        if all_tiles:
            self.release_all_traces(include_dit=True, drop_large_kv=False)
            moments_all = self.vae_enc.encode_tiles_batch(all_tiles)
            for sp in miss_specs:
                m_slice = moments_all[sp["t_start"] : sp["t_end"]]
                n_rows = len(sp["y_idx"])
                n_cols = len(sp["x_idx"])
                lat_y_ov = [o // VAE_RATIO for o in sp["y_ov"]]
                lat_x_ov = [o // VAE_RATIO for o in sp["x_ov"]]
                rows = [[m_slice[i * n_cols + j] for j in range(n_cols)] for i in range(n_rows)]
                moments = _stitch_grid_2d_separable(rows, lat_y_ov, lat_x_ov)
                mean, logvar = moments.float().chunk(2, dim=1)
                gen = torch.Generator().manual_seed(IMAGE_ENCODE_SEED)
                noise = torch.randn(mean.shape, generator=gen, dtype=torch.float32)
                lat = torch.addcmul(mean, torch.exp(LATENT_STD_HALF * logvar.clamp(LOGVAR_CLAMP_LO, LOGVAR_CLAMP_HI)), noise)
                z_norm = ((lat - self.latents_mean) / self.latents_std).contiguous()
                self._ref_latent_lru[sp["h_key"]] = z_norm
                while len(self._ref_latent_lru) > REF_LATENT_LRU_MAX:
                    self._ref_latent_lru.popitem(last=False)
                if sp["n_key"] is not None and nvme_cache is not None:
                    try:
                        nvme_cache.put(sp["n_key"], {"z": z_norm})
                        self._stats["ref_nvme_writes"] = self._stats.get("ref_nvme_writes", 0) + 1
                    except Exception as exc:
                        print(f"[h3-image] WARN: img_ref NVMe cache write failed ({exc})", flush=True)
                for dst_idx in sp["idxs"]:
                    results[dst_idx] = z_norm

        return [r for r in results if r is not None]

    def encode_init_image_latent(self, init_image: Image.Image, target_wh: tuple[int, int]) -> torch.Tensor:
        """Deterministically encode an init_image (VAE posterior mean) via shared DP=4 H3FastVAEEncoder."""
        tw, th = int(target_wh[0]), int(target_wh[1])
        rgb_src = _normalize_pil_to_rgb(init_image)
        vae_arr = np.asarray(_pil_resize_rgb(rgb_src, (tw, th)), dtype=np.uint8)
        mean_5d = self.pixel_mean.view(1, RGB_CHANNELS, 1, 1, 1)
        std_5d = self.pixel_std.view(1, RGB_CHANNELS, 1, 1, 1)
        pix = torch.tensor(vae_arr, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).unsqueeze(2) / PIXEL_U8_MAX
        x_norm = (pix - mean_5d) / std_5d
        y_idx, y_len, y_ov = split_vae_tiles(th)
        x_idx, x_len, x_ov = split_vae_tiles(tw)
        tiles: list[torch.Tensor] = []
        for i_pos, i_len in zip(y_idx, y_len):
            for j_pos, j_len in zip(x_idx, x_len):
                tiles.append(x_norm[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len].to(torch.bfloat16).contiguous())
        self.release_all_traces(include_dit=True, drop_large_kv=False)
        moments_all = self.vae_enc.encode_tiles_batch(tiles)
        n_rows, n_cols = len(y_idx), len(x_idx)
        lat_y_ov = [o // VAE_RATIO for o in y_ov]
        lat_x_ov = [o // VAE_RATIO for o in x_ov]
        rows = [[moments_all[i * n_cols + j] for j in range(n_cols)] for i in range(n_rows)]
        moments = _stitch_grid_2d_separable(rows, lat_y_ov, lat_x_ov)
        mean, _logvar = moments.float().chunk(2, dim=1)
        return ((mean - self.latents_mean) / self.latents_std).contiguous()

    def release_all_traces(self, *, include_dit: bool = True, drop_large_kv: bool = True) -> None:
        """Atomically release active VAE/Qwen/DiT traces before cross-engine allocations (0 allocator.cpp:142).

        Uses drop_large_kv=True so Qwen retains <=H3_QWEN_PREFIX_KV_RETAIN_MAX (default 16384, covering
        16 full-res 1280x704 refs) under healthy DRAM while honoring the 5,500 MiB/card DRAM floor.
        """
        comps = (self.dit, self.vae_dec, self.qwen) if include_dit else (self.vae_dec, self.qwen)
        for comp in comps:
            rel = getattr(comp, "release_traces", None)
            if callable(rel):
                if comp is self.qwen:
                    try:
                        rel(drop_large_kv=drop_large_kv)
                    except TypeError:
                        rel()
                else:
                    rel()

    def decode_image_latent(self, z_norm: torch.Tensor, *, release_qwen_kv: bool = True) -> np.ndarray:
        """Decode [1, 24, 1, lat_h, lat_w] normalized latent via DP=4 24L 2D Image VAE -> HxWx3 uint8 RGB."""
        rel_dit = getattr(self.dit, "release_traces", None)
        if callable(rel_dit):
            rel_dit()
        rel_q = getattr(self.qwen, "release_traces", None)
        if callable(rel_q):
            try:
                rel_q(drop_large_kv=bool(release_qwen_kv))
            except TypeError:
                rel_q()
        z_unnorm = (z_norm.float() * self.latents_std + self.latents_mean).contiguous()
        lat_h, lat_w = int(z_unnorm.shape[-2]), int(z_unnorm.shape[-1])
        height, width = lat_h * VAE_RATIO, lat_w * VAE_RATIO
        y_idx, y_len, y_ov = split_vae_tiles(height)
        x_idx, x_len, x_ov = split_vae_tiles(width)
        tile_lh = y_len[0] // VAE_RATIO
        tile_lw = x_len[0] // VAE_RATIO
        r_shared = self._get_vae_rope(tile_lh, tile_lw)
        z_tiles = []
        for i_pos in y_idx:
            zi = i_pos // VAE_RATIO
            for j_pos in x_idx:
                zj = j_pos // VAE_RATIO
                z_tiles.append(z_unnorm[0, :, :, zi : zi + tile_lh, zj : zj + tile_lw].flatten(1).transpose(0, 1))
        z_packed = torch.stack(z_tiles, dim=0).contiguous()
        outs_packed = self.vae_dec.run_batch_z(z_packed, r_shared)
        fm = _try_fast_media()
        n_tiles = len(y_idx) * len(x_idx)
        if (
            fm is not None
            and callable(getattr(fm, "unpatchify_stitch_image_rgb_u8_ptr", None))
            and outs_packed.ndim == PACKED_TILES_NDIM
            and int(outs_packed.shape[0]) == n_tiles
            and outs_packed.dtype in (torch.bfloat16, torch.float32)
        ):
            outs_c = outs_packed if outs_packed.is_contiguous() else outs_packed.contiguous()
            rgb_u8 = np.empty((height, width, RGB_CHANNELS), dtype=np.uint8)
            fm.unpatchify_stitch_image_rgb_u8_ptr(
                int(outs_c.data_ptr()),
                int(outs_c.numel() * outs_c.element_size()),
                int(rgb_u8.ctypes.data),
                int(rgb_u8.nbytes),
                outs_c.dtype == torch.bfloat16,
                n_tiles,
                int(outs_c.shape[1]),
                tile_lh,
                tile_lw,
                VAE_RATIO,
                VAE_RATIO,
                [int(v) for v in y_idx],
                [int(v) for v in y_ov],
                [int(v) for v in x_idx],
                [int(v) for v in x_ov],
                int(height),
                int(width),
                list(IMAGENET_MEAN),
                list(IMAGENET_STD),
            )
            return rgb_u8
        raw_chw = stitch_image_vae_tiles(
            outs_packed, y_idx, y_ov, x_idx, x_ov, height, width, tile_lat_hw=tile_lh, tile_lat_w=tile_lw
        )
        pix_chw = (raw_chw * self.pixel_std + self.pixel_mean).clamp_(0.0, 1.0)
        return (pix_chw.permute(1, 2, 0).mul_(PIXEL_U8_MAX).round_().to(torch.uint8).contiguous().numpy())

    def generate_rgb(
        self,
        prompt: str,
        *,
        size: str | None = None,
        ref_images: list[Image.Image] | None = None,
        raw_ref_bytes: list[bytes | None] | None = None,
        seed: int = DEFAULT_SEED,
        steps: int | None = None,
        min_generation_area: int = DEFAULT_MIN_GENERATION_AREA,
        ref_max_short_edge: int = 0,
        quality_gate: bool = False,
        max_retries: int = MAX_QUALITY_GATE_RETRIES,
        init_image: Image.Image | None = None,
        denoise: float = MAX_DENOISE,
        on_progress: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run full 4x P150 MiniMax-H3-Image generation returning (rgb_u8, timing_dict) for overlapped PNG batching."""
        if quality_gate:
            import h3_frame_gate as fg

            retries = validate_quality_gate_retries(max_retries)
            img_thresholds = fg.GateThresholds(max_p16=IMAGE_GATE_MAX_P16, max_p8=IMAGE_GATE_MAX_P8)
            attempts: list[dict[str, Any]] = []
            best_rgb: np.ndarray | None = None
            best_timing: dict[str, Any] = {}
            best_att: dict[str, Any] | None = None
            best_rank: tuple[int, float] = (2, float("inf"))
            for idx in range(retries + 1):
                if cancel_event is not None and cancel_event.is_set():
                    raise ImageJobCancelledError("Cancelled before quality-gate attempt")
                seed_i = fg.derive_retry_seed(int(seed), idx)
                att_progress = None
                if on_progress is not None:
                    if idx == 0:
                        att_progress = on_progress
                    else:
                        def _retry_prog(st: int, mx: int, stage: str, _i: int = idx, _r: int = retries) -> None:
                            on_progress(st, mx, f"Retry {_i}/{_r}: {stage}")
                        att_progress = _retry_prog
                _png, rgb_u8, timing = self._generate_once(
                    prompt,
                    size=size,
                    ref_images=ref_images,
                    raw_ref_bytes=raw_ref_bytes,
                    seed=seed_i,
                    steps=steps,
                    min_generation_area=min_generation_area,
                    fast_png=True,
                    encode_png=False,
                    ref_max_short_edge=ref_max_short_edge,
                    init_image=init_image,
                    denoise=denoise,
                    on_progress=att_progress,
                    cancel_event=cancel_event,
                )
                rep = fg.evaluate_frames(rgb_u8[None, ...], thresholds=img_thresholds)
                p16_f = float(rep.max_p16)
                rank = _image_gate_rank(rep)
                att = {
                    "attempt": idx + 1,
                    "seed": seed_i,
                    "passed": bool(rep.passed),
                    "max_p16": round(p16_f, ROUND_TIMING_DIGITS),
                    "max_p8": round(float(rep.max_p8), ROUND_TIMING_DIGITS),
                    "failures": list(rep.failures),
                }
                attempts.append(att)
                if rank < best_rank or best_rgb is None:
                    best_rank = rank
                    best_rgb, best_timing, best_att = rgb_u8, timing, att
                if rep.passed:
                    timing["quality_gate"] = {
                        "enabled": True,
                        "passed": True,
                        "attempts": len(attempts),
                        "chosen_seed": seed_i,
                        "effective_seed": seed_i,
                        "max_p16": att["max_p16"],
                        "max_p8": att["max_p8"],
                        "failures": [],
                        "history": attempts,
                    }
                    return rgb_u8, timing
            rep_att = best_att if best_att is not None else (attempts[-1] if attempts else None)
            best_timing["quality_gate"] = {
                "enabled": True,
                "passed": False,
                "attempts": len(attempts),
                "chosen_seed": None,
                "effective_seed": int(rep_att["seed"]) if rep_att is not None else int(seed),
                "max_p16": rep_att["max_p16"] if rep_att is not None else 0.0,
                "max_p8": rep_att["max_p8"] if rep_att is not None else 0.0,
                "failures": list(rep_att["failures"]) if rep_att is not None else ["unknown"],
                "history": attempts,
            }
            assert best_rgb is not None
            return best_rgb, best_timing

        _png, rgb_u8, timing = self._generate_once(
            prompt,
            size=size,
            ref_images=ref_images,
            raw_ref_bytes=raw_ref_bytes,
            seed=seed,
            steps=steps,
            min_generation_area=min_generation_area,
            fast_png=True,
            encode_png=False,
            ref_max_short_edge=ref_max_short_edge,
            init_image=init_image,
            denoise=denoise,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
        return rgb_u8, timing

    def generate(
        self,
        prompt: str,
        *,
        size: str | None = None,
        ref_images: list[Image.Image] | None = None,
        raw_ref_bytes: list[bytes | None] | None = None,
        seed: int = DEFAULT_SEED,
        steps: int | None = None,
        min_generation_area: int = DEFAULT_MIN_GENERATION_AREA,
        fast_png: bool = True,
        ref_max_short_edge: int = 0,
        quality_gate: bool = False,
        max_retries: int = MAX_QUALITY_GATE_RETRIES,
        embed_metadata: bool = True,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
        output_quality: int = DEFAULT_OUTPUT_QUALITY,
        init_image: Image.Image | None = None,
        denoise: float = MAX_DENOISE,
        on_progress: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        is_warmup: bool = False,
    ) -> tuple[bytes, dict[str, Any]]:
        """Run full 4x P150 MiniMax-H3-Image generation (T2I or 1..16-ref edit) -> (image_bytes, timing_dict)."""
        out_fmt = validate_output_format(output_format)
        out_qual = validate_output_quality(output_quality)
        if quality_gate:
            rgb_u8, timing = self.generate_rgb(
                prompt,
                size=size,
                ref_images=ref_images,
                raw_ref_bytes=raw_ref_bytes,
                seed=seed,
                steps=steps,
                min_generation_area=min_generation_area,
                ref_max_short_edge=ref_max_short_edge,
                quality_gate=True,
                max_retries=max_retries,
                init_image=init_image,
                denoise=denoise,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
            qg_info = timing.get("quality_gate") or {}
            win_seed = qg_info.get("effective_seed")
            if win_seed is None:
                win_seed = qg_info.get("chosen_seed")
            eff_seed = int(seed if win_seed is None else win_seed)
            eff_steps = int(steps if steps is not None else max(1, len(getattr(self, "pdd_sigmas", PDD_DEFAULT_SIGMAS)) - 1))
            chunks = (
                build_png_metadata_chunks(
                    prompt=prompt,
                    seed=eff_seed,
                    size=str(timing.get("out_size") or f"{rgb_u8.shape[1]}x{rgb_u8.shape[0]}"),
                    steps=eff_steps,
                    n_refs=int(timing.get("n_refs", len(ref_images or ()))),
                )
                if embed_metadata
                else None
            )
            t_png0 = time.perf_counter()
            out_bytes = encode_image_output(
                rgb_u8,
                output_format=out_fmt,
                output_quality=out_qual,
                fast_png=fast_png,
                text_chunks=chunks,
            )
            t_png = time.perf_counter() - t_png0
            timing["png_s"] = round(t_png, ROUND_TIMING_DIGITS)
            timing["png_bytes"] = len(out_bytes)
            timing["output_format"] = out_fmt
            timing["total_s"] = round(float(timing.get("total_s", 0.0)) + t_png, ROUND_TIMING_DIGITS)
            return out_bytes, timing
        out_bytes, _rgb, timing = self._generate_once(
            prompt,
            size=size,
            ref_images=ref_images,
            raw_ref_bytes=raw_ref_bytes,
            seed=seed,
            steps=steps,
            min_generation_area=min_generation_area,
            fast_png=fast_png,
            ref_max_short_edge=ref_max_short_edge,
            embed_metadata=embed_metadata,
            output_format=out_fmt,
            output_quality=out_qual,
            init_image=init_image,
            denoise=denoise,
            on_progress=on_progress,
            cancel_event=cancel_event,
            is_warmup=is_warmup,
        )
        return out_bytes, timing

    def _generate_once(
        self,
        prompt: str,
        *,
        size: str | None = None,
        ref_images: list[Image.Image] | None = None,
        raw_ref_bytes: list[bytes | None] | None = None,
        seed: int = DEFAULT_SEED,
        steps: int | None = None,
        min_generation_area: int = DEFAULT_MIN_GENERATION_AREA,
        fast_png: bool = True,
        encode_png: bool = True,
        decode_vae: bool = True,
        ref_max_short_edge: int = 0,
        embed_metadata: bool = True,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
        output_quality: int = DEFAULT_OUTPUT_QUALITY,
        init_image: Image.Image | None = None,
        denoise: float = MAX_DENOISE,
        on_progress: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        is_warmup: bool = False,
    ) -> tuple[bytes, np.ndarray | torch.Tensor, dict[str, Any]]:
        """Single-seed MiniMax-H3-Image pass returning (png_bytes, rgb_u8_or_latent, timing_dict)."""
        def _check_cancel(where: str) -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise ImageJobCancelledError(f"Cancelled during {where}")

        t_all0 = time.perf_counter()
        _check_cancel("startup")
        refs_in = list(ref_images or ())
        validate_ref_count(len(refs_in))
        eff_denoise = validate_denoise(denoise)
        eff_ref_max = resolve_ref_vae_max_short_edge(len(refs_in), ref_max_short_edge)

        fallback_sz = None
        if not size:
            if refs_in:
                fallback_sz = size_short_edge(refs_in[0].width, refs_in[0].height, IMAGE_REF_SHORT_EDGE, eff_ref_max)
            elif init_image is not None:
                fallback_sz = init_image.size
        gen_w, gen_h, target_w, target_h = resolve_generation_size(
            size, fallback_size=fallback_sz, min_generation_area=min_generation_area
        )

        sigmas = list(self.pdd_sigmas)
        if steps is not None:
            n_st = validate_pdd_steps(steps)
            if n_st != len(sigmas) - 1:
                src_x = np.linspace(0.0, 1.0, len(sigmas))
                dst_x = np.linspace(0.0, 1.0, n_st + 1)
                sigmas = [float(v) for v in np.interp(dst_x, src_x, sigmas)]
                sigmas[0] = float(self.pdd_sigmas[0])
                sigmas[-1] = 0.0
        if eff_denoise < MAX_DENOISE:
            sigmas = list(build_denoise_sigmas(sigmas, eff_denoise))
        n_steps = len(sigmas) - 1

        # 1. Single-pass parallel ref prep + Qwen3-VL-32B conditioning (with media_key ViT hit reuse!)
        if on_progress is not None:
            on_progress(0, n_steps, "Encoding Prompt & Refs")
        _check_cancel("qwen_encode")
        t_q0 = time.perf_counter()
        q_hasher = hashlib.blake2b(digest_size=REF_HASH_BYTES)
        q_hasher.update(IMAGE_PICTURE_LABEL.encode("utf-8"))
        q_hasher.update(b"\x00")
        q_hasher.update(prompt.encode("utf-8"))
        prepped_refs = (
            self._prepare_ref_images(refs_in, ref_max_short_edge=ref_max_short_edge, raw_ref_bytes=raw_ref_bytes)
            if refs_in
            else []
        )
        for entry in prepped_refs:
            q_hasher.update(entry["vis_key"])
        q_key = q_hasher.digest()
        q_cached = self._qwen_encode_lru.get(q_key)
        txt_refined_cached: torch.Tensor | None = None
        if q_cached is not None:
            self._qwen_encode_lru.move_to_end(q_key)
            cond_raw, text_tags, txt_refined_cached = q_cached
        else:
            # Defer trace release until an actual card-allocating Qwen encode miss
            self.release_all_traces(include_dit=True, drop_large_kv=True)
            q_res = None
            if prepped_refs and hasattr(self.qwen, "_vit_media_cache"):
                try:
                    key_only_imgs = [{"media_key": entry["vis_key"], "data": None} for entry in prepped_refs]
                    try:
                        q_res = self.qwen.encode(
                            prompt, images=key_only_imgs, picture_label=IMAGE_PICTURE_LABEL, allow_neg_trace=False
                        )
                    except TypeError:
                        q_res = self.qwen.encode(prompt, images=key_only_imgs, picture_label=IMAGE_PICTURE_LABEL)
                except KeyError as kexc:
                    if not (kexc.args and kexc.args[0] == "vit_cache_miss"):
                        raise
                    q_res = None
            if q_res is None:
                def _entry_vis_arr(entry: dict[str, Any]) -> np.ndarray:
                    va = entry.get("vis_arr")
                    if va is not None:
                        return va
                    src_im = entry.get("pil_img") if entry.get("pil_img") is not None else refs_in[entry["idx"]]
                    rgb_src = _normalize_pil_to_rgb(src_im)
                    va = np.asarray(_pil_resize_rgb(rgb_src, entry["vis_wh"]), dtype=np.uint8)
                    entry["vis_arr"] = va
                    return va

                if prepped_refs and hasattr(self.qwen, "_vit_media_cache"):
                    vision_items: Any = [
                        {"media_key": entry["vis_key"], "data": torch.from_numpy(_entry_vis_arr(entry).copy()).unsqueeze(0)}
                        for entry in prepped_refs
                    ]
                elif prepped_refs:
                    vision_items = [torch.from_numpy(_entry_vis_arr(entry).copy()).unsqueeze(0) for entry in prepped_refs]
                else:
                    vision_items = None
                try:
                    q_res = self.qwen.encode(
                        prompt, images=vision_items, picture_label=IMAGE_PICTURE_LABEL, allow_neg_trace=False
                    )
                except TypeError:
                    q_res = self.qwen.encode(prompt, images=vision_items, picture_label=IMAGE_PICTURE_LABEL)
            cond_raw = q_res["cond"].detach().cpu().contiguous()  # [1, L_txt, 5120] bf16
            text_tags = q_res["minimax_token_tags"].detach().cpu().contiguous()  # [L_txt] long
        t_qwen = time.perf_counter() - t_q0

        # 2. DP=4 VAE Encode of 1..16 reference images (per-ref (blake2b_raw_bytes, target_w, target_h) LRU!)
        _check_cancel("ref_vae_encode")
        t_enc0 = time.perf_counter()
        ref_latents = self.encode_ref_images_batched(
            refs_in, ref_max_short_edge=ref_max_short_edge, raw_ref_bytes=raw_ref_bytes, _prepped=prepped_refs
        )
        t_ref_enc = time.perf_counter() - t_enc0
        ref_cache_snap = dict(getattr(self, "_last_ref_cache_stats", {"hits": 0, "misses": 0}))

        # Ensure Image DiT weights are resident (Mode B swap hook if active, 0.00s in Mode A)
        _check_cancel("before_dit")
        t_swap0 = time.perf_counter()
        if self._on_before_dit is not None:
            self._on_before_dit()
        t_swap = time.perf_counter() - t_swap0

        # 3. Card TP=4 BF16 TokenRefiner (cached alongside Qwen output in host-RAM LRU -> 0.000s warm!)
        t_tr0 = time.perf_counter()
        if txt_refined_cached is not None:
            txt_refined = txt_refined_cached
        else:
            txt_refined = self.dit.refine_text(cond_raw[0])  # [L_txt, 5376] bf16
            if not is_warmup:
                self._qwen_encode_lru[q_key] = (cond_raw, text_tags, txt_refined.detach().cpu().contiguous())
                while len(self._qwen_encode_lru) > QWEN_ENCODE_LRU_MAX:
                    self._qwen_encode_lru.popitem(last=False)
        t_refiner = time.perf_counter() - t_tr0

        # 4. Build PackedLayout, condition rows (noise_aug=0.999), and initial Gaussian noise (CPU generator!)
        lat_h = gen_h // VAE_RATIO
        lat_w = gen_w // VAE_RATIO
        pad_h = ((lat_h + 1) // 2) * 2
        pad_w = ((lat_w + 1) // 2) * 2
        text_len = int(txt_refined.shape[0])
        ref_shapes = [(int(z.shape[-2]), int(z.shape[-1])) for z in ref_latents]
        segments, pos_ids, ref_meta = build_image_packed_layout(text_len, pad_h, pad_w, ref_shapes)
        s_tot = segments[-1][1]

        cond_rows_list: list[torch.Tensor] = []
        for z_ref in ref_latents:
            r = patchify_image(z_ref.float())
            gen_r = torch.Generator("cpu").manual_seed(int(seed))
            r = VISUAL_COND_TIMESTEP * r + (1.0 - VISUAL_COND_TIMESTEP) * torch.randn(r.shape, generator=gen_r, dtype=torch.float32)
            cond_rows_list.append(r)
        cond_rows = torch.cat(cond_rows_list, dim=0) if cond_rows_list else None

        gen_x = torch.Generator("cpu").manual_seed(int(seed))
        noise_x = torch.randn((1, LATENT_CHANNELS, 1, lat_h, lat_w), generator=gen_x, dtype=torch.float32)
        t_init_enc = 0.0
        if init_image is not None and eff_denoise < MAX_DENOISE:
            _check_cancel("init_vae_encode")
            t_ie0 = time.perf_counter()
            z_init = self.encode_init_image_latent(init_image, (gen_w, gen_h))
            t_init_enc = time.perf_counter() - t_ie0
            sig0 = float(sigmas[0])
            x = (1.0 - sig0) * z_init.float() + sig0 * noise_x
        else:
            x = noise_x

        rope_key = (text_len, pad_h, pad_w, tuple(ref_shapes))
        rc = self._dit_rope_cache.get(rope_key)
        if rc is None:
            rope_table = build_dit_rope_table(pos_ids, self.rope_inv_freq)
            r_hash = hashlib.blake2b(pos_ids.contiguous().view(torch.uint8).numpy().tobytes(), digest_size=REF_HASH_BYTES).hexdigest()
            self._dit_rope_cache[rope_key] = (rope_table, r_hash)
            while len(self._dit_rope_cache) > DIT_ROPE_CACHE_MAX:
                self._dit_rope_cache.popitem(last=False)
        else:
            self._dit_rope_cache.move_to_end(rope_key)
            rope_table, r_hash = rc

        txt_digest = hashlib.blake2b(txt_refined.contiguous().view(torch.uint8).numpy().tobytes(), digest_size=REF_HASH_BYTES).hexdigest()
        va, vb, _ = segments[-1]

        # 5. 6-Step PDD Denoising Loop (guidance_scale=1, no CFG!)
        _check_cancel("dit_start")
        rel_vae = getattr(self.vae_dec, "release_traces", None)
        if callable(rel_vae):
            rel_vae()
        dit_shape_sig = (s_tot, pad_h, pad_w)
        if getattr(self, "_last_dit_shape_sig", None) not in (None, dit_shape_sig):
            self.release_all_traces(include_dit=True, drop_large_kv=False)
        self._last_dit_shape_sig = dit_shape_sig
        if on_progress is not None:
            on_progress(0, n_steps, f"Denoising DiT 0/{n_steps}")
        t_dit0 = time.perf_counter()
        step_times: list[float] = []
        step_mod_segs: list[list[tuple[int, int, int]]] = []
        step_t_embs: list[torch.Tensor] = []
        step_v_rows: list[int] = []
        for s_idx in range(n_steps):
            t_val = 1.0 - float(sigmas[s_idx])
            seg_t = {"text": t_val, "video": t_val, "ref_img": max(t_val, VISUAL_COND_TIMESTEP)}
            unique_t = sorted({seg_t[k] for _, _, k in segments})
            t_row = {v: i for i, v in enumerate(unique_t)}
            step_mod_segs.append(build_mod_segments(segments, t_row, seg_t, text_tags))
            step_t_embs.append(interpolate_adaln_t(self.adaln_t_table, unique_t))
            step_v_rows.append(t_row[t_val])

        def _on_dit_step(done_step: int, tot_steps: int) -> None:
            if on_progress is not None:
                on_progress(done_step, tot_steps, f"Denoising DiT {done_step}/{tot_steps}")

        uniform_layout = (
            n_steps > 0
            and all(ms == step_mod_segs[0] for ms in step_mod_segs)
            and all(vr == step_v_rows[0] for vr in step_v_rows)
            and all(int(te.shape[0]) == int(step_t_embs[0].shape[0]) for te in step_t_embs)
            and callable(getattr(self.dit, "run_image_pdd_loop", None))
        )
        try:
            if uniform_layout:
                n_rows = int(step_t_embs[0].shape[0]) * MOD_ROWS_PER_TIMESTEP
                self.dit.set_context(rope_table, step_mod_segs[0], n_rows, s_tot, rope_hash=r_hash)
                self.dit.set_oncard({"kinds": segments, "final": [[va, vb, step_v_rows[0]]], "ref_meta": ref_meta}, s_tot)
                x_pad = torch.nn.functional.pad(x, (0, pad_w - lat_w, 0, pad_h - lat_h)) if (pad_h > lat_h or pad_w > lat_w) else x
                pdd_kw: dict[str, Any] = {"cond_rows": cond_rows, "txt_key": txt_digest}
                if on_progress is not None:
                    pdd_kw["on_step"] = _on_dit_step
                if cancel_event is not None:
                    pdd_kw["cancel_event"] = cancel_event
                v_final, step_times = self.dit.run_image_pdd_loop(
                    txt_refined,
                    patchify_image(x_pad),
                    sigmas,
                    step_t_embs,
                    **pdd_kw,
                )
                x = unpatchify_image(v_final, pad_h, pad_w)[:, :, :, :lat_h, :lat_w]
            else:
                for s_idx in range(n_steps):
                    _check_cancel(f"dit_step_{s_idx + 1}")
                    ts0 = time.perf_counter()
                    sig = float(sigmas[s_idx])
                    sig_next = float(sigmas[s_idx + 1])
                    t_emb = step_t_embs[s_idx]
                    n_rows = int(t_emb.shape[0]) * MOD_ROWS_PER_TIMESTEP

                    self.dit.set_context(rope_table, step_mod_segs[s_idx], n_rows, s_tot, rope_hash=r_hash)
                    self.dit.set_oncard({"kinds": segments, "final": [[va, vb, step_v_rows[s_idx]]], "ref_meta": ref_meta}, s_tot)

                    x_pad = x
                    if pad_h > lat_h or pad_w > lat_w:
                        x_pad = torch.nn.functional.pad(x, (0, pad_w - lat_w, 0, pad_h - lat_h))
                    v_cur = patchify_image(x_pad)
                    v_all = torch.cat([cond_rows, v_cur], dim=0) if cond_rows is not None else v_cur

                    io_d: dict[str, torch.Tensor] = {"v": v_all, "t_emb": t_emb}
                    if s_idx == 0:
                        io_d["txt"] = txt_refined
                    out_d = self.dit.run_io(io_d, "both", sigma_v=sig, txt_key=txt_digest, sample_sigmas=sigmas)
                    pred_lat = -unpatchify_image(out_d["v"], pad_h, pad_w)[:, :, :, :lat_h, :lat_w]
                    x = pdd_euler_step(x, pred_lat, sig, sig_next)
                    step_times.append(round(time.perf_counter() - ts0, ROUND_TIMING_DIGITS))
                    _on_dit_step(s_idx + 1, n_steps)
                    _check_cancel(f"dit_step_{s_idx + 1}_post")
        except RuntimeError as exc:
            if type(exc).__name__ == "ImageStepCancelledError":
                raise ImageJobCancelledError(str(exc)) from exc
            raise
        finally:
            if is_warmup:
                self._last_dit_shape_sig = None
        t_dit = time.perf_counter() - t_dit0

        # 6. DP=4 24L Image VAE Decode + Optional LANCZOS resize + Optional Rust fdeflate PNG
        if not decode_vae:
            t_total = time.perf_counter() - t_all0
            out_fmt = validate_output_format(output_format)
            timing = {
                "total_s": round(t_total, ROUND_TIMING_DIGITS),
                "qwen_s": round(t_qwen, ROUND_TIMING_DIGITS),
                "ref_enc_s": round(t_ref_enc, ROUND_TIMING_DIGITS),
                "ref_cache_hits": ref_cache_snap["hits"],
                "ref_cache_misses": ref_cache_snap["misses"],
                "ref_nvme_hits": int(getattr(self, "_last_ref_nvme_hits", 0)),
                "swap_s": round(t_swap, ROUND_TIMING_DIGITS),
                "refiner_s": round(t_refiner, ROUND_TIMING_DIGITS),
                "dit_s": round(t_dit, ROUND_TIMING_DIGITS),
                "vae_s": 0.0,
                "png_s": 0.0,
                "steps_s": step_times,
                "S": s_tot,
                "gen_size": f"{gen_w}x{gen_h}",
                "out_size": f"{target_w}x{target_h}",
                "n_refs": len(refs_in),
                "ref_max_short_edge": eff_ref_max,
                "png_bytes": 0,
                "output_format": out_fmt,
                "_gen_wh": (gen_w, gen_h),
                "_target_wh": (target_w, target_h),
            }
            if init_image is not None or eff_denoise < MAX_DENOISE:
                timing["init_enc_s"] = round(t_init_enc, ROUND_TIMING_DIGITS)
                timing["denoise"] = round(eff_denoise, ROUND_TIMING_DIGITS)
            return b"", x, timing

        _check_cancel("vae_decode")
        if on_progress is not None:
            on_progress(n_steps, n_steps, "Decoding Image VAE")
        t_vae0 = time.perf_counter()
        rgb_u8 = self.decode_image_latent(x)
        t_vae = time.perf_counter() - t_vae0

        t_png0 = time.perf_counter()
        out_fmt = validate_output_format(output_format)
        out_qual = validate_output_quality(output_quality)
        if (gen_w, gen_h) != (target_w, target_h):
            rgb_u8 = np.asarray(Image.fromarray(rgb_u8, mode="RGB").resize((target_w, target_h), Image.LANCZOS), dtype=np.uint8)
        if encode_png:
            meta_chunks = (
                build_png_metadata_chunks(
                    prompt=prompt,
                    seed=int(seed),
                    size=f"{target_w}x{target_h}",
                    steps=int(n_steps),
                    n_refs=len(refs_in),
                )
                if embed_metadata
                else None
            )
            png_bytes = encode_image_output(
                rgb_u8,
                output_format=out_fmt,
                output_quality=out_qual,
                fast_png=fast_png,
                text_chunks=meta_chunks,
            )
        else:
            png_bytes = b""
        t_png = time.perf_counter() - t_png0

        t_total = time.perf_counter() - t_all0
        if not is_warmup:
            self._stats["requests"] += 1
            self._stats["last_s"] = round(t_total, ROUND_TIMING_DIGITS)
        timing = {
            "total_s": round(t_total, ROUND_TIMING_DIGITS),
            "qwen_s": round(t_qwen, ROUND_TIMING_DIGITS),
            "ref_enc_s": round(t_ref_enc, ROUND_TIMING_DIGITS),
            "ref_cache_hits": ref_cache_snap["hits"],
            "ref_cache_misses": ref_cache_snap["misses"],
            "ref_nvme_hits": int(getattr(self, "_last_ref_nvme_hits", 0)),
            "swap_s": round(t_swap, ROUND_TIMING_DIGITS),
            "refiner_s": round(t_refiner, ROUND_TIMING_DIGITS),
            "dit_s": round(t_dit, ROUND_TIMING_DIGITS),
            "vae_s": round(t_vae, ROUND_TIMING_DIGITS),
            "png_s": round(t_png, ROUND_TIMING_DIGITS),
            "steps_s": step_times,
            "S": s_tot,
            "gen_size": f"{gen_w}x{gen_h}",
            "out_size": f"{target_w}x{target_h}",
            "n_refs": len(refs_in),
            "ref_max_short_edge": eff_ref_max,
            "png_bytes": len(png_bytes),
            "output_format": out_fmt,
        }
        if init_image is not None or eff_denoise < MAX_DENOISE:
            timing["init_enc_s"] = round(t_init_enc, ROUND_TIMING_DIGITS)
            timing["denoise"] = round(eff_denoise, ROUND_TIMING_DIGITS)
        return png_bytes, rgb_u8, timing


# ---- HTTP Facade Delegates & Class Proxies (per-module _ENG_SELF proxy) -------------------------

def _parse_multipart_form(content_type: str, body: bytes) -> tuple[dict[str, str], list[bytes]]:
    return _img_http._parse_multipart_form(_ENG_SELF, content_type, body)

def _decode_image_bytes(raw: bytes) -> Image.Image:
    return _img_http._decode_image_bytes(_ENG_SELF, raw)

def _decode_b64_image_with_raw(item: str) -> tuple[Image.Image, bytes]:
    return _img_http._decode_b64_image_with_raw(_ENG_SELF, item)

def _normalize_image_model(raw: Any) -> str:
    return _img_http._normalize_image_model(_ENG_SELF, raw)

def _decode_b64_image(item: str) -> Image.Image:
    return _img_http._decode_b64_image(_ENG_SELF, item)

def _parse_image_http_request(ct: str, body: bytes, path: str) -> dict[str, Any]:
    return _img_http._parse_image_http_request(_ENG_SELF, ct, body, path)

def _run_image_batch_with_overlapped_png(
    engine: Any,
    req: dict[str, Any],
    *,
    on_progress: Callable[[int, int, str, int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return _img_http._run_image_batch_with_overlapped_png(_ENG_SELF, engine, req, on_progress=on_progress, cancel_event=cancel_event)

def _import_image_scheduler():
    return _img_http._import_image_scheduler(_ENG_SELF)

def _validate_optional_sched_tag(raw: Any, label: str) -> str | None:
    return _img_http._validate_optional_sched_tag(_ENG_SELF, raw, label)

def _verify_image_owner_token(token_file: Path, presented: str | None) -> bool:
    return _img_http._verify_image_owner_token(_ENG_SELF, token_file, presented)

def _image_timing_to_stages(timing: dict[str, Any] | None) -> dict[str, float] | None:
    return _img_http._image_timing_to_stages(_ENG_SELF, timing)


class _SyncImageRunTracker(_img_http._SyncImageRunTracker):
    _ENG_MOD = _ENG_SELF


class _AsyncImageJobStore(_img_http._AsyncImageJobStore):
    _ENG_MOD = _ENG_SELF


class _ReusableImageHTTPServer(_img_http._ReusableImageHTTPServer):
    _ENG_MOD = _ENG_SELF


def start_image_http_background(
    engine: MiniMaxH3ImageEngine,
    host: str,
    port: int,
    device_lock: Any,
    *,
    prio: int = 1,
    dram_mode: str = "all_resident",
    metrics_provider: Callable[[], dict[str, Any]] | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    return _img_http.start_image_http_background(_ENG_SELF, engine, host, port, device_lock, prio=prio, dram_mode=dram_mode, metrics_provider=metrics_provider)
