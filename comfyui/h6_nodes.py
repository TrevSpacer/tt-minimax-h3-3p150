# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""H6 — ComfyUI custom nodes that run H3's 50 DiT blocks on the P150s.

Drop into `ComfyUI/custom_nodes/`. Three nodes, and each exists for a measured reason:

`MiniMaxH3CondSave` / `MiniMaxH3CondLoad`
    🔴 FORCED BY HOST RAM, NOT BY TASTE. H3's text encoder is **Qwen3-VL-32B** (~64 GiB in bf16)
    and every host in this fleet has 60-62 GiB. The encoder and the DiT CANNOT be co-resident;
    host only survives by swapping them through `--cache-none`, and host was OOM-killed attempting
    the whole pipeline in one process (2026-08-07, "got prompt" then nothing).
    So conditioning is computed ONCE, on a host with no cards, and cached to disk. The card run
    never loads the text encoder at all.
    🔑 Free consequence worth having: conditioning is prompt-dependent but step-, seed- and
    sampler-independent, so every future clip on the same prompt skips the 32B encode entirely.

`MiniMaxH3TTCard`
    Routes the model's 50 DiT blocks to `h6_server.py` (running in the ttnn container, holding
    the stack resident on the cards) via ComfyUI's own
    `set_model_patch_replace(..., "dit", "double_block", i)` extension point. Nothing in the
    vendor tree is edited. Everything else -- embedders, token refiner, AdaLN curve lookup, the
    final layer, the AV sigma-shift carry, `res_multistep`, both VAEs, muxing -- stays in
    exercised vendor code, because the 50 blocks are ~99 % of the compute and the only part with
    an oracle row behind it (`R-H4-2`, `R-H5-1`).
    🔴 THIS PROCESS NEVER IMPORTS ttnn. ComfyUI runs in its native venv; the cards are reached
       over a unix socket on the bind mount. See `h6_server.py` for why.

🔴 THE STACK IS FUSED AT BLOCK 0, DELIBERATELY. ComfyUI's hook is per-block, but the arguments it
   passes (`t_emb`, `mod_segments`, `rope_freqs`) are loop-invariant, so block 0's patch runs ALL
   50 blocks on the cards and blocks 1-49 return their input untouched. The composition is
   identical; what changes is traffic. Per-block round-tripping would move S x 5376 x 2 B each
   way, 50 times -- **34 GiB of PCIe per step at 768p against ~22 s of compute**, on links this
   fleet has already measured as degraded (x8/x8/x8/x4, LTX register R62). Fused: 0.7 GiB.
   ⚠️ Blocks 1-49 returning identity is NOT "blocks skipped". If you ever install the patch on a
   subset of blocks, this is silently wrong -- it is installed on all `num_layers` or none.
"""

from collections import OrderedDict
import atexit
import hashlib
import io
import json
import logging
import math
import os
import socket
import struct
import sys
import threading
import time
import types
import weakref

import torch

SAFETENSORS_HDR_LEN_BYTES = 8
SAFETENSORS_HDR_MAX_BYTES = 64 * 1024 * 1024


# =============================================================================================
# 🎯 H-2c — THE 36 GiB OF DiT BLOCK WEIGHTS THIS PROCESS READS AND NEVER EXECUTES.
#
# `R-H18-2` measured it: `minimax_h3_ref2va_pruned_bf16.safetensors` is 37.463 GiB and **96.02 %
# of it is `blocks.*`** (35.971 GiB, 532 tensors) — every one of which `MiniMaxH3TTCard` replaces
# with a patch that either routes to the card server (block 0) or returns its input untouched
# (blocks 1-49).  The module docstring above is the proof: `set_model_patch_replace` is consulted
# by `comfy/ldm/minimax/model.py` BEFORE `block(...)` is called, so under the card graph the block
# modules are not merely cheap — they are NEVER ENTERED.
#
# 🔴 THE TIME HALF OF THIS LEVER IS ALREADY SPENT.  `R-CACHE-1` (2026-08-11) took 97.35 % of the
#    36.251 s by switching ONE tool from `--cache-none` to `--cache-classic`: −35.289 s/clip,
#    bit-identical.  **Do not price this file on the 33 s.**  What `--cache-classic` does NOT do
#    is give the memory back — it wins by KEEPING the bytes resident, and `R-CACHE-1` measured
#    host retention flat at 49.55/49.58/49.58 GiB across its arms.  ⇒ the axis this code owns is
#    **HOST RAM**, plus the head that clip 1 of every process still pays.
# 🔴 AND THE RAM AXIS IS WHERE THE PROGRAM IS ACTUALLY WALLED.  `R-H18-5`: the clip's host peak is
#    `UNETLoader` 48.74 GiB / sampler 41.55 GiB, "of which ~36 GiB is block weights it never
#    reads", and the box survives only on swap.  `R-HLEN-7` ② makes the pass-2 HOST wall the
#    binding term for clip length.  ⚠️ host has **zram only** — no NVMe swapfile — so it has less
#    slack than host, not more.
#
# THREE MODES, SELECTED BY `H3_BLOCK_WEIGHTS`.  Default `skip`.
#   `load`  the vendor path, byte for byte.  Nothing below runs.  **The kill switch, and the
#           control arm of this lane's own gate** — both arms therefore come out of THIS file
#           (`.lane-lens.md`: gate the patch that ships, not the prototype that proved the idea).
#   `free`  🎯 `H-2c-lite`.  Read as today; free the block parameters in `MiniMaxH3TTCard` the
#           moment the patches are installed.  Costs the read, wins the residency.
#   `skip`  🎯 `H-2c-full`.  Never read them at all: `safe_open` the non-`blocks.*` tensors only
#           and hand `blocks.*` to ComfyUI as **meta** tensors, which carry shape and dtype (so
#           `model_detection` still identifies the model exactly) and zero bytes.  The block
#           modules are then constructed by the vendor with `torch.empty` and — because every
#           `comfy.ops` class defines `reset_parameters` as a no-op — **never written to**, so
#           their pages are never faulted in.  `free` then drops the empty shells too.
#
# 🔴🔴 THE SILENT-DEFECT HAZARD, AND HOW IT IS CLOSED.  Under `free`/`skip` the block weights are
#    absent.  A graph WITHOUT `MiniMaxH3TTCard` would run those modules on uninitialised memory
#    and produce a clip of no model that exists — no shape check, no key check and no PCC gate
#    against a same-conditioning arm could see it (`.lane-lens.md`, GATE DISCIPLINE).
#    ⇒ every unloaded block's `forward` is REPLACED BY A RAISE.  A missing card router is now a
#    crash on the first block of the first step, not a plausible-looking video.  The guard is the
#    reason this lever is safe to default ON, and `--selftest` fires it.
# ⚠️ CONSEQUENCE, stated where somebody will hit it: **`h6_submit.py gencpu` — the CPU control arm
#    that deliberately drops node 201 — must run with `H3_BLOCK_WEIGHTS=load`.**  It will not
#    silently misbehave; it will raise and say so.
# =============================================================================================

_BW_MODES = ("load", "free", "skip")

# safetensors' own dtype names -> torch.  Parsed from the file header, never guessed.
_ST_DTYPE = {n: getattr(torch, a, None) for n, a in (
    ("BOOL", "bool"), ("U8", "uint8"), ("I8", "int8"), ("F8_E4M3", "float8_e4m3fn"),
    ("F8_E5M2", "float8_e5m2"), ("I16", "int16"), ("U16", "uint16"), ("F16", "float16"),
    ("BF16", "bfloat16"), ("I32", "int32"), ("U32", "uint32"), ("F32", "float32"),
    ("I64", "int64"), ("U64", "uint64"), ("F64", "float64"))}

_H2C = {"armed": False, "mode": None, "skipped_keys": 0, "skipped_bytes": 0,
        "dropped_meta": 0, "freed_bytes": 0, "guarded_blocks": 0}
_BLOCK_SKIP_TL = threading.local()


def _block_weight_mode():
    if getattr(_BLOCK_SKIP_TL, "active", False):
        return "skip"
    v = os.environ.get("H3_BLOCK_WEIGHTS", "skip").strip().lower() or "skip"
    if v not in _BW_MODES:
        raise RuntimeError(
            f"H3_BLOCK_WEIGHTS={v!r} is not one of {_BW_MODES}. "
            "An unrecognised value is refused rather than defaulted: a typo that silently "
            "selects the vendor path is a lever that reports success and does nothing.")
    return v


def _st_header(path):
    """Shape + dtype + byte extent of every tensor, WITHOUT reading a single weight byte.

    safetensors' own layout: `<u64 header_len><header_len bytes of JSON><data>`.  Parsing it here
    rather than calling `safe_open(...).get_slice(k).get_dtype()` keeps this independent of the
    binding's dtype spelling AND gives the exact `data_offsets` the report quotes as evidence.
    """
    with open(path, "rb") as fh:
        raw_len = fh.read(SAFETENSORS_HDR_LEN_BYTES)
        if len(raw_len) != SAFETENSORS_HDR_LEN_BYTES:
            raise ValueError(f"Truncated safetensors header length in {path}")
        n = struct.unpack("<Q", raw_len)[0]
        if n == 0 or n > SAFETENSORS_HDR_MAX_BYTES:
            raise ValueError(f"Invalid safetensors header size {n} B in {path} (max {SAFETENSORS_HDR_MAX_BYTES})")
        raw_hdr = fh.read(n)
        if len(raw_hdr) != n:
            raise ValueError(f"Truncated safetensors header ({len(raw_hdr)}/{n} B) in {path}")
        hdr = json.loads(raw_hdr)
    hdr.pop("__metadata__", None)
    return hdr


def _is_h3_dit(hdr):
    """Positive identification of H3's DiT checkpoint FROM ITS KEYS — never from its filename.

    `model_detection.py:362` uses exactly these two keys to recognise MiniMax H3, so this asks the
    same question the vendor asks.  Anything else falls through to the untouched vendor loader.
    """
    return ("video_patch_proj.weight" in hdr and "audio_patch_proj.weight" in hdr
            and any(k.startswith("blocks.") for k in hdr))


def _guard_block(mod, name):
    """Replace `mod.forward` with a raise.  Instance attribute, exactly as `MiniMaxH3VAETTCard`
    already does for the VAE decoder — `nn.Module._call_impl` reads `self.forward`."""
    def forward(*a, **k):
        raise RuntimeError(
            f"H-2c: DiT block '{name}' was EXECUTED, but its weights were deliberately not "
            f"loaded (H3_BLOCK_WEIGHTS={_H2C['mode']}). This graph has no MiniMaxH3TTCard, or "
            f"the patch was installed on a subset of blocks. Re-run with H3_BLOCK_WEIGHTS=load. "
            f"*** This raise exists so that a missing card router is a crash and not a "
            f"plausible-looking clip computed from uninitialised memory. ***")
    mod.forward = forward
    mod._h2c_guarded = name


def _arm_block_guards(dit, why):
    n = 0
    for i, b in enumerate(dit.blocks):
        _guard_block(b, f"blocks.{i}")
        n += 1
    _H2C["guarded_blocks"] = n
    print(f"[h2c] {n} DiT blocks guarded ({why}): calling one now RAISES", flush=True)
    return n


def _free_block_weights(dit):
    """`H-2c-lite`. Drop every parameter and buffer under `dit.blocks`.

    ⚠️ `model.clone()` is shallow in `self.model`, so this frees the UNETLoader's object too.
       That is correct and intended — nothing else in this process may read those weights — but
       it is why the guards above are installed in the same breath.
    """
    freed = 0
    with torch.inference_mode(False), torch.no_grad():
        for b in dit.blocks:
            for mod in b.modules():
                for nm, p in list(mod.named_parameters(recurse=False)):
                    if p is None:
                        continue
                    freed += p.nelement() * p.element_size()
                    mod.register_parameter(
                        nm,
                        torch.nn.Parameter(torch.empty(0, dtype=p.dtype, device=p.device), requires_grad=False),
                    )
                non_persist = getattr(mod, "_non_persistent_buffers_set", ())
                for nm, buf in list(mod.named_buffers(recurse=False)):
                    if buf is None or not torch.is_tensor(buf):
                        continue
                    freed += buf.nelement() * buf.element_size()
                    mod.register_buffer(
                        nm,
                        torch.empty(0, dtype=buf.dtype, device=buf.device),
                        persistent=(nm not in non_persist),
                    )
    _H2C["freed_bytes"] = freed
    return freed


def _lean_state_dict(path):
    """`safe_open` the checkpoint, materialising ONLY the non-`blocks.*` tensors.

    `blocks.*` come back as `device="meta"` — right shape, right dtype, zero bytes.  Everything
    downstream of here in `comfy/sd.py` reads only `.shape`, `.dtype` and `.nelement()` of those
    keys (`model_detection.py:362-390`, `utils.weight_dtype`, `utils.calculate_parameters`), all
    of which meta answers exactly.
    """
    import safetensors

    hdr = _st_header(path)
    sd, skipped, nbytes = {}, {}, 0
    with safetensors.safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata()
        for k in f.keys():
            if k.startswith("blocks."):
                info = hdr[k]
                dt = _ST_DTYPE.get(info["dtype"])
                if dt is None:
                    raise RuntimeError(f"H-2c: unknown safetensors dtype {info['dtype']!r} for {k}")
                shape = tuple(info["shape"])
                sd[k] = torch.empty(shape, dtype=dt, device="meta")
                skipped[k] = (shape, dt)
                a, b = info["data_offsets"]
                nbytes += b - a
            else:
                sd[k] = f.get_tensor(k)
    return sd, meta, skipped, nbytes


def _install_lean_loader():
    """Wrap two vendor entry points.  Both are no-ops unless `H3_BLOCK_WEIGHTS=skip` at CALL time.

    ⚠️ It refuses LOUDLY rather than silently doing nothing — same contract as the H18 timing hook.
    """
    try:
        import comfy.sd as _sd
        import comfy.model_base as _mb
    except Exception as e:                                        # pragma: no cover - host-only
        print(f"[h2c] H2C-LOADER-UNAVAILABLE: cannot import comfy ({e}) — "
              f"H3_BLOCK_WEIGHTS=skip will NOT take effect", flush=True)
        return
    if getattr(_sd.load_diffusion_model, "_h2c_wrapped", False):
        return
    orig_ldm = _sd.load_diffusion_model
    orig_lmw = _mb.BaseModel.load_model_weights

    def load_model_weights(self, sd, unet_prefix="", assign=False):
        # A meta tensor carries no data, so `param.copy_(meta)` raises. Dropping it is the only
        # possible meaning: leave the constructed (never-written, never-faulted) parameter alone.
        metas = [k for k, v in list(sd.items())
                 if torch.is_tensor(v) and v.device.type == "meta"]
        for k in metas:
            sd.pop(k)
        if metas:
            _H2C["dropped_meta"] = len(metas)
            if os.environ.get("H3_SUPPRESS_MISSING_BLOCKS_LOG", "1").strip() != "0":
                class _SkipBlocksMissingFilter(logging.Filter):
                    def filter(self, record):
                        try:
                            msg = record.getMessage()
                        except Exception:
                            return True
                        if msg.startswith("unet missing: [") and "'blocks." in msg:
                            inner = msg[msg.find("[") + 1 : msg.rfind("]")]
                            parts = [p.strip().strip("'\"") for p in inner.split(",") if p.strip()]
                            if parts and all(p.startswith("blocks.") for p in parts):
                                return False
                        return True

                root_log = logging.getLogger()
                flt = _SkipBlocksMissingFilter()
                root_log.addFilter(flt)
                try:
                    return orig_lmw(self, sd, unet_prefix, assign)
                finally:
                    root_log.removeFilter(flt)
        return orig_lmw(self, sd, unet_prefix, assign)

    def _reload_lean_diffusion_model(unet_path, model_options_copy, disable_dynamic_flag):
        prev = getattr(_BLOCK_SKIP_TL, "active", False)
        _BLOCK_SKIP_TL.active = True
        try:
            return load_diffusion_model(
                unet_path, model_options=dict(model_options_copy or {}), disable_dynamic=bool(disable_dynamic_flag)
            )
        finally:
            _BLOCK_SKIP_TL.active = prev

    def load_diffusion_model(unet_path, model_options=None, disable_dynamic=False):
        model_options = {} if model_options is None else model_options
        mode = _block_weight_mode()
        _H2C["mode"] = mode
        if mode != "skip" or not str(unet_path).lower().endswith((".safetensors", ".sft")):
            return orig_ldm(unet_path, model_options=model_options,
                            disable_dynamic=disable_dynamic)
        try:
            hdr = _st_header(unet_path)
        except Exception as e:
            print(f"[h2c] header unreadable ({e}) — vendor loader", flush=True)
            return orig_ldm(unet_path, model_options=model_options,
                            disable_dynamic=disable_dynamic)
        if not _is_h3_dit(hdr):
            return orig_ldm(unet_path, model_options=model_options,
                            disable_dynamic=disable_dynamic)

        t0 = time.perf_counter()
        sd, metadata, skipped, nbytes = _lean_state_dict(unet_path)
        # ⚠️ counted BEFORE the call: `load_diffusion_model_state_dict` POPS every key out of the
        #    dict it is handed, so reading `len(sd)` afterwards reports 0 and any arithmetic on it
        #    prints a negative tensor count. (It did, once, in this lane's first run.)
        n_total, n_skip = len(sd), len(skipped)
        model = _sd.load_diffusion_model_state_dict(
            sd, model_options=model_options, metadata=metadata,
            disable_dynamic=disable_dynamic)
        if model is None:
            raise RuntimeError(f"H-2c: could not detect model type of {unet_path} with "
                               f"{len(skipped)} block tensors handed over as meta. "
                               f"Re-run with H3_BLOCK_WEIGHTS=load and report this.")
        model.cached_patcher_init = (
            _reload_lean_diffusion_model,
            (unet_path, dict(model_options), bool(disable_dynamic)),
        )

        # 🔴 FITNESS, NOT PRESENCE (`R-SA2-2`). It is not enough that we skipped 532 keys; each
        #    one must correspond to a real constructed parameter of the SAME SHAPE, or we have
        #    skipped bytes that were going somewhere else.
        dm = model.model.diffusion_model
        named = dict(dm.named_parameters(recurse=True))
        named.update(dict(dm.named_buffers(recurse=True)))
        bad = []
        for k, (shape, dt) in skipped.items():
            p = named.get(k)
            if p is None:
                bad.append(f"{k}: skipped, but the constructed model has no such tensor")
            elif tuple(p.shape) != shape:
                bad.append(f"{k}: constructed {tuple(p.shape)} != checkpoint {shape}")
        if bad:
            raise RuntimeError("H-2c REFUSES: the skipped keys do not match the model that was "
                               "built for them (" + str(len(bad)) + " problems). First 5:\n  "
                               + "\n  ".join(bad[:5]))
        _H2C.update(armed=True, skipped_keys=len(skipped), skipped_bytes=nbytes)
        _arm_block_guards(dm, "H3_BLOCK_WEIGHTS=skip")
        print(f"[h2c] SKIPPED {n_skip} blocks.* tensors = "
              f"{nbytes / 2 ** 30:.3f} GiB never read; loaded "
              f"{n_total - n_skip} host-side tensors in {time.perf_counter() - t0:.3f} s",
              flush=True)
        return model

    load_diffusion_model._h2c_wrapped = True
    _sd.load_diffusion_model = load_diffusion_model
    _mb.BaseModel.load_model_weights = load_model_weights
    print(f"[h2c] loader hook ARMED (H3_BLOCK_WEIGHTS={_block_weight_mode()})", flush=True)


_install_lean_loader()


# ---------------------------------------------------------------------------------------------
# 🎯 H18 — PER-NODE WALL CLOCK. Off unless `H6_NODE_TIMING` names a file.
#
# 🔴 WHY THIS EXISTS AT ALL. `R-H12-1` reports `clip_s` (ComfyUI `execution_start` ->
#    `execution_success`) and `denoise_s` (the card server's own step clocks). Everything else in
#    the clip has only ever been reachable as `clip_s - denoise_s`, which the ledger calls the
#    "fixed tail" -- and which ALSO contains everything BEFORE the sampler. `H-2b` is that
#    difference minus a video-VAE number measured on a DIFFERENT HOST, i.e. a subtraction with two
#    vehicles: the exact shape that manufactured the phantom 28 % lever (`H8-B1`).
#    This hook replaces the subtraction with a measurement: one row per node, per prompt.
#
# 🔴 IT IS PURE LOGGING. It wraps `execution.execute`, awaits the original, and returns its result
#    unchanged. No node, dtype, shape, device or graph is touched -- so anything it measures is
#    Class A by construction. It is env-gated so that a run which does not ask for it cannot be
#    affected by it at all.
# ⚠️ It refuses LOUDLY rather than silently doing nothing: if ComfyUI's `execution.execute` is not
#    where this expects it, it prints `H18-TIMING-UNAVAILABLE` and leaves the executor alone. A
#    hook that quietly fails to install is a gate that cannot go red (`.lane-lens.md`).
# ---------------------------------------------------------------------------------------------
def _install_node_timing():
    path = os.environ.get("H6_NODE_TIMING", "").strip()
    if not path:
        return
    try:
        import execution as _ex
    except Exception as e:                                        # pragma: no cover - host-only
        print(f"[h18] H18-TIMING-UNAVAILABLE: cannot import execution ({e})", flush=True)
        return
    orig = getattr(_ex, "execute", None)
    if orig is None or not callable(orig):
        print("[h18] H18-TIMING-UNAVAILABLE: execution.execute is missing", flush=True)
        return
    import inspect
    if not inspect.iscoroutinefunction(orig):
        print("[h18] H18-TIMING-UNAVAILABLE: execution.execute is not a coroutine "
              "(ComfyUI shape changed; NOT patching)", flush=True)
        return
    if getattr(orig, "_h18_wrapped", False):
        return

    async def timed(server, dynprompt, caches, current_item, extra_data, executed, prompt_id,
                    *a, **k):
        try:
            cls = dynprompt.get_node(current_item)["class_type"]
        except Exception:
            cls = "?"
        t0 = time.perf_counter()
        w0 = time.time()
        try:
            return await orig(server, dynprompt, caches, current_item, extra_data, executed,
                              prompt_id, *a, **k)
        finally:
            rec = {"prompt_id": str(prompt_id), "node": str(current_item), "class": cls,
                   "t_start_epoch": round(w0, 6),
                   "wall_s": round(time.perf_counter() - t0, 6)}
            try:
                with open(path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            except Exception:
                pass

    timed._h18_wrapped = True
    _ex.execute = timed
    print(f"[h18] per-node timing ARMED -> {path}", flush=True)


_install_node_timing()


# h3-oncard 2026-10-13: per-process state of the on-card final layer / embedder (see `_Card.pick_oncard` and `_oc_install`).
#   ok     -- the node that installed the patch allows it (False under the step cache: it stores `out - x`, which the final/both reply is not)
#   cap    -- this forward's capture: "kinds" (the layout's segment table), "dtype", "mode", and the patch_proj INPUT rows under `both`
#   res    -- the server's {"v","a"} for this forward, consumed by the final-layer hook
#   okinds -- the kinds table the server holds an `octx` for (None until sent; reset when the connection rotates)
_OC_LRU_MAX = 4
_REFINER_LRU_MAX = 4
_H6_SHARED_MOD_NAME = "_h6_nodes_shared_state"


def _get_h6_shared_state():
    mod = sys.modules.get(_H6_SHARED_MOD_NAME)
    if mod is None:
        mod = types.ModuleType(_H6_SHARED_MOD_NAME)
        sys.modules[_H6_SHARED_MOD_NAME] = mod
    if not hasattr(mod, "oc"):
        mod.oc = {"ok": False, "cap": {}, "res": None, "okinds": None, "ofin": None, "known_kinds": [], "sock": None}
    if not hasattr(mod, "host_caches"):
        mod.host_caches = []
    if not hasattr(mod, "unload_hook_armed"):
        mod.unload_hook_armed = False
    return mod


_H6_SHARED = _get_h6_shared_state()
_OC = _H6_SHARED.oc
_H6_HOST_CACHES = _H6_SHARED.host_caches


def purge_h6_host_caches() -> int:
    """Clear all registered h6_nodes host-RAM LRU caches (preprocess_text_embeds, condition_proj, rope_freqs, txt_hash)."""
    cleared = 0
    alive_refs = []
    for ref in list(_H6_HOST_CACHES):
        c = ref() if isinstance(ref, weakref.ReferenceType) else ref
        if c is None:
            continue
        alive_refs.append(ref)
        try:
            cleared += len(c)
            c.clear()
        except Exception:
            pass
    _H6_HOST_CACHES[:] = alive_refs
    try:
        cleared += len(_Card.txt_hash_cache)
        _Card.txt_hash_cache.clear()
    except Exception:
        pass
    return cleared


def _install_comfy_unload_cache_hook() -> None:
    if _H6_SHARED.unload_hook_armed:
        return
    try:
        import comfy.model_management as mm  # type: ignore[import-not-found]
    except Exception:
        return
    orig_unload = getattr(mm, "unload_all_models", None)
    if not callable(orig_unload) or getattr(orig_unload, "_h6_cache_purge_wrapped", False):
        _H6_SHARED.unload_hook_armed = True
        return

    def _wrapped_unload_all_models(*a, **kw):
        try:
            purge_h6_host_caches()
        except Exception:
            pass
        seen_ids: set[int] = set()
        for mod_name, m in list(sys.modules.items()):
            if m is None or id(m) in seen_ids:
                continue
            mfile = str(getattr(m, "__file__", "") or "")
            mbase = os.path.basename(mfile)
            is_c3 = (
                mod_name in ("h3_3card_nodes", "custom_nodes.h3_3card_nodes")
                or mod_name.endswith(".h3_3card_nodes")
                or mod_name.endswith("/h3_3card_nodes")
                or mbase == "h3_3card_nodes.py"
            )
            is_tt_nodes = (
                "tt_minimax_h3" in mod_name
                or (mbase == "nodes.py" and "tt_minimax_h3" in mfile)
            )
            if is_c3:
                seen_ids.add(id(m))
                for fn_name in ("clear_ref_conditioning_caches", "discard_preencoded_streams"):
                    fn = getattr(m, fn_name, None)
                    if callable(fn):
                        try:
                            fn()
                        except Exception:
                            pass
            elif is_tt_nodes:
                seen_ids.add(id(m))
                fn = getattr(m, "clear_stack_cache", None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
        return orig_unload(*a, **kw)

    _wrapped_unload_all_models._h6_cache_purge_wrapped = True
    mm.unload_all_models = _wrapped_unload_all_models
    _H6_SHARED.unload_hook_armed = True


_install_comfy_unload_cache_hook()


def _check_comfy_interrupted():
    try:
        import comfy.model_management as mm  # type: ignore[import-not-found]

        fn = getattr(mm, "throw_exception_if_processing_interrupted", None)
        if callable(fn):
            fn()
    except ImportError:
        pass


class _Card:
    """Client for `h6_server.py`. One connection per process, reopened if the server restarts."""

    sock = None
    path = None
    ident = None        # identity of the SERVER we are connected to, not of the path
    wire = None         # h3-speed2: "bf16" when the server's `ctx` reply advertised it, else fp32 (the shipped wire)
    frame = None        # h3-hostgap: "raw" when the server's `ctx` reply advertised it AND $H6_FRAME allows it; None = the torch.save blob (old path)
    srv_oncard = None   # h3-oncard: what the server's `ctx` reply advertised ("off" if nothing); None = no ctx seen yet on this connection
    oncard = None       # h3-oncard: "final" | "both" when negotiated for the current layout (server advert AND $H6_ONCARD AND an `octx` sent); None = today's path
    srv_ctx_lru = 0     # server ctx LRU depth (>=4 keeps pos/neg x n_rows=6/9 hot)
    srv_ctx_raw = False # server accepts zero-pickle raw ctx & JSON octx
    srv_txt_key = False # server supports 16B txt_key wire skip on oncard=both
    srv_token_refiner = False  # server holds TP=2 BF16 condition_proj + token_refiner
    ctx_lru = []        # sigs currently resident in server's ctx LRU
    txt_key_lru = []    # (S, T, txt_key) triples resident in server's _txt_sp_cache
    H6_CONNECT_DEFAULT_TIMEOUT_S = 120.0
    H6_CONNECT_POLL_S = 0.25
    H6_RPC_POLL_S = 1.0
    H6_RPC_DEFAULT_TIMEOUT_S = 240.0
    H6_RECV_CHUNK_BYTES = 1 << 20
    TEXT_STATES_BATCHED_NDIM = 3
    conn_gen = 0
    txt_hash_cache = [] # tiny 4-entry [(tensor_ref, data_ptr, T, hex_digest), ...]
    _lock = threading.RLock()
    _RETRYABLE_OPS = frozenset({"ctx", "octx", "refine_text", "stat", "stats", "vae"})

    @classmethod
    def connect(cls, path, timeout_s=H6_CONNECT_DEFAULT_TIMEOUT_S):
        with cls._lock:
            return cls._connect_locked(path, timeout_s=timeout_s)

    @classmethod
    def _connect_locked(cls, path, timeout_s=H6_CONNECT_DEFAULT_TIMEOUT_S):
        # ⚠️ THE DOCSTRING ABOVE SAID "reopened if the server restarts" AND THE CODE DID NOT DO
        #    THAT — it keyed the cache on the PATH ALONE, so a server restarted at the SAME path
        #    handed back a dead file descriptor. Sibling of `R-H20-SOCK` (see MiniMaxH3VAETTCard):
        #    both are "the cached thing is still there" standing in for "the cached thing still
        #    WORKS". Kept cheap: no probe, just an explicit close of the old fd when we rotate,
        #    so a per-arm driver cannot leak one connection per arm either.
        #
        # 🔴🔴 AND THAT COMMENT DESCRIBED A FIX THAT WAS NEVER MADE — `R-H10-4`, 2026-08-14.
        #    Rotating "when the path changes" does nothing for the case it names, because a
        #    restarted server has the SAME path. The socket path is stable by design, so a
        #    resident ComfyUI could serve exactly ONE card-server lifetime and the next card
        #    session died on the first `sendall` with `BrokenPipeError [Errno 32]`. A comment
        #    that reads as a repair is worse than no comment: it stops the next reader looking.
        #
        # 🔑 THE FIX, AND WHY IT IS STILL CHEAP. Key the cache on the SERVER'S IDENTITY rather
        #    than on the path. `h6_server.py` writes a fresh `<sock-stem>.ready` after it binds
        #    and unlinks it at startup, so that file's mtime IS the server instance — and this
        #    function already opens it. No probe, no handshake, no extra round trip: one `stat`.
        ready = os.path.splitext(path)[0] + ".ready"

        def _ident():
            try:
                return os.stat(ready).st_mtime_ns
            except OSError:
                return None     # server gone or not yet up -> never a cache hit

        cur = _ident()
        if cls.sock is not None and cls.path == path and cls.ident is not None and cls.ident == cur:
            return cls.sock
        if cls.sock is not None:
            try:
                cls.sock.close()
            except Exception:
                pass
            print(f"[h6] rotating card-server connection {cls.path} (server changed or restarted)",
                  flush=True)
            cls.sock, cls.path, cls.ident = None, None, None
        cls.wire = None
        cls.frame = None
        cls.srv_oncard = cls.oncard = _OC["okinds"] = _OC["ofin"] = None
        cls.srv_ctx_lru = 0
        cls.srv_ctx_raw = False
        cls.srv_txt_key = False
        cls.srv_token_refiner = False
        cls.ctx_lru = []
        cls.txt_key_lru = []
        cls.txt_hash_cache = []
        _OC["known_kinds"] = []
        t0 = time.time()
        # the server spends minutes sharding 37.46 GiB onto the mesh before it binds;
        # fold connect() + ready JSON load into the retry loop so service restarts never race.
        s = None
        ident_now = None
        rinfo = None
        last_err: Exception | None = None
        while True:
            _check_comfy_interrupted()
            if os.path.exists(ready) and os.path.exists(path):
                cand = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    cand.settimeout(cls.H6_RPC_DEFAULT_TIMEOUT_S)
                    cand.connect(path)
                    ident_now = _ident()
                    with open(ready, "r", encoding="utf-8") as rfh:
                        rinfo = json.load(rfh)
                    if not isinstance(rinfo, dict):
                        raise ValueError("ready JSON is not an object")
                    s = cand
                    break
                except (FileNotFoundError, ConnectionRefusedError, json.JSONDecodeError, ValueError, OSError) as exc:
                    last_err = exc
                    try:
                        cand.close()
                    except OSError:
                        pass
                except BaseException:
                    try:
                        cand.close()
                    except OSError:
                        pass
                    raise
            if time.time() - t0 > timeout_s:
                detail = f" (last error: {last_err})" if last_err is not None else ""
                raise RuntimeError(f"h6 server never became ready at {path}{detail}")
            time.sleep(cls.H6_CONNECT_POLL_S)
        # 🔴 Re-read the identity AFTER the wait: on a cold start the file did not exist when we
        #    sampled it above, and caching `None` would make every later call miss and rotate.
        cls.sock, cls.path, cls.ident = s, path, ident_now
        cls.conn_gen += 1
        if rinfo.get("wire"):
            cls.wire = rinfo["wire"]
        if rinfo.get("frame") == "raw":
            cls.frame = cls.pick_frame(rinfo)
        if rinfo.get("oncard"):
            cls.srv_oncard = rinfo["oncard"]
        cls.srv_ctx_raw = bool(rinfo.get("engine") == "h6_stack_fast_081")
        cls.srv_token_refiner = bool(rinfo.get("token_refiner", False))
        print(f"[h6] connected to card server {path} ({rinfo})", flush=True)
        return s

    @classmethod
    def _send(cls, s, header, blob=b""):
        hb = json.dumps(header).encode()
        prev_to = s.gettimeout()
        s.settimeout(cls.H6_RPC_DEFAULT_TIMEOUT_S)
        try:
            s.sendall(struct.pack("<I", len(hb)) + struct.pack("<Q", len(blob)) + hb + blob)
        finally:
            try:
                s.settimeout(prev_to)
            except OSError:
                pass

    @classmethod
    def _recvn(cls, s, n, timeout_s=None):
        rpc_to = float(cls.H6_RPC_DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s)
        deadline = time.monotonic() + rpc_to
        prev_to = s.gettimeout()
        buf = bytearray()
        try:
            while len(buf) < n:
                _check_comfy_interrupted()
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"h6 server read timed out after {rpc_to:.1f}s ({len(buf)}/{n} bytes)")
                s.settimeout(min(cls.H6_RPC_POLL_S, rem))
                try:
                    c = s.recv(min(cls.H6_RECV_CHUNK_BYTES, n - len(buf)))
                except socket.timeout:
                    continue
                if not c:
                    raise ConnectionError("h6 server closed the connection")
                buf += c
            return bytes(buf)
        finally:
            try:
                s.settimeout(prev_to)
            except OSError:
                pass

    # h3-hostgap: RAW FRAMING of the per-step `run` exchange -- the twin of h6_server.py's send_raw / _recvn_into / raw_views (copies, not an
    # import: this file is deployed alone into ComfyUI's custom_nodes; the seam test pins that the two agree). Same bytes on the wire as the
    # pickle path carries inside its blob, minus four whole-tensor host copies per direction; the tensors come out bit-identical.
    RAW_ALIGN = 64
    ROPE_SIG_DIGEST_BYTES = 16
    TXT_KEY_LRU_MAX = 4

    @classmethod
    def rope_sig(cls, tag, tensor):
        arr = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
        mv = memoryview(arr)
        try:
            return f"{tag}:{hashlib.blake2b(mv, digest_size=cls.ROPE_SIG_DIGEST_BYTES).hexdigest()}"
        finally:
            mv.release()

    @classmethod
    def txt_sig(cls, src_tensor, txt_bf16, t_rows):
        ptr = int(src_tensor.data_ptr())
        ver = -1 if src_tensor.is_inference() else int(src_tensor._version)
        alive = []
        hit_dig = None
        for ref, r_ptr, r_ver, r_t, dig in cls.txt_hash_cache:
            obj = ref()
            if obj is None:
                continue
            alive.append((ref, r_ptr, r_ver, r_t, dig))
            if hit_dig is None and obj is src_tensor and r_ptr == ptr and r_ver == ver and r_t == t_rows:
                hit_dig = dig
        cls.txt_hash_cache = alive
        if hit_dig is not None:
            return hit_dig
        dig = hashlib.blake2b(
            memoryview(txt_bf16.contiguous().view(torch.uint8).numpy()),
            digest_size=cls.ROPE_SIG_DIGEST_BYTES,
        ).hexdigest()
        cls.txt_hash_cache.append((weakref.ref(src_tensor), ptr, ver, t_rows, dig))
        if len(cls.txt_hash_cache) > cls.TXT_KEY_LRU_MAX:
            cls.txt_hash_cache.pop(0)
        return dig


    @staticmethod
    def frame_pref():
        """$H6_FRAME (empty = absent) -> "raw" | "pickle"; a bad value is a ValueError. Read per `ctx`, so a worker can flip it per clip."""
        v = (os.environ.get("H6_FRAME") or "raw").strip().lower()
        if v not in ("pickle", "raw"):
            raise ValueError(f"H6_FRAME must be one of ('pickle', 'raw'), got {v!r}")
        return v

    @classmethod
    def pick_frame(cls, ctx_reply):
        """The framing for this connection's `run` exchange: raw only if the server advertised it AND $H6_FRAME does not veto."""
        return "raw" if (ctx_reply.get("frame") == "raw" and cls.frame_pref() == "raw") else None

    @staticmethod
    def oncard_pref():
        """$H6_ONCARD (empty = absent = follow the server) -> None | "off" | "final" | "both"; a bad value is a ValueError. Read per forward, so a worker can flip it per clip."""
        v = (os.environ.get("H6_ONCARD") or "").strip().lower()
        if v not in ("", "off", "final", "both"):
            raise ValueError(f"H6_ONCARD must be one of ('', 'off', 'final', 'both'), got {v!r}")
        return v or None

    @classmethod
    def pick_oncard(cls, adv):
        """The on-card IO level for this connection: nothing unless the server advertised one; $H6_ONCARD=off vetoes; unset follows the server; a request
        for more than the server offers is clamped DOWN to what it offers (the server's levels are ordered: `both` serves `final`)."""
        if adv not in ("final", "both"):
            return None
        pref = cls.oncard_pref()
        if pref == "off":
            return None
        return pref if pref == "final" else adv

    @classmethod
    def _send_raw(cls, s, header, tensors):
        tensors = {k: t.detach().cpu().contiguous() for k, t in tensors.items()}
        spec, off = [], 0
        for k, t in tensors.items():
            nb = t.numel() * t.element_size()
            spec.append([k, str(t.dtype).replace("torch.", ""), list(t.shape), off, nb])
            off += -(-nb // cls.RAW_ALIGN) * cls.RAW_ALIGN
        hb = json.dumps(dict(header, raw=spec)).encode()
        prev_to = s.gettimeout()
        s.settimeout(cls.H6_RPC_DEFAULT_TIMEOUT_S)
        try:
            s.sendall(struct.pack("<I", len(hb)) + struct.pack("<Q", off) + hb)
            for (_, _, _, _, nb), t in zip(spec, tensors.values()):
                if nb:
                    s.sendall(t.reshape(-1).view(torch.uint8).numpy())
                if -nb % cls.RAW_ALIGN:
                    s.sendall(bytes(-nb % cls.RAW_ALIGN))
        finally:
            try:
                s.settimeout(prev_to)
            except OSError:
                pass
        return off

    @classmethod
    def _recvn_into(cls, s, n, timeout_s=None):
        rpc_to = float(cls.H6_RPC_DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s)
        deadline = time.monotonic() + rpc_to
        prev_to = s.gettimeout()
        buf = torch.empty(n, dtype=torch.uint8)
        mv = memoryview(buf.numpy())
        got = 0
        try:
            while got < n:
                _check_comfy_interrupted()
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"h6 server raw read timed out after {rpc_to:.1f}s ({got}/{n} bytes)")
                s.settimeout(min(cls.H6_RPC_POLL_S, rem))
                try:
                    k = s.recv_into(mv[got:], n - got)
                except socket.timeout:
                    continue
                if not k:
                    raise ConnectionError("h6 server closed the connection")
                got += k
            return buf
        finally:
            try:
                s.settimeout(prev_to)
            except OSError:
                pass

    @staticmethod
    def _raw_views(spec, buf):
        return {k: (buf[off:off + nb].view(getattr(torch, dt)).reshape(shape) if nb
                    else torch.empty(shape, dtype=getattr(torch, dt)))
                for k, dt, shape, off, nb in spec}

    @classmethod
    def _recv(cls, s):
        # 🔴 H8-B1: the wait for the FIRST byte is the card's compute; first->last byte is the
        #    wire. Timed apart because "the socket seam costs X" is otherwise unfalsifiable --
        #    a single number for both would attribute 30 s of card time to the socket.
        t0 = time.perf_counter()
        b4 = cls._recvn(s, 4)
        t1 = time.perf_counter()
        hl = struct.unpack("<I", b4)[0]
        bl = struct.unpack("<Q", cls._recvn(s, 8))[0]
        h = json.loads(cls._recvn(s, hl))
        b = (cls._recvn_into(s, bl) if h.get("raw") else cls._recvn(s, bl)) if bl else b""
        if not h.get("ok"):
            raise RuntimeError(f"h6 server error: {h}")
        return h, b, t1 - t0, time.perf_counter() - t1

    T = {}          # H8-B1: timings of the most recent call. Instrument only.

    @classmethod
    def reset(cls):
        """Drop socket & per-connection LRU state cleanly (prevents framed desync after mid-render cancel)."""
        with cls._lock:
            if cls.sock is not None:
                try:
                    cls.sock.close()
                except Exception:
                    pass
            cls.sock = None
            cls.path = None
            cls.ident = None
            cls.wire = None
            cls.frame = None
            cls.srv_oncard = None
            cls.oncard = None
            cls.srv_ctx_lru = 0
            cls.srv_ctx_raw = False
            cls.srv_txt_key = False
            cls.srv_token_refiner = False
            cls.ctx_lru = []
            cls.txt_key_lru = []
            cls.txt_hash_cache = []
            _OC["res"] = None
            _OC["okinds"] = None
            _OC["ofin"] = None
            _OC["known_kinds"] = []

    @classmethod
    def call(cls, path, op, payload=None, hdr=None):
        with cls._lock:
            max_attempts = 2 if op in cls._RETRYABLE_OPS else 1
            for attempt in range(max_attempts):
                s = cls.connect(path)
                t0 = time.perf_counter()
                raw = payload is not None and op in ("run", "refine_text") and cls.frame == "raw"
                ctx_raw = payload is not None and op == "ctx" and cls.frame == "raw" and cls.srv_ctx_raw
                octx_json = payload is not None and op == "octx" and cls.frame == "raw" and cls.srv_ctx_raw
                blob = b""
                if payload is not None and not raw and not ctx_raw and not octx_json:
                    buf = io.BytesIO()
                    torch.save(payload, buf)
                    blob = buf.getvalue()
                t1 = time.perf_counter()
                try:
                    if raw:
                        n_out = cls._send_raw(s, dict(hdr or {}, op=op), payload)
                    elif ctx_raw:
                        rope_t = payload.get("rope")
                        t_map = {"rope": rope_t} if rope_t is not None else {}
                        chdr = dict(hdr or {}, op="ctx", segs=payload["segs"], n_rows=payload["n_rows"], S=payload["S"], rope_hash=payload.get("rope_hash", ""))
                        n_out = cls._send_raw(s, chdr, t_map)
                    elif octx_json:
                        ohdr = dict(hdr or {}, op="octx", info=payload)
                        cls._send(s, ohdr, b"")
                        n_out = 0
                    else:
                        cls._send(s, dict(hdr or {}, op=op), blob)
                        n_out = len(blob)
                    t2 = time.perf_counter()
                    h, b, t_wait, t_wire = cls._recv(s)
                    break
                except (BrokenPipeError, ConnectionResetError, EOFError, ConnectionError):
                    cls.reset()
                    if attempt + 1 < max_attempts:
                        continue
                    raise
                except RuntimeError as exc:
                    if "h6 server error:" not in str(exc):
                        cls.reset()
                    raise
                except BaseException:
                    cls.reset()
                    raise
            t3 = time.perf_counter()
            if not len(b):
                out = None
            elif h.get("raw"):
                out = cls._raw_views(h["raw"], b)
            else:
                out = torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)
            cls.T = {"ser_s": t1 - t0, "send_s": t2 - t1, "wait_s": t_wait, "wire_in_s": t_wire,
                     "deser_s": time.perf_counter() - t3,
                     "out_bytes": n_out, "in_bytes": len(b)}
            return h, out


if hasattr(_H6_SHARED, "card_cls"):
    _Card = _H6_SHARED.card_cls
else:
    _H6_SHARED.card_cls = _Card
    atexit.register(_Card.reset)


def _build_ref_meta(kinds, refs):
    """Attach exact semantic roles (ref_image vs ref_video + latent_t) to PackedLayout segments."""
    meta = []
    # Build queue of visual ref descriptors matching PackedLayout's exact ref_img emission order
    vis_refs = []
    if refs:
        for blk in refs:
            rk = str(blk.get("kind", ""))
            if rk == "image":
                vis_refs.append(("ref_image", 1))
            elif rk in ("video", "video_audio"):
                vis_refs.append(("ref_video", int(blk.get("latent_t", 1))))
    v_idx = 0
    for a, b, k in kinds:
        if k == "ref_img":
            if v_idx < len(vis_refs):
                role, lt = vis_refs[v_idx]
                v_idx += 1
            else:
                role, lt = ("ref_video" if (b - a) > 2048 else "ref_image"), 1
            meta.append({"start": a, "end": b, "role": role, "latent_t": lt})
        else:
            meta.append({"start": a, "end": b, "role": k})
    return meta


def _oc_kinds_valid_shape(kinds):
    if not kinds or kinds[0][0] != 0 or kinds[0][2] != "text":
        return False
    for (_, b0, _), (a1, _, _) in zip(kinds, kinds[1:]):
        if a1 != b0:
            return False
    return sum(1 for _, _, k in kinds if k == "text") == 1 and [k for _, _, k in kinds[-2:]] == ["audio", "video"]


def _oc_kinds(dit, x, context, payload):
    """The layout's segment table [[start, stop, kind], ...] for this forward -- the SAME `PackedLayout` the model is about to use."""
    try:
        mod = sys.modules[type(dit).__module__]
        ph, pw = dit.patch_size[1], dit.patch_size[2]
        sig = (context.shape[1], x[0].shape[2], -(-x[0].shape[3] // ph) * ph, -(-x[0].shape[4] // pw) * pw, x[1].shape[-1])
        payload = payload or {}
        lay = payload.get("layout")
        if lay is None or lay.signature != sig:
            lay = mod.PackedLayout(*sig, keyframes=payload.get("keyframes"), refs=payload.get("refs"), frame_count=payload.get("frame_count"))
        return [[int(a), int(b), str(k)] for a, b, k in lay.segments]
    except Exception as e:      # noqa: BLE001 -- the lever is optional; never break the sampler for it
        print(f"[h6] oncard: layout not available ({type(e).__name__}: {e}); staying on the host path", flush=True)
        return None


def _oc_finals(kinds, segs):
    """[[start, stop, t-row], [start, stop, t-row]] of the video and audio target streams: the last two layout segments, with the t-row read off
    the matching `mod_segments` entry (row // 3, as `FinalLayer`'s `video_seg` / `audio_seg`). None if the layout and mod_segments disagree."""
    out = []
    for a, b, k in (kinds[-1], kinds[-2]):
        rows = {r for sa, sb, r in segs if (sa, sb) == (a, b)}
        if k not in ("video", "audio") or len(rows) != 1:
            return None
        out.append([a, b, rows.pop() // 3])
    return out


def _oc_install(dit):
    """Idempotent. Three pass-through hooks on the DiT (instance attributes; module structure and state_dict untouched):
       `_forward`          -- captures this forward's layout and decides its mode;
       `*_patch_proj`      -- under `both`, keeps the INPUT rows for the server and returns a stride-0 zero placeholder so the host does no embedding matmul;
       `final_layer`       -- under `final`/`both`, returns the server's already-projected (video, audio) after checking the segments it was sent."""
    if getattr(dit, "_h6_oncard", False):
        return
    if not all(hasattr(dit, a) for a in ("_forward", "video_patch_proj", "audio_patch_proj", "final_layer")):
        _OC["ok"] = False        # not a MiniMaxH3Model (a test double, another DiT): the lever is unavailable, today's path runs
        return
    dit._h6_oncard = True
    orig_fwd = dit._forward

    def _fast_both_fwd(x, timestep, context, transformer_options, minimax_payload, cap):
        """Zero-copy oncard=both fast path: skips dead [S, 5376] (712 MB) h alloc/copy, cached RoPE table, and 49-blk loop."""
        blocks_replace = (transformer_options.get("patches_replace") or {}).get("dit") or {}
        blk0 = blocks_replace.get(("double_block", 0))
        if blk0 is None:
            return None
        mod = sys.modules.get(type(dit).__module__)
        if mod is None or not all(
            hasattr(mod, fn)
            for fn in ("PackedLayout", "patchify_video", "pack_audio", "unpatchify_video", "unpack_audio",
                       "time_shift_sigma", "rope_rotation_table", "VISUAL_COND_TIMESTEP", "AUDIO_COND_TIMESTEP")
        ):
            return None
        import comfy.ldm.common_dit
        import comfy.model_management

        video_x, audio_x = x[0], x[1]
        if video_x.shape[0] != 1:
            return None
        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        video_x = comfy.ldm.common_dit.pad_to_patch_size(video_x, dit.patch_size)
        payload = minimax_payload or {}
        device = video_x.device
        dtype = context.dtype
        latent_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        audio_t = audio_x.shape[-1]
        text_len = context.shape[1]
        layout = payload.get("layout")
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, audio_t):
            layout = mod.PackedLayout(
                text_len, latent_t, lat_h, lat_w, audio_t,
                keyframes=payload.get("keyframes"),
                refs=payload.get("refs"),
                frame_count=payload.get("frame_count"),
            )

        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", dit.sigma_shift_video))
        shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", dit.sigma_shift_audio))
        sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - mod.time_shift_sigma(sigma_v, shift_v, shift_a))

        vis_aug = float(payload.get("visual_cond_noise_aug", mod.VISUAL_COND_TIMESTEP))
        aud_aug = float(payload.get("audio_cond_noise_aug", mod.AUDIO_COND_TIMESTEP))
        has_vis_cond = any(k in ("cond", "ref_img") for _, _, k in layout.segments)
        has_aud_cond = any(k in ("ref_audio", "cond_audio") for _, _, k in layout.segments)
        seg_t = {
            "text": t_v, "video": t_v, "audio": t_a,
            "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
            "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug),
        }
        unique_t = sorted(
            {t_v, t_a}
            | ({seg_t["cond"]} if has_vis_cond else set())
            | ({seg_t["ref_audio"]} if has_aud_cond else set())
        )
        t_row = {t: i for i, t in enumerate(unique_t)}
        seg_tag = {"text": 1, "video": 0, "audio": 2, "cond": 0, "ref_img": 0, "cond_audio": 2, "ref_audio": 2}
        text_tags = payload.get("text_token_tags")
        mod_segments = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                tags = text_tags.view(-1).tolist()
                run_start = 0
                for i in range(1, b - a + 1):
                    if i == b - a or tags[i] != tags[run_start]:
                        mod_segments.append((a + run_start, a + i, row_base + int(tags[run_start])))
                        run_start = i
            else:
                mod_segments.append((a, b, row_base + seg_tag[kind]))

        segs_list = [[int(a), int(b), int(r)] for a, b, r in mod_segments]
        if _oc_finals(cap["kinds"], segs_list) is None:
            return None

        img_update = layout.img_update.to(device)
        audio_update = layout.audio_update.to(device)
        video_rows = mod.patchify_video(video_x.to(torch.float32), dit.patch_size)
        audio_rows = mod.pack_audio(audio_x.to(torch.float32))
        cond_video_rows = dit._cond_video_rows(payload, device)
        cond_audio_rows = dit._cond_audio_rows(payload, device)
        all_video_rows = video_rows
        if cond_video_rows is not None:
            all_video_rows = torch.empty(img_update.shape[0], video_rows.shape[1], dtype=torch.float32, device=device)
            all_video_rows[~img_update] = cond_video_rows
            all_video_rows[img_update] = video_rows
        all_audio_rows = audio_rows
        if cond_audio_rows is not None:
            all_audio_rows = torch.empty(audio_update.shape[0], audio_rows.shape[1], dtype=torch.float32, device=device)
            all_audio_rows[~audio_update] = cond_audio_rows
            all_audio_rows[audio_update] = audio_rows

        text_states = context[0]
        preproc_txt_key = None
        if text_states.shape[-1] != dit.hidden_size:
            fast_bf16_fn = getattr(dit, "_h6_preprocess_text_embeds_bf16", None)
            if callable(fast_bf16_fn) and _Card.wire == "bf16":
                text_states, preproc_txt_key = fast_bf16_fn(context)
            elif callable(getattr(dit, "preprocess_text_embeds", None)):
                text_states = dit.preprocess_text_embeds(context)[0]
            else:
                text_states = dit.token_refiner(
                    dit.condition_proj(text_states),
                    transformer_options=transformer_options,
                )

        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
        if dit.use_adaln_curves:
            table = comfy.model_management.cast_to(dit.adaln_t_table, device=device)
            pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)
            i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
            t_emb = torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))
        else:
            t_emb = dit.time_embedder(t_vals).to(dtype)

        S = int(layout.seq_len)
        n_rows = int(t_emb.shape[0]) * 3
        rope_hash = _Card.rope_sig("pos", layout.position_ids)
        sig = (S, n_rows, tuple(map(tuple, segs_list)), rope_hash)
        sock_path = _OC.get("sock") or _Card.path
        if sock_path:
            _Card.connect(sock_path)
        rope_freqs = None
        if not (_Card.sock is not None and _Card.srv_ctx_lru >= _OC_LRU_MAX and sig in _Card.ctx_lru):
            rope_freqs = mod.rope_rotation_table(dit.rope_freqs(layout.position_ids, device), dtype)

        cap["v"] = all_video_rows.detach()
        cap["a"] = all_audio_rows.detach()
        cap["S"] = S
        cap["rope_hash"] = rope_hash
        cap["sigma_v"] = float(sigma_v)
        if preproc_txt_key is not None:
            cap["txt_key"] = preproc_txt_key
        else:
            cap.pop("txt_key", None)
        cap["make_rope"] = lambda: mod.rope_rotation_table(dit.rope_freqs(layout.position_ids, device), dtype)
        blk0(
            {
                "img": text_states,
                "t_emb": t_emb,
                "mod_segments": mod_segments,
                "rope_freqs": rope_freqs,
                "transformer_options": transformer_options,
            },
            {"original_block": None},
        )
        res, _OC["res"] = _OC["res"], None
        if res is None:
            return None
        video_seg = next((a, b, t_row[seg_t["video"]]) for a, b, k in layout.segments if k == "video")
        audio_seg = next((a, b, t_row[seg_t["audio"]]) for a, b, k in layout.segments if k == "audio")
        got = [list(map(int, video_seg)), list(map(int, audio_seg))]
        if got != res["segs"]:
            raise RuntimeError(
                f"h6 oncard: the model's final-layer segments {got} differ from the ones the server applied {res['segs']}"
            )
        video_out = mod.unpatchify_video(res["v"], latent_t, lat_h // 2, lat_w // 2, dit.latents_dim, dit.patch_size)
        video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
        audio_out = mod.unpack_audio(res["a"])
        return [-video_out.to(video_x.dtype), -audio_out.to(audio_x.dtype)]

    def fwd(x, timestep, context, transformer_options={}, minimax_payload=None, **kw):
        _check_comfy_interrupted()
        cap = _OC["cap"] = {}
        _OC["res"] = None
        try:
            if timestep is not None and torch.is_tensor(timestep) and timestep.numel():
                cap["sigma_v"] = float((timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6))
            if _OC["ok"] and _OC.get("sock"):
                try:
                    _Card.connect(_OC["sock"])
                except Exception:
                    pass
            if _OC["ok"] and _Card.srv_oncard not in (None, "off") and _Card.oncard_pref() != "off":
                kinds = _oc_kinds(dit, x, context, minimax_payload)
                if kinds is not None:
                    cap["kinds"], cap["dtype"] = kinds, context.dtype
                    cap["ref_meta"] = _build_ref_meta(kinds, (minimax_payload or {}).get("refs"))
                    # Skip host patch_proj matmul on step 1+ whenever layout shape matches oncard contract!
                    if _OC["okinds"] == kinds or kinds in _OC["known_kinds"] or _oc_kinds_valid_shape(kinds):
                        cap["mode"] = _Card.pick_oncard(_Card.srv_oncard)
            has_masks = kw.get("denoise_mask") is not None or kw.get("audio_denoise_mask") is not None
            if _OC["ok"] and not has_masks and cap.get("mode") == "both" and os.environ.get("H6_FAST_BOTH_FWD", "1").strip() != "0":
                fast_out = _fast_both_fwd(x, timestep, context, transformer_options, minimax_payload, cap)
                if fast_out is not None:
                    return fast_out
                cap.pop("mode", None)
                cap.pop("rope_hash", None)
                cap.pop("make_rope", None)
                cap.pop("v", None)
                cap.pop("a", None)
                cap.pop("S", None)
            return orig_fwd(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kw)
        finally:
            _OC["cap"] = {}
            _OC["res"] = None
    dit._forward = fwd

    def hook_proj(mod, key):
        orig = mod.forward

        def f(rows):
            cap = _OC["cap"]
            if cap.get("mode") == "both":
                cap[key] = rows.detach()
                return torch.zeros((), dtype=cap["dtype"]).expand(rows.shape[0], mod.out_features)
            return orig(rows)
        mod.forward = f
    hook_proj(dit.video_patch_proj, "v")
    hook_proj(dit.audio_patch_proj, "a")

    fl = dit.final_layer
    orig_final = fl.forward

    def final(x, t_emb, video_seg, audio_seg, *args, **kwargs):
        res, _OC["res"] = _OC["res"], None
        if res is None:
            return orig_final(x, t_emb, video_seg, audio_seg, *args, **kwargs)
        got = [list(map(int, video_seg)), list(map(int, audio_seg))]
        if got != res["segs"]:
            raise RuntimeError(f"h6 oncard: the model's final-layer segments {got} differ from the ones the server applied {res['segs']}")
        return res["v"], res["a"]
    fl.forward = final

    # Content-hashed 16-entry LRU + Cards 0,1 TP=2 BF16 TokenRefiner offload for preprocess_text_embeds:
    # cuts cold refiner from 2.5s (fl2va) / ~25s (ref2va B2 seq=10,306) on Zen3 CPU down to ~25-150 ms,
    # and hits 0.000s on repeated negative prompts & cached re-rolls across distinct tensor allocations.
    if callable(getattr(dit, "preprocess_text_embeds", None)) and os.environ.get("H3_CACHE_REFINER", "1").strip() != "0":
        orig_preproc = dit.preprocess_text_embeds
        preproc_lru = OrderedDict()
        preproc_ident_lru = OrderedDict()
        _H6_HOST_CACHES.append(weakref.ref(preproc_lru))
        _H6_HOST_CACHES.append(weakref.ref(preproc_ident_lru))
        preproc_max = 16
        preproc_ident_max = _REFINER_LRU_MAX
        preproc_hash_bytes = 16

        def _preproc_ident_key(t):
            st = t.untyped_storage()
            ver = -1 if t.is_inference() else int(t._version)
            return (st.data_ptr(), t.storage_offset(), tuple(t.shape), tuple(t.stride()), t.dtype, str(t.device), ver), st

        def _fast_preprocess_text_embeds_core(text_states):
            if not torch.is_tensor(text_states) or text_states.shape[-1] == dit.hidden_size:
                return None, None
            if text_states.ndim == _Card.TEXT_STATES_BATCHED_NDIM and int(text_states.shape[0]) != 1:
                return None, None
            ikey, st_ref = _preproc_ident_key(text_states)
            ihit = preproc_ident_lru.get(ikey)
            if ihit is not None:
                preproc_ident_lru.move_to_end(ikey)
                return ihit[1], ihit[2]
            x0 = text_states[0] if text_states.ndim == _Card.TEXT_STATES_BATCHED_NDIM else text_states
            x_bf = x0.detach().cpu().to(torch.bfloat16).contiguous()
            x_arr = x_bf.view(torch.uint8).numpy()
            x_mv = memoryview(x_arr)
            try:
                h_dig = hashlib.blake2b(x_mv, digest_size=preproc_hash_bytes).digest()
            finally:
                x_mv.release()
            h_key = (tuple(x_bf.shape), h_dig)
            hit = preproc_lru.get(h_key)
            if hit is not None:
                preproc_lru.move_to_end(h_key)
                out_cpu, out_dig = hit
            else:
                out = None
                sock_path = _OC.get("sock")
                if sock_path and os.environ.get("H6_CARD_TOKEN_REFINER", "1").strip() != "0":
                    try:
                        _Card.connect(sock_path)
                        if _Card.srv_token_refiner:
                            _, resp = _Card.call(sock_path, "refine_text", {"x": x_bf})
                            out = resp["x"].unsqueeze(0) if text_states.ndim == _Card.TEXT_STATES_BATCHED_NDIM else resp["x"]
                    except Exception as exc:
                        _check_comfy_interrupted()
                        print(f"[h6] card refine_text fallback to CPU: {exc}", flush=True)
                        out = None
                if out is None:
                    out = orig_preproc(text_states)
                out_cpu = out.detach().cpu().to(torch.bfloat16).contiguous()
                out_2d = out_cpu[0] if out_cpu.ndim == _Card.TEXT_STATES_BATCHED_NDIM else out_cpu
                out_arr = out_2d.contiguous().view(torch.uint8).numpy()
                out_mv = memoryview(out_arr)
                try:
                    out_dig = hashlib.blake2b(out_mv, digest_size=_Card.ROPE_SIG_DIGEST_BYTES).hexdigest()
                finally:
                    out_mv.release()
                while len(preproc_lru) >= preproc_max:
                    preproc_lru.popitem(last=False)
                preproc_lru[h_key] = (out_cpu, out_dig)
            while len(preproc_ident_lru) >= preproc_ident_max:
                preproc_ident_lru.popitem(last=False)
            preproc_ident_lru[ikey] = (st_ref, out_cpu, out_dig)
            return out_cpu, out_dig

        def _fast_preprocess_text_embeds_bf16(text_states):
            out_cpu, out_dig = _fast_preprocess_text_embeds_core(text_states)
            if out_cpu is None:
                res = orig_preproc(text_states)
                return (res[0] if res.ndim == _Card.TEXT_STATES_BATCHED_NDIM else res), None
            return (out_cpu[0] if out_cpu.ndim == _Card.TEXT_STATES_BATCHED_NDIM else out_cpu), out_dig

        def _fast_preprocess_text_embeds(text_states):
            out_cpu, _out_dig = _fast_preprocess_text_embeds_core(text_states)
            if out_cpu is None:
                if not torch.is_tensor(text_states) or text_states.shape[-1] == dit.hidden_size:
                    return text_states
                return orig_preproc(text_states)
            return out_cpu.to(device=text_states.device, dtype=text_states.dtype)

        dit.preprocess_text_embeds = _fast_preprocess_text_embeds
        dit._h6_preprocess_text_embeds_bf16 = _fast_preprocess_text_embeds_bf16
        print("[h6] Card TP=2 TokenRefiner + 16-entry content-hashed preprocess_text_embeds LRU armed", flush=True)

    # Step-invariant 4-entry true LRU cache (100% bit-exact): avoids recomputing condition_proj,
    # 2-layer 5376-dim token_refiner, and 39K-row rope_freqs on steps 2..N for pos/neg prompts.
    if os.environ.get("H3_CACHE_REFINER", "1").strip() != "0":
        def _tensor_key(t):
            st = t.untyped_storage()
            ver = -1 if t.is_inference() else t._version
            return (st.data_ptr(), t.storage_offset(), tuple(t.shape), tuple(t.stride()), t.dtype, str(t.device), ver), st

        def _wrap_tensor_lru(mod):
            orig = mod.forward
            cache = OrderedDict()
            _H6_HOST_CACHES.append(weakref.ref(cache))

            def wrapped(x, *a, **kw):
                if not torch.is_tensor(x):
                    return orig(x, *a, **kw)
                key, st = _tensor_key(x)
                hit = cache.get(key)
                if hit is not None:
                    cache.move_to_end(key)
                    return hit[1]
                out = orig(x, *a, **kw)
                while len(cache) >= _REFINER_LRU_MAX:
                    cache.popitem(last=False)
                cache[key] = (st, out)
                return out

            mod.forward = wrapped

        for attr in ("condition_proj", "token_refiner"):
            if hasattr(dit, attr):
                _wrap_tensor_lru(getattr(dit, attr))

        if callable(getattr(dit, "rope_freqs", None)):
            orig_rope = dit.rope_freqs
            rope_cache = OrderedDict()
            _H6_HOST_CACHES.append(weakref.ref(rope_cache))

            def cached_rope(pos_ids, device, *a, **kw):
                if not torch.is_tensor(pos_ids):
                    return orig_rope(pos_ids, device, *a, **kw)
                tkey, st = _tensor_key(pos_ids)
                key = (tkey, str(device))
                hit = rope_cache.get(key)
                if hit is not None:
                    rope_cache.move_to_end(key)
                    return hit[1]
                out = orig_rope(pos_ids, device, *a, **kw)
                while len(rope_cache) >= _REFINER_LRU_MAX:
                    rope_cache.popitem(last=False)
                rope_cache[key] = (st, out)
                return out

            dit.rope_freqs = cached_rope
        print("[h6] step-invariant 4-entry true LRU armed (condition_proj + token_refiner + rope_freqs)", flush=True)


class MiniMaxH3CondSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",), "latent": ("LATENT",),
                             "path": ("STRING", {"default": "/work/h6_cond.pt"})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "MinimaxH3"

    def run(self, conditioning, latent, path):
        torch.save({"conditioning": conditioning, "latent": latent}, path)
        print(f"[h6] wrote conditioning cache -> {path}", flush=True)
        return {}


class MiniMaxH3LatentSave:
    """Dump the sampler's final LATENT verbatim.

    🔴 THIS IS WHAT MAKES H6 GATEABLE. Hub rule 2: "it produced a video" is not evidence. The gate
       is the CPU path and the CARD path run at identical geometry, seed, sampler and step count,
       compared as latents -- which tests the WHOLE card path (embedders, 50 blocks, final layer,
       and their interaction with the sampler), not just the stack `R-H6-1` already gated.
    🔑 Not ComfyUI's `SaveLatent`: H3's LATENT carries BOTH the video and the audio stream, and a
       single-tensor saver would silently drop one of them.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",),
                             "path": ("STRING", {"default": "/work/h6_latent.pt"})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "MinimaxH3"

    def run(self, samples, path):
        # 🔑 Normalise to PLAIN tensors. H3's LATENT carries a comfy `NestedTensor`, and pickling
        #    that makes the artifact unreadable without ComfyUI importable -- an oracle artifact
        #    should not need the vendor tree to be read back.
        out, meta = {}, {}
        for k, v in samples.items():
            if torch.is_tensor(v) and not getattr(v, "is_nested", False):
                out[k] = v.detach().cpu()
            elif hasattr(v, "unbind"):
                for i, p in enumerate(v.unbind()):
                    out[f"{k}.{ {0: 'video', 1: 'audio'}.get(i, i) }"] = p.detach().cpu()
            else:
                meta[k] = repr(v)[:200]
        torch.save({"tensors": out, "meta": meta}, path)
        print(f"[h6] wrote latent -> {path}  "
              f"{ {k: tuple(v.shape) for k, v in out.items()} }", flush=True)
        return {}


class MiniMaxH3CondLoad:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"path": ("STRING", {"default": "/work/h6_cond.pt"})}}

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    FUNCTION = "run"
    CATEGORY = "MinimaxH3"

    def run(self, path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        return (d["conditioning"], d["latent"])


# ---------------------------------------------------------------------------
# F2 — pass 1 split into TWO PROCESSES.  `R-H10-2` (2), measured.
#
# 🔴 FORCED BY HOST RAM, LIKE EVERYTHING ELSE IN THIS FILE. `cond_graph` wires the vendor's
#    `MiniMaxH3ImageToVideo`, which takes `clip` AND `vae` -- so pass 1 holds the 47.969 GiB text
#    encoder and the 9.700 GiB video VAE at the same time, 57.668 GiB of a 60.196 GiB MemTotal.
#    That leaves 2.53 GiB for ALL activations AT EVERY CANVAS, and 1920x1088's vision tower alone
#    wants 7.938 GiB. On `--cpu` the vram state is DISABLED, so "offload" moves nothing and no
#    ComfyUI knob separates them: the split has to be two OS processes.
#
# 🔑 NUMERICALLY INERT BY CONSTRUCTION, and that is the whole design constraint. Stage A calls the
#    VENDOR's own `_resize` / `_empty_av_latent` and SAVES THE RESIZED ANCHOR PIXELS; stage B
#    encodes exactly those pixels and joins with the vendor's own `conditioning_set_values` in the
#    same order. Nothing is recomputed from W/H in stage B, so there is no path by which the two
#    stages can disagree about what the anchor was. The composition reproduces
#    `MiniMaxH3ImageToVideo.execute` line for line; the only difference is a `torch.save` between
#    the text half and the VAE half.
# ⚠️ The vendor helpers are imported INSIDE `run`, not at module scope: an ImportError at module
#    scope takes down every node in this file, including the card router.
# ---------------------------------------------------------------------------


class MiniMaxH3CondTextOnly:
    """F2 stage A: tokenize + text/vision encode. **The video VAE is never loaded.**

    🎯 `first_frame` IS OPTIONAL — 2026-08-09, operator: *"I want 2 style from minimaxh3 when we
    generate them"*, i.e. the STYLE must come from the prompt, not from an image we hand it.
    With an anchor this is i2v and the first frame pins the world, so two prompts over one anchor
    produce two views of the SAME scene — measured, and rejected on sight.
    Without one this is **t2v**, which the vendor node has supported all along: its own docstring
    reads *"t2va and fl2va: prompt (+ OPTIONAL first/last keyframes)"* and `first_frame` is
    declared `optional=True` there. This node was the only thing in the chain making it required.
    🔑 With no anchor, stage B has nothing to encode ⇒ **stage A's file IS the finished cache**
    (`MiniMaxH3CondLoad` reads only `conditioning` and `latent`), and the vendor sets NEITHER
    `minimax_keyframes` NOR `minimax_frame_count` when `keyframes` is empty — so omitting them
    here is the vendor's own t2v conditioning, not an improvisation. `h3_layout` already branches
    on `if keyframes:`.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",),
            "prompt": ("STRING", {"multiline": True}),
            "width": ("INT", {"default": 1280, "min": 32, "max": 16384, "step": 32}),
            "height": ("INT", {"default": 704, "min": 32, "max": 16384, "step": 32}),
            "length": ("INT", {"default": 141, "min": 5, "max": 3600, "step": 17}),
            "path": ("STRING", {"default": "/work/h6_cond_part.pt"})},
            "optional": {"first_frame": ("IMAGE",), "last_frame": ("IMAGE",)}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "MinimaxH3"

    def run(self, clip, prompt, width, height, length, path, first_frame=None, last_frame=None):
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent, _resize

        latent, frame_count = _empty_av_latent(width, height, length)
        # 🎯 `last_frame` (fl2va first+last, 2026-10-12) mirrors the vendor node line for line:
        #    first = plain stretch, last = aspect-preserving cover-crop; image order [first, last]
        #    is the `<Picture 1>` / `<Picture 2>` order.  ABSENT => the dict below is byte-for-byte
        #    what this node always wrote (no `anchor_last` key), so every banked cond is unchanged.
        img = None if first_frame is None else _resize(first_frame[:1], width, height, "disabled")
        lst = None if last_frame is None else _resize(last_frame[:1], width, height, "center")
        imgs = [i for i in (img, lst) if i is not None]
        tokens = clip.tokenize(prompt, images=imgs)
        cond = clip.encode_from_tokens_scheduled(tokens)
        d = {"conditioning": cond, "latent": latent, "frame_count": frame_count, "anchor": img}
        if lst is not None:
            d["anchor_last"] = lst
        torch.save(d, path)
        print(f"[h6-f2] stage A: text{'' if not imgs else '+vision'} encode -> {path}  "
              f"anchor {'NONE (t2v)' if img is None else tuple(img.shape)}  "
              f"last {'NONE' if lst is None else tuple(lst.shape)}  "
              f"frame_count {frame_count}", flush=True)
        return {}


class MiniMaxH3AnchorEncode:
    """F2 stage B: VAE-encode the anchor stage A already resized, join, write the real cache.

    **The text encoder is never loaded in this process.**"""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE",),
            "part": ("STRING", {"default": "/work/h6_cond_part.pt"}),
            "path": ("STRING", {"default": "/work/h6_cond.pt"})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "MinimaxH3"

    def run(self, vae, part, path):
        import node_helpers

        d = torch.load(part, map_location="cpu", weights_only=False)
        # 🎯 t2v passthrough: no anchor => nothing to VAE-encode, and the vendor node sets neither
        #    `minimax_keyframes` nor `minimax_frame_count` in that case.  Joining anyway would
        #    INVENT conditioning the reference implementation does not produce.
        if d.get("anchor") is None and d.get("anchor_last") is None:
            torch.save({"conditioning": d["conditioning"], "latent": d["latent"]}, path)
            print(f"[h6-f2] stage B: NO ANCHOR (t2v) -> passthrough to {path}", flush=True)
            return {}
        # 🔴 index 0 and the vendor's key order, verbatim -- `resolved_frame_index` then `latent`,
        #    because `image` is popped before `latent` is assigned in the vendor node.
        keyframes = []
        if d.get("anchor") is not None:
            keyframes.append({"resolved_frame_index": 0, "latent": vae.encode(d["anchor"])})
        if d.get("anchor_last") is not None:
            # vendor: `frame_count - 1`, encoded AFTER the first, so the cond rows follow that order
            keyframes.append({"resolved_frame_index": d["frame_count"] - 1,
                              "latent": vae.encode(d["anchor_last"])})
        cond = node_helpers.conditioning_set_values(d["conditioning"], {
            "minimax_keyframes": keyframes,
            "minimax_frame_count": d["frame_count"],
        })
        torch.save({"conditioning": cond, "latent": d["latent"]}, path)
        print(f"[h6-f2] stage B: anchor VAE encode + join -> {path}", flush=True)
        return {}


# =============================================================================================
# 🎯 STEP CACHE — skip the whole 50-block stack on a sampler step whose input has barely moved.
#    `h3-sweetspot`, 2026-10-12. Target: 1280x704x243 f (10 s) in <= 10 min (brief §8, lever 3).
#
# WHAT IT IS. FirstBlockCache / TeaCache family: keep (input, output - input) of the stack from the
# last COMPUTED step; while the input has drifted less than a threshold from that step's input,
# answer with `input + cached residual` and never touch the cards. ONE decision per step covers
# ALL S rows, i.e. video, audio, reference and text together (see AUDIO below).
#
# WHY HERE (host, in the block-0 patch) AND NOT IN `h6_server`. The 50 blocks are on the cards,
# so a TRUE first-block indicator (FBCache) needs block 0 run on the card, a reduction on the
# mesh and a scalar read-back, inside `h6_stack.run` (the gated-numerics file), and cannot be
# exercised card-free. The host already holds this step's `x` (the stack input, S x 5376) and
# `t_emb` BEFORE any transfer, so the decision costs one small gather+L1 on CPU and a skipped step
# saves the whole round trip (to-CPU, serialise, wire, deserialise, cast) as well as the 50
# blocks. The cache is two host tensors; no card state, no extra card<->host traffic, no server
# change, no server restart. Price: the indicator is on the stack INPUT (plus the timestep
# embedding), not the first block's output, so it is a TeaCache-style proxy, uncalibrated until
# the card sweep below. (Axis given up: indicator fidelity, for card-free testability and zero
# round trips.)
#
# INDICATOR  I = max_g relL1(x_g, x_ref_g) + relL1(t_emb, t_ref), against the LAST COMPUTED step
# (FBCache-style direct compare, not an accumulated sum, which over-counts by the triangle
# inequality). relL1(a,b) = mean|a-b| / mean|b|. x_g is the group of rows sharing a modulation
# row in `mod_segments` (video / audio / text / reference), estimated on <= CAP evenly spaced
# rows per group so the reference costs ~0.1 GiB, not another 0.7 GiB. `max` over groups, so the
# audio rows (1 % of S, a different sigma shift) can veto a skip that the video rows would allow.
# Skip iff I < thresh. NaN compares False -> compute. thresh = 0 can never skip.
#
# ALWAYS COMPUTED: the first `warmup` steps (and step 0 regardless: nothing is cached yet) and the
# LAST step. The final step is where voice and fine detail are set.
#
# AUDIO. H3 is one packed sequence [text | video+refs | audio] through ONE joint-attention stack
# (`mod_segments` only picks per-segment modulation rows). A skip returns `x + residual` for every
# row, so video and audio are skipped or recomputed TOGETHER by construction; "reuse video,
# recompute audio" is not expressible without running the stack. What the structure does NOT make
# sound is a threshold tuned on pictures: R-NOISE1-1 saw voice fail at 12 steps while the picture
# passed. Eye AND ear, below.
#
# OFF (the default) is the shipped path: no `_StepCache` exists, the patch executes the same ops
# in the same order, `_Card.call` is called the same number of times.
#
# EXPECTED SPEEDUP [projected, literature, not measured on H3]: 1.5-2x for TeaCache / FBCache at
# mild quality cost, on 20-50 step samplers. Here: 20 steps with warmup 3 + final 1 leaves 16
# eligible steps; 6-10 skipped is a 1.4-1.9x denoise. At 4 steps (Turbo) it cannot help (warmup +
# final cover the run). A skipped step costs ~host work only (tens of ms of indicator).
#
# TO MEASURE ON THE CARD (1280x704x141, 20 st, seed 7919, anime_action_duel, one server lifetime):
#   1. thresh 0 -> bit-identical latent to the same clip with the cache OFF (md5 of the mp4 or the
#      tensor gate), and the per-step I trace in the worker log. That trace calibrates the rest.
#   2. three thresholds (proposal: 0.05 / 0.10 / 0.20 -- read the trace first; if I per step is
#      ~0.3 everywhere these skip nothing). Per clip: `sc_skipped` in results.jsonl, s_step_warm
#      (mean over a bimodal 0 / ~21 s series; read card_s, the wall, not only the mean),
#      then EYE (motion, texture) and EAR (speech, no warble) against the 20-st no-cache clip.
#   3. only a threshold that passes eye+ear at 141 f goes to 243 f.
#   Log lines: `[h6-stepcache] step k/N compute|skip I=.. x=.. t=..` and, on the last step,
#   `[h6-stepcache] clip done: steps=N computed=C skipped=K ...` (h3_metrics.py `stepcache`).
# PREDICTOR (`H3_STEPCACHE_ORDER`, default 0). 0 = the zero-order reuse above, unchanged. 1 =
# first-order (TaylorSeer-style): a skip at u_k returns
#     x + res_b + (res_b - res_a) * (u_k - u_b) / (u_b - u_a)
# where res_a, res_b are the residuals (out - x) of the TWO LAST COMPUTED steps (u_a < u_b in
# sampling order). Only COMPUTED steps feed the history; a skip never does. With fewer than two
# residuals on record the step falls back to order 0. Memory: one extra residual tensor (a
# reference to the previous `res`, no copy; order 0 never keeps it).
# ABSCISSA u: the sampler's sigma, read from `args["transformer_options"]["sigmas"]` (ComfyUI
# samplers.py sets it to the per-step sigma tensor before the model call; the patch receives it in
# `args`, `args["t_emb"]` is a per-row embedding, not a scalar). sigma is not uniform in the step
# index (shifted schedule), so the step index would mis-weight the slope; sigma is what the
# residual actually varies with. FALLBACK to the step index for a step whose triple
# (a, b, now) lacks a finite sigma or has u_b == u_a. No coefficient clamp: no principled cap exists
# yet -- the coefficient (u_k-u_b)/(u_b-u_a) is ~1 at the first skip and grows with each further
# skip in a run, which is exactly what the A-B on the card must measure.
# Card-free gate: `python h6_stepcache_test.py`.
# =============================================================================================
_SC_MODE = "1"


def _sc_sigma(args):
    """The sampler's sigma for this step as a python float, or None when the patch was not given one."""
    s = (args.get("transformer_options") or {}).get("sigmas")
    if s is None:
        return None
    s = torch.as_tensor(s).reshape(-1)
    return float(s[0]) if s.numel() else None


def _stepcache_cfg(mode, thresh, warmup, steps, order=0):
    """-> None (OFF) or a validated `_StepCache`. REFUSES what it does not know: a typo must not
    silently run the shipped path while the row claims a cache arm (same rule as H3_DELIVERY)."""
    mode = (mode or "").strip()
    if not mode:
        return None
    if mode != _SC_MODE:
        raise ValueError(f"H3_STEPCACHE={mode!r} is not '' (off) or {_SC_MODE!r}")
    if not (float(thresh) >= 0.0) or int(warmup) < 0 or int(steps) < 0:
        raise ValueError(f"stepcache thresh/warmup/steps must be >= 0, got "
                         f"{thresh!r}/{warmup!r}/{steps!r}")
    if order not in (0, 1):
        raise ValueError(f"H3_STEPCACHE_ORDER={order!r} is not 0 or 1")
    return _StepCache(thresh, warmup, steps, int(order))


class _StepCache:
    CAP = 1024          # rows sampled per modulation-row group for the drift estimate

    def __init__(self, thresh, warmup, steps, order=0):
        self.thresh, self.warmup, self.steps, self.order = float(thresh), int(warmup), int(steps), int(order)
        self.geo = None
        self._forget()

    def _forget(self):
        """Drop the clip: cache, reference, counters. Geometry (the sample index) survives."""
        self.k = 0
        self.t_first = self.ref_x = self.ref_t = self.res = self.xs = None
        self.res_a = self.pt_a = self.pt_b = self.pt_now = None       # order 1: previous residual; (step, sigma) of a / b / this step
        self.n_comp, self.n_skip, self.skipped = 0, 0, []

    def _index(self, segs):
        groups = {}
        for a, b, r in segs:
            groups.setdefault(int(r), []).append(torch.arange(int(a), int(b)))
        idx, bounds = [], [0]
        for r in sorted(groups):
            rows = torch.cat(groups[r])
            if rows.numel() > self.CAP:
                rows = rows[torch.linspace(0, rows.numel() - 1, self.CAP).round().long()]
            idx.append(rows)
            bounds.append(bounds[-1] + rows.numel())
        self.idx, self.bounds = torch.cat(idx), bounds

    def _drift(self, xs, tc):
        ref = self.ref_x.float()
        d, m = (xs.float() - ref).abs().mean(dim=1), ref.abs().mean(dim=1)
        gs = [float(d[a:b].mean() / m[a:b].mean().clamp_min(1e-12))
              for a, b in zip(self.bounds, self.bounds[1:])]
        xd = float("nan") if any(v != v for v in gs) else max(gs)     # builtin max() drops a NaN: fail CLOSED
        rt = self.ref_t
        td = float((tc.float() - rt).abs().mean() / rt.abs().mean().clamp_min(1e-12))
        return xd + td, xd, td

    def begin(self, xc, tc, segs, sigma=None):
        """-> (skip, info). `xc` is the CPU stack input [S, 5376], `tc` the CPU t_emb, `sigma` the sampler's sigma or None."""
        geo = (int(xc.shape[0]), tuple(tuple(int(v) for v in s) for s in segs))
        if geo != self.geo:                       # new geometry: nothing cached applies
            self.geo = geo
            self._index(segs)
            self._forget()
        elif self.k > 0 and torch.equal(tc, self.t_first):
            self._forget()                        # sigma only falls inside a clip: a repeat of step 0 is a new clip
        if self.k == 0:
            self.t_first = tc.clone()
        self.pt_now = (self.k, sigma)
        self.xs = xc.index_select(0, self.idx)
        forced = self.k < self.warmup or self.k >= self.steps - 1 or self.res is None
        if self.ref_x is None:
            i = xd = td = None
        else:
            i, xd, td = self._drift(self.xs, tc)
        skip = (not forced) and i < self.thresh
        return skip, {"i": i, "x": xd, "t": td, "forced": forced}

    def reuse(self, xc):
        r = xc + self.res
        if self.order == 1 and self.res_a is not None:
            (ka, sa), (kb, sb), (kn, sn) = self.pt_a, self.pt_b, self.pt_now
            u = (sa, sb, sn) if all(v is not None and math.isfinite(v) for v in (sa, sb, sn)) and sb != sa else (ka, kb, kn)
            c = (u[2] - u[1]) / (u[1] - u[0])
            r.add_(self.res, alpha=c).add_(self.res_a, alpha=-c)      # x + res_b + c * (res_b - res_a), no temporary
        return r

    def commit(self, xc, tc, out):
        """A COMPUTED step: refresh the reference and the residual (side effects only)."""
        if self.order == 1:
            self.res_a, self.pt_a, self.pt_b = self.res, self.pt_b, self.pt_now
        self.res = out.to(xc.dtype) - xc
        self.ref_x, self.ref_t = self.xs, tc.float().clone()
        self.n_comp += 1

    def advance(self, skipped, info):
        """Log the step; on the clip's last step print the summary and drop the clip."""
        k = self.k + 1
        if skipped:
            self.n_skip += 1
            self.skipped.append(k)
        f = (lambda v: "n/a" if v is None else f"{v:.4f}")
        verdict = "skip" if skipped else ("compute(forced)" if info["forced"] else "compute")
        print(f"[h6-stepcache] step {k}/{self.steps} {verdict} I={f(info['i'])} "
              f"x={f(info['x'])} t={f(info['t'])} thresh={self.thresh} order={self.order}", flush=True)
        self.k = k
        if k == self.steps:
            print(f"[h6-stepcache] clip done: steps={self.steps} computed={self.n_comp} "
                  f"skipped={self.n_skip} thresh={self.thresh} warmup={self.warmup} "
                  f"order={self.order} skipped_steps={self.skipped}", flush=True)
            self._forget()


class MiniMaxH3TTCard:
    @classmethod
    def INPUT_TYPES(cls):
        # The optional stepcache_* inputs are written into the graph by `h6_submit.py` ONLY when
        # H3_STEPCACHE is set; an absent input is the shipped node (OFF).
        return {"required": {
            "model": ("MODEL",),
            "sock": ("STRING", {"default": os.path.expanduser("~/ltx/h6.sock")})},
            "optional": {
            "stepcache": ("STRING", {"default": ""}),
            "stepcache_thresh": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0}),
            "stepcache_warmup": ("INT", {"default": 3, "min": 0, "max": 1000}),
            "stepcache_steps": ("INT", {"default": 0, "min": 0, "max": 1000}),
            "stepcache_order": ("INT", {"default": 0, "min": 0, "max": 1000})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    CATEGORY = "MinimaxH3"

    def run(self, model, sock, stepcache="", stepcache_thresh=0.0, stepcache_warmup=3,
            stepcache_steps=0, stepcache_order=0):
        m = model.clone()
        sc = _stepcache_cfg(stepcache, stepcache_thresh, stepcache_warmup, stepcache_steps, stepcache_order)
        if sc is not None:
            print(f"[h6] STEP CACHE ON: thresh={sc.thresh} warmup={sc.warmup} steps={sc.steps} order={sc.order}",
                  flush=True)
        dit = m.get_model_object("diffusion_model")
        n = len(dit.blocks)
        seen = {"sig": None, "ident": None}
        # h3-oncard: pass-through hooks, active only after the server advertised `oncard` AND $H6_ONCARD does not veto. The step cache stores
        # `out - x`, which a final/both reply is not, so a node with the cache ON never uses it.
        _OC["ok"] = sc is None
        _OC["sock"] = sock
        _oc_install(dit)
        # 🔴 H8-B1 INSTRUMENT. `prev_exit` closes the last open edge of the step budget: the time
        #    from this patch returning to it being entered again is EVERYTHING the host does per
        #    step -- embedders, token refiner, the AdaLN curve lookup, the final layer, the AV
        #    sigma-shift carry, `res_multistep`, ComfyUI's own dispatch, and blocks 1-49's
        #    identity returns. It is measured, not modelled, and it is OUTSIDE `eng.run`.
        clk = {"prev_exit": None, "step": 0}

        def make(i):
            def patch(args, extra):
                if i != 0:
                    return {"img": args["img"]}          # fused at block 0 -- see module docstring
                _check_comfy_interrupted()
                t_enter = time.perf_counter()
                host_gap = None if clk["prev_exit"] is None else t_enter - clk["prev_exit"]
                h = args["img"]
                S = int(_OC["cap"].get("S", h.shape[0]))
                segs = [[int(a), int(b), int(r)] for a, b, r in args["mod_segments"]]
                n_rows = int(args["t_emb"].shape[0]) * 3
                rope_hash = _OC["cap"].get("rope_hash") or ""
                if not rope_hash and args["rope_freqs"] is not None:
                    rope_hash = _Card.rope_sig("rt", args["rope_freqs"])
                sig = (S, n_rows, tuple(map(tuple, segs)), rope_hash)
                _Card.connect(sock)
                if sig != seen["sig"] or _Card.ident != seen["ident"] or seen.get("conn_gen") != _Card.conn_gen:
                    # RoPE table and the one-hot selector are per-GEOMETRY, not per-step; connection
                    # was refreshed above so server restarts or mid-render cancels always re-sync ctx.
                    use_fast_ctx = _Card.srv_ctx_lru >= _OC_LRU_MAX and sig in _Card.ctx_lru
                    rf_use = args["rope_freqs"]
                    if not use_fast_ctx and rf_use is None:
                        mk_rope = _OC["cap"].get("make_rope")
                        if callable(mk_rope):
                            rf_use = mk_rope()
                    rope_pay = None if (use_fast_ctx or rf_use is None) else rf_use.cpu()
                    ch, _ = _Card.call(sock, "ctx", {"rope": rope_pay, "segs": segs,
                                                     "n_rows": n_rows, "S": S, "rope_hash": rope_hash})
                    _Card.wire = ch.get("wire")        # h3-speed2: server `--wire bf16` -> send the step's x as bf16
                    # h3-hostgap: server `--frame raw` AND this side not vetoed ($H6_FRAME=pickle) -> raw tensors on the `run` exchange
                    _Card.frame = _Card.pick_frame(ch)
                    _Card.srv_oncard = ch.get("oncard") or "off"      # h3-oncard: the server's offer; absent (old or off server) = "off"
                    _Card.srv_ctx_lru = int(ch.get("ctx_lru") or 0)
                    _Card.srv_ctx_raw = bool(ch.get("ctx_raw"))
                    _Card.srv_txt_key = bool(ch.get("txt_key"))
                    if sig in _Card.ctx_lru:
                        _Card.ctx_lru.remove(sig)
                    _Card.ctx_lru.append(sig)
                    if len(_Card.ctx_lru) > max(1, _Card.srv_ctx_lru):
                        _Card.ctx_lru.pop(0)
                    seen["sig"] = sig
                    seen["ident"] = _Card.ident
                    seen["conn_gen"] = _Card.conn_gen
                # h3-oncard: `mode` is what THIS call asks the server to do: None = today's exchange, byte for byte. The embedder hooks already ran
                # (or skipped) before block 0, so `both` is only possible if they skipped (cap["mode"]); a call that follows a fresh `octx` can still
                # use `final`, because the host embedding it did was real.
                cap = _OC["cap"]
                mode = cap.get("mode") if _OC["ok"] else None
                finals = None
                if _OC["ok"] and cap.get("kinds") is not None and _Card.srv_oncard not in (None, "off"):
                    kinds = cap["kinds"]
                    finals = _oc_finals(kinds, segs) if kinds[-1][1] == S else None
                    if finals is None:
                        if mode == "both":
                            raise RuntimeError("h6 oncard: the embedder was skipped but the layout and mod_segments disagree")
                        if seen.get("warn") != kinds:
                            seen["warn"] = kinds
                            print("[h6] oncard: layout and mod_segments disagree; staying on the host path", flush=True)
                        mode = None
                        _Card.oncard = None
                    else:
                        if _OC["okinds"] != kinds or _OC.get("ofin") != finals:
                            # 🔴 the final segments' t-ROWS are per STEP, not per layout: model.py indexes the sorted unique timesteps, which collapse when
                            #    t_video == t_audio (sigma = 1, step 1: 3 rows) and separate after it (4 rows, audio on row 1). Card gate 28 died on this.
                            #    The embedder skip depends on the KINDS only (cap["mode"] == "both" implies okinds == kinds, checked in `fwd`), so a changed
                            #    `finals` under the same kinds just re-sends the (tiny) octx and keeps the mode.
                            octx_pay = {"kinds": kinds, "final": finals}
                            if cap.get("ref_meta"):
                                octx_pay["ref_meta"] = cap["ref_meta"]
                            _Card.call(sock, "octx", octx_pay)
                            _OC["okinds"], _OC["ofin"] = kinds, finals
                            if kinds in _OC["known_kinds"]:
                                _OC["known_kinds"].remove(kinds)
                            _OC["known_kinds"].append(kinds)
                            if len(_OC["known_kinds"]) > _OC_LRU_MAX:
                                _OC["known_kinds"].pop(0)
                            if mode != "both":
                                mode = "final" if _Card.pick_oncard(_Card.srv_oncard) else None
                        _Card.oncard = _Card.pick_oncard(_Card.srv_oncard)
                t_a = time.perf_counter()
                xc = h.detach().cpu()
                tc = args["t_emb"].detach().cpu()
                if sc is not None:
                    skip, info = sc.begin(xc, tc, segs, _sc_sigma(args))
                    if skip:      # no card call at all: input + the last computed step's residual
                        r = sc.reuse(xc).to(h.dtype).to(h.device)
                        sc.advance(True, info)
                        clk["prev_exit"] = time.perf_counter()
                        return {"img": r}
                t_b = time.perf_counter()
                # `xc.to(bf16)` is torch RNE, the rounding the device typecast applies to the fp32 it would otherwise get;
                # `xc` itself stays fp32 for the step cache below.
                step_sigma = cap.get("sigma_v")
                if step_sigma is None:
                    step_sigma = _sc_sigma(args)
                run_hdr = {"sigma_v": float(step_sigma)} if step_sigma is not None else {}
                if mode is None:
                    if "v" in cap:
                        raise RuntimeError("h6 oncard: the embedder was skipped for this forward but block 0 has no oncard mode to send")
                    _, out = _Card.call(sock, "run", {"x": xc.to(torch.bfloat16) if _Card.wire == "bf16" else xc,
                                                      "t_emb": tc}, hdr=run_hdr or None)
                else:
                    if mode == "both":
                        if "v" not in cap or "a" not in cap or cap["kinds"][-1][1] != S:
                            raise RuntimeError("h6 oncard: mode both without the captured embedder rows")
                        T = cap["kinds"][0][1]
                        txt_send = xc[:T].contiguous() if (_Card.wire == "bf16" and xc.dtype == torch.bfloat16) else (
                            xc[:T].to(torch.bfloat16).contiguous() if _Card.wire == "bf16" else xc[:T]
                        )
                        cached_t_key = cap.get("txt_key")
                        if _Card.srv_txt_key and _Card.wire == "bf16":
                            t_key = cached_t_key if (cached_t_key is not None and int(txt_send.shape[0]) == T) else _Card.txt_sig(h, txt_send, T)
                        else:
                            t_key = None
                        t_entry = (S, T, t_key) if t_key is not None else None
                        omit_txt = t_entry is not None and t_entry in _Card.txt_key_lru
                        pay = {"v": cap["v"].contiguous(), "a": cap["a"].contiguous(), "t_emb": tc}
                        if not omit_txt:
                            pay["txt"] = txt_send
                        if t_key is not None:
                            run_hdr["txt_key"] = t_key
                    else:
                        omit_txt = False
                        t_entry = None
                        txt_send = None
                        pay = {"x": xc.to(torch.bfloat16) if _Card.wire == "bf16" else xc, "t_emb": tc}
                    run_hdr["io"] = mode
                    try:
                        _, out = _Card.call(sock, "run", pay, hdr=run_hdr)
                    except RuntimeError as exc:
                        if omit_txt and "txt_key_miss" in str(exc):
                            if t_entry in _Card.txt_key_lru:
                                _Card.txt_key_lru.remove(t_entry)
                            pay["txt"] = txt_send
                            _, out = _Card.call(sock, "run", pay, hdr=run_hdr)
                        else:
                            raise
                    if t_entry is not None:
                        if t_entry in _Card.txt_key_lru:
                            _Card.txt_key_lru.remove(t_entry)
                        _Card.txt_key_lru.append(t_entry)
                        if len(_Card.txt_key_lru) > _Card.TXT_KEY_LRU_MAX:
                            _Card.txt_key_lru.pop(0)
                t_c = time.perf_counter()
                _check_comfy_interrupted()
                if mode is None:
                    r = out["x"].to(h.dtype).to(h.device)
                else:
                    # the server already ran the final layer: hand the projected outputs to the model's own FinalLayer hook; the hidden state is not read again
                    _OC["res"] = {"v": out["v"].to(h.device), "a": out["a"].to(h.device), "segs": finals}
                    r = args["img"]
                t_d = time.perf_counter()
                clk["step"] += 1
                T = _Card.T
                print(f"[h6-attr] step {clk['step']}: "
                      f"host_gap {('%.3f' % host_gap) if host_gap is not None else 'n/a'} "
                      f"tocpu {t_b - t_a:.3f} ser {T['ser_s']:.3f} send {T['send_s']:.3f} "
                      f"wait {T['wait_s']:.3f} wire_in {T['wire_in_s']:.3f} "
                      f"deser {T['deser_s']:.3f} cast {t_d - t_c:.3f} "
                      f"| call {t_c - t_b:.3f} block0_total {t_d - t_enter:.3f} "
                      f"| out {T['out_bytes'] / 2**30:.3f} GiB in {T['in_bytes'] / 2**30:.3f} GiB"
                      + (f" | oncard {mode}" if mode else ""),
                      flush=True)
                clk["prev_exit"] = time.perf_counter()
                if sc is not None:
                    sc.commit(xc, tc, out["x"])
                    sc.advance(False, info)
                return {"img": r}
            return patch

        for i in range(n):
            m.set_model_patch_replace(make(i), "dit", "double_block", i)
        print(f"[h6] routed {n} DiT blocks to card server {sock}", flush=True)

        # 🎯 H-2c-lite / H-2c-full — see the block at the top of this file.
        # 🔴 AFTER the loop, never inside it. The module docstring's own warning is that the patch
        #    is installed on ALL `num_layers` or none; freeing a block whose patch had not yet
        #    been installed would be the same defect wearing a different hat.
        mode = _block_weight_mode()
        if mode != "load":
            # 🔴 A host-side LoRA (or any ModelPatcher patch) that targets `blocks.*` would be
            #    applied to weights that are not there. `h18_lora_merge.py` merges into the
            #    checkpoint FILE and is unaffected; ComfyUI's own LoraLoader is not. Refuse.
            pk = [str(k) for k in getattr(m, "patches", {}) or {} if str(k).startswith(("blocks.", "diffusion_model.blocks."))]
            if pk:
                raise RuntimeError(
                    f"H-2c REFUSES: {len(pk)} host-side patch(es) target blocks.* "
                    f"(e.g. {pk[0]}) while H3_BLOCK_WEIGHTS={mode} means those weights are "
                    f"absent. Applying them would silently patch uninitialised memory. "
                    f"Use H3_BLOCK_WEIGHTS=load, or merge the adapter into the checkpoint "
                    f"(h18_lora_merge.py) so it reaches the CARD half instead.")
            _arm_block_guards(dit, f"H3_BLOCK_WEIGHTS={mode}")
            freed = _free_block_weights(dit)
            print(f"[h2c] freed {freed / 2 ** 30:.3f} GiB of block parameters/buffers "
                  f"(mode={mode}; under `skip` these were never-faulted empties, so the RSS "
                  f"they release was already zero and this drops the mapping)", flush=True)
        return (m,)


class MiniMaxH3VAETTCard:
    """Route H3's video-VAE decoder (`ViT3DDecoder`, 36 blocks) to the cards.

    🔴 AFTER H6 THIS IS THE BOTTLENECK, NOT THE DiT. Measured at 768p x 141 f: 20-step denoise
       15 min on two cards, VAE decode ~60-75 min on host CPU.

    Only `ViT3DDecoder.forward` moves. **Spatial tiling, overlap blending and temporal chunking
    stay in vendor code** -- that logic is exercised, and each 256-px tile is ~9,216 tokens, a
    comfortable size for the cards. The prologue reproduced below is gated at PCC 0.999997
    (`R-H7-1`), which is why it is reproduced rather than trusted.

    🔴 `x_embedder` APPLIES TO THE PATCH ROWS ONLY. `register_tokens` are already 2048-wide and are
       concatenated AFTER the embedder, followed by one zero row. Embedding the suffix as well
       would silently replace the learned register tokens with a bias vector -- caught by the
       oracle before any card time was spent.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",),
                             "sock": ("STRING", {"default": os.path.expanduser("~/ltx/h6.sock")})},
                "optional": {"tile_size": ("INT", {"default": 0})}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "run"
    CATEGORY = "MinimaxH3"

    def run(self, vae, sock, tile_size=0):
        import copy
        v = copy.copy(vae)
        model = v.first_stage_model
        # 🎯 H18 / `H8-B6` — THE ONLY KNOB THE TILE SWEEP NEEDS, AND IT IS ONE LINE.
        #    `tile_size=256` / `tile_overlap_min=64` are CONSTRUCTOR DEFAULTS in
        #    `comfy/ldm/minimax/vae.py:337-338` with ZERO caller overrides anywhere in the tree,
        #    and `tiled_decode` reads `self.tile_size` on every call -- so setting the attribute
        #    on the loaded model is the whole change. `0` means "leave the vendor default", so a
        #    caller that does not ask for the sweep gets today's path exactly.
        # 🔴 THIS IS CLASS B. `split_tiles` + `blend()` mean a different tile size decodes
        #    different pixels. `tile_size >= max(H,W)` is the special case: `split_tiles` returns
        #    `[0],[input_len],[]` -- ONE tile, NO blending, i.e. the UNTILED decode that the
        #    tiling exists to approximate.
        if tile_size and tile_size > 0:
            print(f"[h18] VAE tile_size {model.tile_size} -> {tile_size} "
                  f"(overlap_min {model.tile_overlap_min}, tiling={model.tiling})", flush=True)
            model.tile_size = int(tile_size)
        dec = model.decoder
        # 🔴🔴 THE SOCKET IS AN ATTRIBUTE, NOT A CLOSURE CAPTURE — `R-H20-SOCK`, 2026-08-11.
        #    IT USED TO BE CAPTURED, AND THAT COST A THREE-ARM MEASUREMENT ITS LAST TWO ARMS.
        #    The old shape was:  `if getattr(dec, "_h6_patched", False): return (v,)` followed by a
        #    `forward` that closed over the `sock` ARGUMENT. Three facts combine into a bug:
        #      1. `copy.copy(vae)` is SHALLOW, so `v.first_stage_model.decoder` IS the loader's
        #         decoder object, not a per-submission copy;
        #      2. ComfyUI caches the VAELoader's output, so that ONE decoder object is reused for
        #         every submission in a ComfyUI lifetime;
        #      3. `_h6_patched` was therefore already True on submission 2, so the node returned
        #         EARLY and never re-patched — leaving `forward` bound to submission 1's socket.
        #    A driver that recycles the card server per arm (a NEW `<name>.sock` each time, the
        #    previous one deleted and its server exited) then decodes through a DEAD path:
        #    `.ready` still exists so the wait loop sails past it, and `connect()` on the stale
        #    inode raises **ECONNREFUSED**. The DiT succeeds (it re-resolves per call), the VAE
        #    alone fails, and it fails at the END of the arm — after all the card time is spent.
        # 🔑 THE CLASS: **AN IDEMPOTENCY GUARD IS A CORRECTNESS BUG THE MOMENT ANY CAPTURED VALUE
        #    CAN CHANGE BETWEEN CALLS.** `_h6_patched` asks *"am I patched?"* when the only safe
        #    question is *"am I patched TO THE RIGHT PLACE?"* Storing the varying value on the
        #    object instead of capturing it removes the question entirely — re-patching is no
        #    longer needed for correctness, so no guard can strand it again.
        dec._h6_sock = sock                     # 🔴 SET ON EVERY RUN, patched or not.
        dec._h3_fast_sock = sock
        if getattr(dec, "_h6_patched", False):
            print(f"[h6] VAE decoder already routed; socket -> {sock}", flush=True)
            return (v,)

        import comfy.ops
        from comfy.ldm.minimax.vae import create_token_ids

        def forward(x):
            B, C, lt, lh, lw = x.shape
            h0 = dec.x_embedder(x.flatten(2).transpose(1, 2))
            n_patch = h0.shape[1]
            n_suf = 1 + dec.num_register_tokens
            h = torch.cat([h0,
                           comfy.ops.cast_to_input(dec.register_tokens, h0).expand(B, -1, -1),
                           torch.zeros_like(h0[:, 0:1, :])], dim=1)
            ids = create_token_ids((lt, lh, lw), x.device, x.dtype).expand(B, -1, -1)
            suf = torch.zeros((B, n_suf, 3), device=x.device, dtype=ids.dtype)
            rope = dec.pos_embed(torch.cat([ids, suf], dim=1))

            # 🔴 READ THE SOCKET AT CALL TIME, from the decoder, NEVER from the enclosing scope.
            #    This single lookup is the whole fix for `R-H20-SOCK` — see the block above.
            _, out = _Card.call(dec._h6_sock, "vae", {"x": h[0].detach().cpu().float(),
                                                      "rope": rope.detach().cpu().float()})
            o = out["x"][:n_patch].to(h0.dtype).to(x.device).unsqueeze(0)

            o = o.view(B, lt, lh, lw, dec.out_channels,
                       dec.patch_size_t, dec.patch_size, dec.patch_size)
            o = o.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
            return o.reshape(B, dec.out_channels, lt * dec.patch_size_t,
                             lh * dec.patch_size, lw * dec.patch_size)

        dec.forward = forward
        dec._h6_patched = True
        print(f"[h6] routed VAE decoder ({len(dec.transformer_blocks)} blocks) "
              f"to card server {sock}", flush=True)
        return (v,)


class MiniMaxH3LatentLoad:
    """H18 — read back a latent banked by `MiniMaxH3LatentSave`.

    🎯 IT EXISTS SO THE `B6` TILE SWEEP COSTS ONE DENOISE, NOT FOUR. `tile_size` changes only how
       `tiled_decode` cuts the latent up; the latent itself is untouched. Feeding every tile arm
       the SAME banked latent makes the tile size the only variable there is -- which is the
       difference between a comparison and three separate clips that also differ by sampler noise.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"path": ("STRING", {"default": "/work/h18_lat.pt"})}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "run"
    CATEGORY = "MinimaxH3"

    def run(self, path):
        # 🔴 `MiniMaxH3LatentSave` NORMALISES ON THE WAY OUT, SO THE LOADER MUST DE-NORMALISE.
        #    It writes `{"tensors": {"samples.video": ..., "samples.audio": ...}, "meta": {...}}`
        #    -- deliberately plain tensors, so the artifact is readable without the vendor tree.
        #    But H3's LATENT is `{"samples": NestedTensor((video, audio))}`
        #    (`comfy_extras/nodes_minimax_h3.py:76`), and `VAEDecode` is handed `samples["samples"]`.
        #    ⚠️ The first version of this node returned `{"samples": <plain video tensor>}` and
        #    every arm died `KeyError: 'samples.video'` at the node itself. **A saver that
        #    normalises and a loader that does not de-normalise are not inverses**, and the file
        #    format is the contract between them -- read the saver, do not assume the shape.
        d = torch.load(path, map_location="cpu", weights_only=False)
        t = d["tensors"] if isinstance(d, dict) and "tensors" in d else d
        if "samples.video" not in t:
            raise KeyError(f"{path} has no 'samples.video'; keys={sorted(t)}")
        video = t["samples.video"]
        audio = t.get("samples.audio")
        if audio is None:
            samples = video
        else:
            import comfy.nested_tensor as _nt
            samples = _nt.NestedTensor((video, audio))
        print(f"[h18] latent <- {path} video={tuple(video.shape)} "
              f"audio={None if audio is None else tuple(audio.shape)} "
              f"nested={getattr(samples, 'is_nested', False)}", flush=True)
        return ({"samples": samples},)


class MiniMaxH3PixelSave:
    """H18 — bank the DECODED pixels so a Class B decode change can be gated on what it changes.

    🔴 THE GATE FOR `B6` IS NOT BIT-IDENTITY AND SAYING SO IS THE POINT. `tiled_decode` BLENDS
       overlapping tiles (`comfy/ldm/minimax/vae.py`, `blend()` is a linear ramp), so a different
       `tile_size` produces different pixels BY CONSTRUCTION. Comparing mp4s would compare the
       H.264 encoder too; this writes the float tensor the encoder is handed.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",),
                             "path": ("STRING", {"default": "/work/h18_pix.pt"})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "MinimaxH3"

    def run(self, images, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"pixels": images.detach().cpu()}, path)
        print(f"[h18] pixels -> {path} {tuple(images.shape)} {images.dtype}", flush=True)
        return {}


class MiniMaxH3AudioSave:
    """`I` — bank the DECODED AUDIO TENSOR, because every audio saver in ComfyUI quantises it.

    🔴 THIS EXISTS BECAUSE `SaveAudio` IS NOT A MASTER PATH AND LOOKS LIKE ONE. Core's FLAC arm
       (`comfy_api/latest/_ui.py:348`) builds an `av.AudioFrame` in `flt` and hands it to
       libavcodec's `flac` encoder, which accepts s16/s32 — so the float32 the audio VAE produced
       is quantised on the way out, silently, by a node whose display name says FLAC and whose
       reputation says lossless. `tools/master_encode.sh`'s own warning is exactly this: *"it makes
       the encode lossless against THE RAW IT IS GIVEN"*, so a quantised input makes a bit-exact
       master a true statement about the wrong reference.

    ⚠️ What this saves IS the reference: `waveform` float32 and its sample rate, verbatim off
       `VAEDecodeAudio`. Everything downstream (`h3_deliver.py`) is then a *stated* conversion with
       a known cost, rather than an unstated one inside a node.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"audio": ("AUDIO",),
                             "path": ("STRING", {"default": "/work/h3_audio.pt"})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "MinimaxH3"

    def run(self, audio, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        w = audio["waveform"].detach().cpu()
        sr = int(audio["sample_rate"])
        torch.save({"waveform": w, "sample_rate": sr}, path)
        print(f"[deliver] audio -> {path} {tuple(w.shape)} {w.dtype} @ {sr} Hz", flush=True)
        return {}


class MiniMaxH3Touch:
    """H18 — a terminal node that consumes the loaders and does NOTHING else.

    🎯 ITS ONLY JOB IS TO MAKE "THE HEAD" SUBMITTABLE ON ITS OWN. ComfyUI will not execute a graph
       with no output node, so the per-clip cost of `UNETLoader` + both `VAELoader`s + the
       conditioning load has never been measurable in isolation -- it has only ever been inside
       `clip_s`, mixed with a 6-11 minute denoise. With this node the loader head is a graph you
       can submit by itself, in ~40 s, on a host with NO CARDS.

    🔴 IT FORCES `load_models_gpu`, deliberately. `UNETLoader` reads the checkpoint; the separate
       `Requested to load MiniMaxH3 / loaded completely; 38445.40 MB` step is what the real graph
       pays when the sampler first touches the model. A probe that skipped it would under-price
       the head and would not be the same measurement.
    ⚠️ It is an instrument, not a pipeline node. It writes no file and returns nothing.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)},
                "optional": {"vae": ("VAE",), "vae2": ("VAE",), "latent": ("LATENT",),
                             "load_gpu": ("BOOLEAN", {"default": True})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "MinimaxH3"

    def run(self, model, vae=None, vae2=None, latent=None, load_gpu=True):
        n = sum(1 for _ in model.model.state_dict().items())
        if load_gpu:
            import comfy.model_management as mm
            mm.load_models_gpu([model])
        v = [type(getattr(x, "first_stage_model", None)).__name__ for x in (vae, vae2)]
        ls = None if latent is None else tuple(latent["samples"].shape)
        print(f"[h18] touch: model tensors={n} vaes={v} latent={ls}", flush=True)
        return {}


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3Touch": MiniMaxH3Touch,
    "MiniMaxH3LatentLoad": MiniMaxH3LatentLoad,
    "MiniMaxH3PixelSave": MiniMaxH3PixelSave,
    "MiniMaxH3AudioSave": MiniMaxH3AudioSave,
    "MiniMaxH3CondSave": MiniMaxH3CondSave,
    "MiniMaxH3CondLoad": MiniMaxH3CondLoad,
    "MiniMaxH3CondTextOnly": MiniMaxH3CondTextOnly,
    "MiniMaxH3AnchorEncode": MiniMaxH3AnchorEncode,
    "MiniMaxH3LatentSave": MiniMaxH3LatentSave,
    "MiniMaxH3TTCard": MiniMaxH3TTCard,
    "MiniMaxH3VAETTCard": MiniMaxH3VAETTCard,
}
def _selftest():
    """`python h6_nodes.py --selftest` — CARD-FREE, ComfyUI-FREE, network-FREE.

    🔴 EVERY CHECK HERE HAS A FIRING RED. `pytest` in this hub is vacuous (zero test files), and
       three gates this week returned PASS while comparing nothing. A check that has never been
       shown to fail is not a check.
    ⚠️ It does NOT exercise the vendor loader — that needs ComfyUI and the 37 GiB checkpoint, and
       lives in `h28_lean_gate.py`. What it DOES exercise is every line of this file that a
       ComfyUI process cannot be asked to run twice: the header parser, the identification
       predicate, the guard, and the free.
    """
    import shutil
    import tempfile

    ok = [0]
    bad = []

    def check(name, cond):
        ok[0] += 1
        print(f"  {'PASS' if cond else '🔴 FAIL'}  {name}", flush=True)
        if not cond:
            bad.append(name)

    def raises(fn, frag):
        try:
            fn()
        except Exception as e:
            return frag in str(e) or frag in type(e).__name__
        return False

    print("=== h6_nodes --selftest ===", flush=True)

    # --- 1. the mode knob ----------------------------------------------------------------------
    for v, want in (("", "skip"), ("load", "load"), ("FREE", "free"), ("skip", "skip")):
        os.environ["H3_BLOCK_WEIGHTS"] = v
        check(f"H3_BLOCK_WEIGHTS={v!r} -> {want}", _block_weight_mode() == want)
    os.environ["H3_BLOCK_WEIGHTS"] = "lite"          # 🔴 RED: a plausible typo must REFUSE
    check("RED: an unrecognised mode REFUSES rather than defaulting",
          raises(_block_weight_mode, "not one of"))
    os.environ["H3_BLOCK_WEIGHTS"] = "skip"

    # --- 2. the header parser, against a REAL safetensors file we write here --------------------
    import safetensors.torch as _st
    d = tempfile.mkdtemp(prefix="h2c-selftest-")
    try:
        f = os.path.join(d, "toy.safetensors")
        ref = {"video_patch_proj.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
               "audio_patch_proj.weight": torch.zeros(8, 2, dtype=torch.bfloat16),
               "blocks.0.attn.qkv_proj.weight": torch.zeros(24, 8, dtype=torch.bfloat16),
               "blocks.1.mlp.fc1.weight": torch.zeros(16, 8, dtype=torch.float32)}
        _st.save_file(ref, f)
        hdr = _st_header(f)
        check("header lists every tensor and no __metadata__", set(hdr) == set(ref))
        check("header shape+dtype round-trip exactly",
              all(tuple(hdr[k]["shape"]) == tuple(v.shape)
                  and _ST_DTYPE[hdr[k]["dtype"]] == v.dtype for k, v in ref.items()))
        check("H3 DiT identified from its KEYS", _is_h3_dit(hdr) is True)
        # 🔴 RED ×2: the predicate must say NO to something that is not the H3 DiT
        check("RED: a checkpoint with no blocks.* is NOT identified",
              _is_h3_dit({k: v for k, v in hdr.items() if not k.startswith("blocks.")}) is False)
        check("RED: a checkpoint with no audio_patch_proj is NOT identified",
              _is_h3_dit({k: v for k, v in hdr.items()
                          if k != "audio_patch_proj.weight"}) is False)

        sd, meta, skipped, nbytes = _lean_state_dict(f)
        check("lean read: blocks.* come back on the meta device",
              all(sd[k].device.type == "meta" for k in skipped))
        check("lean read: non-blocks come back as REAL tensors with the right values",
              all(sd[k].device.type == "cpu" and torch.equal(sd[k], ref[k])
                  for k in ref if not k.startswith("blocks.")))
        check("lean read: skipped shape+dtype match the file",
              all(skipped[k] == (tuple(ref[k].shape), ref[k].dtype) for k in skipped))
        want_bytes = sum(ref[k].nelement() * ref[k].element_size() for k in skipped)
        check(f"lean read: byte count is the file's own data_offsets ({nbytes} == {want_bytes})",
              nbytes == want_bytes)
    finally:
        shutil.rmtree(d, ignore_errors=True)

    # --- 3. the guard and the free, on a stand-in DiT -------------------------------------------
    class _Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(64, 64) for _ in range(3)])

        def forward(self, x):
            for b in self.blocks:
                x = b(x)
            return x

    t = _Toy()
    x = torch.zeros(2, 64)
    check("baseline: the toy stack runs before anything is guarded", t(x).shape == (2, 64))
    _H2C["mode"] = "skip"
    _arm_block_guards(t, "selftest")
    # 🔴 THE ONE THAT MATTERS: this is the raise that stands between a missing card router and a
    #    clip computed from uninitialised memory.
    check("RED: calling a guarded block RAISES with an actionable message",
          raises(lambda: t.blocks[0](x), "was EXECUTED"))
    check("RED: the raise names H3_BLOCK_WEIGHTS=load as the way out",
          raises(lambda: t(x), "H3_BLOCK_WEIGHTS=load"))
    want = sum(p.nelement() * p.element_size() for b in t.blocks for p in b.parameters())
    got = _free_block_weights(t)
    check(f"free: returns the byte count it dropped ({got} == {want})", got == want)
    check("free: every block parameter is now zero-element",
          all(p.nelement() == 0 for b in t.blocks for p in b.parameters()))
    check("free: the guard SURVIVES the free (a freed block still raises, never returns garbage)",
          raises(lambda: t.blocks[2](x), "was EXECUTED"))

    print(f"=== {ok[0] - len(bad)} PASS / {len(bad)} FAIL ===", flush=True)
    for b in bad:
        print(f"  FAILED: {b}", flush=True)
    return 1 if bad else 0


NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3Touch": "MiniMax H3 · H18 · consume the loaders and stop (head probe)",
    "MiniMaxH3LatentLoad": "MiniMax H3 · H18 · load a banked latent (tile sweep)",
    "MiniMaxH3PixelSave": "MiniMax H3 · H18 · bank decoded pixels (Class B gate)",
    "MiniMaxH3CondSave": "MiniMax H3 · save conditioning cache",
    "MiniMaxH3CondLoad": "MiniMax H3 · load conditioning cache",
    "MiniMaxH3CondTextOnly": "MiniMax H3 · F2 stage A · text+vision encode (no VAE)",
    "MiniMaxH3AnchorEncode": "MiniMax H3 · F2 stage B · anchor VAE encode + join (no TE)",
    "MiniMaxH3LatentSave": "MiniMax H3 · save final latent (gate)",
    "MiniMaxH3TTCard": "MiniMax H3 · run DiT on Tenstorrent",
    "MiniMaxH3VAETTCard": "MiniMax H3 · run VAE decoder on Tenstorrent",
}


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        raise SystemExit(_selftest())
    raise SystemExit("h6_nodes.py is a ComfyUI custom node. Only `--selftest` runs standalone.")
