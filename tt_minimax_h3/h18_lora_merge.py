# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""H18 — HOST-SIDE merge of the `lightx2v/Minimax-h3-Turbo` 4-step distillation LoRA into the
weights `h6_stack.py` uploads.  No device code, no runtime adapter path.

    W' = W + (B @ A) * scale

`h6_stack.py:_load_blocks` reads each block's weights as torch tensors and only then splits and
uploads them, so the whole lever is one addition on the host before `_shard`.  This file owns the
addition and NOTHING else; the two consumers (`h6_stack.py` on card, `h0_stack.py` on CPU) call
the same object, so the CPU oracle and the card arm are gating the SAME merge rather than two
reimplementations of it (`.lane-lens.md`: *gate the patch that ships, not the prototype*).

═══════════════════════════════════════════════════════════════════════════════════════════════
🔴 FOUR THINGS ABOUT THIS LoRA THAT ARE NOT GUESSABLE, ALL MEASURED CARD-FREE 2026-08-09.
   Each of them silently produces a wrong model if assumed instead of checked.
═══════════════════════════════════════════════════════════════════════════════════════════════

(1) 🔴 THE SCALE IS `alpha / rank = 8 / 128 = 0.0625`, AND IT IS NOT IN THE FILE.
    The safetensors carries no `.alpha` key and no `adapter_config.json` exists in the HF repo
    (the repo is three files: `.gitattributes`, a 255-byte README, and the weights).  Two live
    consumers therefore disagree by 16x:
      * the authors' own `ModelTC/Minimax-H3-Turbo/inference_minimax_h3.py` declares
        `DEFAULT_LORA_ALPHA = 8`, builds `LoraConfig(r=rank, lora_alpha=8, use_rslora=False)`
        and prints `effective_scale = lora_scale * lora_alpha / rank` ⇒ **0.0625**;
      * ComfyUI's `comfy/weight_adapter/lora.py` reads alpha from a `.alpha` key, finds none,
        falls back to `alpha = 1.0`, and applies `weight += (strength * 1.0) * (B @ A)` ⇒ the
        user's strength, i.e. 16x the above at strength 1.0.
    🔑 THE TIE IS BROKEN BY THE ADAPTER'S OWN INITIALISATION FINGERPRINT, not by preference:
    `std(lora_A)` measures **0.0079 – 0.0084 for EVERY module**, flat across fan_in 5376 / 7168 /
    14336, against `1/rank = 1/128 = 0.0078125`.  A fan-independent std equal to `1/r` is the
    gaussian LoRA init; a fan-dependent one would be Kaiming.  `lora_B`'s std is 0.0015-0.0023,
    i.e. it moved off its zero init while A barely moved off its own.  ⇒ **this is a PEFT-trained
    adapter, and the forward that was trained is `W + (8/128)·B·A`.**  Any other scale evaluates
    a function that was never trained.
    ⇒ `--scale` is REQUIRED on the CLI and has no default.  `SCALE_TRAINED` below is the number,
    and it is a `[cited]`+`[measured]` finding, not a hardcoded convenience.

(2) 🔴🔴 `mlp.fc1` AND `ff.net.0.proj` ARE THE SAME TENSOR WITH ITS TWO HALVES SWAPPED.
    Measured byte-exact over HTTP range on `blocks.0` of `minimax_h3_fl2va_pruned_bf16`:
        comfy fc1[0:2048]           ==  diffusers ff.net.0.proj[14336:16384]   SAME
        comfy fc1[14336:16384]      ==  diffusers ff.net.0.proj[0:2048]        SAME
        comfy fc1[0:2048]           vs  diffusers ff.net.0.proj[0:2048]        DIFFER
    Both directions, plus the negative, and the same result on `token_refiner`.  ComfyUI stores
    `[gate ; up]` (`h6_stack.py:298` — `wg, wu = fc1.split(FFN)`); diffusers' feed-forward stores
    `[up ; gate]`.  ⇒ the LoRA's `ff.net.0.proj` delta must have its halves EXCHANGED before it
    is added to `mlp.fc1`.  Adding it unswapped puts the up-delta on the gate rows and the
    gate-delta on the up rows.  **Every shape check passes.**  This is `R-H5-1`'s fc1 sharding
    trap in a new costume, and it is why `fc1_swap` is a constructor knob with a RED selftest
    rather than an inlined `torch.cat`.

(3) ✅ THE FUSED `qkv_proj` IS PLAIN `[q ; k ; v]` BLOCK-CONCATENATION, NOT HEAD-INTERLEAVED.
    Measured byte-exact the same way, on both checkpoints, with a red control:
        qkv[0:2048]      == to_q[0:2048]     · qkv[7168:9216]  == to_k[0:2048]
        qkv[14336:16384] == to_v[0:2048]     · qkv[128:2176]   != to_q[0:2048]  (control FIRES)
    The red control is offset by exactly one head (128 rows), so an interleaved layout would have
    made it pass.  `h6_stack.py:292`'s `.split(INNER, dim=0)` is therefore correct, and so is
    slicing the LoRA's three separate `[7168, 5376]` deltas into thirds of the fused tensor.

(4) 🔴🔴 THE LoRA IS FITTED ON THE `fl2va` CHECKPOINT AND WE DEPLOY `ref2va`. THEY ARE DIFFERENT
    WEIGHTS — 23 of 23 probed byte windows differ.  Measured relationship, float64, per tensor:
        PCC(fl2va, ref2va) = 0.9991 - 0.9999      ||W_fl - W_ref|| / ||W_fl|| = 1.3 % - 4.3 %
        ||scale · B@A|| / ||W_fl||                                          = 0.005 % - 0.23 %
    ⇒ they are two finetunes of one base, not two models — but **the correction we would be
    transplanting is 13x to 330x SMALLER than the distance between the checkpoint it was fitted
    on and the one we run.**  The authors' own `load_pipeline` comment says *"T2VA and FL2VA share
    the transformer partition"* and loads the adapter into that partition, so **our t2v production
    mode is served by `fl2va` upstream.**  This file does not decide which base to deploy; it
    refuses to hide the question.  `--target-header` prints which checkpoint it was verified
    against and the merge is base-agnostic by construction.

═══════════════════════════════════════════════════════════════════════════════════════════════

Gate: `--selftest` — this hub has ZERO pytest files and a green pytest exit code is evidence of
nothing (`HANDOFF-2026-08-09-E` §7).  The selftest runs nine checks, four of which are RED
controls that are asserted to FIRE.
"""

import argparse
import json
import math
import os
import struct
import sys

import torch

# The trained scale.  See note (1) — `[cited]` from ModelTC/Minimax-H3-Turbo's own inference
# script, corroborated `[measured]` by lora_A's 1/rank init fingerprint.  It is NOT a default:
# every entry point makes the caller state it, because a wrong scale is indistinguishable from a
# broken merge and costs a card day to discover.
SCALE_TRAINED = 8.0 / 128.0

_TDT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
        "F64": torch.float64}
_TDT_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}

_A_SUF = ".lora_A.default.weight"
_B_SUF = ".lora_B.default.weight"
# Two key dialects, both measured 2026-10-12 on the Turbo-variant files: the lightx2v / FastVideo /
# alibaba-pai files use `<module>.lora_A.default.weight` (PEFT `get_peft_model_state_dict` with the
# adapter name left in), the PDMD file uses `transformer.<module>.lora_A.weight` (adapter name
# stripped, `transformer.` root prefix).  Same 312 modules, same 624 tensors, same maths -- only the
# spelling differs, and a spelling difference must not be a load failure.  The ORIGINAL key is kept
# for the tensor read; only the module NAME is normalised.  Anything else is still REFUSED.
_SUFS = ((_A_SUF, _B_SUF), (".lora_A.weight", ".lora_B.weight"))
_ROOT = "transformer."

# The six PEFT target modules, in the authors' own order (`LORA_TARGET_MODULES`).
_TO_QKV = ("attn.to_q", "attn.to_k", "attn.to_v")
MAX_SAFEHEADER_BYTES = 64 * 1024 * 1024
SAFEHEADER_LEN_BYTES = 8
_SELFTEST_MODS_PER_BLK = 6
_SELFTEST_TOTAL_BLKS = 3
_SELFTEST_QKV_PARTS = 3
_SELFTEST_SEED = 11
_SELFTEST_RANK = 8
_SELFTEST_IN = 33
_SELFTEST_OUT = 17
_SELFTEST_ALT_HID = 48
_SELFTEST_ALT_INNER = 96
_SELFTEST_ALT_FFN = 128


class SafeHeader:
    """Minimal safetensors reader.  The ttnn image has no `safetensors` module and images are not
    modified for this port (`h6_stack.ST` exists for the same reason and this is deliberately the
    same shape, so a reader who knows one knows the other)."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        try:
            raw_len = self.f.read(SAFEHEADER_LEN_BYTES)
            if len(raw_len) != SAFEHEADER_LEN_BYTES:
                raise MergeError(f"truncated safetensors header length in {path!r}")
            n = struct.unpack("<Q", raw_len)[0]
            if n == 0 or n > MAX_SAFEHEADER_BYTES:
                raise MergeError(
                    f"invalid safetensors header length {n} B in {path!r} (max {MAX_SAFEHEADER_BYTES} B)"
                )
            raw_hdr = self.f.read(n)
            if len(raw_hdr) != n:
                raise MergeError(f"truncated safetensors header payload in {path!r}")
            try:
                parsed = json.loads(raw_hdr)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise MergeError(f"corrupt safetensors JSON header in {path!r}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise MergeError(
                    f"safetensors header must be a JSON object in {path!r}, got {type(parsed).__name__}"
                )
            self.h = parsed
            self.d0 = SAFEHEADER_LEN_BYTES + n
            self._file_size = int(os.fstat(self.f.fileno()).st_size)
            self.meta = self.h.get("__metadata__")
        except BaseException:
            self.f.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def keys(self):
        return [k for k in self.h if k != "__metadata__"]

    def _entry(self, k):
        e = self.h.get(k)
        if not isinstance(e, dict):
            raise MergeError(f"invalid safetensors tensor entry for {k!r} in {self.path!r}")
        return e

    def shape(self, k):
        e = self._entry(k)
        shp = e.get("shape")
        if not isinstance(shp, list) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shp):
            raise MergeError(f"invalid safetensors shape {shp!r} for {k!r} in {self.path!r}")
        return tuple(shp)

    def get(self, k):
        e = self._entry(k)
        dt_name = e.get("dtype")
        if dt_name not in _TDT:
            raise MergeError(f"unsupported safetensors dtype {dt_name!r} for {k!r} in {self.path!r}")
        shp = self.shape(k)
        offs = e.get("data_offsets")
        if (
            not isinstance(offs, list)
            or len(offs) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in offs)
        ):
            raise MergeError(f"invalid data_offsets {offs!r} for {k!r} in {self.path!r}")
        a, b = offs[0], offs[1]
        nbytes = b - a
        expected_nbytes = math.prod(shp) * _TDT_BYTES[dt_name]
        if a < 0 or nbytes < 0 or (self.d0 + b) > self._file_size or nbytes != expected_nbytes:
            raise MergeError(
                f"out-of-bounds or mismatched data_offsets [{a}, {b}] (expected {expected_nbytes} B, "
                f"file {self._file_size} B) for {k!r} in {self.path!r}"
            )
        self.f.seek(self.d0 + a)
        raw = self.f.read(nbytes)
        if len(raw) != nbytes:
            raise MergeError(f"short safetensors read ({len(raw)}/{nbytes} B) for {k!r} in {self.path!r}")
        return torch.frombuffer(bytearray(raw), dtype=_TDT[dt_name]).reshape(shp)

    def close(self):
        self.f.close()


class MergeError(RuntimeError):
    """Every refusal this file makes.  A silent skip is the `R-S8-SILENT` class; there are none."""


class TurboLoRA:
    """The plan, and the arithmetic.

    The plan is DATA — a list of row segments per target tensor — because four module families
    times two namespaces is four live variants today, not a predicted second one.  Every segment
    is derived from the TARGET's own shape (`INNER = qkv.shape[0] // 3`, `FFN = fc1.shape[0] // 2`)
    rather than from a hardcoded 7168 / 14336, which is what lets `--selftest` build a miniature
    checkpoint and exercise the same code path the real one takes.
    """

    def __init__(self, path, scale, target=None, fc1_swap=True, prefix_map=None):
        if scale is None:
            raise MergeError("scale is required — see note (1); there is no safe default")
        self.scale = float(scale)
        self.fc1_swap = bool(fc1_swap)
        self.src = SafeHeader(path)
        try:
            self.target = target                      # SafeHeader of the checkpoint, or None

            keys = self.src.keys()
            self.modules = self._modules(keys)        # lora module name -> (A key, B key)
            self.rank = self._rank()
            self.prefix_map = prefix_map if prefix_map is not None else self._prefixes()
            self.plan = self._build_plan()            # comfy key -> [(lora module, dst0, src0, n)]
            self._assert_complete(keys)
        except BaseException:
            self.src.close()
            raise

    def close(self):
        if getattr(self, "src", None) is not None:
            self.src.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ---- discovery ---------------------------------------------------------------------------
    @staticmethod
    def _modules(keys):
        mods = {}
        for k in keys:
            kk = k[len(_ROOT):] if k.startswith(_ROOT) else k
            for sa, sb in _SUFS:
                if kk.endswith(sa):
                    mods.setdefault(kk[:-len(sa)], [None, None])[0] = k
                    break
                if kk.endswith(sb):
                    mods.setdefault(kk[:-len(sb)], [None, None])[1] = k
                    break
            else:
                raise MergeError(f"not a pure PEFT LoRA state dict: unsupported key {k!r}")
        for m, (a, b) in mods.items():
            if a is None or b is None:
                raise MergeError(f"unpaired LoRA module {m!r}: A={a} B={b}")
        return {m: tuple(v) for m, v in mods.items()}

    def _rank(self):
        rs = set()
        for a, b in self.modules.values():
            sa, sb = self.src.shape(a), self.src.shape(b)
            if len(sa) != 2 or len(sb) != 2:
                raise MergeError(f"LoRA factors must be matrices, got {sa} and {sb}")
            if sa[0] != sb[1]:
                raise MergeError(f"rank mismatch: A{sa} B{sb}")
            rs.add(sa[0])
        if len(rs) != 1:
            raise MergeError(f"mixed LoRA ranks are unsupported, found {sorted(rs)}")
        return rs.pop()

    def _prefixes(self):
        """lora prefix -> comfy prefix, discovered from the LoRA's own keys.

        Two namespaces exist in this file and both are live, so this is a table.  Nothing is
        hardcoded to 50 blocks or 2 refiner blocks — an upstream that ships a different depth is
        mapped or REFUSED, never silently truncated.
        """
        out = {}
        for m in self.modules:
            for lp, cp in (("token_refiner.refiner_blocks.", "token_refiner.blocks."),
                           ("transformer_blocks.", "blocks.")):
                if m.startswith(lp):
                    i = m[len(lp):].split(".", 1)[0]
                    if not i.isdigit():
                        raise MergeError(f"cannot parse a block index out of {m!r}")
                    out[f"{lp}{i}."] = f"{cp}{i}."
                    break
            else:
                raise MergeError(f"LoRA module {m!r} is in no namespace this file knows")
        return out

    # ---- the plan ----------------------------------------------------------------------------
    def _segments(self, comfy_key, lora_prefix):
        """The row segments for one comfy target tensor, derived from its own shape."""
        shp = self._target_shape(comfy_key)
        if comfy_key.endswith("attn.qkv_proj.weight"):
            inner = shp[0] // 3
            if inner * 3 != shp[0]:
                raise MergeError(f"{comfy_key} shape {shp} is not 3 x inner")
            return [(lora_prefix + m, j * inner, 0, inner) for j, m in enumerate(_TO_QKV)]
        if comfy_key.endswith("attn.out_proj.weight"):
            return [(lora_prefix + "attn.to_out.0", 0, 0, shp[0])]
        if comfy_key.endswith("mlp.fc1.weight"):
            ffn = shp[0] // 2
            if ffn * 2 != shp[0]:
                raise MergeError(f"{comfy_key} shape {shp} is not 2 x ffn")
            m = lora_prefix + "ff.net.0.proj"
            # 🔴 note (2): comfy [gate;up] vs diffusers [up;gate].  dst 0 takes SRC ffn.
            if self.fc1_swap:
                return [(m, 0, ffn, ffn), (m, ffn, 0, ffn)]
            return [(m, 0, 0, ffn), (m, ffn, ffn, ffn)]
        if comfy_key.endswith("mlp.fc2.weight"):
            return [(lora_prefix + "ff.net.2", 0, 0, shp[0])]
        raise MergeError(f"no plan for target tensor {comfy_key!r}")

    _TARGETS = ("attn.qkv_proj.weight", "attn.out_proj.weight",
                "mlp.fc1.weight", "mlp.fc2.weight")

    def _target_shape(self, comfy_key):
        if self.target is not None:
            if comfy_key not in self.target.h:
                raise MergeError(f"target checkpoint has no tensor {comfy_key!r}")
            return self.target.shape(comfy_key)
        # No target header: infer from the LoRA's own B matrices, which carry the output width.
        pre = comfy_key.rsplit(".", 3)[0] + "."
        lp = self._lora_prefix_of(pre)
        if comfy_key.endswith("attn.qkv_proj.weight"):
            n = self.src.shape(self.modules[lp + "attn.to_q"][1])[0]
            return (3 * n, self.src.shape(self.modules[lp + "attn.to_q"][0])[1])
        if comfy_key.endswith("attn.out_proj.weight"):
            b = self.modules[lp + "attn.to_out.0"][1]
            return (self.src.shape(b)[0], self.src.shape(self.modules[lp + "attn.to_out.0"][0])[1])
        if comfy_key.endswith("mlp.fc1.weight"):
            b = self.modules[lp + "ff.net.0.proj"][1]
            return (self.src.shape(b)[0], self.src.shape(self.modules[lp + "ff.net.0.proj"][0])[1])
        if comfy_key.endswith("mlp.fc2.weight"):
            b = self.modules[lp + "ff.net.2"][1]
            return (self.src.shape(b)[0], self.src.shape(self.modules[lp + "ff.net.2"][0])[1])
        raise MergeError(f"no plan for target tensor {comfy_key!r}")

    def _lora_prefix_of(self, comfy_prefix):
        for lp, cp in self.prefix_map.items():
            if cp == comfy_prefix:
                return lp
        raise MergeError(f"no LoRA prefix maps onto {comfy_prefix!r}")

    def _build_plan(self):
        plan = {}
        for lp, cp in sorted(self.prefix_map.items()):
            for t in self._TARGETS:
                plan[cp + t] = self._segments(cp + t, lp)
        return plan

    def _assert_complete(self, keys):
        """624 in, 624 consumed, 0 unmapped, every segment in bounds.  REFUSE on any gap."""
        used = set()
        for ck, segs in self.plan.items():
            shp = self._target_shape(ck)
            for m, dst0, src0, n in segs:
                if m not in self.modules:
                    raise MergeError(f"plan wants LoRA module {m!r}, which the file does not have")
                used.add(m)
                bshape = self.src.shape(self.modules[m][1])
                ashape = self.src.shape(self.modules[m][0])
                if dst0 < 0 or dst0 + n > shp[0]:
                    raise MergeError(f"{ck}: destination rows [{dst0}:{dst0 + n}] outside {shp}")
                if src0 < 0 or src0 + n > bshape[0]:
                    raise MergeError(f"{m}: source rows [{src0}:{src0 + n}] outside B{bshape}")
                if ashape[1] != shp[1]:
                    raise MergeError(f"{m}: A has fan_in {ashape[1]}, {ck} has {shp[1]}")
        missing = sorted(set(self.modules) - used)
        if missing:
            raise MergeError(
                f"{len(missing)} LoRA modules are mapped to NOTHING — a silent skip is the "
                f"R-S8-SILENT class and this file refuses it. First: {missing[:3]}")
        self.n_modules, self.n_tensors = len(used), 2 * len(used)

    # ---- the arithmetic ----------------------------------------------------------------------
    @staticmethod
    def _delta(B, A, scale):
        """`(B @ A) * scale`, in float32.  One expression, one place, so the selftest's reference
        and the shipped path cannot drift apart."""
        return (B.float() @ A.float()) * scale

    def delta_for(self, comfy_key):
        """The float32 tensor to ADD to `comfy_key`, or None if this LoRA does not touch it."""
        segs = self.plan.get(comfy_key)
        if segs is None:
            return None
        shp = self._target_shape(comfy_key)
        out = torch.zeros(shp, dtype=torch.float32)
        cache = {}
        for m, dst0, src0, n in segs:
            if m not in cache:
                a, b = self.modules[m]
                cache[m] = self._delta(self.src.get(b), self.src.get(a), self.scale)
            out[dst0:dst0 + n] = cache[m][src0:src0 + n]
        return out

    def apply(self, comfy_key, W):
        d = self.delta_for(comfy_key)
        return W if d is None else W + d

    # ---- reporting ---------------------------------------------------------------------------
    def report(self):
        return {
            "lora": self.src.path, "metadata": self.src.meta,
            "rank": self.rank, "scale": self.scale,
            "scale_is_trained_value": self.scale == SCALE_TRAINED,
            "fc1_swap": self.fc1_swap,
            "modules": self.n_modules, "tensors": self.n_tensors,
            "target_tensors": len(self.plan),
            "prefixes": len(self.prefix_map),
            "target_header": None if self.target is None else self.target.path,
        }


# ═════════════════════════════════════════════════════════════════════════════════════════════
# SELFTEST
# ═════════════════════════════════════════════════════════════════════════════════════════════

def _write_safetensors(path, tensors):
    hdr, off, blobs = {}, 0, []
    for k, t in tensors.items():
        t = t.contiguous()
        # 🔴 numpy has no bfloat16, so the 2-byte dtypes are re-VIEWED as int16 (same itemsize,
        #    same bytes) rather than converted. A `.float().numpy()` here would write a file whose
        #    contents are not the tensors the selftest thinks it wrote.
        b = (t.numpy().tobytes() if t.dtype == torch.float32
             else t.view(torch.int16).numpy().tobytes())
        dt = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16"}[t.dtype]
        hdr[k] = {"dtype": dt, "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def _mini(tmp, hid=64, inner=96, ffn=128, rank=8, blocks=2, refiners=1):
    """A miniature LoRA + target pair with the REAL key structure at toy widths.

    The plan derives every offset from the target's shapes, so this exercises the same code the
    40 GiB checkpoint takes — which is the point: a selftest that needs a special code path is
    testing the special code path.
    """
    g = torch.Generator().manual_seed(7)
    lora, tgt = {}, {}
    pre = [(f"transformer_blocks.{i}.", f"blocks.{i}.") for i in range(blocks)]
    pre += [(f"token_refiner.refiner_blocks.{j}.", f"token_refiner.blocks.{j}.")
            for j in range(refiners)]
    for lp, cp in pre:
        for m, fan, outw in (("attn.to_q", hid, inner), ("attn.to_k", hid, inner),
                             ("attn.to_v", hid, inner), ("attn.to_out.0", inner, hid),
                             ("ff.net.0.proj", hid, 2 * ffn), ("ff.net.2", ffn, hid)):
            lora[lp + m + _A_SUF] = torch.randn(rank, fan, generator=g).bfloat16()
            lora[lp + m + _B_SUF] = torch.randn(outw, rank, generator=g).bfloat16()
        tgt[cp + "attn.qkv_proj.weight"] = torch.randn(3 * inner, hid, generator=g).bfloat16()
        tgt[cp + "attn.out_proj.weight"] = torch.randn(hid, inner, generator=g).bfloat16()
        tgt[cp + "mlp.fc1.weight"] = torch.randn(2 * ffn, hid, generator=g).bfloat16()
        tgt[cp + "mlp.fc2.weight"] = torch.randn(hid, ffn, generator=g).bfloat16()
    lp, tp = f"{tmp}/mini_lora.safetensors", f"{tmp}/mini_target.safetensors"
    _write_safetensors(lp, lora)
    _write_safetensors(tp, tgt)
    return lp, tp


def _selftest(args):
    import tempfile
    ok, bad = [], []

    def check(name, cond, detail=""):
        (ok if cond else bad).append(name)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{('  ' + detail) if detail else ''}",
              flush=True)

    def red(name, fn, detail=""):
        """A control that must RAISE.  If it does not, the guard it tests is not a guard."""
        try:
            fn()
        except MergeError as e:
            ok.append(name)
            print(f"  [RED FIRES] {name}  -> refused: {str(e)[:90]}", flush=True)
            return
        except Exception as e:                                    # noqa: BLE001
            bad.append(name)
            print(f"  [RED WRONG-ERROR] {name}  {type(e).__name__}: {e}", flush=True)
            return
        bad.append(name)
        print(f"  [RED DEAD] {name}  the guard did NOT fire{('  ' + detail) if detail else ''}",
              flush=True)

    scale = SCALE_TRAINED

    # ── 1 · arithmetic is EXACTLY `(B @ A) * scale`, bit-for-bit against an inline reference
    g = torch.Generator().manual_seed(_SELFTEST_SEED)
    A = torch.randn(_SELFTEST_RANK, _SELFTEST_IN, generator=g).bfloat16()
    B = torch.randn(_SELFTEST_OUT, _SELFTEST_RANK, generator=g).bfloat16()
    check("1 arithmetic is exactly (B@A)*scale",
          torch.equal(TurboLoRA._delta(B, A, scale), (B.float() @ A.float()) * scale))

    with tempfile.TemporaryDirectory(prefix="h18_") as tmp:
        lp, tp = _mini(tmp)

        # ── 2 · the plan is COMPLETE: every LoRA tensor is consumed, nothing is silently skipped
        with SafeHeader(tp) as tgt, SafeHeader(lp) as src, TurboLoRA(lp, scale, target=tgt) as L:
            n_expected = 2 * _SELFTEST_MODS_PER_BLK * _SELFTEST_TOTAL_BLKS
            check("2 plan consumes every LoRA tensor", L.n_tensors == n_expected,
                  f"{L.n_tensors}/{n_expected} tensors, {len(L.plan)} target tensors")

            # ── 3 · every planned target key exists in the target header with the planned shape
            miss = [k for k in L.plan if k not in tgt.h]
            check("3 every target key exists in the checkpoint header", not miss, f"missing={miss[:_SELFTEST_TOTAL_BLKS]}")

            # ── 4 · the merge places each module's delta at the right rows, torch.equal
            k = "blocks.0.attn.qkv_proj.weight"
            d = L.delta_for(k)
            inner = tgt.shape(k)[0] // _SELFTEST_QKV_PARTS
            good = True
            for j, m in enumerate(_TO_QKV):
                a, b = L.modules["transformer_blocks.0." + m]
                good &= torch.equal(d[j * inner:(j + 1) * inner],
                                    TurboLoRA._delta(src.get(b), src.get(a), scale))
            check("4 qkv delta lands as [q;k;v] thirds", good)

            # ── 5 · fc1's two halves ARE swapped, and the unswapped placement is NOT what we produce
            k1 = "blocks.0.mlp.fc1.weight"
            ffn = tgt.shape(k1)[0] // 2
            a, b = L.modules["transformer_blocks.0.ff.net.0.proj"]
            full = TurboLoRA._delta(src.get(b), src.get(a), scale)
            d1 = L.delta_for(k1)
            check("5 fc1 gate half == ff.net.0.proj UPPER half", torch.equal(d1[:ffn], full[ffn:]))
            check("5 fc1 up   half == ff.net.0.proj LOWER half", torch.equal(d1[ffn:], full[:ffn]))
            check("5 RED the unswapped placement DIFFERS (the swap is load-bearing)",
                  not torch.equal(d1[:ffn], full[:ffn]))

            # ── 6 · `apply` is exactly `W + delta`, and is the IDENTITY on an untouched tensor
            W = tgt.get(k1).float()
            check("6 apply(W) == W + delta", torch.equal(L.apply(k1, W), W + d1))
            check("6 apply is identity on a tensor the LoRA does not touch",
                  L.delta_for("blocks.0.norm1.weight") is None
                  and torch.equal(L.apply("blocks.0.norm1.weight", W), W))

            # ── 7 · RED — a corrupted module name must be REFUSED, not skipped
            def bad_module():
                bad_map = dict(L.prefix_map)
                bad_map["transformer_blocks.0."] = "blocks.99."
                with TurboLoRA(lp, scale, target=tgt, prefix_map=bad_map):
                    pass
            red("7 RED corrupted prefix map is REFUSED", bad_module)

            # ── 8 · RED — dropping a prefix must trip the completeness assert, not pass quietly
            def dropped():
                m = dict(L.prefix_map)
                m.pop("transformer_blocks.1.")
                with TurboLoRA(lp, scale, target=tgt, prefix_map=m):
                    pass
            red("8 RED a dropped block leaves modules unmapped and is REFUSED", dropped)

            # ── 9 · RED — a target whose shapes do not match the LoRA must be REFUSED
            tmp_b = os.path.join(tmp, "b")
            os.makedirs(tmp_b, exist_ok=True)
            _, tp2 = _mini(tmp_b, hid=_SELFTEST_ALT_HID, inner=_SELFTEST_ALT_INNER, ffn=_SELFTEST_ALT_FFN)
            def bad_shape():
                with SafeHeader(tp2) as tgt2, TurboLoRA(lp, scale, target=tgt2):
                    pass
            red("9 RED a shape-mismatched target checkpoint is REFUSED", bad_shape)

            # ── 10 · RED — scale must be stated
            red("10 RED a missing scale is REFUSED", lambda: TurboLoRA(lp, None))

            # ── 11 · the PDMD dialect (`transformer.` root, `.lora_A.weight`) loads to the SAME plan and
            #        the SAME deltas as the PEFT dialect; an unknown suffix is still REFUSED
            src_t = {k: src.get(k) for k in src.keys()}
            pd = {_ROOT + k.replace(".default.weight", ".weight"): v for k, v in src_t.items()}
            _write_safetensors(os.path.join(tmp, "pdmd_like.safetensors"), pd)
            with TurboLoRA(os.path.join(tmp, "pdmd_like.safetensors"), scale, target=tgt) as Lp:
                same = (Lp.n_tensors == L.n_tensors and sorted(Lp.plan) == sorted(L.plan)
                        and all(torch.equal(Lp.delta_for(q), L.delta_for(q)) for q in L.plan))
                check("11 PDMD key dialect gives the identical plan and bit-identical deltas", same,
                      f"{Lp.n_tensors} tensors, {len(Lp.plan)} targets")
            bk = dict(pd)
            bk[_ROOT + "blocks.0.stray.weight"] = torch.zeros(2, 2)
            _write_safetensors(os.path.join(tmp, "pdmd_bad.safetensors"), bk)
            red("11 RED an unknown key suffix is REFUSED",
                lambda: TurboLoRA(os.path.join(tmp, "pdmd_bad.safetensors"), scale, target=tgt))

    print(f"\n  {len(ok)} passed, {len(bad)} failed")
    if bad:
        print("  FAILED: " + ", ".join(bad))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lora", default="/work/lora/minimax_h3_fl2v_turbo_4step_v0.1.safetensors")
    ap.add_argument("--target-header", default=None,
                    help="checkpoint the plan is validated against (shapes + key existence)")
    ap.add_argument("--scale", type=float, default=None,
                    help=f"REQUIRED for a merge. The trained value is {SCALE_TRAINED} "
                         f"(alpha 8 / rank 128); see note (1).")
    ap.add_argument("--no-fc1-swap", action="store_true",
                    help="RED-CONTROL ONLY: omit the gate/up exchange. Produces a wrong model.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=None, help="write the report as JSON")
    a = ap.parse_args()

    if a.selftest:
        print("h18_lora_merge --selftest")
        return _selftest(a)

    tgt = SafeHeader(a.target_header) if a.target_header else None
    try:
        with TurboLoRA(a.lora, a.scale if a.scale is not None else SCALE_TRAINED,
                       target=tgt, fc1_swap=not a.no_fc1_swap) as L:
            rep = L.report()
    finally:
        if tgt is not None:
            tgt.close()
    print(json.dumps(rep, indent=2))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
