#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_lora_ref.py -- R0a / R0d: the CPU reference LoRA trainer for MiniMax H3 (LORA-PLAN.md section 3).

CARD-FREE.  Runs CPU with the ComfyUI venv:   ~/comfyvenv/bin/python h3_lora_ref.py --selftest
It imports STOCK `comfy/ldm/minimax/model.py` (the same modules ComfyUI runs) and trains a peft-style LoRA on
the four fused sites per block (`attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2` = 200 targets).

WHAT THE STOCK CODE DOES NOT DO (found 2026-10-19, plan-changing; LORA-PLAN said "`in_training` branch suffices"):
  (1) the `in_training` rope branch calls `comfy_kitchen.rms_rope_split_half`, a custom op with NO autograd formula
      -> `RuntimeError: Trying to backward through comfy_kitchen.rms_rope_split_half.default`, and no float64.
      `shims()` swaps in the kitchen's own eager python implementation (`backends/eager/rope.py`), which is
      differentiable and is the very function the inference path (`rms_rope_split_half_`) reduces to on CPU.
  (2) `_mod_scale_shift` / `_mod_gate` mutate their operand in place -> autograd error on the saved norm output.
      `shims()` swaps in out-of-place versions with the SAME rounding sequence (mul, add / addcmul).
  Both shims are PROVEN equal to the stock forward with `torch.equal` (bf16 and fp32) by `--selftest` and by `--real-check`.

WHAT IS REDUCED (stated, not hidden):
  * `ref_forward` is a line-for-line replica of `MiniMaxH3Model._forward` (model.py:514-651) so that the float64
    gradcheck can run (stock hard-codes `.to(torch.float32)`).  It is proven `torch.equal` to stock `_forward` at bf16/fp32.
    It does NOT implement keyframe / ref conditioning rows (refuses them): the photo path is t2v-like, batch 1.
  * The gradcheck is at TOY width (hidden 32, 1 head x 128, ffn 24, 3 blocks); the real-weight check is a float64
    directional-derivative test on 2 real blocks.  The 50-block step runs at bf16 compute (production arithmetic).
  * LoRA path computed in the adapter dtype (fp32), added to the base output in the base dtype.

Gates (all in `--selftest`, each with an in-run red control; a run with 0 checks is a FAIL):
  G1 shims == stock forward (torch.equal) | G2 replica == stock _forward (torch.equal, audio_t>0 and 0)
  G3 B=0 forward torch.equal no-LoRA | G4 float64 gradcheck on adapter params, red: negated dA must FAIL
  G5 lr=0 -> params bit-identical | G6 checkpointed grads == plain grads | G7 stock unshimmed backward raises
"""
import argparse
import json
import math
import mmap
import os
import struct
import sys
import threading
import time
import warnings

sys.path.insert(0, os.path.expanduser("~/comfy"))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

SITES = ("qkv", "out", "fc1", "fc2")
_SITE_PATH = {"qkv": ("attn", "qkv_proj"), "out": ("attn", "out_proj"), "fc1": ("mlp", "fc1"), "fc2": ("mlp", "fc2")}
_TDT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
        "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool}
_SAFEHEADER_LEN_BYTES = 8
_KIB_PER_GIB = 1048576.0
_BYTES_PER_GIB = float(1024 ** 3)

_C = {}


def comfy_mods():
    """Import stock ComfyUI on CPU once (no device probe).  Same incantation as h3ss_bank_stats.py."""
    if _C:
        return _C
    argv, sys.argv = sys.argv, [sys.argv[0], "--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.ldm.common_dit
    import comfy.ldm.minimax.model as m
    import comfy.model_management as mm
    import comfy.ops
    import comfy.quant_ops
    import comfy_kitchen
    from comfy_kitchen.backends.eager import rope as eager_rope
    sys.argv = argv
    _C.update(m=m, mm=mm, ops=comfy.ops, qo=comfy.quant_ops, ck=comfy_kitchen, eager_rope=eager_rope, cd=comfy.ldm.common_dit)
    return _C


# --------------------------------------------------------------------------------------------- autograd shims
def _mod_scale_shift_oop(h, shift, scale, segments):
    return torch.cat([h[a:b].mul(1.0 + scale[row].to(h.dtype)).add(shift[row].to(h.dtype)) for a, b, row in segments])


def _mod_gate_oop(x, gate, other, segments):
    return torch.cat([torch.addcmul(x[a:b], other[a:b], gate[row].to(x.dtype)) for a, b, row in segments])


class shims:
    """Context manager: stock model code made differentiable.  Restores everything on exit."""

    def __init__(self, on=True, in_training=True, rope=True, mod=True):
        self.on, self.in_training, self.rope, self.mod = on, in_training, rope, mod

    def __enter__(self):
        C = comfy_mods()
        m, mm, ck = C["m"], C["mm"], C["ck"]
        self.saved = (m._mod_scale_shift, m._mod_gate, getattr(ck, "rms_rope_split_half", None), mm.in_training)
        if self.on and self.mod:
            m._mod_scale_shift, m._mod_gate = _mod_scale_shift_oop, _mod_gate_oop
        if self.on and self.rope:
            ck.rms_rope_split_half = C["eager_rope"].rms_rope_split_half
        mm.in_training = self.in_training
        return self

    def __exit__(self, *a):
        C = _C
        C["m"]._mod_scale_shift, C["m"]._mod_gate, C["ck"].rms_rope_split_half, C["mm"].in_training = self.saved


# --------------------------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """base(x) + scale * (x A^T) B^T.  `.weight` is forwarded because `comfy.ops.linear_input_act` reads `fc2.weight`."""

    def __init__(self, base, A, B, scale=1.0):
        super().__init__()
        self.base, self.A, self.B, self.scale = base, A, B, float(scale)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        lo = F.linear(F.linear(x.to(self.A.dtype), self.A), self.B)
        if self.scale != 1.0:
            lo = lo * self.scale
        return y + lo.to(y.dtype)


def site_module(model, i, site):
    a, b = _SITE_PATH[site]
    return getattr(getattr(model.blocks[i], a), b)


def make_adapters(model, rank, seed, b_std=0.0, dtype=torch.float32, blocks=None):
    """{(i, site): (A [r,in], B [out,r])} as nn.Parameters.  A ~ U(+-1/sqrt(in)) (peft kaiming_uniform a=sqrt(5)); B = 0 or N(0, b_std)."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for i in (range(len(model.blocks)) if blocks is None else blocks):
        for s in SITES:
            w = site_module(model, i, s).weight
            o, n = w.shape
            A = (torch.rand(rank, n, generator=g, dtype=torch.float64) * 2 - 1) / math.sqrt(n)
            B = torch.randn(o, rank, generator=g, dtype=torch.float64) * b_std
            out[(i, s)] = (nn.Parameter(A.to(dtype)), nn.Parameter(B.to(dtype)))
    return out


def attach(model, adapters, scale=1.0):
    saved = {}
    for (i, s), (A, B) in adapters.items():
        a, b = _SITE_PATH[s]
        parent = getattr(model.blocks[i], a)
        saved[(i, s)] = getattr(parent, b)
        setattr(parent, b, LoRALinear(saved[(i, s)], A, B, scale))
    return saved


def detach(model, saved):
    for (i, s), base in saved.items():
        a, b = _SITE_PATH[s]
        setattr(getattr(model.blocks[i], a), b, base)


def flat_params(adapters):
    return [p for k in sorted(adapters) for p in adapters[k]]


# --------------------------------------------------------------------------------------------- the forward replica
def ref_forward(model, x, timestep, context, payload=None, taps=None, ckpt=False, n_blocks=None, cdt=None, fdt=torch.float32):
    """Replica of MiniMaxH3Model._forward (model.py:514-651), parametrised on the fp32-island dtype `fdt` (float64 for gradcheck).
    Refuses cond/ref rows.  `taps` = {"idx": set(), "in": {}, "out": {}, "gout": {}} records block in/out and dL/d(block out)."""
    C = comfy_mods()
    m, mm = C["m"], C["mm"]
    payload = payload or {}
    if payload.get("keyframes") or payload.get("refs") or payload.get("cond_video_latents"):
        raise NotImplementedError("ref_forward: cond/ref rows are out of scope (photo path is t2v-like)")
    video_x, audio_x = x[0], x[1]
    orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
    video_x = C["cd"].pad_to_patch_size(video_x, model.patch_size)
    if video_x.shape[0] != 1:
        raise ValueError("batch 1 only")
    device = video_x.device
    dtype = cdt or context.dtype
    latent_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
    audio_t = audio_x.shape[-1]
    text_len = context.shape[1]
    layout = m.PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t)
    shift_v, shift_a = model.sigma_shift_video, model.sigma_shift_audio
    sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
    t_v = float(1.0 - sigma_v)
    t_a = float(1.0 - m.time_shift_sigma(sigma_v, shift_v, shift_a))
    seg_t = {"text": t_v, "video": t_v, "audio": t_a}
    unique_t = sorted({t_v, t_a})
    t_row = {t: i for i, t in enumerate(unique_t)}
    seg_tag = {"text": 1, "video": 0, "audio": 2}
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

    video_rows = m.patchify_video(video_x.to(fdt), model.patch_size)
    audio_rows = m.pack_audio(audio_x.to(fdt))
    video_embed = model.video_patch_proj(video_rows).to(dtype)
    audio_embed = model.audio_patch_proj(audio_rows).to(dtype)
    text_states = context[0]
    if text_states.shape[-1] != model.hidden_size:
        text_states = model.token_refiner(model.condition_proj(text_states))
    h = torch.empty(layout.seq_len, model.hidden_size, dtype=dtype, device=device)
    voff = aoff = 0
    for a, b, kind in layout.segments:
        n = b - a
        if kind == "text":
            h[a:b] = text_states
        elif kind in ("cond", "ref_img", "video"):
            h[a:b] = video_embed[voff:voff + n]
            voff += n
        else:
            h[a:b] = audio_embed[aoff:aoff + n]
            aoff += n

    t_vals = torch.tensor(unique_t, dtype=fdt, device=device)
    if model.use_adaln_curves:
        table = mm.cast_to(model.adaln_t_table, device=device)
        pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)
        i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
        t_emb = torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))
    else:
        t_emb = model.time_embedder(t_vals).to(dtype)
    rope_freqs = m.rope_rotation_table(model.rope_freqs(layout.position_ids, device), dtype)

    blocks = list(model.blocks) if n_blocks is None else list(model.blocks)[:n_blocks]
    for i, block in enumerate(blocks):
        if taps is not None and i in taps["idx"]:
            taps["in"][i] = h.detach().clone()
        if ckpt and torch.is_grad_enabled():
            h = torch.utils.checkpoint.checkpoint(block, h, t_emb, mod_segments, rope_freqs, use_reentrant=False)
        else:
            h = block(h, t_emb, mod_segments, rope_freqs)
        if taps is not None and i in taps["idx"]:
            taps["out"][i] = h.detach().clone()
            if h.requires_grad:
                h.register_hook(lambda g, i=i: taps["gout"].__setitem__(i, g.detach().clone()))

    video_seg = next((a, b, t_row[seg_t["video"]]) for a, b, k in layout.segments if k == "video")
    audio_seg = next((a, b, t_row[seg_t["audio"]]) for a, b, k in layout.segments if k == "audio")
    fl = model.final_layer
    shift, scale = fl.adaln_proj(t_emb)
    va, vb, vrow = video_seg
    aa, ab, arow = audio_seg
    hv = (fl.norm(h[va:vb]) * (1.0 + scale[vrow]) + shift[vrow]).to(fdt)
    ha = (fl.norm(h[aa:ab]) * (1.0 + scale[arow]) + shift[arow]).to(fdt)
    v, a = fl.video_out(hv), fl.audio_out(ha)
    video_out = m.unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, model.latents_dim, model.patch_size)
    video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
    audio_out = m.unpack_audio(a)
    return [-video_out.to(video_x.dtype), -audio_out.to(audio_x.dtype)]


# --------------------------------------------------------------------------------------------- training batch / loss
def sample_sigma(seed, shift=12.0):
    """u~U(0,1), sigma = shift*u/(1+(shift-1)u): the video schedule family the sampler uses (model.py time_shift_sigma, shift 12)."""
    u = float(torch.rand(1, generator=torch.Generator().manual_seed(seed)))
    return shift * u / (1.0 + (shift - 1.0) * u)


def make_noisy(x0, seed, sigma, audio_t, dtype=torch.float32):
    """Flow-matching input: x_t = (1-s) x0 + s eps; target = eps - x0 (ComfyUI CONST convention -- sign settled by --sign-check).
    Audio is pure noise and is excluded from the loss."""
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn(x0.shape, generator=g, dtype=torch.float32)
    xt = ((1.0 - sigma) * x0.float() + sigma * eps).to(dtype)
    aud = torch.randn(1, 32, 2, audio_t, generator=g, dtype=torch.float32).to(dtype)
    return xt, aud, (eps - x0.float()).to(dtype), eps


def video_loss(out, target):
    return ((out[0].to(target.dtype) - target) ** 2).mean()


# --------------------------------------------------------------------------------------------- real checkpoint (mmap, zero-copy)
class MmapST:
    """Read-only safetensors view.  `get(k)` is a ZERO-COPY tensor on a private file mapping (page cache, not anon RSS)."""

    def __init__(self, path):
        self.path = path
        self.mm = None
        self.f = open(path, "rb")
        try:
            n = struct.unpack("<Q", self.f.read(_SAFEHEADER_LEN_BYTES))[0]
            self.h = json.loads(self.f.read(n))
            self.d0 = _SAFEHEADER_LEN_BYTES + n
            self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_COPY)
        except BaseException:
            self.close()
            raise

    def close(self):
        mm = getattr(self, "mm", None)
        if mm is not None:
            self.mm = None
            try:
                mm.close()
            except BufferError:
                pass
        f = getattr(self, "f", None)
        if f is not None:
            self.f = None
            f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def keys(self):
        return [k for k in self.h if k != "__metadata__"]

    def meta_tensor(self, k):
        e = self.h[k]
        return torch.empty(e["shape"], dtype=_TDT[e["dtype"]], device="meta")

    def get(self, k):
        e = self.h[k]
        a, b = e["data_offsets"]
        dt = _TDT[e["dtype"]]
        n = (b - a) // torch.empty((), dtype=dt).element_size()
        return torch.frombuffer(self.mm, dtype=dt, count=n, offset=self.d0 + a).reshape(e["shape"])


def build_real_model(path, dtype=torch.bfloat16, block_keep=None):
    """Stock model built on meta from the checkpoint's own shapes (comfy.model_detection), weights assigned zero-copy from the mmap.
    A tensor whose file dtype differs from the dtype the stock constructor declares is converted (that is what stock's copy-load does)."""
    C = comfy_mods()
    import comfy.model_detection as md
    st = MmapST(path)
    try:
        keys = st.keys()
        cfg = md.detect_unet_config({k: st.meta_tensor(k) for k in keys}, "")
        cfg.pop("image_model", None)
        model = C["m"].MiniMaxH3Model(**cfg, image_model="minimax_h3", dtype=dtype, device="meta", operations=C["ops"].disable_weight_init)
        declared = {n: p for n, p in model.named_parameters()}
        declared.update({n: b for n, b in model.named_buffers()})
        sd, missing = {}, []
        for n, p in declared.items():
            if block_keep is not None and n.startswith("blocks.") and int(n.split(".")[1]) not in block_keep:
                continue
            if n not in st.h:
                missing.append(n)
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t = st.get(n)
            sd[n] = t if t.dtype == p.dtype else t.to(p.dtype)
        unexpected = [k for k in keys if k not in declared]
        model.load_state_dict(sd, strict=False, assign=True)
        model.requires_grad_(False)
        model.eval()
        return model, st, cfg, {"missing": missing, "unexpected": unexpected, "loaded": len(sd)}
    except BaseException:
        st.close()
        raise


# --------------------------------------------------------------------------------------------- memory meter
def _status():
    d = {}
    with open("/proc/self/status", encoding="utf-8") as fh:
        for ln in fh:
            k, _, v = ln.partition(":")
            if k in ("VmRSS", "RssAnon", "RssFile", "VmHWM"):
                d[k] = int(v.split()[0]) / _KIB_PER_GIB
    return d


class MemMeter:
    """Polls RssAnon / RssFile (GiB) and records the peaks; also reads the cgroup memory.peak if the kernel exposes it."""

    def __init__(self, period=0.25):
        self.peak = {"RssAnon": 0.0, "RssFile": 0.0, "VmRSS": 0.0}
        self._stop = False
        self._t = threading.Thread(target=self._run, args=(period,), daemon=True)

    def _run(self, period):
        while not self._stop:
            s = _status()
            for k in self.peak:
                self.peak[k] = max(self.peak[k], s.get(k, 0.0))
            time.sleep(period)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self._t.join()

    def result(self):
        r = {k + "_peak_GiB": round(v, 2) for k, v in self.peak.items()}
        try:
            with open("/proc/self/cgroup", encoding="utf-8") as cg_fh:
                cg = cg_fh.read().strip().split("::")[-1]
            with open(f"/sys/fs/cgroup{cg}/memory.peak", encoding="utf-8") as pk_fh:
                r["cgroup_memory_peak_GiB"] = round(int(pk_fh.read()) / _BYTES_PER_GIB, 2)
        except Exception:
            pass
        return r


# --------------------------------------------------------------------------------------------- toy model
def toy_model(seed, dtype, blocks=3, hidden=32, ffn=24, text_dim=48, refiners=1):
    C = comfy_mods()
    g = torch.Generator().manual_seed(seed)
    model = C["m"].MiniMaxH3Model(hidden_size=hidden, num_layers=blocks, token_refiner_num_layers=refiners, num_attention_heads=1,
                                  attention_head_dim=128, ffn_hidden_size=ffn, text_dim=text_dim, time_embed_dim=8,
                                  adaln_curve_grid=9, rope_inv_freq_len=16, dtype=dtype, device="cpu",
                                  operations=C["ops"].disable_weight_init)
    for n, p in list(model.named_parameters()):
        if n.endswith("norm.weight") or n.endswith("norm1.weight") or n.endswith("norm2.weight") or "q_norm" in n or "k_norm" in n or "final_norm" in n:
            v = 1.0 + 0.1 * torch.randn(p.shape, generator=g)
        elif n.endswith(".bias"):
            v = 0.05 * torch.randn(p.shape, generator=g)
        else:
            v = 0.15 * torch.randn(p.shape, generator=g)
        p.data = v.to(p.dtype)
    model.rope.inv_freq.data = (1.0 / (10000.0 ** (torch.arange(16, dtype=torch.float32) / 16.0)))
    model.adaln_t_table.data = torch.randn(9, 8, generator=g)
    model.requires_grad_(False)
    model.eval()
    return model


def toy_inputs(seed, text_len=5, T=2, H=4, W=4, audio_t=2, text_width=None, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    vx = torch.randn(1, 24, T, H, W, generator=g)
    ax = torch.randn(1, 32, 2, audio_t, generator=g)
    ctx = torch.randn(1, text_len, text_width or 48, generator=g)
    ts = torch.tensor([420.0])
    return vx.to(dtype), ax.to(dtype), ts, ctx


# --------------------------------------------------------------------------------------------- selftest
class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail=""):
        self.rows.append((name, bool(ok), detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)

    def red(self, name, fired, detail=""):
        """A red control PASSES when the broken case is caught."""
        self.add("RED " + name, fired, detail)

    def done(self):
        n = len(self.rows)
        p = sum(1 for r in self.rows if r[1])
        print(f"h3_lora_ref selftest: {p}/{n} PASS" + ("" if n and p == n else "  -> FAIL"))
        return n > 0 and p == n


def selftest(threads=2):
    torch.set_num_threads(threads)
    C = comfy_mods()
    m = C["m"]
    ck = Checks()
    torch.manual_seed(0)

    # ---- G1/G2: shims and replica equal STOCK, bf16 and fp32, audio_t > 0 and 0, with tag runs in the text span
    for dt in (torch.bfloat16, torch.float32):
        model = toy_model(1, dt)
        for audio_t in (2, 0):
            vx, ax, ts, ctx = toy_inputs(2, audio_t=audio_t)
            ctx = ctx.to(dt)
            tags = torch.tensor([[1, 1, 0, 0, 1]])
            payload = {"text_token_tags": tags}
            with torch.no_grad():
                with shims(on=False, in_training=False):
                    stock = model._forward([vx, ax], ts, ctx, minimax_payload=payload)
                with shims():
                    mine = ref_forward(model, [vx, ax], ts, ctx, payload=payload)
                    mine_cp = ref_forward(model, [vx, ax], ts, ctx, payload=payload, ckpt=True)
            same = torch.equal(stock[0], mine[0]) and torch.equal(stock[1], mine[1])
            ck.add(f"G1/G2 replica+shims == stock _forward torch.equal  {str(dt)[6:]} audio_t={audio_t}", same,
                   f"video_absmax={stock[0].abs().max().item():.3g}")
            ck.add(f"G2 ckpt flag inert under no_grad  {str(dt)[6:]} audio_t={audio_t}", torch.equal(mine[0], mine_cp[0]))
    # red: a replica with a different sigma must NOT equal stock
    model = toy_model(1, torch.float32)
    vx, ax, ts, ctx = toy_inputs(2)
    with torch.no_grad():
        with shims(on=False, in_training=False):
            stock = model._forward([vx, ax], ts, ctx)
        with shims():
            wrong = ref_forward(model, [vx, ax], ts + 25.0, ctx)
    ck.red("replica at sigma+0.025 differs from stock", not torch.equal(stock[0], wrong[0]))
    # red: shim with a wrong residual gate must differ (the equality check can fail)
    orig = m._mod_gate
    with torch.no_grad():
        with shims():
            good = ref_forward(model, [vx, ax], ts, ctx)
            m._mod_gate = lambda x, g, o, s: _mod_gate_oop(x, g * 1.01, o, s)
            bad = ref_forward(model, [vx, ax], ts, ctx)
    m._mod_gate = orig
    ck.red("gate*1.01 shim differs from the good shim", not torch.equal(good[0], bad[0]))

    # ---- G7: stock training branch cannot backprop (the plan-changing finding): (a) rope custom op alone, (b) fully stock
    for label, kw, needle in (("G7a rope custom op has no autograd formula (mod shims ON, rope shim OFF)", dict(rope=False), "autograd formula"),
                              ("G7b fully stock training branch fails to backprop", dict(on=False), "")):
        model = toy_model(3, torch.float32)
        ad = make_adapters(model, 2, 5, b_std=0.05)
        sv = attach(model, ad)
        vx, ax, ts, ctx = toy_inputs(4, text_width=32)
        why, raised = "did not raise", False
        try:
            with shims(**kw):
                out = ref_forward(model, [vx, ax], ts, ctx)
                video_loss(out, torch.zeros_like(out[0])).backward()
        except RuntimeError as e:
            why = str(e)[:80]
            raised = needle in str(e)
        ck.add(label, raised, why)
        detach(model, sv)

    # ---- G3: B=0 forward torch.equal no-LoRA (bf16, fp32, fp64); B!=0 differs
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        model = toy_model(6, torch.float32)
        if dt == torch.float64:
            model = model.double()
        elif dt == torch.bfloat16:
            model = toy_model(6, dt)
        fdt = torch.float64 if dt == torch.float64 else torch.float32
        vx, ax, ts, ctx = toy_inputs(7, text_width=32, dtype=fdt)
        ctx = ctx.to(dt)
        with torch.no_grad(), shims():
            base = ref_forward(model, [vx, ax], ts, ctx, cdt=dt, fdt=fdt)
            ad0 = make_adapters(model, 4, 8, b_std=0.0, dtype=fdt)
            sv = attach(model, ad0)
            z = ref_forward(model, [vx, ax], ts, ctx, cdt=dt, fdt=fdt)
            detach(model, sv)
            ad1 = make_adapters(model, 4, 8, b_std=0.05, dtype=fdt)
            sv = attach(model, ad1)
            nz = ref_forward(model, [vx, ax], ts, ctx, cdt=dt, fdt=fdt)
            detach(model, sv)
        ck.add(f"G3 B=0 forward torch.equal no-LoRA  {str(dt)[6:]}", torch.equal(base[0], z[0]) and torch.equal(base[1], z[1]))
        ck.red(f"B!=0 forward differs from no-LoRA  {str(dt)[6:]}", not torch.equal(base[0], nz[0]),
               f"max|d|={(base[0].float() - nz[0].float()).abs().max().item():.3g}")

    # ---- G4: float64 gradcheck on every adapter param (2.6k scalars), red: negated dA
    model = toy_model(9, torch.float32).double()
    vx, ax, ts, ctx = toy_inputs(10, text_width=32, dtype=torch.float64)
    ctx = ctx.double()
    xt, aud, tgt, _ = make_noisy(vx, 11, 0.6, 2, torch.float64)
    ad = make_adapters(model, 2, 12, b_std=0.1, dtype=torch.float64)
    sv = attach(model, ad)
    params = flat_params(ad)

    def loss_fn(*_):
        with shims():
            out = ref_forward(model, [xt, aud], ts, ctx, cdt=torch.float64, fdt=torch.float64)
        return video_loss(out, tgt)

    n_el = sum(p.numel() for p in params)
    t0 = time.time()
    ok = True
    try:
        torch.autograd.gradcheck(loss_fn, tuple(params), eps=1e-5, atol=1e-7, rtol=1e-5, fast_mode=False)
    except Exception as e:
        ok = False
        print("   gradcheck message:", " | ".join(str(e).splitlines()[:6])[:600])
    ck.add(f"G4 float64 gradcheck, {len(params)} tensors / {n_el} scalars, elementwise central differences", ok,
           f"{time.time() - t0:.1f}s")
    # my own numbers: max rel error of analytic vs central FD over a sample of scalars
    for p in params:
        p.grad = None
    loss_fn().backward()
    gen = torch.Generator().manual_seed(13)
    worst = 0.0
    for p in params[:: max(1, len(params) // 12)]:
        for _ in range(6):
            idx = int(torch.randint(0, p.numel(), (1,), generator=gen))
            old = p.data.view(-1)[idx].item()
            eps = 1e-5
            p.data.view(-1)[idx] = old + eps
            lp = loss_fn().item()
            p.data.view(-1)[idx] = old - eps
            lm = loss_fn().item()
            p.data.view(-1)[idx] = old
            g = p.grad.view(-1)[idx].item()
            worst = max(worst, abs((lp - lm) / (2 * eps) - g) / float(p.grad.abs().max()))
    ck.add("G4 sampled-scalar FD vs autograd, max |err| / max|grad of that tensor| < 1e-6", worst < 1e-6, f"worst {worst:.2e}")
    # red: negate one site's dA through a hook -> gradcheck must FAIL
    hk = ad[(1, "fc1")][0].register_hook(lambda g: -g)
    fired = False
    try:
        torch.autograd.gradcheck(loss_fn, tuple(params), eps=1e-5, atol=1e-7, rtol=1e-5, fast_mode=True)
    except Exception:
        fired = True
    hk.remove()
    ck.red("negated dA (block1 fc1) fails gradcheck", fired)
    # red: a transposed-A site (square case) must not match. Use qkv-free check: swap A<->B roles is shape-invalid, so re-run with A scaled 2x in fwd only
    old_scale = None
    sv2 = None
    lo = site_module(model, 0, "out")
    old_scale, lo.scale = lo.scale, 2.0
    for p in params:
        p.grad = None
    f_scaled = loss_fn().item()
    lo.scale = old_scale
    ck.red("doubled adapter scale changes the loss (knob connected)", abs(f_scaled - loss_fn().item()) > 1e-9)

    # ---- grads reach every factor; the disconnected-block red
    nz_all = all((p.grad is not None and float(p.grad.abs().max()) > 0) for p in params)
    for p in params:
        p.grad = None
    loss_fn().backward()
    nz_all = all((p.grad is not None and float(p.grad.abs().max()) > 0) for p in params)
    ck.add("every one of the adapter factors receives a non-zero gradient (B!=0)", nz_all, f"{len(params)} factors")
    lo1 = site_module(model, 1, "fc2")
    keep = lo1.B
    lo1.B = nn.Parameter(keep.detach().clone())          # a disconnected copy
    for p in params:
        p.grad = None
    loss_fn().backward()
    ck.red("a disconnected adapter reads grad None (detection works)", keep.grad is None)
    lo1.B = keep

    # ---- G5: AdamW lr=0 -> bit-identical, lr>0 changes
    for p in params:
        p.grad = None
    loss_fn().backward()
    before = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=0.0, weight_decay=0.01)
    opt.step()
    ck.add("G5 lr=0 AdamW step -> every param torch.equal before", all(torch.equal(a, p) for a, p in zip(before, params)))
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01)
    opt.step()
    ck.red("lr=1e-3 step moves params", not all(torch.equal(a, p) for a, p in zip(before, params)))
    for a, p in zip(before, params):
        p.data.copy_(a)

    # ---- G6: checkpoint recompute gives identical grads (CPU deterministic)
    def grads(ckpt):
        for p in params:
            p.grad = None
        with shims():      # backward INSIDE the context: checkpoint recompute re-runs the block forward
            out = ref_forward(model, [xt, aud], ts, ctx, cdt=torch.float64, fdt=torch.float64, ckpt=ckpt)
            video_loss(out, tgt).backward()
        return [p.grad.clone() for p in params]
    g0, g1 = grads(False), grads(True)
    ck.add("G6 checkpointed grads torch.equal plain grads", all(torch.equal(a, b) for a, b in zip(g0, g1)),
           f"max|d|={max((a - b).abs().max().item() for a, b in zip(g0, g1)):.2g}")
    detach(model, sv)
    return ck.done()


# --------------------------------------------------------------------------------------------- real-weight commands
def load_batch(path):
    b = torch.load(path, map_location="cpu", weights_only=False)
    return b


def cmd_real_check(a):
    """Real fl2va weights, first `--blocks` blocks: (1) shims+replica torch.equal stock, bf16; (2) float64 directional derivative; red: doubled scale."""
    torch.set_num_threads(a.threads)
    C = comfy_mods()
    batch = load_batch(a.batch)
    model, st, cfg, info = build_real_model(a.ckpt, block_keep=set(range(a.blocks)))
    print("config", {k: cfg[k] for k in ("num_layers", "hidden_size", "num_attention_heads", "attention_head_dim", "ffn_hidden_size", "adaln_curve_grid", "time_embed_dim")}, info["loaded"], "tensors, unexpected", info["unexpected"][:3])
    x0, rows = batch["latent"], batch["text_rows"]
    sigma = a.sigma
    xt, aud, tgt, _ = make_noisy(x0, a.seed, sigma, a.audio_t)
    ts = torch.tensor([sigma * 1000.0])
    ck = Checks()
    with torch.no_grad():
        with shims(on=False, in_training=False):
            stock = C["m"].MiniMaxH3Model._forward(_NBlocks(model, a.blocks), [xt, aud], ts, rows.to(torch.bfloat16), minimax_payload={"text_token_tags": batch.get("text_tags")})
        with shims():
            mine = ref_forward(model, [xt, aud], ts, rows.to(torch.bfloat16), payload={"text_token_tags": batch.get("text_tags")}, n_blocks=a.blocks)
    ck.add(f"real {a.blocks} blocks: replica+shims torch.equal stock _forward (bf16)", torch.equal(stock[0], mine[0]) and torch.equal(stock[1], mine[1]),
           f"|out|max={mine[0].abs().max().item():.3g}")
    # float64 directional derivative on the same blocks
    f64 = {n: p for n, p in model.named_parameters()}
    for n, p in f64.items():
        if p.is_meta:
            continue
        p.data = p.data.double()
    for n, b in model.named_buffers():
        b.data = b.data.double()
    model.double()
    ad = make_adapters(model, a.rank, a.seed, b_std=a.b_std, dtype=torch.float64, blocks=range(a.blocks))
    sv = attach(model, ad)
    params = flat_params(ad)
    rows64 = rows.double()
    xt64, aud64, tgt64, _ = make_noisy(x0, a.seed, sigma, a.audio_t, torch.float64)

    def loss_fn():
        with shims():
            out = ref_forward(model, [xt64, aud64], ts, rows64, payload={"text_token_tags": batch.get("text_tags")},
                              cdt=torch.float64, fdt=torch.float64, n_blocks=a.blocks)
        return video_loss(out, tgt64)
    for p in params:
        p.grad = None
    L0 = loss_fn()
    L0.backward()
    grads = [p.grad.clone() for p in params]
    gen = torch.Generator().manual_seed(21)
    worst = 0.0
    for k in range(a.dirs):
        d = [torch.randn(p.shape, generator=gen, dtype=torch.float64) for p in params]
        nrm = math.sqrt(sum(float((x * x).sum()) for x in d))
        d = [x / nrm for x in d]
        ana = sum(float((g * x).sum()) for g, x in zip(grads, d))
        eps = a.eps
        with torch.no_grad():
            for p, x in zip(params, d):
                p.add_(x, alpha=eps)
            lp = float(loss_fn())
            for p, x in zip(params, d):
                p.add_(x, alpha=-2 * eps)
            lm = float(loss_fn())
            for p, x in zip(params, d):
                p.add_(x, alpha=eps)
        fd = (lp - lm) / (2 * eps)
        rel = abs(fd - ana) / (abs(ana) + 1e-30)
        worst = max(worst, rel)
        print(f"  dir {k}: analytic {ana:.8e}  FD {fd:.8e}  rel {rel:.2e}")
    ck.add(f"real {a.blocks}-block float64 directional derivative, {a.dirs} random unit directions, max rel err < 1e-5", worst < 1e-5, f"worst {worst:.2e}")
    # red: negated gradient
    ana = sum(float((-g * x).sum()) for g, x in zip(grads, d))
    ck.red("negated gradient fails the same test", abs(fd - ana) / (abs(ana) + 1e-30) > 1e-2)
    return ck.done()


class _NBlocks:
    """Stock `_forward` iterates `self.blocks`; this view exposes only the first n blocks (real-check on a prefix). Everything else delegates."""

    def __init__(self, model, n):
        object.__setattr__(self, "_m", model)
        object.__setattr__(self, "blocks", nn.ModuleList(list(model.blocks)[:n]))

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "_m"), k)


def cmd_step(a):
    """One full AdamW step on all 50 blocks at the batch's S: loss, per-site grads, goldens, s/step, peak memory (R0a + R0d)."""
    torch.set_num_threads(a.threads)
    batch = load_batch(a.batch)
    t0 = time.time()
    model, st, cfg, info = build_real_model(a.ckpt)
    print(f"model built {time.time() - t0:.1f}s  tensors {info['loaded']}  missing {info['missing'][:3]}  unexpected {info['unexpected'][:3]}", flush=True)
    x0, rows = batch["latent"], batch["text_rows"].to(torch.bfloat16)
    sigma = a.sigma if a.sigma is not None else sample_sigma(a.seed)
    xt, aud, tgt, eps = make_noisy(x0, a.seed, sigma, a.audio_t)
    ts = torch.tensor([sigma * 1000.0])
    payload = {"text_token_tags": batch.get("text_tags")}
    ad = make_adapters(model, a.rank, a.seed, b_std=a.b_std)
    attach(model, ad)
    params = flat_params(ad)
    for p in params:
        p.requires_grad_(True)
    init = {k: (A.detach().clone(), B.detach().clone()) for k, (A, B) in ad.items()}
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    taps = {"idx": {0, 25, 49}, "in": {}, "out": {}, "gout": {}}
    res = {"sigma": sigma, "seed": a.seed, "S_rows": None, "steps": []}
    with MemMeter() as mem:
        for step in range(a.steps):
            t1 = time.time()
            with shims():      # backward inside the context: checkpoint recompute must see the shims
                out = ref_forward(model, [xt, aud], ts, rows, payload=payload, taps=taps if step == 0 else None, ckpt=True)
                t_f = time.time() - t1
                loss = video_loss(out, tgt)
                for p in params:
                    p.grad = None
                t2 = time.time()
                loss.backward()
                t_b = time.time() - t2
            if step == 0:
                grads = {k: (A.grad.clone(), B.grad.clone()) for k, (A, B) in ad.items()}
            opt.step()
            res["steps"].append({"loss": float(loss), "fwd_s": round(t_f, 2), "bwd_s": round(t_b, 2), "step_s": round(time.time() - t1, 2)})
            print(f"  step {step}: loss {float(loss):.6f} fwd {t_f:.1f}s bwd {t_b:.1f}s total {time.time() - t1:.1f}s", flush=True)
    res["mem"] = mem.result()
    res["gnorm_finite"] = all(torch.isfinite(g).all().item() for gg in grads.values() for g in gg)
    res["gnorm_zero_sites"] = [f"{k[0]}.{k[1]}" for k, (gA, gB) in grads.items() if float(gA.abs().max()) == 0 and float(gB.abs().max()) == 0]
    print(json.dumps(res), flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        torch.save({"inputs": {"x_t": xt, "audio": aud, "timestep": ts, "text_rows": rows, "target": tgt, "eps": eps, "x0": x0, "payload": payload},
                    "taps": {k: taps[k] for k in ("in", "out", "gout")}, "params_init": init, "grads": grads,
                    "params_after": {k: (A.detach().clone(), B.detach().clone()) for k, (A, B) in ad.items()},
                    "loss": res["steps"][0]["loss"], "rank": a.rank, "b_std": a.b_std, "lr": a.lr, "meta": res},
                   os.path.join(a.out, "golden.pt"))
    return 0


def cmd_sign_check(a):
    """Settle the loss-target sign: with real weights, is the stock output nearer (eps - x0) or (x0 - eps)?  Reported, not asserted."""
    torch.set_num_threads(a.threads)
    batch = load_batch(a.batch)
    model, st, cfg, info = build_real_model(a.ckpt)
    x0, rows = batch["latent"], batch["text_rows"].to(torch.bfloat16)
    out = {}
    for sigma in a.sigmas:
        xt, aud, tgt, _ = make_noisy(x0, a.seed, sigma, a.audio_t)
        with torch.no_grad(), shims():
            o = ref_forward(model, [xt, aud], torch.tensor([sigma * 1000.0]), rows, payload={"text_token_tags": batch.get("text_tags")})
        cos = float(F.cosine_similarity(o[0].float().flatten(), tgt.float().flatten(), dim=0))
        out[sigma] = {"cos(out, eps-x0)": round(cos, 4), "mse_to_eps-x0": float(((o[0].float() - tgt.float()) ** 2).mean()),
                      "mse_to_x0-eps": float(((o[0].float() + tgt.float()) ** 2).mean())}
        print(sigma, out[sigma], flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--real-check", action="store_true")
    ap.add_argument("--step", action="store_true")
    ap.add_argument("--sign-check", action="store_true")
    ap.add_argument("--ckpt", default="/home/host/h3/models/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors")
    ap.add_argument("--batch")
    ap.add_argument("--out")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--b-std", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--sigmas", type=float, nargs="*", default=[0.3, 0.6, 0.9])
    ap.add_argument("--audio-t", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--dirs", type=int, default=4)
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(a.threads) else 1)
    if a.real_check:
        a.sigma = a.sigma if a.sigma is not None else 0.6
        sys.exit(0 if cmd_real_check(a) else 1)
    if a.step:
        sys.exit(cmd_step(a))
    if a.sign_check:
        sys.exit(cmd_sign_check(a))
    ap.print_help()


if __name__ == "__main__":
    main()
