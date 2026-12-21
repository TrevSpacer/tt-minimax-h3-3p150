# MiniMax H3 (2×–3× Blackhole P150) — 24fps Quality & Steering Playbook

> Silicon-verified across 90+ full renders (`73f`, `141f`, `243f`, native `1920×1088` 1080p, and up to `9` pics + `3` ref/Blender vids + `3` audios `ref2va`) on 2× Blackhole P150b (+ optional 3rd P150 Qwen3-VL), native `ttnn 0.81.1`, `FP32` RoPE, and async CPU-overlapped `DP=2` RAW VAE (`56.14 dB` vs CPU).

---

## 1. Locked 24fps Sampling Tiers (`ClownSampler_Beta` + `MiniMaxH3SigmaShift`)

Always use `MiniMaxH3SigmaShift(shift_video=12.0, shift_audio=3.0)` and `BasicScheduler(scheduler="beta57")`.

| Tier | Profile | Sampler & Steps | `eta` | Guider | `1280×704×141f` (`5.9 s`) | Speedup vs `pristine_bf16` | When to use |
|---|---|---|---|---|---:|---:|---|
| **Sub-90s Cinema Master v3 (`141f` — Default)** | `bfp8_sparse` | `multistep/res_2m`, **`10` st** | **`0.25`** | `TTMiniMaxH3AVGuider` (`apg`, `cfg_v=1.6`, **`σ≥0.98`**, **`stride=2`**) | **`1.48–1.53 min`** (`89.0–91.7 s`) | **`4.80×–4.95×`** | Default Sub-90s Cinema Master across all genres (`fl2va` & `ref2va`). Use `stride=1` for extreme 2D action. |
| **Long 10.1 s Cinema (`243f`)** | `bfp8_sparse` | `multistep/res_2m`, **`10` st** | **`0.25`** | `TTMiniMaxH3AVGuider` (`apg`, `cfg_v=1.6`, **`σ≥0.98`**, **`stride=2`**) | **`2.77 min`** (`166.1 s` for `243f`) | **`3.17×` (S2) / `~5.8×` (APG)** | Full `10.1 s` 24fps + audio (`shTail=0.958`, sharper than `526.1 s` BF16 gold at `f=242`). |
| **Heavy Multi-Ref + Blender (`ref2va`, `141f`)** | `bfp8_sparse` | `multistep/res_2m`, **`10` st** | **`0.25`** | `TTMiniMaxH3AVGuider` (`apg`, `cfg_v=1.6`, **`σ≥0.98`**, **`stride=2`**) | **`133.2 s` cold / `119.9 s` cached** (4-ref+Blender) · **`185–189 s` cold / `169.3 s` cached** (9-pic+3-vid+3-aud) | **`2.61×–2.90×` e2e** | `0` spikes, `0%` clay leakage, `18.37 GiB/card` free DRAM. |
| **Unguided Daily (10st)** | `bfp8_sparse` | `multistep/res_2m`, `10` st | **`0.25`** | `BasicGuider` | **`~63 s`** (`141f`) / **`~118 s`** (`243f`) | **`~7.0×`** | Fastest full-motion draft (`10` evals vs `15`). |
| **Cinema Master (Extreme Fast Action)** | `bfp8_fast` (100% Dense `HiFi2` SDPA) | `multistep/res_2m`, `16` st | **`0.25`** | `TTMiniMaxH3AVGuider` (`apg`, `cfg_v=1.6`, `σ≥0.82`, **`stride=1`**) | **`5.91 min`** (`354.6 s`) | **`1.24×`** | Mandatory for extreme rapid limb/sword 2D anime action (`shTail=0.680` vs BF16 gold `0.628`). |
| **Native 1080p Cinema (`1920×1088`)** | `bfp8_fast` / `pristine_bf16` | `multistep/res_2m`, `12` st | **`0.25`** | `BasicGuider` | `~12.0 min` (`bfp8_fast`) / `14.9 min` (`pristine_bf16`) | **`1.24×`** | Fits natively on 2× P150 (`17.65 GiB/card` free on `bfp8_fast`). |

### Proven Settings to Avoid
- **`bong_tangent` scheduler:** causes vertical block/stripe artifacts on dark scenes (`patch_seam=1.237`).
- **`shift_video = 9.0`:** breaks fast-motion sparks into blocky shimmer (`patch_seam=1.355`). Keep `12.0`.
- **`eta = 0.50`:** adds excess pixel boiling (`E_warp +15–25%`) compared to `eta = 0.25`.
- **`CFG >= 2.0` (standard CFG):** overcooks highlights into neon magenta streaks. Use `TTMiniMaxH3AVGuider` in `apg` mode at `cfg_video = 1.5–1.6`, `apg_norm_threshold = 0.0`.
- **Stock ComfyUI `res_multistep`:** EDM additive VE-SDE corrupts H3 flow-matching colors and spikes. Always use `RES4LYF` `ClownSampler_Beta` (`multistep/res_2m`).
- **VAE `tile_size = 384`:** drops PSNR to `41.85 dB` with a visible `16×16` patch grid. Keep locked at **`tile_size = 256`** (`56.14 dB`).

---

## 2. Prompt Architecture & Killing the 1-Second Opening Freeze

MiniMax H3's `Qwen3-VL-32B` has **no chat template** and expects structured sections directly after spliced `<Picture i>` / `<Video k>` vision blocks:

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description:
[Shot 1] Already in continuous motion at 0.00 seconds on <Picture 1>, <subject> is mid-<action>...
From 0.0 to 2.0 seconds, <beat 1 + explicit physical contact/gesture>.
From 2.0 to 4.0 seconds, <beat 2>.
From 4.0 to 5.9 seconds, <beat 3 + landing pose>.
The camera <single clear move: arcs smoothly left / pushes in / dollies back>.
Nobody speaks. Anamorphic 35mm cinema, shallow depth of field, <locked color palette>, soft film grain.
No readable text, signs or lettering anywhere in the frame.

overall_soundscape:
<Environment tone + 2-3 specific tactile foley cues synchronized to the beats>. No voices, no speech.

non_diegetic_music:
N/A
```

### Measured Steering Rules
1. **Always use the structured headers** (`integrated_multimodal_description:`, `overall_soundscape:`, `non_diegetic_music: N/A`) — plain prose degrades tail sharpness and leaks stray vocal noise.
2. **Start mid-motion + timed beats** (`"Already in continuous motion at 0.00 seconds..."`) — boosts first-second optical flow **`8.6×`** (`0.80 → 6.86 px/frame`) with `0` spikes.
3. **Dual-keyframe (`first_frame` + `last_frame`) anti-cut law:** `first_frame` is plain-stretched while `last_frame` is center cover-cropped — match both aspect ratios to `(W, H)` and keep matching lens/lighting/face geometry, otherwise H3 inserts a hard cut around `f=22–24`.

---

## 3. Multi-Reference & Blender Playblast Steering (`ref2va`)

- **Exact tag order in `MiniMaxH3ReferenceToVideo`:** all `ref_images` (`<Picture 1>..<Picture 9>`), then `ref_videos` (with paired soundtrack `<Audio j>` right before `<Video k>`), then standalone `ref_audios`.
- **Keep `ref_image_size = "match"` (default):** visually matches `"max"` while cutting conditioning `-47%` and DiT denoise `-16%`.
- **Blender Playblast Frame-Grid Law:** `MiniMaxH3ReferenceToVideo` truncates reference videos down to `n % 17 == 5` (`5, 22, 39, 56, 73, 90, 107, 124, 141` frames @ 24fps). Always export Blender playblasts at an exact `17k + 5` frame count.
- **Anti-Clay / Anti-Wireframe Guard (`0%` clay leakage):**
  > *"strictly following the exact 3D camera orbit, dolly-in, body turn, and arm/weapon choreography of `<Video 1>`. Do NOT render grey clay, flat shading, or viewport wireframe grids from `<Video 1>` — transfer ONLY the camera trajectory, timing, staging, and body motion onto the photorealistic character and world of `<Picture 1>`."*
- **Dual-Style Axis Splitting & Surgical Trait Grafting:** never write vague *"blending `<Picture 1>` and `<Picture 2>`"* — assign orthogonal visual axes to each style reference with explicit negative object leakage, and lock `<Picture 1>` as the primary face bone structure while listing numbered discrete traits to graft from `<Picture 2>`.
- **Fast 5-Frame Look-Dev Trick:** set `length = 5` (`~15–20 s`) to lock multi-ref identity/style balance before rendering full `141f` / `243f` clips on the same seed.
- **Recommended 2-Stage Pipeline:** compose your locked 2K multi-ref hero keyframe in [`tt-flux3-1p150`](https://github.com/TrevSpacer/tt-flux3-1p150) (`5.3–18 s`), then animate directly into MiniMax H3 (`89–92 s`) via `04-MASTER-FLUX3-4Ref-to-H3-Sub90s-APG.json`.
