# MiniMax H3 (2×–3× Blackhole P150) — 24fps Quality & Steering Playbook

> Silicon-verified across 90+ full renders (`73f`, `141f`, `243f`, native `1920×1088` 1080p, and up to `9` pics + `3` ref/Blender vids + `3` audios `ref2va`) on 2× Blackhole P150b (+ optional 3rd P150 Qwen3-VL), native `ttnn 0.81.1`, `FP32` RoPE, and async CPU-overlapped `DP=2` RAW VAE (`56.14 dB` vs CPU).

---

## 1. Locked 24fps Sampling Tiers (`ClownSampler_Beta` + `MiniMaxH3SigmaShift`)

Always use `MiniMaxH3SigmaShift(shift_video=12.0, shift_audio=3.0)` and `BasicScheduler(scheduler="beta57")`.

| Tier | Profile | Sampler & Steps | `eta` | Guider | `1280×704×141f` (`5.9 s`) | Speedup vs `pristine_bf16` | When to use |
|---|---|---|---|---|---:|---:|---|
| **Sub-90s Cinema Master v3 (`141f` — Default)** | `bfp8_sparse` | `multistep/res_2m`, **`10` st** | **`0.25`** | `TTMiniMaxH3AVGuider` (`apg`, `cfg_v=1.6`, **`σ≥0.98`**, **`stride=2`**) | **`1.48–1.53 min`** (`89.0–91.7 s`) | **`4.80×–4.95×`** | Default Sub-90s Cinema Master across all genres (`fl2va` & `ref2va`). Use `stride=1` for extreme 2D action. |
| **Long 10.1 s Cinema (`243f`, Hybrid Dense `σ≥0.80`)** | `bfp8_sparse` (Hybrid Dense `σ≥0.80` → Sparse) | `multistep/res_2m`, **`12` st** (`16` NFE) | **`0.25`** | `BasicGuider` | **`5.67 min`** (`340.1 s` T2V · `~375 s` anchored) | **`1.51×` vs `515 s` BF16** | **Default zero-drift `243f` (`S ≥ 56k`) tier:** `10/16` Dense `HiFi2` steps lock `74%` of linear denoising (`t_lin = 1.0 → 0.26`), then `6/16` Sparse steps refine grain/texture (`ewarp 0.01012` vs `0.01090` `pristine_bf16`, `0.00799` with vetted anchor). Use `H6_SPARSE_DENSE_SIGMA=1.01` to restore pure-sparse `166 s` drafts (`10` st APG). |
| **Heavy Multi-Ref + Blender (`ref2va`, `141f`)** | `bfp8_sparse` | `multistep/res_2m`, **`10` st** | **`0.25`** | `TTMiniMaxH3AVGuider` (`apg`, `cfg_v=1.6`, **`σ≥0.98`**, **`stride=2`**) | **`133.2 s` cold / `119.9 s` cached** (4-ref+Blender) · **`185–189 s` cold / `169.3 s` cached** (9-pic+3-vid+3-aud) | **`2.61×–2.90×` e2e** | `0` spikes, `0%` clay leakage, `18.37 GiB/card` free DRAM. |
| **Unguided Daily (10st)** | `bfp8_sparse` | `multistep/res_2m`, `10` st | **`0.25`** | `BasicGuider` | **`~63 s`** (`141f`) / **`~118 s`** (`243f` pure sparse) | **`~7.0×`** | Fastest full-motion draft (`10` evals vs `15`). |
| **Cinema Master (Extreme Fast Action)** | `bfp8_fast` (100% Dense `HiFi2` SDPA) | `multistep/res_2m`, `16` st | **`0.25`** | `TTMiniMaxH3AVGuider` (`apg`, `cfg_v=1.6`, `σ≥0.82`, **`stride=1`**) | **`5.91 min`** (`354.6 s`) | **`1.24×`** | Mandatory for extreme rapid limb/sword 2D anime action (`shTail=0.680` vs BF16 gold `0.628`). |
| **Native 1080p Cinema (`1920×1088`)** | `bfp8_fast` / `pristine_bf16` | `multistep/res_2m`, `12` st | **`0.25`** | `BasicGuider` | `~12.0 min` (`bfp8_fast`) / `14.9 min` (`pristine_bf16`) | **`1.24×`** | Fits natively on 2× P150 (`17.65 GiB/card` free on `bfp8_fast`, `2.3×` more spatial DiT tokens than 720p). |

### Proven Settings to Avoid
- **`bong_tangent` scheduler:** causes vertical block/stripe artifacts on dark scenes (`patch_seam=1.237`).
- **`shift_video = 9.0`:** breaks fast-motion sparks into blocky shimmer (`patch_seam=1.355`). Keep `12.0`.
- **`eta = 0.50`:** adds excess pixel boiling (`E_warp +15–25%`) compared to `eta = 0.25`.
- **`eta = 0.00` (pure ODE) on motion shots (even at `20` steps):** smears limbs/fast edges and raises warp `+23%` (`ewarp 0.01245` @ `470 s` vs `0.01012` @ `340 s` with `12` st `eta=0.25`); does not fix freehand moving-rope physics. Keep `eta = 0.25`.
- **`CFG >= 2.0` (standard CFG):** overcooks highlights into neon magenta streaks. Use `TTMiniMaxH3AVGuider` in `apg` mode at `cfg_video = 1.5–1.6`, `apg_norm_threshold = 0.0`, `sigma_min = 0.98` (or `BasicGuider` on `243f` for purest natural dusk color).
- **Color/shadow words in APG negative prompts (`"oversaturated, muddy shadows"`) or running APG down to `σ = 0.82`:** strips `-23%` saturation (`SATAVG 11.5 → 8.9`) and crushes shadows (`YLOW → 28.7`). Keep `CINEMA_NEGATIVE_BASE` focused strictly on structural/AI artifacts (or use `ConditioningZeroOut` / `BasicGuider`).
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
Nobody speaks. 35mm anamorphic cinema, deep focus (f/8) on motion shots (save shallow depth of field for static portraits), <locked color palette>, soft film grain.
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
- **Recommended 2-Stage Pipeline:** compose your locked 2K multi-ref hero keyframe in [`tt-flux3-1p150`](https://github.com/TrevSpacer/tt-flux3-1p150) (`3.5–18 s`), then animate directly into MiniMax H3 (`89–92 s`) via `04-MASTER-FLUX3-4Ref-to-H3-Sub90s-APG.json`.

---

## 4. Eliminating Malformations (Movement, Bokeh & Reference Selection Guide)

MiniMax H3 processes video in **`32 × 32 px × 4 frame` (`167 ms`)** space-time DiT patches (`40 × 22` patches at `1280×704`). Controlled 8-clip A/B testing (`pristine_bf16` vs `bfp8_fast` vs `bfp8_sparse` Hybrid `σ≥0.96` vs `σ≥0.80` vs `20`-step `eta=0.0` ODE vs unvetted/vetted FLUX 3 anchors) established the exact root causes of visual malformations and how to eliminate them:

| Failure Mode | Root Cause | Required Fix | Measured Impact |
|---|---|---|---|
| **Long-clip (`243f`) structural / prop drift** | Switching to Sparse attention at `σ = 0.96` (`t_lin = 0.72` — `72%` noise still remaining) lets `256`-token chunk pooling wash out thin objects during mid-sigma formation | Keep **Hybrid Dense-Early `SPARSE_DENSE_EARLY_SIGMA = 0.80`** (`10/16` Dense `HiFi2` steps locking `74%` of linear denoising `t_lin = 1.0 → 0.26`) + `adaptive_k_min = 32` (`n_k > 180`) | `ewarp` drops `0.01724 → 0.01012` (beats `515 s` `pristine_bf16` `0.01090` at `340 s`, `1.51×` faster). |
| **Busy out-of-focus background swimming/doubling** | Shallow depth-of-field bokeh over cluttered masts, wires, birds, or crowds packs multiple blurred moving edges into one `32×32×4` token | Prompt **`deep focus (f/8)`** on motion shots (save shallow DoF for static portraits), keep uncluttered backgrounds (open water/sky/wall/mist), and avoid fast camera pans during hand/prop beats | Eliminates blurred edge collisions and ghosting behind moving subjects. |
| **Anchor-induced teleporting / limb warping** | Feeding an **unvetted** starting still with impossible geometry (legs trapped in a narrow pier/boat gap, tangled dual props, occluded limbs) forces H3 to morph limbs to match the motion prompt | Generate 2–3 FLUX 3 stills (`3.5 s` each) and **visually vet `<Picture 1>`** before rendering: clear full-body/leg stance, zero impossible gaps, clean 5-finger hands, zero hull/sign text, and **1 primary physical action per clip** (chain multi-beat shots via last-frame `still_from`) | Drops `ewarp` from `0.01343` (unvetted anchor) to **`0.00799`** (`0` malformations across `243f`, `anchor_f0 SSIM 0.9838`). |
| **Active thin deformable prop movement** (coiling loose rope, swords, pouring liquid, intricate hands) | A `6–12 px` moving rope/blade is smaller than one `32×32` patch and crosses 2–4 patches per latent frame — even `515 s` `pristine_bf16` and `470 s` `20`-step `eta=0.0` ODE malform unconstrained freehand coiling | **(a)** Keep thin props resting undisturbed in wide shots, OR **(b)** frame tight close-up (`2×` closer = `4×` more DiT tokens) / native `1920×1088` (`2.3×` tokens), OR **(c)** supply a **`<Video 1>` motion reference (`17k+5` frames, `ref2va`)** — a 3-min Blender proxy or even a 6 s phone video of the real hand/prop motion — paired with vetted `<Picture 1>` look | `0%` source/clay leakage, `ewarp 0.00666` (`-27.7%` vs BF16 gold), exact frame-by-frame motion lock. |
