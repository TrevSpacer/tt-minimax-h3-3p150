---
license: apache-2.0
tags:
  - tt-model-catalog
  - tenstorrent
  - blackhole
  - p150
  - ttnn
  - minimax-h3
  - minimax-h3-image
  - text-to-video
  - image-to-video
  - text-to-image
  - video-generation
  - image-generation
  - sparse-attention
  - speculative-decoding
base_model:
  - MiniMaxAI/MiniMax-H3
  - Comfy-Org/MiniMax-H3
---

# TrevSpacer/minimax-h3_p150x3

**Author:** [TrevSpacer](https://github.com/TrevSpacer) · **Source Repo:** [TrevSpacer/tt-minimax-h3-3p150](https://github.com/TrevSpacer/tt-minimax-h3-3p150) · **Release:** [`v3.24.0`](https://github.com/TrevSpacer/tt-minimax-h3-3p150/releases/tag/v3.24.0)

Multi-card **Tenstorrent Blackhole P150** runtime bundle for **MiniMax H3 20.11B Audio-Video & Image Diffusion** (`fl2va`, `t2va`, multi-ref `ref2va` + 3D Blender playblasts, and 16-Ref 4–16 MP **`MiniMax-H3-Image`**) supporting **4× Blackhole P150 K4 Ring (`MeshShape(1, 4)`, `TP=4` Unified H3-Family or FLUX 3 Stack)** and **2×–3× Blackhole P150 (`MeshShape(1, 2)`, `TP=2`)** — built on stock `ttnn==0.81.1` + unmodified `tt-metal v0.81.1` with zero wheel rebuilds.

- **Live Control Room UI, Telemetry/ETA Fixes & Self-Healing NVMe Ops (`v3.24.0`):** Added pure-stdlib nonce-CSP Live Control Room (`h3_control_ui.py` + `tt_h3_control.js` ComfyUI status pill across `:8197/ui` [`TORCH_MAPS=0`], operator `:8188/tt_h3/ui`, and isolated `:8196/tt_h3/ui`), fixed profile/refs/9-tier ETA & `qwen_total_s` stage attribution + passive `p150a`/`p150b` cooling telemetry, and added opt-in dormant flatbuffer + CoW-safe multi-root `tt-metal-cache` pruning (`-72.21 GiB` physical NVMe reclaimed) & idle-safe `h3-stack.sh maintain` (`392/392` pytest + `9/9` Rust PASS).
- **Waves 1–8 2K Upscalers (`SeedVR2-7B` + `TT-USDU-Video`), Runtime LoRA Hot-Swap + 17 LoRA L1 Kernels & Floor 20 (`v3.23.0`):** Published standalone 4× P150 `SeedVR2-7B` Hero 2K (`73.0 s` card `73f`, zero-HDD NVMe safetensors caches, `0.4 ms` 33-carry prealloc, `PSNR=41.46 dB`) and zero-stop `TT-USDU-Video` Fast 2K (`46.0–54.2 s` `73f`, `-15.97 LUFS`, templates `11..15`); chunked 4-block runtime LoRA hot-swap (`<0.8 s`, `<3 GiB` RSS, `0 MiB` card DRAM, `0 B` NVMe, `GET/HEAD /v1/loras` `TORCH_MAPS=0`, live ComfyUI LoRA COMBO across 12 templates), `DP=4` VAE prep (`2.65 s` `F=5`), 17 LoRA C++ L1 kernels, all-model queue tracking (`tt_card_run.py`), and Floor 20 hardening (`385/385` pytest + `9/9` Rust PASS).
- **Fused L1 `pristine_hifi4`, `54 dB` Image VAE, Multi-Tenant Scheduler & Floor 18 Polish (`v3.21.0`):** Bit-exact TP=4 `HiFi4` DiT (`-47.3 ms/eval`) & 24L Image VAE (`-8.5%`) blockings, `54.02 dB` `HiFi4+BF16-act` Image VAE (`2.46–2.56 s` 4 MP / `11.34 s` 16 MP, `+4.41 dB` DiT), co-resident `pristine_hifi4` (`33.65 dB`, `62.79 s` `73f 10st`, `+11–18%` optical depth, `0 B` extra DRAM), Mode B `pristine_bf16`/`pristine_bf16_hifi4` (`2.57×`/`1.79×`, `35.31 dB`), N-tenant `h3_queue_scheduler.py` + `queue_gate.py`, unified precision telemetry, **`9/9` `--h3-family-gate` PASS**, and `/saudit` `10/10` hardening.
- **Floor 13 Latency, Live-Fix, Ergonomics & Memory Sweep (`v3.16.0`):** Qwen3-VL prefix KV retained up to `16,384` tok (`5,500 MiB/card` DRAM floor, heavy-Video eviction) + `allow_neg_trace=False` on Image PDD cuts **`16-Ref @ 4 MP` prompt-edit `qwen_s` `3.84–4.47 -> 0.134–0.137 s` (`28.6–32.5×`)** (`cond PRE=0.0 / ALL PCC=0.999997–1.000000`, `B1->B2(S=111k)->16Ref->B2` `0` OOM); `H3_VAE_WEIGHTS=skip` cuts ComfyUI RSS **`13.61 -> 4.56 GiB` (`-9.05 GiB`)**; `0` `DEPRECATION` / `0` `not writable` / `0` cancel warnings; added `TTMiniMaxH3ExtractFrame`, `TTMiniMaxH3CinemaSampler` `quality_gate_retries`, `:8199` `output_format` (`png`/`webp`/`jpeg`), **`8/8` `--h3-family-gate` PASS (`143.69 s`)**, and `/saudit` `VULN-1` fix.
- **Idle-Guarded Stack Switch & ComfyUI Auto-Switch (`v3.15.0`):** Added `GET`/`POST :8197/stack` (`h3image <-> flux3`) with active-render refusal (`409`), operator pin `scripts/h3-stack.sh lock/unlock` (`423`), anti-thrash cooldown (`429`), loopback-only `0600` owner-token self-exemption, zero-edit local `:8199` auto-switch in `TTMiniMaxH3ImageGenerate` (+ `tt_flux3_ultra`), `TTMiniMaxH3StackSwitch` node, `/saudit VULN-1..2` red-first fixes, and live 4× P150 K4 round-trip verification.
- **Floor 12 Hardening, Latency & Polish (`v3.14.0`):** Passive sysfs PCIe/AER/fan telemetry in `:8197/:8199/metrics`, `h3-stack.sh status --deep` & `hw_safety` gate; `img_ref` + `ref_aud` NVMe cache (**post-restart `16-Ref 4 MP` `16/16` hits, `ref_enc 0.0046 s` [`577×`], `max_abs=0`**), deferred PNG encode on retries, zero-copy NVMe load, persistent `h7_vae_enc_fast._prep_pool`, per-namespace byte caps & `h3-stack.sh cache [--prune-stale]`; concurrency/HTTP hardening (`_AsyncJobStore.cancel` terminal guard, `SIGTERM` drain + `O_NOFOLLOW` orphan sweep, bounded serial `h3-img-dispatcher`, strict non-bool int + `urlsplit`); lossless Rust `h3_fast_media` PNG `tEXt` provenance (`clippy -D warnings` clean), `ref_max_short_edge` on `TTMiniMaxH3ImageGenerate`, OpenAI `GET /v1/models` + `GET /capabilities`, `--warmup-extended` (`10,049 MiB/card` free, `0` `allocator.cpp:142`), live `stats` RPC, `--json` batch-scan gates, 16-template schema validator, **`8/8` `--h3-family-gate` PASS (`133.87 s`)**, and `/saudit VULN-1..3`.
- **Floor 11 Refinement (`v3.13.0`):** Per-ref `16-Ref 4 MP` BLAKE2b LRU (`17.42 s` prompt-edit / `0.0001 s` VAE enc, `18.61 s` 1-ref swap, `max_abs=0`); ComfyUI `0.50.0` parallel conditioning fix + opt-in `0o700` `dir_fd`/`O_NOFOLLOW` zero-pickle NVMe ref/ViT cache (`141f` 3-video `ref2va` post-restart pos cond **`51.14 → 5.50 s` [`9.3×`]**, `PCC=1.0`); post-ready `materialize_alt_ckpt_bundles` cuts first post-boot swap **`1.12 → 0.571 s`** (`0 s` boot cost, `4352 B` pkts verified optimal vs `8192 B`); `:8199 /v1/images/jobs*` live `ProgressBar` + mid-step cancel (`+0.0 MiB` DRAM) + overlapped Rust PNG; passive `/metrics` (`:8197`/`:8199`) + `h3-stack.sh status --deep`, 3-way contention cancel (`0.450 s`), **`7/7` `--h3-family-gate` PASS (`127.13 s`)**, `/saudit VULN-1..3`.
- **Floor 10 UX & Cold-Start Refinements (`v3.12.0`):** Live RFC 6455 WS `ProgressBar` + **`0.26 s`** safe mid-render cancel via `:8197 /jobs` (`TTMiniMaxH3GenerateRemote`); **`0.19 s`** NVMe flatbuffer HOST preload cutting full `--alt-ckpt` boot **`65.31 -> 22.23 s` (`2.94×`)**; full `9p+3v+3a` remote inputs + `n=1..4` / `batch_count=1..4` image batch (**`4 MP n=2` `3.60 s` [`1.80 s/img`]**, remote Image templates `08..11`); non-blocking `--warmup-h3-shapes` background `ProgramCache` hydration (`9.09 s`, `10.45 GiB/card` free, `0 s` boot cost); `5/5` `--h3-family-gate` PASS & `/saudit` `VULN-1..2`.
- **Floor 9 Refinement (`v3.11.0`):** `16-Ref @ 4 MP` `HiFi2` Image cut **`2.53×–2.98×`** to **`15.88 s` warm / `28.62 s` cold** (`18.86 s` ComfyUI `WF07`, `21.52 s` `2560×1600`, `36.16 s` `16-Ref 4K`, `p16 <= 1.14`, all 16 refs crisp at `3×` zoom); sub-1s in-place `fl2va <-> ref2va` PCIe DMA hot-swap (`0.55–0.63 s`, `max_abs=0.0`, `0.0 MiB` DRAM loss, `--alt-ckpt` preload); security-hardened NVMe flatbuffer cache (`h3_weight_cache.py`, `5.28×` faster `20.1 s` cold boot); optional `-16 LUFS` normalization, `audio_mode` (`inherit/apg/cfg`), clean ComfyUI `/interrupt` cancellation (`0` temp leaks), and 1-command `--h3-family-gate` (`5/5` PASS).
- **Floor 8 Audio/Video Audit, Audio Gate & ComfyUI `0.50` (`v3.10.0`):** Dense Audio Q-Chunks inside `sparse_sdpa_hifi2` (`+6.10 dB` SI-SDR, restored wide stereo, `0 B` L1/DRAM, `~0.5 s` wall) + 4-chunk `ref_audio` force-all; fixed 3D `TTMiniMaxH3AVGuider` `cfg_audio` bug and locked **`DEFAULT_CFG_AUDIO = 2.5` (APG, `0 ms` extra DiT)**; BigVGAN Audio VAE bit-exactness proved (`SNR=124.34 dB`, `PCC=1.000000000`), `256 kbps` stereo AAC (`avdiff=0.000 s`), permanent `h3_audio_gate.py` in `TTMiniMaxH3QualityGate` & `:8197`; `pristine_bf16` + `--image-ckpt` auto-`ram_swap` (`11.14 GiB/card` free DRAM, `0` OOM); modernized ComfyUI `0.50` workflows + `/saudit` hardening.
- **Floor 7 Stability & Speed (`v3.9.0`):** Row-budgeted SP CCL LRU + cross-engine eviction (`B1 -> B2 -> 16-Ref 4K -> B2` `0` OOM / `0` `allocator.cpp:142`), **`1.032 s`** warm native `2048×1120` Image (`txt_refined` LRU), live `:8197` auto-quality-gate (`>=39f`, 3-seed retry) + native `<Picture 1>` prompt schema formatting, ComfyUI `TTMiniMaxH3QualityGate`, permanent 6-scene `h3_golden_compare.py`, and `/saudit` hardening.
- **4× Blackhole P150 K4 Unified Engine (`v3.10.0` Floor 6, `150 W` stock TDP, `0` `allocator.cpp:142` warnings):**
  - **NEW Co-Resident `MiniMax-H3-Image` (`:8199` + ComfyUI `TTMiniMaxH3ImageGenerate` + Templates `05..08`, Mode A All-Resident `10,119.5 MiB/card` free idle / `5,610–6,238 MiB/card` flat under simultaneous `16-Ref 4K + 243f + ref2va B2`, `<= 72.3 °C`, `0 UE`; opt-in `--dit-ram-swap` Mode B frees `+4,880.9 MiB/card`, `0.499 s` DMA reload):** **`1.191 s`** (`2.3 MP`), **`1.815 s`** (`4 MP`), **`7.656 s`** (`16 MP 4096×4096`), **`9.363 s`** (`1-Ref 4K`), **`19.944 s`** (`16-Ref 2K` warm), **`28.185 s`** (`16-Ref 4K` warm)
  - **Pristine 15-Eval `MiniMax-H3-Video` (NO MagCache, NO Turbo LoRAs):** **`42.93 s` hot (`43.41 s` E2E, `10.27×` vs `440.9 s` BF16 gold, `2.11×` vs 3-card, `0` spikes)** `fl2va 141f`, **`161.37 s`** `fl2va 243f`, **`ref2va` B1 `60.26 s` hot / `106.60 s` cold (`-20.64 s` vs `v3.5.0`, `0%` clay)**, **B2 `9p+3v+3a` `95.65 s` hot / `136.92 s` cold (`-20.72 s` hot / `-28.05 s` cold vs `v3.5.0`, `0%` clay)**, `4.31 s` AV decode + `0.37 s` overlapped `stream-remux-av`
  - **Selectable FLUX 3 + 9B EAGLE-2 MTP `PUP` Stack (`scripts/h3-stack.sh`):** FLUX 3 2K `ultra` `2.123 s` hot (`0.146 s` FastGN VAE), 9B PUP `4.06 ms/tok` (`0.807 s` T2I), shared `TP=4` Qwen3-VL-32B (`0.111 s` warm Pos, `34.2 ms` Neg, `float64 PCC=0.9998523`)
- **2× / 3× Blackhole P150 Mode (`MeshShape(1, 2)`):**
  - **Sub-90s `1280×704 × 141f`:** **`89.0–91.7 s`** (**`4.95×`** faster than `440.9 s` BF16 gold) · **`243f`:** **`166.1 s`** pure-sparse / **`340.1 s`** Hybrid Dense-Early
  - **Multi-Ref + 3D Blender Playblasts (`ref2va`):** `133.2 s` cold / `119.9 s` cached (`4` refs + `39f` Blender), `185–189 s` cold / `169.3 s` cached (max load `9p+3v+3a`)
- **Zero redistributed weights:** references [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) and [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) via `tt-model.yaml`.

## Quickstart

See full installation instructions, 2-card vs 3-card vs 4-card setup, engineering notes, and ComfyUI workflows (`01..08`) at [https://github.com/TrevSpacer/tt-minimax-h3-3p150](https://github.com/TrevSpacer/tt-minimax-h3-3p150).

```bash
git clone https://github.com/TrevSpacer/tt-minimax-h3-3p150.git
cd tt-minimax-h3-3p150
export TT_METAL_HOME=/path/to/tt-metal   # v0.81.1 (d80d9482)
pip install -e .

# Cards 0+1: 50-block TP=2 DiT + TokenRefiner + DP=2 Video VAE
TT_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8 tt-minimax-h3-server \
  --ckpt /path/to/minimax_h3_fl2va_pruned_bf16.safetensors \
  --vae-ckpt /path/to/minimax_h3_video_vae_fp16.safetensors \
  --profile bfp8_sparse
```
