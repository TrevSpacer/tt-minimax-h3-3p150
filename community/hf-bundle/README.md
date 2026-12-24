---
license: other
license_name: trevspacer-no-anthropic-1.0
license_link: https://github.com/TrevSpacer/tt-minimax-h3-3p150/blob/main/LICENSE
tags:
  - tt-model-catalog
  - tenstorrent
  - blackhole
  - p150
  - ttnn
  - minimax-h3
  - text-to-video
  - image-to-video
  - video-generation
  - sparse-attention
base_model:
  - MiniMaxAI/MiniMax-H3
  - Comfy-Org/MiniMax-H3
---

# TrevSpacer/minimax-h3_p150x3

**Author:** [TrevSpacer](https://github.com/TrevSpacer) · **Source Repo:** [TrevSpacer/tt-minimax-h3-3p150](https://github.com/TrevSpacer/tt-minimax-h3-3p150) · **Release:** [`v3.2.0`](https://github.com/TrevSpacer/tt-minimax-h3-3p150/releases/tag/v3.2.0)

Multi-card **Tenstorrent Blackhole P150** runtime bundle for **MiniMax H3 20.11B Audio-Video Diffusion** (`fl2va`, `t2va`, and full multi-reference `ref2va` + 3D Blender playblasts) supporting **4× Blackhole P150 K4 Ring (`MeshShape(1, 4)`, `TP=4` Unified 11-Model Engine)** and **2×–3× Blackhole P150 (`MeshShape(1, 2)`, `TP=2`)** — built on stock `ttnn==0.81.1` + unmodified `tt-metal v0.81.1` with zero wheel rebuilds.

- **4× Blackhole P150 K4 Unified Engine (`v3.2.0`):**
  - **`47.34–48.93 s` E2E** for `1280×704 × 141f` (5.9 s @ 24fps + 32 kHz stereo audio) — **`9.31×`** faster than `440.9 s` BF16 gold, **`1.91×` (`+91.1%`)** faster than 3-card (`90.48 s`), with **zero malformation** (`bible` `ewarp=0.00744, SSIM=0.9806`; `anime` `ewarp_max=0.08722, 0 spikes`; `ref2va 141f` Blender `0 spikes, ewarp=0.00795, 0% clay`)
  - **11 Co-Resident Models on ONE `MeshDevice(1, 4)` (`11,234 MiB/card` FREE DRAM):** MiniMax H3 `TP=4` DiT (`2.60 s/eval`) + `TP=4` `TokenRefiner` + `DP=4` Video VAE (`4.62–4.72 s` concurrent with Audio VAE + `0.74 s` tmpfs MP4 mux) + `TP=4` Qwen3-VL-32B LM & 100% on-card exact FP32 27L ViT (`PCC=0.999983`) + optional co-resident `TP=4` FLUX 3 2K `ultra` (`3.90 s`, `trace_hit=True`) & 9B Qwen3.5 `PUP` (`46.1 tok/s`)
- **2× / 3× Blackhole P150 Mode (`MeshShape(1, 2)`):**
  - **Sub-90s `1280×704 × 141f`:** **`89.0–91.7 s`** (**`4.95×`** faster than `440.9 s` BF16 gold; `~63 s` unguided daily tier)
  - **Long `1280×704 × 243f`:** **`166.1 s`** (`2.77 min`) pure-sparse, or **`340.1 s`** (`1.51×` vs `515 s` BF16 gold) in default **Hybrid Dense-Early (`σ ≥ 0.80`) → Sparse-Late** cinema mode
  - **Multi-Ref + 3D Blender Playblasts (`ref2va`, `0%` clay leakage, `0` spikes):** `133.2 s` cold / `119.9 s` cached (`4` refs + `39f` Blender), `185–189 s` cold / `169.3 s` cached (max load `9` pics + `3` vids + `3` audios, `S = 66,366`)
  - **Silicon efficiency (2× P150b @ `135 W` / `1140 MHz`):** **`416 TFLOPS` sustained** (`54.0%` MFU) with **`18.4–19.0 GiB/card` FREE DRAM**
- **6 JIT-compiled Blackhole C++ `ttnn.generic_op` kernels:** Partial L1-Pinned `addcmul_rmsnorm_tilerow` (`120/168` tiles = `1,493/1,507 KiB`, `-71.4%` DRAM reads bit-identically), on-device RISC-V $O(N \log K)$ min-heap multi-ref router (`0.327 ms`), Adaptive-K Sparse `HiFi2` FlashAttention-2 (`QK_SB=2×4`), `v_split_bfp8`, `add_rmsnorm_bfp8`, and LoFi `pool_qk_256`
- **Card `TP=2` BF16 `TokenRefiner`** (`23–360 ms`, `0.99997` PCC vs FP32 CPU) + **`DP=2` Video VAE Encoder (`0.999979` PCC) & Decoder (`56.14 dB` PSNR)** + full **ComfyUI custom-node pack & templates**
- **Zero redistributed weights:** references [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) and [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) via `tt-model.yaml`. Users must review and comply with MiniMax's upstream model license when downloading or using model weights.

## Quickstart

See full installation instructions, 2-card vs 3-card setup, engineering notes, and ComfyUI workflows at [https://github.com/TrevSpacer/tt-minimax-h3-3p150](https://github.com/TrevSpacer/tt-minimax-h3-3p150).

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

# Optional Card 2: resident Qwen3-VL-32B (exact FP32 CPU ViT + all-50 LM Attn BF16 HiFi4, 0.55 s fl2va)
TT_VISIBLE_DEVICES=2 tt-minimax-h3-qwen3vl \
  --ckpt /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --tokenizer-dir /path/to/qwen25_tokenizer \
  --host 127.0.0.1 --port 8198
```
