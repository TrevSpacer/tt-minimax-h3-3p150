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

**Author:** [TrevSpacer](https://github.com/TrevSpacer) · **Source Repo:** [TrevSpacer/tt-minimax-h3-3p150](https://github.com/TrevSpacer/tt-minimax-h3-3p150) · **Release:** [`v3.1.0`](https://github.com/TrevSpacer/tt-minimax-h3-3p150/releases/tag/v3.1.0)

Multi-card **Tenstorrent Blackhole P150** runtime bundle for **MiniMax H3 20.11B Audio-Video Diffusion** (`fl2va`, `t2va`, and full multi-reference `ref2va` + 3D Blender playblasts) running natively on **2× Blackhole P150 (`MeshShape(1, 2)`, QSFP-DD `TP=2`)** plus an **optional 3rd Blackhole P150** for resident **Qwen3-VL-32B** (`~2.2 GiB` host RAM for exact FP32 CPU ViT + all-50 LM Attention `BF16` `HiFi4`, `58.3 s` boot, `0.55 s` `fl2va` conditioning) — built on stock `ttnn==0.81.1` + unmodified `tt-metal v0.81.1` with zero wheel rebuilds.

- **Sub-90s `1280×704 × 141f` (5.9 s @ 24fps + 32 kHz stereo audio):** **`89.0–91.7 s`** (**`4.95×`** faster than `440.9 s` BF16 gold; `~63 s` unguided daily tier)
- **Long `1280×704 × 243f` (10.1 s @ 24fps + stereo audio):** **`166.1 s`** (`2.77 min`) pure-sparse, or **`340.1 s`** (`1.51×` vs `515 s` BF16 gold) in default **Hybrid Dense-Early (`σ ≥ 0.80`) → Sparse-Late** cinema mode
- **Multi-Ref + 3D Blender Playblasts (`ref2va`, `0%` clay leakage, `0` spikes):**
  - 4 refs + `39f` Blender playblast + audio: **`133.2 s` cold / `119.9 s` cached** (`2.61×–2.90×` vs `348.2 s` BF16 gold)
  - Max load (`9` pics + `3` vids + `3` audios, `S = 66,366`): **`185–189 s` cold / `169.3 s` cached**
- **Silicon efficiency (2× P150b @ `135 W` cap / `1140 MHz`):** **`416 TFLOPS` sustained** (**`54.0%`** precision-weighted MFU; `74.5%` FPU peak on `FC1+SwiGLU`, `72.2%` on Dense SDPA) with **`18.4–19.0 GiB/card` FREE DRAM**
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
