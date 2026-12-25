---
license: apache-2.0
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
  - speculative-decoding
base_model:
  - MiniMaxAI/MiniMax-H3
  - Comfy-Org/MiniMax-H3
---

# TrevSpacer/minimax-h3_p150x3

**Author:** [TrevSpacer](https://github.com/TrevSpacer) · **Source Repo:** [TrevSpacer/tt-minimax-h3-3p150](https://github.com/TrevSpacer/tt-minimax-h3-3p150) · **Release:** [`v3.5.0`](https://github.com/TrevSpacer/tt-minimax-h3-3p150/releases/tag/v3.5.0)

Multi-card **Tenstorrent Blackhole P150** runtime bundle for **MiniMax H3 20.11B Audio-Video Diffusion** (`fl2va`, `t2va`, and full multi-reference `ref2va` + 3D Blender playblasts) supporting **4× Blackhole P150 K4 Ring (`MeshShape(1, 4)`, `TP=4` Unified 11+-Model Engine)** and **2×–3× Blackhole P150 (`MeshShape(1, 2)`, `TP=2`)** — built on stock `ttnn==0.81.1` + unmodified `tt-metal v0.81.1` with zero wheel rebuilds.

- **4× Blackhole P150 K4 Unified Engine (`v3.5.0` Floor 5, `150 W` stock TDP, `0` `allocator.cpp:142` warnings):**
  - **MiniMax H3 `1280×704 × 141f`:** **`44.25 s` `bible` / `44.55 s` `anime` (`0` spikes)** (`9.96×` vs `440.9 s` BF16 gold, `2.04×` vs 3-card; unconditional `H3_SPARSE_ODD_LOFI=1` kills odd-tile cliff), **`ref2va` B1 `80.90 s` hot / `119.33 s` cold (`-39.2 s` cold)**, **B2 `9p+3v+3a` `116.37 s` hot / `164.97 s` cold (`-30.9 s` cold, `0%` clay, `2` spikes)**, plus optional **Rust `PyO3` `h3_fast_media`** (`31 ms` tile stitch, `366 ms` `141f` YUV420P, `12.3 ms` 2K PNG)
  - **11+ Co-Resident Models on ONE `MeshDevice(1, 4)` (`11,062.3 MiB/card` FREE DRAM, `<= 80.3 °C`, `0 UE`):** Optional co-resident `TP=4` **FLUX 3 2K `ultra` `2.123 s` hot (`2.203 s` HTTP)** (`0.146 s` 110-core FP32 `FastGN` VAE, unified `super_tid`, `2.49 s` 1-ref, `5.75 s` dense / `4.68 s` opt-in sparse 10-ref I2I), **`TP=4` 9B Qwen3.5 `PUP` + Native 1L EAGLE-2 MTP Depth-3 Tree** (`4.06 ms/tok` med, `acc=3.28`, **`0.807 s` T2I / `0.950 s` 1-ref / `1.247 s` 10-ref**, exact WY FP32 GDN tree rollback), and **100% on-card `TP=4` Qwen3-VL-32B** (**`0.111 s` warm Pos [`24.2×`]**, **`34.2 ms` Neg LM**, **`3.295 s` `9p3v` LM [`4.27×`]**, **`90.8 ms` `9p3v` Neg**, `float64 PCC=0.9998523`, `0` `L43` flips)
- **2× / 3× Blackhole P150 Mode (`MeshShape(1, 2)`):**
  - **Sub-90s `1280×704 × 141f`:** **`89.0–91.7 s`** (**`4.95×`** faster than `440.9 s` BF16 gold; `~63 s` unguided daily tier)
  - **Long `1280×704 × 243f`:** **`166.1 s`** (`2.77 min`) pure-sparse, or **`340.1 s`** (`1.51×` vs `515 s` BF16 gold) in default **Hybrid Dense-Early (`σ ≥ 0.80`) → Sparse-Late** cinema mode
  - **Multi-Ref + 3D Blender Playblasts (`ref2va`, `0%` clay leakage, `0` spikes):** `133.2 s` cold / `119.9 s` cached (`4` refs + `39f` Blender), `185–189 s` cold / `169.3 s` cached (max load `9` pics + `3` vids + `3` audios, `S = 66,366`)
  - **Silicon efficiency (2× P150b @ `135 W` / `1140 MHz`):** **`416 TFLOPS` sustained** (`54.0%` MFU) with **`18.4–19.0 GiB/card` FREE DRAM**
- **Custom Blackhole C++ `ttnn.generic_op` kernels + optional Rust `h3_fast_media` crate** + **ComfyUI custom-node pack & templates**
- **Zero redistributed weights:** references [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) and [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) via `tt-model.yaml`. Users must review and comply with MiniMax's upstream model license when downloading or using model weights.

## Quickstart

See full installation instructions, 2-card vs 3-card vs 4-card setup, engineering notes, and ComfyUI workflows at [https://github.com/TrevSpacer/tt-minimax-h3-3p150](https://github.com/TrevSpacer/tt-minimax-h3-3p150).

```bash
git clone https://github.com/TrevSpacer/tt-minimax-h3-3p150.git
cd tt-minimax-h3-3p150
export TT_METAL_HOME=/path/to/tt-metal   # v0.81.1 (d80d9482)
pip install -e .

# Cards 0+1: 50-block TP=2 DiT + TokenRefiner + DP=2 Video VAE
TT_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8 tt-minimax-h3-server   --ckpt /path/to/minimax_h3_fl2va_pruned_bf16.safetensors   --vae-ckpt /path/to/minimax_h3_video_vae_fp16.safetensors   --profile bfp8_sparse

# Optional Card 2: resident Qwen3-VL-32B (exact FP32 CPU ViT + all-50 LM Attn BF16 HiFi4, 0.55 s fl2va)
TT_VISIBLE_DEVICES=2 tt-minimax-h3-qwen3vl   --ckpt /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors   --tokenizer-dir /path/to/qwen25_tokenizer   --host 127.0.0.1 --port 8198
```
