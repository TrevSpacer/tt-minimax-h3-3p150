# Engineering Notes — MiniMax H3 20.11B on 2× Tenstorrent Blackhole P150

> Silicon engineering record, roofline measurements, custom Blackhole C++ `generic_op` kernels, and verified dead ends measured on **2× Blackhole P150b (`MeshShape(1, 2)`, `11×10 = 110` active Tensix cores/card = `220` cores total, `1,024 GB/s` aggregate GDDR6, `fw 19.15.0.0`, `135 W` TDP cap → `1140 MHz` sustained `AICLK`, `ttnn 0.81.1`, `KMD 2.13.1`, AMD EPYC 7R13)** + optional Card 2 `p150a` for resident Qwen3-VL-32B.

---

## 1. Silicon Roofline & Per-Op Breakdown (`141f`, `S = 39,488`)

At `1140 MHz` sustained (`135 W` TDP cap), 2× P150b (`220` Tensix cores) provide a theoretical 100%-FPU peak of **`1,027.3 TFLOPS` (`LoFi`, `4096` FLOPs/cyc/core)** and **`513.6 TFLOPS` (`HiFi2`, `2048` FLOPs/cyc/core)**.

| 50-Block Stage (`S = 39,488`) | Time / Eval | Share | Sustained TFLOPS | % of `1140 MHz` FPU Peak |
|---|---:|---:|---:|---:|
| **Matmuls** (`46` LoFi + `4` HiFi2) | `2,237 ms` | `44.6%` | `650–766 TFLOPS` | **`63.3%–74.5%`** (`FC1` `74.5%`) |
| **Sparse SDPA** (`46` blks HiFi2) | `1,403 ms` | `28.0%` | `277 TFLOPS` | **`54.0%`** |
| **Dense SDPA** (`4` bookend blks) | `482 ms` | `9.6%` | `371 TFLOPS` | **`72.2%`** |
| **CCL 8-link AG+RS** (`200` ops) | `278 ms` | `5.5%` | — | `FABRIC_1D` Line, BFP8 packets |
| **QK-norm + RoPE + `v_split`** | `238 ms` | `4.7%` | — | Fused head-split + BFP8 pack |
| **Fused `AddCMul+RMSNorm` (`99` ops)** | `221 ms` | `4.4%` | — | Partial L1-Pinned `db[0..120)` |
| **Sparse Router (`46` blks)** | `65 ms` | `1.3%` | — | LoFi `pool_qk_256` + min-heap `0.327 ms` |
| **AdaLN mod staging / misc** | `89 ms` | `1.8%` | — | On-card modulation staging |
| **Total (`bfp8_sparse` v3)** | **`~5.01 s`** | **`100%`** | **`416 TFLOPS`** | **`54.0%` precision-weighted MFU** |

- **Async command queue:** Python enqueue time is `0.356 s` against `4.804 s` silicon execution — 100% hidden behind `ttnn`'s async C++ queue (Metalium Trace yields `~0%` speedup on long-kernel DiT evals).

---

## 2. Custom Blackhole C++ `generic_op` Kernels (`tt_minimax_h3/h3_bh_kernels.py`)

All kernels JIT-compile directly from Python via `ttnn.generic_op` with zero `tt-metal` wheel rebuilds:

1. **Partial L1-Pinning (`addcmul_rmsnorm_tilerow`):**
   - Under `l1_small_size = 65536`, Blackhole exposes a `1,506,816 B` L1 SRAM ceiling per core.
   - A full `HID = 5376` (`168` tiles) residual stream exceeds L1 if buffered alongside `dg`/`dw`/`db`. Pinning `db[0..120)` in `cb_b` (`FUSED_PIN_DB_TILES = 120`, `IO = 8` → `1,493,120 B`) and streaming only `[120..168)` through an idle CB eliminates **`71.4%` of `db` DRAM reads** (`-14.6 to -24.6 GB/eval`) bit-identically (`dx = 0, dh = 0`).
   - **TDP feedback effect:** Under a `135 W` board cap, cutting GDDR6 traffic directly reduces board watts and recovers `AICLK` headroom for adjacent compute ops.
2. **Adaptive-K Sparse `HiFi2` FlashAttention-2 + Hybrid Dense-Early (`sparse_sdpa_hifi2`, `should_use_dense_early`):**
   - Wraps `sdpa_standard_v2` (`HiFi2`) with zero-copy odd-`S` `S_pad`, per-(head, q-chunk) `windowed_narrowing` (`SPARSE_ADAPTIVE_DELTA_LOGIT = 2.0`, `SPARSE_ADAPTIVE_K_MIN_FL2VA = 20`, `SPARSE_ADAPTIVE_K_MIN_MED = 32` for `n_k > 180` including `243f`), and Long-Seq Inner Bookends (`S >= 48,000`: blocks `1` & `48` run non-adaptive sparse `K = 88` while blocks `0` & `49` stay 100% dense).
   - **Hybrid Dense-Early → Sparse-Late (`SPARSE_DENSE_EARLY_MIN_S = 56000`, `SPARSE_DENSE_EARLY_SIGMA = 0.80`):** On `243f` and max-load `ref2va` (`S >= 56,000`), automatically executes 100% Dense `HiFi2` SDPA using already-resident weights (`0` extra DRAM) for `sigma_v >= 0.80` (`10/16` NFE on `beta57` shift `12.0`, covering `74%` of linear flow-matching denoising `t_lin = 1.0 → 0.26`), then switches to Sparse `HiFi2` for late grain/texture steps (`sigma_v < 0.80`). Matches/beats `515 s` `pristine_bf16` on `243f` (`340.1 s`, `1.51×` faster, `ewarp 0.01012` vs `0.01090`; `0.00799` with vetted anchor), matches 100% Dense `bfp8_fast` (`SSIM 0.9244`, `PSNR 32.34 dB`, `-55 s/clip`) and `pristine_bf16` (`1.40–1.42×` faster, `+8.61 GiB/card` free, equal edge/Laplacian detail) on `T1`/`T2`, and holds 1:1 parity at **real-time `24 fps` combat velocity (`T3A` 4-clash `9–10f` strikes `320.1 s` vs `425.1 s` `pristine_bf16`: `0` spikes, `lap 0.0685 vs 0.0676`, `shTail 0.793 vs 0.779`; `T3B` 2× Earth-gravity leaps + `10f` anime slashes `295.3 s`, `flow_p95 19.38 px/f`, `0` spikes, `0%` CG)** while leaving `141f` `fl2va` (`S < 56k`, `89–92 s`) untouched. Configurable via `H6_SPARSE_DENSE_SIGMA` (`1.01` disables) and `H6_SPARSE_DENSE_MIN_S`.
   - **Daemon Restart `ctx_lru` Invariant (`comfyui/h6_nodes.py`, `tt_minimax_h3/h6_server_fast.py`):** `_Card.connect()` (`O(1)` `os.stat()`) runs unconditionally at the top of `fwd()` and before consulting `_Card.ctx_lru` in `_fast_both_fwd()`, and `patch()` tracks `_Card.ident` in `seen`, so a profile switch / daemon restart never skips sending `rope_freqs` on identical geometry (`S = 57,330`). `h6_server_fast.py` guards `eng.set_context()` against `ValueError` and isolates malformed/unexpected client errors so bad clients return `{ok: False, error}` instead of crashing the resident daemon.
   - **Critical silicon invariant:** `SPARSE_QK_SB_H = 2, SPARSE_QK_SB_W = 4` is mandatory when `fp32_dest_acc_en = False`. Using `1×8` silently accumulates `3.15M` prefix-sink drift across 50 blocks and creates visible green phantoms in 2D anime; `2×4` restores bit-exact `0.0000` parity (`ALL/VID PCC = 1.0000000`).
   - **`ProgramCache` safety:** Pad variable per-core RLE runtime args to `RLE_MIN_PAD_RUNS = 16` to prevent `TT_FATAL: Index N is larger than runtime args size N`, and hash all compile/subblock/padding parameters with 64-bit BLAKE2b `_stable_prog_hash(key)` (Python's salted `hash()` collides at 32-bit truncation across `K_active`).
3. **On-Device RISC-V Multi-Ref Router (`topk_route_multiref_u32`):**
   - Replaces $O(N \cdot K)$ insertion scans with an **$O(N \log K)$ binary min-heap** + 110-core strided writer (`0.85 ms → 0.327 ms`), supporting `SPARSE_MAX_CHUNKS = 1024`, 24 semantic segments, Hero `<Picture 1>` 4:1 slot priority + `TEXT_HEAD_FORCE_HERO = 3`, time-aligned `<Video 1..3>` lookup + semantic Top-1, lossless audio chunks, and 3D video temporal neighbors (`±1, ±3, ±4`).
4. **Card `TP=2` BF16 `TokenRefiner` (`h6_stack_fast.py`):**
   - Zen 3 CPUs lack `AVX512_BF16`, making PyTorch `bf16` attention `38–104×` slower than `fp32` (`47–610 s`), and even `fp32` `TokenRefiner` took `2.3–25 s` on CPU.
   - Offloading `condition_proj + 2 RefinerBlocks + final_norm` onto Cards 0+1 as `TP=2 BF16 HiFi4 + fp32_dest_acc_en=True` (`~788 MiB/card`) with fixed power-of-2 bucketed `cu_window_seqlens` `(1024..16384)` delivers **`PCC = 0.99997`** in **`22.8–50.7 ms`** (`fl2va`) / **`359.6 ms`** (`seq = 10,306`) with **`0 ms` per-prompt JIT compile**, backed by a 16-entry BLAKE2b LRU.
5. **`DP=2` Video VAE & Host Co-Design (`h7_vae_fast.py`, `h7_vae_enc_fast.py`, `comfyui/h3_3card_nodes.py`):**
   - Decoder: packed `vae_batch_z` `B=14` BFP8 `Conv3d` + `add_rmsnorm_bfp8` L1 fusion + FP64-folded `post_quant_conv` → **`10.1–11.2 s` (`141f`) / `20.7 s` (`243f`)**, **`56.14 dB`** PSNR vs CPU.
   - Encoder: `DP=2` `Conv3d` with overlapped wave staging + `IMAGE_BATCH_FRAMES = 4` → **`28×1f = 0.33 s`**, **`232×1f = 2.34 s` (`10.1 ms/tile`)**, **`12×17f = 2.45 s`**, **`PCC 0.999979`**.
   - EPYC OpenMP partitioning (`h6_server=8`, `Video stitch=6`, `Audio PAR-3RES=3×4=12` → `26 <= 47` physical cores) eliminates `+2.5 to +6.7 s` CPU decode thrashing; ref-counted `_CpuThreadCap` and `torch.inference_mode` propagation prevent PyTorch worker-thread races.
6. **Card 2 `Qwen3-VL-32B` Parity Architecture (`h3_qwen3vl_card2.py`):**
   - Full Stock-PyTorch-BF16 ("NVIDIA") parity audit proved Cards 0+1 (`DP=2` VAE Enc `0.9995–0.9997`, `DP=2` VAE Dec `56.14 dB`, 50-block `TP=2` DiT `0.9977–0.9992`) match stock BF16, while on-card Qwen3-VL ViT amplified `ttnn.layer_norm` FP32 `rsqrt` (`0.15%`) + `erf`/`tanh` GELU + pairwise BF16 `pos_embed` across high-gain blocks (`blk 09 max_abs=493`, `blk 26 max_abs=11,064`) into `relL2 = 3.83%`, triggering a false `12,408`-diff `L43` vision sink flip on single `832×448` video chunks (`PCC 0.889`) and `20–22%` drift on multi-chunk `ref2va` video spans.
   - Moving the 27-layer ViT to exact PyTorch FP32 on host CPU (`_CpuQwen3VLVision`, `DEFAULT_VIT_DEVICE = "cpu"`, `PCC = 0.999999`, `64`-entry BLAKE2b host LRU) frees `~2.46 GiB` Card 2 DRAM (and cuts boot `102.2 s → 58.3 s`), funding **all-50-layer LM Attention `BF16` (`w_qkv`, `w_o`) + `HiFi4` LM/SDPA + MLP `BF16` `(6, 43)`** (`_validate_card2_config` blocks invalid `vit_device="card" + attn_bf16=True` OOM combos). Result: `37×` single-video-chunk error cut (`PCC 0.8893 → 0.99996`, `relL2 47.3% → 1.29%`, `0` sink flips), `ref2va` video spans `0.9756–0.9901 → 0.9966–0.9990`, text `0.99998`, **`2,973.7 MiB` free idle**, and **`2,059.1 MiB` peak free at `seq = 10,306` (`4.63 s` LM stress pass)**.

---

## 3. Verified Dead Ends (Do Not Retest on Blackhole P150 `ttnn 0.81.1`)

| Rejected Optimization | Measured Result on Blackhole P150 |
|---|---|
| `SPARSE_QK_SB_H=1, W=8` (`fp32_dest_acc_en=False`) | Accumulates `3.15M` prefix-sink drift over 50 blocks → green anime phantom |
| Widening `FC2` LoFi blocking to `(12, 16, 12)` | Overflows `1,507 KiB` L1 ceiling (`1,555 KiB`); changing `K_block_size` adds `~1.4%/layer` LoFi drift |
| Fused `qk_rmsnorm_rope_bfp8` kernel | `3.386 ms` vs `2.828 ms` built-in ops (slower) |
| `Sq=512, Sk=512` sparse attention | Saves only ~2 s while cutting anime tail sharpness `-17.5%` |
| `SPARSE_DEFAULT_BOOKENDS=1` (sparse blks `0,1,48,49`) | Drops anime tail sharpness `0.69 → 0.55` |
| `BFP4_B` DiT weights | `0–2.9%` speedup with `3–6×` higher numerical error |
| Metalium Trace on 50-block DiT | `enqueue_py = 0.356 s` vs `4.804 s` silicon → `~0%` gain |
| `reduce_scatter_minimal_direct` / `high_bw_all_gather` / Galaxy `dim=3` strided MM-RS on 2-card Line | `TT_FATAL: supports Ring topology only` / requires 2D mesh / targets `dim=3` Galaxy `TP=4/8` |
| Stock ComfyUI `res_multistep` on MiniMax H3 | EDM additive VE-SDE corrupts flow-matching colors and causes temporal spikes (use `RES4LYF` `ClownSampler_Beta` `multistep/res_2m`, `eta=0.25`) |
| Hybrid Dense-Early cutoff `σ = 0.96` on `243f` | Switches to sparse at `t_lin = 0.72` (`72%` noise left) — thin moving cords/props still malform during steps 7–10; lowering threshold to `σ = 0.80` (`t_lin = 0.26`) restores `pristine_bf16` parity |
| Pure ODE `eta = 0.0` at `20` steps on moving props (`243f`) | `+130 s` slower (`470 s` vs `340 s`), raises warp `+23%` (`0.01245` vs `0.01012`), smears limbs, and does not solve freehand deformable-rope physics (use `<Video 1>` `ref2va` motion ref instead) |
| `2 MiB` static `vm.nr_hugepages` on `1G` `/dev/hugepages` hosts | Ignored by UMD (`2048/2048` idle); size `/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages` to `>= N_cards` instead |
| Fixing Qwen3-VL ViT on-card (`fp32` SDPA + `tanh` GELU) | `ttnn.layer_norm` FP32 `rsqrt` (`0.15%`) alone still compounds across ViT blocks 9 & 26 to `relL2 = 3.16%` (`patch 204 cos = 0.837`); exact host-CPU FP32 ViT hits `PCC = 0.999999` and frees `2.46 GiB` Card 2 DRAM |
| Promoting 11 whole Qwen3-VL LM layers (`0..4,6,43,45,47..49`) or 4 BF16 MLPs `(1,2,6,43)` instead of all-50 Attention `BF16` | Worse worst-token cosine (`0.70–0.79` vs `0.81–0.85` on `ref2va` video spans; `0.70–0.71` vs `0.89` on Probe F) and leaves only `1,356 MiB` peak free at `seq = 10,306` vs `2,059 MiB` |

---

## 4. Floor 3–4 Unified 4× Blackhole P150 K4 Silicon Laws (`v1.2.0` / `v3.4.0`, 2026-12-24)

1. **9B Qwen3.5 `PUP` — On-Card `FP32/HiFi4` `chunk_gated_delta_rule` + All-81 8-Bank Sharded Decode (`7.68 ms/tok` = `130 tok/s`, `19–108×` Prefill):**
   - `ttnn.transformer.chunk_gated_delta_rule` (`FORWARD_SUBSTITUTION`, `chunk_size=32`, `FP32/HiFi4`) moves 100% of GDN prefill on-card (eliminating 24 CPU syncs and `1.92 GiB` D2H/H2D on 10-ref): prefill drops `1.77 / 3.01 / 20.90 s → 0.093 / 0.099 / 0.193 s`.
   - By contrast, `ttnn.transformer.fused_recurrent_gated_delta_rule` (`T=1`) is slower than our custom 64B-aligned `pup_gdn_step_tp4` paired with 8-bank `DRAM_WIDTH_SHARDED` on all remaining decode matmuls (`bfp4_mlp_range=(1, 32)`), fused L1 kernels (`pup_attn_prep_l1`, `pup_attn_gate_sh8`, `pup_swiglu_sh8`, `pup_add_rmsnorm_sh8`), and paired decode tracing.
2. **FLUX 3 `2048×1120` `ultra` — Zero-Byte Hardware-Masked SDPA & `k_chunk % 128 == 0` Law (`2.15 s` T2I / `2.50 s` 1-Ref / `5.65 s` 10-Ref):**
   - On Blackhole `LoFi` SDPA (`subblock_w=4`), every `k_chunk` MUST be a multiple of `128` (`256×896`, `320×640`, `384×640`).
   - Reordering I2I tokens to `[img, txt, ref, pad]` (`S_pad` 256-aligned) with `0 B` hardware masking (`dense_sdpa_masked`), CPU-hoisted exact FP32 `temb` (evicting `377 MiB/card` weights), traced `txt_prep`, `HGRP=6` `qkv_nrs_halfsplit_bfp8`, and `w_parallel=4` sharded mid-attn VAE (`0.198–0.207 s`) yields `1.70×` faster 1-ref and `1.68×` faster 10-ref MAX-LOAD I2I.
3. **Qwen3-VL-32B — NaN-Free Exact FP32 On-Card ViT (ZERO `reduce_tile`) & Traced Small-`M` Neg LM (`0.214 s` ViT, `37.5 ms` Neg, `0.194 s` `9p+3v` Neg):**
   - Mixing FPU `reduce_tile` + `UnpackToDestFp32` + `sfpu_sub_bcast_col` corrupts DST with NaNs. Pure-SFPU + BRISC sign-magnitude `int32` max + 5-step `u32` butterfly shifts over BF16-split `(hi, lo)` pairs (`vit_exact_ln_fp32_v2`, `vit_qkv_rope_split_fp32`, `vit_flash_attn_fp32_split`) run 27L exact FP32 ViT in `0.214–0.242 s` (`2.3–2.6×`, `0` NaNs).
   - `MatmulMultiCoreReuseMultiCast1DProgramConfig` (`out_subblock_h * out_subblock_w <= 4` under `fp32_dest_acc_en=True`) + single-pass L1 `qwen_swiglu_tilepairs` (`PCC=1.0000000`) + `8×2` L1 `WIDTH_SHARDED` RMSNorm + DeepStack-aware `_neg_trace_cache` (`ds_in[0..2]` + persistent same-`kv_cap` KV pool, `PREFIX_KV_MAX_LEN=16384`) cuts Neg LM to `37.5–40.8 ms` (`9p+3v` `14,329`-tok Neg `2.49 → 0.194 s`, `12.8×`). Keep all-50 BF16 LM Attn at `HiFi4` and BFP8 MLPs at `HiFi2` (`0` `L43` sink flips).
4. **MiniMax H3 `ref2va` MAX-LOAD (`120.33 s` hot `2.27×`, `ewarp=0.00905`) & Additional Verified 4-Card K4 Dead Ends:**
   - Gate `should_use_dense_early` on target video tokens (`v_end - v_start >= 50,000`), not total `S`, so `141f` `ref2va` B1/B2 stay 100% sparse (`-153 s` on B2 with 2× lower `ewarp` and `0%` clay).
   - Verified dead ends on 4× P150 6-cable K4 (`num_links=2`, `ttnn 0.81.1`): `dim=3` `all_gather_minimal_matmul_async` + `minimal_matmul_strided_reduce_scatter_async` on H3/FLUX3, `SP=4 ring_joint_scaled_dot_product_attention`, `SubDevice 90/20`, `SP (RS+AG)` on LM `M=1024`, tracing 27L ViT or 50-block DiT, and `H6_SPARSE_INNER_ADAPTIVE_BK=1` (morphs anime faces).
