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

---

## 5. Floor 5 Unified 4× Blackhole P150 K4 Silicon, EAGLE-2 MTP, FastGN & Rust `h3_fast_media` Laws (`v1.3.0` / `v3.5.0`, 2026-12-24)

Measured at stock `150 W` TDP (`bh-mod res chip_limits.tdp_limit` + `80%` active fan, peak `80.3 °C <= 82 °C`, `0 UE`, **`11,062.3 MiB/card` FREE DRAM**, **`0` `allocator.cpp:142` warnings** across boot, FLUX 3, Qwen3-VL, and MiniMax H3):

1. **9B Qwen3.5 `PUP` — Native 1L EAGLE-2 MTP Depth-3 Tree (`4.06 ms/tok` med, `0.807 / 0.950 / 1.247 s`, `1.22×–1.73×`):**
   - Exact WY-form FP32 GDN tree verification (`pup_gdn_verify_tree_tp4`) + winning-path KV commit (`pup_kv_commit_path`) + fused top-12 MTP draft (`(8, 10, 12)` 31-node tree, `acc=2.95–3.28` tok/iter) + bit-exact 4-part `lm_head` (`ibw=4`) + fused 16B-aligned multi-row `pup_argmax_pair_l1` & `pup_select_tp_winner`.
   - **Critical trace law:** Never replace bare `ttnn.all_gather` inside captured PUP traces with `all_gather_async` lacking a `persistent_output_tensor` — semaphore/buffer reuse silently corrupts decoded tokens.
2. **Qwen3-VL-32B — Zero-Copy `/dev/shm` + Prefix-Delta, Zero-Init Coarse KV Buckets & Shape-Invariant ViT/LM (`0.111 s` warm Pos `24.2×`, `3.295 s` `9p3v` LM `4.27×`, `90.8 ms` `9p3v` Neg `2.13×`):**
   - **Critical padded-KV zero-init law:** When `bucket_prefix_kv_cap` allocates reusable prefix KV buffers with `kv_cap > run_pad`, `k_buf`/`v_buf` **MUST** use `ttnn.zeros` — `ttnn.empty` leaves uninitialized DRAM bit-patterns in `[run_pad..kv_cap)` that overpower `SDPA_MASK_NEG_INF = -1e4` and explode suffix tokens (`4567..11458`). Fixing to `ttnn.zeros` restores exact **`float64 PCC = 0.9998523` on BOTH `POS` and `NEG`** (`0` `L43` sink flips `[56,41,89,0,169]`, `0` NaNs).
   - Removing dynamic shape dims from ViT/LM `prog_hash`, widening long-seq causal SDPA (`k_chunk=512` + `mm_cfg_long`), skipping full-sequence DeepStack/embed allocation on prefix hit, serving `/dev/shm` raw BF16 + prefix-delta (`O_NOFOLLOW` + `fstat` hardened), and calling `release_traces(drop_large_kv=False)` before untraced LM paths yields `0` `allocator.cpp:142` warnings.
3. **MiniMax H3 `fl2va` (`44.25 / 44.55 s`) & `ref2va` (`80.90 / 116.37 s` hot, `-31 to -39 s` cold):**
   - Unconditional `H3_SPARSE_ODD_LOFI=1` (`2.02×` faster odd-`valid_skt_eff` SDPA) eliminates the `anime` odd-tile cliff (`49.59 -> 44.55 s`, `0` spikes).
   - Zero-JRot `qkv_nrs_halfsplit_bfp8` (`HGRP=7`), 3-op `route_sparse_indices` (`-144` launches/eval), pipelined `V[s]+K[s+1]` mcast reader, shape-invariant H3 `prog_hash` (`-31 to -39 s` cold `ref2va`), generalized 4× sharded `_run_final_dev` for `ref2va`, 16B `txt_key` wire skip over `h6.sock`, plus opt-in `H6_SPARSE_BOOKEND_K`, 2-slot CFG-safe `_route_caches`, and opt-in `H6_MAGCACHE`.
4. **FLUX 3 `2048×1120` `ultra` (`2.123 s` hot / `2.203 s` HTTP, `0.146 s` VAE, `0` `allocator.cpp:142`):**
   - 110-core 2-pass FP32 `vae_groupnorm_silu_wpar` (`FastGN`, `3.19×` faster `up3 norm1`, `4.1×` lower error than `DistributedGroupNorm`) cuts 2K `w_parallel=4` VAE `0.206 -> 0.146–0.149 s`.
   - Single unified **`super_tid`** captures `TE(256) + txt_prep + 16 steps + VAE + flatten` (`ttnn.reshape` moved inside `decode_flux3_vae_wpar_device` so `readback_flux3_vae_wpar_u8` runs zero device ops after `execute_trace` → **`0` `allocator.cpp:142` warnings**, `PCC=1.0000000`).
   - Opt-in `ultra_sparse_ref` mid-step block-sparse profile cuts 10-ref 2K I2I `5.75 -> 4.684 s` hot (`-1.08 s`).
5. **Surgical Rust `PyO3` `h3_fast_media` Crate (`rust/h3_fast_media/`):**
   - Optional zero-GIL `abi3-py310` native extension (with automatic pure-Python fallback) accelerates 2K RGB PNG (`fdeflate`: `197 -> 12.3 ms`, `16×`), 15-tile Video VAE stitch (`51.2 -> 31.0 ms`), and `141f` AVX2 NHWC→YUV420P (`789 -> 366 ms`, `0.81 s` MP4 mux), hardened with `checked_mul`/`checked_add`, zero-dim rejection, `isize::MAX` bounds, and non-overlapping pointer checks.
6. **Additional Verified Floor 5 Dead Ends (Do Not Retest):**
   - `ttnn.experimental.reduce_scatter_minimal_direct` (`3.3–4.6×` slower than `reduce_scatter_minimal_async` on 4× P150 K4 Ring).
   - FLUX 3 `_run_ref_blocks_batched` (`PCC=0.953`), `SDPA_Q_CHUNK_10REF_REF=192` (`+19 ms`, `PCC=0.982`), `QKV K_block_size=8` (`PCC=0.919`).

---

## 6. Floor 6 Unified H3-Family (`MiniMax-H3-Image` 16-Ref 4–16 MP + Extra-Extra `MiniMax-H3-Video` Roofline & `/saudit`, `v1.4.0` / `v3.6.0`, 2026-12-25)

Measured at stock `150 W` TDP (`80%` active fan, peak `72.3 °C <= 82 °C`, `0 UE`, **`0` `allocator.cpp:142` warnings** across all Image, Video, and cross-model co-residency loops, `135/135` Python + `4/4` Rust unit tests passing):

1. **Dual Memory-Mode Shootout (Mode A All-Resident Default vs Opt-In Mode B `--dit-ram-swap`):**
   - **Mode A (All-Resident, LOCKED DEFAULT):** Co-hosts Video DiT (`fl2va`/`ref2va`), Image DiT (`minimax_h3_image_pruned_bf16`, `20.114B`, 6-head PDD), Shared `TP=4` Qwen3-VL-32B (`0 GiB` duplicate encoder), `DP=4` 36L Video VAE, `DP=4` 24L Image VAE, and Shared `DP=4` VAE Encoder on ONE `MeshDevice(1, 4)` (`10,119.5 MiB/card` FREE idle, **`5,609.7–6,238.2 MiB/card` rock-flat free** with `0.0 MiB` drift under simultaneous `16-Ref 4K + 243f + ref2va B2` stress, `0.000 s` model switch).
   - **Mode B (`--dit-ram-swap`, opt-in verified):** Pins inactive DiT BFP8 weights in host RAM (`2.154 s` cold D2H pin freeing **`+4,880.9 MiB/card`**, `0.002 s` cached offload) and reloads via zero-fragmentation `ttnn.copy_host_to_device_tensor` PCIe DMA in **`0.499 s`** (`0` allocs).
2. **`MiniMax-H3-Image` (`h3_image_engine.py`, `:8199` OpenAI-compatible HTTP + ComfyUI `TTMiniMaxH3ImageGenerate` + Templates `05..08`):**
   - Reuses `H3StackTP4` (`audio_enabled=False`, 4× sharded 6-head PDD `FinalLayer` matching `_pdd_head`, `LoFi 2..47 + 1.0525× out_lofi` on `4K` 16 MP, `image_mode` sparse routing protecting all `16` `<Picture 1..16>` segments inside `topk_route_multiref_u32`'s 24-segment table with zero dropped refs), `DP=4` 24L 2D Image VAE (`dim=1024, 16h×64, rope_dim_ratio=0.5`, uniform-wave padding + pre-faulted `copy_device_to_host_tensor` D2H `46.37 ms/64-tile 4K wave`), `IMAGE_BATCH_FRAMES=8` `DP=4` VAE Encoder, shared `TP=4` Qwen3-VL-32B (`Picture %d: ` + `24576` bucket), Rust `unpatchify_stitch_image_rgb_u8_ptr` + `fdeflate` PNG, and opt-in `super_tid` trace.
   - Live silicon speeds: **`2048×1120` (2.3 MP) `1.191 s` eng (`1.225 s` HTTP; `1.129 s` `super_tid`, `vae 0.101 s`)**, **`2048×2048` (4 MP) `1.815 s` eng (`1.877 s` HTTP; `1.806 s` `super_tid`, `vae 0.155 s`)**, **`4096×4096` (16 MP) `7.656 s` eng (`8.468 s` HTTP, `vae 0.478 s`)**, **`1-Ref 4K` `9.363 s` eng (`9.558 s` HTTP)**, **`16-Ref (1K) 2K` `19.944 s` warm**, **`16-Ref (1K) 4K` `28.185 s` warm**.
3. **Shared 50-Block DiT + Extra-Extra `MiniMax-H3-Video` Roofline (Full 15 Pristine `res_2m` Evals — NO MagCache, NO Turbo LoRAs):**
   - `SPARSE_MCAST_SUB_W=2` (55 2-core slots covering all 110/110 Tensix cores, `-0.55 to -0.70 ms/blk`), `H3_SPARSE_ADAPT_GROUP4=1` (`group=4, Sk=1024` for `k%8==0`, `PCC=1.000000`), **100% L1-pinned `FUSED_PIN_DB_TILES_DEST_REUSE=168`** (`FUSED_CB_OUT_X=4`, `1,550,464 B < 1,555,968 B`, `dx=0, dh=0`), `CACHED_KD` across `topk_mr_tiled_v2` & `sparse_sdpa` writer, pre-faulted `copy_device_to_host_tensor` Video VAE D2H (`510.50 -> 465.66 ms/wave`, `-0.359 s/8w`, `max_diff=0.000000`, `4.28–4.37 s` Concurrent AV decode with Audio `2.17–2.26 s` 100% hidden), dual-import `_SHARED_RT` + `FAST_MEDIA_FALLBACK_DIRS`, and overlapped 17f H.264 + AAC `stream-remux-av` (`0.81 -> 0.33–0.39 s`).
   - Live pristine 15-eval speeds: **`fl2va 141f bible` `42.93 s` hot (`43.41 s` E2E, `-1.32 s` vs F5, `0` spikes)**, **`fl2va 243f` `161.37 s` hot (`0` spikes)**, **`ref2va 141f` B1 `60.26 s` hot (`106.60 s` cold, `-20.64 s` hot `1.34×` vs F5!, `0` spikes, `0%` clay)**, **`ref2va 141f` B2 MAX-LOAD (`9p+3v+3a`, `S=73,293`) `95.65 s` hot (`136.92 s` cold, `-20.72 s` hot / `-28.05 s` cold vs F5!, `0%` clay)**; `TP=4` GEMMs sit at `82–95%` of peak LoFi FPU (`367–451 TFLOP/s/card`) and 200 Ring CCLs at `91–96%` of 2-link Ring wire speed.
4. **Additional Verified Floor 6 Dead Ends (Do Not Retest):**
   - `addcmul_rmsnorm_tilerow_rm` (`H3_ACMRMS_RM=1`): `4.937 ms` vs `2.662 ms` legacy (`+227.5 ms`/100 calls) — dead `39.3 KB` kernel stripped.
   - `dense_sdpa_masked` on 14-head Image/Video DiT: slower than stock `scaled_dot_product_attention` (`2K: 2.004 vs 1.075 ms`; `4K: 13.180 vs 10.121 ms`).
   - Union-Mcast sparse SDPA (`+20–40%` slower), `QKV split3 dtype=BFP8` (`PCC=0.99905`), `exp_approx_mode=True` (`0.00 ms`), `H7_VAE_HALFSPLIT_ROPE=1` on 36L Video VAE (`41.58 dB` PSNR), `qkv_nrs_hs hgrp=14` (L1 overflow `2.06 MB`), `cu_window_seqlens` on dense DiT `256×1024` (L1 overflow), `Ring RS nw=1 cps=4` (hangs Blackhole Ring — keep `RS_CONTIG_NUM_WORKERS=8, CPS=160`).
---

## `Fast-48s Pristine` Default Tier & Roofline Verification (2026-12-26)

- **Why `Fast-48s Pristine` (`shift_video=8.0, APG [0.75, 0.96] stride=1`) beats `12st` (`72 s`) at `10st` (`49 s`) speed:**
  - Lowering `shift_video` from `12.0 -> 8.0` on `10` steps restores a smooth 5-step low-sigma refinement tail (`0.562 -> 0.350 -> 0.206 -> 0.122 -> 0.031`), while Kynkaanniemi CFG interval `[0.75, 0.96]` at `uncond_reuse_stride=1` places all 3 exact uncond evaluations on the peak structure steps (`0.936, 0.889, 0.819`) — `17` total evals (`14 cond + 3 uncond`), eliminating both `stride=2` grid artifacts and wasted pure-noise uncond evaluations.
  - `12st` (`smart12_cinema`) and `16st` (`final_16_full`) tiers **must** retain `shift_video=12.0` (`14st`/`16st` at `shift_video=8.0` cram too many guided steps into `[0.75, 0.96]`); `TTMiniMaxH3CinemaSampler.setup()` enforces per-tier `shift_video` via `MiniMaxH3SigmaShift` automatically.
  - Verified live on 4× P150 K4 Ring (`L1_SMALL_BYTES=16384`, `150 W` TDP, `0` `allocator.cpp:142`, `<= 73.1 °C`, `0 UE`): `fl2va 141f` **`47.89–49.86 s`** (`6/6` scenes PASS `s7919` & `s1001`), `fl2va 243f` **`185.9–186.3 s`** (`3/3`), `ref2va` B1 **`86.98 s` hot** (`FULL PASS`, `0%` clay), `ref2va` B2 MAX-LOAD (`9p+3v+3a`) **`132.75 s` hot** (`133.05 s` post-4K-image loop, `0%` clay), co-resident `MiniMax-H3-Image` **`1.19 s`** (`2.3 MP`) / **`1.84 s`** (`4 MP`) / **`8.97 s`** (`16 MP` 100% dense `HiFi2`).
- **Lossless Silicon Micro-Wins & Confirmed Roofline Dead Ends:**
  - Shipped: 36L Video VAE `ff2` uses `mm_cfg (8,8,8,2,4)` (`-2.3 ms/wave`, `PCC=1.000000`); `_detach_active_route_cache()` clears stale untracked `_route_cache` on `set_context` cache hits while keeping `_sig`-keyed `_route_caches` intact.
  - Confirmed dead ends (do not re-enable): `H6_IMAGE_STEP_TRACE=1` on 4× Ring CCLs (`TT_FATAL: Event Synchronization is not supported during trace capture`), Video VAE SDPA `(160, 512)` on `S_pad % 160 != 0` (`41.31 dB` PSNR), Video VAE `qkv_nrs_bfp8` (`1.076 vs 0.798 ms`), wider DiT matmuls overflowing `1,572,864 B` L1, and `late_mode="bfp8_fast"`.

---

## Floor 7 Polish, Co-Residency Stability & Auto-Gate (`v3.9.0`, 2026-12-26)

- **Co-Residency DRAM Stability (`0` OOM, `0` `allocator.cpp:142`):** Replaced fixed-entry SP CCL caches (`~9.3 GiB/card` across 4 large shapes) with row-budgeted LRU (`SP_CCL_CACHE_MAX_TOTAL_ROWS=180_000`) + symmetric cross-engine `evict_large_ccl_bufs(min_rows=32_768)` + atomic mid-loop RS OOM rollback (`_alloc_rs_slots`). Verified live under sequential `ref2va B1 -> B2 (S=85,701) -> 16-Ref 4K Image (S=76,022) -> ref2va B2` with `0` OOM, `0` `allocator.cpp:142`, and `0` drift.
- **Image `txt_refined` LRU & Ref-VAE Cap:** Caching refined prompt embeddings in `_qwen_encode_lru` drops warm native `2048×1120` (`min_generation_area=1024×1024`) to **`1.032 s` eng (`1.061 s` HTTP, `refiner_s=0.000 s`)**; `resolve_ref_vae_max_short_edge` keeps `2048px` for 1–4 refs and caps at `1024px` for 5–16 refs; opt-in `quality_gate` + `max_retries` added to `:8199`.
- **Live Auto-Quality-Gate, Prompt Schema & Golden Harness:** Wired every-frame `h3_frame_gate.py` auto-gating (`>=39f`, up to 3 deterministic seed retries, subprocess venv fallback) and automatic `<Picture 1> + integrated_multimodal_description:` `fl2va`/`t2va` formatting into `h3_video_api.py`, added composable ComfyUI `TTMiniMaxH3QualityGate`, closed `_StreamH264Pipe`/`fast_save_to` temp-MP4 leak windows (`0` leaks), and shipped `h3_golden_compare.py` (`6/6` `141f` PASS `47.80–48.98 s`).
- **Confirmed `243f` Physics Floor:** All 3 APG guidance steps (`0.936, 0.889, 0.819`) must remain Dense on `243f` (`SPARSE_DENSE_EARLY_SIGMA=0.80` locked); earlier sparse switching (`0.92..1.01`) or `H6_SPARSE_BOOKEND_K=96` on `ref2va` fails eye-checks.
---

## Floor 8 Video/Audio Audit, Permanent Audio Gate & ComfyUI `0.50` (`v3.10.0`, 2026-12-26)

- **Dense Audio Q-Chunks Inside `sparse_sdpa_hifi2` (`h3_bh_kernels.py`, `h6_stack_fast.py`):** Target audio is `< 1%` of sequence length (`1–2` Q chunks), so sparse top-K pruning starved audio cross-attention (`AUD PCC=0.755 / SI-SDR=-8.38 dB` on SFX; `0.865 / -1.92 dB` with stereo collapse `corr=0.826` on music). Routing target `SEG_AUDIO` (`aux=1`) Q chunks as unicast dense queries (`H3_SPARSE_DENSE_AUDIO_Q=1`, `0 B` extra L1/DRAM, `~0.5 s` wall) jumped `A3_music` vs `pristine` to **`AUD PCC=0.9485, SI-SDR=+4.18 dB` (`+6.10 dB`)** and restored wide stereo (`corr=0.561`). Both sparse routers also force-attend all `ref_audio` chunks when `slen <= 4` (`REF_AUDIO_FORCE_ALL_MAX_CHUNKS=4`).
- **3D `TTMiniMaxH3AVGuider` `cfg_audio` Fix & `DEFAULT_CFG_AUDIO = 2.5` (APG):** `comfy.utils.pack_latents` returns 3D `[B, 1, N]` (`PACKED_LATENT_NDIM=3`), so `x.ndim == 2` made `cfg_audio` dead code. Fixed for 3D packed latents & `NestedTensor`, added optional `audio_mode` (`inherit`/`apg`/`cfg`), and locked **`DEFAULT_CFG_AUDIO = 2.5` (APG)** across APG-guided tiers (`0 ms` extra DiT compute, `0.00%` clipping, cleaner dialogue and wider SFX/music stereo than raw CFG).
- **BigVGAN Bit-Exactness, `256 kbps` AAC & Permanent Audio Gate (`h3_audio_gate.py`):** Verified patched BigVGAN CPU fast-path (`SnakeBeta` cache + Kaiser + `PAR-3RES 3×4`) bit-exact vs unpatched upstream (`1.723 vs 2.257 s`, `max_abs=1.281e-06`, `SNR=124.34 dB`, `PCC=1.000000000`, `32000 Hz` stereo); upgraded `FAST_MP4_AAC_BITRATE=256000` (`avdiff=0.000 s` across `141f` & `243f`); added `h3_audio_gate.py` (`DEFAULT_MIN_RMS_DB=-62.0`) wired into `TTMiniMaxH3QualityGate` (with `discard_preencoded_streams()` leak cleanup) and `:8197` + `SPEECH_CUE_RE`/`MUSIC_CUE_RE` prompt fix.
- **`pristine_bf16` Co-Residency Auto-`ram_swap` (`h6_server_fast.py`):** Running `pristine_bf16` Video alongside `--image-ckpt` previously loaded both 50-block DiTs in BF16 (`1,955.5 MiB/card` free -> immediate ReduceScatter OOM). `_resolve_image_coresidency()` automatically engages `dram_mode="ram_swap"` with compact `bfp8_sparse` Image DiT offloaded to host RAM, recovering **`11,142.8 MiB/card` free DRAM** on both `fl2va` and `ref2va` Gold Masters (`bfp8_sparse` keeps `all_resident` untouched at `10,568.5 MiB/card` free).
- **ComfyUI `0.50` Workflow Modernization & `/saudit` (`VULN-1..4`):** Upgraded all local/remote workflows to `TTMiniMaxH3DecodeAV -> TTMiniMaxH3QualityGate(images, audio) -> CreateVideo -> SaveVideo` (`0.29–0.59 s` `stream-remux-av`) and 0-based `MiniMaxH3ReferenceToVideo` Autogrow keys; hardened NaN/Inf/bool API overrides (`VULN-1`), corrupt PCM rejection (`VULN-2`), C++ `active_k <= 1024u` L1 clamp (`VULN-3`), and 1D/empty ref-audio guards (`VULN-4`).
---

## Floor 9 MiniMax-H3 Refinement: `16-Ref @ 4 MP` Hero, Sub-1s DMA Hot-Swap, NVMe Flatbuffer Boot & Production UX (`v3.11.0`, 2026-12-26)

- **`16-Ref @ 4 MP` `HiFi2` Hero Optimization (`h3_image_engine.py`, `h3_bh_kernels.py`, `h3_qwen3vl_card2.py`, `h6_stack_fast.py`):** Replaced short-edge scaling with upstream area-preserving `size_within_area(..., 1024×1024)` for `5..16` refs (eliminating `2.11×` upscaling of `1280×704` refs, cutting `S` from `62,265 -> 33,217`), enforced `/4`-aligned image sparse K (`SPARSE_IMAGE_MIN_K_EARLY=80, SPARSE_IMAGE_MIN_K_MID=64` unlocking `group=4, Sk=1024` mcast SDPA while protecting all 16 `<Picture 1..16>` segments with `61.5%` sparse attention coverage), added single-pass parallel ref prep with raw-bytes BLAKE2b LRU (`0` warm PIL resizes), extended Qwen3-VL/TokenRefiner buckets (`2048`/`36864`), and accelerated `TTMiniMaxH3ImageGenerate` PNG encoding via `h3_fast_media`/parallel PIL -> **`15.88 s` warm / `28.62 s` cold (`2048×2048`)**, **`21.52 s` (`2560×1600`)**, **`19.88 s` (`2688×1536`)**, **`18.86 s` ComfyUI `WF07`**, **`36.16 s` (`16-Ref 4K`)**, all passing `h3_frame_gate` (`p16 <= 1.14, p8 <= 1.30`) and `3×` micro-zoom eye-checks vs dense `HiFi2` gold (`0` Bug #6 dots).
- **Sub-1s Zero-Restart `fl2va <-> ref2va` PCIe DMA Hot-Swap (`h6_stack_fast.py`, `h6_server_fast.py`, `tt_minimax_h3/nodes.py`):** Added CWE-22 allow-listed `switch_ckpt` socket RPC + `--alt-ckpt` host-RAM preload using in-place `ttnn.copy_host_to_device_tensor` across all 50 DiT blocks, `oc_dev`, `tr_w`, and host-side AdaLN/FinalLayer tables (`0` device reallocations, `0.0 MiB` DRAM loss, **`0.55–0.63 s` swaps**, exact **`max_abs=0.000000, PCC=1.0000000`** vs cold-booted `fl2va` & `ref2va`), plus 2-entry ComfyUI shell caching. Hardened under `/saudit` (`VULN-1`: invalidate host bundles in `_ensure_out_lofi()` + pre-flight key check; `VULN-2`: refresh Mode B `_host_swap_w`).
- **NVMe Pre-Tilized Flatbuffer Weight Cache (`h3_weight_cache.py`, `3.56–5.28×` Cold Boot):** Security-hardened cache (`0o700` dir, `O_NOFOLLOW`+`fstat` manifest read [`VULN-3`], zero pickle, BLAKE2b key over canonical safetensors path/size/mtime/sig/ttnn version, atomic manifest commit) using `ttnn.dump_tensor` / `load_tensor` cuts cold service boot **`106.2 s -> 20.1–29.8 s`** (`Qwen3-VL 45.92 -> 5.09–5.93 s`, `Image DiT 28.0 -> 1.52–10.01 s`, `max_diff=0.0`).
- **ComfyUI Production UX, `-16 LUFS`, Cancellation Safety & 1-Command Gate:** Exposed `cfg_audio_override` (`-1.0` default = tier `2.5`) + appended `audio_mode` (`inherit`/`apg`/`cfg`) without shifting existing widget order; added pure-NumPy analytical FFT ITU-R BS.1770-4 `measure_integrated_lufs` / `normalize_waveform_lufs` (`-1.0 dBTP` peak ceiling, matches `ffmpeg ebur128` within `0.02–0.08 LU`); wired `ProgressBar` + `throw_exception_if_processing_interrupted` + `BaseException` socket drop & `discard_preencoded_streams()` (`1.00 s` cancel drain, `0` leaked temps); upgraded `h3_golden_compare.py` with `--h3-family-gate` (`5/5` PASS in `90.05 s`).
---

## Floor 10 Lossless UX & Cold-Start Refinements (`v3.12.0`, 2026-12-26)

- **Sandboxed Remote Live `ProgressBar` + Targeted Safe Cancel (`h3_video_api.py`, `comfyui/tt_minimax_h3/nodes.py`):** Added pure-stdlib RFC 6455 `_ComfyWsProgressMonitor` (preserving coalesced WS frames after HTTP 101 `\r\n\r\n` in `_rx_buf`, `/saudit VULN-1`), bounded `_AsyncJobStore` (`/jobs`, `/jobs/<id>`, `/jobs/<id>/result`, `/jobs/<id>/cancel`, preserving `POST /generate`), and targeted `_cancel_comfy_prompt` -> live `:8188` stages/steps stream to remote clients, mid-render cancel drains in **`0.26 s`** with `0` leaked temps, and immediate follow-up renders succeed cleanly.
- **NVMe Flatbuffer HOST Preload for `--alt-ckpt` (`h6_stack_fast.py`):** `_try_load_host_bundle_from_weight_cache` loads all 525 pre-tilized `ref2va` tensors into `StorageType.HOST` via `ttnn.load_tensor(..., device=None)` in **`0.19 s`** (`2.64 s` total preload vs `34.68 s`, **`13.1×`**), cutting full `--alt-ckpt` boot **`65.31 s -> 22.23 s` (`2.94×`)** while maintaining `0.59–1.12 s` immediate DMA swaps (`0.0 MiB` DRAM loss).
- **Full `9p+3v+3a` Remote Multi-Ref + Image Seed Batch `n=1..4` (`h3_image_engine.py`, `nodes.py`, workflows):** Exposed `ref_image_1..9`, `ref_video_1..3`, `ref_audio_1..3` plus `cfg_audio_override`/`audio_mode`/`normalize_lufs` on `TTMiniMaxH3GenerateRemote`, added remote H3-Image templates `08..11`, and added OpenAI `n=1..4` sequential seed sweep (reusing encoded ref latents once) + `batch_count=1..4` on `TTMiniMaxH3ImageGenerate` (**`4 MP n=2` `3.60 s` [`1.80 s/img`]**, `1-Ref 4 MP n=2` `6.66 s`).
- **Non-Blocking Post-Ready Background `ProgramCache` Warmup (`h6_server_fast.py`, `h6_stack_fast.py`):** Added `PRIO_WARMUP=10` `--warmup-h3-shapes` hydrating `img_2048_4mp` (`1.14 s`), `img_16ref_4mp S=33,217` (`2.54 s`), and `vid_fl2va_141f S=39,488` (`5.40 s`) in `9.09 s` right after `h6.ready` (`0 s` added to boot, `10,449.3 MiB/card` free DRAM), with `try...finally` synthetic `_ctx_cache`/`_txt_sp_cache`/`_sig` cleanup and Mode B offload guards (`/saudit VULN-2`).
