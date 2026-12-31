# tt-minimax-h3-3p150 — MiniMax H3 20.11B Audio-Video DiT on 2×–4× Tenstorrent Blackhole P150

**Created by [TrevSpacer](https://github.com/TrevSpacer)** · Licensed under [Apache-2.0](LICENSE) · Target Hardware: **4× Blackhole P150 K4 Ring (`MeshShape(1, 4)`, `TP=4` Unified 11-Model Engine)** or **2× Blackhole P150 (`MeshShape(1, 2)`, `TP=2`)** *(+ optional 3rd P150 for resident Qwen3-VL-32B)*

**Live Links:** [GitHub Tag `v3.23.0`](https://github.com/TrevSpacer/tt-minimax-h3-3p150/tree/v3.23.0) · [Hugging Face (`tt-model-catalog`)](https://huggingface.co/TrevSpacer/minimax-h3_p150x3) · [Sister 1× P150 FLUX 3 Port](https://github.com/TrevSpacer/tt-flux3-1p150)

Run **MiniMax H3 (`fl2va`, `t2va`, and full multi-reference `ref2va` + 3D Blender playblasts)** with synchronized 24fps video and 32 kHz stereo audio natively on **Tenstorrent Blackhole P150 cards** — built directly on stock `ttnn==0.81.1` + unmodified `tt-metal v0.81.1` with **zero wheel rebuilds** and **zero edits to upstream `tt_dit`**:

- **NEW in `v3.23.0` — Standalone 2K Video Upscalers (`SeedVR2-7B` Waves 1–8 + Zero-Stop `TT-USDU-Video`), Runtime LoRA Hot-Swap (`<0.8 s`, `0 MiB` Card DRAM, `0 B` NVMe) + 17 LoRA C++ L1 Kernels + `DP=4` VAE Prep, All-Model Queue Tracking & Floor 20 85-Refinement Sweep:** Published the complete 4× P150 `SeedVR2-7B` Hero 2K upscaler (`h3_seedvr2_{api,job,kernels,tp4,vae_fast}.py`, `h3_upscale.py`: `73.0 s` card `73f`, `0.37 s` `host_meta.safetensors`, `0.85–1.26 s` `ema_vae.safetensors`, `0.4 ms` 0-host-RAM 33-carry prealloc, decode-overlapped `qwen3vl` pre-warm, `<24 GiB` 15-min streaming, `PSNR=41.46 dB`, `PCC64=0.99937`) and zero-stop resident `TT-USDU-Video` Fast 2K (`video_usdu.py`: `46.0–54.2 s` `73f`, `cfg=1.0`, `steps=5 res_2m`, exact `-15.97 LUFS` `32 kHz`, templates `11..15`); added chunked 4-block runtime LoRA hot-swap (`h18_lora_merge.py`, `h6_stack_fast.py`, `h6_server_fast.py`: `<3 GiB` transient RSS, 3-slot RAM LRU, `0 MiB` extra card DRAM, `0 B` NVMe bloat, `GET/HEAD /v1/loras` `TORCH_MAPS=0`, live ComfyUI `lora_name` COMBO dropdowns across all 12 video templates), `DP=4` VAE dataset prep (`h3_lora_data.py`: `2.65 s` `F=5` [`270×`], `0.178 s` `F=1` [`4,016×`]), 17 fused Blackhole C++ L1 LoRA kernels (`h3_lora_kernels.py`), all-model queue tracking (`tt_card_run.py`, `h3_queue_scheduler.py`), and Floor 20 HTTP/framing/`HEAD`-parity/scheduler/cache/gate hardening (`385/385` Python pytest + Rust `clippy -D warnings` + `9/9` `cargo test` PASS).
- **`v3.21.0` — Fused L1 `pristine`/`pristine_hifi4`/`pristine_bf16_hifi4` Kernels, `54.02 dB` `HiFi4+BF16-act` 24L Image VAE, Multi-Tenant Fair Scheduler & Floor 18 50-Item Polish:** Added `FUSED_PIN_DB_TILES_BF16_DEST_REUSE = 152` BF16 L1-pinning (`<= 1,541,248 B`), canonical `cap_hifi4_mm_cfg()` FP32 `DST` guard, and silicon-swept bit-exact (`max_diff=0.000000`) TP=4 `HiFi4` matmul blockings across DiT (`QKV=(8,8,8,4,1)`, `OUT=(8,6,8,2,2)`, `FC1/FC2=(8,8,8,1,4)`, `-47.3 ms/eval`) and 24L Image VAE (`QKV/OUT=(8,8,8,2,2)` `-8.5%`, `FF1=(4,8,8,2,2)`); lifted `24L Image VAE` to **`54.02 dB` (`+6.06 dB`, `0.250 px` mean err, `0 B` extra DRAM)** and warm Image `:8199` to **`2.46–2.56 s` (`4 MP`, `+4.41 dB`, exact FP32 shadow depth `p50=44.85`) / `11.34 s` (`16 MP 4K`)**; added co-resident `pristine_hifi4` (`33.65 dB`, `0 B` extra DRAM, `3.4 ms` RPC switch, `62.79 s` `73f 10st` / `112.66 s` `16st` with `+11%..+18%` FG/BG optical depth) and Mode B `pristine_bf16` (`2.57×`) / `pristine_bf16_hifi4` (`35.31 dB`, `1.79×`); shipped hardened N-tenant `h3_queue_scheduler.py` + `comfyui/tt_minimax_h3/queue_gate.py` (strict fair-turn alternation, Rush 3:1 interleave, cross-service `mode==all` holds, bounded persistent WAL SQLite archive), `7/7` warmed shapes (`14.98 s` cold boot), `2048×1120` preset & `18/20` updated templates, unified precision telemetry, **`9/9` `--h3-family-gate` PASS**, and `/saudit` `10/10` hardening.
- **`v3.16.0` — Floor 13 MiniMax-H3 Latency, Live-Fix, Ergonomics & ComfyUI Host Memory Sweep:** Retained Qwen3-VL prefix KV up to `16,384` tokens (`H3_QWEN_PREFIX_KV_RETAIN_MAX`, `5,500 MiB/card` DRAM floor, heavy-Video `s_in >= 50,000` `max_retain_len=2048` eviction) + `allow_neg_trace=False` on Image PDD -> **`16-Ref @ 4 MP` prompt-only edit `qwen_s` drops `3.84–4.47 -> 0.134–0.137 s` (`28.6–32.5×`)**, `total_s` `20.36 -> 16.38 s`, `cond` `PRE max_abs=0.0 / ALL PCC=0.999997–1.000000`, `B1 -> B2 (S=111,535) -> 16-Ref 4K -> B2` `0` OOM / `0` `allocator.cpp:142`; added opt-in `H3_VAE_WEIGHTS=skip` scoped in `TTMiniMaxH3StackLoader` (with automatic encoder hydration fallback), skipping `548` Video VAE tensors (`~9.68 GiB` FP32 in `0.034 s`) and cutting ComfyUI host RSS **`13.61 -> 4.56 GiB` (`-9.05 GiB`)**; eliminated empty-body `200`/`204` ComfyUI cancel warnings (`h3_video_api.py`), migrated all ComfyUI HTTP calls to `/api/*` (`0` `DEPRECATION WARNING`s), and switched `_open_vae_shm_view` to `mmap.ACCESS_COPY` (`0` `not writable` warnings); added optional `quality_gate_retries` (`0..3`, default `0`) on `TTMiniMaxH3CinemaSampler`, shot-to-shot `TTMiniMaxH3ExtractFrame` node, optional `:8199` `output_format` (`png` default / `webp` `9.88×` smaller / `jpeg` `7.80×` smaller) + strict `output_quality`, **`8/8` `--h3-family-gate` PASS (`143.69 s`)**, and `/saudit` `VULN-1` red-first fix.
- **`v3.15.0` — Idle-Guarded `h3image <-> flux3` Stack Switch on `:8197`, Zero-Edit ComfyUI Auto-Switch & `h3-stack.sh lock/unlock`:** Added `GET /stack` (also mirrored in `/metrics`) and idle-guarded `POST /stack` (`{"stack": "h3image" | "flux3"}`) on `h3_video_api.py` (`:8197`) with strict allowlist (`400`), operator lock enforcement (`423`, fail-closed on symlink/corrupt lock), anti-thrash cooldown (`429`, `H3_STACK_SWITCH_COOLDOWN_S=60`), active-render refusal across `:8188`/`:8197`/`:8199` (`409`, fail-closed on non-refused `:8199` probe errors), and a loopback-gated `0600` owner-token sole-running-prompt self-exemption (`X-H3-Owner-Token`); added atomic `O_NOFOLLOW` `scripts/h3-stack.sh lock [reason]` / `unlock` + `:8199/health` idle gate; added zero-edit local `:8199` preflight auto-switch in `TTMiniMaxH3ImageGenerate` (and `tt_flux3_ultra` `TTFlux3Generate`/`TTFlux3UpsamplePrompt`) plus explicit `TTMiniMaxH3StackSwitch` (`OUTPUT_NODE = True`), hardened `/saudit` `VULN-1..2` red-first, and verified full live `h3image -> flux3 -> h3image` + video round-trip on 4× P150 K4.
- **`v3.14.0` — Floor 12 MiniMax-H3 Hardening, Latency & Polish Sweep (30 Verified Refinements): Passive Sysfs PCIe/AER/Fan Guardrails, Post-Restart `img_ref`/`ref_aud` NVMe Caching (`577×` `ref_enc`, `max_abs=0`), Lossless Rust PNG `tEXt` Provenance, Bounded Serial Image Dispatcher, `--warmup-extended` & `8/8` Gate (`133.87 s`):** Added 100% passive sysfs PCIe link-speed/width, AER & fan RPM telemetry (`collect_passive_pcie_telemetry`) in `:8197/:8199/metrics`, `scripts/h3-stack.sh status --deep`, and `h3_golden_compare.py --h3-family-gate` `hw_safety` (fails on `< 16.0 GT/s`, `< x16`, or `aer_nonfatal > 0`); backed `MiniMax-H3-Image` per-ref LRU (`img_ref`) and `ref2va` audio ref cache (`ref_aud`) with opt-in `NvmeTensorDiskCache` (**post-restart `16-Ref @ 4 MP` hits `16/16` in `0.0046 s` [`577×`], byte-exact `max_abs_rgb_diff=0`**), deferred PNG encoding on `quality_gate` retries, removed redundant host `.clone()`/`.copy()`, parallelized multi-ref/batch decode, reused persistent `h7_vae_enc_fast._prep_pool`, and added per-namespace NVMe byte caps (`8 GiB` `qwen_vit` / `2 GiB` others) + `h3-stack.sh cache [--prune-stale]`; hardened HTTP/concurrency (`_AsyncJobStore.cancel` terminal-state fix, `SIGTERM` drain + `O_NOFOLLOW` orphan sweep, `HTTP/1.1` + disconnect/timeout guards, bounded serial `h3-img-dispatcher`, strict non-bool int & `urlsplit` validation); added `0 ms`-delta lossless Rust `h3_fast_media` PNG `tEXt` metadata (`cargo clippy --all-targets -- -D warnings` clean), `ref_max_short_edge` on `TTMiniMaxH3ImageGenerate`, OpenAI `GET /v1/models` (`:8199`) + `GET /capabilities` (`:8197`), `--warmup-extended` (`10,049.4 MiB/card` free DRAM, `0` `allocator.cpp:142`), live `h6.sock stats` RPC, `h3-stack.sh verify-deploy` / `clean-tmp`, directory batch-scan `--json` on `h3_frame_gate.py`/`h3_audio_gate.py`, permanent 16-template workflow schema validator, **`8/8` `--h3-family-gate` PASS (`133.87 s`)**, and `/saudit` `VULN-1..3`.
- **`v3.13.0` — Floor 11 MiniMax-H3 Refinement: Per-Ref `16-Ref 4 MP` BLAKE2b Cache (`17.42 s` Prompt-Edit / `0.0001 s` VAE Enc), Opt-In `0o700` NVMe Ref/ViT Cache (`9.3×` Post-Restart `ref2va`), Sub-0.6 s Symmetric Hot-Swap (`0.571 s`), Live `:8199` Async `ProgressBar`/Cancel & `/metrics`:** Re-keyed `MiniMaxH3ImageEngine._ref_latent_lru` per individual reference `(blake2b_raw_bytes, target_w, target_h)` + Qwen `_vit_media_cache` key pass-through (**`16-Ref @ 4 MP` prompt edits hit `16/16` in `0.0001 s` VAE enc / `17.42 s` total; 1-ref swap hits `15/16` in `0.161 s` [`12.3×`] / `18.61 s` total; bit-exact `max_abs=0` warm `14.25 s`**); fixed ComfyUI `0.50.0` `NODE_CLASS_MAPPINGS` path-keyed patching (`h3_3card_nodes.py`), added pre-faulted ping-pong H2D/D2H (`h7_vae_enc_fast.py`), and added opt-in `0o700` `dir_fd`/`O_NOFOLLOW` zero-pickle `NvmeTensorDiskCache` (`H3_REF_NVME_CACHE=1`, cutting post-restart `141f` 3-video `ref2va` positive conditioning **`51.14 → 5.50 s` [`9.3×`]**, total **`236.71 → 161.39 s`**, `max_abs=0, PCC=1.00000000`); added preemptible post-ready `materialize_alt_ckpt_bundles` (`4.02 s` bg at `PRIO_WARMUP=10`, `0 s` added to `22.38 s` boot, `0.0 MiB` DRAM loss) eliminating the `+0.52 s` mmap fault so first post-boot swaps hit **`0.571 s` (`fl2va → ref2va`) / `0.596 s` (`ref2va → fl2va`)** while silicon A/B proved `4352 B` fabric packets beat `8192 B` across all 3 workloads (`+0.34–1.25%`); added bounded `/v1/images/jobs*` async step `ProgressBar`, clean mid-step cancel (`+0.0 MiB` DRAM delta, `410 GONE`), and overlapped Rust PNG encoding (`png_overlapped=True`) wired into `TTMiniMaxH3ImageGenerate` with `404` fallback; added read-only passive `/metrics` on `:8197`/`:8199` + `h3-stack.sh status --deep` (zero `tt-smi`), verified 3-way multi-user contention targeted cancel (`0.450 s`, `0` leaks, uninterrupted owner PASS), upgraded `h3_golden_compare.py --h3-family-gate` to **`7/7` PASS (`127.13 s`)**, and fixed `/saudit` `VULN-1..3` red-first.
- **`v3.12.0` — Floor 10 Lossless UX & Cold-Start Refinements: Remote Live `ProgressBar` + `0.26 s` Cancel, `0.19 s` NVMe `--alt-ckpt` Preload (`22.23 s` Boot), Full `9p+3v+3a` Remote + `n=1..4` Image Batch & Background `ProgramCache` Warmup:** Added pure-stdlib RFC 6455 WebSocket progress streaming (`_ComfyWsProgressMonitor`), targeted prompt-only cancellation (`_cancel_comfy_prompt`), and bounded async `/jobs` endpoints (`/jobs`, `/jobs/<id>`, `/jobs/<id>/result`, `/jobs/<id>/cancel`, preserving `POST /generate`) in `h3_video_api.py`, wired into `TTMiniMaxH3GenerateRemote` for live ComfyUI step progress + **`0.26 s`** safe mid-render cancel (`0` leaked temps); loaded `--alt-ckpt` host bundles straight from NVMe pre-tilized flatbuffers (`ttnn.load_tensor(..., device=None)` -> **`0.19 s` / `2.64 s` preload vs `34.68 s` [`13.1×`]**, slashing full `--alt-ckpt` service boot **`65.31 s -> 22.23 s` [`2.94×`]** with `0.59–1.12 s` immediate DMA hot-swaps and `0.0 MiB` DRAM loss); expanded `TTMiniMaxH3GenerateRemote` to full **`9p+3v+3a`** (`ref_image_1..9`, `ref_video_1..3`, `ref_audio_1..3`), added OpenAI-compatible `n=1..4` sequential seed sweep on `:8199` & `batch_count=1..4` on `TTMiniMaxH3ImageGenerate` + all 8 Image templates (**`4 MP n=2` `3.60 s` [`1.80 s/img`]**, `1-Ref 4 MP n=2` `6.66 s`, plus remote Image templates `08..11`); and added non-blocking post-ready `--warmup-h3-shapes` (`PRIO_WARMUP=10`, hydrating `img_2048_4mp` `1.14 s`, `img_16ref_4mp` `2.54 s`, `vid_fl2va_141f` `5.40 s` = `9.09 s` background, `10,449 MiB/card` free DRAM, `0 s` added to boot), plus `/saudit` hardening (`VULN-1..2` coalesced HTTP-101 WS frames & warmup `_ctx_cache`/Mode B offload safety).
- **`v3.11.0` — Floor 9 MiniMax-H3 Refinement: `16-Ref @ 4 MP` Hero (`15.88 s`), Sub-1s `fl2va <-> ref2va` DMA Hot-Swap, `5.28×` NVMe Flatbuffer Cold Boot & Production UX:** Cut 100%-`HiFi2` `MiniMax-H3-Image` `16-Ref @ 4 MP` (`2048×2048`) to **`15.88 s` warm / `28.62 s` cold** (`2.53×`/`2.98×` vs `40.21/85.34 s`), `2560×1600` to **`21.52 s`**, `2688×1536` to **`19.88 s`**, ComfyUI `WF07` to **`18.86 s`** (`2.31×`), and `16-Ref @ 4096×4096` to **`36.16 s`** via `1 MP` area-preserving ref scaling (`size_within_area(..., 1024×1024)`, `S 62,265 -> 33,217`), `/4`-aligned `group=4` sparse routing (`K=80/64`, all 16 refs protected, `p16 <= 1.14, p8 <= 1.30`, zero Bug #6 dots at `3×` zoom), single-pass parallel ref LRU, and Rust/parallel PNG encoding; added zero-restart in-place **`switch_ckpt` PCIe DMA hot-swap** (`h6_stack_fast.py` / `h6_server_fast.py` / `TTMiniMaxH3StackLoader` + `--alt-ckpt` preload: **`0.55–0.63 s` swaps**, `max_abs=0.000000, PCC=1.0000000` vs cold-booted `fl2va` & `ref2va`, `0.0 MiB` DRAM loss, 6-step co-residency torture `0` restarts); added security-hardened NVMe pre-tilized flatbuffer weight cache (`h3_weight_cache.py`, `0o700`, `O_NOFOLLOW`, zero pickle) cutting cold service boot **`106.2 s -> 20.1–29.8 s`** (`3.56–5.28×`); exposed `cfg_audio_override` (`-1.0` default = tier `2.5`) + `audio_mode` (`inherit`/`apg`/`cfg`), pure-NumPy ITU-R BS.1770-4 `-16 LUFS` loudness normalization (`0.02–0.08 LU` vs `ffmpeg ebur128`, `-1 dBTP` peak ceiling), `ProgressBar` + clean mid-render ComfyUI `/interrupt` cancellation (`1.00 s` drain, `0` temp leaks), permanent 1-command `h3_golden_compare.py --h3-family-gate` (`5/5` PASS), and `/saudit` hardening (`VULN-1..3`).
- **`v3.10.0` — Floor 8 Audio/Video Forensic Fixes, Permanent Audio Gate, `pristine_bf16` Auto-`ram_swap` & ComfyUI `0.50` Workflow Modernization:** Eliminated sparse audio attention starvation via Dense Audio Q-Chunks inside `sparse_sdpa_hifi2` (`H3_SPARSE_DENSE_AUDIO_Q=1`, `0 B` extra L1/DRAM, `~0.5 s` wall -> `A3_music` vs `pristine` `AUD PCC 0.865 -> 0.949`, `SI-SDR -1.92 -> +4.18 dB`, wide stereo restored `corr 0.826 -> 0.561`) + `ref_audio` 4-chunk force-all; fixed the dead 3D `TTMiniMaxH3AVGuider` `x.ndim == 2 -> 3` bug (`comfy.utils.pack_latents` returns `[B, 1, N]`) and locked **`DEFAULT_CFG_AUDIO = 2.5` (APG)** (`0 ms` extra DiT compute); verified BigVGAN Audio VAE CPU fast-path bit-exactness (`1.723 vs 2.257 s`, `max_abs=1.281e-06`, `SNR=124.34 dB`, `PCC=1.000000000`, `32000 Hz` stereo) and upgraded `stream-remux-av` AAC to **`256 kbps`** (`avdiff=0.000 s` across `141f`/`243f`); added permanent `h3_audio_gate.py` wired into `TTMiniMaxH3QualityGate` (with temp-stream leak cleanup) & `:8197` + `SPEECH_CUE_RE`/`MUSIC_CUE_RE` remote prompt fix; fixed `pristine_bf16` + co-resident `--image-ckpt` DRAM OOM via `_resolve_image_coresidency` auto-`ram_swap` (`11.14 GiB/card` free on both `fl2va` & `ref2va` Gold Masters); modernized all ComfyUI `0.50` workflows (`TTMiniMaxH3DecodeAV -> TTMiniMaxH3QualityGate -> CreateVideo -> SaveVideo`, 0-based `MiniMaxH3ReferenceToVideo` Autogrow keys) + `/saudit` hardening (`VULN-1..4` NaN/Inf/bool, corrupt PCM, C++ `active_k <= 1024u` L1 bound, 1D/empty ref-audio guards).
- **`v3.9.0` — Floor 7 Polish, Co-Residency DRAM Stability, `1.03 s` Warm 2.3 MP Image, Live Auto-Gate & Golden Harness:** Row-budgeted SP CCL LRU (`180k` rows) + symmetric cross-engine eviction (`evict_large_ccl_bufs`) eliminates `ref2va B1 -> B2 -> 16-Ref 4K -> B2` DRAM OOMs (`0` OOM, `0` `allocator.cpp:142` warnings, `<= 73.6 °C`, `0 UE`, `0` temp leaks); cached `txt_refined` in `_qwen_encode_lru` cuts warm native `2048×1120` `MiniMax-H3-Image` to **`1.032 s`** eng (`1.061 s` HTTP, `refiner_s=0.000 s`) + adaptive ref-VAE short-edge (`2048px` 1–4 refs / `1024px` 5–16 refs) + opt-in `:8199` `quality_gate`; live default-on auto-quality-gate (`>=39f`, up to 3 deterministic seed retries, venv subprocess fallback) + automatic native `<Picture 1>` multimodal schema formatting in `h3_video_api.py`; new ComfyUI `TTMiniMaxH3QualityGate` node + permanent 6-scene golden regression harness `h3_golden_compare.py` (`6/6` `141f` PASS `47.80–48.98 s`, `243f` exact parity) + `/saudit` hardening (`bool`/OOM/tensor guards).
- **`v3.8.0` — `Fast-48s Pristine` Default Tier (`shift_video=8.0`, APG `[0.75, 0.96] stride=1`), Lossless VAE `FF2` Win & `/saudit` Hardening:** Upgraded the default video sampler tier to **`fast48_pristine`** (`10st beta57 res_2m eta=0.25 bongmath=True, shift_video=8.0, APG [0.75, 0.96] stride=1, NegFF=YES, veryfast CRF 14`, `17` evals = **`47.9–49.9 s`** `fl2va 141f` passing `6/6` scenes on `s7919` & `s1001`, `186 s` `243f` `3/3`, **`87.0 s`** `ref2va` B1 FULL PASS, **`132.8 s`** `ref2va` B2 `9p+3v+3a` MAX-LOAD, `0%` clay, `3×` nearest-neighbor pixel-zoom verified with zero texture boiling or dot patterns; per-tier `shift_video` enforced inside `TTMiniMaxH3CinemaSampler` so `12st`/`16st` tiers keep `12.0`); added `smart12_cinema`, lossless 36L Video VAE `FF2 (8,8,8,2,4)` (`-2.3 ms/wave`, `PCC=1.000000`), `_detach_active_route_cache()` preserving `_sig`-keyed `_route_caches` across `set_context` cache hits, opt-in RPC `late_sigma`/`late_mode`, and `/saudit` hardening (`set_profile` RPC parse guard + finite `shift_video_override` guard; **`0` `allocator.cpp:142` warnings**, `<= 73.1 °C`, `0 UE`).
- **`v3.7.0` — Pristine Quality Fixes, Permanent Per-Frame Gate & Blind-Eye Finalization:** Fixed `MiniMax-H3-Image` Block-0 AdaLN `mod_blk0` UAF + pre-folded `w_blk0` + volatile `_MOD_EXPAND_ROWS_CPP` + `ck_hifi2` + `H6_IMAGE_LOFI_MID_SDPA=0` + `TOPK_MAX_K_ACTIVE=128` clamp (`PCC=1.0000024, relL2=0.0000000`, zero black dots, `16-Ref 4K` PASS); replaced 2D tile stitch with separable horizontal-then-vertical bilinear blending in Rust & Python (`36.37 → 0.67 px` corner jump, `54×` reduction); upgraded streaming H.264 to `veryfast CRF 14` (`deblock=1` at full micro-detail bitrate) while preserving blind-eye-preferred `10st` Draft default; freed `663 MiB/card` in `_run_final_dev` with OOM-safe `/saudit` leak guards; added permanent per-frame quality gate `h3_frame_gate.py` (`render_with_gate_retry`, up to 3 seeds) plus opt-in `Final Pristine 16st Full Guidance` (`APG s>=0.00 stride=1`) & co-resident `pristine` (`HiFi2` MM + `BF16` RS) profile.
- **NEW in `v3.6.0` — Floor 6 H3-Family (`MiniMax-H3-Image` 16-Ref 4–16 MP + Extra-Extra `MiniMax-H3-Video` Roofline & `/saudit`) on Unified 4× Blackhole P150 K4 Ring (`MeshShape(1, 4)`, `150 W` stock TDP, `0` `allocator.cpp:142` warnings):**
  - **Co-Resident `MiniMax-H3-Image` (`:8199` OpenAI-Compatible HTTP + ComfyUI `TTMiniMaxH3ImageGenerate` + Templates `05..08`):** Co-hosts Video DiT + Image DiT (`20.114B`, 6-head PDD) + **Shared `TP=4` Qwen3-VL-32B (`0 GiB` duplicate encoder)** + `DP=4` 36L Video VAE + `DP=4` 24L Image VAE in **Mode A All-Resident** (`10,119.5 MiB/card` free idle / `5,610–6,238 MiB/card` flat under simultaneous `16-Ref 4K + 243f + ref2va B2`, `<= 72.3 °C`, `0 UE`; opt-in `--dit-ram-swap` Mode B frees `+4,880.9 MiB/card` with `0.499 s` PCIe DMA reload): **`1.191 s`** (`2.3 MP`), **`1.815 s`** (`4 MP`), **`7.656 s`** (`16 MP 4096×4096`), **`9.363 s`** (`1-Ref 4K`), **`19.944 s`** (`16-Ref 2K` warm), **`28.185 s`** (`16-Ref 4K` warm)
  - **Pristine 15-Eval `MiniMax-H3-Video` Roofline (NO MagCache, NO Turbo LoRAs):** `SPARSE_MCAST_SUB_W=2` (110/110 cores), `H3_SPARSE_ADAPT_GROUP4=1` (`Sk=1024`), 100% L1 `PIN_DB=168` (`dx=0, dh=0`), pre-faulted `copy_device_to_host_tensor` VAE D2H (`4.28–4.37 s` AV decode with Audio 100% hidden), overlapped 17f H.264 + AAC `stream-remux-av` (`0.33–0.39 s`) → **`fl2va 141f` `42.93 s` hot (`43.41 s` E2E, `10.27×` vs BF16 gold, `2.11×` vs 3-card, `0` spikes)**, **`243f` `161.37 s`**, **`ref2va` B1 `60.26 s` hot (`106.60 s` cold, `-20.64 s` vs `v3.5.0`)**, **`ref2va` B2 MAX-LOAD `95.65 s` hot (`136.92 s` cold, `-20.72 s` hot / `-28.05 s` cold vs `v3.5.0`, `0%` clay)**
- **Floor 5 (`v3.5.0`) — Selectable Video + FLUX 3 + 9B EAGLE-2 MTP PUP Stack (switch cleanly via `scripts/h3-stack.sh`):**
  - **MiniMax H3 `1280×704 × 141f`:** **`44.25 s` `bible` / `44.55 s` `anime`** (`9.96×` vs `440.9 s` BF16 gold, `2.04×` vs 3-card; odd-tile cliff eliminated via unconditional `H3_SPARSE_ODD_LOFI=1`, `0` spikes), Zero-JRot `qkv_nrs_halfsplit_bfp8` (`HGRP=7`), 3-op `route_sparse_indices`, pipelined `V[s]+K[s+1]` sparse SDPA, shape-invariant `prog_hash` (**`ref2va` B1 `80.90 s` hot / `119.33 s` cold [`-39.2 s` cold]**, **B2 `9p+3v+3a` `116.37 s` hot / `164.97 s` cold [`-30.9 s` cold]**, `0%` clay, `2` spikes), 4× sharded `_run_final_dev`, 16B `txt_key` wire skip, plus optional **Rust `PyO3` `h3_fast_media`** (`31 ms` 15-tile stitch, `366 ms` `141f` AVX2 YUV420P, `12.3 ms` 2K PNG)
  - **11+ Models Co-Resident on ONE `MeshDevice(1, 4)` (`11.06 GiB/card` FREE DRAM, `<= 80.3 °C`, `0 UE`, zero weight reloads):** Co-Resident `TP=4` **FLUX 3 2K `ultra` `2.123 s` hot (`2.203 s` HTTP)** (`0.146 s` 110-core FP32 `FastGN` VAE, unified `super_tid`, `2.49 s` 1-ref, `5.75 s` dense / `4.68 s` opt-in sparse 10-ref I2I), **`TP=4` 9B Qwen3.5 `PUP` + Native 1L EAGLE-2 MTP Depth-3 Tree** (`4.06 ms/tok` med, `acc=3.28`, **`0.807 s` T2I [`1.73×`] / `0.950 s` 1-ref / `1.247 s` 10-ref**, exact WY FP32 GDN tree rollback), and **100% On-Card `TP=4` Qwen3-VL-32B** (**`0.111 s` warm Pos [`24.2×`]**, **`34.2 ms` Neg LM**, **`3.295 s` `9p3v` LM [`4.27×`]**, **`90.8 ms` `9p3v` Neg**, `float64 PCC=0.9998523` on BOTH `POS` & `NEG`, `0` `L43` flips)
  - **Floor 2 Blackhole Silicon & Pipeline Upgrades:** `dim=2` contiguous Ring `reduce_scatter_minimal_async` (`2.02 ms` vs `3.22 ms`, `0.0` diff), `high_bw_all_gather(dim=2, L=2)` (`2.01 ms`), 4× tile-aligned sharded `FinalLayer` (`13.03 ms` vs `40.64 ms`, `3.12×`, `0.0` diff), `H3_ACMRMS_MCAST` NOC multicast, pre-folded contiguous FP32 CPU AdaLN GEMM (`14.72 ms`), 1-wave `DP=4` VAE `b_card=7` (`VAE_BATCH_MAX_S=2112`, `pc_sdpa_q160`, on-device FP32 `z_embed`, 2-slot `/dev/shm` zero-copy mmap), `TTMiniMaxH3DecodeAV` concurrent Video+Audio decode, local tmpfs `+faststart` MP4 mux (`0.74 s` vs `3.0 s`), and `ref2va 141f` Blender `0` spikes (`ewarp_mean=0.00795`, `0%` clay bleed)
- **2× / 3× Blackhole P150 Mode (`MeshShape(1, 2)`, `TP=2`, fully preserved):**
  - **`89.0–91.7 s` (`1.48–1.53 min`)** for `1280×704 × 141 frames` (**`4.95×`** vs `440.9 s` BF16 gold; **`~63 s`** unguided daily tier)
  - **`166.1 s` (`2.77 min`)** for `1280×704 × 243 frames` pure-sparse (`10` st APG), or **`340.1 s`** (`1.51×` vs `515 s` BF16 gold) in default **Hybrid Dense-Early (`σ ≥ 0.80`) → Sparse-Late** `243f` cinema mode
  - **`133.2 s` cold / `119.9 s` cached** on full **`ref2va` Multi-Ref + 39f Blender clay playblast + ref audio** (`0%` clay leakage, `0` spikes), and **`185–189 s` cold / `169.3 s` cached** at max load (`9` pics + `3` vids + `3` audios, `S = 66,366`)
  - **`416 TFLOPS` sustained** (`54.0%` precision-weighted MFU on 2× P150b @ `1140 MHz` `135 W` cap) with **`18.4–19.0 GiB/card` FREE DRAM**
- Includes **JIT-compiled Blackhole C++ `ttnn.generic_op` kernels**, drop-in **ComfyUI custom nodes + native templates**, guarded loopback HTTP gateway (`h3_video_api.py`), and **`135/135` card-free Python unit & license tests + `5/5` Rust `h3_fast_media` tests**

| `fl2va` Close-Up Face (`141f`, Gold `440.9 s` vs v3 `89.0 s`, 1:1 Crops) | `ref2va` 4-Ref + 39f Blender Clay (`141f`, Gold `348.2 s` vs v3 `133 s`, `0%` Clay) |
|---|---|
| ![FL2VA Face 1:1 Comparison](assets/compare_v3_fl2va_face_141f.jpg) | ![Ref2VA Blender 1:1 Comparison](assets/compare_v3_ref2va_blender.jpg) |

![FL2VA 2D Anime Action 1:1 Comparison](assets/compare_v3_fl2va_anime_141f.jpg)

---

## Architecture — 2× Blackhole P150 Core (+ Optional 3rd P150 for Qwen3-VL-32B)

| Component | Cards | Precision & Key Optimizations | DRAM / Card | Warm Latency | Fidelity |
|---|---|---|---|---:|---|
| **50-Block MiniMax H3 20.11B DiT** (`h6_stack_fast.py`) | **Cards 0+1** (`TP=2`, `11×10` grid) | BFP8 weights + LoFi matmuls (blks `2..47`), HiFi2 bookends (`0,1,48,49`), BF16 residual stream, 8-link BFP8 AG+RS, **Partial L1-Pinned `addcmul_rmsnorm_tilerow` (`120/168` tiles = `1,493/1,507 KiB`)**, **Adaptive-K Sparse `HiFi2` FlashAttention-2** (`QK_SB=2×4`) + $O(N \log K)$ min-heap multi-ref router | `~10.8 GiB` (`18.4–19.0 GiB` FREE) | **`4.96–5.25 s/eval`** (`141f`) · **`9.25–9.48 s/eval`** (`243f`) | 1:1 native-crop parity vs `440.9 s` BF16 gold (`0` spikes) |
| **Card `TokenRefiner`** (`h6_stack_fast.py`) | **Cards 0+1** (`TP=2`) | BF16 `HiFi4 + fp32_dest_acc_en=True`, fixed power-of-2 bucketed `cu_window_seqlens` `(1024..16384)` -> `0 ms` per-prompt JIT + 16-entry BLAKE2b LRU | `~788 MiB` | **`22.8–50.7 ms`** (`fl2va`) · **`359.6 ms`** (`seq=10,306`, **`~70×`** vs Zen 3 CPU) | **`0.99997` PCC** vs FP32 CPU |
| **Video VAE Decoder** (`h7_vae_fast.py`) | **Cards 0+1** (`DP=2`) | Packed `vae_batch_z` `B=14` BFP8, `Conv3d`, custom `add_rmsnorm_bfp8` L1 fusion, FP64-folded `post_quant_conv`, async CPU-overlapped temporal stitch + `PAR-3RES` Audio VAE | resident | **`10.1–11.2 s`** (`141f`, incl. overlapped audio) · **`20.7 s`** (`243f`) | **`56.14 dB` PSNR** vs CPU |
| **Video VAE Encoder** (`h7_vae_enc_fast.py`) | **Cards 0+1** (`DP=2`) | `Conv3d`, overlapped wave staging, `IMAGE_BATCH_FRAMES=4` multi-ref image batching | resident | **`0.33 s`** (`28×1f`) · **`2.34 s`** (`232×1f`, `10.1 ms/tile`) · **`2.45 s`** (`12×17f`) | **`0.999979` PCC** vs CPU |
| **Qwen3-VL-32B Text/Vision Encoder** *(optional)* (`h3_qwen3vl_card2.py`) | **Card 2** (`TP=1`, optional — or CPU on 2-card rigs) | **Exact FP32 host-CPU ViT** (`PCC 0.999999`, `0` Card 2 DRAM, 64-entry BLAKE2b LRU) + **50L LM with all-50 Attention `BF16` + `HiFi4` LM/SDPA** + MLP `BF16` `(6, 43)` (`58.3 s` boot) | `~29.0 GiB` (`2.90 GiB` FREE idle · `2.01 GiB` peak `seq=10,306`) | **`0.55–0.63 s`** (`fl2va` cached) · **`1.15 s`** (`ref2va` cached) / **`4.42 s`** cold (`seq=1,767`) | **`PCC 0.99996`** single vid chunk (`37×` error cut vs on-card ViT) · **`0.99998`** text |

---

## Silicon-Verified Speed Progression (`1280×704`, 24fps + Stereo Audio, Seed `7919`)

All measurements taken on **2× Blackhole P150b (`110` active Tensix cores/card = `220` cores total, `fw 19.15.0.0`, `135 W` TDP cap → `1140 MHz` sustained `AICLK`, `55 °C`)** + optional Card 2 `p150a` for Qwen3-VL-32B:

| Profile / Tier | Workload & Sampler | Evals | Hot s/eval | **Total Wall** | Speedup vs Gold | 1:1 Visual Gate |
|---|---|---:|---:|---:|---:|---|
| `pristine_bf16` Gold | `fl2va` `141f`, `res_2m` 16st `eta=0.25`, APG `σ≥0.82` `stride=1` | 29 | `~13.9 s` | `440.2–440.9 s` (`7.35 min`) | `1.00×` | Pure BF16 reference master |
| `bfp8_fast` Dense `HiFi2` | `fl2va` `141f`, `res_2m` 16st `eta=0.25`, APG `σ≥0.82` `stride=1` | 29 | `9.88 s` | `354.6 s` (`5.91 min`) | `1.24×` | 100% dense `HiFi2` SDPA + L1 SRAM ops |
| `bfp8_turbo` Guided | `fl2va` `141f`, `res_2m` 12st `eta=0.25`, APG `σ≥0.82` `stride=2` | 19 | `9.0–9.2 s` | `215.4 s` (`3.59 min`) | `2.05×` | 64-aligned `LoFi` SDPA blks `8..41` |
| **`bfp8_sparse` v3.6 (4× P150 K4 Floor 6)** | **`fl2va` `141f`, `TP=4` Ring + `PIN_DB=168` + pre-faulted D2H + overlapped `stream-remux-av`** | **15** | **`2.27–2.31 s`** | **`42.93 s` hot (`43.41 s` E2E)** | **`10.27×`** | Face `42.93 s` (`0` spk), `243f` `161.37 s`; **`2.11×`** vs 3-card (`ref2va` B1 `60.26 s` / B2 `95.65 s` hot, `0%` clay; + `MiniMax-H3-Image` `1.19–7.66 s`) |
| `bfp8_sparse` v3.5 (4× P150 K4 Floor 5) | `fl2va` `141f`, `TP=4` Ring + `DP=4` VAE + Rust `h3_fast_media` + `150 W` TDP | 15 | `2.31–2.36 s` | `44.25–44.55 s` (`0.74 min`) | `9.90×–9.96×` | Face `44.25 s` (`SSIM=0.981`), Anime `44.55 s` (`SSIM=0.984`, `0` spk); `ref2va` B1 `80.9 s` / B2 `116.4 s` hot |
| **`bfp8_sparse` v3 (2×/3× P150)** | **`fl2va` `141f`, `res_2m` 10st `eta=0.25`, APG `cfg_v=1.6` `σ≥0.98` `stride=2`** | **15** | **`4.96–5.25 s`** | **`89.0–91.7 s` (`1.48–1.53 min`)** | **`4.80×–4.95×`** | Face `89.0 s` (`ewarp 0.00735`), Anime `90.2 s` (`0` phantom), Torches `91.7 s` (`0` spk) |
| **`bfp8_sparse` v3 `243f` (10.1 s)** | **`fl2va` `243f`, `res_2m` 10st `eta=0.25`, APG `σ≥0.98` `stride=2`** | **15** | **`9.25–9.48 s`** | **`166.1 s` (`2.77 min`)** | **`3.17×` (vs S2) / `~5.8×` (APG)** | `den 145.4 s`, `dec 20.7 s`, `shTail 0.958`, sharper than `526 s` BF16 gold at `f=242` |
| **`ref2va` B1 Multi-Ref + Blender** | **`4` imgs + `39f` Blender clay + `1` audio (`141f`, `S=50,842`)** | **15** | **`7.20–7.53 s`** | **`133.2 s` cold / `119.9 s` cached** | **`2.61×–2.90×`** | vs `348.2 s` gold: `0` spk, `ewarp 0.00666` (`-27.7%`), `0%` clay leakage |
| **`ref2va` B2 MAX-LOAD** | **`9` imgs + `3` vids (`39f+22f+22f`) + `3` audios (`141f`, `S=66,366`)** | **15** | **`10.45–10.94 s`** | **`185–189 s` cold / `169.3 s` cached** | — | 3-way parallel cond `21.0 s` cold / `8.0 s` prompt-edit / `0.94 s` cached; `0%` clay |

### Per-Op Silicon Utilization (`141f`, `S = 39,488`, 2× P150b @ `1140 MHz` `135 W` cap)

| 50-Block Stage | Time / Eval | Share | Sustained TFLOPS | % of `1140 MHz` FPU Peak |
|---|---:|---:|---:|---:|
| **Matmuls** (`46` LoFi + `4` HiFi2) | `2,237 ms` | `44.6%` | `650–766 TFLOPS` | **`63.3%–74.5%`** (`FC1` `74.5%`) |
| **Sparse SDPA** (`46` blks HiFi2) | `1,403 ms` | `28.0%` | `277 TFLOPS` | **`54.0%`** |
| **Dense SDPA** (`4` bookend blks) | `482 ms` | `9.6%` | `371 TFLOPS` | **`72.2%`** |
| **All Non-FPU Glue Combined** | `891 ms` | `17.8%` | — | `5.5%` 8-link CCL · `4.7%` QK/RoPE/v · `4.4%` L1 Norm · `1.8%` mods · `1.3%` router |

- **Whole-model achieved throughput:** **`416 TFLOPS`** (`208 TFLOPS/card`) = **`54.0%` precision-weighted MFU** of the zero-overhead 100%-FPU floor (`2.73 s/eval` @ `1140 MHz`). Python enqueue time (`0.356 s`) is 100% hidden behind `ttnn`'s async C++ command queue.

---

## Key Blackhole Engineering Innovations

1. **6 JIT-Compiled Blackhole C++ `ttnn.generic_op` Kernels** ([`tt_minimax_h3/h3_bh_kernels.py`](tt_minimax_h3/h3_bh_kernels.py)):
   - **`addcmul_rmsnorm_tilerow` (Partial L1-Pinning):** Under `l1_small_size=65536` (`1,506,816 B` L1 ceiling), pins `db[0..120)` in `cb_b` (`1,493,120 B`) and streams only `[120..168)` through an idle CB — cutting `db` DRAM reads **`-71.4%`** (`-14.6 to -24.6 GB/eval`) bit-identically (`dx=0, dh=0`) and directly recovering `AICLK` headroom under the `135 W` TDP cap.
   - **`topk_route_multiref_u32` (On-Device RISC-V Multi-Ref Router):** Replaces $O(N \cdot K)$ insertion scans with an **$O(N \log K)$ binary min-heap** + 110-core strided writer (`0.327 ms`), supporting `SPARSE_MAX_CHUNKS=1024`, 24 semantic segments, Hero `<Picture 1>` 4:1 priority + `TEXT_HEAD_FORCE_HERO=3`, time-aligned `<Video 1..3>` lookup + semantic Top-1, and 3D video temporal neighbors (`±1, ±3, ±4`).
   - **`sparse_sdpa_hifi2` (Adaptive-K Sparse FlashAttention-2):** Zero-copy odd-`S` `S_pad` `sdpa_standard_v2` (`HiFi2`) with per-(head, q-chunk) `windowed_narrowing`, Long-Seq Inner Bookends (`K=88` on blocks `1, 48` for `S >= 48k`), locked **`SPARSE_QK_SB_H=2, W=4`** stability invariant, `RLE_MIN_PAD_RUNS=16` `ProgramCache` guard, and 64-bit BLAKE2b `_stable_prog_hash`.
   - **`v_split_bfp8` (`V_SPLIT_CHUNK=8`)**, **`addcmul_tilerow`**, **`add_rmsnorm_bfp8`** (VAE L1 fusion), and **LoFi `pool_qk_256`**.
2. **Card `TP=2` BF16 `TokenRefiner`** (`h6_stack_fast.py`): Eliminates the Zen 3 EPYC BF16/FP32 bottleneck (`2.3–25 s` CPU → **`23–360 ms`** on Cards 0+1, `PCC 0.99997`) with fixed power-of-2 bucketed `cu_window_seqlens` (`0 ms` per-prompt JIT).
3. **Host / Accelerator Co-Design** (`comfyui/h3_3card_nodes.py`): 3-way parallel `ref2va` conditioning (Card 2 Qwen3-VL `||` Cards 0+1 `DP=2` batched Video VAE Enc `||` CPU Audio Enc), zero-DRAM host-RAM BLAKE2b LRU caches (`VIT_HOST_CACHE_MAX=64`, `REF_LATENT_CACHE_MAX_ITEMS=64`), zero-copy `_fast_both_fwd`, and EPYC OpenMP thread partitioning (`h6_server=8`, `Video stitch=6`, `Audio PAR-3RES=12`).
4. **Full Engineering Record & Verified Dead Ends:** See [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md) and [`docs/STEERING_24FPS_PLAYBOOK.md`](docs/STEERING_24FPS_PLAYBOOK.md).

---

## Quickstart

### 1. Prerequisites
- **Hardware:** **2× Tenstorrent Blackhole P150** linked via QSFP-DD (`MeshShape(1, 2)`), `1 GiB` hugepages (`>= 1 × 1 GiB` per card on `/dev/hugepages`), `64+ GiB` host RAM (`128 GiB` recommended if running Qwen3-VL on CPU). *(Optional: 3rd Blackhole P150 for resident Qwen3-VL-32B with `0 GiB` host RAM.)*
- **Verified Software Stack:**
  - Python **3.10**
  - `ttnn==0.81.1` wheel + unmodified [`tenstorrent/tt-metal`](https://github.com/tenstorrent/tt-metal) checked out at **`v0.81.1`**
  - CPU PyTorch (`torch==2.7.0+`), `safetensors`, `numpy<2`, `pillow`, `transformers`, `tokenizers`
  - ComfyUI with MiniMax H3 support + `RES4LYF` (`ClownSampler_Beta` `multistep/res_2m`, `eta=0.25`, `beta57`)
- **Model Weights (download separately — not redistributed here):**
  - `minimax_h3_fl2va_pruned_bf16.safetensors` (and optionally `minimax_h3_ref2va_pruned_bf16.safetensors`)
  - `minimax_h3_video_vae_fp16.safetensors` & `minimax_h3_audio_vae_fp16.safetensors`
  - `qwen3vl_32b_minimax_h3_bf16.safetensors`

### 2. Start the 2-Card Resident Inference Daemon (Cards 0+1)

```bash
export TT_METAL_HOME=/path/to/tt-metal   # v0.81.1 checkout
export TT_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=8

python tt_minimax_h3/h6_server_fast.py \
  --ckpt /path/to/minimax_h3_fl2va_pruned_bf16.safetensors \
  --vae-ckpt /path/to/minimax_h3_video_vae_fp16.safetensors \
  --profile bfp8_sparse \
  --sock /tmp/tt_minimax_h3_h6.sock \
  --ready /tmp/tt_minimax_h3_h6.ready
```

### 2b. Unified 4× Blackhole P150 K4 Ring Mode (`TP=4`, 11 Co-Resident Models)

On a **4× Blackhole P150 K4 Ring** rig (`TT_VISIBLE_DEVICES=0,1,2,3`), pass `--tp 4 --num-links 2 --qwen3vl-ckpt ... --qwen3vl-vit-device card` (and optionally `--flux3-model-dir ... --flux3-pup-dir ... --flux3-port 8199 --flux3-warmup`) to run all MiniMax H3 models + optional co-resident FLUX 3 2K & 9B PUP on **one unified `MeshDevice(1, 4)`** with `~11.0 GiB/card` free DRAM:

```bash
export TT_METAL_HOME=/path/to/tt-metal   # v0.81.1 checkout
export TT_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=8

python tt_minimax_h3/h6_server_fast.py \
  --ckpt /path/to/minimax_h3_fl2va_pruned_bf16.safetensors \
  --vae-ckpt /path/to/minimax_h3_video_vae_fp16.safetensors \
  --profile bfp8_sparse --oncard both --tp 4 --num-links 2 \
  --qwen3vl-ckpt /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --qwen3vl-port 8198 --qwen3vl-vit-device card \
  --sock /tmp/tt_minimax_h3_h6.sock \
  --ready /tmp/tt_minimax_h3_h6.ready
```

### 3. *(Optional)* Start the 3rd-Card Qwen3-VL-32B Encoder (Card 2, 3-Card Mode)

If you have a 3rd P150, run Qwen3-VL-32B resident on Card 2 (`58.3 s` boot, `~2.2 GiB` host RAM for exact FP32 CPU ViT + `2.90 GiB` free Card 2 DRAM with all-50 LM Attention `BF16` `HiFi4`, `0.55 s` `fl2va` cached; pass `--vit-device card --no-attn-bf16` for legacy 0-host-RAM on-card ViT):

```bash
export TT_VISIBLE_DEVICES=2
python tt_minimax_h3/h3_qwen3vl_card2.py \
  --ckpt /path/to/qwen3vl_32b_minimax_h3_bf16.safetensors \
  --tokenizer-dir /path/to/qwen25_tokenizer \
  --host 127.0.0.1 --port 8198
```

On a **2-card rig** (no Card 2), simply leave `card2_url` empty (`""` or `"cpu"`) in `TTMiniMaxH3StackLoader` and wire ComfyUI's stock `CLIPLoader` (`qwen3vl_32b_minimax_h3_bf16.safetensors`, type `minimax_h3`) into the conditioning node's `clip` input.

### 4. Install ComfyUI Custom Nodes & Templates

```bash
cp comfyui/h3_3card_nodes.py comfyui/h6_nodes.py /path/to/ComfyUI/custom_nodes/
cp -r comfyui/tt_minimax_h3 /path/to/ComfyUI/custom_nodes/
```

Restart ComfyUI and open **Workflow → Browse Templates → `tt_minimax_h3`**:
1. `01-H3-3Card-FL2VA-Sub90s-Cinema-APG.json` — Sub-90s Cinema Master I2V (`89–92 s` `141f`, `166 s` `243f`)
2. `02-H3-3Card-T2VA-Sub90s-Cinema-APG.json` — Sub-90s Text-to-Video + Synchronized Audio
3. `03-H3-3Card-Ref2VA-MultiRef-and-Blender.json` — Multi-Ref (`<=9` pics, `<=3` Blender/ref vids, `<=3` audios) + `5f` Look-Dev (`~20 s`)
4. `04-MASTER-FLUX3-4Ref-to-H3-Sub90s-APG.json` — 2-Stage Pipeline: [`tt-flux3-1p150`](https://github.com/TrevSpacer/tt-flux3-1p150) (`:8199`) → MiniMax H3 Sub-90s APG
5. `05-H3-Image-4K-16MP-T2I.json` — `MiniMax-H3-Image` 16 MP (`4096×4096`) T2I (`7.66 s` on 4× P150)
6. `06-H3-Image-1Ref-4K-Edit.json` — `MiniMax-H3-Image` 1-Ref 4K Edit (`9.36 s` on 4× P150)
7. `07-H3-Image-16Ref-MultiRef-Edit.json` — `MiniMax-H3-Image` Full 16-Ref Multi-Ref Edit
8. `08-MASTER-H3-Image-to-H3-Video.json` — Single-Stack H3-Family Pipeline: `MiniMax-H3-Image` → `MiniMax-H3-Video`

*(Optional multi-user sandboxed serving: run `tt_minimax_h3/h3_video_api.py` on `127.0.0.1:8197` and use `TTMiniMaxH3GenerateRemote` + `comfyui/tt_minimax_h3/remote_workflows/`.)*

### 5. Run Card-Free Unit, Rust & License Tests

```bash
pytest -q tests/
cargo test --manifest-path rust/h3_fast_media/Cargo.toml -- --test-threads=1
```

---

## Upstream Tenstorrent (`tt-metal`) Silicon Findings Included

1. **`sdpa_standard_v2` `fp32_dest_acc_en=False` subblock drift:** `1×8` QK subblocks accumulate `3.15M` prefix-sink drift over 50 blocks (causing green phantoms); `2×4` (`SPARSE_QK_SB_H=2, SPARSE_QK_SB_W=4`) restores bit-exact `0.0000` parity (`ALL/VID PCC = 1.0000000`).
2. **`ProgramCache` RLE args & hash safety:** Padding variable per-core RLE runtime args to `RLE_MIN_PAD_RUNS=16` prevents `TT_FATAL: Index N is larger than runtime args size N`, and 64-bit BLAKE2b `_stable_prog_hash(key)` prevents 32-bit salted hash collisions across `K_active`.
3. **2-card `FABRIC_1D` Line vs Ring CCL boundaries (`ttnn 0.81.1`):** `reduce_scatter_minimal_direct` is Ring-only (`TT_FATAL` on 2-card Line), `high_bw_all_gather` requires 2D mesh, and Galaxy `dim=3` strided matmul-CCLs do not match `dim=2` sequence-parallel `TP=2`.
4. **1 GiB hugepage binding (`KMD 2.13.1` + `IOMMU`):** UMD binds `1 × 1 GiB` per P150 via `/dev/hugepages` (`hugepages-1048576kB`) and ignores `2 MiB` `vm.nr_hugepages`.
5. **Qwen3-VL-32B ViT `rsqrt` amplification on Blackhole (`h3_qwen3vl_card2.py`):** High-gain ViT blocks (`blk 09 max_abs=493`, `blk 26 max_abs=11,064`) amplify `ttnn.layer_norm` FP32 `rsqrt` (`0.15%`) + `erf`/`tanh` GELU + pairwise BF16 `pos_embed` differences by `~100×`, flipping `L43` vision sinks on uniform `832×448` video chunks (`PCC 0.889`, `maxDiff 12,408`). Moving the 27-layer ViT to exact FP32 host CPU (`PCC 0.999999`, `64`-entry BLAKE2b LRU) frees `~2.46 GiB` Card 2 DRAM to promote all 50 LM attention projections (`w_qkv`, `w_o`) to `BF16` + `HiFi4` LM/SDPA (`Probe B PCC 0.889 → 0.99996`, `Probe A` video chunks `0.976–0.990 → 0.997–0.999`, boot `102.2 s → 58.3 s`, `2.01 GiB` peak DRAM free at `seq = 10,306`).

---

## License
- **This repository's code, kernels, servers, docs, workflows, and ComfyUI nodes:** [Apache License 2.0](LICENSE) (`Apache-2.0`, `Copyright 2026 TrevSpacer`).
- **Model weights:** Subject to upstream MiniMax and Qwen model licenses (not redistributed here). See [`NOTICE`](NOTICE).
