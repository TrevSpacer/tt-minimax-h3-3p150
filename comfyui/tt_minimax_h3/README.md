# ComfyUI Custom Node Pack — MiniMax H3 Blackhole P150 (`tt_minimax_h3`)

Ergonomic ComfyUI custom nodes and native Workflow Templates (`/workflow_templates`) for the 2× / 3× / 4× Blackhole P150 MiniMax H3 Video + MiniMax H3 Image runtime.

## Nodes (`Tenstorrent/MiniMaxH3`)

1. **`TTMiniMaxH3StackLoader`** — All-in-one loader replacing 8 raw plumbing nodes (`UNETLoader`, `MiniMaxH3TTCard`, `TTMiniMaxH3ProfileSwitch`, `MiniMaxH3SigmaShift`, Video+Audio `VAELoader`, `TTMiniMaxH3FastVAE`, optional `TTMiniMaxH3Qwen3VLCard2`).
   - Scopes `H3_BLOCK_WEIGHTS=skip` during load and caches the lightweight host shell (eliminates re-reading `36 GiB` of unused DiT weights under `--cache-none`).
   - Works on **2-card rigs** (`card2_url=""` or `"cpu"` with ComfyUI stock `CLIPLoader`), **3-card rigs**, and **4-card unified rigs** (`card2_url="http://127.0.0.1:8198"`).
   - Auto-verifies (and optionally auto-switches via `H3_CKPT_SWITCH_CMD`) `fl2va` vs `ref2va`, hot-switches precision profiles (default `bfp8_sparse`), and outputs `/32`-legal `width/height` plus `17k+5`-legal `length`.
2. **`TTMiniMaxH3PromptBuilder`** — Formats H3's structured multimodal schema (`integrated_multimodal_description`, mid-motion `0.00s` lead, `<Picture 1>` anchor prefix, optional Blender `<Video 1>` anti-clay guard, `overall_soundscape`, `non_diegetic_music`) and matched negative presets.
3. **`TTMiniMaxH3CinemaSampler`** — Packages locked 24fps pristine tiers (`beta57`, `ClownSampler_Beta multistep/res_2m eta=0.25`, `TTMiniMaxH3AVGuider` Draft default APG `10st σ>=0.98 stride=2` + selectable Final `16st σ>=0.00 stride=1`, `RandomNoise`) for direct wiring into `SamplerCustomAdvanced`.
4. **`TTMiniMaxH3ImageGenerate`** — Native `MiniMax-H3-Image` node targeting the co-resident `:8199` HTTP engine (`POST /v1/images/generations` and `POST /v1/images/edits`) with **up to 16 reference images** (`ref_image_1..16`), presets from `2048×1120` (2.3 MP) up to `4096×4096` (16 MP) / `5472×3072`, PDD step validation (`[1..12]`), and strict `http://`/`https://` URL validation.
5. **`TTMiniMaxH3GenerateRemote`** — Guarded HTTP client node (`H3_VIDEO_SERVER_URL`, default `http://127.0.0.1:8197`) for sandboxed or remote ComfyUI clients without direct card or checkpoint access. Submits validated jobs to `h3_video_api.py` and returns `(VIDEO, metrics_json)` directly into stock `SaveVideo`. `__init__.py` exports local stack nodes only when `h3_3card_nodes.py` is installed alongside it.

6. **`TTMiniMaxH3StackSwitch`** — Explicit status & idle-guarded stack switch node (`status`, `h3image`, `flux3`) calling `GET`/`POST http://127.0.0.1:8197/stack`.

## Idle-Guarded Stack Switching (`h3image <-> flux3`) & Operator Lock

- **Zero-edit auto-switch:** Before submitting to a local `:8199` endpoint, `TTMiniMaxH3ImageGenerate` probes `:8199/health` and automatically calls `POST http://127.0.0.1:8197/stack` (`{"stack": "h3image"}`) if FLUX 3 is active or `:8199` is down; `TTFlux3Generate` and `TTFlux3UpsamplePrompt` mirror the check (`{"stack": "flux3"}`). Remote URLs are never touched.
- **Safety & refusal codes:** `HTTP 409 Conflict` when `:8188`/`:8197`/`:8199` has an active render or switch in progress (local owner workflows present their `0600` loopback-only `X-H3-Owner-Token` + sole running `caller_prompt_id` to avoid self-deadlock), `HTTP 423 Locked` when pinned via `scripts/h3-stack.sh lock [reason]` (clear with `unlock`), and `HTTP 429 Too Many Requests` during the anti-thrash cooldown (`H3_STACK_SWITCH_COOLDOWN_S=60`).

## Built-In ComfyUI Templates

- **Direct-card templates (`example_workflows/`):**
  1. `01-H3-3Card-FL2VA-Sub90s-Cinema-APG.json` — Pristine I2V Cinema Master (`42.9 s` 4-card / `89–92 s` 3-card `141f`, `161 s` 4-card `243f`).
  2. `02-H3-3Card-T2VA-Sub90s-Cinema-APG.json` — Text-to-Video + Synchronized 32 kHz Stereo Audio.
  3. `03-H3-3Card-Ref2VA-MultiRef-and-Blender.json` — Multi-Ref (`<=9` pics, `<=3` Blender/ref vids, `<=3` audios; `60.3 s` B1 / `95.7 s` B2 4-card hot).
  4. `04-MASTER-FLUX3-4Ref-to-H3-Sub90s-APG.json` — 2-Stage Pipeline: FLUX 3 (`:8199`) → MiniMax H3 Video.
  5. `05-H3-Image-4K-16MP-T2I.json` — `MiniMax-H3-Image` 16 MP (`4096×4096`) Text-to-Image (`7.66 s` on 4× P150).
  6. `06-H3-Image-1Ref-4K-Edit.json` — `MiniMax-H3-Image` 1-Ref 4K Edit (`9.36 s` on 4× P150).
  7. `07-H3-Image-16Ref-MultiRef-Edit.json` — `MiniMax-H3-Image` Full 16-Ref Multi-Reference Edit (`2K` & `4K`).
  8. `08-MASTER-H3-Image-to-H3-Video.json` — Single-Stack H3-Family Pipeline: `MiniMax-H3-Image` → `MiniMax-H3-Video` (`0.00 s` stack switch).
- **Remote gateway templates (`remote_workflows/`):**
  1. `04-H3-3Card-FL2VA-Sub90s-Video.json`
  2. `05-H3-3Card-T2VA-Sub90s-Video.json`
  3. `06-H3-3Card-Ref2VA-MultiRef-and-Blender.json`
  4. `07-MASTER-FLUX3-to-H3-Sub90s-Video.json`

## Floor 13 ComfyUI Ergonomics & Lean Video VAE (`H3_VAE_WEIGHTS=skip`)

- **`TTMiniMaxH3ExtractFrame`** (exported on both local & remote ComfyUI): extracts the `last`, `first`, or `index` frame as `[1, H, W, C]` for one-wire shot-to-shot continuity into Shot 2's `first_frame` or `ref_image_1`.
- **`TTMiniMaxH3CinemaSampler` `quality_gate_retries`** (`0..3`, default `0`, appended at the end of `optional`): optional automatic seed-bump retry on `h3_frame_gate` / `h3_audio_gate` failure with 100% backward compatibility for existing workflow JSONs.
- **Lean Video VAE (`H3_VAE_WEIGHTS=skip`):** `TTMiniMaxH3StackLoader` automatically skips loading unused `~9.68 GiB` FP32 CPU Video VAE weights when `h6.ready` confirms `DP=4` on-card Video VAE (`13.61 -> 4.56 GiB` RSS), with lazy encoder hydration fallback for unsupported shapes.
