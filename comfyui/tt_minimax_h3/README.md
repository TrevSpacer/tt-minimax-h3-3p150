# ComfyUI Custom Node Pack — MiniMax H3 Blackhole P150 (`tt_minimax_h3`)

Ergonomic ComfyUI custom nodes and native Workflow Templates (`/workflow_templates`) for the 2× (or 3×) Blackhole P150 MiniMax H3 v3 runtime.

## Nodes (`Tenstorrent/MiniMaxH3`)

1. **`TTMiniMaxH3StackLoader`** — All-in-one loader replacing 8 raw plumbing nodes (`UNETLoader`, `MiniMaxH3TTCard`, `TTMiniMaxH3ProfileSwitch`, `MiniMaxH3SigmaShift`, Video+Audio `VAELoader`, `TTMiniMaxH3FastVAE`, optional `TTMiniMaxH3Qwen3VLCard2`).
   - Scopes `H3_BLOCK_WEIGHTS=skip` during load and caches the lightweight host shell (eliminates re-reading `36 GiB` of unused DiT weights under `--cache-none`).
   - Works on **2-card rigs** (set `card2_url` to `""` or `"cpu"` and wire ComfyUI's stock `CLIPLoader` into the conditioning node) and **3-card rigs** (`card2_url="http://127.0.0.1:8198"`).
   - Auto-verifies (and optionally auto-switches via `H3_CKPT_SWITCH_CMD`) `fl2va` vs `ref2va`, hot-switches precision profiles (default `bfp8_sparse` v3), and outputs `/32`-legal `width/height` plus `17k+5`-legal `length`.
2. **`TTMiniMaxH3PromptBuilder`** — Formats H3's structured multimodal schema (`integrated_multimodal_description`, mid-motion `0.00s` lead, `<Picture 1>` anchor prefix, optional Blender `<Video 1>` anti-clay guard, `overall_soundscape`, `non_diegetic_music`) and matched negative presets.
3. **`TTMiniMaxH3CinemaSampler`** — Packages locked 24fps v3 tiers (`beta57`, `ClownSampler_Beta multistep/res_2m eta=0.25`, `TTMiniMaxH3AVGuider` APG `σ>=0.98 stride=2`, `RandomNoise`) for direct wiring into `SamplerCustomAdvanced`.
4. **`TTMiniMaxH3GenerateRemote`** — Guarded HTTP client node (`H3_VIDEO_SERVER_URL`, default `http://127.0.0.1:8197`) for sandboxed or remote ComfyUI clients without direct card or checkpoint access. Submits validated jobs to `h3_video_api.py` and returns `(VIDEO, metrics_json)` directly into stock `SaveVideo`. `__init__.py` exports local stack nodes only when `h3_3card_nodes.py` is installed alongside it.

## Built-In ComfyUI Templates

- **Direct-card templates (`example_workflows/`):**
  1. `01-H3-3Card-FL2VA-Sub90s-Cinema-APG.json` — Sub-90s Cinema Master I2V (`89–92 s` `141f`, `166 s` `243f`).
  2. `02-H3-3Card-T2VA-Sub90s-Cinema-APG.json` — Sub-90s Text-to-Video + Synchronized Audio.
  3. `03-H3-3Card-Ref2VA-MultiRef-and-Blender.json` — Multi-Ref (`<=9` pics, `<=3` Blender/ref vids, `<=3` audios) + `5f` Look-Dev (`~20 s`).
  4. `04-MASTER-FLUX3-4Ref-to-H3-Sub90s-APG.json` — 2-Stage Pipeline: `tt-flux3-1p150` (`:8199`) → MiniMax H3 Sub-90s APG.
- **Remote gateway templates (`remote_workflows/`):**
  1. `04-H3-3Card-FL2VA-Sub90s-Video.json`
  2. `05-H3-3Card-T2VA-Sub90s-Video.json`
  3. `06-H3-3Card-Ref2VA-MultiRef-and-Blender.json`
  4. `07-MASTER-FLUX3-to-H3-Sub90s-Video.json`
