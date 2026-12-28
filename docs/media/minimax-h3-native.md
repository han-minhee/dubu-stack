# MiniMax H3 Integration (Media Gateway + Native DiT Scaffold)

`dubu-stack` connects MiniMax H3 through two complementary paths:

## 1. Ready-to-run ComfyUI gateway (`dubu-server::media`)

- **`minimax-h3-image`** (`catalog/media/workflows/minimax_h3_edit.json`):
  - Supports multi-reference conditioning (`kind`: `"edit"`, `"reference"`, or `"multiview"`) with `0..=16` images via `references_b64` (wired to `images.image_1`..`images.image_16`, referenced as `<Picture N>` in prompts).
  - Existing `"cover"` and `"portrait"` workflows stay unchanged.
  - Accepts any multiple-of-32 resolution in `512..=2048`.
- **`minimax-h3-video`** (`catalog/media/workflows/minimax_h3_video.json`):
  - Supports closed-loop FL2VA turntable generation via `first_frame_b64` (or `reference_b64`) and `last_frame_b64`.
  - Adds square resolutions (`768x768`, `1024x1024`) alongside widescreen/portrait presets.
  - Supports `generate_audio: false` and the `fl2v-turbo-4step` LoRA for fast 360° orbits.

This powers the end-to-end 3D asset workflow in `dubu-3d` (concept → clay base mesh, depth, normal → 360° FL2VA turntable → 24 views → mesh reconstruction → UV & texture baking).

## 2. Native DiT scaffold (`dubu::research::models::diffusion::minimax_h3`)

To keep the standalone `dubu` inference facade minimal (`scripts/check-api.py`), the native diffusion scaffold lives under `crates/dubu/src/models/diffusion/` and is exposed via `dubu::research::models::diffusion` and `dubu::tooling::models::diffusion`:

- `DiffusionModality`, `LatentShape`, `RectifiedFlowSchedule`, and `DiffusionBackend` (`mod.rs`).
- `MiniMaxH3DitConfig` presets (`image_33b`, `video_fl2va_33b`).
- `MiniMaxH3ConditioningPlan`: packed sequence layout, 3D multimodal RoPE coordinate grid `(t, y, x)` across text + `<Picture N>` reference patches + target latent patches, and staged UMA working-set sizing:
  1. Stage 1: Qwen3-VL-32B layer-50 conditioning encode
  2. Stage 2: Dense single-stream DiT Rectified Flow denoising
  3. Stage 3: 24-channel ViT / video (+ optional audio) VAE decode
- `MiniMaxH3WeightManifest::inspect_dir`: header-only inspection of GGUF and safetensors checkpoints matching `catalog/media/models.json`.
- `MiniMaxH3HostReferenceDenoiser`: deterministic CPU reference implementation verifying the Euler Rectified Flow loop before CubeCL DiT GPU kernels are implemented.
