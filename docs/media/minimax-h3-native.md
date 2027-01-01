# MiniMax H3 Integration (Media Gateway + Native DiT & ViT VAE)

`dubu-stack` connects MiniMax H3 through two complementary paths:

## 1. Ready-to-run ComfyUI gateway (`dubu-server::media`)

- **`minimax-h3-image`** (`catalog/media/workflows/minimax_h3_edit.json`):
  - Supports multi-reference conditioning (`kind`: `"edit"`, `"reference"`, or `"multiview"`) with `0..=16` images via `references_b64` (wired to `images.image_1`..`images.image_16`, referenced as `<Picture N>` in prompts).
  - Existing `"cover"` and `"portrait"` workflows stay unchanged.
  - Accepts any multiple-of-32 resolution in `512..=2048`.
- **`minimax-h3-video`** (`catalog/media/workflows/minimax_h3_video.json`):
  - Supports closed-loop FL2VA turntable generation via `first_frame_b64` (or `reference_b64`) and `last_frame_b64`.
  - Adds square resolutions (`768x768`, `1024x1024`) alongside widescreen/portrait presets.
  - Supports `generate_audio: false` and the `fl2v-turbo-4step` LoRA (`"loras": [{"name": "fl2v-turbo-4step"}]`) for fast 360° orbits.

This powers the end-to-end 3D asset workflow in [`dubu-kimchi`](https://github.com/han-minhee/dubu-kimchi) (`dubu-kimchi 3d` and its **3D** WebUI workspace: concept → clay base mesh, depth, normal → 360° FL2VA turntable → 24 views → mesh reconstruction → UV & texture baking).

## 2. Native MiniMax H3 Engine (`dubu::research::models::diffusion`)

To keep the standalone `dubu` inference facade minimal (`scripts/check-api.py`), the native diffusion engine lives under `crates/dubu/src/models/diffusion/` and is exposed via `dubu::research::models::diffusion` and `dubu::tooling::models::diffusion`.

Verified checkpoint dimensions (from `MiniMax-H3-Image-Pruned-Q4_K_M.gguf`, `minimax_h3_fl2va_pruned_int8_convrot.safetensors`, and `minimax_h3_image_vae_fp16.safetensors`):

- **DiT backbone**: `50` transformer blocks (`blocks.0..49`), `hidden_size = 5376`, `num_heads = 56`, `head_dim = 128` (`attn_dim = 7168`), SwiGLU `mlp_hidden = 14336`, `condition_dim = 5120` (Qwen3-VL-32B layer 50), `2` token-refiner blocks, `adaln_t_table = [1025, 8]`, `rope.inv_freq = [16]`.
- **Distilled 6-step PDD sigmas** (parsed from GGUF `config` KV): `[1.0, 0.9675237, 0.8875485, 0.75, 0.5327739, 0.23200887, 0.0]`.
- **Image ViT VAE decoder**: `post_quant_conv = [24, 24, 1, 1]`, `decoder.x_embedder = [1024, 24]`, `decoder.register_tokens = [1, 4, 1024]`, `24` ViT blocks (`dim = 1024`, LayerScale `scale1/scale2`), `decoder.proj_out = [768, 1024]` (`3 × 16 × 16` RGB patch).

Modules:

- `mod.rs`: `DiffusionModality`, `LatentShape`, `RectifiedFlowSchedule`, and `DiffusionBackend`.
- `minimax_h3.rs`: `MiniMaxH3DitConfig` (`image_33b`, `video_fl2va_33b`, `tiny_for_test`), `MiniMaxH3ConditioningPlan` (3D RoPE `(t, y, x)` + staged UMA memory plan), `MiniMaxH3WeightManifest::inspect_dir` (header-only GGUF/safetensors inspection with `detected_blocks` and `pdd_sigmas`), and `MiniMaxH3HostReferenceDenoiser`.
- `minimax_h3_ops.rs`: host-executable `MiniMaxH3DitModel` (`LinearLayer`, `rms_norm`, `lookup_adaln_embedding`, `apply_3d_rope`, `single_stream_attention`, `swiglu_mlp`, token refiner, AdaLN-Zero blocks, patchify/unpatchify, and `DiffusionBackend` impl).
- `minimax_h3_vae.rs`: `MiniMaxH3ImageVae` safetensors header validator, `F32`/`F16`/`BF16` loader, and 2D ViT RGB decoder.
- **Native CubeCL GPU engines** (zero-PyTorch, verified on ROCm HIP & WGPU):
  - `gpu_ops/`: shared GPU AdaLN / LayerNorm / RMSNorm modulation, 3D/2D RoPE, FP8/W8A8, safetensors I/O, HIPRTC, and DiT attention kernels.
  - `minimax_h3_gpu.rs`: native GPU MiniMax-H3 DiT denoiser (wired into `models/npu_bridge/diffusion.rs`).
  - `flux3_klein.rs`: native GPU `FLUX.3-Klein` dual-stream + single-stream DiT engine (wired into `models/npu_bridge/diffusion.rs`).
  - `krea2_turbo.rs`: native GPU `Krea 2 Turbo` GQA DiT engine (wired into `models/npu_bridge/diffusion.rs`).
