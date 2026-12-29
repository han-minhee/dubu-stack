# MAGI-2 Audio-Video Support

`dubu-stack` implements native CPU and CubeCL GPU support for **MAGI-2** (`sand-ai/MAGI-2`, 482B / ~27B active per token) and **MAGI-2-TurboVAED** (`sand-ai/MAGI-2-TurboVAED`, 80-tensor 3D Conv ResNet decoder, `~428 MB`), plus pinned catalog and workflow entries for `magi-2` and `magi-2-preview` (`Apache-2.0`).

## Architecture (`crates/dubu/src/models/diffusion/`)

- **`magi2.rs`**:
  - `Magi2Config` / `Magi2FullConfig`: parses both flat `sand-ai/MAGI-2/config.json` and nested `configs/magi2.json` (`40` layers, `hidden_size = 6144`, GQA `64` Q / `8` KV × `head_dim = 128`, `num_stream = 4`, `mm_layers = [0, 1, 38, 39]`, `moe_layers = [2..37]`, `16` MoE heads × `256` experts, `top_k = 8`, `route_scale = 5.16`).
  - **4-stream Manifold-Constrained Hyper-Connections (mHC)**: unscaled FP32 RMSNorm over `n * c`, linear projection + bias to `pre`/`post`/`res`, 20-iteration FP32 Sinkhorn-Knopp doubly stochastic projection (`softmax + 1e-12`, col-norm, row-norm).
  - **Attention**: modality-sorted `pre_norm`, `linear_g` (FP32 sigmoid output gate), `linear_qkv`, per-head `q_norm`/`k_norm`, 4-axis multimodal Fourier RoPE (raw text position + centered/rescaled `(t, h, w)`), GQA softmax with learned FP32 `sinks` (`sigmoid(lse - sinks)`), zero padding output for rows `>= valid`.
  - **MLP / Multi-Head MoE**: clamped `swiglu7(gate, up) = min(gate, 7) * sigmoid(1.702 * min(gate, 7)) * (clamp(up, -7, 7) + 1)`; dense SwiGLU7 MLP on `mm_layers`, and `split_linear -> 16-head MoE (sigmoid router + expert_bias top-k, L1-normalized scores * route_scale) -> merge_linear` plus `shared_*` and per-modality `modality_*` experts on `moe_layers`.
  - **Adapters & schedule**: `PreAdapter` overwrites `hidden[:, :time_channel_dim]` with sinusoidal time features; `PostAdapter` runs unscaled RMSNorm + bias-free `final_linear_{video,audio}`; `Magi2Schedule` implements dual-shift CFG-free rectified flow (`steps = 16`, `video_shift = 7.0`, `audio_shift = 3.0`) and upstream `latent_lengths` (`25` / `12.5` fps, `44100/1024` audio latent fps).
  - **`Magi2WeightStore`**: sharded `model.safetensors.index.json` reader with release vs preview schema detection (`mhc_attn.proj.weight` vs `mhc_alpha_pre_attn`) and UMA / host RAM / SSD tiered MoE expert planning.
  - **Execution**: full CPU reference (`Magi2Model`) and CubeCL GPU engine (`GpuMagi2Model`) reusing `gpu_ops::GpuLinear`.

- **`magi2_turbovae.rs`**:
  - `Magi2TurboVaedConfig`: parses `sand-ai/MAGI-2-TurboVAED/config.json` (`[64, 128, 256, 512]` reversed inside decoder, `latent_channels = 48`, `first_chunk_size = 7`, `step_size = 7`, `use_unpatchify = true`).
  - Exact 48-channel Wan2.2 latent `mean`/`std` denormalization (`z = z * std + mean`).
  - Replicate temporal padding, zero spatial padding, `upsample3d` (`time_conv` + frame-0 drop on first chunk) and `upsample2d` (`spatio_only`), `is_upsampler_modified` ReLU-before-`conv1`, final channel RMSNorm (`eps = 1e-8`) + SiLU + `conv_out` (`64 -> 12`), and exact `2×2` unpatchify (`pw * p + ph`).
  - Full CPU reference (`Magi2TurboVaed`) and CubeCL GPU decoder (`GpuMagi2TurboVaed`).

## Quantization (`crates/dubu/src/quant/media.rs`)

`should_quantize_media_tensor` and `quantize_media_safetensors` support 3D MoE expert tensors (`W_gate_up`, `W_down`, `W_gate`, `W_up`) while preserving their 3D shapes and emitting per-row `weight_scale` (`[E, out, 1]` for `w8a8-int8-convrot` or scalar for `fp8-e4m3`) plus `comfy_quant` metadata. Sensitive MAGI-2 tensors stay unquantized (`mhc_*`, `router.*`, `expert_bias`, `sinks`, `linear_g`, `pre_adapter`, `post_adapter`, `final_linear*`, `moe_mlp.gate`, norms, embeddings, convolutions).

## Catalog & Workflows

- `catalog/media/models.json`: pins `magi-2` (`sand-ai/MAGI-2` 41 shards + `audio_latent_stats.safetensors` + `sand-ai/MAGI-2-TurboVAED` + `Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth` + `earlab/EAR_VAE/pretrained_weight/ear_vae_44k.pyt`) and `magi-2-preview` (`colinb83/MAGI-2-preview-NVFP4` single-file ComfyUI weight + refiner + `sand-ai/MAGI-2-preview` VAE/audio components).
- `catalog/media/speed-quants.json`: pins `magi-2-preview` NVFP4 (`colinb83/MAGI-2-preview-NVFP4`).
- `catalog/media/pipelines.json`: registers `magi2` and `magi2_preview`.
- `catalog/media/workflows/{magi2,magi2_preview}.json`: workflow templates for the media gateway.
- Community quantization references (non-pinned notes): `Alissonerdx/MAGI-2-ComfyUI` (`w4a8_sharded` 41 shards ~275 GB, `qtip_2bit_sharded` 38 shards ~137 GB), `mesmertech/MAGI-2-NVFP4` (41 shards ~272 GB).

## Verification

- Unit tests cover exact upstream `config.json` parsing (MAGI-2 & TurboVAED), dual-shift schedule & `latent_lengths`, Sinkhorn-Knopp doubly stochastic property, SwiGLU7 clamping, weight store tier planning, synthetic MAGI-2 CPU-vs-GPU parity, synthetic TurboVAED chunked CPU-vs-GPU parity, and `quant::media` 3D MoE roundtrip + skip-list.
- Live GPU validation against `sand-ai/MAGI-2-TurboVAED` runs when `DUBU_MAGI2_TURBOVAE_DIR` points to a local staged directory with `config.json` and `model.safetensors`.
