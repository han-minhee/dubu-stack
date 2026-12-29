# MAGI-2 Audio-Video Support

`dubu-stack` implements native CPU and CubeCL GPU support for **MAGI-2** (`sand-ai/MAGI-2`, 482B / ~27B active per token) and **MAGI-2-TurboVAED** (`sand-ai/MAGI-2-TurboVAED`, 80-tensor 3D Conv ResNet decoder, `~428 MB`), plus pinned catalog and workflow entries for `magi-2` and `magi-2-preview` (`Apache-2.0`).

## Architecture (`crates/dubu/src/models/diffusion/`)

- **`magi2.rs`**:
  - `Magi2Config` / `Magi2FullConfig`: parses both flat `sand-ai/MAGI-2/config.json` and nested `configs/magi2.json` (`40` layers, `hidden_size = 6144`, GQA `64` Q / `8` KV × `head_dim = 128`, `num_stream = 4`, `mm_layers = [0, 1, 38, 39]`, `moe_layers = [2..37]`, `16` MoE heads × `256` experts, `top_k = 8`, `route_scale = 5.16`).
  - **4-stream Manifold-Constrained Hyper-Connections (mHC)**: unscaled FP32 RMSNorm over `n * c`, linear projection + bias to `pre`/`post`/`res`, 20-iteration FP32 Sinkhorn-Knopp doubly stochastic projection (`softmax + 1e-12`, col-norm, row-norm).
  - **Attention**: modality-sorted `pre_norm`, `linear_g` (FP32 sigmoid output gate), `linear_qkv`, per-head `q_norm`/`k_norm`, 4-axis multimodal Fourier RoPE (hoisted `(s, c)` across all Q/KV heads for up to `64×` fewer `rope` reads), single-pass online-softmax GQA with cooperative `plane_sum` dot product and learned FP32 `sinks` (`sigmoid(lse - sinks)`), zero padding output for rows `>= valid`.
  - **MLP / Multi-Head MoE**: clamped `swiglu7(gate, up) = min(gate, 7) * sigmoid(1.702 * min(gate, 7)) * (clamp(up, -7, 7) + 1)`; dense SwiGLU7 MLP on `mm_layers`, and `split_linear -> 16-head Wave32-cooperative MoE (sigmoid router + expert_bias top-k, L1-normalized scores * route_scale) -> merge_linear` plus `shared_*` and per-modality `modality_*` experts on `moe_layers`.
  - **Speed quants & TeaCache**: `Magi2LinearMode::{F32, Fp8E4M3, W8A8Int8}` with bit-exact 2-op/byte FP8 E4M3FN -> `2^-8 * FP16` (`sc * 256.0` epilogue) and pure-`i32` `W8A8 INT8` (`LDK=80`, `20 KiB` LDS) RDNA HIPRTC `128×128` WMMA kernels, Wave32-cooperative FP8 E4M3 (`sc * 256`) and W8A8 INT8 (`i32` accumulate) MoE expert kernels (`magi2_moe_forward_{fp8,w8}`), plus `GpuMagi2Model::forward_with_teacache` reusing `teacache::TeaCacheHostState`.
  - **Adapters & schedule**: `PreAdapter` overwrites `hidden[:, :time_channel_dim]` with sinusoidal time features; `PostAdapter` runs unscaled RMSNorm + bias-free `final_linear_{video,audio}`; `Magi2Schedule` implements dual-shift CFG-free rectified flow (`steps = 16`, `video_shift = 7.0`, `audio_shift = 3.0`) and upstream `latent_lengths` (`25` / `12.5` fps, `44100/1024` audio latent fps).
  - **`Magi2WeightStore`**: sharded `model.safetensors.index.json` reader with release vs preview schema detection (`mhc_attn.proj.weight` vs `mhc_alpha_pre_attn`) and UMA / host RAM / SSD tiered MoE expert planning.
  - **Execution**: full CPU reference (`Magi2Model`) and CubeCL GPU engine (`GpuMagi2Model`) reusing `gpu_ops::GpuLinear`.

- **`magi2_turbovae.rs`**:
  - `Magi2TurboVaedConfig`: parses `sand-ai/MAGI-2-TurboVAED/config.json` (`[64, 128, 256, 512]` reversed inside decoder, `latent_channels = 48`, `first_chunk_size = 7`, `step_size = 7`, `use_unpatchify = true`).
  - Exact 48-channel Wan2.2 latent `mean`/`std` denormalization (`z = z * std + mean`).
  - Replicate temporal padding, zero spatial padding, `upsample3d` (`time_conv` + frame-0 drop on first chunk) and `upsample2d` (`spatio_only`), `is_upsampler_modified` ReLU-before-`conv1`, final channel RMSNorm (`eps = 1e-8`) + SiLU + `conv_out` (`64 -> 12`), and exact `2×2` unpatchify (`pw * p + ph`).
  - Full CPU reference (`Magi2TurboVaed`) and channel-last (`[B*T*H*W, C]`) CubeCL GPU decoder (`GpuMagi2TurboVaed`) with shared overlap-/pad-trimmed `decode_chunked_with_callback`. On RDNA HIP, dispatches direct implicit-GEMM WMMA kernels (`128×128`, `128×64`, `64×64`, zero `im2col` global memory, fused nearest-exact 2× upsample, fused `bias + residual_add`, warp-per-row FP16 `RMSNorm + SiLU/ReLU`) in `F16Packed`, `Fp8E4M3` (bit-exact `2^-8 * FP16` `sc * 256.0` decode), and `W8A8Int8` (`WmmaI8Ops` `i32` accumulate, `LDK=80`). Falls back to tiled `im2col + GEMM` on other backends (`GpuTurboVaedPrecision::{F32, F16Packed, Fp8E4M3, W8A8Int8}`) and a barrier-free 1D GEMM kernel on `backend_name == "cpu"`.

- **`magi2_earvae.rs`**:
  - `EarVaeConfig`: parses `earlab/EAR_VAE/config/model_config.json` (`44.1 kHz` stereo, `latent_dim = 64`, `channels = 128`, `c_mults = [1, 2, 4, 8, 16]`, `strides = [2, 4, 4, 4, 8]`, `hop_size = 1024`, 2-layer `ContinuousTransformer` with `dim_heads = 32`).
  - Exact 64-channel `MAGI2_AUDIO_LATENT_MEAN` / `MAGI2_AUDIO_LATENT_STD` constants plus `load_audio_latent_stats_safetensors`, pure-Rust `EarVaeDecoder::load_pyt` (STORE ZIP + Pickle v2), and PyTorch `weight_norm_combine`.
  - Full CPU reference (`EarVaeDecoder`) and CubeCL GPU stereo decoder (`GpuEarVaeDecoder`): denormalization -> `ContinuousTransformer` (bias-less `LayerNorm`, half-split `rotate_half` RoPE, bidirectional MHA, `x * silu(gate)` FFN) -> `OobleckDecoder` (`SnakeBeta`, `ConvTranspose1d` upsampling, dilated `ResidualUnit`s `1, 3, 9`).

- **`magi2_pipeline.rs`**:
  - Unified `Magi2AvDecoder` combining `MAGI-2-TurboVAED` (video) and `EAR_VAE-44k` (stereo audio) into `.decode(&Magi2AvLatents) -> Result<Magi2AvOutput>` and `.decode_streaming(&Magi2AvLatents, on_video_chunk) -> Result<Magi2AvStreamOutput>` (overlapping chunked video decode with `EAR_VAE-44k` audio decode via `std::thread::scope`, reporting `time_to_first_chunk_ms` and `overlap_saved_ms`).

## Quantization (`crates/dubu/src/quant/media.rs`)

`should_quantize_media_tensor` and `quantize_media_safetensors` support 3D MoE expert tensors (`W_gate_up`, `W_down`, `W_gate`, `W_up`) while preserving their 3D shapes and emitting per-row `weight_scale` (`[E, out, 1]` for `w8a8-int8-convrot` or scalar for `fp8-e4m3`) plus `comfy_quant` metadata. Sensitive MAGI-2 tensors stay unquantized (`mhc_*`, `router.*`, `expert_bias`, `sinks`, `linear_g`, `pre_adapter`, `post_adapter`, `final_linear*`, `moe_mlp.gate`, norms, embeddings, convolutions).

## Catalog & Workflows

- `catalog/media/models.json`: pins `magi-2` (`sand-ai/MAGI-2` 41 shards + `audio_latent_stats.safetensors` + `sand-ai/MAGI-2-TurboVAED` + `Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth` + `earlab/EAR_VAE/pretrained_weight/ear_vae_44k.pyt`) and `magi-2-preview` (`colinb83/MAGI-2-preview-NVFP4` single-file ComfyUI weight + refiner + `sand-ai/MAGI-2-preview` VAE/audio components).
- `catalog/media/speed-quants.json`: pins `magi-2-preview` NVFP4 (`colinb83/MAGI-2-preview-NVFP4`).
- `catalog/media/pipelines.json`: registers `magi2` and `magi2_preview`.
- `catalog/media/workflows/{magi2,magi2_preview}.json`: workflow templates for the media gateway.
- Community quantization references (non-pinned notes): `Alissonerdx/MAGI-2-ComfyUI` (`w4a8_sharded` 41 shards ~275 GB, `qtip_2bit_sharded` 38 shards ~137 GB), `mesmertech/MAGI-2-NVFP4` (41 shards ~272 GB).

## Verification

- Unit tests cover exact upstream `config.json` parsing (MAGI-2, TurboVAED & `EAR_VAE`), dual-shift schedule & `latent_lengths`, Sinkhorn-Knopp doubly stochastic property, SwiGLU7 clamping, weight store tier planning, `weight_norm` & `SnakeBeta`, `audio_latent_stats.safetensors` loading, synthetic MAGI-2 CPU-vs-GPU parity (`5.960e-7` HIP), synthetic TurboVAED chunked CPU-vs-GPU parity (`2.999e-7` HIP), synthetic `EAR_VAE` CPU-vs-GPU parity (`4.657e-9` HIP), and `quant::media` 3D MoE roundtrip + skip-list.
- Live `gpu02` (`gfx1151`, ROCm HIP, `21/21 PASS` in `207.30s`, `DUBU_REQUIRE_GPU_TESTS=1 DUBU_MAGI2_PROFILE=1`):
  - **`sand-ai/MAGI-2-TurboVAED`** (`80` tensors, `428,501,176` B):
    - `[1, 48, 2, 4, 4] -> [1, 3, 5, 64, 64]` (naive NCHW baseline `1049.5 ms`):
      - `F32` (`408.64 MB`, `im2col+GEMM`): `219.5 ms` (`4.78×` vs naive, `min = -0.2120`, `max = 0.2285`).
      - `F16Packed` (`204.34 MB`, `-50.0%` vs F32, WMMA): `41.5 ms` (`25.29×` vs naive, `max_abs_err = 0.000354`, `rel_l2 = 0.0008`).
      - `Fp8E4M3` (`102.24 MB`, `-75.0%` vs F32, WMMA `sc*256`): **`35.5 ms`** (`29.56×` vs naive, `max_abs_err = 0.021879`, `rel_l2 = 0.0957`).
      - `W8A8Int8` (`102.24 MB`, `-75.0%` vs F32, WMMA `i32` acc): **`32.5 ms`** (`32.29×` vs naive, `max_abs_err = 0.016108`, `rel_l2 = 0.0416`).
    - `[1, 48, 2, 16, 16] -> [1, 3, 5, 256, 256]` (`t=25` padded chunk):
      - `F32` (`408.64 MB`): `3398.3 ms` (`1.00×`).
      - `F16Packed` (`204.34 MB`, `-50.0%`): `455.4 ms` (`7.46×`, `max_abs_err = 0.000554`, `rel_l2 = 0.0004`, `min = -0.4233`, `max = 0.2330`).
      - `Fp8E4M3` (`102.24 MB`, `-75.0%`): **`409.1 ms`** (`8.31×`, `max_abs_err = 0.021830`, `rel_l2 = 0.0478`, `min = -0.4331`, `max = 0.2277`).
      - `W8A8Int8` (`102.24 MB`, `-75.0%`): `450.8 ms` (`7.54×`, `max_abs_err = 0.033075`, `rel_l2 = 0.0204`; beats `F16Packed` on `c=512` `up_block[0]` `67.3 ms` vs `93.8 ms`, limited by single-CTA `amax` reduction at `c=64/128`).
  - **`earlab/EAR_VAE`** (`ear_vae_44k.pyt`, `591,453,838` B + `audio_latent_stats.safetensors`, pure-Rust `.pyt` load `411.4 ms`):
    - `[1, 2, 1024]`: `decode = 159.8 ms`, `cpu_vs_gpu_diff = 3.278e-7` (`min = -0.1128`, `max = 0.0611`, `rms = 0.0351`).
    - `[1, 2, 8192]` (`0.186s` stereo 44.1 kHz): `cold = 77.8 ms` (`2.4×` real-time, `min = -0.0432`, `max = 0.0512`).
  - **`MAGI-2` DiT synthetic profiler** (`DUBU_MAGI2_PROFILE=1`):
    - Wave32 multi-head MoE (`rows=256, h=16, E=64, topk=8, dh=64, de=32`): `serial_1t = 163.30 ms` -> `F32 wave32 = 10.44 ms` (`15.65×`, `24.00 MB`) -> **`FP8 E4M3 (sc*256)` `3.02 ms`** (`6.50 MB`, `-72.9%`, `3.46×` vs F32-wave32, `rel_l2 = 0.0353`), **`W8A8 INT8 (i32 acc)` `2.82 ms`** (`6.50 MB`, `-72.9%`, `3.69×` vs F32-wave32, `rel_l2 = 0.0073`).
    - Single-pass online-softmax `Attn+Sinks` (`seq=256, Q=64, KV=8, hd=128`): `442.21 ms` -> **`13.29 ms`** (**`33.27×`**).
    - `mHC_pre` (`Shared pre_s`, `seq=256, n=4, C=32`): **`0.32 ms`**; hoisted `RoPE` (`seq=256, Q=64, hd=128`): **`0.132 ms`**; `SwiGLU7` (`rows=256, d=16384`): **`0.297 ms`**.
    - Production linear speed-quants:
      - `[512 × 6144 × 6144]`: `F32` `14.03 ms` (`2.76 TF`, `144.0 MB`) -> **`FP8 E4M3 (sc*256)` `2.35 ms`** (`16.41 TF`, `36.0 MB`, `5.96×`, `rel_l2 = 0.0020`), **`W8A8 INT8` `2.00 ms`** (`19.29 TF`, `36.0 MB`, `7.00×`, `rel_l2 = 0.0002`).
      - `[512 × 16384 × 6144]`: `F32` `34.19 ms` (`3.01 TF`, `384.0 MB`) -> **`FP8 E4M3 (sc*256)` `5.46 ms`** (`18.87 TF`, `96.1 MB`, `6.26×`, `rel_l2 = 0.0020`), **`W8A8 INT8` `4.58 ms`** (`22.50 TF`, `96.1 MB`, `7.46×`, `rel_l2 = 0.0002`).
  - **Unified `Magi2AvDecoder` live dual-checkpoint decode**:
    - Short (`v_frames=2 -> [1,3,5,256,256]`, `a_frames=8 -> [1,2,8192]`): `video = 454.6 ms` + `audio = 77.8 ms` = `532.4 ms` total (synthetic AV parity: `video_diff = 1.043e-7`, `audio_diff = 4.191e-9`).
    - Chunked streaming AV (`v_frames=9 -> 33` pixel frames across `2` chunks `[25, 8]`, `a_frames=16 -> 16,384` stereo @ `44.1 kHz`; synthetic 3-chunk parity `cpu_err = 0.00e0, gpu_v_err = 1.56e-7, gpu_a_err = 3.26e-9`):
      - `F16Packed`: `v_ms = 1325.8`, `ttfc_ms = 678.0`, `a_ms = 188.4`, `wall_ms = 1325.9`, **`overlap_saved_ms = 188.3`** (audio fully overlapped).
      - `Fp8E4M3`: **`v_ms = 1177.3`** (`-11.2%` vs `F16Packed`), **`ttfc_ms = 619.9`**, `a_ms = 189.4`, **`wall_ms = 1177.4`**, **`overlap_saved_ms = 189.3`** (audio fully overlapped).
