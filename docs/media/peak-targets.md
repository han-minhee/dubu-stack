# Media (Image & Video) Peak Performance Targets

This document tracks theoretical physics ceilings and reachable targets for dubu-stack's image and video models (`catalog/media/models.json`), complementing the LLM ceilings in [`docs/engine/peak-targets.md`](../engine/peak-targets.md).

## 1. Hardware Ceilings

| Host / Backend | Theoretical Peak | Measured / Practical Ceiling | Notes |
| --- | ---: | ---: | --- |
| Strix Halo `gfx1151` (`1 node`) | `256 GB/s` BW · `~59 TFLOPS` FP16 WMMA | `238.1 GB/s` STREAM · `28–35 TFLOPS` sustained Q8/FP16 WMMA | Compute-bound for DiT (`> 247.8 FLOP/byte` ridge point) |
| 2× Strix Halo `gfx1151` (2 nodes, `usb4-rdma`) | `512 GB/s` BW · `~118 TFLOPS` FP16 WMMA | `476.2 GB/s` STREAM · `56–70 TFLOPS` eff. (Ulysses/Ring/CFG-parallel) | `~45–65 µs` min AR latency |
| Apple M4 24 GiB (`metal-native`) | `120 GB/s` BW · `~4.6 TFLOPS` FP16 | `108.1 GB/s` STREAM · `~2.5–3.5 TFLOPS` eff. | `20.40 GiB` max allocatable |
| Adreno X2-90 (`wgpu`) | `228 GB/s` BW | `113.1 GB/s` Read / `152.1 GB/s` Copy | `32,768 B` shared-memory limit |

Unlike autoregressive LLM decode (`B = 1`, heavily memory-bandwidth bound), Diffusion Transformer (DiT) denoising runs with sequence length `M = 4,096..32,768+` and is **heavily compute-bound** (`> 7,000 FLOP/byte` for `flux-3-image-klein` at `1024×1024`).

## 2. Model Roofline Targets

### `flux-3-image-klein` (`f3-image-small`, `1024×1024`, 15 steps)

Verified from pinned `flux-3-image-klein-Q8_0.gguf` (`sha256: af562de40a975439a0f55340221bf48c951e2fc5ad0e11df0bdd73c8091eefcf`, `6,092,755,872` bytes, `359` tensors: `259 Q8_0`, `86 F32`, `14 BF16`):

- Architecture: `hidden_size = 3072`, `heads = 24`, `head_dim = 128`, `mlp_dim = 9216`, `context_dim = 20480`, `channels = 128`, `depth = 5` dual-mode blocks (`image` + `txt`), `single_depth = 28` single-stream blocks, `flow_map = true` (`ref_time_in`).
- Tokens at `1024×1024` (16× Flux2 VAE downsample, `M_img = 4096`, `M_txt = 256`, `M_all = 4352`):
  - Dual-block GEMM: `5.339 TFLOP` · Dual-block Attention: `1.164 TFLOP`
  - Single-block GEMM: `29.899 TFLOP` · Single-block Attention: `6.517 TFLOP`
  - **Total per step**: `42.919 TFLOP` (`82.1%` GEMM, `17.9%` Attention)
  - **Total 15 steps**: `643.78 TFLOP`
  - **Weight read floor**: `6.09 GB / 238.1 GB/s = 25.6 ms/step` (`7,044 FLOP/byte`, **28× compute-bound**)

| Metric (15 steps, denoise only) | 1× Strix Halo `gfx1151` | 2× Strix Halo (`usb4-rdma`) |
| --- | ---: | ---: |
| Physics ceiling (`59` / `118 TFLOPS`) | `10.91 s` (`0.73 s/step`) | `5.46 s` (`0.36 s/step`) |
| Reachable target (`28–35` / `56–70 TFLOPS`) | `18.4–23.0 s` (`1.23–1.53 s/step`) | `9.2–11.5 s` (`0.61–0.77 s/step`) |

### `krea-2-turbo-bf16` (`1024×1024`, 8 steps)

Verified from pinned `krea2_turbo_bf16.safetensors` (`sha256: 78bbf8f4165eda19cea3cb06c78089221932a39e2eed8af9da741f942c47ffb3`, `26,283,332,608` bytes, `430` tensors: `256 BF16`, `174 F32`):

- Architecture: `28` DiT blocks (`blocks.0..27`) + `2` `txtfusion.refiner_blocks`, `hidden_size = 6144`, GQA `48` Q heads / `12` KV heads (`head_dim = 128`, `wk/wv = [1536, 6144]`), gated attention output (`attn.gate = [6144, 6144]`), SwiGLU MLP (`gate/up = [16384, 6144]`, `down = [6144, 16384]`), `mod.lin = [36864]` F32, `qknorm` `128` F32, `txt_dim = 2560` (`qwen3vl_4b_bf16`).
- Tokens at `1024×1024` (8× VAE + `patch_size = 2`, `M_img = 4096`, `M_txt = 256`, `M_all = 4352`):
  - Per-step GEMM: `105.798 TFLOP` (`89.0%`) · Attention: `13.033 TFLOP` (`11.0%`)
  - **Total per step**: `118.831 TFLOP` · **Total 8 steps**: `950.65 TFLOP`
  - **Arithmetic intensity**: `4,521 FLOP/byte` (**18× compute-bound**)

| Metric (8 steps, denoise only) | 1× Strix Halo `gfx1151` | 2× Strix Halo (`usb4-rdma`) |
| --- | ---: | ---: |
| Physics ceiling (`59` / `118 TFLOPS`) | `16.11 s` (`2.01 s/step`) | `8.06 s` (`1.01 s/step`) |
| Reachable target (`28–35` / `56–70 TFLOPS`) | `27.2–34.0 s` (`3.40–4.24 s/step`) | `13.6–17.0 s` (`1.70–2.12 s/step`) |

### `ltx-2.5-distilled` (`AVTransformer3DModel`, 8 steps)

Verified from pinned `ltx-2.5-22b-distilled-Q4_K_M.gguf` (`sha256: ba40d53770314e69e88361661e55c6cc3b12a363646ba2ea53c8bcd459b66747`, `13,584,703,872` bytes, `4,349` tensors: `2,577 F32`, `332 BF16`, `1,216 Q4_K`, `224 Q6_K`):

- Architecture: `48` `transformer_blocks`, video `hidden = 4096` (`32` heads × `128`, `ff = 16384` `gelu-approximate`, `qk_norm = rms_norm`, gated attn `to_gate_logits`), audio `hidden = 2048` (`32` heads × `64`, `ff = 8192`), bidirectional `audio_to_video_attn` + `video_to_audio_attn`, `caption_channels = 3840` (`gemma4-12b-ltx-v1`), `8` connector layers, `rope_type = split`, `apply_gated_attention = true`.
- Weight read floor: `13.58 GB / 238.1 GB/s = 57.1 ms/step`.
- Latent shapes (8× temporal × 32× spatial VAE, ~25 Hz audio, `M_txt = 256`):
  - `1280×736×121` (5 s @ 24 fps, `T=16, H=23, W=40`, `M_vid = 14,720`, `M_aud = 126`): `381.276 TF` GEMM (`68.6%`) + `174.844 TF` Attn (`31.4%`, `170.403 TF` video self-attn) = **`556.119 TF/step`**, **`4,448.96 TF`** (8 steps), `AI = 40,937 FLOP/B` (**165× compute-bound**).
  - `768×512×97` (4 s @ 24 fps, `T=13, H=16, W=24`, `M_vid = 4,992`, `M_aud = 101`): `130.406 TF` GEMM (`86.1%`) + `21.014 TF` Attn (`13.9%`, `19.598 TF` video self-attn) = **`151.419 TF/step`**, **`1,211.35 TF`** (8 steps), `AI = 11,146 FLOP/B` (**45× compute-bound**).

| Workload (8 steps, denoise only) | 1× Strix Halo `gfx1151` (physics / reachable) | 2× Strix Halo `usb4-rdma` (physics / reachable) |
| --- | ---: | ---: |
| `1280×736×121` (5 s @ 24 fps) | `75.41 s` / `127.1–158.9 s` (`15.9–19.9 s/it`) | `37.70 s` / `63.6–79.4 s` (`7.9–9.9 s/it`) |
| `768×512×97` (4 s @ 24 fps) | `20.53 s` / `34.6–43.3 s` (`4.3–5.4 s/it`) | `10.27 s` / `17.3–21.6 s` (`2.2–2.7 s/it`) |

### `wan2.2-ti2v-5b` (`F16`, 30 blocks)

Verified from staged `wan2.2_ti2v_5B_fp16.safetensors` (`sha256: 456f901338bd9eadbded3828b819109a9b68e8a525ca5cf8d0049a69fcfeca1e`, `9,999,658,848` bytes, `825` F16 tensors):

- Architecture: `30` DiT blocks, `hidden = 3072` (`24` heads × `128`), `ffn = 14336` (GELU MLP), self-attention + cross-attention (`M_txt = 256`), `1×2×2` patchify over `4×` temporal × `16×` spatial VAE (`wan2.2_vae.safetensors`).
- `1280×704×121` (5 s @ 24 fps, `T=31, H=22, W=40`, `M = 27,280`): `237.14 TF` GEMM + `276.92 TF` Attn = **`514.06 TF/step`**, `AI = 51,406 FLOP/B` (**207× compute-bound**).
  - 20 steps (`10,281.1 TF`): physics `174.3 s`, reachable (`28–35 TF`) **`293.7–367.2 s`**.
  - 50 steps (`25,702.8 TF`): physics `435.6 s`, reachable (`28–35 TF`) **`734.4–918.0 s`**.
- `832×480×81` (3.4 s @ 24 fps, `T=21, H=15, W=26`, `M = 8,190`): `71.40 TF` GEMM + `25.50 TF` Attn = **`96.90 TF/step`**, `AI = 9,690 FLOP/B`.
  - 20 steps (`1,937.9 TF`): physics `32.8 s`, reachable (`28–35 TF`) **`55.4–69.2 s`**.
- **Measured speed-quant win (Strix Halo `gfx1151`)**: `W8A8 INT8 convrot` (`--recipe media-speed-w8a8`) + `EasyCache` delivered **`1.97×` faster** generation and **`−49%` VRAM** vs the FP16 baseline.

### `moss-image-sft` (`INT8 convrot`, 42 layers)

Verified from staged `moss_image_sft_int8_convrot.safetensors` (`sha256: b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f`, `5,413,698,958` bytes, `757` tensors: `168 I8`, `169 F32`, `210 BF16`, `210 U8`):

- Architecture: `42` single-stream DiT layers, `hidden = 3072` (`24` heads × `128`), `qkv = [9216, 3072]`, `o = [3072, 3072]`, SwiGLU (`ffn_up_gate = [16384, 3072]`, `ffn_down = [3072, 8192]`), Flux2 small VAE (`16×` downsample).
- `1024×1024` (`M_img = 4096, M_txt = 256, M_all = 4352`): `41.40 TF` GEMM + `9.77 TF` Attn = **`51.17 TF/step`**, `AI = 9,452 FLOP/B` (**38× compute-bound**).
  - 20 steps (`1,023.5 TF`): physics `17.3 s`, reachable (`28–35 TF`) **`29.2–36.6 s`**.
  - 28 steps (`1,432.9 TF`): physics `24.3 s`, reachable (`28–35 TF`) **`40.9–51.2 s`**.
  - 50 steps (`2,558.7 TF`): physics `43.4 s`, reachable (`28–35 TF`) **`73.1–91.4 s`**.

### `qwen-image-2.1-turbo` (`INT8 convrot`, 32 blocks)

Verified from staged `qwen_image_2.1_turbo_int8_convrot.safetensors` (`sha256: 8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c`, `7,256,787,829` bytes, `680` tensors, `7.117B` params; TE `qwen3vl_8b_int8_convrot.safetensors`, `sha256: 8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f`, `9,350,798,360` bytes; VAE `qwen_image_2.1_vae_bf16.safetensors`, `sha256: bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9`, `675,509,688` bytes):

- Architecture: `32` single-stream DiT blocks (`transformer_blocks.0..31`), `hidden = 4096` (`32` heads × `128`), `to_q/to_k/to_v/to_out = [4096, 4096]`, SwiGLU MLP (`gate_up = [24576, 4096]`, `out = [4096, 12288]`).
- `1024×1024` (`M_img = 4096, M_txt = 256, M_all = 4352`): `60.75 TF` GEMM + `9.93 TF` Attn = **`70.68 TF/step`**, `AI = 9,740 FLOP/B` (**39× compute-bound**).
  - 4 steps (`282.7 TF`): physics `4.79 s`, reachable (`28–35 TF`) **`8.08–10.10 s`**.
  - 8 steps (`565.4 TF`): physics `9.58 s`, reachable (`28–35 TF`) **`16.16–20.19 s`**.

### `minimax-h3-image` (`Q4_K_M`, 50 DiT blocks + 2 refiner blocks, 6 PDD steps)

Verified from staged `MiniMax-H3-Image-Pruned-Q4_K_M.gguf` (`sha256: e545379320e533f9d60e2d831a9489d94889158e88cd681ea7940da47882015f`, `11,573,106,304` bytes, `528` tensors: `320 F32`, `208 Q4_K`):

- Architecture: `50` `blocks` + `2` `token_refiner.blocks`, `hidden = 5376`, `56` heads × `128` (`qkv_proj = [21504, 5376]`, `out_proj = [5376, 7168]`), SwiGLU MLP (`fc1 = [28672, 5376]`, `fc2 = [5376, 14336]`), `adaln_t_table = [1025, 8]`, `pdd_steps = 6` (`pdd_sigmas = [1.0, 0.9675, 0.8875, 0.75, 0.5328, 0.2320, 0.0]`).
- `1024×1024` (assuming `16×` effective patch grid `M_img = 4096, M_txt = 256, M_all = 4352`): `167.71 TF` GEMM + `27.15 TF` Attn = **`194.86 TF/step`**, `AI = 16,837 FLOP/B` (**68× compute-bound**).
  - 6 PDD steps (`1,169.14 TF`): physics `19.82 s`, reachable (`28–35 TF`) **`33.40–41.76 s`**.
