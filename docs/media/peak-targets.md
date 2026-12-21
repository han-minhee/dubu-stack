# Media (Image & Video) Peak Performance Targets

This document tracks theoretical physics ceilings and reachable targets for DUBU's image and video models (`catalog/media/lock.json`), complementing the LLM ceilings in [`docs/engine/peak-targets.md`](../engine/peak-targets.md).

## 1. Hardware Ceilings

| Host / Backend | Theoretical Peak | Measured / Practical Ceiling | Notes |
| --- | ---: | ---: | --- |
| Strix Halo `gfx1151` (`1 node`) | `256 GB/s` BW · `~59 TFLOPS` FP16 WMMA | `238.1 GB/s` STREAM · `28–35 TFLOPS` sustained Q8/FP16 WMMA | Compute-bound for DiT (`> 247.8 FLOP/byte` ridge point) |
| 2× Strix Halo `gfx1151` (`gpu01+gpu02`, `usb4-rdma`) | `512 GB/s` BW · `~118 TFLOPS` FP16 WMMA | `476.2 GB/s` STREAM · `56–70 TFLOPS` eff. (Ulysses/Ring/CFG-parallel) | `~45–65 µs` min AR latency |
| Apple M4 24 GiB (`metal-native`) | `120 GB/s` BW · `~4.6 TFLOPS` FP16 | `108.1 GB/s` STREAM · `~2.5–3.5 TFLOPS` eff. | `20.40 GiB` max allocatable |
| Adreno X2-90 (`wgpu`) | `228 GB/s` BW | `113.1 GB/s` Read / `152.1 GB/s` Copy | `32,768 B` shared-memory limit |

Unlike autoregressive LLM decode (`B = 1`, heavily memory-bandwidth bound), Diffusion Transformer (DiT) denoising runs with sequence length `M = 4,096..32,768+` and is **heavily compute-bound** (`> 7,000 FLOP/byte` for `flux-3-image-klein` at `1024×1024`).

## 2. Model Roofline Targets (Initial Phase-1 Lineup)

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

### `ltx-2.5-distilled`

Exact tensor shapes, FLOP counts, and roofline ceilings will be added once `ltx-2.5-22b-distilled-Q4_K_M.gguf` finishes downloading and header inspection on `nas01` completes.
