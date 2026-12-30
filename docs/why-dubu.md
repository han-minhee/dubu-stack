# Why dubu-stack

Built for unified-memory hosts (AMD Strix Halo & Gorgon Halo, Apple Silicon, Intel GPU, Snapdragon X Series), with support for NVIDIA GPUs, 4/4 on-die NPUs, NVMe tiering, and multi-node clusters.

## Comparison

| Area | `llama.cpp` / Ollama | vLLM / SGLang | MLX | dubu-stack |
| --- | --- | --- | --- | --- |
| Target | CPU + dGPU | Datacenter dGPUs | Apple Silicon | UMA + dGPU + 4/4 NPUs + CPU MoE |
| Runtime | C++ | Python | Python / Metal | Single Rust binary |
| Memory | Manual offload | VRAM paging | Unified RAM | Zero-copy `BudgetLedger` |
| Quantization | K/I-quants | FP8 / AWQ / FP4 | Affine 4/8-bit | GGUF + Row-Quad + rotated KV |
| Scaling | Manual RPC | NVLink / IB | Single Mac / MPI | NVMe SSD + USB4 |
| Serving | Chat API | High-batch OpenAI | Local server | `B=64` batching, radix cache, OpenAI/Responses/Realtime, media |

## Why choose it

- **One Rust stack:** Shared CubeCL/CubeK kernels across ROCm HIP, Metal, WGPU, CUDA, CPU, and 4/4 on-die NPU vendors.
- **UMA quantization:** GPU-aligned `.dubu` Row-Quad formats (`DQ2`–`DQ8`), `UE5M3` scales, `FWHT-32` rotation, and rotated KV. See [Quantization](quantization.md).
- **Auto tuning:** `engine.recipe = "auto"` matches hardware, RAM tier, and model to built-in recipes (`dubu config recipes`) with Schema v3 calibration (`--save-calibration`) and `DUBU_ACCEL_ABI_V1` plugins.
- **Scale up or out:** Stream cold experts and PLE tables from NVMe SSD, or split models over `usb4-rdma`, `usb4-ip`, or TCP.
- **All-in-one serving:** Router Mode, `B=64` continuous batching, radix prefix reuse, OpenAI/Responses/Realtime APIs, native GPU diffusion (`MAGI-2`, `FLUX.3-Klein`, `Krea 2 Turbo`, `MiniMax-H3`), and `W8A8` DiTs + `EasyCache`.

## Trade-offs

- **vLLM / SGLang:** Better for rack-scale datacenter fleets over NVLink/InfiniBand serving hundreds of concurrent users.
- **MLX:** Better for Python-first training and research on Apple Silicon.
- **`llama.cpp`:** Often adds brand-new GGUF architectures first.

## Measured results

### `.dubu` on `dubu` vs GGUF on `llama.cpp` (Strix Halo, ROCm HIP)

| `.dubu` profile | Size vs GGUF peer | `pp512` (tok/s) | Decode `tg64` (tok/s) | Memory | Quality |
| --- | --- | ---: | ---: | ---: | ---: |
| `gemma-4-31b-28gb` | 24.08 vs 30.39 GiB `Q8_0` (`−20.8%`) | **226.19** vs 199.4 (`+13.4%`) | **7.72** vs 6.47 (`+19.3%`) | `0.55 GiB` RSS / `27.74 GiB` GTT | 88.98% vs 85.65% (`Q8_0`) |
| `gemma-4-31b-20gb` (`dynamic-hq` I3) | 16.07 vs 17.34 GiB GPU `Q4_K_M` (`−7.3%`) | **268.5** vs 212.5 (`1.26×`; `v3` `277.4`) | **10.51** vs 10.47 (`dubu`) | `16.08 GiB` disk | PPL `22.87` vs `28.34` (`−19.3%`), KLD `0.2775` vs `0.3363` |
| `qwen4-35b-a3b-20gb` | 17.60 GiB RAM vs 33.75 GiB `Q4_K` (`−47.9%`) | **1,102.4** (`−74.4%` launches) | **58.19** peak (`67.4` `B=64`) | `17.6 GiB` + SSD PLE | 77.31% (`92%` MATH) |
| `muse-glimmer-1.5-30b-20gb` (`dynamic-hq`) | 17.90 vs 24.44 GiB `UD-Q6_K_XL` (`−26.8%`) | **324.2** | **10.85** | `17.90 GiB` (fits `24 GiB` UMA) | PPL `2.8839` vs `2.8870` |
| `mistral-5-nano-42gb` | 39.78 vs 55.78 GiB `MXFP4` (`−28.7%`) | **590.79** (`+12.0%`) | **39.94** (`1.67×` vs `23.9`) | `0.65 GiB` RSS | 80.46% |

### Serving, cluster & media

- **NVIDIA L4 (`Qwen2.5-7B-Instruct`, `dubu` `Q4_K_M` vs `vLLM 0.36` & `SGLang 1.0.1` `BF16`):** **`+62%` at `C=1`** (`27.9` vs `17.2` / `17.1` tok/s, `ITL 32.9` vs `56.5 ms`), **`+30–33%` at `C=4` shared** (`85.6` vs `64.6` / `65.9` tok/s, `ITL 40.2` vs `58.1 ms`), **`2.7×–3.0×` less VRAM** (`7.4` vs `19.9` / `22.1 GiB`), and **`6.2×–7.5×` faster cold start** (`25 s` vs `155 s` / `188 s`).
- **Strix Halo (`gemma-4-31B-it-Q4_K_M.gguf`, `dubu-server` vs `llama-server`):** **`1.92×` throughput** (`19.4` vs `10.1` tok/s) and **`3.07×` faster TTFT** (`2.84 s` vs `8.71 s`) at `C=4` shared (`75.6%` hit) with **`19×` lower RSS** (`0.64` vs `12.33 GiB`).
- **Continuous batching `B=64` (Strix Halo, `0` errors):** `Gemma 4 31B` hits **`49.1` greedy / `51.1` Gumbel / `48.6` top-k/p tok/s** (`5.17×–5.52×` vs `B=1`); `Qwen4 35B A3B` hits **`67.4` greedy / `61.8` Gumbel / `57.8` top-k/p tok/s**.
- **Cluster (`2× Strix Halo`, `usb4-rdma`):** `ling-3-3-flash` TP2 **`10.60 tok/s` (`+23.8%`)**, `−72.2%` launches (`100,248 → 27,867`), `1.61 GB/s` link BW.
- **Media & diffusion (`gfx1151`):** DiT attention vs PyTorch SDPA hits **`14.32` vs `7.89 TF/s` (`1.81×`)** on `Krea 2` and **`11.73` vs `7.83 TF/s` (`1.50×`)** on `FLUX.3`. `MAGI-2` hits **`7.23×` DiT** and **`8.31×` TurboVAED** (`−75%` VRAM). `W8A8` DiTs run **`−3%` to `−8%` faster than BF16 at `−50%` VRAM** (`wan2.2-ti2v-5b` `1.97×` with `EasyCache`).

### Live on-die NPUs (4/4 vendors)

| Hardware | On-die NPU | Runtime | Measured |
| --- | --- | --- | --- |
| **Apple M4** | ANE | CoreML + `IOSurface` | **`4.17 TF/s`** concurrent (`32/32` exact) |
| **AMD Strix / Gorgon Halo** | XDNA 2 | XRT (`bfp16ebs8`) | **`19.66 TF/s`** pre-packed · **`8.27 TF/s`** zero-copy · **`7.52 TF/s`** concurrent |
| **Snapdragon X2 Elite** | Hexagon V81 | QNN HTP Dual-HMX | **`3.08 TF/s`** Dual-HMX · **`2.64 TF/s`** concurrent |
| **Intel Core Ultra 7 356H** | NPU 5000 | OpenVINO C runtime | **`1.41 TF/s`** concurrent (`24/24` exact) |

### Cross-platform same-GGUF (`dubu` vs `llama.cpp`)

| Hardware | Model | `pp512` (`dubu` / `llama.cpp`) | Decode (`dubu` / `llama.cpp`) | Notes |
| --- | --- | ---: | ---: | --- |
| AMD Strix Halo | `gemma-4-31B-it-Q8_0.gguf` | **265.38** / 199.4 (`+33.1%`) | **6.38** / 6.47 (`−1.4%`) | `0.54/34.0` vs `2.3/31.7 GiB` RSS/GTT |
| AMD Strix Halo | `gemma-4-31B-it-Q4_K_M.gguf` | **279.35** / 212.5 (`+31.5%`) | **10.39** / 10.61 (`−2.1%`) | `0.51/20.7` vs `1.6/18.6 GiB` RSS/GTT |
| Intel Panther Lake | `gemma-4-31B-it-Q4_K_M.gguf` | — | **3.15 avg / 3.40 peak** / 2.88 (`+9.4%..+18.1%`) | Vulkan `tg32` |
| Apple M4 | `Qwen3-4B-Q4_K_M.gguf` | 348.92 / 367.82 (`0.95×`) | **36.19** / 36.19 (`1.00×`) | Metal `tg64` parity |

Inspect resolved execution recipes with `dubu config recipes`; see the full matrix in [Device matrix](engine/device-matrix.md#5-execution-recipes-universal-default--setting-specific-matrix).

[Quantization](quantization.md) · [Formats](formats.md) · [Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md) · [Install](setup.md)
