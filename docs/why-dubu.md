# Why dubu-stack

Optimized primarily for UMA devices (AMD Strix Halo & Gorgon Halo, Apple Silicon, Intel GPU, Snapdragon X Series), while scaling cleanly across NVIDIA GPUs, 4/4 on-die NPUs, NVMe storage, and Multi-node Clusters.

## Comparison

| Area | `llama.cpp` / Ollama | vLLM / SGLang | MLX | dubu-stack |
| --- | --- | --- | --- | --- |
| Target | CPU + dGPU | Datacenter dGPUs | Apple Silicon | UMA + dGPU + 4/4 NPUs + CPU MoE |
| Runtime | C++ | Python | Python / Metal | Single Rust binary |
| Memory | Manual offload | VRAM paging | Unified RAM | Zero-copy `BudgetLedger` |
| Quantization | K/I-quants | FP8 / AWQ / FP4 | Affine 4/8-bit | GGUF + Row-Quad + rotated KV |
| Scaling | Manual RPC | NVLink / IB | Single Mac / MPI | NVMe SSD + USB4 |
| Serving | Chat API | High-batch OpenAI | Local server | `B=64` continuous batching, radix cache, OpenAI/Responses/Realtime, media |

## Highlights

- **Unified Rust backend:** One CubeCL/CubeK kernel stack across ROCm HIP, Metal, WGPU, CUDA, CPU, and all 4/4 on-die NPU vendors.
- **Row-Quad quantization:** GPU-aligned `.dubu` formats (`DQ2`–`DQ8`), `UE5M3` scales, `FWHT-32` rotation, SIMD block-32 Hessian quantization, and rotated KV. See [Quantization](quantization.md).
- **Universal default + setting-specific execution recipes:** `engine.recipe = "auto"` matches `(TargetFamily, adapter/arch, backend, RAM tier, ModelArch, is_moe)` to hardware- and workload-tuned `ExecutionRecipe` presets (or `universal`), with `--recipe <name>`, `dubu config recipes`, and `[recipes.<name>]` `extends` overrides.
- **Automatic tuning:** Capability-first `HardwareCapabilities`, N-tier `PlacementPlanner`, and `ComputePlan` derive tile shapes, multi-engine `M`-splits, WDDM spillover, and `q8 -> q4` KV step-down from roofline limits and Schema v3 calibration (`dubu bench hardware autotune --save-calibration`, `dubu bench hardware npu --save-calibration`), with `DUBU_ACCEL_ABI_V1` plugins for future accelerators.
- **SSD and Multi-node Cluster scaling:** Stream cold MoE experts and PLE tables from NVMe SSD, or split models across clusters over `usb4-rdma`, `usb4-ip`, or TCP.
- **Serving, diffusion, and media:** Router Mode, `B=64` continuous batching with GPU sampling and radix prefix reuse, bounded admission queue, OpenAI/Responses/Realtime APIs, native GPU diffusion (`MAGI-2`, `FLUX.3-Klein`, `Krea 2 Turbo`, `MiniMax-H3`), and `W8A8` DiTs + `EasyCache`.

## Trade-offs

- **vLLM / SGLang:** Still the default choice for rack-scale datacenter fleets serving hundreds of concurrent users over NVLink/InfiniBand; `dubu-stack` focuses on single-binary UMA, workstation, and compact-cluster serving with lower VRAM and faster cold start.
- **MLX:** Better for Python-first training or research loops exclusively on Apple Silicon.
- **`llama.cpp`:** May add niche or brand-new GGUF architectures sooner.

## Measured results

### `.dubu` on `dubu` vs similar GGUF on `llama.cpp` (Strix Halo, ROCm HIP)

| `.dubu` profile | Size vs GGUF peer | `pp512` (tok/s) | Decode `tg64` (tok/s) | Memory | Quality |
| --- | --- | ---: | ---: | ---: | ---: |
| `gemma-4-31b-28gb` | 24.08 vs 30.39 GiB `Q8_0` (`−20.8%`) | **226.19** vs 199.4 (`+13.4%`) | **7.72** vs 6.47 (`+19.3%`) | `0.55 GiB` RSS / `27.74 GiB` GTT | 88.98% vs 85.65% (`Q8_0`) |
| `gemma-4-31b-20gb` (`dynamic-hq` I3) | 16.07 vs 17.34 GiB GPU `Q4_K_M` (`−7.3%`) | **268.5** vs 212.5 (`1.26×`; `v3` `277.4`) | **10.51** vs 10.47 (`dubu`) | `16.08 GiB` disk | PPL `22.87` vs `28.34` (`−19.3%`), KLD `0.2775` vs `0.3363` |
| `qwen4-35b-a3b-20gb` | 17.60 GiB RAM vs 33.75 GiB `Q4_K` (`−47.9%`) | **1,102.4** (`−74.4%` launches) | **58.19** peak (`67.4` `B=64`) | `17.6 GiB` + SSD PLE | 77.31% (`92%` MATH) |
| `muse-glimmer-1.5-30b-20gb` (`dynamic-hq`) | 17.90 vs 24.44 GiB `UD-Q6_K_XL` (`−26.8%`) | **324.2** | **10.85** | `17.90 GiB` (fits `24 GiB` UMA) | PPL `2.8839` vs `2.8870` |
| `mistral-5-nano-42gb` | 39.78 vs 55.78 GiB `MXFP4` (`−28.7%`) | **590.79** (`+12.0%`) | **39.94** (`1.67×` vs `23.9`) | `0.65 GiB` RSS | 80.46% |

### Enterprise `B=64` serving, Multi-node Cluster & Media

- **NVIDIA L4 (`Qwen2.5-7B-Instruct`, `dubu` `Q4_K_M` vs `vLLM 0.36` & `SGLang 1.0.1` `BF16`):**
  - Beats both at **`C=1` (`+62%`: `27.9` vs `17.2` / `17.1` tok/s, `ITL 32.9 ms` vs `56.5 ms`)** and **`C=4` (`+30–33%` shared: `85.6` vs `64.6` / `65.9` tok/s, `ITL 40.2 ms` vs `58.1 ms`; `+8%` cold: `65.4` vs `60.5` / `60.2`, `ITL 39.2 ms`)**, with lower `C=8` ITL (`54.6–56.5 ms` vs `58.7–59.2 ms`).
  - **`2.7×–3.0×` less VRAM** (`7.4 GiB` vs `19.9` / `22.1 GiB`) and **`6.2×–7.5×` faster cold start** (`25 s` cold / `7 s` warm vs `155 s` / `188 s`).
- **Strix Halo (`gemma-4-31B-it-Q4_K_M.gguf`, `dubu-server` vs `llama-server`):** **`1.92×`** throughput (`19.4` vs `10.1` tok/s) and **`3.07×`** faster TTFT (`2.84 s` vs `8.71 s`) at `C=4` shared (`75.6%` radix prefix hit) with **`19×` lower RSS** (`0.64` vs `12.33 GiB`).
- **Continuous batching `B=64` (Strix Halo, `0` errors):**
  - `Gemma 4 31B`: **`49.1` greedy / `51.1` Gumbel / `48.6` top-k/p tok/s** (`5.17×–5.52×` vs `B=1`, `32/32` bit-exact), **`73.5%`** cold-burst prefix reuse.
  - `Qwen4 35B A3B`: **`67.4` greedy / `61.8` Gumbel / `57.8` top-k/p tok/s** (`58.19 tok/s` `B=1` peak), **`25.3%`** cold-burst recurrent prefix reuse.
- **Multi-node Cluster (`2× Strix Halo`, `usb4-rdma`):** `ling-3-3-flash` TP2 **`10.60 tok/s` (`+23.8%`)**, launches **`−72.2%`** (`100,248 → 27,867`), `usb4-rdma` bandwidth `1.61 GB/s`.
- **Native media & diffusion:**
  - **DiT attention vs PyTorch SDPA (`gfx1151`):** `Krea 2` **`14.32` vs `7.89 TF/s` (`1.81×`)**, `FLUX.3` **`11.73` vs `7.83 TF/s` (`1.50×`)**.
  - **`MAGI-2`:** **`7.23×` DiT** (`W8A8` / `FP8`, up to `22.5 TF/s`) and **`8.31×` TurboVAED** (`−75%` VRAM, `100%` audio-overlapped streaming AV).
  - **`W8A8` DiTs:** **`−3%` to `−8%` faster than BF16 at `−50%` VRAM** (`wan2.2-ti2v-5b` `1.97×` faster with `EasyCache`).

### Live on-die NPUs (4/4 vendors)

| Hardware | On-die NPU | Runtime | Measured |
| --- | --- | --- | --- |
| **Apple Silicon** | Apple M4 ANE | `CoreML` MIL + `IOSurface` | **`4.17 TF/s`** concurrent (`32/32` exact) |
| **AMD Strix Halo & Gorgon Halo** | AMD XDNA 2 | `bfp16ebs8` over XRT + `PinnedHipStage` | **`19.66 TF/s`** pre-packed · **`8.27 TF/s`** zero-copy · **`7.52 TF/s`** concurrent |
| **Snapdragon X Series** | Qualcomm Hexagon V81 | QNN HTP Dual-HMX (zero DDR spill) | **`3.08 TF/s`** Dual-HMX · **`2.64 TF/s`** concurrent |
| **Intel GPU** | Intel NPU 5000 | Dynamic OpenVINO C runtime | **`1.41 TF/s`** concurrent (`24/24` exact) |

### Cross-platform same-GGUF comparison (`dubu` vs `llama.cpp`)

| Hardware | Model (same GGUF) | `pp512` (tok/s, `dubu` / `llama.cpp`) | Decode (tok/s, `dubu` / `llama.cpp`) | Notes |
| --- | --- | ---: | ---: | --- |
| AMD Strix Halo | `gemma-4-31B-it-Q8_0.gguf` | **265.38** / 199.4 (`+33.1%`) | **6.38** / 6.47 (`−1.4%`) | `0.54 / 34.0` vs `2.3 / 31.7 GiB` RSS / GTT |
| AMD Strix Halo | `gemma-4-31B-it-Q4_K_M.gguf` | **279.35** / 212.5 (`+31.5%`) | **10.39** / 10.61 (`−2.1%`) | `0.51 / 20.7` vs `1.6 / 18.6 GiB` RSS / GTT |
| Intel Panther Lake | `gemma-4-31B-it-Q4_K_M.gguf` | — | **3.15 avg / 3.40 peak** / 2.88 (`+9.4%..+18.1%`) | Vulkan `tg32` |
| Apple M4 | `Qwen3-4B-Q4_K_M.gguf` | 348.92 / 367.82 (`0.95×`) | **36.19** / 36.19 (`1.00×`) | Metal `tg64` decode parity |

## Execution Recipes

`engine.recipe = "auto"` resolves a hardware- and workload-tuned recipe (or `universal` by default). Inspect with `dubu config recipes` or customize in `dubu.toml`.

- **AMD Strix Halo & Gorgon Halo:** Strix Halo, Gorgon Halo, RDNA 3/4, CDNA, Ryzen iGPU.
- **NVIDIA:** DGX/RTX Spark, RTX Blackwell/Ada, Data Center, Jetson.
- **Apple Silicon:** M1–M4, M-series Ultra, M5 Metal 4.
- **Intel GPU & Snapdragon X Series:** Core Ultra, Arc Discrete, Snapdragon X Series, Snapdragon 8 Elite (Android), ARM Mali, CPU.
- **Overlays:** `max-throughput`, `low-memory`, `long-context`, `exact-parity`.

See [Device matrix](engine/device-matrix.md#5-execution-recipes-universal-default--setting-specific-matrix).

[Quantization](quantization.md) · [Formats](formats.md) · [Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md) · [Install](setup.md)
