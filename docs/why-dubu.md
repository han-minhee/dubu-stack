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
| `qwen4-35b-a3b-20gb` | 17.60 GiB RAM vs 33.75 GiB `Q4_K` (`−47.9%`) | **1,445.4** (`85W`; `1,309.3` `120W`) | **66.5** (`120W`; `67.4` `B=64`) | `17.6 GiB` + host PLE | `85.7%` MMLU-Pro · `100%` HumanEval+ |
| `muse-glimmer-1.5-30b-20gb` (`dynamic-hq`) | 17.08 vs 25.19 GiB res `UD-Q6_K_XL` (`−32.2%`) | **350.2** (`85W`, `1.33×`) / **547.9** (`120W`) vs `263.9` | **11.29** (`85W`, `1.48×`) / **12.0** (`120W`) vs `7.62` | `17.08 GiB` (fits `24 GiB` UMA) | PPL `2.8855` vs `2.8870`, KLD `0.0164`, `91.2%` T3 (`100%` RULER) |
| `mistral-5-nano-42gb` | 39.78 vs 55.78 GiB `MXFP4` (`−28.7%`) | **607.2** (`85W`) / **917.7** (`120W`) | **40.1** (`85W`, `1.68×` vs `23.9`) / **46.6** (`120W`) | `0.65 GiB` RSS | `88.2%` Tier 3 |
| `hy4.1-flash-84gb` | 83.3 GiB GPU + 62.7 GiB SSD offload | **134.3** (`85W`) | **14.4** (`85W`) | `84.2 GiB` UMA | `91.2%` T3 · `92.9%` Global-MMLU · `100%` HumanEval+ |

### Serving, cluster & media

- **NVIDIA L4 (`Qwen2.5-7B-Instruct`, `dubu` `Q4_K_M` vs `vLLM 0.36` & `SGLang 1.0.1` `BF16`):** **`+62%` at `C=1`** (`27.9` vs `17.2` / `17.1` tok/s, `ITL 32.9` vs `56.5 ms`), **`+58%` at `C=4` shared** (`104.1` Run 2 vs `65.9` SGLang / `64.6` vLLM), `C=16` shared `103.8` / cold `80.6 tok/s`, `B=4` split-KV **`7.43×–7.47×` Attn**, **`90.0%` HumanEval**, **`2.7×–3.0×` less VRAM** (`7.4` vs `19.9` / `22.1 GiB`), and **`6.2×–7.5×` faster cold start** (`25 s` vs `155 s` / `188 s`).
- **Strix Halo (`dubu-server` vs `llama-server` & Pass C):** On `gemma-4-31B-it-Q4_K_M.gguf`, **`1.92×` throughput** (`19.4` vs `10.1` tok/s) and **`3.07×` faster TTFT** (`2.84 s` vs `8.71 s`) at `C=4` shared (`75.6%` hit) with **`19×` lower RSS** (`0.64` vs `12.33 GiB`), and `35.7 tok/s` (`3.28×`) at `C=64` shared (`85W`). On Pass C `qwen4-35b-a3b-20gb` (`85W`, `max_batch=512`, `66.2–66.4%` prefix hit), `dubu-server` hits **`47.0` `C=1` (`384.8 ms` TTFT) / `58.8` `C=4` out tok/s (`+67.0%`)**.
- **Continuous batching `B=64` (Strix Halo, `0` errors):** `Gemma 4 31B` hits **`49.1` greedy / `51.1` Gumbel / `48.6` top-k/p tok/s** (`5.17×–5.52×` vs `B=1`); `Qwen4 35B A3B` hits **`67.4` greedy / `61.8` Gumbel / `57.8` top-k/p tok/s**.
- **Cluster (`2× Strix Halo`, `usb4-rdma` @ `85W` `boost=0, powersave, dpm=auto`):** `NemoChonk Flash 422B` TP2 **`14.2 tok/s`** (`1,541 ms` TTFT, `68.2°C`, `85.7%` MMLU-Pro, `88.0%` MATH-500 verify, `100%` HumanEval+), `DeepSeek V4.1 Flash` **`12.3 tok/s`** (`64–66°C`), `Ling-3.3-flash` **`9.3 tok/s`** (`92.0%` IFEval, `92.6%` BBH). With `DUBU_USB4_SPIN_US=2000`, `8 KiB` P2P hits **`19.3 µs` (`17.0×`)** and bidirectional `4 MiB` hits **`4.94 GB/s` (`+18%`)**.
- **Media, diffusion & 3D (`gfx1151` & `dubu-3d`):** DiT attention vs PyTorch SDPA hits **`14.32` vs `7.89 TF/s` (`1.81×`)** on `Krea 2` and **`11.73` vs `7.83 TF/s` (`1.50×`)** on `FLUX.3`. `MAGI-2` hits **`14.42×` linear**, **`7.23×` DiT**, and **`8.31×` TurboVAED** (`−75%` VRAM). `W8A8` DiTs run **`−3%` to `−8%` faster than BF16 at `−50%` VRAM** (`wan2.2-ti2v-5b` `1.97×` with `EasyCache`; `FLUX.3-Klein` W8A8 **`1.88×–2.14×`** with `TeaCache`). Pure-Rust `dubu-3d` reconstructs and UV-bakes watertight `.glb`/`.obj` meshes in **`0.71 s` (`64³`, `14,400` tris)** and **`2.32 s` (`128³`, `59,396` tris, `0` boundary edges)**.

### Live on-die NPUs (4/4 vendors)

| Hardware | On-die NPU | Runtime | Measured |
| --- | --- | --- | --- |
| **Apple M4** | ANE | CoreML + `IOSurface` | `3.64–3.71 TF/s` NPU · **`3.78–4.09 TF/s`** concurrent (`18/18` exact) |
| **AMD Strix / Gorgon Halo** | XDNA 2 | XRT (`bfp16ebs8`) | **`19.66 TF/s`** pre-packed · **`9.70`** (`120W`) / **`9.25 TF/s`** (`85W` GPU-pack) zero-copy · **`10.06`** (`120W`) / **`7.92 TF/s`** (`85W`) concurrent |
| **Snapdragon X2 Elite** | Hexagon V81 | QNN HTP Dual-HMX | **`2.87 TF/s`** Dual-HMX · **`3.43 TF/s`** concurrent (`eta=0.90×`, `24/24` exact) |
| **Intel Core Ultra 7 356H** | NPU 5000 | OpenVINO C runtime | **`1.03 TF/s`** (`256×4096²`) · **`0.97 TF/s`** (`256×5376²`, **`3.17×`**, zero `DEVICE_LOST`) |

### Cross-platform same-GGUF & target-RAM `.dubu` (`dubu` vs `llama.cpp`)

| Hardware | Model | `pp512` (`dubu` / `llama.cpp`) | Decode (`dubu` / `llama.cpp`) | Notes |
| --- | --- | ---: | ---: | --- |
| AMD Strix Halo | `gemma-4-31B-it-Q8_0.gguf` | **265.38** / 199.4 (`+33.1%`) | **6.38** / 6.47 (`−1.4%`) | `0.54/34.0` vs `2.3/31.7 GiB` RSS/GTT |
| AMD Strix Halo | `gemma-4-31B-it-Q4_K_M.gguf` | **279.35** / 212.5 (`+31.5%`) | **10.39** / 10.61 (`−2.1%`) | `0.51/20.7` vs `1.6/18.6 GiB` RSS/GTT |
| Apple M4 (`24 GiB`) | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | **50.52** / 50.81 (`99.4%`) | **6.59** / 6.76 (`97.5%`) | `100.9 GB/s` Metal; `.dubu 20gb` `5.89 tok/s`, PPL `2.8866`, `91.2%` T3 |
| Apple M4 (`24 GiB`) | `gemma-4-31b-20gb` vs `Q4_K_M` GGUF | **36.55** / **OOM** (`llama.cpp`) | **5.48** / 5.52 (`−p 0`) | `16.1 GiB` res; `1.95×` vs `dubu Q4_K_M` (`2.82`) |
| Apple M4 (`24 GiB`) | `Qwen3-4B-Q4_K_M.gguf` | **356.27** / 367.82 (`0.97×`) | **35.82** / 36.19 (`0.99×`) | `76.5%` Tier 3 (`5/5` fleet parity) |
| Intel Panther Lake | `muse-glimmer-1.5-30b-20gb` / `gemma-4` | `20.5` / `14.7` | **`3.58`** (`+43.8%`) / **`2.78`** | `STREAM 258.1 GB/s`, `91.2%` Tier 3 |
| Snapdragon X2 | `muse-glimmer-1.5-30b-20gb` / `gemma-4` | `29.1` / `22.3` | **`6.29`** (`+15.7%`) / **`5.71`** | `Qwen3-4B` `36.93 tg32` (`+17.7%`, `76.5%` T3) |

All 5/5 fleet backends (`gpu02` HIP, `mac01` Metal, L4 CUDA, `win01` Adreno, `win02` Intel Xe) match **`76.5%` (`26/34`)** on `Qwen3-4B-Q4_K_M` Tier 3.

Inspect resolved execution recipes with `dubu config recipes`; see the full matrix in [Device matrix](engine/device-matrix.md#5-execution-recipes-universal-default--setting-specific-matrix).

[Quantization](quantization.md) · [Formats](formats.md) · [Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md) · [Install](setup.md)
