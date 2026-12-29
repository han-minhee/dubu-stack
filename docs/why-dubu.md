# Why dubu-stack

Optimized primarily for UMA devices (Strix Halo, Mac, iGPUs, Arm64), while scaling out across discrete GPUs, NPUs, NVMe storage, and multi-node clusters.

## Comparison

| Area | `llama.cpp` / Ollama | vLLM / SGLang | MLX | dubu-stack |
| --- | --- | --- | --- | --- |
| Target | CPU + dGPU | Datacenter dGPUs | Apple Silicon | UMA + dGPU / NPU |
| Runtime | C++ | Python | Python / Metal | Single Rust binary |
| Memory | Manual offload | VRAM paging | Unified RAM | Zero-copy `BudgetLedger` |
| Quantization | K/I-quants | FP8 / AWQ / FP4 | Affine 4/8-bit | GGUF + Row-Quad + rotated KV |
| Scaling | Manual RPC | NVLink / IB | Single Mac / MPI | NVMe SSD + USB4 |
| Serving | Chat API | High-batch OpenAI | Local server | Continuous batching, radix cache, OpenAI/Responses/Realtime, ComfyUI |

## Highlights

- **Unified Rust backend:** One CubeCL/CubeK kernel stack across HIP, Metal, WGPU, CUDA, CPU, and optional NPU offload.
- **Row-Quad quantization:** GPU-aligned `.dubu` formats (`DQ2`–`DQ8`), `UE5M3` scales, `FWHT-32` rotation, progressive planes, and rotated KV. See [Quantization](quantization.md).
- **Universal default + setting-specific execution recipes:** `engine.recipe = "auto"` resolves `(TargetFamily, adapter/arch, backend, RAM tier, ModelArch, is_moe)` to hardware- and workload-tuned `ExecutionRecipe` presets (or falls back to the optimized `universal` baseline), with `--recipe <name>`, `dubu config recipes`, and `[recipes.<name>]` `extends` overrides.
- **Automatic tuning:** Capability-first `HardwareCapabilities` and `ComputePlan` derive tile shapes, batch caps, WDDM spillover, and `q8 -> q4` KV step-down from roofline + LDS limits and saved hardware calibration (`measured_tflops_*`, `TileHints`, `RdmaLinkCalibration`).
- **SSD and USB4 scaling:** Stream cold MoE experts and PLE tables from NVMe SSD, or split models across N nodes over `usb4-ip`, `usb4-rdma`, or TCP.
- **Serving, diffusion, and media:** Router Mode (sleep/wake), OpenAI/Responses/Realtime APIs, native GPU diffusion engines (`FLUX.3-Klein`, `Krea 2 Turbo`, `MiniMax-H3`), and `W8A8 INT8 convrot` + `EasyCache` media serving.

## Trade-offs

- **vLLM / SGLang:** Still the default choice for rack-scale multi-node datacenter fleets serving hundreds of concurrent users across NVLink/InfiniBand GPUs; `dubu-stack` focuses on single-binary enterprise UMA + workstation/small-cluster serving (`ContinuousBatcher`, `RadixPrefixIndex`, `PagedKvCache`, multi-LoRA, cache/KV-aware gateway, and vLLM/SGLang-comparable Prometheus metrics).
- **MLX:** Better for Python-first training or research loops exclusively on Mac (`dubu-elastic` covers calibration for `dubu-stack`).
- **`llama.cpp`:** May add niche or brand-new GGUF architectures sooner.

## Measured snapshot (Strix Halo, ROCm HIP)

Strix Halo 128 GiB UMA · `dubu` vs `llama.cpp` ([benchmarks](../benchmarks/README.md)).

### `.dubu` on `dubu` vs similar GGUF on `llama.cpp`

| `.dubu` profile | Size vs GGUF peer | `pp512` (tok/s) | Decode `tg64` (tok/s) | Steady RSS / Device GTT (GiB) | Quality |
| --- | --- | ---: | ---: | ---: | ---: |
| `gemma-4-31b-28gb` | 24.08 vs 30.39 GiB `Q8_0` (`−20.8%`) | **226.19** vs 199.4 (`+13.4%`) | **7.72** vs 6.47 (`+19.3%`) | `0.55 / 27.74` vs `2.3 / 31.7` | 88.98% vs 85.65% (`Q8_0`) |
| `qwen4-35b-a3b-20gb` | 17.60 GiB RAM vs 33.75 GiB `Q4_K` (`−47.9%`) | **1,102.4** (`−74.4%` launches) | **47.96** | `17.6 GiB` + SSD PLE | 77.31% (`92%` MATH) |
| `muse-glimmer-1.5-30b-20gb` | 17.49 GiB GPU resident | **326.00** (`+13.8%`, `−68.2%` launches) | **11.13** (`92%` peak BW) | `17.5 GiB` UMA | Bit-exact greedy parity |
| `mistral-5-nano-42gb` | 39.78 vs 55.78 GiB `MXFP4` (`−28.7%`) | **590.79** (`+12.0%` vs `527.60`) | **39.94** (`1.67×` vs `23.9` BW ceiling) | `0.65 GiB` RSS | 80.46% (clean) |

### Multi-node TP2, Concurrent Serving & Media Speed highlights (Strix Halo, ROCm HIP)

- **Concurrent serving (`dubu serve` + `scripts/bench_serving.py`, `--kv-dtype q8`, `0` errors / `0` preemptions):**
  - `qwen4-35b-a3b-20gb` (`--ctx 65536`): cold `C = 1 → 64` scales **`26.5 → 51.9 out tok/s`** (`1.96×`, `17.56 GiB` peak RSS); on ~3k-token 85% shared-prefix prompts (`C = 1..8`), the recurrent prefix cache hits **`74.0%`** cached tokens, **`2.04×–2.12×`** output throughput (`7.3 → 15.3`, `8.3 → 17.6 out tok/s`), and **`−49%..−62%`** TTFT.
  - Head-to-head on `gemma-4-31B-it-Q4_K_M.gguf` (`--ctx 32768`, `dubu-server` vs `llama-server` ROCm HIP): `dubu-server` beats `llama-server` on cold TTFT across all `C = 1..16`, delivers **`19.4` vs `10.1 out tok/s` (`1.92×`)** and **`2.84 s` vs `8.71 s` TTFT (`3.07×`)** at `C = 4` (and **`12.68 s` vs `17.37 s`** TTFT at `C = 16`, **`75.3–75.6%`** live `cached_tokens` via `RadixPrefixIndex`), at **`0.64 GiB`** steady host RSS vs `12.33 GiB` (`19.2×` lower).
  - Head-to-head on GCP NVIDIA L4 (`23034 MiB`, `Qwen2.5-7B-Instruct`, `dubu` `Q4_K_M` vs `vLLM 0.36.0` & `SGLang 1.0.1` `BF16`): **`25 s`** cold start vs `155 s` / `188 s` (**`6.2×–7.5×` faster**), **`7.21 GiB`** peak VRAM vs `19.43` / `21.62 GiB` (**`2.7×–3.0×` less**), **`27.5`–`28.5 out tok/s`** at `C = 1` vs `17.1`–`17.6` (**`+60%`**) with **`74.5%`** live `cached_tokens` (`C = 16..64` high-batch throughput trails `vLLM`/`SGLang` at `143.8–149.3` vs `220.9–609.8 out tok/s`; see [Serve models](serving.md)).
- **`ling-3-3-flash` TP2 (`2× Strix Halo`, `usb4-rdma`):** `tg32` **`10.60 tok/s` (`+23.8%`)**, launches **`−72.2%`** (`100,248 → 27,867`), `usb4-rdma` bandwidth **`+23.8%`** (`1.61 GB/s`).
- **`wan2.2-ti2v-5b` (`W8A8 INT8 convrot` + `EasyCache`):** **`1.97×` faster** and **`−49%` VRAM** vs FP16 baseline.

### Same-GGUF comparison (`gemma-4-31B-it`, `dubu` vs `llama.cpp b13559`)

| Model (same GGUF) | Engine | `pp512` (tok/s) | Decode `tg64` (tok/s) | Steady RSS / Device GTT (GiB) |
| --- | --- | ---: | ---: | ---: |
| `gemma-4-31B-it-Q8_0.gguf` | `dubu` / `llama.cpp` | **265.38** / 199.4 (`+33.1%`) | **6.38** / 6.47 (`−1.4%`) | `0.54 / 34.0` vs `2.3 / 31.7` |
| `gemma-4-31B-it-Q4_K_M.gguf` | `dubu` / `llama.cpp` | **279.35** / 212.5 (`+31.5%`) | **10.39** / 10.61 (`−2.1%`) | `0.51 / 20.7` vs `1.6 / 18.6` |

## Execution Recipes

`engine.recipe = "auto"` selects a hardware- and workload-tuned recipe (or `universal` by default). Inspect with `dubu config recipes` or customize in `dubu.toml`.

- **AMD:** Strix Halo, Gorgon Halo, RDNA 3/4, CDNA, Ryzen iGPU.
- **NVIDIA:** DGX/RTX Spark, RTX Blackwell/Ada, Data Center, Jetson.
- **Apple:** M1–M4, M-series Ultra, M5 Metal 4.
- **Intel, Qualcomm & Edge:** Core Ultra, Arc Discrete, Snapdragon X Series, ARM Mali, CPU.
- **Overlays:** `max-throughput`, `low-memory`, `long-context`, `exact-parity`.

See [Device matrix](engine/device-matrix.md#5-execution-recipes-universal-default--setting-specific-matrix).

[Quantization](quantization.md) · [Formats](formats.md) · [Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md) · [Install](setup.md)
