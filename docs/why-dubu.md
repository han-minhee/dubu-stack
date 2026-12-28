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
| Serving | Chat API | High-batch OpenAI | Local server | OpenAI, Realtime, ComfyUI |

## Highlights

- **Unified Rust backend:** One CubeCL/CubeK kernel stack across HIP, Metal, WGPU, CUDA, CPU, and optional NPU offload.
- **Row-Quad quantization:** GPU-aligned `.dubu` formats (`DQ2`–`DQ8`), `UE5M3` scales, `FWHT-32` rotation, progressive planes, and rotated KV. See [Quantization](quantization.md).
- **Universal default + setting-specific execution recipes:** `engine.recipe = "auto"` resolves `(TargetFamily, adapter/arch, backend, RAM tier, ModelArch, is_moe)` to hardware- and workload-tuned `ExecutionRecipe` presets (or falls back to the optimized `universal` baseline), with `--recipe <name>`, `dubu config recipes`, and `[recipes.<name>]` `extends` overrides.
- **Automatic tuning:** `ComputePlan` adapts kernels, batch caps, WDDM spillover, and `q8 -> q4` KV step-down with saved per-device calibration.
- **SSD and USB4 scaling:** Stream cold MoE experts and PLE tables from NVMe SSD, or split models across N nodes over `usb4-ip`, `usb4-rdma`, or TCP.
- **Serving and media:** Router Mode (sleep/wake), OpenAI/Responses/Realtime APIs, and prioritized ComfyUI audio/image/video jobs.

## Trade-offs

- **vLLM / SGLang:** Better for rack-scale multi-GPU fleets serving hundreds of concurrent users.
- **MLX:** Better for Python-first training or research loops exclusively on Mac (`dubu-elastic` covers calibration for `dubu-stack`).
- **`llama.cpp`:** May add niche or brand-new GGUF architectures sooner.

## Measured snapshot (Strix Halo `gfx1151`, ROCm HIP, 2026-12-28)

Matched `ctx=4096`, `q8` KV, `512` in / `64` out runs on 128 GiB unified memory (`gpu02`, stock `1400 MHz`, 3-trial medians, `auto` → `strix-halo-gemma4`) comparing `dubu` against `llama.cpp b13559`. See [benchmarks/README.md](../benchmarks/README.md) for reproduction commands.

### `.dubu` on `dubu` vs similar GGUF on `llama.cpp`

Quality uses `lm-eval 0.4.13` (`n=117`, `avg4` across GSM8K/IFEval/MATH-500/BBH):

| `.dubu` profile | Size vs GGUF peer | `pp512` (tok/s) | Decode `tg64` (tok/s) | Steady RSS / Device GTT (GiB) | `lm-eval avg4` |
| --- | --- | ---: | ---: | ---: | ---: |
| `gemma-4-31b-28gb` | 24.08 vs 30.39 GiB `Q8_0` (`−20.8%`) | **226.19** vs 199.4 (`+13.4%`) | **7.72** vs 6.47 (`+19.3%`) | `0.55 / 27.74` vs `2.3 / 31.7` | 88.98% vs 85.65% (`Q8_0`) |
| `gemma-4-31b-20gb` | 16.08 vs 17.07 GiB `Q4_K_M` (`−5.8%`) | **212.01** vs 212.5 (`−0.2%`) | **10.44** vs 10.61 (`−1.6%`) | `0.57 / 19.81` vs `1.6 / 18.6` (`18.45` `low-memory`) | 83.89% vs 88.15% (`Q4_K_M`) |
| `mistral-5-nano-42gb` | 39.78 vs 55.78 GiB `MXFP4` (`−28.7%`) | 491.2 (vs `—`) | 39.56 (vs `23.9` BW ceiling) | — | 80.46% (clean) |

### Same-GGUF comparison (`gemma-4-31B-it`, `dubu` vs `llama.cpp b13559`)

| Model (same GGUF) | Engine | `pp512` (tok/s) | Decode `tg64` (tok/s) | Steady RSS / Device GTT (GiB) |
| --- | --- | ---: | ---: | ---: |
| `gemma-4-31B-it-Q8_0.gguf` | `dubu` / `llama.cpp` | **265.38** / 199.4 (`+33.1%`) | **6.38** / 6.47 (`−1.4%`) | `0.54 / 34.0` vs `2.3 / 31.7` |
| `gemma-4-31B-it-Q4_K_M.gguf` | `dubu` / `llama.cpp` | **280.54** / 212.5 (`+32.0%`) | **10.18** / 10.61 (`−4.1%`) | `0.54 / 20.7` vs `1.6 / 18.6` |

## Universal Default & Setting-Specific Execution Recipes

`dubu` ships with an optimized `universal` default (safe kernel fusions, reusable scratch, dense SSD guard, and GPU graphs where supported) plus setting-specific built-in recipes selected automatically by `engine.recipe = "auto"`:

- **AMD:** `strix-halo-gemma4`, `strix-halo-moe`, `strix-halo-muse`, `gorgon-halo-uma`, `amd-rdna4-discrete` (RX 9070 / `gfx12`), `amd-rdna3-discrete` (RX 7900 / `gfx11`), `amd-cdna-datacenter` (MI300X/MI325X/MI350X), `amd-ryzen-igpu` (890M/780M).
- **NVIDIA:** `nvidia-dgx-spark` (GB10 / RTX Spark 128 GiB UMA), `nvidia-rtx-blackwell` (RTX 50-series `sm_120`), `nvidia-rtx-ada` (RTX 40-series / L4 / L40S / T4), `nvidia-datacenter` (A100/H100/H200/B200/B300/GB200/GB300/GH200), `nvidia-jetson-uma` (Thor/Orin).
- **Apple:** `apple-silicon-uma` (M1–M4 Base/Pro/Max), `apple-m-ultra` (M3/M4 Ultra 192–512 GiB), `apple-m5-metal4` (M5+ `cooperative_tensor`).
- **Intel, Qualcomm, Mobile & CPU:** `intel-arc-discrete` (Arc B580/B570/A770), `intel-core-ultra` (Lunar/Panther/Arrow Lake iGPU + NPU), `snapdragon-adreno` (X1/X2/X3), `arm-mali` (G715/G720/G925), `cpu-fallback`.
- **Workload overlays & custom recipes:** `--recipe max-throughput`, `--recipe low-memory`, `--recipe long-context`, `--recipe exact-parity`, or custom `[recipes.<name>]` tables in `dubu.toml` inheriting from `extends = "auto"` or any built-in recipe. Run `dubu config recipes` to inspect all options on the current host. See [Device matrix](engine/device-matrix.md#5-execution-recipes-universal-default--setting-specific-matrix).

[Quantization](quantization.md) · [Formats](formats.md) · [Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md) · [Install](setup.md)
