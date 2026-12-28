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
- **Automatic tuning:** `ComputePlan` adapts kernels, batch caps, WDDM spillover, and `q8 -> q4` KV step-down with saved per-device calibration.
- **SSD and USB4 scaling:** Stream cold MoE experts and PLE tables from NVMe SSD, or split models across N nodes over `usb4-ip`, `usb4-rdma`, or TCP.
- **Serving and media:** Router Mode (sleep/wake), OpenAI/Responses/Realtime APIs, and prioritized ComfyUI audio/image/video jobs.

## Trade-offs

- **vLLM / SGLang:** Better for rack-scale multi-GPU fleets serving hundreds of concurrent users.
- **MLX:** Better for Python-first training or research loops exclusively on Mac (`dubu-elastic` covers calibration for `dubu-stack`).
- **`llama.cpp`:** May add niche or brand-new GGUF architectures sooner.

## Measured snapshot (Strix Halo `gfx1151`, ROCm HIP, 2026-12-27)

Matched `q8` KV runs on 128 GiB unified memory comparing `dubu` (`119da5d` / `6771d5c`) against `llama.cpp b13559` (`6a72ead`) at stock clocks (`1400–1500 MHz`). See [benchmarks/README.md](../benchmarks/README.md) for reproduction commands.

| Model | Engine | `pp512` (tok/s) | Decode `tg64` (tok/s) | Peak RSS / GTT (GiB) |
| --- | --- | ---: | ---: | ---: |
| `gemma-4-31B-it-Q8_0.gguf` | `dubu` / `llama.cpp` | 265.9 / 199.4 (`+33.3%`) | 6.35 / 6.47 (`−1.9%`) | `32.9 / 38.2` vs `2.3 / 31.7` |
| `gemma-4-31B-it-Q4_K_M.gguf` | `dubu` / `llama.cpp` | 280.7 / 212.5 (`+32.0%`) | 10.42 / 10.61 (`−1.8%`) | `19.1 / 25.0` vs `1.6 / 18.6` |
| `Qwen3-4B-Q4_K_M.gguf` | `dubu` / `llama.cpp` | 1863.5 / 1503.9 (`+23.9%`) | 53.57 / 65.16 (`−17.8%`) | `3.5 / 5.2` vs `0.9 / 3.0` |

*`llama-server` mmaps weights outside RSS; compare **Device GTT** for GPU-mapped unified memory.*

Similar-accuracy `.dubu` vs GGUF (`lm-eval 0.4.13`, `n=117`, `avg4` across GSM8K/IFEval/MATH-500/BBH):

| `.dubu` profile | Size vs GGUF peer | `pp512` (tok/s) | Decode (tok/s) | `lm-eval avg4` |
| --- | --- | ---: | ---: | ---: |
| `gemma-4-31b-28gb` | 24.08 vs 30.39 GiB `Q8_0` (`−20.8%`) | 229.4 vs 199.4 (`+15.0%`) | 7.60 vs 6.47 (`+17.5%`) | 88.98% vs 85.65% (`Q8_0`) |
| `gemma-4-31b-20gb` | 16.08 vs 17.07 GiB `Q4_K_M` (`−5.8%`) | 160.7 vs 212.5 (`−24.4%`) | 10.41 vs 10.61 (`−1.9%`) | 83.89% vs 88.15% (`Q4_K_M`) |
| `mistral-5-nano-42gb` | 39.78 vs 55.78 GiB `MXFP4` (`−28.7%`) | 491.2 (vs `—`) | 39.56 (vs `23.9` BW ceiling) | 80.46% (clean) |

[Quantization](quantization.md) · [Formats](formats.md) · [Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md) · [Install](setup.md)
