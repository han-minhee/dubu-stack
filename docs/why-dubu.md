# Why dubu-stack

Dubu is designed for machines where the CPU and GPU share memory, including Apple silicon and AMD Strix Halo. It also supports discrete GPUs, NVMe storage, and clusters.

## Benchmarks

### AMD Strix Halo vs. llama.cpp

We selected these runs for Dubu’s prefill performance. On Gemma 4 31B Q8_0, Dubu processed the prompt at **47% higher throughput** than llama.cpp. Decode rates were within 0.07 tokens/s.

Both engines used the **same GGUF file** for each comparison. Prefill measures prompt processing and decode measures generation after the first token. Both rates are in tokens per second.

#### Gemma 4 31B · Q8_0

| Engine | Prefill | Decode |
| --- | ---: | ---: |
| Dubu | 266.59 | 6.31 |
| llama.cpp | 181.43 | 6.38 |

#### Gemma 4 31B · Q4_K_M

| Engine | Prefill | Decode |
| --- | ---: | ---: |
| Dubu | 280.05 | 10.32 |
| llama.cpp | 194.13 | 10.35 |

#### Qwen3 4B · Q4_K_M

| Engine | Prefill | Decode |
| --- | ---: | ---: |
| Dubu | 1859.47 | 54.09 |
| llama.cpp | 1513.57 | 61.92 |

#### Test setup

On December 27, 2026, we ran [Dubu](https://github.com/han-minhee/dubu-stack/tree/4a6040881a3620cab765872294b5ac1b1e941f0d) and [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/6a72ead8115d17ffe8d37bd32d49cd1135548f96) separately on one Ryzen AI Max+ 395 with Radeon 8060S graphics and 128 GiB of unified memory. Both used ROCm HIP, a 4,096-token context and an 8-bit KV cache.

Each rate is the median of three warm runs with the [same 512 input tokens](../benchmarks/README.md#replay-a-fixed-request) and a 32-token output limit. We used the internal timings from `dubu bench run` and `llama-server`. Model loading and network time are excluded.

### One 422B model across two PCs

Dubu processed **229.88 prompt tokens/s** and generated **15.34 tokens/s** with NemoChonk Flash 422B A24B Preview. Two AMD Strix Halo PCs with 128 GiB each split the model over [USB4 RDMA](usb4.md) using one 40 Gb/s cable.

The December 25, 2026 [throughput test](https://github.com/han-minhee/dubu-stack/blob/4a6040881a3620cab765872294b5ac1b1e941f0d/docs/engine/peak-targets.md#L33) used the `200gb-2node` profile, HIP, two-way tensor parallelism, a 512-token prompt and 32 generated tokens. Longer generations may give different rates.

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

[Quantization](quantization.md) · [Formats](formats.md) · [Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md) · [Install](setup.md)
