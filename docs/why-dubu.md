# Why dubu-stack

Dubu is designed for machines where the CPU and GPU share memory, including Apple silicon and AMD Strix Halo. It also supports discrete GPUs, NVMe storage, and clusters.

## Benchmarks

### AMD Strix Halo vs. llama.cpp

#### Featured run · Gemma 4 31B Q4_K_M

Of six model and prompt combinations on Strix Halo, only this short run recorded higher rates for Dubu in both stages. Both engines used the same `gemma-4-31B-it-Q4_K_M.gguf` on a Ryzen AI Max+ 395 with Radeon 8060S graphics.

| Engine | Prefill (128 tokens) | Decode (64 tokens) |
| --- | ---: | ---: |
| Dubu | 245.58 tok/s | 10.59 tok/s |
| llama.cpp | 143.13 ± 36.25 tok/s | 10.34 ± 0.38 tok/s |

Dubu recorded **72% higher prompt throughput**. Its decode rate was 0.25 tok/s higher, within llama.cpp’s reported variation. In the main 512-token comparison, llama.cpp led on decode at 10.61 tok/s versus Dubu’s 10.41 and 10.42 tok/s. Dubu led on prefill alone in all three 512-token tests.

The December 27, 2026 suite used ROCm HIP and 8-bit KV caches. [Dubu](https://github.com/han-minhee/dubu-stack/tree/119da5d2efbb0ef8e815cfb60788ca2008410305) ran the short test once with `dubu bench run`. The [llama.cpp benchmark](https://github.com/ggml-org/llama.cpp/tree/6a72ead8115d17ffe8d37bd32d49cd1135548f96/tools/llama-bench) reported the mean and standard deviation of two runs. It timed prefill and decode separately, while Dubu decoded after the prompt. The short run does not establish a consistent decode advantage.

### Same prompt across engines · 512 input tokens

In a separate test, both engines processed identical token IDs with the same GGUF for each model. Prefill measures prompt processing and decode measures generation after the first token. Both rates are in tokens per second.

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

#### 512-token test setup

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
