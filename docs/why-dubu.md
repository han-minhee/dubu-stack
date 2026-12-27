# Why dubu-stack

Dubu is designed for machines where the CPU and GPU share memory, including Apple silicon and AMD Strix Halo. It also supports discrete GPUs, NVMe storage, and clusters.

## Benchmarks

### AMD Strix Halo vs. llama.cpp

These tests measured **prompt processing in tokens per second** at two prompt lengths. The engines used different weight formats, so the results apply to the configurations shown.

#### Mistral 5 Nano

| Engine | Format | 512 tokens | 2,048 tokens |
| --- | --- | ---: | ---: |
| Dubu | 42gb | 441.68 | 486.46 |
| llama.cpp | UD-Q4 | 199.57 | 199.65 |

Dubu processed the 2,048-token prompt at **2.44×** the llama.cpp rate.

#### Muse Glimmer 1.5 30B

| Engine | Format | 512 tokens | 2,048 tokens |
| --- | --- | ---: | ---: |
| Dubu | 28gb | 250.69 | 245.49 |
| llama.cpp | Q8_0 | 243.56 | 241.38 |
| Dubu | 20gb | 256.93 | 243.30 |
| llama.cpp | Q6_K | 262.48 | 259.98 |

#### Test setup

The [December 2026 comparison](https://github.com/han-minhee/dubu-stack/blob/cb42f6711da69d67f99e01a593dbf478dc69d691/docs/engine/peak-targets.md#L22-L34) used one AMD Strix Halo system (`gfx1151`), ROCm HIP, a 4,096-token context and Q8 KV cache. The models stayed in memory. The report identifies `llama-bench` revision `87a9305` but does not specify the Dubu build. See [how to compare both engines on the same GGUF](../benchmarks/README.md#compare-dubu-with-llamacpp).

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
