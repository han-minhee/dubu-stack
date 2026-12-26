# Why dubu-stack

Dubu is designed for machines where the CPU and GPU share memory, including Apple silicon and AMD Strix Halo. It also supports discrete GPUs, NVMe storage, and clusters.

## Benchmarks

### One 422B model across two PCs

Dubu processed **229.88 prompt tokens/s** and generated **15.34 tokens/s** with NemoChonk Flash 422B A24B Preview. Two AMD Strix Halo PCs with 128 GiB each split the model over [USB4 RDMA](usb4.md) using one 40 Gb/s cable.

The December 25, 2026 [throughput test](https://github.com/han-minhee/dubu-stack/blob/4a6040881a3620cab765872294b5ac1b1e941f0d/docs/engine/peak-targets.md#L33) used the `200gb-2node` profile, HIP, two-way tensor parallelism, a 512-token prompt and 32 generated tokens. Longer generations may give different rates.

### Qwen4 quality vs. llama.cpp

On Qwen4-35B-A3B, Dubu’s `20gb` profile matched llama.cpp Q8 on GSM8K and BBH. Q8 scored higher on the other four tests.

| Task | Dubu 20gb | Dubu 42gb | llama.cpp Q8 |
| --- | ---: | ---: | ---: |
| MMLU-Pro | 85.7% | 82.1% | 89.3% |
| IFEval | 72.0% | 76.0% | 76.0% |
| MATH-500 (flexible) | 92.0% | 92.0% | 96.0% |
| GSM8K | 76.0% | 72.0% | 76.0% |
| HumanEval+ | 52.0% | 48.0% | 96.0% |
| BBH | 85.2% | 85.2% | 85.2% |

These three runs used `lm-eval` with reasoning enabled on December 24, 2026. The evaluation was partial. Different weight formats can affect scores, so these results apply only to the configurations shown. For a speed comparison, [benchmark both servers on matched inputs](../benchmarks/README.md#compare-dubu-with-llamacpp).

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
