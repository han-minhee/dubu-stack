# Why dubu-stack

Dubu is designed for machines where the CPU and GPU share memory, including Apple silicon and AMD Strix Halo. It also supports discrete GPUs, NVMe storage, and clusters.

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
