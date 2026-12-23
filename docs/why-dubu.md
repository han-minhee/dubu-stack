# Why dubu-stack works better on UMA

Most inference engines assume discrete GPUs with dedicated VRAM. On systems with integrated GPUs, the CPU and GPU share the same system memory, so memory bandwidth and data layout determine speed.

| Area | Discrete-GPU stacks | dubu-stack |
| --- | --- | --- |
| Memory | Separate VRAM and RAM copies | Single shared-memory budget |
| Weights | CPU-oriented block layouts | GPU-aligned unified-memory formats |
| KV cache | High-precision defaults | Compact rotated low-bit cache |
| Tuning | Manual flags per device | Automatic per-device selection |
| Scaling | Single-host limits | Storage tiering and multi-host USB4 |

## Unified-memory quantizations

- **GPU-aligned layouts:** Weights and scales are arranged for clean GPU memory reads without lookup-table stalls.
- **Outlier smoothing:** Rotating weights before quantization spreads extreme values so lower-bit formats preserve output quality.
- **Budget-aware precision:** Mixed-precision quantization allocates more bits to sensitive layers and fewer to bulk layers so large models fit comfortably in available RAM.

## Compact KV cache

- Rotating keys and values lets dubu-stack store long-context attention caches at lower precision, cutting memory use substantially without hurting long-context retrieval.
- Parallelized decode attention keeps integrated GPU cores busy as context grows.

## Automatic tuning and scaling

- **Hardware-aware runtime:** dubu inspects the host GPU, memory budget, and OS limits at startup to pick kernels, batch sizes, and memory settings automatically.
- **Beyond one host's RAM:** Cold weights can stream from fast local storage, and models that exceed one machine's memory can split across hosts over USB4.

[Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md) · [Install](setup.md)
