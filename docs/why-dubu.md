# Why Dubu works better on UMA

Most local AI stacks assume discrete GPUs with separate VRAM. On integrated GPUs where CPU and GPU share memory, performance depends on reading fewer bytes cleanly without stalling shaders or wasting RAM on copies.

| Area | Discrete-GPU stacks | Dubu |
| --- | --- | --- |
| Memory | Separate VRAM/RAM copies | Single shared-RAM budget |
| Weights | Unaligned CPU blocks | Aligned `.dubu` formats |
| KV cache | Large `F16` / `Q8` caches | Compact rotated `q4` / `k4v3` / `k4v2` |
| Tuning | Manual flags per device | Automatic `PlatformComputePlan` |
| Scaling | Generic OS paging | NVMe offload and USB4 links |

## UMA quantizations (`.dubu`)

- **Shared-memory alignment:** Packs weights and scales cleanly so integrated GPUs avoid unaligned loads and lookup-table stalls.
- **Hadamard outlier smoothing:** Rotates weights before quantization to spread outliers and keep accuracy high at lower bit widths.
- **Budget-aware precision:** Builds size-tiered `.dubu` files that fit a target RAM ceiling (`dubu quantize --recipe budget --block-ldlq`).

Highlights on the core models:

- **Mistral 5 Nano:** About 2× faster decode than upstream `MXFP4` in a smaller footprint on Strix Halo.
- **Qwen4-35B-A3B:** Faster prefill and decode than `UD-Q4_K_XL` at a smaller size with full retrieval.
- **Gemma 4 31B:** Faster decode than `Q8_0` on Strix Halo while keeping retrieval intact.

## Rotated KV cache

- Compresses attention cache with rotated `q4`, `k4v3`, and `k4v2` formats, cutting long-context memory by more than half (up to ~70% on Gemma 4 31B).
- Uses split-K Flash-Decoding so integrated GPU cores stay busy at long contexts instead of stalling.

## Hardware adaptation & scaling

- **`PlatformComputePlan`:** Automatically picks kernels, batch caps, tensor chunking, and KV fallback for each platform.
- **Beyond one machine:** Streams cold weights and tables from NVMe with Linux `io_uring`, and splits larger models across hosts over USB4 (`usb4-rdma` / `usb4-ip`).

[Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md) · [Install](setup.md)
