# Why Dubu works better on UMA

Discrete-GPU stacks (`llama.cpp`, vLLM, TensorRT-LLM) assume separate VRAM and high FLOP/byte ratios. On UMA systems (LPDDR5x shared RAM, ~15–40:1 ALU/byte), decode is bandwidth-bound—unaligned blocks, shared-memory bank conflicts, and register spills directly cut `tok/s`.

| Area | Discrete-GPU stacks | Dubu |
| --- | --- | --- |
| Memory | VRAM/RAM copies | Single shared-RAM budget |
| Weights | Unaligned `Q4_K` / LUTs | Aligned `.dubu` (`DQ2..DQ8`), register-only dequant |
| KV cache | `F16` / `Q8` | Rotated `Q4`/`K4V3`/`K4V2`, `16-split` Flash-Decoding |
| Tuning | Manual flags | Auto `PlatformComputePlan` |
| Scaling | OS paging / NVLink | `io_uring` NVMe + `usb4-rdma` / `usb4-ip` |

## `.dubu` quantizations

- **`UE5M3` scale:** 8× finer than `E8M0` at 1 byte / 32 weights, decoded in 3 ops.
- **Row-Quad packing:** 4 rows/plane, 4× activation reuse, 4× fewer scale reads.
- **Zero-barrier `FWHT_32`:** register butterflies (`~0.03–0.05 ms`/norm) spread outliers.
- **`DQ2..DQ8` + `BlockLDLQ`:** `-83.5%` MSE (`DQ3`) and `-57.2%` (`DQ2`) vs diagonal rounding.

| Benchmark | Baseline | Dubu | Gain |
| --- | --- | --- | --- |
| `DQ4` LLM-Outlier RelL2 (Adreno X2-90) | `Q4_K`: `0.1003` | **`0.0655`** | **-35% error** |
| `DQ4` `[14336×6144]` GEMV (Adreno X2-90) | `Q4_K SoA`: `73.8 GB/s` | **`108.0 GB/s`** | **1.72×** |
| Mistral 5 Nano, `dubu-56gb` (Strix Halo) | `MXFP4`: `11.86 tok/s` | **`22.99 tok/s`** | **1.94×** |
| Mistral 5 Nano, `dubu-42gb` (Strix Halo) | `MXFP4`: `55.78 GiB` | **`25.62 tok/s`** (`39.76 GiB`) | **2.16×** |
| Qwen4-35B-A3B, `dubu-20gb-ssd` (Strix Halo) | `UD-Q4_K_XL`: `106.9 / 24.34` | **`668.9 / 38.03`** | **6.26× / 1.56×** |
| Gemma 4 31B, `dubu-28gb` (Strix Halo) | `Q8_0`: `6.13 tok/s` | **`7.11 tok/s`** (`89.6%` BW) | **1.16×** |

## Rotated KV cache

On Adreno X2-90 (`ctx=8192`), `KV Q4` is `3.76×` smaller and **`6.07×` faster than `F16`**. On Strix Halo (`Gemma 4 31B`, `128K` context, `100%` 32K RULER):

| KV | `128K` size | Footprint | 32K behavioral |
| --- | ---: | ---: | :---: |
| `q8` | `83.2 GiB` | `108.5 GiB` | `83.3%` |
| `q4` | `29.9 GiB` (`-64.0%`) | `56.4 GiB` | **`87.5%`** |
| **`k4v3`** | **`26.4 GiB` (`-68.3%`)** | **`53.0 GiB`** | **`87.5%`** |
| `k4v2` | `22.9 GiB` (`-72.5%`) | `49.6 GiB` | `79.2%` |

## Tuning & scaling

- **Strix Halo (`hip`):** DP4A GEMV `203–244 GB/s`; WMMA prefill `1452–1616 GFLOP/s`.
- **Apple M4 (`metal-native`):** `cmma8` `1205–1333 GFLOP/s`; Qwen4-35B-A3B + SSD PLE in `24 GiB`.
- **Adreno X2-90 (`wgpu`):** `RowChunked` >1 GiB tensors; auto `Q8 -> Q4` KV (**5.85×** prefill).
- **Past 1 host:** Linux `io_uring` NVMe tiering (`SQPOLL | IOPOLL`) + `usb4-rdma` / `usb4-ip`.

[Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md) · [Install](setup.md)
