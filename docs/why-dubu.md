# Why Dubu works better on UMA

Most local AI stacks (`llama.cpp`/`ggml`, vLLM/Marlin, TensorRT-LLM) assume discrete GPUs: separate VRAM over PCIe, high FLOPs-to-byte ratios (~300:1 on H100), and legacy CPU-oriented block formats (`144 B` `Q4_K`, `18 B` `Q4_0`, `34 B` `Q8_0`).

On Unified Memory Architecture (UMA) systems—AMD Strix Halo (~256 GB/s), Apple M4 (120 GB/s), and Qualcomm Snapdragon X2 (`Adreno X2-90`, ~228 GB/s)—the CPU and GPU share one pool of LPDDR5x memory at roughly 15–40:1 ALU/byte. Single-request decode is memory-bandwidth bound (~0.25–2.0 FLOP/byte), so unaligned bursts, shared-memory bank conflicts, and register spills directly lower tokens per second.

Dubu (**D**istributed **U**nified **B**ackend for **U**MA) is built in pure Rust + CubeCL `0.11.4` around integrated GPUs and shared RAM.

## Discrete-GPU stacks vs Dubu

| Area | Discrete-GPU stacks | Dubu (UMA-native) |
| --- | --- | --- |
| Memory layout | Separate VRAM/RAM assumptions and staging copies | Single shared-RAM budget across weights, KV cache, scratch, and OS |
| Weight quantization | Unaligned CPU block structs (`144 B` `Q4_K`) or LUTs that stall on portable GPUs | Aligned `.dubu` ladder with `UE5M3` scales, Row-Quad packing, `FWHT_32` rotation, and register-only dequant |
| KV cache | `F16` / `Q8` caches with low wave occupancy at long context | Hadamard-rotated `Q4`, `K4V3`, and `K4V2` with `16-split` Flash-Decoding |
| Platform scheduling | Manual flags per OS, GPU, and backend | Automatic `PlatformComputePlan` per subgroup width, LDS, matrix units, and OS heap limits |
| Cold MoE / large tables | Generic OS paging or host-GPU thrash | Zero-dependency Linux `io_uring` (`SQPOLL \| IOPOLL`, fixed buffers) NVMe tiering |
| Multi-node scaling | Homogeneous NVLink/InfiniBand assumptions | Heterogeneous TP/PP over `usb4-rdma`, cross-OS `usb4-ip`, and TCP |

## UMA-native weight quantizations (`.dubu`)

- **`UE5M3` 8-bit unsigned float scale (`0.25 bpw / 32 weights`):** 8× finer scale resolution than `E8M0` at the same 1-byte cost, decoded branchlessly in 3 ops.
- **Row-Quad 4-row-in-1-`u32` scale packing:** Each plane computes 4 output rows at once, reuses activations 4× in registers, and cuts scale DRAM reads by 4×.
- **Zero-barrier online `FWHT_32` rotation:** 5 `plane_shuffle_xor` butterflies in registers (~0.03–0.05 ms amortized per layer norm) spread outliers before quantization.
- **Branchless register dequantization:** Magic-constant `u4 -> f32` and 4-op bitwise `E2M1` avoid shared-memory LUT bank conflicts on 64-wide subgroups.
- **Mixed-precision ladder + `BlockLDLQ`:** `DQ2` (`2.25 bpw`), `DQ3` (`3.25 bpw`), `DQ3X` (`3.375 bpw`), progressive `DQ4` (`4.25 bpw`), `DQ5` (`5.25 bpw`), `DQ6` (`6.25 bpw`), and `DQ8` (`8.25 bpw`). Correlated-Hessian `BlockLDLQ` cuts reconstruction MSE by **83.5%** on `DQ3` and **57.2%** on `DQ2` versus diagonal rounding (`dubu quantize --size <SIZE> --recipe budget --block-ldlq`).

### Measured wins on core models

| Benchmark | Baseline | Dubu result | Delta |
| --- | --- | --- | --- |
| `DQ4` (`4.25 bpw`) `[1024×4096]` LLM-Outlier RelL2 (Adreno X2-90) | `Q4_K`: `0.1003` | **`0.0655`** | **35% lower error** |
| `DQ4` Full `B=1` `[14336×6144]` GEMV (Adreno X2-90) | `Q4_K SoA`: `73.8 GB/s` (`0.747 ms`) | **`108.0 GB/s`** (`0.434 ms`) | **1.72× faster** |
| `Mistral 5 Nano` on Strix Halo, `dubu-56gb` | Native `MXFP4`: `11.86 tok/s` (`@512`) | **`22.99 tok/s`**, `7.1129` PPL, `0.0204` KLD, `100%` RULER | **1.94× decode** |
| `Mistral 5 Nano` on Strix Halo, `dubu-42gb` | Native `MXFP4`: `55.78 GiB` disk | **`25.62 tok/s`** (`@512`) in `39.76 GiB`, `100%` RULER | **2.16× decode** |
| `Qwen4-35B-A3B` on Strix Halo, `dubu-20gb-ssd` | `UD-Q4_K_XL`: `106.9` prefill / `24.34` decode | **`668.9` prefill / `38.03` decode**, `100%` RULER | **6.26× prefill / 1.56× decode** |
| `Gemma 4 31B` on Strix Halo, `dubu-28gb` | `Q8_0` ref: `6.13 tok/s` decode | **`128.4` prefill / `7.11` decode** (`89.6%` BW), `100%` RULER | **1.16× decode** |

## Rotated low-bit KV cache (`Q4`, `K4V3`, `K4V2`) & Split-K Flash-Decoding

Orthogonal `FWHT` rotation preserves `Q·K` dot products while compressing keys and values. `16-split` Flash-Decoding keeps hundreds of workgroups active on integrated GPUs at long context lengths.

- **Adreno X2-90 (`ctx=8192`):** `KV Q4` uses `2.125 B/elem` per head (`3.76×` smaller than `F16`) and runs **`6.07×` faster than `F16`** (`1.648 ms` vs `10.012 ms`).
- **Strix Halo (`Gemma 4 31B dubu-28gb`, `ctx=131072`):**

| KV dtype | `128K` KV size | `128K` UMA footprint | `32K` RULER | `32K` behavioral | Degeneracy |
| --- | ---: | ---: | :---: | :---: | :---: |
| `q8` | `83200.00 MiB` | `108.46 / 112.69 GiB` | `4/4` (`100%`) | `83.3%` | `0.00%` |
| `q4` | `29920.00 MiB` (`-64.0%`) | `56.42 / 112.69 GiB` | `4/4` (`100%`) | **`87.5%`** | `0.00%` |
| **`k4v3`** | **`26400.00 MiB` (`-68.3%`)** | **`52.99 / 112.69 GiB`** | **`4/4` (`100%`)** | **`87.5%`** | **`0.00%`** |
| `k4v2` | `22880.00 MiB` (`-72.5%`) | `49.55 / 112.69 GiB` | `4/4` (`100%`) | `79.2%` | `0.00%` |

FWHT KV dtypes are gated by an explicit architecture allowlist (enabled on **Gemma 4 31B**) so unsupported models fail explicitly instead of silently losing accuracy.

## Automatic per-platform adaptation (`PlatformComputePlan`)

`PlatformComputePlan` probes subgroup width (`Wave16` / `Wave32` / `Wave64`), shared memory, matrix units (`16×16×16` RDNA WMMA, `8×8×8` Apple CMMA, DP4A, Adreno Row-Quad/vec4), and OS heap limits:

- **AMD Strix Halo (`rocm-hip`):** DP4A GEMV reaches `203–244 GB/s` (`89–108%` of `Q8_0 STREAM Ref`) and `B=64` WMMA prefill reaches `1452–1616 GFLOP/s`.
- **Apple M4 (`metal-native`):** `cmma8` prefill reaches `1205–1333 GFLOP/s`, running `Qwen4-35B-A3B` with SSD-offloaded PLE tables at `80.6` prefill / `23.97` decode tok/s in `24 GiB`.
- **Snapdragon X2 (`Adreno X2-90`, `wgpu`):** `RowChunked` splits tensors over `wgpu`'s 1 GiB allocation cap, periodic layer sync prevents Windows TDR resets, and automatic `Q8 -> Q4` KV step-down fits `Gemma 4 31B dubu-28gb-auto` with zero flags (`pp512`: `3.3 -> 19.3 tok/s`, **5.85×**).

## Scaling past single-host RAM

- **Linux `io_uring` NVMe tiering:** Zero-dependency `SQPOLL | IOPOLL` with fixed registered buffers streams cold experts and Engram tables from NVMe (used by `Qwen4-35B-A3B` PLE tables and `DeepSeek V4.1 Flash` `188.83 GiB` Engram).
- **Multi-node USB4 (`dubu-dist`):** Supports Linux `usb4-rdma` (disjoint ping-pong RDMA slots + fused BF16 AllReduce) and cross-OS `usb4-ip` (Windows USB4NET, macOS Thunderbolt Bridge, Linux `thunderbolt-net`) to serve models like **DeepSeek V4.1 Flash** (`200gb-2node`, `89.06 GiB/node` resident).

## Further reading

- [Serve models](serving.md)
- [Tested systems](systems.md)
- [Multi-node USB4](usb4.md)
- [Install & setup](setup.md)
