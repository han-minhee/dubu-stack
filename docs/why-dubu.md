# Why Dubu works better on UMA

Most local AI stacks (`llama.cpp`/`ggml`, vLLM/Marlin, TensorRT-LLM) were designed around discrete GPUs: separate VRAM over PCIe, high FLOPs-to-byte ratios (~300:1 on H100), and legacy CPU-oriented block formats (`144 B` `Q4_K`, `18 B` `Q4_0`, `34 B` `Q8_0`).

On Unified Memory Architecture (UMA) systems—such as AMD Strix Halo (~256 GB/s), Apple M4 (120–546 GB/s), and Qualcomm Snapdragon X2 (`Adreno X2-90`, ~228 GB/s)—the CPU and GPU share one pool of LPDDR5x memory at roughly 15–40:1 ALU/byte. Single-request decode (`B = 1..8`) is strictly memory-bandwidth bound (~0.25–2.0 FLOP/byte). Unaligned memory bursts, shared-memory bank conflicts, and register spills directly reduce tokens per second.

Dubu (**D**istributed **U**nified **B**ackend for **U**MA) is built in pure Rust + CubeCL `0.11.4` around the physics of integrated GPUs and shared RAM.

## Discrete-GPU stacks vs Dubu

| Area | Discrete-GPU stacks | Dubu (UMA-native) |
| --- | --- | --- |
| Memory layout | Separate VRAM/RAM assumptions and staging copies | Single shared-RAM budget across weights, KV cache, scratch, and OS |
| Weight quantization | Unaligned CPU block structs (`144 B` `Q4_K`) or LUTs that stall on portable GPUs | Aligned `.dubu` ladder with `UE5M3` scales, Row-Quad packing, `FWHT_32` rotation, and register-only dequant |
| KV cache | `F16` / `Q8` caches with low wave occupancy at long context | Hadamard-rotated `Q4`, `K4V3`, and `K4V2` with `16-split` Flash-Decoding |
| Platform scheduling | Manual flags per OS, GPU, and backend | Automatic `PlatformComputePlan` per subgroup width, LDS, matrix units, and OS heap limits |
| Cold MoE / large tables | Generic OS paging or host-GPU thrash | Zero-dependency Linux `io_uring` (`SQPOLL \| IOPOLL`, fixed buffers) NVMe tiering |
| Multi-node scaling | Homogeneous NVLink/InfiniBand assumptions | Heterogeneous `2`/`4`/`8`-node TP/PP over `usb4-rdma`, cross-OS `usb4-ip`, and TCP |

## UMA-native weight quantizations (`.dubu`)

All quantizers live in [`crates/dubu-core/src/uma_quant.rs`](../crates/dubu-core/src/uma_quant.rs) and GPU kernels in [`crates/dubu-kernels/src/uma_quant_kernels.rs`](../crates/dubu-kernels/src/uma_quant_kernels.rs).

### Core primitives

- **`UE5M3` 8-bit unsigned float scale (`0.25 bpw / 32 weights`):** Uses a 5-bit exponent (bias 17) and 3-bit mantissa covering `[2^-16, 30720]`, giving 8× finer scale resolution than `E8M0` at the same 1-byte cost. Decodes branchlessly in 3 bitwise ops.
- **Row-Quad 4-row-in-1-`u32` scale packing:** Each 64-lane plane computes 4 output rows at once, reuses activations 4× in registers, and packs all 4 rows' `UE5M3` bytes into a single `u32`—cutting scale DRAM reads by 4×.
- **Zero-barrier online `FWHT_32` rotation:** `fwht_block32_shuffle_kernel` performs 5 `plane_shuffle_xor` butterflies entirely in registers (0 shared memory, 0 barriers, ~0.03–0.05 ms amortized once per layer norm) to spread heavy-tailed LLM outliers before quantization.
- **Branchless register dequantization:** IEEE-754 magic-constant `u4 -> f32` and 4-op bitwise `E2M1` avoid shared-memory codebook LUT bank conflicts on 64-wide subgroups.
- **Mixed-precision ladder + `BlockLDLQ`:** Formats span `DQ2` (`2.25 bpw`), `DQ3` (`3.25 bpw`), `DQ3X` (`3.375 bpw`), progressive `DQ4` (`4.25 bpw`), `DQ5` (`5.25 bpw`), `DQ6` (`6.25 bpw`), and `DQ8` (`8.25 bpw`). Correlated-Hessian `BlockLDLQ` cuts reconstruction MSE by **83.5%** on `DQ3` and **57.2%** on `DQ2` versus diagonal rounding, paired with convex `4^{-b}` budget planning (`dubu quantize --recipe budget --size <SIZE> --block-ldlq`).

### Measured wins

All figures below come from [quantization research](engine/quantization-research.md) on live hardware:

| Benchmark | Baseline | Dubu result | Delta |
| --- | --- | --- | --- |
| `DQ4` (`4.25 bpw`) `[1024×4096]` LLM-Outlier RelL2 (Adreno X2-90) | `Q4_K`: `0.1003` | **`0.0655`** | **35% lower error** |
| `DQ4` Full `B=1` `[14336×6144]` GEMV (Adreno X2-90) | `Q4_K SoA`: `73.8 GB/s` (`0.747 ms`) | **`108.0 GB/s`** (`0.434 ms`) | **1.72× faster** |
| `Mistral-5-Nano` (`95B-A7B`) on Strix Halo, `dubu-56gb` | Native `MXFP4`: `11.86 tok/s` (`@512`), `7.1245` PPL | **`22.99 tok/s`**, `7.1129` PPL, `0.0204` mean KLD, `100%` RULER | **1.94× decode** |
| `Mistral-5-Nano` (`95B-A7B`) on Strix Halo, `dubu-42gb` | Native `MXFP4`: `55.78 GiB` disk, `11.86 tok/s` | **`25.62 tok/s`** (`@512`) in `39.76 GiB`, `100%` RULER | **2.16× decode** |
| `Qwen4-35B-A3B` on Strix Halo, `dubu-20gb-ssd` | `UD-Q4_K_XL`: `106.9` prefill / `24.34` decode | **`668.9` prefill / `38.03` decode**, `100%` RULER, `0%` degen | **6.26× prefill / 1.56× decode** |
| `Gemma-4-31B` on Strix Halo, `dubu-28gb` | `Q8_0` ref: `6.13 tok/s` decode | **`128.4` prefill / `7.11` decode** (`89.6%` BW), `0.102` KLD, `100%` RULER | **1.16× decode** |

## Rotated low-bit KV cache (`Q4`, `K4V3`, `K4V2`) & Split-K Flash-Decoding

Orthogonal `FWHT` rotation preserves `Q·K` dot products while compressing keys and values into aligned 4-bit, 4/3-bit, or 4/2-bit layouts. Pairing this with `16-split` Flash-Decoding keeps hundreds of workgroups in flight instead of starving integrated GPU shaders at long context lengths.

- **Adreno X2-90 (`ctx=8192`):** `KV Q4` uses `2.125 B/elem` per head (`3.76×` smaller than `F16`) and runs **`6.07×` faster than `F16`** (`1.648 ms` vs `10.012 ms`).
- **Strix Halo (`Gemma-4-31B dubu-28gb`, `ctx=131072`):**

| KV dtype | `128K` KV size | `128K` UMA footprint | `32K` RULER | `32K` behavioral | Degeneracy |
| --- | ---: | ---: | :---: | :---: | :---: |
| `q8` | `83200.00 MiB` | `108.46 / 112.69 GiB` | `4/4` (`100%`) | `83.3%` | `0.00%` |
| `q4` | `29920.00 MiB` (`-64.0%`) | `56.42 / 112.69 GiB` | `4/4` (`100%`) | **`87.5%`** | `0.00%` |
| **`k4v3`** | **`26400.00 MiB` (`-68.3%`)** | **`52.99 / 112.69 GiB`** | **`4/4` (`100%`)** | **`87.5%`** | **`0.00%`** |
| `k4v2` | `22880.00 MiB` (`-72.5%`) | `49.55 / 112.69 GiB` | `4/4` (`100%`) | `79.2%` | `0.00%` |

To prevent silent accuracy regressions, FWHT KV dtypes (`Q4`, `K4V3`, `K4V2`) are gated by an explicit positive architecture allowlist (`Gemma4` and `MiniMaxM3`). Unsupported overrides return a clear error instead of falling back silently.

## Automatic per-platform adaptation (`PlatformComputePlan`)

Instead of forcing users to guess tile sizes, sync cadences, or KV formats, `PlatformComputePlan` probes the running host's subgroup width (`Wave16` / `Wave32` / `Wave64`), shared memory, matrix hardware (`16×16×16` RDNA WMMA, `8×8×8` Apple Metal CMMA, DP4A, Adreno Row-Quad/vec4), and OS heap limits:

- **AMD Strix Halo (`gfx1151`, `rocm-hip`):** DP4A GEMV hits `203–244 GB/s` (`89–108%` of `Q8_0 STREAM Ref`) and `B=64` WMMA prefill reaches `1452–1616 GFLOP/s` (`89–99%` of `Q8_0`).
- **Apple M4 (`metal-native`):** Dedicated `cmma8` prefill reaches `1205–1333 GFLOP/s` (`94–104%` of `Q8_0`), and zero-override `Inkling-2-Mini dubu-20gb` hits `90.4%` of DRAM bandwidth ceiling.
- **Qualcomm Adreno X2-90 (`wgpu`):** `WeightMatrix::RowChunked` splits tensors larger than the 1 GiB `wgpu` allocation cap (such as `Gemma-4` embeddings), periodic layer sync prevents Windows TDR resets, and automatic `Q8 -> Q4` KV step-down fits `Gemma-4-31B dubu-28gb-auto` with zero CLI flags (`pp512` improved `3.3 -> 19.3 tok/s`, **5.85×**).

Run `dubu bench --synthetic --save-calibration` once on any new device or driver version to persist measured STREAM bandwidth and dispatch knobs locally.

## Scaling past single-host RAM

- **Linux `io_uring` NVMe tiering:** Zero-dependency `IORING_SETUP_SQPOLL | IORING_SETUP_IOPOLL` with registered fixed buffers (`ColdExpertSsdRuntime`, automatic downgrade if a filesystem rejects `IOPOLL`) streams cold MoE experts and Engram tables directly from NVMe without bloating resident RAM.
- **Optional NPU offload (`dubu-npu`):** Supports Hexagon HTP, AMD XDNA, Intel NPU, and Apple Neural Engine for heterogeneous prefill and drafting.
- **Heterogeneous `2` / `4` / `8`-node clustering (`dubu-dist`):** Supports Linux `usb4-rdma` (disjoint ping-pong RDMA receive slots + fused BF16 AllReduce + RMSNorm), cross-OS `usb4-ip` (Windows USB4NET, macOS Thunderbolt Bridge, Linux `thunderbolt-net`), and plain TCP. With `--dist-mode auto --transport auto --layer-split auto`, Dubu selects TP vs PP and places layers by available RAM and measured bandwidth automatically.

## Further reading

- [Quantization research & `.dubu`](engine/quantization-research.md)
- [Hardware & multi-node matrix](engine/device-matrix.md)
- [Build targets & measured throughput](engine/targets.md)
- [Two hosts over USB4](usb4.md)
- [Setup](setup.md)
