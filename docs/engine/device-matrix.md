# Comprehensive Hardware & Multi-Node Optimization Matrix

`dubu-stack` adapts kernel dispatch, memory budgets, engine concurrency, and collective communication to each host's probed hardware capabilities (`plane_dim`, `max_shared_memory_size`, `supports_f16`, `cmma` matrix shapes), memory tier, and `--save-calibration` measurements.

## 1. Single-Node Hardware Coverage Matrix

| Device / Silicon | Family | Backend(s) | Subgroup / LDS | MMA & ALU Dispatch Path | Est. / Calibrated BW | Memory Reserve & Stack Defaults (`StackConfig::for_hardware`) |
| --- | --- | --- | --- | --- | --- | --- |
| **AMD Strix Halo** (`gfx1151`, 64–128 GiB) | `AmdRdnaUma` | `rocm-hip`, `wgpu` | Wave32 / `64 KiB` | `16×16×16` WMMA (`BK=64` Q4_K/Q6_K & MoE), `Q8_0` vec4 GEMV, Wave32 FlashAttn | `256.0 GB/s` (`238.0` STREAM) | `64 GiB`: `<= 8 GiB` res, `ctx=12288`, `B=1024`; `128 GiB`: `<= 10 GiB` res, `ctx=16384`, `B=1536` |
| **AMD Gorgon Halo** (`gfx1151`/`1152`/`1153`, 64 / 128 / 192 GiB) | `AmdRdnaUma` | `rocm-hip`, `wgpu` | Wave32 / `64 KiB` | `16×16×16` WMMA (`BK=64`), `Q8_0` vec4 GEMV, split-KV FlashAttn | `307.2 GB/s` | `64 GiB`: `ctx=12288`, `B=1024`; `128 GiB`: `ctx=16384`, `B=1536`; **`192 GiB`**: `12 GiB` res, `ctx=32768`, `B=2048` |
| **AMD Ryzen AI iGPU** (Strix Point `890M`, Krackan, `780M`) | `AmdRdnaUma` | `rocm-hip`, `wgpu` | Wave32 / `32–64 KiB` | `16×16×16` WMMA (`BK=32/64`), Q4_K Row-Pair GEMV | `120.0 GB/s` | `<= 24 GiB`: `ctx=4096`, `B=64`; `32–48 GiB`: `ctx=8192`, `B=128` |
| **AMD Discrete RDNA 3/4 & CDNA** (`RX 7900/9070`, `MI300/325/350`) | `AmdDiscrete` | `rocm-hip`, `wgpu` | Wave32 (RDNA) / Wave64 (CDNA), `64 KiB` | `16×16×16` WMMA (`BK=64`), `128×128` `Q8_0` WMMA (`B >= 192`) | `480–5300 GB/s` | Discrete VRAM + high-throughput `B=512–2048` defaults |
| **Apple M1–M4 Base / Pro / Max** (`16–128 GiB`) | `AppleSilicon` | `metal-native`, `metal` | Wave32 / `32 KiB` | `8×8×8` CMMA (`F16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `uprog24`), `cube_dim=128` GEMV | `100–546 GB/s` (`M4`: `98.3` STREAM) | `24 GiB`: `3.6 GiB` res, `ctx=4096`; `64 GiB`: `8 GiB` res, `ctx=12288`; `128 GiB`: `12 GiB` res, `ctx=16384` |
| **Apple M3 / M5 Ultra** (`192–512 GiB`) | `AppleSilicon` | `metal-native`, `metal` | Wave32 / `32 KiB` | `8×8×8` CMMA `64×64×32` GEMMs + high-BW `dense_gemv_max_batch=8` | `800–1092 GB/s` | **`192–512 GiB`**: capped `16 GiB` macOS reserve (`<= 176–496 GiB` allocatable), `ctx=32768`, `B=512`, `2048 MiB` SSD hot cache |
| **Apple M5 Base / Pro / Max** (`24–128+ GiB`) | `AppleSilicon` | `metal-native`, `metal` | Wave32 / `32 KiB` | `8×8×8` CMMA + scalar/vec4 FP16 GEMV + ANE hybrid option | `153.6–546 GB/s` | Scales smoothly from `24 GiB` (`ctx=4096`) to `128 GiB` (`ctx=16384`) |
| **Qualcomm Snapdragon X / X2 / X3** (`Adreno X1-85 / X2-90 / X3`) | `QualcommAdreno` | `wgpu`, `dx12` | Wave64 / `32 KiB` | Row-Quad `Q4_K` GEMV, `64×64` FP32 `vec4` GEMMs, Wave64 GQA-4 split-KV FlashDecoding, periodic batch sync | `134.4–256.0 GB/s` (`X2-90`: `115.9/154.8` STREAM) | `32–48 GiB`: `4–4.8 GiB` res, `ctx=8192`, `B=128`, Hexagon NPU prefill (`32` min batch) |
| **NVIDIA Unified** (`DGX Spark / GB10`, `GH200`, `Jetson Thor/Orin`) | `NvidiaGpu` | `wgpu-vulkan` (future `cuda`) | Warp32 / `>= 48 KiB` | `16×16×16` WMMA (`BK=64`) / DP4A I8 + FP16 GEMV | `273–4000 GB/s` | `128 GiB` (`GB10`): `<= 10 GiB` res, `ctx=16384`, `B=1536` |
| **NVIDIA Discrete** (`RTX 4090/5090`, `L40S`, `H100/H200/B200`) | `NvidiaGpu` | `wgpu-vulkan`, `dx12` | Warp32 / `>= 48 KiB` | `16×16×16` WMMA (`BK=64`), auto `DiscreteGpu` priority in `BackendPreference::Auto` | `504–8000 GB/s` | Discrete adapter preferred ahead of iGPU (`DUBU_PREFER_IGPU=1` overrides) |
| **Intel Arc & Core Ultra** (`Lunar Lake 140V`, `Panther Lake`, `Arc B580`) | `IntelGpu` | `wgpu-vulkan`, `dx12` | Xe16 / `32 KiB` | FP16/DP4A tiled GEMM & plane-reduced FlashAttn (`head_dim = 4*16..16*16`) | `136–456 GB/s` | Integrated (`32–48 GiB`) or discrete (`Arc B580`); Intel NPU hybrid prefill/drafting |
| **ARM Mali / Immortalis** (`G715`, `G720`, `G925`) | `ArmMali` | `wgpu-vulkan` | Warp16 / `16–32 KiB` | `cube_dim=128` GEMV + FP16/FP32 tiled GEMM + generic FlashAttn | `68.0 GB/s` | `<= 24 GiB` mobile/edge reserve & `ctx=4096` |
| **CPU Fallback** (`x86_64` / `aarch64`) | `Cpu` | `cpu` | Scalar/SIMD `1` | Generic CubeCL CPU kernels (`supports_f16=false`, `supports_cmma=false`) | `~50.0 GB/s` | Safe `ctx=4096`, `B=64` fallback |

## 2. Multi-Node Cluster Support (`2`, `4`, and `8` Nodes)

Distributed TP and PP execution supports arbitrary `world_size >= 2` across `usb4-rdma`, `tcp`, and `inproc` transports:

- **Non-Overlapping Ping-Pong RDMA Receive Layout (`peer_slot_layout`, `peer_slot_offset`)**:
  - `2` nodes: half-buffer ping-pong (`half_cap = recv_mr_len / 2`) with zero-copy `exchange_peer_bytes_in_place_recv`.
  - `N >= 3` nodes (`4`-node / `8`-node clusters): partitions each half of `recv_mr` into `world_size` disjoint slots (`slot_cap = (half_cap / world_size) & !1usize`) addressed as `(rank_idx * 2 + (slot & 1)) * slot_cap` so all `N - 1` peers post RDMA writes and poll completions concurrently without slot collisions or buffer overruns.
- **N-Node Fused BF16 AllReduce + RMSNorm (`exchange_all_peers_bf16_sum_in_place`)**:
  - Models (`Gemma4`, `Hy4Flash`, `MiniMaxM3`) pack local activations to BF16 on GPU, exchange partials across all `N - 1` peers (zero float conversion on `world_size == 2`, exact F32-accumulated peer sum via `sum_bf16_slices_to_bf16` on `world_size >= 3`), and fuse peer addition directly into RMSNorm / Residual / FWHT / Q8_1 quantization kernels.
- **Catalog & Shard Scale**:
  - `dubu serve --catalog` permits `world_size >= 2` for both Pipeline Parallel (`PP`) and Tensor Parallel (`TP`).

## 3. Persisted First-Run Calibration for Unseen Devices

Run `dubu bench --synthetic --save-calibration` once on any new device or driver release:

```sh
dubu bench --synthetic --save-calibration
```

This writes `STREAM` read/copy bandwidth and dispatch knobs to the user hardware cache directory (`%LOCALAPPDATA%\dubu\hw\<fingerprint>.json` on Windows; `$XDG_CACHE_HOME/dubu/hw/<fingerprint>.json` or `~/.cache/dubu/hw/<fingerprint>.json` on Linux/macOS). Subsequent `dubu` invocations load it automatically unless `DUBU_NO_HW_CACHE=1` is set.
