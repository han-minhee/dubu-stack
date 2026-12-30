# Comprehensive Hardware & Multi-Node Optimization Matrix

`dubu-stack` derives kernel dispatch, memory budgets, engine concurrency, and collective placement analytically from capability-first `HardwareCapabilities` (`plane_dim`, `max_shared_memory_size`, `compute_units`, `mma_kind`, `l2_cache_bytes`, numeric `ArchGen` for forward generations such as `gfx13xx+`, `sm_130+`, `M6+`, `Xe4+`, `Adreno X3/X4+`), memory tier, and v3 `--save-calibration` measurements (`cpu`, `tiers`, `accelerators`, `measured_tflops_*`, `TileHints`, `RdmaLinkCalibration`). Extensible N-tier execution supports grouped 4-token multi-ISA CPU MoE (`AVX-512F`, `AVX2+FMA+F16C`, `ARM64 NEON+DotProd`) and custom hardware accelerators loaded via `DUBU_ACCEL_ABI_V1`.

## 1. Single-Node Hardware Coverage Matrix

| Device / Silicon | Family | Backend(s) | Subgroup / LDS | MMA & ALU Dispatch Path | Est. / Calibrated BW | Memory Reserve & Stack Defaults (`StackConfig::for_hardware`) |
| --- | --- | --- | --- | --- | --- | --- |
| **AMD Strix Halo** (`gfx1151`, 64–128 GiB) | `AmdRdnaUma` | `rocm-hip`, `wgpu` | Wave32 / `64 KiB` | `16×16×16` WMMA (`BK=64` Q4_K/Q6_K & MoE), `Q8_0` vec4 GEMV, Wave32 FlashAttn | `256.0 GB/s` (`238.0` STREAM) | `64 GiB`: `<= 8 GiB` res, `ctx=12288`, `B=1024`; `128 GiB`: `<= 10 GiB` res, `ctx=16384`, `B=1536` |
| **AMD Gorgon Halo** (`gfx1151`/`1152`/`1153`, 64 / 128 / 192 GiB) | `AmdRdnaUma` | `rocm-hip`, `wgpu` | Wave32 / `64 KiB` (`32 MiB` MALL) | `16×16×16` WMMA (`BK=64`) + auto grouped MoE WMMA, `Q8_0` vec4 GEMV, split-KV FlashAttn | `307.2 GB/s` (`64 TFLOPS`) | `64 GiB`: `ctx=12288`, `B=1024`; `128 GiB`: `ctx=16384`, `B=1536`; **`192 GiB`**: `12 GiB` res, `ctx=32768`, `B=2048` |
| **AMD Ryzen AI iGPU** (Strix Point `890M`, Krackan, `780M`) | `AmdRdnaUma` | `rocm-hip`, `wgpu` | Wave32 / `32–64 KiB` | `16×16×16` WMMA (`BK=32/64`), Q4_K Row-Pair GEMV | `120.0 GB/s` | `<= 24 GiB`: `ctx=4096`, `B=64`; `32–48 GiB`: `ctx=8192`, `B=128` |
| **AMD Discrete RDNA 3/4** (`RX 7900`, `RX 9070 / R9700`, `gfx1250+`) | `AmdDiscrete` | `rocm-hip`, `wgpu` | Wave32 / `64 KiB` (`64–96 MiB` Infinity Cache) | `16×16×16` WMMA (`BK=64`, gfx12 `WmmaI8Ops` v2 on `gfx1200`/`1201`; `gfx1250+` safe WMMA stub guard), `128×128` `Q8_0` WMMA, HIPRTC `sdot4` | `480–960 GB/s` | Discrete VRAM + `B=512` (`amd-rdna3-discrete`, `amd-rdna4-discrete`) |
| **AMD CDNA Data Center** (`MI300X`, `MI325X`, `MI350X / gfx950`) | `AmdDiscrete` | `rocm-hip` | Wave64 / `64–160 KiB` (`256 MiB` LLC) | Wave64 MFMA (`14_cdna_mfma.hip`: `F16`/`BF16`/`Q8_0` `64×64` MFMA + `q8_1_w64`, isolated from Wave32 HIPRTC) | `5300–8000 GB/s` | HBM3/HBM3E `B=1024` (`amd-cdna-datacenter`) |
| **Apple M1–M4 Base / Pro / Max** (`16–128 GiB`) | `AppleSilicon` | `metal-native`, `metal` | Wave32 / `32 KiB` | `8×8×8` CMMA (`64×32` 4-sg / `64×64` 8-sg `BK=64`), `u4_f4` `rpp=2` GEMV, `float4` fused RMSNorm | `100–546 GB/s` (`M4`: `98.3` STREAM) | `24 GiB`: `3.6 GiB` res, `ctx=4096` (`B=128` small / `32` large); `64 GiB`: `8 GiB` res, `ctx=12288`; `128 GiB`: `12 GiB` res, `ctx=16384` (`apple-silicon-uma`) |
| **Apple M3 / M4 / M5 Ultra** (`192–512 GiB`) | `AppleSilicon` | `metal-native`, `metal` | Wave32 / `32 KiB` (`64 MiB` SLC) | `8×8×8` CMMA `64×64` `BK=64` GEMMs + `cmma8` FlashAttn (`< 32 KiB` threadgroup) + `u4_f4` GEMV + `float4` fused RMSNorm | `800–1200 GB/s` (`260 TFLOPS`) | **`192–512 GiB`**: capped `16 GiB` macOS reserve (`<= 176–496 GiB` allocatable), `ctx=32768`, `B=512`, `sync=8L` (`apple-m-ultra`) |
| **Apple M5 Base / Pro / Max** (`24–128+ GiB`) | `AppleSilicon` | `metal-native`, `metal` | Wave32 / `32 KiB` | Metal 4 `cooperative_tensor` GPU Neural Accelerators (gated on `is_apple_m5_plus()`) + `8×8×8` CMMA + `u4_f4` GEMV | `153.6–614.4 GB/s` | `24–128 GiB`, `B=128–256`, `sync=8L` (`apple-m5-metal4`) |
| **Snapdragon X Series** (`Adreno X1-85 / X2-90 / X3`, Windows Arm64; `Snapdragon 8 Elite` Android) | `QualcommAdreno` | `wgpu`, `dx12` | Wave64 / `32 KiB` (`12–24 MiB` AHPM) | Wave64 `Q4_K`/`Q6_K` `row4` GEMV + pre-unpacked `OpSDot` DP4A prefill + opt-in adaptive 15-bit DP4A (`DUBU_Q4K_PREFILL_DP4A=adaptive`), `sync=16L` | `134.4–256.0 GB/s` (`X2-90`: `228 GB/s`, `154.8` STREAM) | `32–48 GiB`: `4–4.8 GiB` res, `ctx=8192`, `B=64`, Hexagon V81 Dual-HMX NPU prefill (`snapdragon-adreno`); WDDM heap spillover (`dubu doctor --fix wddm`) |
| **NVIDIA Unified** (`DGX Spark / RTX Spark GB10`, `Jetson Thor/Orin`) | `NvidiaGpu` | `cuda`, `wgpu-vulkan` | Warp32 / `>= 48 KiB` (`24 MiB` L2 GB10, `4 MiB` Orin) | `16×16×16` WMMA (`tile_k + 8`), `cp.async` (`sm_90+`), `standard-full` CUDA graphs, fused Warp32 DP4A decode | `273 GB/s` (`GB10`: `250 TFLOPS`) | `128 GiB` (`GB10`): `<= 10 GiB` res, `ctx=16384`, `B=512` (`nvidia-dgx-spark`); Jetson `B=256` (`nvidia-jetson-uma`) |
| **NVIDIA RTX Blackwell & Ada** (`RTX 5090/5080/PRO 6000`, `RTX 4090`, `L4`, `L40S`, `T4`) | `NvidiaGpu` | `cuda`, `wgpu-vulkan`, `dx12` | Warp32 / `>= 48 KiB` (`48–128 MiB` L2) | `sm_80`/`sm_89` `BK=64` BF16/FP8 WMMA, `64×64` `Q4_K` WMMA, `B=2..16` Warp32 DP4A batched decode (`8.40×` Q6K), bucketed CUDA graphs (`3.79×` L4) | `300–1792 GB/s` (`L4`: `300.0 GB/s`, `259.0` STREAM) | Discrete VRAM, `B=512` (`nvidia-rtx-blackwell`, `nvidia-rtx-ada`) |
| **NVIDIA Data Center** (`A100`, `H100`, `H200`, `B200`, `B300`, `GB200`, `GB300`, `GH200`, `sm_130+`) | `NvidiaGpu` | `cuda` | Warp32 / `>= 48 KiB` (`40–126 MiB` L2) | `cp.async` double-buffered BF16/FP8/Q8_0 WMMA (`sm_90+`), `standard-full` CUDA graphs, fused Warp32 DP4A decode | `2039–8000 GB/s` | HBM / coherent Grace-Hopper/Blackwell, `B=1024` (`nvidia-datacenter`) |
| **Intel Arc Discrete** (`B580`, `B570` Battlemage Xe2, `A770`) | `IntelGpu` | `wgpu-vulkan`, `dx12` | Xe16 / `64 KiB` (`16–18 MiB` L2) | `IntelXmx8x16` XMX DPAS (`BK=64` SIMD16/32 `two_m`, `U_PROG24` `BK=64 256t`, fused SwiGLU/FWHT) + SIMD16 `w16` GEMV | `380–560 GB/s` | Discrete VRAM, `B=256` (`intel-arc-discrete`) |
| **Intel Core Ultra iGPU + NPU** (`Lunar Lake 140V`, `Panther Lake Xe3`, `Arrow Lake`) | `IntelGpu` | `wgpu-vulkan`, `dx12` | Xe16/32 / `32–48 KiB` (`4–16 MiB` L2) | `IntelXmx8x16` (`BK=32/64` SIMD16/32 `two_m`, fused SwiGLU/FWHT) + `vec4` `Q6_K` GEMV + Intel NPU hybrid, `sync=8L` | `136–153.6 GB/s` | UMA (`32–96 GiB`), WDDM heap cap on Windows, `B=128–256` (`intel-core-ultra`) |
| **ARM Mali / Immortalis** (`G715`, `G720`, `G925`) | `ArmMali` | `wgpu-vulkan` | Warp16 / `16–32 KiB` | `cube_dim=128` GEMV + FP16/FP32 tiled GEMM + generic FlashAttn, `sync=8L` | `68–85 GB/s` | `<= 24 GiB` mobile/edge reserve, `ctx=4096`, `B=64` (`arm-mali`) |
| **CPU Fallback** (`x86_64` / `aarch64`) | `Cpu` | `cpu` | Scalar/SIMD `1` | Generic CubeCL CPU kernels (`supports_f16=false`, `supports_cmma=false`) | `~50.0 GB/s` | Safe `ctx=4096`, `B=32` fallback (`cpu-fallback`) |

### Live On-Die NPU Coverage (4/4 Vendors)

All four UMA NPU vendors run through `ProviderRegistry` with zero mandatory compile-time SDK links (dynamic load on Linux/Windows, framework link on macOS) and unified calibration via `dubu bench hardware npu --save-calibration`. See [NPU offloading](npu.md).

| Hardware | On-Die NPU | Backend / Runtime | Zero-Copy Path | Live Verified Result |
| --- | --- | --- | --- | --- |
| **Apple Silicon** (`M4`, 24 GiB UMA) | Apple M4 ANE (`38 TOPS`) | `AppleCoreMl` (MILSpec v7 + `MLComputePlan`) | `IOSurface` (64 B) | **`4.17 TF/s`** · **`2.36×` vs GPU** (`Metal \|\| ANE`, `32/32` exact) |
| **AMD Strix Halo & Gorgon Halo** (`gfx1151`) | AMD XDNA 2 (`58 TOPS`) | `AmdXrt` (`bfp16ebs8` over `dlopen` XRT bridge) | `dma-buf` / `PinnedHipStage` | **`19.66 TF/s`** pre-packed · **`8.27 TF/s`** zero-copy · **`7.52 TF/s`** `GPU \|\| NPU` (`1.51×`) |
| **Snapdragon X Series** (`X2 Elite`, Windows Arm64) | Qualcomm Hexagon V81 (`80 TOPS`) | `QualcommQnnHtp` (zero-spill VTCM Dual-HMX) | FastRPC shared mem | **`3.08 TF/s`** (`2.45×` GPU) · **`2.64 TF/s`** `GPU \|\| NPU` |
| **Intel GPU** (`Core Ultra 7 356H`, Panther Lake) | Intel NPU 5000 (`50 TOPS`) | `IntelOpenVino` (`WinDll`/`dlopen` `openvino_c`) | Level Zero USM / `dma-buf` | **`1.41 TF/s`** `GPU \|\| NPU` (`24/24` exact) |

## 2. Multi-Node Cluster Support (`2`, `4`, and `8` Nodes)

Distributed TP and PP execution supports multi-node clusters (`world_size >= 2`) across `usb4-rdma`, `tcp`, and `inproc` transports:

- **Non-Overlapping Ping-Pong RDMA Receive Layout (`peer_slot_layout`, `peer_slot_offset`)**:
  - `2` nodes: half-buffer ping-pong (`half_cap = recv_mr_len / 2`) with zero-copy `exchange_peer_bytes_in_place_recv`.
  - `N >= 3` nodes (`4`-node / `8`-node clusters): partitions each half of `recv_mr` into `world_size` disjoint slots (`slot_cap = (half_cap / world_size) & !1usize`) addressed as `(rank_idx * 2 + (slot & 1)) * slot_cap` so all `N - 1` peers post RDMA writes and poll completions concurrently without slot collisions or buffer overruns.
- **N-Node Fused BF16 AllReduce + RMSNorm (`exchange_all_peers_bf16_sum_in_place` / `tp_allreduce_add_rms_norm_inplace`)**:
  - Models (`Gemma4`, `Hy4Flash`, `MiniMaxM3`, `Ling3`, `DeepSeekV41`) pack local activations to BF16 on GPU, exchange partials across all `N - 1` peers (zero float conversion on `world_size == 2`, exact F32-accumulated peer sum via `sum_bf16_slices_to_bf16` on `world_size >= 3`), and fuse peer addition directly into RMSNorm / Residual / FWHT / Q8_1 quantization kernels. On dual Strix Halo (`usb4-rdma`), fused TP2 + standing receive watermarks (`16/8`) lift `usb4-rdma` bandwidth `+23.8%` (`1.61 GB/s`) and `ling-3-3-flash` TP2 decode `+23.8%` (`10.60 tok/s`) with `−72.2%` kernel launches.
- **Catalog & Shard Scale**:
  - `dubu serve --catalog` permits `world_size >= 2` for both Pipeline Parallel (`PP`) and Tensor Parallel (`TP`).

## 3. Persisted First-Run Calibration (Schema v3) for Unseen Devices

Run `dubu bench hardware autotune --save-calibration` (and `synthetic` / `rdma` / `npu` where applicable) once on any new device or driver release:

```sh
dubu bench hardware autotune --save-calibration
dubu bench hardware synthetic --save-calibration
dubu bench hardware npu --save-calibration
dubu bench hardware rdma --save-calibration
```

This writes backward-compatible schema v3 calibration (`cpu` SIMD bandwidth, `tiers`, `accelerators`, zero-vendor-hardcoding `synthesize_unknown_plan_hints`, `STREAM` bandwidth, `measured_tflops_fp16`, `measured_tflops_int8`, `TileHints`, and `RdmaLinkCalibration`) to the user hardware cache directory (`%LOCALAPPDATA%\dubu\hw\<fingerprint>.json` on Windows; `$XDG_CACHE_HOME/dubu/hw/<fingerprint>.json` or `~/.cache/dubu/hw/<fingerprint>.json` on Linux/macOS). Custom accelerators load automatically via `DUBU_ACCEL_ABI_V1` (`DUBU_ACCEL_PLUGINS` or `~/.local/share/dubu/plugins`). Subsequent `dubu` invocations load calibration automatically into `HardwareCapabilities` and heterogeneous cluster placement unless `DUBU_NO_HW_CACHE=1` is set.

## 4. Heterogeneous Multi-Node Computing

Different OSes, backends, memory capacities, and interconnects (for example, Linux Gorgon/Strix Halo + macOS Apple M5 Ultra + Windows Snapdragon/RTX/Arc) can join the same distributed cluster with zero manual layer math:

- **Automatic Capability Discovery (`NodeCapability`)**: During bootstrap, every rank advertises its detected OS/arch, `allocatable_bytes`, `estimated_bandwidth_gbs`, `estimated_tflops_fp16`, compute backend, local `usb4-rdma` availability, and discovered `usb4-ip` (`USB4NET` / `Thunderbolt Bridge` / `thunderbolt-net`) addresses to all peers.
- **Automatic Mode & Transport Selection (`--dist-mode auto --transport auto`)**:
  - `ParallelMode::Auto` picks `TensorParallel` when all nodes fit the entire model + KV within every node's memory AND share `has_usb4_rdma` with `<= 1.35x` bandwidth and memory skew; otherwise it selects heterogeneous `PipelineParallel` so fast and slow / high-RAM and low-RAM nodes avoid lockstep stalls.
  - `TransportKind::Auto` (`HybridComm`) uses direct `usb4-rdma` P2P links wherever a pair shares local `has_usb4_rdma`, automatically upgrades cross-OS Windows/macOS/Linux USB4-cable pairs to multi-stream `usb4-ip` (`4` full-duplex TCP stripes by default, bidirectional dial fallback for Windows Public Firewall), and uses LAN TCP everywhere else. Use `--transport usb4` (or `usb4-ip`) to require a direct USB4 link, or `--transport tcp` for a plain TCP control run.
  - Inspect local USB4/Thunderbolt interfaces anytime with `dubu doctor` and measure both collective AllReduce and P2P activation latency/bandwidth with `dubu bench hardware rdma`.
- **Weighted Layer Placement (`--layer-split auto --hetero-policy <balanced|memory|bandwidth>`)**:
  - `balanced` (default): balances memory bandwidth (~95%) and log-scaled FP16 compute (~5%) within each node's `allocatable_bytes` budget while pinning `Rank 0` embedding, `Rank N-1` output head, and Gemma 4 `n_kv_shared_layers` donor+shared tails together.
  - `memory`: allocates layers proportional to each node's free allocatable RAM headroom.
  - `bandwidth`: maximizes steady-state decode tok/s by weighting stages proportional to memory bandwidth.
- **Mixed-OS Launch Example** (`3` heterogeneous nodes: Rank 0 Strix Halo on Linux, Rank 1 M5 Ultra 192 GiB on macOS, Rank 2 Snapdragon/Arc on Windows):

```sh
# Rank 0 (Linux Strix Halo / ROCm coordinator)
DUBU_NODE_NAME=linux-halo dubu -s cluster.mode=auto -s cluster.transport=auto \
  -s cluster.layer_split=auto -s cluster.hetero_policy=balanced \
  -s cluster.world_size=3 -s cluster.rank=0 -s cluster.bootstrap=10.0.0.10:42100 \
  serve model.gguf

# Rank 1 (macOS M5 Ultra / Metal worker)
DUBU_NODE_NAME=mac-m5ultra dubu -s cluster.mode=auto -s cluster.transport=auto \
  -s cluster.layer_split=auto -s cluster.hetero_policy=balanced \
  -s cluster.world_size=3 -s cluster.rank=1 -s cluster.bootstrap=10.0.0.10:42100 \
  cluster worker model.gguf

# Rank 2 (Windows Snapdragon or RTX / WGPU-Vulkan worker)
DUBU_NODE_NAME=win-client dubu -s cluster.mode=auto -s cluster.transport=auto \
  -s cluster.layer_split=auto -s cluster.hetero_policy=balanced \
  -s cluster.world_size=3 -s cluster.rank=2 -s cluster.bootstrap=10.0.0.10:42100 \
  cluster worker model.gguf
```

## 5. Execution Recipes (Universal Default & Setting-Specific Matrix)

`engine.recipe` (`--recipe <name>`, `DUBU_ENGINE__RECIPE`, or `dubu.toml`) defaults to `auto`, which matches `(TargetFamily, adapter/arch, backend, RAM tier, ModelArch, is_moe)` to the best built-in setting-specific recipe or falls back to the optimized `universal` default. Inspect every built-in and custom recipe on the current host with `dubu config recipes` (or `--json`).

| Recipe | Target / Scope | `rq_wmma` | `gpu_graph` | `max_batch` / `sync` / `kv_hint` | Key Specialization |
| --- | --- | --- | --- | --- | --- |
| `universal` | Portable default (all GPUs) | `hybrid` (Wave32) / `fp16-only` | Backend-gated | Platform default | Universally safe fusions, reusable scratch, dense SSD guard |
| `strix-halo-gemma4` | AMD Strix Halo (`gfx1151`, HIP) dense Gemma 4 | `hybrid` | `on` | `B=512` | Fused `B=1` GeGLU, coalesced `DQ3X` outlier rescue, reusable scratch |
| `strix-halo-moe` | AMD Strix Halo (`gfx1151`, HIP) MoE | `hybrid` | `on` | `B=512` | Supertile MoE WMMA + hybrid Row-Quad WMMA + reusable scratch |
| `strix-halo-muse` | AMD Strix Halo (`gfx1151`, HIP) MuseGlimmer | `fp16-only` | `on` | `B=512` | FP16 WMMA prefill for `DQ4`/`DQ5`/`DQ6` accuracy & speed |
| `gorgon-halo-uma` | AMD Gorgon Halo (`gfx1152`/`gfx1153`, 64–192 GiB) | `hybrid` | `on` | `B=512/1024/1536` | RAM-tier scaled prefill + hybrid WMMA + supertile MoE |
| `amd-rdna4-discrete` | AMD RX 9070 / R9700 (`gfx1200`/`gfx1201`) | `hybrid` | `on` | `B=512` | RDNA 4 Wave32 `WmmaI8Ops` v2 + 64 MiB Infinity Cache (0 spills) |
| `amd-rdna3-discrete` | AMD RX 7900 / PRO W7900 (`gfx1100`/`gfx1101`) | `hybrid` | `on` | `B=512` | RDNA 3 Wave32 WMMA + HIPRTC `sdot4` + 96 MiB Infinity Cache |
| `amd-cdna-datacenter` | AMD Instinct MI300X / MI325X / MI350X (`gfx942`/`gfx950`) | `fp16-only` | `on` | `B=1024` | Wave64 MFMA safe path (`hiprtc_gemv=off`, no Wave32 HIPRTC misfires) |
| `amd-ryzen-igpu` | AMD Ryzen AI iGPU (`890M`/`780M`) | `hybrid` | `on` | `B=128–256` | Compact-LLC UMA hybrid WMMA with bounded scratch |
| `nvidia-dgx-spark` | NVIDIA DGX Spark / RTX Spark (`GB10`, 128 GiB UMA) | `hybrid` | `on` | `B=512` | Grace Blackwell UMA, CUDA graphs, FP16/BF16 WMMA, Warp32 DP4A |
| `nvidia-rtx-blackwell` | NVIDIA RTX 50-series (`RTX 5090/5080/5070/PRO 6000`, `sm_120`) | `hybrid` | `on` | `B=512` | GDDR7 discrete Blackwell, CUDA graphs, hybrid WMMA |
| `nvidia-rtx-ada` | NVIDIA RTX 40-series / L4 / L40S / T4 (`sm_89`/`sm_75`) | `hybrid` | `on` | `B=512` | Ada/Turing 16B-aligned WMMA stride, CUDA graphs |
| `nvidia-datacenter` | NVIDIA A100 / H100 / H200 / B200 / B300 / GB200 / GB300 / GH200 | `hybrid` | `on` | `B=1024` | High-batch HBM/Grace tensor prefill + CUDA graphs |
| `nvidia-jetson-uma` | NVIDIA Jetson Thor / AGX Orin UMA | `hybrid` | `on` | `B=256` | Compact UMA prefill scratch + CUDA graphs + DP4A |
| `apple-silicon-uma` | Apple M1–M4 Base / Pro / Max | `fp16-only` | `off` | Model-tier cap, `sync=4L` | `8×8` CMMA prefill + 32 KiB threadgroup ceiling |
| `apple-m-ultra` | Apple M3 / M4 Ultra (192–512 GiB) | `fp16-only` | `off` | `B=512`, `sync=8L` | High-BW 64 MiB SLC Ultra prefill pacing |
| `apple-m5-metal4` | Apple M5 / M6 Metal 4 (`cooperative_tensor`) | `fp16-only` | `off` | RAM-tier cap, `sync=8L` | M5+ GPU Neural Accelerator prefill (`ComputePlan`: 32/128–2048) |
| `intel-arc-discrete` | Intel Arc B580 / B570 / A770 | `fp16-only` | `off` | `B=256` | Xe16 XMX 8×16 DPAS (`BK=64 256t` + fused SwiGLU/FWHT), 64 KiB SLM |
| `intel-core-ultra` | Intel Core Ultra iGPU (Lunar / Panther / Arrow Lake) | `fp16-only` | `off` | `B=128–256`, `sync=8L` | Xe16 UMA XMX (`BK=32 128t` + fused SwiGLU/FWHT) + WDDM-safe cap |
| `snapdragon-adreno` | Snapdragon X Series (`X` / `X2` / `X3`) & Snapdragon 8 Elite (Android) | `fp16-only` | `off` | `B=64`, `sync=16L` | Wave64 `OpSDot` `Q4_K` DP4A prefill (prefer Vulkan `wgpu`) + GQA-4 split-KV |
| `arm-mali` | ARM Mali / Immortalis (`G715`/`G720`/`G925`) | `fp16-only` | `off` | `B=64`, `sync=8L` | Warp16 `rpp=1` GEMV + tiled GEMM with compact shared memory |
| `cpu-fallback` | CPU (`x86_64` / `aarch64`) | `fp16-only` | `off` | `B=32`, `kv=q8` | Portable CubeCL CPU fallback |
| `max-throughput` | Workload overlay | `hybrid` | `on` | Inherit | Forces HIPRTC GEMV across all supported formats + all safe fusions |
| `low-memory` | Workload overlay | Inherit | Inherit | `B=128`, `kv=q4` | Minimizes UMA/VRAM footprint (rot. Q4 KV on Gemma4/MiniMaxM3, Q8 elsewhere) |
| `long-context` | Workload overlay | Inherit | Inherit | `B=256`, `kv=q4` | Extended-context KV compression + bounded prefill scratch |
| `exact-parity` | Workload overlay | `fp16-only` | `off` | Inherit | Disables graphs, INT8 WMMA, and HIPRTC fusions for reference checks |

Define custom recipes in `dubu.toml` using `[recipes.<name>]` with `extends` (targeting `"auto"`, any built-in recipe, or another custom recipe):

```toml
[engine]
recipe = "my-halo-long"

[recipes.my-halo-long]
extends = "auto"
kv_dtype_hint = "q4"
max_batch_override = 256
```
