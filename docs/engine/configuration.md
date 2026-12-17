# Stack Configuration & Hardware-Tier Auto-Tuning

Dubu resolves one unified `StackConfig` (`crates/dubu-core/src/stack.rs`) across the inference engine, SSD weight/KV offload, on-die NPU offload (`dubu-npu`), and the OpenAI-compatible HTTP server (`dubu-server`).

Inspect the resolved configuration on any machine:

```sh
dubu info
dubu config
dubu config --json
```

## Precedence Order

Settings are layered deterministically from lowest to highest priority, then validated (`StackConfig::validate`):

1. **Hardware tier defaults (`StackConfig::for_hardware_with_topology`)** derived from the detected GPU (`DeviceProfile`), probed NPU (`NpuCapability` via `NpuProviderRegistry`), multi-channel/asymmetrical memory topology (`MemoryTopology::detect`), physical UMA RAM (`UmaMemoryBudget::detect_system_ram`), and CPU core count. On asymmetrical Flex Mode hosts (e.g. `8 GiB + 48 GiB`), `SsdOffloadMode::Auto` bounds host-mapped table residency by the fast interleaved zone (`fast_interleaved_bytes`) and `dubu quantize --recipe qwen4-24gb` (or `qwen4-uprog24` for `Q8_0` HC/shared/head + `U_PROG24` experts) keeps active weights inside that zone with SSD-offloaded PLE. (`DUBU_MEMORY_CHANNELS` overrides detected DIMM channels for testing, e.g. `8G+48G@5600`.)
2. **Optional JSON config file (`--config <PATH>`)** parsed via `StackConfig::load_from_file`. Missing fields fall back to struct defaults via `#[serde(default)]`.
3. **Environment variables (`DUBU_*`)** overlaid via `StackConfig::apply_env`.
4. **Explicit CLI flags** on `dubu run`, `dubu bench`, `dubu serve`, and `dubu worker`.

## Hardware Tier Defaults

| Physical UMA RAM tier | `engine.default_context_len` | `engine.default_max_batch` (Non-AMD / AMD RDNA) | `server.max_concurrent_requests` | `server.max_loaded_models` | `ssd.dram_cache_bytes` | `ssd.io_threads` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `<= 24 GiB` | `4096` | `64` / `64` | `2` | `1` | `128 MiB` | `(cores / 2).clamp(2, 4)` |
| `> 24 GiB && < 96 GiB` | `8192` | `128` / `512` | `4` | `2` | `256 MiB` | `(cores / 2).clamp(2, 8)` |
| `>= 96 GiB` | `16384` | `256` / `1536` | `8` | `4` | `1024 MiB` | `(cores / 2).clamp(4, 8)` |

NPU defaults (`NpuOffloadConfig::for_hardware`) also scale by vendor and capacity:

- `max_cache_bytes`: `2 GiB` (`< 32 GiB`), `4 GiB` (`32..64 GiB`), or `8 GiB` (`>= 64 GiB`).
- `max_npu_ram_bytes`: `1 GiB` (`< 32 GiB`), `2 GiB` (`32..64 GiB`), or `4 GiB` (`>= 64 GiB`) for non-thrashing pinned `[K, N]` FP16 host weights (`HostFp16WeightCache`).
- **Qualcomm Hexagon** (`>= 70 TOPS`, e.g. V81): `prefill_min_batch = 32`, `draft_tokens = 5`, `max_concurrent_jobs = 1` (guarded by `npu-calibration.json` `recommended_prefill_min_batch` and a `batch < 128` VTCM spill check above `4096 * 4096` under `Auto`/`Hybrid`).
- **AMD XDNA / XDNA 2** (`>= 40 TOPS`): `prefill_min_batch = 128`, `draft_tokens = 4`, `max_concurrent_jobs = 2`.
- **Intel NPU** (`>= 40 TOPS` NPU 4000/5000 vs. `< 40 TOPS` NPU 3720): `prefill_min_batch = 64` / `128`, `draft_tokens = 4` / `3`.
- **Apple ANE** / other: `prefill_min_batch = 64`, `draft_tokens = 4`, `max_concurrent_jobs = 1`.

## Sections & Environment Variables

### `[engine]` & CLI Inference/Quantization Flags
- `DUBU_DEFAULT_CTX` -> `engine.default_context_len` (`>= 64`)
- `DUBU_MAX_BATCH` -> `engine.default_max_batch` (`>= 1`)
- `DUBU_RESERVE_RAM_FRACTION` -> `engine.reserve_ram_fraction` (`0.05..=0.50`)
- `DUBU_GPU_HEAP_CAP_GB` -> optional override (in GiB) for the WDDM / Vulkan `DEVICE_LOCAL` heap cap used by `PlatformComputePlan` (`device_local_heap_cap_bytes`); pass `0`, `off`, `none`, or `unlimited` to disable the synthetic cap after expanding the OS WDDM commit limit
- `DUBU_HOST_SPILL_AFTER_GB` -> optional GPU weight allocation threshold (in GiB) after which remaining dense matrices and MoE expert banks spill automatically to Host RAM outside WDDM's heap and stream through reusable GPU staging slots; pass `0`, `off`, `none`, or `unlimited` to keep all weights GPU-resident (overriding `Engine`'s automatic WDDM budget)
- `DUBU_UNSAFE_MAX_BATCH=1` -> bypass automatic `PlatformComputePlan` clamping of `max_batch` to `max_safe_prefill_batch`
- `dubu quantize --size <SIZE> --recipe v3-ladder [--block-ldlq] [--e2e-qp]` -> enables correlated-Hessian `BlockLDLQ` error feedback, E2E-QP scale recovery, and MoE mass-sorted mixed-precision packing (`U_PROG24`/`U3_SLICED`/`U2_I8`).
- `dubu {run,bench,serve,eval run} --moe-spec-expert-budget <B_EXP>` -> caps the active experts verified per token (`1..=n_experts_used`) during speculative verification (`--speculative-self-draft`, `--speculative-mtp`, `--speculative-ngram`, `--speculative-k <K>`).

## Pure Size-Based Models & Automatic `PlatformComputePlan`

Model presets, `.dubu-shard` artifacts, and catalog profiles use **strictly size-only names** (`20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `100gb`, `180gb`, `200gb-2node`, `400gb-4node`, `480gb`). `parse_size_spec_gib` (`dubu quantize --size <SIZE>`, defaulting `--recipe v3-ladder`) rejects platform-prefixed names such as `mac-20gb` or `win-28gb` (`select_size_profile_name` picks the fitting canonical size tier automatically).

At load/runtime, `DeviceProfile::compute_plan` (and `UmaDevice::compute_plan`) automatically adapts compute graphs, synchronization, chunking, and KV allocation for the running hardware without changing the model artifact:

- **`DecodeKernelPath`:** `Dp4aRowQuad` when native `dp4a` (`v_dot4_i32_iu8` on RDNA 3.5) is present; `BitwiseRowQuad` otherwise (Metal, Wave64 Adreno `wgpu`).
- **`PrefillGraphPath`:** selects `Wmma16x16` (`rocm-hip` GFX11), `Metal4CooperativeTensor` (Apple M5+ Neural Accelerators), `AppleCmma8x8` (Apple M4 / Metal `cmma8` on v3 Row-Quad GEMM), `IntelXmx8x16`, or `TiledF32` fallback (`wgpu`).
- **`SyncGraphPolicy`:** `EndOfForwardOnly` on Linux/ROCm vs `PeriodicLayerSync { every_n_layers: 4 }` on `AppleSilicon` and `QualcommAdreno` to prevent `kIOGPU` / WDDM TDR timeouts.
- **Safe Microbatch & Heap Controls:** clamps `max_batch` to `max_safe_prefill_batch` (e.g., `32` on 24 GiB M4, `64` on Adreno X2-90, `1536` on 128 GiB Strix Halo, `2048` on M5+ 512 GiB), chunks tensors above `max_alloc_bytes` (`RowChunked` on `1.00 GiB` Adreno `wgpu`), probes live Windows DXGI / Vulkan WDDM shared-memory ceilings (`WindowsWddmMemoryInfo`, inspectable/configurable via `dubu ops wddm-memory` or `scripts/windows/configure-wddm-memory.ps1`), automatically spills excess weights into Host RAM and streams active experts/matrices through reusable GPU staging slots so Windows can utilize remaining physical RAM without rebooting, sets `ForceSsd` for PLE/Engram tables on constrained hosts (`prefer_ssd_offload_tables`), and steps KV dtype down automatically (`F16 -> Q8_0 -> Q4H -> K4V3H -> K4V2H`; `F16 -> Q8_0` for `Ernie55`) when needed to fit without OOM.

### `[ssd]`
- `DUBU_SSD_MODE` -> `ssd.mode` (`auto`, `ssd`, `mmap`, `resident`)
- `DUBU_SSD_CACHE_MB` -> `ssd.dram_cache_bytes` (MiB)
- `DUBU_SSD_IO_THREADS` -> `ssd.io_threads`
- **Cold-Expert SSD Tiering (`ColdExpertSsdRuntime` & Linux `io_uring`):** `.dubu-shard` v3 tensors tagged `StorageTier::SsdColdTail` / `StorageTier::SsdRefinement` auto-initialize `ColdExpertSsdRuntime` with `CrossLayerRouterPredictor` prefetching, `B >= B*` prefill refinement gating, and Linux `io_uring` (`IORING_SETUP_SQPOLL | IORING_SETUP_IOPOLL` -> `SQPOLL` -> plain `io_uring` -> `DirectBlockFile` automatic downgrade with `IORING_REGISTER_BUFFERS` + `IORING_OP_READ_FIXED`). `dubu run` / `dubu bench` report `stall` (ms) and active `backend` telemetry.

### `[npu]`
- `DUBU_NPU_MODE` -> `npu.mode` (`auto`, `off`, `draft`, `prefill`, `hybrid`, `eco`)
- `DUBU_NPU_VENDOR` -> `npu.preferred_vendor` (`auto`, `qualcomm`, `amd`, `intel`, `apple`)
- `DUBU_NPU_DRAFT_TOKENS` -> `npu.draft_tokens` (`1..=16`)
- `DUBU_NPU_PREFILL_MIN_BATCH` -> `npu.prefill_min_batch` (`>= 16`)
- `DUBU_NPU_MIN_SPEEDUP` -> `npu.min_speedup_ratio` (`1.0..=5.0`)
- `DUBU_NPU_MAX_FALLBACKS` -> `npu.max_consecutive_fallbacks` (`0` = disable circuit breaker)
- `DUBU_NPU_MAX_CACHE_MB` -> `npu.max_cache_bytes` (MiB; evicts oldest `.dubu-npu` entries first)
- `DUBU_NPU_MAX_JOBS` -> `npu.max_concurrent_jobs` (`1..=8`)
- CLI controls for NPU execution (`dubu run` / `dubu bench` / `dubu serve`): `--npu-draft-url`, `--npu-async-draft`, `--npu-parallel-split`, `--npu-max-ram-mb`, `--npu-overflow-layers`, plus `dubu bench --npu [--save-calibration]`.

### `[server]`
- `DUBU_MAX_CONCURRENT_REQUESTS` -> `server.max_concurrent_requests` (`>= 1`; exceeding requests immediately receive HTTP `503` with `Retry-After: 1`)
- `DUBU_MAX_LOADED_MODELS` -> `server.max_loaded_models` (`>= 1`; cold/unloaded catalog models evict the least-recently-used resident slot when at capacity)
- `DUBU_REQUEST_TIMEOUT_SECS` -> `server.request_timeout_secs` (`>= 1`)

See [NPU Offloading on UMA](npu.md) for pluggable provider selection (`NpuProviderRegistry`) and runtime safety controls.
