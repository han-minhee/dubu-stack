# Stack Configuration & Hardware-Tier Auto-Tuning

Dubu resolves one unified `DubuConfig` (`crates/dubu/src/core/config/`) across the inference engine, SSD weight/KV offload, on-die NPU offload (`dubu::npu`), and the OpenAI-compatible HTTP server (`dubu-server`).

Inspect or edit the resolved configuration on any machine:

```sh
dubu doctor
dubu config show
dubu config keys
dubu --json config show
dubu config set engine.ctx=16384
```

## Precedence Order

Settings are layered deterministically from lowest to highest priority, then validated (`DubuConfig::validate`):

1. **Hardware tier defaults (`DubuConfig::for_hardware_with_topology`)** derived from the detected GPU (`DeviceProfile`), probed NPU (`NpuCapability` via `ProviderRegistry`), multi-channel/asymmetrical memory topology (`MemoryTopology::detect`), physical UMA RAM (`MemoryBudget::detect_system_ram`), and CPU core count. On asymmetrical Flex Mode hosts (e.g. `8 GiB + 48 GiB`), `SsdOffloadMode::Auto` bounds host-mapped table residency by the fast interleaved zone (`fast_interleaved_bytes`) and `dubu quantize --recipe qwen4-24gb` (or `qwen4-dq4` for `Q8_0` HC/shared/head + `DQ4` experts) keeps active weights inside that zone with SSD-offloaded PLE. (`DUBU_DEV_MEMORY_CHANNELS` overrides detected DIMM channels for testing, e.g. `8G+48G@5600`.)
2. **Optional TOML config file (`-c/--config <PATH>`, default `dubu.toml`)** parsed via `DubuConfig::load_toml_patch`. Missing fields inherit hardware defaults.
3. **Environment variables (`DUBU_<SECTION>__<KEY>`)** overlaid via `DubuConfig::apply_env` (developer micro-knobs use `DUBU_DEV_*`).
4. **CLI `-s/--set section.key=value` overrides** (repeatable, highest precedence) and explicit command flags.

## Hardware Tier Defaults

| Physical UMA RAM tier | `engine.ctx` | `engine.max_batch` (Non-AMD / AMD RDNA) | `server.max_concurrent_requests` | `server.max_loaded_models` | `ssd.cache_mb` | `ssd.io_threads` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `<= 24 GiB` | `4096` | `64` / `64` | `8` | `1` | `128 MiB` | `(cores / 2).clamp(2, 4)` |
| `< 64 GiB` | `8192` | `128` / `512` | `16` | `2` | `256 MiB` | `(cores / 2).clamp(2, 8)` |
| `< 96 GiB` | `12288` | `192` / `1024` | `32` | `2` | `512 MiB` | `(cores / 2).clamp(4, 8)` |
| `< 160 GiB` | `16384` | `256` / `512` | `64` | `4` | `1024 MiB` | `(cores / 2).clamp(4, 8)` |
| `>= 160 GiB` | `32768` | `512` / `2048` | `64` | `6` | `2048 MiB` | `(cores / 2).clamp(4, 12)` |

On Apple Silicon `<= 32 GiB` `metal-native`, `engine.max_batch` defaults to `128` and the load-time model-size-aware cap resolves `128` for models with `<= 6 GiB` total weights and `32` for `>= 16 GiB` models (and the conservative `6..16 GiB` gap). Explicit `engine.max_batch`/`--max-batch` values stay caps, and `DUBU_UNSAFE_MAX_BATCH` still bypasses all safe caps.

NPU defaults (`NpuOffloadConfig::for_hardware`) also scale by vendor and capacity:

- `max_cache_mb`: `2048` (`< 32 GiB`), `4096` (`32..64 GiB`), or `8192` (`>= 64 GiB`).
- `max_ram_mb`: `1024` (`< 32 GiB`), `2048` (`32..64 GiB`), or `4096` (`>= 64 GiB`) for non-thrashing pinned `[K, N]` FP16 host weights (`HostFp16WeightCache`).
- **Qualcomm Hexagon** (`>= 70 TOPS`, e.g. V81): `prefill_min_batch = 32`, `draft_tokens = 5`, `max_concurrent_jobs = 1` (guarded by `npu-calibration.json` `recommended_prefill_min_batch` and a `batch < 128` VTCM spill check above `4096 * 4096` under `Auto`/`Hybrid`).
- **AMD XDNA / XDNA 2** (`>= 40 TOPS`): `prefill_min_batch = 128`, `draft_tokens = 4`, `max_concurrent_jobs = 2`.
- **Intel NPU** (`>= 40 TOPS` NPU 4000/5000 vs. `< 40 TOPS` NPU 3720): `prefill_min_batch = 64` / `128`, `draft_tokens = 4` / `3`.
- **Apple ANE** / other: `prefill_min_batch = 64`, `draft_tokens = 4`, `max_concurrent_jobs = 1`.

## Sections & Environment Variables

### `[runtime]`
- `DUBU_RUNTIME__AUTO_DEPS` -> `runtime.auto_deps` (`true` by default; auto-raises Linux soft `RLIMIT_MEMLOCK` and installs pinned, SHA-256-verified runtimes only for detected hardware; disable with `false`, `DUBU_OFFLINE=1`, `DUBU_AUTO_DEPS=0`, or `dubu init --no-auto-deps`)

### `[engine]` & CLI Inference/Quantization Flags
- `DUBU_ENGINE__CTX` -> `engine.ctx` (`>= 64`)
- `DUBU_ENGINE__MAX_BATCH` -> `engine.max_batch` (`>= 1`)
- `DUBU_ENGINE__RESERVE_RAM_FRACTION` -> `engine.reserve_ram_fraction` (`0.05..=0.50`)
- `DUBU_GPU_HEAP_CAP_GB` / `DUBU_HOST_SPILL_AFTER_GB` / `DUBU_UNSAFE_MAX_BATCH` -> runtime memory and batch overrides; kernel micro-knobs (`DUBU_DEV_*`) live in `crates/dubu/src/kernels/tunables.rs`.
- `dubu quantize --size <SIZE> --recipe dynamic-hq` (or `--recipe budget`) `[--block-ldlq] [--e2e-qp]` -> enables tail-aware KLD RCO + super-weight protection (`dynamic-hq`), correlated-Hessian `BlockLDLQ` error feedback, E2E-QP scale recovery, and MoE mass-sorted mixed-precision packing (`DQ4`/`DQ3`/`DQ2`).
- `dubu -s engine.speculative.strategy=self_draft -s engine.speculative.k=4 -s engine.speculative.expert_budget=<B_EXP> {run,serve}` -> configures speculative decoding and MoE verification expert union caps.
- `DUBU_SPEC_MOE_GATE=0` -> opt out of the automatic sparse-MoE ngram speculative gate. By default, high-fan-out sparse MoE models (`>= 32` routed experts, `>= 4` per token) skip draft-model-free ngram/suffix verification when `1 + draft_k` exceeds the graphed decode batch (`1`) and `engine.speculative.expert_budget` is unset, falling back to plain single-token decode; set `engine.speculative.expert_budget` or `DUBU_SPEC_MOE_GATE=0` to keep speculation enabled for A/B runs.
- `DUBU_SPEC_ADAPTIVE_K=1` or `-s engine.speculative.adaptive_k=true` -> opt into the acceptance-EMA adaptive ngram draft horizon for greedy/stochastic ngram and suffix speculation (default off: fixed `engine.speculative.k` / existing horizon). The controller updates an EMA (`alpha = 0.2`) of `accepted / draft_len` and an EMA of measured verify-pass cost relative to plain decode, probes `k` up by one after two consecutive steps with `ema >= 0.85` (and acceptance above the incremental verify cost), and backs `k` down when `ema < 0.55` or below incremental cost. Horizon bounds are `1..=8` for 4-5-bit weights (within Apple's observed `6..=10` sweet spot) and `1..=16` for `Q8_0`, always clamped to `MAX_SPEC_VERIFY_K - 1` and the sparse-MoE verify-width gate (a gate cap of `0` disables speculation regardless of controller `k`); greedy rollback stays exact for any `k` sequence. On `Gemma4`, the horizon is further capped at `draft_k <= 7` (`verify_k <= 8`) because `verify_k >= 9` switches its Q8_0 projections/lm_head from the bit-exact small-batch GEMV path to Q8_0 GEMM; other architectures and quant tiers keep their bounds unchanged.
- `DUBU_SPEC_SUFFIX_BATCHER=1` or `-s engine.speculative.suffix_batcher=true` -> opt into the continuous-batcher suffix-speculation validation path (default off). Enables the batcher's cross-request `GlobalSuffixTree` (`BatcherScheduleOptions::enable_suffix_spec`) for batcher slots, uses `engine.speculative.k` as the per-step draft horizon when non-zero (otherwise the default `5`), and routes suffix-only speculative requests (`-s engine.speculative.strategy=suffix`) through `ContinuousBatcher`; `ngram`, `mtp`, `self_draft`, and `npu` requests keep the direct engine path. Suffix-only requests still respect the sparse-MoE verify gate (`expert_budget` or `DUBU_SPEC_MOE_GATE=0` opt-in) and only speculate while a single active batch slot is decoding. Default-off keeps the existing batcher and server routes unchanged.
- **Long-context verify gate (`kv_span = 64`):** batch-1 decode attention switches to split-KV at `kv_span = 64` while batched `forward_verify_last_k` attention stays single-pass, so the shared context gate trims every speculative draft horizon (`draft_k`) so the `1 + draft_k` verified positions remain below that threshold and disables speculation once the checkpoint reaches `62` (`debug` logs `speculative verify long-context gate` / `speculative verify disabled` for direct `ngram`/MTP/self-draft/NPU paths; `suffix long-context gate` / `suffix speculation disabled` for the batcher suffix path). This applies to all architectures sharing the split-KV attention path; short-context horizons and non-Gemma4 quant-tier bounds are unchanged, and `Gemma4` keeps its `draft_k <= 7` (`verify_k <= 8`) bit-exact verify-width cap. Direct `ngram` remains opt-in (default strategy `off`).

## Pure Size-Based Models & Automatic `ComputePlan`

Model presets, `.dubu` artifacts, and catalog profiles use **strictly size-only names** (`20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `100gb`, `180gb`, `200gb-2node`, `400gb-4node`, `480gb`). `parse_size_spec_gib` (`dubu quantize --size <SIZE>`, defaulting `--recipe budget`) rejects platform-prefixed names such as `mac-20gb` or `win-28gb` (`select_size_profile_name` picks the fitting canonical size tier automatically).

At load/runtime, `DeviceProfile::compute_plan` (and `Device::compute_plan`) automatically adapts compute graphs, synchronization, chunking, and KV allocation for the running hardware without changing the model artifact:

- **`DecodeKernelPath`:** `Dp4aRowQuad` when native `dp4a` (`v_dot4_i32_iu8` on RDNA 3.5) is present; `BitwiseRowQuad` otherwise (Metal, Wave64 Adreno `wgpu`).
- **`PrefillGraphPath`:** selects `Wmma16x16` (`rocm-hip` GFX11), `Metal4CooperativeTensor` (Apple M5+ Neural Accelerators), `AppleCmma8x8` (Apple M4 / Metal `cmma8` on Row-Quad GEMM), `IntelXmx8x16`, or `TiledF32` fallback (`wgpu`).
- **`SyncGraphPolicy`:** `EndOfForwardOnly` on Linux/ROCm vs `PeriodicLayerSync { every_n_layers: 4 }` on `AppleSilicon` and `QualcommAdreno` to prevent `kIOGPU` / WDDM TDR timeouts.
- **Safe Microbatch & Heap Controls:** clamps `max_batch` to `max_safe_prefill_batch` (e.g., `32` on 24 GiB M4, `64` on Adreno X2-90, `1536` on 128 GiB Strix Halo, `2048` on M5+ 512 GiB); Apple Silicon `<= 32 GiB` `metal-native` instead resolves the model-size-aware `prefill_batch_cap` (`128` for total weights `<= 6 GiB`, `32` for `>= 16 GiB` and the `6..16 GiB` gap) so small models avoid 32-token prefill chunking without changing 20 GB-tier defaults, chunks tensors above `max_alloc_bytes` (`RowChunked` on `1.00 GiB` Adreno `wgpu`), probes live Windows DXGI / Vulkan WDDM shared-memory ceilings (`WddmMemoryInfo`, inspectable via `dubu doctor` and configurable via `dubu doctor --fix wddm`), automatically spills excess weights into Host RAM and streams active experts/matrices through reusable GPU staging slots so Windows can utilize remaining physical RAM without rebooting, sets `Always` for PLE/Engram tables on constrained hosts (`prefer_ssd_offload_tables`), and steps KV dtype down automatically (`f16 -> q8 -> q4 -> k4v3 -> k4v2`; `f16 -> q8` for `Ernie55`) when needed to fit without OOM.

### `[memory]` & `[[memory.tiers]]`

Declarative memory and storage tier overrides are applied directly onto `crate::topo::ResourceGraph`, `crate::ledger::BudgetLedger`, and `crate::kv::PagedKvCache::with_spill_tiers` (`ResourceGraph` remains the single source of truth for physical backing capacity, alias deduplication, contention groups, and verified links):

- `DUBU_MEMORY__AUTO_DETECT` -> `memory.auto_detect` (`true` by default; `false` requires at least one enabled `[[memory.tiers]]` entry)
- `DUBU_MEMORY__POLICY` -> `memory.policy` (`auto`, `waterfall`, `fast-zone-first`, `volatile-only`)
- `DUBU_MEMORY__CHANNELS` -> `memory.channels` (optional channel override such as `"8G+48G@5600"`)
- `DUBU_MEMORY__GPU_HEAP_CAP_GB` -> `memory.gpu_heap_cap_gb` (optional GPU domain cap in GiB before host-RAM spilling)
- `DUBU_MEMORY__TOPOLOGY_FILE` -> `memory.topology_file` (optional RFC Section D.9 topology TOML file replacing host discovery)
- `[[memory.tiers]]` entries declare ordered spill tiers (`slow-ram`, `nvme-ssd`, `sata-ssd`, `hdd`, `custom`) with optional `access` (`host-staged`, `direct-block-io`, `buffered-file-io`, `unimplemented`), `capacity_gib`, `path`, `io_threads`, `direct_io`, and `daily_tbw_budget_gb` (daily write-endurance guard).

### `[ssd]`
- `DUBU_SSD__OFFLOAD` -> `ssd.offload` (`auto` [default]: offload large tables over fast memory headroom; `always`: always stream from SSD via bounded DRAM cache for lowest RAM; `off`: keep tables resident in RAM/GPU)
- `DUBU_SSD__CACHE_MB` -> `ssd.cache_mb` (MiB)
- `DUBU_SSD__DIRECT_IO` -> `ssd.direct_io` (bool)
- `DUBU_SSD__IO_THREADS` -> `ssd.io_threads`
- `DUBU_SSD__KV_SPILL_MAX_MB` -> `ssd.kv_spill_max_mb` (MiB)
- **Cold-Expert SSD Tiering (`ColdExpertSsdRuntime` & Linux `io_uring`):** `.dubu` tensors tagged `StorageTier::SsdColdTail` / `StorageTier::SsdRefinement` auto-initialize `ColdExpertSsdRuntime` with `CrossLayerRouterPredictor` prefetching, `B >= B*` prefill refinement gating, and Linux `io_uring` (`IORING_SETUP_SQPOLL | IORING_SETUP_IOPOLL` -> `SQPOLL` -> plain `io_uring` -> `DirectBlockFile` automatic downgrade with `IORING_REGISTER_BUFFERS` + `IORING_OP_READ_FIXED`).

### `[npu]`
- `DUBU_NPU__MODE` -> `npu.mode` (`auto`, `off`, `draft`, `prefill`, `hybrid`, `eco`)
- `DUBU_NPU__PREFERRED_VENDOR` -> `npu.preferred_vendor` (`auto`, `qualcomm`, `amd`, `intel`, `apple`)
- `DUBU_NPU__DRAFT_TOKENS` -> `npu.draft_tokens` (`1..=16`)
- `DUBU_NPU__PREFILL_MIN_BATCH` -> `npu.prefill_min_batch` (`>= 16`)
- `DUBU_NPU__MIN_SPEEDUP_RATIO` -> `npu.min_speedup_ratio` (`1.0..=5.0`)
- `DUBU_NPU__MAX_CONSECUTIVE_FALLBACKS` -> `npu.max_consecutive_fallbacks` (`0` = disable circuit breaker)
- `DUBU_NPU__MAX_CACHE_MB` -> `npu.max_cache_mb` (MiB; evicts oldest `.dubu::npu` entries first)
- `DUBU_NPU__MAX_CONCURRENT_JOBS` -> `npu.max_concurrent_jobs` (`1..=8`)
- Run `dubu bench hardware npu --save-calibration` for NPU microbenchmarks and calibration persistence.

### `[server]`
- `DUBU_SERVER__MAX_CONCURRENT_REQUESTS` -> `server.max_concurrent_requests` (`>= 1`; `ServerStackConfig::default()` is `16`, scaled `8/16/32/64/64` by RAM tier in `DubuConfig::for_hardware()`). Decoupled from `engine.max_batch` (prefill scratch token capacity, e.g. `512`), so `ContinuousBatcher` keeps full prefill chunks alongside high HTTP decode concurrency. Transient bursts wait in a bounded admission queue (`DUBU_SERVER_QUEUE_WAIT_MS`, default up to `30 s` for multi-slot servers) before returning HTTP `503` with `Retry-After: 1`.
- `DUBU_SERVER__MAX_LOADED_MODELS` -> `server.max_loaded_models` (`>= 1`; cold/unloaded catalog models evict the least-recently-used resident slot when at capacity)
- `DUBU_SERVER__REQUEST_TIMEOUT_SECS` -> `server.request_timeout_secs` (`>= 1`)

See [NPU Offloading on UMA](npu.md) for pluggable provider selection (`ProviderRegistry`) and runtime safety controls.
