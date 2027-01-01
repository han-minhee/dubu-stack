# Stack Configuration

Dubu resolves one layered config across the inference engine, SSD offload, NPU offload, and HTTP server.

```sh
dubu doctor
dubu config show
dubu config keys
dubu --json config show
dubu config set engine.ctx=16384
```

## Precedence

Lowest to highest:

1. **Hardware defaults** from detected GPU, NPU, memory topology, RAM, and CPU cores. On asymmetrical Flex Mode hosts (for example `8 GiB + 48 GiB`), `ssd.offload=auto` bounds resident tables to the fast interleaved zone (`DUBU_DEV_MEMORY_CHANNELS=8G+48G@5600` overrides detection for testing).
2. **TOML file** (`-c/--config <PATH>`, default `dubu.toml`). Unset fields inherit hardware defaults.
3. **Environment variables** (`DUBU_<SECTION>__<KEY>`; kernel micro-knobs use `DUBU_DEV_*`).
4. **CLI overrides** (`-s/--set section.key=value`, repeatable) and explicit flags.

## Hardware Tier Defaults

| RAM tier | `engine.ctx` | `engine.max_batch` (Non-AMD / AMD) | `server.max_concurrent_requests` | `server.max_loaded_models` | `ssd.cache_mb` | `ssd.io_threads` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `<= 24 GiB` | `4096` | `64` / `64` | `8` | `1` | `128 MiB` | `2..4` |
| `< 64 GiB` | `8192` | `128` / `512` | `16` | `2` | `256 MiB` | `2..8` |
| `< 96 GiB` | `12288` | `192` / `1024` | `32` | `2` | `512 MiB` | `4..8` |
| `< 160 GiB` | `16384` | `256` / `512` | `64` | `4` | `1024 MiB` | `4..8` |
| `>= 160 GiB` | `32768` | `512` / `2048` | `64` | `6` | `2048 MiB` | `4..12` |

On Apple Silicon `<= 32 GiB` (`metal-native`), `engine.max_batch` defaults to `128`, capped at load to `128` for models `<= 6 GiB` and `32` for larger models (`DUBU_UNSAFE_MAX_BATCH` bypasses caps).

NPU defaults scale by vendor and RAM:

- `max_cache_mb`: `2048` (`< 32G`), `4096` (`32–64G`), `8192` (`>= 64G`).
- `max_ram_mb`: `1024` (`< 32G`), `2048` (`32–64G`), `4096` (`>= 64G`).
- **Qualcomm Hexagon (`>= 70 TOPS`):** `prefill_min_batch=32`, `draft_tokens=5`, `max_concurrent_jobs=1` (guarded by calibration and VTCM spill check below `batch=128`).
- **AMD XDNA / XDNA 2 (`>= 40 TOPS`):** `prefill_min_batch=128`, `draft_tokens=4`, `max_concurrent_jobs=2`.
- **Intel NPU (`>= 40` / `< 40 TOPS`):** `prefill_min_batch=64`/`128`, `draft_tokens=4`/`3`.
- **Apple ANE / other:** `prefill_min_batch=64`, `draft_tokens=4`, `max_concurrent_jobs=1`.

## Sections & Environment Variables

### `[runtime]`
- `DUBU_RUNTIME__AUTO_DEPS` -> `runtime.auto_deps` (default `true`; raises Linux soft `RLIMIT_MEMLOCK` and installs verified runtimes for detected NPUs. Disable with `false`, `DUBU_OFFLINE=1`, `DUBU_AUTO_DEPS=0`, or `--no-auto-deps`).

### `[engine]` & CLI flags
- `DUBU_ENGINE__CTX` -> `engine.ctx` (`>= 64`).
- `DUBU_ENGINE__MAX_BATCH` -> `engine.max_batch` (`>= 1`).
- `DUBU_ENGINE__RESERVE_RAM_FRACTION` -> `engine.reserve_ram_fraction` (`0.05..=0.50`).
- `DUBU_GPU_HEAP_CAP_GB`, `DUBU_HOST_SPILL_AFTER_GB`, `DUBU_UNSAFE_MAX_BATCH` -> memory and batch overrides (`DUBU_DEV_*` knobs live in `crates/dubu/src/kernels/tunables.rs`).
- `dubu quantize --size <SIZE> --recipe dynamic-hq` (or `budget`) `[--block-ldlq] [--e2e-qp]` -> mixed-precision `.dubu` quantization (`qwen4-24gb` / `qwen4-dq4` keep active weights inside Flex Mode fast zones).
- **Speculative decoding (`-s engine.speculative.strategy=self_draft|ngram|suffix -s engine.speculative.k=4 -s engine.speculative.expert_budget=<B>`):**
  - `expert_budget`: enables training-free verification-time MoE-Spec global expert budgeting (aggregates routing weights across verify tokens, preserves each token's top-1 expert, remaps dropped slots to each token's best kept expert, and renormalizes surviving weights).
  - `DUBU_SPEC_MOE_GATE=0`: bypasses the default sparse-MoE gate (models with `>= 32` routed experts and `>= 4`/token disable draft-free n-gram/suffix verification unless `expert_budget` is set).
  - `DUBU_SPEC_ADAPTIVE_K=1` (`engine.speculative.adaptive_k=true`): enables acceptance-EMA adaptive draft horizon (off by default; `1..=8` for 4–5-bit weights, `1..=16` for `Q8_0`, capped at `draft_k <= 7` on `Gemma4`).
  - `DUBU_SPEC_SUFFIX_BATCHER=1` (`engine.speculative.suffix_batcher=true`): routes suffix-only speculation through the continuous batcher's shared suffix tree (off by default; active while a single slot decodes).
  - **Long-context verify gate:** trims `draft_k` so verified positions stay below the `kv_span=64` split-KV threshold and disables speculation at position `>= 62`.

## Size-Only Models & Auto Adaptation

Profiles and `.dubu` names use size only: `20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `100gb`, `180gb`, `200gb-2node`, `400gb-4node`, `480gb`. Platform-prefixed names are rejected. At load time, dubu selects automatically:

- **Decode/prefill kernels:** native DP4A when available, otherwise bitwise Row-Quad; WMMA (`rocm-hip`), Metal 4 cooperative tensors (M5+), `8×8` CMMA (M1–M4), Intel XMX `8×16`, or tiled `F32` (`wgpu`).
- **Sync policy:** end-of-forward on Linux/ROCm; every 4 layers on Apple and Adreno to avoid TDR timeouts.
- **Heap & KV adaptation:** chunks oversized tensors (`RowChunked` on `1 GiB` Adreno `wgpu`), spills past Windows WDDM shared-memory ceilings (`dubu doctor --fix wddm`), offloads large lookup tables on tight RAM, and steps KV down (`f16 -> q8 -> q4 -> k4v3 -> k4v2`; `f16 -> q8` on `Ernie55`) to prevent OOM.

### `[memory]` & `[[memory.tiers]]`
- `DUBU_MEMORY__AUTO_DETECT` -> `memory.auto_detect` (default `true`; `false` requires at least one enabled `[[memory.tiers]]`).
- `DUBU_MEMORY__POLICY` -> `memory.policy` (`auto`, `waterfall`, `fast-zone-first`, `volatile-only`).
- `DUBU_MEMORY__CHANNELS` -> `memory.channels` (e.g. `"8G+48G@5600"`).
- `DUBU_MEMORY__GPU_HEAP_CAP_GB` -> `memory.gpu_heap_cap_gb` (GiB before host spill).
- `DUBU_MEMORY__TOPOLOGY_FILE` -> `memory.topology_file` (TOML override replacing discovery).
- `[[memory.tiers]]`: ordered spill tiers (`slow-ram`, `nvme-ssd`, `sata-ssd`, `hdd`, `custom`) with `access` (`host-staged`, `direct-block-io`, `buffered-file-io`, `unimplemented`), `capacity_gib`, `path`, `io_threads`, `direct_io`, and `daily_tbw_budget_gb`.

### `[ssd]`
- `DUBU_SSD__OFFLOAD` -> `ssd.offload` (`auto` [default], `always`, `off`).
- `DUBU_SSD__CACHE_MB` -> `ssd.cache_mb` (MiB).
- `DUBU_SSD__DIRECT_IO` -> `ssd.direct_io` (bool).
- `DUBU_SSD__IO_THREADS` -> `ssd.io_threads`.
- `DUBU_SSD__KV_SPILL_MAX_MB` -> `ssd.kv_spill_max_mb` (MiB).
- Cold-tail `.dubu` experts auto-use SSD tiering with Linux `io_uring` (downgrading automatically to direct block I/O if unsupported).

### `[npu]`
- `DUBU_NPU__MODE` -> `npu.mode` (`auto`, `off`, `draft`, `prefill`, `hybrid`, `eco`).
- `DUBU_NPU__PREFERRED_VENDOR` -> `npu.preferred_vendor` (`auto`, `qualcomm`, `amd`, `intel`, `apple`).
- `DUBU_NPU__DRAFT_TOKENS` -> `npu.draft_tokens` (`1..=16`).
- `DUBU_NPU__PREFILL_MIN_BATCH` -> `npu.prefill_min_batch` (`>= 16`).
- `DUBU_NPU__MIN_SPEEDUP_RATIO` -> `npu.min_speedup_ratio` (`1.0..=5.0`).
- `DUBU_NPU__MAX_CONSECUTIVE_FALLBACKS` -> `npu.max_consecutive_fallbacks` (`0` disables breaker).
- `DUBU_NPU__MAX_CACHE_MB` -> `npu.max_cache_mb` (MiB LRU cache for `.dubu::npu`).
- `DUBU_NPU__MAX_CONCURRENT_JOBS` -> `npu.max_concurrent_jobs` (`1..=8`).
- `DUBU_NPU__POWER_PROFILE` -> `npu.power_profile` (`max-perf`, `balanced` [default EDP knee], `max-efficiency`, `eco`).
- `DUBU_NPU__POWER_BUDGET_WATTS` -> `npu.power_budget_watts` (optional package watt cap for Pareto M-split scheduling).
- `DUBU_NPU__PREWARM_BUDGET_MS` -> `npu.prewarm_budget_ms` (default `0` non-blocking; `> 0` caps synchronous load-time NPU FP16 weight prewarm across all architectures).

### `[server]`
- `DUBU_SERVER__MAX_CONCURRENT_REQUESTS` -> `server.max_concurrent_requests` (`>= 1`; default `16`, scaled `8/16/32/64/64` by RAM tier). Decoupled from `engine.max_batch`; excess bursts wait in a bounded queue (`DUBU_SERVER_QUEUE_WAIT_MS`, up to `30 s`) before returning `503` with `Retry-After: 1`. *(Note: `dubu serve` currently clamps `prefill_chunk_size = engine.max_batch.clamp(1, 512)` and logs a startup warning when `engine.max_batch < 64`, recommending `server.max_concurrent_requests` for HTTP concurrency — e.g. `qwen4-35b-a3b-20gb` at `85W`: `max_batch=16` `19.2 out_tok/s / 2,422 ms` TTFT vs `64` `31.9 / 1,098 ms` vs `512` `42.8 / 572 ms`.)*
- `DUBU_SERVER__MAX_LOADED_MODELS` -> `server.max_loaded_models` (`>= 1`, LRU eviction).
- `DUBU_SERVER__REQUEST_TIMEOUT_SECS` -> `server.request_timeout_secs` (`>= 1`).

See [NPU offloading](npu.md) for backend selection and runtime setup.
