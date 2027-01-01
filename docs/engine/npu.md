# NPU Offloading on UMA

Every target UMA platform pairs an integrated GPU with an on-die NPU on the same LPDDR5x memory bus:

| Target | GPU | On-die NPU | Zero-copy path |
| --- | --- | --- | --- |
| AMD Strix / Gorgon Halo (`Linux` / `Windows`) | RDNA 3.5 `gfx1151` | XDNA / XDNA 2 (`XRT`) | `dma-buf` / pinned stage |
| Intel Core Ultra (`Linux` / `Windows`) | Arc / UHD (`WGPU`) | NPU 3720 / 4000 / 5000 (`OpenVINO`) | Level Zero USM / `dma-buf` |
| Snapdragon X / X2 (`Windows Arm64`) | Adreno X1-85 / X2-90 | Hexagon HTP V73 / V81 (`QNN`) | FastRPC shared mem |
| Apple Silicon (`macOS`) | Apple GPU (`Metal`) | Apple Neural Engine (`CoreML`) | `IOSurface` (64 B) |

## How it works

Single-token decode (`batch == 1`) is memory-bandwidth-bound and stays on the GPU. `dubu::npu` targets compute-bound and parallel work:

- **Prefill and parallel split (`npu.mode=prefill|hybrid`):** Unified `crates/dubu/src/models/npu_bridge/{mod,cache,dispatch,ffn,diffusion}.rs` offloads large GEMMs (`batch >= npu.prefill_min_batch`) and overlaps `Gate || Up`, `K || V`, and MoE shared experts (`SharedExpert || RoutedMoE` inside `PackedMoe`) alongside the GPU across all 11 supported LLM architectures (`Standard`, `Gemma4`, `Qwen4`, `DeepSeekV41`, `Ernie55`, `Hy4Flash`, `Inkling2`, `Ling3`, `MiniMaxM3`, `MuseGlimmer`, `NemoChonk`), plus native diffusion engines (`flux3_klein`, `krea2_turbo`, `magi2`, `minimax_h3`) and cached transposed FP16 weights for EarVAE. Guarded `with_m_split_scratch` leases eliminate per-projection GPU allocations and aliasing, and `FusedFfnOutcome` distinguishes ineligible shapes from attempted failures so retry paths never double-dispatch. Automatic cost gating and a Hexagon VTCM spill guard prevent slowdowns on small shapes.
- **Power-Pareto coordination (`npu.power_profile`, `npu.power_budget_watts`):** Profiles live power, energy, thermal, and battery state (`EnergyMeter` / `sample_power_telemetry`: Linux `amdgpu` PPT / `amdxdna` / `intel_vpu` / RAPL / `power_supply`, macOS `pmset` + thermal level, Windows `GetSystemPowerStatus`). Shared-SoC `ContentionKind::PackageTdp` coupling applies DVFS derating in `solve_hetero_m_split_pareto()` across four operating profiles: `max-perf`, `balanced` (default EDP knee; auto-shifts to `eco` on battery or thermal throttle), `max-efficiency`, and `eco`. Backends map the active profile to native clock/power modes (OpenVINO `PERFORMANCE_HINT`/`NPU_TURBO`, QNN `htp_performance_mode`, XDNA 2 concurrent-split gating in `eco`).
- **Speculative drafting (`npu.mode=draft|hybrid`):** Generates `1..=K` drafts via a local eco-mode model, an external draft server (`npu.draft_url` with `npu.async_draft`), or n-grams, then verifies them in one GPU pass with exact KV rollback. Optional MoE-Spec global expert budgeting (`engine.speculative.expert_budget`) caps unique routed experts during verification and remaps dropped slots cleanly.
- **Eco mode and overflow (`npu.mode=eco`):** Favors NPU execution for battery-constrained devices (disabling concurrent GPU+NPU power spikes) or tail layers exceeding WDDM GPU heap limits (`--npu-overflow-layers`). On AMD XDNA 2, `eco` runs native `bfp16ebs8` (`max_abs_err ≈ 0.008`), which can shift greedy output on outlier-sensitive MoE/DeltaNet models compared to `auto`/`hybrid` (exact greedy parity).
- **Zero-copy, quantized graphs, and safety guards:** Persistent host/device staging avoids repeated copies. QNN and OpenVINO support quantized `MatMulNBits`/`W4A16`/`W8A8` graphs with automatic FP16 fallback (`DUBU_NPU_QUANT_GRAPHS=0` disables). Intel OpenVINO dispatches directly up to `INTEL_MAX_DIRECT_DIM = 5376` (`INTEL_TILE_DIM = 5376`, avoiding `2×2688` tiling overhead on `5376×5376` with zero `DEVICE_LOST`) and keys in-memory sessions by all four power profiles; QNN HTP likewise includes the active power profile in `QnnSessionKey` and content-keys `WeightTileCacheKey`. On XDNA 2, GPU `16_xdna_bfp16.hip` packing is default (`DUBU_XDNA_CPU_PACK=1` opts into single-threaded CPU AVX-512F packing). An outlier guard rejects extreme activations on XDNA 2 `bfp16ebs8` (`DUBU_XDNA_DISABLE_OUTLIER_GUARD=1` opts out); `ZeroCopyGemmStatus::NumericalDecline` fast-skips wasted GPU→CPU readbacks and a circuit breaker falls back cleanly to GPU after consecutive declines.
- **Non-blocking startup & CPU MoE:** `npu.mode=auto` skips cold-prompt dequant stalls (`DUBU_NPU_SYNC_DEQUANT=1` forces sync; `DUBU_NPU_PREWARM=1` runs uncapped sync prewarm across all 11 architectures; `npu.prewarm_budget_ms > 0` caps prewarm wall time). Cold host-spilled MoE experts run on CPU with grouped 4-token SIMD (`AVX-512F`, `AVX2+FMA+F16C`, `ARM64 NEON+DotProd`), controlled by `DUBU_HYBRID_CPU_MOE=auto|1|0`.
- **Optional overrides:** Force fused FFN subgraphs with `DUBU_NPU_FUSED_FFN=1`, enable unified per-stage timing across all 4 NPU backends with `DUBU_NPU_PROFILE=1`, and load custom accelerators via `DUBU_ACCEL_ABI_V1` (`DUBU_ACCEL_PLUGINS` or `~/.local/share/dubu/plugins`).

## Supported backends & runtime setup

No vendor SDK is required at compile time. With `runtime.auto_deps=true` (default), startup raises Linux soft `RLIMIT_MEMLOCK` up to the hard limit and downloads SHA-256-verified runtimes only for detected NPUs:

- **AMD XDNA 2:** `ROCm/FastFlowLM` `v1.0.17` (`audio_gemm.xclbin`, MIT) + `libdubu_xrt_bridge.so` (9-function C ABI over XRT 2.21+; set `DUBU_XRT_BRIDGE_LIB` if built outside runtime search paths).
- **Intel NPU 5000:** OpenVINO `2026.5.1` (`openvino_c`, Apache-2.0).
- **Qualcomm Hexagon V81:** `Microsoft.ML.OnnxRuntime.QNN` `1.24.4` (MIT).
- **Apple ANE:** Built-in CoreML and `IOSurface` (zero install).

Override lookup order with `DUBU_NPU_RUNTIME_DIR` or mirror downloads with `DUBU_NPU_MIRROR_URL`. Disable automatic provisioning with `runtime.auto_deps=false`, `DUBU_OFFLINE=1`, `DUBU_AUTO_DEPS=0`, or `--no-auto-deps`. Live counters (`dubu:npu_*`) appear in `/admin/v1/status`, `/metrics`, `dubu doctor`, and the TUI.

## Verified throughput

Release measurements with `dubu bench hardware npu --save-calibration` and live greedy token parity checks:

| Hardware | NPU | Parity | Verified Throughput | Live Model Check |
| --- | --- | --- | --- | --- |
| **AMD Strix Halo** (`gpu02`, ROCm HIP) | XDNA 2 | `max_abs_err=0.00838` | `19.66 TF/s` pre-packed · `9.70 TF/s` (`120W`) / `9.25 TF/s` (`85W` GPU-pack) zero-copy · **`10.06`** (`120W`) / `7.92 TF/s` (`85W`) concurrent (`256×5376²`) | `Qwen4-35B-A3B`: `757.7 ms` TTFT, `35.89 tok/s` (`24/24` exact); `Gemma 4`: `16/16` exact |
| **Apple M4** (`mac01`, Metal) | ANE | `max_abs_err=0.00429` | `3.64–3.71 TF/s` NPU (`256×4096²`) · **`3.78–4.09 TF/s`** concurrent (`256×5376²`, `max-perf`) | `Qwen3-4B`: `18/18` parity incl. `518`-tok (`> ANE_MAX_M_TILE=256`, exact), zero `auto` overhead (`24,515` launches) |
| **Snapdragon X2 Elite** (`win01`, WGPU) | Hexagon V81 | `max_abs_err=0.00022` | `2.87 TF/s` Dual-HMX (`256×4096²`) · **`3.43 TF/s`** concurrent (`256×5376²`, `eta=0.90×`) | `Qwen3-4B`: `24/24` exact (`off == auto == hybrid`, `hybrid pp128 76.7×` recovery) |
| **Intel Core Ultra 7 356H** (`win02`, WGPU) | NPU 5000 | `max_abs_err=0.00017` | **`1.03 TF/s`** (`256×4096²`) · **`0.97 TF/s`** `GPU\|\|NPU` (`256×5376²`, **`3.17×`** w/ `5376` direct, zero `DEVICE_LOST`) | `Qwen3-4B`: `24/24` exact; live `hybrid` (`min_batch=32`): `36/36` conc., `0` fallbacks |

*(Note: Campaign `1edd689` Wave 1 runs above supersede earlier `1.41 TF/s` Intel NPU 5000 and `8.27/7.52 TF/s` XDNA 2 snapshots; end-to-end `hybrid` prefill tuning is tracked separately in the DUBU Linear campaign benchmark log.)*

Grouped 4-token CPU MoE also hits `96.0 GB/s` eff. (`Q8_0SoA`) / `36.8 GB/s` (`UProg24`) on `AVX-512F` (`gpu02`), and `149.8 GB/s` eff. (`Q8_0SoA`) / `29.4 GB/s` (`UProg24`) on `ARM64 NEON+DotProd` (`mac01`).

## CLI usage

```sh
# Inspect GPU, NPU runtime status, and defaults
dubu doctor
dubu doctor --fix deps
dubu doctor --fix npu
dubu init --setup-npu

# Save Schema v3 hardware and NPU calibration
dubu bench hardware autotune --save-calibration
dubu bench hardware npu --save-calibration

# Automatic offload (default)
dubu -s npu.mode=auto run -m model.gguf -p "Hello"

# Concurrent split with external draft server, power profile, and capped FP16 weight RAM
dubu -s npu.mode=hybrid -s npu.power_profile=balanced -s npu.parallel_split=true \
  -s npu.draft_url=http://127.0.0.1:52625 -s npu.async_draft=true \
  -s npu.max_ram_mb=2048 run -m target.gguf -p "Explain UMA"
```

All NPU allocations count against the shared host memory budget. See [Stack configuration](configuration.md) for all `[npu]` settings.
