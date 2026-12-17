# NPU Offloading on UMA

Every target platform supported by Dubu pairs an integrated GPU with an on-die Neural Processing Unit (NPU) sharing the same unified LPDDR5x memory controller:

| Target | GPU (`CubeCL`) | On-die NPU | Zero-copy UMA path |
| --- | --- | --- | --- |
| AMD Strix / Gorgon Halo (`Linux` / `Windows`) | RDNA 3.5 `gfx1151` (HIP / WGPU) | AMD XDNA / XDNA 2 (`/dev/accel/accel*`, XRT) | `dma-buf` / IOMMU SVA |
| Intel Core Ultra (`Linux` / `Windows`) | Intel Arc / UHD (WGPU / Vulkan) | Intel NPU 3720 / 4000 / 5000 (`intel_vpu`, Level Zero VPU enumeration / OpenVINO) | Level Zero USM / `dma-buf` |
| Snapdragon X / X2 (`Windows Arm64`) | Adreno X1-85 / X2-90 (WGPU) | Qualcomm Hexagon HTP (V73 / V81) | FastRPC shared memory |
| Apple Silicon (`macOS`) | Apple GPU (Metal) | Apple Neural Engine (ANE) | `IOSurface` (64B-aligned) |

## Design Principles

Because the CPU, GPU, and NPU share one physical memory bus, single-token decode (`batch == 1`) is bandwidth-bound and should stay on the GPU. `dubu-npu` focuses on workloads that improve arithmetic efficiency or isolate GPU contention:

1. **Heterogeneous Speculative Decoding (`--npu-mode draft` / `hybrid`).** Propose `1..=K` draft tokens via `--npu-draft-model` (using `--npu-mode eco` on the local draft engine when the NPU has an active GEMM executor), `--npu-draft-url` (`HttpNpuDraftSource` with `--npu-async-draft` pipelined lookahead via `AsyncSpeculativeDrafter`), or `--speculative-ngram`, and verify `[last_tok, d_0, ..., d_{m-1}]` in a single parallel forward pass via `TransformerModel::forward_batch_argmax_gpu` with exact KV rollback (`PagedKvCache::rollback`). On TP clusters, rank 0 generates drafts and broadcasts to workers cleanly.
2. **Compute-Bound Prefill & Concurrent GPU || NPU Split (`--npu-mode prefill` / `hybrid`).** Route large matrix multiplications (`batch >= --npu-prefill-min-batch`) across `Standard`, `Gemma4`, `Qwen4`, `MiniMaxM3`, `Hy4Flash`, `Inkling2`, and `Ernie55` (including multi-chunk `Model::forward_scoped` prefill) through `dubu-models::npu_bridge`.
   - **Concurrent Branch & Shared-Expert Overlap (`--npu-parallel-split`).** Run `Gate || Up`, `K || V`, and MoE `Shared Expert || Routed MoE` simultaneously inside `std::thread::scope` (`linear_pair_gpu_npu`, `prepare_shared_expert_weights`, `run_shared_expert_host`), or fuse dual projections (`DualMatMul`) when NPU throughput dominates.
   - **Non-Thrashing Cache & Cost Gating.** `HostFp16WeightCache` pins transposed `[K, N]` FP16 weights up to `--npu-max-ram-mb` (`get_or_pin_f16_weights`) without evicting pinned layers, skipping unpinned layers cleanly without spurious fallbacks. Under `Auto` and `Hybrid`, `NpuSession::should_parallel_split_gemm` enforces calibrated `recommended_prefill_min_batch`, a minimum MAC work floor (`>= 128 * 2048 * 2048` so small per-layer shared experts do not break Adreno `PeriodicLayerSync`), and a Hexagon HTP VTCM spill guard (`rows * cols > 4096 * 4096 && batch < 128`).
3. **Eco Mode (`--npu-mode eco`) & Overflow Layers.** Prefer NPU execution on compact/battery devices or offload tail WDDM-overflow layers via `--npu-overflow-layers`.
4. **Live Silicon Backends & Calibration (`dubu bench --npu`).**
   - **Windows Arm64 (`QualcommQnnHtp`):** In-process `OrtQnnHtpExecutor` loads `OnnxRuntime` + `QnnHtp.dll` (`vtcm_mb=8`, `rpc_control_latency=10`, shared memory allocator, cached `.onnx` context graphs) with pure-Rust IR v9 / opset 19 single/dual MatMul generators (`onnx_proto.rs`) and `K`/`N` 4096-tile decomposition for arbitrary FFN widths.
   - **Linux (`AmdXdnaIoctl`):** Pure-Rust `/dev/accel/accel*` DRM UAPI (`query_summary`, `create_bo`, `export_dmabuf`, `sync_bo`, `close_bo`) probing XDNA 2 AIE geometry, firmware clock/TOPS telemetry, and `dma-buf` shared buffer export.
   - **Calibration:** `dubu bench --npu --save-calibration` validates FP16 parity (`max_abs_err`), benchmarks isolated vs. concurrent `GPU || NPU` GEMMs, and persists hardware-fingerprinted calibration (`npu-calibration.json`) measured at `m = 128`.
5. **GPU-First Non-Blocking UX.** `NpuSession::init_for_device` selects the highest-TOPS or `--npu-vendor`-preferred backend via `NpuProviderRegistry` with zero mandatory SDK dependencies. On cache miss, `BackgroundCompiler` writes `.dubu-npu` artifacts inside a size-bounded LRU cache (`--npu-max-cache-mb`) while the GPU serves requests immediately (`--npu-wait-compile` blocks for deterministic benchmarking). Concurrency limits (`--npu-max-jobs`) and a fallback circuit breaker (`--npu-max-fallbacks`) keep inference smooth under contention.

## Observed Silicon Measurements

- **`win01` (Snapdragon X2 Elite Extreme, Adreno X2-90 `wgpu` + Hexagon V81 QNN 2.32.0):**
  - `dubu bench --npu` FP16 GEMM parity `[64,1024]x[1024,1024]`: `max_abs_err=0.00022` (`PASS`).
  - `128x4096x4096`: GPU `1.177 TF/s`, NPU `1.124 TF/s`, Concurrent `GPU || NPU` `1.952 TF/s` (+65.8%, `0.85x` scaling).
  - `256x4096x4096`: GPU `1.595 TF/s`, NPU `2.016 TF/s`, Concurrent `GPU || NPU` `2.871 TF/s` (+80.0%, `0.79x` scaling).
  - `256x5376x5376`: GPU `1.652 TF/s`, NPU `2.162 TF/s`, Concurrent `GPU || NPU` `3.278 TF/s` (+98.4%, `0.86x` scaling).
  - End-to-end `Qwen4-35B-A3B` (`--ctx 2048 --prompt-len 128 --gen-len 16`, `--npu-mode hybrid` vs `off`): `pp128: 70.48 tok/s` / `tg16: 30.62 tok/s` vs `68.38` / `30.15 tok/s` (zero decode or prefill regression); forced `--npu-mode prefill` exercises live QNN Shared Expert + QSA overlap (`gemm_ops=86 concurrent=21 shared_exp=40 fallbacks=0`).
- **`gpu01` (AMD Strix Halo, Radeon 8060S `rocm-hip` `gfx1151` + AMD XDNA 2 `/dev/accel/accel0`):**
  - Live `amdxdna` ioctl probe: `AIE v1.1 | 8 cols x 4 core rows | FW 1.1.2.65 | 1800 MHz max (1267 MP-NPU MHz) | 58 TOPS | max_tasks=16`; `create_bo(4KiB, SHMEM)` -> `dma-buf export OK`.
  - `Qwen4-35B-A3B` (`--backend hip`, `--prompt-len 32 --gen-len 8 --npu-mode off`): `pp32: 220.54 tok/s | tg8: 26.68 tok/s`.

## CLI Usage

```sh
# Inspect detected GPU, NPU runtime dependencies, and hardware defaults
dubu doctor
dubu info
dubu config --json

# Benchmark FP16 parity, GPU vs NPU vs GPU||NPU throughput, and save calibration
dubu bench --npu --save-calibration

# Run with automatic NPU offload (default: --npu-mode auto)
dubu run -m model.gguf -p "Hello" --npu-mode auto

# Run with concurrent split + external NPU draft server + bounded pinned FP16 weight RAM
dubu run -m target.gguf -p "Explain UMA" --npu-mode hybrid --npu-parallel-split true --npu-draft-url http://127.0.0.1:52625 --npu-async-draft true --npu-max-ram-mb 2048
```

All NPU allocations are accounted for inside [`UmaMemoryBudget`](../../crates/dubu-core/src/memory.rs) via `admit_with_npu` so combined GPU and NPU memory never exceeds physical RAM headroom. See [Stack Configuration](configuration.md) for the full layered config reference.
