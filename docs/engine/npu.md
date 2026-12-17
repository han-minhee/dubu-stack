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

1. **Heterogeneous Speculative Decoding (`--npu-mode draft` / `hybrid`).** Propose `1..=K` draft tokens (via `--npu-draft-model` or `--speculative-ngram`) and verify `[last_tok, d_0, ..., d_{m-1}]` in a single parallel forward pass via `TransformerModel::forward_batch_argmax_gpu` with exact KV rollback (`PagedKvCache::rollback`).
2. **Compute-Bound Prefill Offload (`--npu-mode prefill` / `hybrid`).** Route large `Q8_0SoA` / `Q4_0SoA` matrix multiplications (`batch >= --npu-prefill-min-batch`) through `NpuGemmExecutor` only when `NpuCalibration::should_offload_prefill` predicts at least a 10% speedup including handoff overhead.
3. **Eco Mode (`--npu-mode eco`).** Prefer NPU execution on compact/battery devices to reduce wattage and thermal load.
4. **GPU-First Non-Blocking UX.** `NpuSession::init_for_device` selects the highest-TOPS or `--npu-vendor`-preferred backend via `NpuProviderRegistry` with zero mandatory SDK dependencies. On cache miss, `BackgroundCompiler` writes `.dubu-npu` artifacts inside a size-bounded LRU cache (`--npu-max-cache-mb`) while the GPU serves requests immediately (`--npu-wait-compile` blocks for deterministic benchmarking). Concurrency limits (`--npu-max-jobs`) and a fallback circuit breaker (`--npu-max-fallbacks`) keep inference smooth under contention.

## CLI Usage

```sh
# Inspect detected GPU, NPU runtime dependencies, and hardware defaults
dubu doctor
dubu info
dubu config --json

# Run with automatic NPU offload (default: --npu-mode auto)
dubu run -m model.gguf -p "Hello" --npu-mode auto

# Run with speculative draft verification, vendor pin, and cache bounds
dubu run -m target.gguf -p "Explain UMA" --npu-mode hybrid --npu-vendor qualcomm --npu-draft-model draft.gguf --npu-draft-tokens 4 --npu-max-cache-mb 2048
```

All NPU allocations are accounted for inside [`UmaMemoryBudget`](../../crates/dubu-core/src/memory.rs) via `admit_with_npu` so combined GPU and NPU memory never exceeds physical RAM headroom. See [Stack Configuration](configuration.md) for the full layered config reference.
