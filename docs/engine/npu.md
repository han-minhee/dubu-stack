# NPU Offloading on UMA

Every target platform supported by Dubu pairs an integrated GPU with an on-die Neural Processing Unit (NPU) sharing the same unified LPDDR5x memory controller:

| Target | GPU (`CubeCL`) | On-die NPU | Zero-copy UMA path |
| --- | --- | --- | --- |
| AMD Strix / Gorgon Halo (`Linux` / `Windows`) | RDNA 3.5 `gfx1151` (HIP / WGPU) | AMD XDNA / XDNA 2 (`/dev/accel/accel*`, XRT) | `dma-buf` / IOMMU SVA |
| Intel Core Ultra (`Linux` / `Windows`) | Intel Arc / UHD (WGPU / Vulkan) | Intel NPU 3720 / 4000 / 5000 (`intel_vpu`, Level Zero VPU enumeration / OpenVINO) | Level Zero USM / `dma-buf` |
| Snapdragon X / X2 (`Windows Arm64`) | Adreno X1-85 / X2-90 (WGPU) | Qualcomm Hexagon HTP (V73 / V81) | FastRPC shared memory |
| Apple Silicon (`macOS`) | Apple GPU (Metal) | Apple Neural Engine (ANE) | `IOSurface` (64B-aligned) |

## Design Principles

Because the CPU, GPU, and NPU share one physical memory bus, single-token decode (`batch == 1`) is bandwidth-bound and should stay on the GPU. `dubu::npu` focuses on workloads that improve arithmetic efficiency or isolate GPU contention:

1. **Heterogeneous Speculative Decoding (`--npu-mode draft` / `hybrid`).** Propose `1..=K` draft tokens via `--npu-draft-model` (using `--npu-mode eco` on the local draft engine when the NPU has an active GEMM executor), `--npu-draft-url` (`HttpNpuDraftSource` with `--npu-async-draft` pipelined lookahead via `AsyncSpeculativeDrafter`), or `--speculative-ngram`, and verify `[last_tok, d_0, ..., d_{m-1}]` in a single parallel forward pass via `TransformerModel::forward_batch_argmax_gpu` with exact KV rollback (`PagedKvCache::rollback`). On TP clusters, rank 0 generates drafts and broadcasts to workers cleanly.
2. **Compute-Bound Prefill & Concurrent GPU || NPU Split (`--npu-mode prefill` / `hybrid`).** Route large matrix multiplications (`batch >= --npu-prefill-min-batch`) across `Standard`, `Gemma4`, `Qwen4`, `MiniMaxM3`, `Hy4Flash`, `Inkling2`, and `Ernie55` (including multi-chunk `Model::forward_scoped` prefill) through `dubu::models::npu_bridge`.
   - **Concurrent Branch & Shared-Expert Overlap (`--npu-parallel-split`).** Run `Gate || Up`, `K || V`, and MoE `Shared Expert || Routed MoE` simultaneously inside `std::thread::scope` (`linear_pair_gpu_npu`, `prepare_shared_expert_weights`, `run_shared_expert_host`), or fuse dual projections (`DualMatMul`) when NPU throughput dominates.
   - **Non-Thrashing Cache & Cost Gating.** `HostFp16WeightCache` pins transposed `[K, N]` FP16 weights up to `--npu-max-ram-mb` (`get_or_pin_f16_weights`) without evicting pinned layers, skipping unpinned layers cleanly without spurious fallbacks. Under `Auto` and `Hybrid`, `NpuSession::should_parallel_split_gemm` enforces calibrated `recommended_prefill_min_batch`, a minimum MAC work floor (`>= 128 * 2048 * 2048` so small per-layer shared experts do not break Adreno `PeriodicLayerSync`), and a Hexagon HTP VTCM spill guard (`rows * cols > 4096 * 4096 && batch < 128`).
3. **Eco Mode (`--npu-mode eco`) & Overflow Layers.** Prefer NPU execution on compact/battery devices or offload tail WDDM-overflow layers via `--npu-overflow-layers`.
4. **Live Silicon Backends & Calibration (`dubu bench hardware --suite npu`).**
   - **Windows Arm64 (`QualcommQnnHtp`):** In-process `OrtQnnHtpExecutor` loads `OnnxRuntime` + `QnnHtp.dll` (`vtcm_mb=8`, `rpc_control_latency=10`, shared memory allocator, cached `.onnx` context graphs) with pure-Rust IR v9 / opset 19 single/dual MatMul generators (`onnx_proto.rs`) and `K`/`N` 4096-tile decomposition for arbitrary FFN widths.
   - **Linux AMD XDNA 2 (`AmdXrt` / `AmdXdnaIoctl`):** Pure-Rust `/dev/accel/accel*` DRM UAPI (`query_summary`, `create_bo`, `export_dmabuf`, `sync_bo`, `close_bo`) plus `AmdXrtGemmExecutor` (`GemmExecutor`, `bfp16ebs8` encoder/decoder, pure-Rust AIE2P transaction generator `gen_bfp16_gemm_seq`, zero-hard-link `dlopen` of `libdubu_xrt_bridge.so` over XRT 2.21+ `xrt::hw_context` and `aiebu`). On `gpu02` (`[0000:c7:00.1] NPU Strix Halo`, `8×4` AIE2P, `FW 1.1.2.65`, `max_clk = 1800 MHz`, `max_tops = 58`, `XRT 2.21.75`) using MIT-licensed `ROCm/FastFlowLM` `audio_gemm.xclbin` (`bfp16_gemm`), `AmdXrtGemmExecutor` achieved `max_err_vs_f64 = 0.027371`, `dmabuf_fd = OK`, `[256×1024×1024] = 168.5 µs` (`3.19 TFLOPS`), `[1024×1024×4096] = 567.9 µs` (`15.13 TFLOPS`), and `[4096×1024×4096] = 1800.9 µs` (`19.08 TFLOPS`), with live same-process concurrent `HIP (gfx1151) || XDNA 2` overlapping `gpu_only = 11.27 ms` + `npu_only = 14.28 ms` (`seq = 25.55 ms`) into **`parallel_wall = 17.31 ms` (`saved = 8.24 ms`, `1.48×`)**. Note: XRT's `64 MB` device ring `mmap` requires elevated `memlock` (`ulimit -l unlimited`).
   - **Calibration:** `dubu bench hardware --suite npu --save-calibration` validates FP16 parity (`max_abs_err`), benchmarks isolated vs. concurrent `GPU || NPU` GEMMs, and persists hardware-fingerprinted calibration (`npu-calibration.json`) measured at `m = 128`.
5. **GPU-First Non-Blocking UX.** `NpuSession::init_for_device` selects the highest-TOPS or `--npu-vendor`-preferred backend via `ProviderRegistry` with zero mandatory SDK dependencies. On cache miss, `BackgroundCompiler` writes `.dubu::npu` artifacts inside a size-bounded LRU cache (`--npu-max-cache-mb`) while the GPU serves requests immediately (`--npu-wait-compile` blocks for deterministic benchmarking). Concurrency limits (`--npu-max-jobs`) and a fallback circuit breaker (`--npu-max-fallbacks`) keep inference smooth under contention.

## CLI Usage

```sh
# Inspect detected GPU, NPU runtime dependencies, and hardware defaults
dubu doctor
dubu --json config show

# Benchmark FP16 parity, GPU vs NPU vs GPU||NPU throughput, and save calibration
dubu bench hardware --suite npu --save-calibration

# Run with automatic NPU offload (default: npu.mode=auto)
dubu -s npu.mode=auto run -m model.gguf -p "Hello"

# Run with concurrent split + external NPU draft server + bounded pinned FP16 weight RAM
dubu -s npu.mode=hybrid -s npu.parallel_split=true -s npu.draft_url=http://127.0.0.1:52625 -s npu.async_draft=true -s npu.max_ram_mb=2048 run -m target.gguf -p "Explain UMA"
```

All NPU allocations are accounted for inside [`MemoryBudget`](../../crates/dubu/src/core/memory/mod.rs) via `admit_with_npu` so combined GPU and NPU memory never exceeds physical RAM headroom. See [Stack Configuration](configuration.md) for the full layered config reference.
