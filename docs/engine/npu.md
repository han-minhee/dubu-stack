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
4. **Live Silicon Backends & Calibration (`dubu bench hardware npu`).**
   - **Windows Arm64 (`QualcommQnnHtp`):** In-process `OrtQnnHtpExecutor` loads `OnnxRuntime` + `QnnHtp.dll` (`vtcm_mb=8`, `rpc_control_latency=10`, shared memory allocator, cached `.onnx` context graphs) with pure-Rust IR v9 / opset 19 single/dual MatMul generators (`onnx_proto.rs`) and `K`/`N` 4096-tile decomposition for arbitrary FFN widths.
   - **Linux AMD XDNA 2 (`AmdXrt` / `AmdXdnaIoctl`):** Pure-Rust `/dev/accel/accel*` DRM UAPI (`query_summary`, `create_bo`, `export_dmabuf`, `sync_bo`, `close_bo`) plus `AmdXrtGemmExecutor` (`GemmExecutor`, `bfp16ebs8` encoder/decoder, rayon-parallel `pack_x`/`pack_w`, 16-entry / 512 MiB LRU packed-`W` XRT BO cache, cached AIE2P transaction sequences from `gen_bfp16_gemm_seq`, zero-hard-link `dlopen` of `libdubu_xrt_bridge.so` over XRT 2.21+ `xrt::hw_context` and `aiebu`, wired into `probe.rs` and `registry.rs` when both `audio_gemm.xclbin` and `libdubu_xrt_bridge.so` are staged). On `gpu02` (`[0000:c7:00.1] NPU Strix Halo`, `8×4` AIE2P, `FW 1.1.2.65`, `max_clk = 1800 MHz`, `max_tops = 58`, `XRT 2.21.75`) using MIT-licensed `ROCm/FastFlowLM` `audio_gemm.xclbin` (`bfp16_gemm`):
     - `dubu doctor` reports `Status ready | AMD XDNA 2 NPU (8x4 AIE1.1, FW 1.1.2.65, 1800 MHz) | Est. peak TOPS 58.0`.
     - `AmdXrtGemmExecutor` passed `7/7` parity + cached-`W` reuse shapes across `hybrid`, `single-panel`, `stream` (`K > 3072`), `nb > 1`, and non-aligned `M=22`/`K=5376`/`N=5376` (`max_err_vs_f64 = 0.018–0.051`, cache-hit `max_diff_neg_half = 0.0008–0.0029`), `dmabuf_fd = OK`, pre-packed `[256×1024×1024] = 152.1 µs` (`3.53 TFLOPS`), `[1024×1024×4096] = 558.1 µs` (`15.39 TFLOPS`), and `[4096×1024×4096] = 1747.7 µs` (`19.66 TFLOPS`), plus same-process concurrent `HIP (gfx1151) || XDNA 2` (`1.48×` in N2 release / `1.15×` in debug).
     - `dubu bench hardware npu --save-calibration` passed `[64,1024]x[1024,1024] max_abs_err = 0.00838 (PASS)` and saved `npu-calibration.json` (`gpu=9588.1 GFLOP/s`, `npu=333.6 GFLOP/s` in unoptimized debug host packing, `recommended_prefill_min_batch=128`).
     - Live `gemma-4-31B-it-Q8_0.gguf` (`--recipe universal --prompt-len 64 -s npu.mode=prefill -s npu.parallel_split=true -s npu.prefill_min_batch=32`) executed `gemm_ops=23`, `concurrent=6`, `fallbacks=0` on XDNA 2. Under default `npu.mode=hybrid`, calibrated gating keeps Strix Halo prefill on HIP when host packing is unoptimized.
     - **Gemma 4 `model.dubu` parity (`gemma-4-31b-20gb/model.dubu`, `batch=22`, forced `npu.mode=prefill`):** Two root causes were resolved: (1) `gemma4/forward/core.rs` previously passed `x_is_pre_fwht = layer.wo.expects_fwht_input()` unconditionally to `npu_bridge::try_linear_npu`, inverting FWHT on unrotated `attn_out` when `is_q4h == false` (fixed to `is_q4h && batched_decode.is_none()`, fixing all NPU vendors); (2) per-call `npu` vs `sim_bfp16` diagnostics matched within `0.06%–0.34%` across all `31` calls (incl. `nb=21`, `kc=168`, `k_pad=5632`), isolating residual `2.2%–4.9%` layer error to `bfp16ebs8` 8-element shared-exponent clipping on Gemma 4 outlier activations (`max_x=99–1714`, up to `35.8%` of lanes clipped). `check_bfp16_activation_range` in `amd_xdna.rs` rejects non-finite inputs and inputs where `>2%` of nonzero lanes clip below `block_max / 128` (`DUBU_XDNA_DISABLE_OUTLIER_GUARD=1` opts out for ablation), falling back cleanly to GPU. Re-verified live on `gpu02`: `16/16` greedy token parity vs `npu.mode=off`, `bench run --prompt-len 22` `gemm_ops=6`, `concurrent=2`, `fallbacks=5`, `TTFT 1533.7 ms` (`14.34 tok/s`, vs `29188.2 ms` unguarded).
     - Note: XRT's `64 MB` device ring `mmap` requires elevated `memlock` (`ulimit -l unlimited`).
   - **Apple Silicon (`AppleCoreMl`, Apple M4 ANE):** In-process `AppleAneCoreMlExecutor` builds deterministic pure-Rust CoreML MLProgram (MILSpec v7 / CoreML6) single and dual FP16 MatMul graphs compiled to `.mlmodelc` plans cached under `ArtifactCache/coreml/`, paired with a macOS-only Objective-C FFI bridge over CoreML, CoreVideo, and 64 B-aligned `IOSurface` buffers (`MLPredictionOptions.outputBackings`, ARM64 NEON f32/f16 conversion, balanced tiling above `16384`, bounded `<= 16` plans / `512 MiB`). On `mac01` (Apple M4), `MLComputePlan` confirms `<MLNeuralEngineComputeDevice>`, `33/33` tests passed, `Metal || ANE` hit **`3.812 TFLOPS` (`1.79×–2.36×` vs GPU)**, and LLM greedy decode matched **`32/32` bit-exact**.
   - **Intel Core Ultra (`IntelOpenVino`, Intel NPU 5000):** Dynamic `WinDll`/`dlopen` `IntelOpenVinoNpuExecutor` loads `openvino_c` at runtime (zero hard SDK link; never claims NPU on CPU-only OpenVINO) with pure-Rust `onnx_proto` FP16 single and dual MatMul graphs (`PERFORMANCE_HINT=LATENCY`, `NPU_TURBO=YES`, `ArtifactCache` export/re-import, static `M` bucketing `32/64/128/256`, `K`/`N` tiling `4096`/`5376`). On `win02` (Intel Core Ultra 7 356H, WHQL `32.0.100.5540`, OpenVINO `2026.5.1`), `3/3` live tests passed, `GPU || NPU` reached **`1.232 TFLOPS` (`1.32×` vs GPU)**, and LLM greedy decode matched **`24/24` bit-exact** (`gemm_ops=70`, `fallbacks=0`).
   - **Calibration:** `dubu bench hardware npu --save-calibration` validates FP16 parity (`max_abs_err`), benchmarks isolated vs. concurrent `GPU || NPU` GEMMs, and persists hardware-fingerprinted calibration (`npu-calibration.json`) measured at `m = 128`.
5. **GPU-First Non-Blocking UX.** `NpuSession::init_for_device` selects the highest-TOPS or `--npu-vendor`-preferred backend via `ProviderRegistry` with zero mandatory SDK dependencies. On cache miss, `BackgroundCompiler` writes `.dubu::npu` artifacts inside a size-bounded LRU cache (`--npu-max-cache-mb`) while the GPU serves requests immediately (`--npu-wait-compile` blocks for deterministic benchmarking). Concurrency limits (`--npu-max-jobs`) and a fallback circuit breaker (`--npu-max-fallbacks`) keep inference smooth under contention.

## CLI Usage

```sh
# Inspect detected GPU, NPU runtime dependencies, and hardware defaults
dubu doctor
dubu --json config show

# Benchmark FP16 parity, GPU vs NPU vs GPU||NPU throughput, and save calibration
dubu bench hardware npu --save-calibration

# Run with automatic NPU offload (default: npu.mode=auto)
dubu -s npu.mode=auto run -m model.gguf -p "Hello"

# Run with concurrent split + external NPU draft server + bounded pinned FP16 weight RAM
dubu -s npu.mode=hybrid -s npu.parallel_split=true -s npu.draft_url=http://127.0.0.1:52625 -s npu.async_draft=true -s npu.max_ram_mb=2048 run -m target.gguf -p "Explain UMA"
```

All NPU allocations are accounted for inside [`MemoryBudget`](../../crates/dubu/src/core/memory/mod.rs) via `admit_with_npu` so combined GPU and NPU memory never exceeds physical RAM headroom. See [Stack Configuration](configuration.md) for the full layered config reference.
