# Quad-model Strix Halo serving

> **Cluster:** Dual AMD Strix Halo (`AMD Radeon 8060S Graphics`, `hip-kernel_gfx1151`, `256.0 GB/s` single / `512.0 GB/s` dual aggregate LPDDR5x UMA, `32 MiB` MALL, Wave32) over `usb4-rdma` (`--bootstrap 192.0.2.20:18640`).

[Linear serving results](https://linear.app/minhee-dev/document/2026-12-21-minimax-and-four-model-strix-halo-serving-e8c78a962d18) cover quality, context, HY4 operator timings and throughput by topology.

See [MiniMax-M3.1-Flash Optimization](minimax-m31-flash-optimization.md) for dedicated M3.1 profiling and [Quantization Research](quantization-research.md) for kernel-level format studies.

## Core optimization stack and code map


- **Wide MLA & Non-Aliasing KV Kernels** ([`rope`](../../crates/dubu-kernels/src/rope/mod.rs), [`hy4_flash`](../../crates/dubu-models/src/arch/hy4_flash/mod.rs)):
  - Raised `MAX_HD` in `rope.rs` to `1024` for `abs_dim = 576` (`kv_lora=512 + rope=64`) and added `kv_write_tied_only` for tied `K == V` MLA layers.
  - Added `Q8_1` activation reuse across `wq_a` / `wkv_a_mqa` / `wqkv_gate` and `shexp_gate` / `shexp_up`, multi-row `batched_head_gemv`, and grouped `GgmlRaw` clamped MoE dispatch (`batch >= 8`).
- **GQA-4 Split-KV & FlashMLA Prefill** ([`attention`](../../crates/dubu-kernels/src/attention/mod.rs)):
  - Amortizes shared K/V reads across query head groups during decode and uses Wave32 WMMA FlashAttention during prefill.
- **Direct I/O SSD Offload for 59 GiB PLE** ([`offload_table.rs`](../../crates/dubu-models/src/arch/offload_table.rs)):
  - Keeps HY4-Flash's `59.01 GiB` `F8_E4M3` `per_layer_token_embd.weight` behind `Direct I/O` reads with a `278 MiB` DRAM cache (`1.88 ms / 1.7%` of decode step time), leaving headroom for `33.02 GiB` `Q8` KV at `1M` context (`82.27 / 114.93 GiB`).
- **`usb4-rdma` Collective Path & Worker Dispatch** ([`usb4.rs`](../../crates/dubu-dist/src/usb4.rs), [`dubu-engine`](../../crates/dubu-engine/src/lib.rs), [`dubu-cli`](../../crates/dubu-cli/src/main.rs)):
  - `Usb4Comm` + GPU BF16 packing reduces `AllReduce` time **3.21× on M3.1 (`8117.3 -> 2528.6 ms`)** and **3.23× on HY4 (`1199.4 -> 371.4 ms`)** vs TCP (`8.39 -> 9.89 tok/s`).
  - Post-load `comm.barrier()`, `600s` `usb4` collective timeouts, `Engine::ensure_coordinator_rank()`, and CLI `run_if_worker_rank()` guarantee lockstep `WorkerCommand` execution across `run`, `bench`, `eval`, and `serve`.

## Kernel and collective architecture


- **`BK=64` WMMA & Grouped MoE Kernels** ([`gemm`](../../crates/dubu-kernels/src/gemm/mod.rs), [`moe`](../../crates/dubu-kernels/src/moe/mod.rs)): Added `gemm_q4k_wmma_64x128_bk64_w32_kernel`, `gemm_q6k_wmma_64x128_bk64_w32_kernel`, `moe_grouped_gate_up_swiglu_wmma_bk64_f16_w32_kernel`, and `moe_grouped_down_wmma_bk64_f16_w32_kernel`.
- **Fused BF16 AllReduce + RMSNorm & Zero-Alloc Exchange** ([`norm`](../../crates/dubu-kernels/src/norm/mod.rs), [`gemma4`](../../crates/dubu-models/src/arch/gemma4/mod.rs), [`hy4_flash`](../../crates/dubu-models/src/arch/hy4_flash/mod.rs), [`minimax_m3`](../../crates/dubu-models/src/arch/minimax_m3/mod.rs)): Added `fused_add_comm_bf16_rms_norm_inplace` and `fused_post_add_comm_bf16_scale_pre_rms_norm[_q8_1]` paired with reusable `dev.read_bytes_into` staging buffers.
- **Bootstrap Barrier Timeout** ([`bootstrap.rs`](../../crates/dubu-dist/src/bootstrap.rs)): `BootstrapCtrl::barrier()` uses `bootstrap_connect_timeout()` (`DUBU_BOOTSTRAP_TIMEOUT_SECS`) so asymmetric shard loads do not hit the fixed 60s timeout.
