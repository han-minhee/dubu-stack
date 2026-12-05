# uma-engine

A pure-Rust, Unified Memory Architecture (UMA)-first LLM inference engine powered by **CubeCL 0.11.4**.

Designed from the ground up to outperform `llama.cpp` on shared-memory SoCs by eliminating discrete-VRAM assumptions (`Host <-> Device` staging copies, unaligned 144-byte `Q4_K` super-block structs, and fragmented norm/RoPE/KV-write dispatches) in favor of **UMA-aligned SoA weight repacking**, **zero-allocation execution scratch**, **fused LayerNorm/RoPE/KV-quantization kernels**, and **hardware-calibrated dispatch profiles**.

## Target Platforms

| Target Family | OS / Backend | Plane / Subgroup | Key Hardware Features |
| --- | --- | --- | --- |
| **AMD Strix Halo / Gorgon Halo** (`gfx1151`, Radeon 8060S) | Linux (`hip`, `hip-rocwmma`, `vulkan`) | 64-wide wave | 256-bit LPDDR5x-8000 (256 GB/s), 32 MiB MALL, K-split=2, 128B KV row pad |
| **Apple M4** (MacBook Air / Pro / Max) | macOS (`metal`, `metal-native`) | 32-wide simdgroup | Dynamic Caching, 120–546 GB/s unified memory |
| **Qualcomm Snapdragon X / X2** (Adreno X1-85 / X2-90) | Windows ARM64 (`wgpu` / DX12 / Vulkan) | 64-wide subgroup | Shared LPDDR5x UMA, 32 KiB shared memory |

## Workspace Crates

- [`uma-core`](crates/uma-core/src/lib.rs): `DType`, hardware `DeviceProfile` detection, `UmaMemoryBudget` (10% OS reserve admission), exact GGML quantizers/dequantizers, and **UMA-aligned SoA repacker + `.uma-cache`**.
- [`uma-gguf`](crates/uma-gguf/src/lib.rs): Zero-copy `memmap2` GGUF v2/v3 parser (single & multi-shard) + deterministic GGUF writer.
- [`uma-kernels`](crates/uma-kernels/src/lib.rs): Pure-Rust `#[cube]` kernels for CubeCL 0.11.4 (`gemv_*` including Row-Pair `Q4_K` SoA GEMV, tiled prefill `gemm_*`, `fused_add_rms_norm`, `fused_swiglu`/`fused_geglu`/`fused_swiglu_oai`/`fused_situ`, `fused_rope_kv_write_ex`, plane-reduced `flash_attention_ex`/`sparse_flash_attention`/`relpos_flash_attention`/`csa2_flash_attention`, `deltanet`, `shortconv`, `hyperconn`, and `indexer`).
- [`uma-kv`](crates/uma-kv/src/lib.rs): Heterogeneous paged & row-padded UMA KV cache (`F16` and `Q8_0` up to `head_dim=512`), zero-duplicate shared/tied/recurrent layer storage, hash-indexed prefix reuse, and checkpoint/rollback for speculative decoding.
- [`uma-tokenizer`](crates/uma-tokenizer/src/lib.rs): Pure-Rust GPT-2/Llama-3/Qwen2/Qwen3 byte-level BPE + SentencePiece tokenizer loaded from GGUF metadata, with ChatML & Llama-3 chat templates.
- [`uma-models`](crates/uma-models/src/lib.rs): Llama, Qwen 2.5/3/MoE, and 5 frontier model families (**Qwen 4** [`qwen4exp`/`qwen4`], **Gemma 4 / Gemini 4** [`gemma4`/`gemini4`], **DeepSeek V4.1 Flash** [`deepseek41`], **Inkling 2 / Loop** [`inkling2`/`inkling2_loop`], and **MiniMax M3.1 Flash** [`minimax-m3`]) with zero-alloc `ExecutionScratch`, zero mid-layer GPU-CPU drains, and exact CPU reference parity suites.
- [`uma-engine`](crates/uma-engine/src/lib.rs): High-level inference engine with streaming token events, n-gram speculative drafting, embeddings, and live memory-bandwidth telemetry.
- [`uma-server`](crates/uma-server/src/lib.rs): Drop-in `uma-llm` appliance + OpenAI HTTP server (`/health`, `/models`, `/models/load`, `/models/unload`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/completion`).
- [`uma-bench`](crates/uma-bench/src/lib.rs): 4-tier performance, quantization fidelity (`.uma-logits` KLD/JSD/Flip-Rate/greedy agreement), RULER + behavioral canary, external harness ingestion, Pareto frontier, and promotion-gate pipeline.
- [`uma-cli`](crates/uma-cli/src/main.rs): `uma` CLI (`info`, `run`, `bench`, `eval`, `repack`, `quantize`, `serve`).

## Quick Start

```sh
# Inspect detected UMA device and hardware profile
cargo run --release -p uma-cli -- info

# Run isolated UMA roofline microbenchmarks (Direct Q4_K vs UMA-SoA Q4_K, FlashAttention, Prefill GEMM)
cargo run --release -p uma-cli -- bench --synthetic

# Ahead-of-time repack a GGUF into a zero-copy .uma-cache
cargo run --release -p uma-cli -- repack -m /path/to/model-Q4_K_M.gguf

# Generate text or start the OpenAI + uma-llm compatible server
cargo run --release -p uma-cli -- run -m /path/to/model-Q4_K_M.gguf -p "Explain UMA."
cargo run --release -p uma-cli -- serve -m /path/to/model-Q4_K_M.gguf --port 8080
```

See [Architecture](docs/architecture.md), [UMA Targets](docs/uma-targets.md), and [Benchmark Pipeline](docs/benchmark-pipeline.md) for design details, evaluation gates, and platform build flags.
