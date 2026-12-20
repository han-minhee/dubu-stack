# MiniMax-M3.1-Flash Serving & Optimization on Dual Strix Halo (`usb4-rdma`)

> **Target Cluster:** Dual AMD Strix Halo (`AMD Radeon 8060S Graphics`, `hip-kernel_gfx1151`, 256 GB/s LPDDR5x UMA per host / 512 GB/s aggregate, 32 MiB MALL, Wave32)  
> **Binary / Artifact:** `rank0-of-2.dubu` / `rank1-of-2.dubu` (`m31-1m-hq`, 1.73 bpw est., 60 layers, TP=2)

## 1. Architecture & Memory Layout

- **Model Topology**: `MiniMaxM3`, 60 transformer layers (`vocab = 200064`), hybrid sparse attention (`MSA` indexer) + MoE with dense shared experts.
- **TP=2 Rank-0 Resident Footprint**:
  - `GPU resident`: `91447.62 MiB` (~89.30 GiB)
  - `KV cache` (`KvDType::Q4`, `ctx = 8192`): `159.38 MiB`
  - `Scratch`: `1364.66 MiB` (`119.18 MiB` during compact `eval`)
  - `UMA`: `90.79 / 114.93 GiB` (supports `1M` context serving on the `114.93 GiB` allocatable dual-node UMA envelope)

## 2. Implemented Optimizations

1. **Pre-sharded `.dubu` TP=2 Distribution + BF16 RDMA Exchange** ([`minimax_m3`](../../crates/dubu-models/src/arch/minimax_m3/mod.rs), [`uma_quant_kernels`](../../crates/dubu-kernels/src/uma_quant_kernels/mod.rs)):
   - `exchange_mm_comm_peer_bf16` packs F32 partials on GPU via `pack_f32_to_bf16_u32`, exchanges over `Usb4Comm` in-place receive buffers (`exchange_peer_bytes_in_place_recv`), and accumulates directly on GPU via `add_f32_with_bf16_u32` (halving wire traffic vs F32).
2. **`q4` Polar/Hadamard 4-bit KV Cache** ([`dubu-kv`](../../crates/dubu-kv/src/lib.rs)):
   - Compresses `ctx=8192` KV down to `159.38 MiB` per rank while keeping full 1M context feasible alongside `91.45 GiB` GPU weights.
3. **`usb4-rdma` Collective Synchronization** ([`usb4.rs`](../../crates/dubu-dist/src/usb4.rs), [`dubu-engine`](../../crates/dubu-engine/src/lib.rs)):
   - `Engine::load_with_comm_scoped` executes a post-load `comm.barrier()`, avoiding first-kernel shader compile skew against the `usb4-rdmad` IPC operation timeout (`600s` collective wait in `usb4.rs`).
4. **Speculative Decoding Options** (`--speculative-ngram`, `--speculative-self-draft`):
   - Compare each option independently and together under the same prompt and generation budget.

[Linear measurements](https://linear.app/minhee-dev/document/2026-12-21-minimax-and-four-model-strix-halo-serving-e8c78a962d18) cover throughput, operator timings, quality and the Q3–Q4 context comparison.
