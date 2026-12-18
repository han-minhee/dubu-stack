# MiniMax-M3.1-Flash Serving & Optimization on Dual Strix Halo (`usb4-rdma`)

> **Target Cluster:** Dual AMD Strix Halo (`AMD Radeon 8060S Graphics`, `hip-kernel_gfx1151`, 256 GB/s LPDDR5x UMA per host / 512 GB/s aggregate, 32 MiB MALL, Wave32)  
> **Binary / Artifact:** `rank0.dubu-shard` / `rank1.dubu-shard` (`m31-1m-hq`, 1.73 bpw est., 60 layers, TP=2)

## 1. Architecture & Memory Layout

- **Model Topology**: `MiniMaxM3`, 60 transformer layers (`vocab = 200064`), hybrid sparse attention (`MSA` indexer) + MoE with dense shared experts.
- **TP=2 Rank-0 Resident Footprint**:
  - `GPU resident`: `91447.62 MiB` (~89.30 GiB)
  - `KV cache` (`KvDType::Q4H`, `ctx = 8192`): `159.38 MiB`
  - `Scratch`: `1364.66 MiB` (`119.18 MiB` during compact `eval`)
  - `UMA`: `90.79 / 114.93 GiB` (supports `1M` context serving on the `114.93 GiB` allocatable dual-node UMA envelope)

## 2. Implemented Optimizations

1. **Pre-sharded `.dubu-shard` TP=2 Distribution + BF16 RDMA Exchange** ([`minimax_m3.rs`](../../crates/dubu-models/src/arch/minimax_m3.rs), [`uma_quant_kernels.rs`](../../crates/dubu-kernels/src/uma_quant_kernels.rs)):
   - `exchange_mm_comm_peer_bf16` packs F32 partials on GPU via `pack_f32_to_bf16_u32`, exchanges over `Usb4Comm` in-place receive buffers (`exchange_peer_bytes_in_place_recv`), and accumulates directly on GPU via `add_f32_with_bf16_u32` (halving wire traffic vs F32).
2. **`KV_Q4_H` Polar/Hadamard 4-bit KV Cache** ([`dubu-kv`](../../crates/dubu-kv/src/lib.rs)):
   - Compresses `ctx=8192` KV down to `159.38 MiB` per rank while keeping full 1M context feasible alongside `91.45 GiB` GPU weights.
3. **`usb4-rdma` Collective Synchronization** ([`usb4.rs`](../../crates/dubu-dist/src/usb4.rs), [`dubu-engine`](../../crates/dubu-engine/src/lib.rs)):
   - `Engine::load_with_comm_scoped` executes a post-load `comm.barrier()`, avoiding first-kernel shader compile skew against the `usb4-rdmad` IPC operation timeout (`600s` collective wait in `usb4.rs`).
4. **Speculative Decoding Options** (`--speculative-ngram`, `--speculative-self-draft`):
   - Benchmarked independently and combined (`both_spec`) at `pp2048` / `tg64`.

## 3. Verbatim End-to-End Benchmarks (2× Strix Halo, `TP=2`, `KV=Q4H`)

| Run Mode / Artifact | Transport | `pp2048` (tok/s) | TTFT (ms) | `tg64` (tok/s) | Eff. BW | AllReduce Time / Calls | Speculative Accept |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `m31_1m_hq_tcp_base.txt` | `tcp` | 84.01 | 24377.8 | 8.66 | 66.60 GB/s (13.0%) | 8117.3 ms (7929 AR) | — |
| `m31_1m_hq_profile_base.txt` | `usb4` | 155.85 | 13140.5 | 9.84 | 75.66 GB/s (14.8%) | 2564.3 ms (2073 AR) | — |
| `m31_1m_hq_profile_opt1.txt` | `usb4` | 153.56 | 13336.7 | 10.55 | 81.10 GB/s (15.8%) | 2528.6 ms (7929 AR) | — |
| `m31_1m_hq_ngram.txt` (`ngram`) | `usb4` | 151.92 | 13480.5 | **12.23** | 94.05 GB/s (18.4%) | 2557.0 ms (4025 AR) | 32/40 (80.0%) |
| `m31_1m_hq_self_draft.txt` (`self_draft`) | `usb4` | 153.56 | 13336.6 | 5.54 | 42.59 GB/s (8.3%) | 2860.4 ms (11101 AR) | 45/71 (63.4%) |
| `m31_1m_hq_both_spec.txt` (`both_spec`) | `usb4` | 151.50 | 13517.9 | 9.21 | 70.81 GB/s (13.8%) | 2740.0 ms (5123 AR) | 43/59 (72.9%) |

- **`usb4` vs `tcp` (`opt1` vs `tcp_base`)**: **3.21× lower collective communication time** (`2528.6 ms` vs `8117.3 ms`), **+82.8% prefill throughput** (`153.56` vs `84.01 tok/s`), and **+21.8% decode throughput** (`10.55` vs `8.66 tok/s`).
- **N-gram speculation (`12.23 tok/s`)** boosts greedy decode by **+15.9%** over `opt1` (`10.55 tok/s`) and **+41.2%** over `tcp` (`8.66 tok/s`) by cutting launches from `86250` to `47345` and AR calls from `7929` to `4025`, whereas unconstrained `self_draft` adds MoE routing diversity that lowers decode (`5.54 tok/s`).

## 4. Synced Operator Profile (`m31_1m_hq_profile_opt1.txt`)

| Operator | Decode 1 tok (ms / %) | Prefill 64 tok (ms / %) | Prefill 512 tok (ms / %) |
| --- | ---: | ---: | ---: |
| `Embed / PP recv` | 3.05 (3.2%) | 0.97 (0.1%) | 6.74 (0.2%) |
| `Attn norm + QKV` | 14.23 (14.9%) | 50.23 (6.3%) | 285.56 (8.6%) |
| `RoPE + KV_Q4_H` | 2.87 (3.0%) | 5.04 (0.6%) | 26.28 (0.8%) |
| `MSA Indexer` | 2.99 (3.1%) | 9.84 (1.2%) | 16.35 (0.5%) |
| `FlashAttention` | 1.87 (2.0%) | 7.09 (0.9%) | 106.76 (3.2%) |
| `O proj` | 9.93 (10.4%) | 38.45 (4.9%) | 219.54 (6.6%) |
| `RDMA AllRed Attn` | 4.60 (4.8%) | 41.71 (5.3%) | 332.46 (10.0%) |
| `FFN norm + FWHT` | 5.81 (6.1%) | 8.57 (1.1%) | 71.83 (2.2%) |
| `Dense / Shared` | 14.75 (15.4%) | 46.65 (5.9%) | 247.37 (7.4%) |
| `MoE router+topK` | 3.85 (4.0%) | 13.47 (1.7%) | 48.79 (1.5%) |
| `MoE experts` | 24.11 (25.2%) | 521.24 (65.8%) | 1621.34 (48.7%) |
| `RDMA AllRed FFN` | 4.77 (5.0%) | 45.96 (5.8%) | 339.23 (10.2%) |
| `LM head [V=200064]` | 2.90 (3.0%) | 2.97 (0.4%) | 3.87 (0.1%) |
| **Synced total** | **95.80 ms** (1077 launches, 2.84 MiB comm) | **792.30 ms** (1671 launches, 181.50 MiB comm) | **3326.41 ms** (1665 launches, 1452.00 MiB comm) |

## 5. Quality Evaluation (`m31_1m_hq_eval.md`, `ctx=8192`, `KV=Q4H`)

- **Quantization Fidelity (`3590` scored tokens vs `minimax_stock_maxctx_dubu`)**:
  - `Overall PPL`: `53.1036 ± 38.7974` (`Entropy`: `2.025 nats`)
  - `KLD mean`: `2.262909` (`P95`: `9.92060`, `P99`: `15.54653`), `JSD`: `0.192208`, `TVD`: `0.38530`
  - `Top-1 Flip Rate`: `45.21%`, `Top-5 Recall`: `45.99%`
- **Tier 3 Behavioral Canaries (`62.5%`, `20/32`, `9.38%` degeneracy)**:
  - `ruler`: `12/12` (**100.0%** across `512` and `2048` context depths `10%..90%`)
  - `reasoning_code`: `5/6` (`83.3%`)
  - `tool_call`: `2/4` (`50.0%`)
  - `json_schema`: `1/4` (`25.0%`)
  - `ifeval`: `0/6` (`0.0%`)

## 6. Q3–Q4 Quantization Bake-Off & 512K Serving

Evaluated across a 2-node Strix Halo cluster (`114.93 GiB` head / `112.69 GiB` worker allocatable UMA) using `dubu eval run` (`ctx=8192`, `ctx-sweep 512,2048`, `decode-tokens 64`, `repeats 2`, `ruler-lengths 512,2048`) plus empirical max-context admission checks:

| Candidate / Recipe | Runtime | Weights / Node | Max Verified Ctx | `pp512` / `tg64@512` | `pp2048` / `tg64@2048` | Overall / `code` / `reasoning` PPL | Tier 3 Raw / Degen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `m31-maxqual-256k` (`heretic/cand-b`) | `dubu` (`usb4`) | `99.75 GiB` (`102139.62 MiB`) | **`512K`** (`524288`; `114 GiB` node 1, `113 GiB` node 2) | — / `10.89` *(512K smoke)* | — | **`53.64`** / **`21.67`** / **`27.32`** | — |
| `m31-maxqual-tight` (`heretic/cand-b`) | `dubu` (`usb4`) | `104.18 GiB` (`106675.62 MiB`) | **`256K`** (`262144`; `110.49 GiB` UMA) | `84.5` / `11.60` | `80.8` / `5.20` (`96.2ms` P50) | `55.07` / `21.91` / `29.98` | `19/32 (59.4%)` / `9.38%` |
| `m31-uprog24-all` (`heretic/cand-b`) | `dubu` (`usb4`) | `107.34 GiB` (`109915.62 MiB`) | `128K` (`131072`; `111.16 GiB` UMA) | `83.4` / `10.70` | `78.6` / `8.30` | `62.93` / `25.66` / `32.23` | `20/32 (62.5%)` / `6.25%` |
| `exl3-3.06` (`stock`) | `strix-minimax-serve` (`tcp`) | `89.2 GiB` dev @ 8K | **`256K`** (`107.5 GiB` dev) | `~158.3` / **`19.49`** | `~162.7` / **`23.19`** | — | `18/32 (56.2%)` / **`0.00%`** |
| `llama-ad-iq3_s` (`stock`) | `llama.cpp` RPC | `194.59 GiB` total | `64K` (`65536`; `128K` OOM) | `119.5` / `8.06` | `107.6` / `7.34` | — | `20/32 (62.5%)` / `34.38%` |
| `exl3-3.55` (`Mia-AiLab EAQ-v1`) | `strix-minimax-serve` (`tcp`) | `101.1 GiB` dev | **FAILED @ 8K** | — | — | — | Crashed (`gate_up4_kernel` layer-17 mixed 3/4-bit GPU page fault; `STRIX_MM_MOE=off` OOMs at `>110.8 GiB`) |

- **`m31-maxqual` (`m31-maxqual-256k`) @ `512K` (`dubu serve --ctx 524288 --kv-dtype q4_h`)**: Best quality choice within node 2's `112.69 GiB` allocatable UMA (`512K` KV+IK `9.96 GiB/node` + scratch `~1.33 GiB`), delivering `21.67` `code` PPL and `53.64` Overall PPL (`10.89 tok/s` greedy decode over `usb4-rdma`). Alongside `m31-1m-hq` (for `1M` context), these are the retained dual-Halo MiniMax recipes.
