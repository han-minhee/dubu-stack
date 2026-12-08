# Quad-Model Strix Halo Serving & Benchmark Reference

> **Cluster:** Dual AMD Strix Halo (`gpu01` + `gpu02`, `AMD Radeon 8060S Graphics`, `hip-kernel_gfx1151`, `256.0 GB/s` single / `512.0 GB/s` dual aggregate LPDDR5x UMA, `32 MiB` MALL, Wave32) over `usb4-rdma` (`--bootstrap 192.168.1.20:18640`).

## 1. Quality & Context First Summary

| Model | Artifact & Format | Topology | Context | `pp512` / `pp2048` | Decode (`tg64`/`tg32`) | Eval (`dubu eval`) |
| --- | --- | --- | --- | ---: | ---: | --- |
| **MiniMax-M3.1-Flash** | `rank0.dubu-shard` (`1.73 bpw`, `Q4H` KV) | TP=2 `usb4` (`91.45 GiB`/rank, `90.79/114.93 GiB`) | `1M` serve (`8192` eval) | 151.92 (`pp2048`) | 10.55 / **12.23** (`ngram 80%`) | `PPL 53.1036`, `RULER 100.0% (12/12)` |
| **Gemma-4-31B-it** | `gemma-4-31B-it-Q8_0.gguf` (`Q8_0` KV) | Single `gpu02` vs `llama-server` | `4096` | 165.88 vs 167.56 | **6.53** (`10.21` `ngram`, `15.21` `B=8`) vs 6.43 | Full `Q8_0` |
| **Gemma-4-31B-it** | `gemma-4-31B-it-Q8_0.gguf` (`Q8_0` KV) | TP=2 `usb4` (`17.08 GiB`/rank) | **`262144`** (`99.56/114.93 GiB`) | **218.80** (`pp512`) / 215.88 (`pp2048`) | 9.41 / **11.06** (`ngram 100%`) / 8.95 (`256k`) | Full `Q8_0` |
| **Qwen4-35B-A3B** | `Qwen4-35B-A3B-Q8_0` (`>= Q8_0`, `Q8_0` KV) | Single `gpu01` (`36.48 GiB` GPU + `20.75 GiB` PLE) | **`262144`** (`62.85/114.93 GiB`) | **588.64** (`pp512`) / **645.09** (`pp2048`) | **34.26** (`124.80 GB/s`) / 30.92 (`MTP K=2`) / 31.72 (`256k`) | `PPL 4.2716`, `KLD 0.0338`, `Top-1 Flip 3.92%` |
| **HY4-Flash** (`512x71B`) | `Hy4-flash-Q4_K_M_MTP_Q8_0` (`Q8_0` KV, `59.01 GiB` SSD PLE) | TP=2 `usb4` (`50.01 GiB`/rank + `278 MiB` PLE DRAM cache) | **`1048576` (1M)** (`82.27/114.93 GiB`) | 83.98 (`32k`) / **82.69 (`1M`)** / 80.31 (`pp2048`) | 9.89 / 9.97 (`1M`) / **12.18 (`MTP K=2`)** (`634.24 GB/s` = **123.9% peak**) | `PPL 12.8118`, `0.00%` degen |

See [MiniMax-M3.1-Flash Optimization](minimax-m31-flash-optimization.md) for dedicated M3.1 profiling and [Quantization Research](quantization-research.md) for kernel-level format studies.

## 2. Core Optimization Stack & Code Map

- **Wide MLA & Non-Aliasing KV Kernels** ([`rope.rs`](../../crates/dubu-kernels/src/rope.rs), [`hy4_flash.rs`](../../crates/dubu-models/src/arch/hy4_flash.rs)):
  - Raised `MAX_HD` in `rope.rs` to `1024` for `abs_dim = 576` (`kv_lora=512 + rope=64`) and added `kv_write_tied_only` for tied `K == V` MLA layers.
  - Added `Q8_1` activation reuse across `wq_a` / `wkv_a_mqa` / `wqkv_gate` and `shexp_gate` / `shexp_up`, multi-row `batched_head_gemv`, and grouped `GgmlRaw` clamped MoE dispatch (`batch >= 8`).
- **GQA-4 Split-KV & FlashMLA Prefill** ([`attention.rs`](../../crates/dubu-kernels/src/attention.rs)):
  - Amortizes shared K/V reads across query head groups during decode and uses Wave32 WMMA FlashAttention during prefill.
- **Direct I/O SSD Offload for 59 GiB PLE** ([`offload_table.rs`](../../crates/dubu-models/src/arch/offload_table.rs)):
  - Keeps HY4-Flash's `59.01 GiB` `F8_E4M3` `per_layer_token_embd.weight` behind `Direct I/O` reads with a `278 MiB` DRAM cache (`1.88 ms / 1.7%` of decode step time), leaving headroom for `33.02 GiB` `Q8_0` KV at `1M` context (`82.27 / 114.93 GiB`).
- **`usb4-rdma` Collective Path & Worker Dispatch** ([`usb4.rs`](../../crates/dubu-dist/src/usb4.rs), [`dubu-engine`](../../crates/dubu-engine/src/lib.rs), [`dubu-cli`](../../crates/dubu-cli/src/main.rs)):
  - `Usb4Comm` + GPU BF16 packing reduces `AllReduce` time **3.21× on M3.1 (`8117.3 -> 2528.6 ms`)** and **3.23× on HY4 (`1199.4 -> 371.4 ms`)** vs TCP (`8.39 -> 9.89 tok/s`).
  - Post-load `comm.barrier()`, `600s` `usb4` collective timeouts, `Engine::ensure_coordinator_rank()`, and CLI `run_if_worker_rank()` guarantee lockstep `WorkerCommand` execution across `run`, `bench`, `eval`, and `serve`.

## 3. HY4-Flash Operator & Speculative Breakdown (`usb4`, `ctx=32768` vs `1M`)

| Benchmark | Context | `pp` (tok/s) | `tg` (tok/s) | Eff. BW | AllReduce Time | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `run1` (`"The capital of France is"`) | 32768 | 2.96 | 10.42 | 542.51 GB/s (106.0%) | 281.94 ms (4128 AR) | Outputs coherent `" ___. Paris is the capital city of France..."` |
| `c32k` (`pp512`, `tg64`, `--profile`) | 32768 | 83.98 | 9.89 | 515.02 GB/s (100.6%) | 371.4 ms (5504 AR) | Synced 1-tok decode: `113.16 ms` (`MoE 31.94 ms`, `AllReduce 24.14 ms`, `MLA O/gate/V_b 22.91 ms`) |
| `pp2048` | 32768 | 80.31 | 8.98 | 467.37 GB/s (91.3%) | 1047.9 ms (5589 AR) | Sustained 2K prefill |
| `mtp1` (`--speculative-mtp -k 1`) | 32768 | 83.18 | **11.24** | 584.98 GB/s (114.3%) | 397.1 ms (3502 AR) | Accepted `25/37` (**67.6%**) |
| `mtp2` (`--speculative-mtp -k 2`) | 32768 | 83.29 | **12.18** | **634.24 GB/s (123.9%)** | 391.0 ms (2898 AR) | Accepted `33/58` (**56.9%**) |
| `c256k` | 262144 | 83.82 | 9.98 | 519.87 GB/s (101.5%) | 273.0 ms (2752 AR) | `KV 8256.00 MiB`, `UMA 59.89/114.93 GiB` |
| `c1m` | 1048576 | 82.69 | 9.97 | 519.10 GB/s (101.4%) | 332.2 ms (2752 AR) | `KV 33024.00 MiB`, `UMA 82.27/114.93 GiB` |
| `tcp` (`pp512`, `tg64`) | 32768 | 72.00 | 8.39 | 436.92 GB/s (85.3%) | 1199.4 ms (5504 AR) | Baseline TCP over GbE/host link |
