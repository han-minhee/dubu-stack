# Hybrid EP2 + Replicated Attention Design (`T1-05`)

Status: offline design note (`wt-swarm-dist-w2`, base `dbe6d5a`). Target architectures: `Ling3` (`Ling-3.3-flash`), `DeepSeek41`, and `NemoChonk` on two-node USB4-RDMA (`gpu01+gpu02`).

## 1. Problem & Current Verified Bottleneck

Today, TP2 shards **both** attention heads and MoE expert intermediate width (`d_ff / 2`) across the two ranks:

- **Two AllReduces per layer** (`attn` + `ffn`), even though attention weights + KV cache are small compared to routed MoE experts on frontier sparse-MoE models.
- **`Ling-3.3-flash` (`rank{0,1}-of-2.dubu`, 100.3 GiB GPU resident/rank, `dbe6d5a`):** `pp128 tg64` issues **9,344 ARs** (`comm = 443.5 ms`, `47.5 us/AR` after `cand2` CQ alternation + `STANDING_IMM_RECVS=4/2`). Half of those ARs (`4,672`) are attention ARs.
- **Sub-optimal MoE expert slicing:** TP2 splits each active expert's `ffn_gate`/`ffn_up`/`ffn_down` to `d_ff / 2`, doubling dispatch metadata and halving contiguous row length per expert GEMV/WMMA tile.
- **Verified code sites (`dbe6d5a`):**
  - `crates/dubu/src/models/arch/ling3/forward.rs` (`gpu_forward_ling3_core`), `kda.rs:169`, `csa.rs:485`, `ffn.rs:171` — calls `tp_allreduce_f32_inplace` twice per layer, followed by separate `add_inplace` + `norm::rms_norm` (does not yet fuse into `try_dist_exchange_bf16_add_rms_norm_hip`). `ling3/loader.rs:229-244` loads pre-sharded packed MoE tensors (`load_shard_packed_moe`).
  - `crates/dubu/src/models/arch/deepseek41/forward.rs:1354,1519` and `loader.rs:326-328` — calls `try_dist_exchange_bf16_dsv41_mhc_post_hip` twice per layer (`attn_mhc` + `ffn_mhc`).
  - `crates/dubu/src/models/arch/nemochonk/forward.rs:498,700,785` and `loader.rs:308` — calls `try_dist_exchange_bf16_nemochonk_wide_res_write_hip` / `tp_allreduce` twice per layer.
  - `crates/dubu/src/dist/types.rs:25` — `ParallelMode` currently has `{None, TensorParallel, PipelineParallel, Auto}` (no `HybridEp`).

## 2. Why `world_size == 2` Needs Zero All-to-All Shuffle

For general `EP=N`, tokens are shuffled via All-to-All dispatch + All-to-All combine. At **`world_size == 2`** with **replicated attention**:

1. Both ranks execute the identical attention layer (KDA/CSA, MLA, or MQA-DSA) and the identical router on the identical residual state -> **0 attention ARs**.
2. Each rank stores **half the routed experts** (`[0, E/2)` on rank 0, `[E/2, E)` on rank 1) at **full `d_ff` width** (same total expert bytes as TP2!).
3. Each rank runs top-k routing identically, masks out remote experts (`local = (e >= rank * E_local) && (e < (rank + 1) * E_local)`), accumulates only its active local experts (`~k / 2` experts/token on average), and adds `shexp * (1.0 / world_size)` (or rank 0 adds full `shexp`).
4. Both ranks execute **1 single BF16 AllReduce** on `[batch, h]` (`o_out`), summing rank 0's local-expert partial output with rank 1's local-expert partial output (identical wire primitive & fused epilogue as TP2!).

Result: **-50% RDMA ARs (`2 -> 1` per layer)**, **-50% wire bytes**, **zero All-to-All**, **full `d_ff` expert width** for DRAM burst / WMMA tile efficiency.

## 3. Memory & Latency Trade-off (`gpu01+gpu02`, 114.93 GiB UMA/node)

| Architecture | Current TP2 ARs/layer | Hybrid EP2 ARs/layer | Extra Replicated Memory vs TP2 | Risk / Notes |
| --- | ---: | ---: | --- | --- |
| `Ling3` (`Ling-3.3-flash`) | 2 (`kda`/`csa` + `ffn`) | **1 (`ffn` only)** | +half of KDA/CSA + shexp + KV (check `rank0-of-2.dubu` UMA headroom: currently `103.44 / 114.93 GiB`, `11.5 GiB` free!) | Tightest UMA budget — measure exact attn + KV byte delta before replicating KV; keep `vocab_sharded` or replicated `lm_head` as fits. |
| `DeepSeek41` | 2 (`attn_mhc` + `ffn_mhc`) | **1 (`ffn_mhc` only)** | +half of MLA `wq_a`/`wq_b`/`wkv`/`wo` + indexer + KV | MLA compressed KV is small; verify `mhc` state stays bit-identical across ranks before `ffn_mhc` AR. |
| `NemoChonk` | 2 (`attn` + `ffn`) | **1 (`ffn` only)** | +half of SSM/MQA-DSA attention + KV + `hc_*` | Attention replication removes pre-attn sync barriers; `hc_ffn_write` stays fused with the single FFN AR. |

### Estimated `Ling-3.3-flash` Impact (estimate, not measured)
- Removing 4,672 attention ARs at `47.5 us/AR` saves **`~222 ms` over `pp128 tg64`** (`~3.4 ms/tok` on decode, `8.58 -> ~8.85 tok/s`, and larger % on `pp512` where attention ARs carry full `[512, h]` BF16 payloads!).
- Full `d_ff` expert rows further eliminate split-K/metadata halving on routed experts.
- **Zero-reshard interim win for `Ling3` TP2:** before re-sharding `.dubu` files, fuse `ling3/forward.rs`'s post-block `add_inplace` + `norm::rms_norm` into `try_dist_exchange_bf16_add_rms_norm_hip(mode=1)` (same pattern proven in `Standard`/`Gemma4`).

## 4. Implementation & Rollout Plan

1. **Topology & config (`dist/types.rs`, `models/dist.rs`):**
   - Add `ParallelMode::HybridEp` (parsed from `"ep"`, `"hybrid-ep"`, `"hybrid_ep"`), requiring `world_size == 2` initially and `cfg.n_experts.is_multiple_of(world_size)`.
   - Add `expert_offset: usize`, `local_experts: usize` to `DistContext`.
2. **`.dubu` shard header & offline resharder:**
   - Extend shard metadata with `shard_mode = tp | ep | pp` and `expert_range` so `load_shard_packed_moe` rejects topology mismatch unambiguously (matching existing `0/1` vs `0/2` rank/world guard).
   - Provide an offline GGUF -> EP2 `.dubu` packer (or repacker from `rank{0,1}-of-2.dubu`) placing full-`d_ff` experts `[e0..e1)` on each rank and replicating attention + router + norms.
3. **Packed MoE local-expert mask (single kernel change):**
   - Pass `(expert_offset, local_experts)` into `gpu_forward_packed_moe_exec`: any routed slot outside `[expert_offset, expert_offset + local_experts)` is dropped during ragged bucket build (`count = 0`), leaving zero wasted GEMV/WMMA tiles and zero change to unsharded (`expert_offset=0, local_experts=E`) execution.
4. **Shared expert handling:**
   - Multiply `shexp_down` output (or `shared_limit`? No — post-SwiGLU output!) by `1.0 / world_size` on both ranks, **or** execute `shexp` only on rank 0 (saves 50% `shexp` compute if rank 0/1 skew stays negligible; start with `0.5 *` on both ranks for balanced latency).
5. **Determinism & parity check:**
   - Assert replicated attention produces identical `hidden_buf` (checksum on debug/test runs) across ranks 0 and 1 before MoE routing; verify greedy parity vs single-node / TP2 on small synthetic 4-expert / 2-layer MoE test in `dist::` before building a real 200 GiB EP2 `Ling-3.3-flash` shard.
6. **Pre-requisite before `Ling3` EP2 build:** Verify exact attention + `shexp` + `embed`/`lm_head` byte delta fits inside `gpu01`/`gpu02`'s `114.93 GiB` UMA budget (currently `11.49 GiB` headroom on `rank0-of-2.dubu`). If it overflows, keep `embed`/`lm_head` vocab-sharded or shard KV-less layers while replicating only routed-MoE layers.
