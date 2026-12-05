# `dubu-engine` Architecture: Why UMA-First Beats Discrete-First Engines

Traditional inference engines (`llama.cpp` / `ggml`) carry structural overhead inherited from discrete PCIe GPUs and legacy CPU SIMD block formats:

1. **Unaligned AoS Quantization Structs (`144 B` Q4_K, `18 B` Q4_0, `34 B` Q8_0)**
   - In GGML `Q4_K`, each 256-weight super-block is `144` bytes (`2B d + 2B dmin + 12B packed 6-bit scales + 128B nibbles`). Because `144` is not a power of two (and `18`/`34` are only 2-byte aligned!), GPU subgroups experience split cache-line loads and must perform 6-bit bit-twiddling + two extra float multiplies per sub-block inside the decode inner loop.
   - **`dubu-engine` Solution (`dubu-core::repack`)**: Splits weights into **UMA-aligned Structure-of-Arrays (SoA)** streams cached in `.dubu-cache`:
     - `qs`: `32 x u32` (`128 B`) contiguous nibble stream per super-block -> 100% coalesced 128-bit GPU loads.
     - `scales_mins`: `8 x u32` (`32 B`) stream storing pre-computed `f16` pairs `(d * sc_j, dmin * m_j)` -> zero 6-bit bit-twiddling and zero `d`/`dmin` muls in the GPU inner loop!

2. **Micro-Batch Weight Reuse (`B = 1..8`)**
   - Standard GEMV loops decode `B = 1` or launch `B` separate passes. `dubu-engine` accumulates up to `8` tokens inside the same coalesced weight-streaming pass (`gemv_*_kernel` with `#[comptime] batch`), loading weights from LPDDR5x **once** across small speculative/multi-request batches.

3. **Kernel Fusion Tailored for LPDDR5x Bandwidth**
   - `fused_add_rms_norm`: Combines residual addition and RMSNorm into a single pass, eliminating 2 full DRAM roundtrips per transformer layer (`64+` DRAM passes saved per token on a 32-layer model).
   - `fused_rope_kv_write`: Optionally fuses Qwen 3 per-head Q/K RMSNorm + NeoX/Normal RoPE + on-the-fly `F16` or `Q8_0` KV quantization + paged KV scatter into a single dispatch.
   - GPU-side `argmax_f32`: Reduces `vocab_size` logits (`600 KB+` on Qwen 3's 151K vocabulary) down to a **single 4-byte `u32` token ID** before host readback.

4. **Hardware-Calibrated Dispatch & UMA Memory Budgeting**
   - `dense_gemv_max_batch`: Switches smoothly from coalesced GEMV to shared-memory tiled prefill GEMM (`16x16x16`) above the empirically calibrated crossover (`8` on `gfx1151`/Adreno, `6` on Apple M4).
   - `q4k_ksplit`: Splits wide matrices exceeding last-level cache (`> 32 MiB MALL` on `gfx1151`, e.g. `14336 x 6144`) across K-slices so all 40 CUs / 12 slices stay saturated.
   - `kv_row_pad_bytes`: Pads KV head rows (`128 B` on `gfx1151`) to prevent LPDDR5x channel/bank conflicts at deep contexts (`32K–128K`).
   - `UmaMemoryBudget`: Enforces `10%` host OS reserve before allocating weights, KV cache, and zero-alloc `ExecutionScratch`.

5. **Drop-In `dubu-llm` Appliance Integration**
   - `dubu-server` exposes `/health`, `/models`, `/models/load`, `/models/unload`, `/v1/chat/completions` (SSE & JSON), `/v1/embeddings`, and `/completion` (`return_tokens: true` for greedy parity checks).

6. **Frontier Model Support & Zero-Drain UMA Optimizations**
   - **Supported Frontier Architectures**: **Qwen 4** (`qwen4exp` / `qwen4`, wide Hyper-Connections, 3:1 Gated DeltaNet + QSA sparse attention, PLE n-gram conv1d, embedded MTP head), **Gemma 4 / "Gemini 4"** (`gemma4` / `gemini4` alias, hybrid SWA/Global head dims & RoPE bases, weightless V-RMSNorm, KV-shared trailing layers, PLE gating, parallel Dense+MoE GeGLU, final logit softcap), **DeepSeek V4.1 Flash** (`deepseek41`, single-pass Sinkhorn mHC, grouped low-rank MLA with `K==V` latent & inverse RoPE, CSA2 compression + Lightning Indexer, Engram conditional memory), **Inkling 2 Mini / Loop** (`inkling2` / `inkling2_loop`, Block Attention Residuals, looped weight-shared core with per-visit recurrent/KV slots, NoPE relative-position bias + sinks, Q/K/R L2 clipping, static & dynamic ShortConv, SiTU MoE), and **MiniMax M3.1 Flash** (`minimax-m3`, partial RoPE, per-head QK-RMSNorm, MSA block-sparse attention, SwiGLU-OAI MoE + shared expert).
   - **Row-Pair `Q4_K` SoA GEMV**: For decode batches (`B <= 4`, `k_split == 1`, `rows >= 64`), `gemv_q4k_soa_row_pair` computes 2 output rows per workgroup so each input activation vector `x` stays resident in registers across row pairs, doubling activation reuse on memory-bound decode.
   - **Plane-Reduced FlashAttention & Block Indexers**: `flash_attention_ex`, `sparse_flash_attention`, `relpos_flash_attention`, `csa2_flash_attention`, and `qsa_score_blocks` / `csa2_lightning_score` / `msa_score_blocks` use subgroup `plane_sum`/`plane_max` intrinsics across 32/64-lane SIMD groups, cutting shared-memory barrier traffic.
   - **Heterogeneous Zero-Duplicate Paged KV Cache**: `KvCacheConfig::heterogeneous` allocates `F16`/`Q8_0` buffers per layer up to `head_dim=512` and skips duplicate buffers for recurrent-only, KV-shared (`Gemma 4`), KV-source-linked (`DeepSeek V4.1`), and `K==V` latent layers.
   - **Zero Mid-Layer GPU-CPU Pipeline Drains**: Interleaved Q/gate and DeltaNet QKV splits, signed-sqrt dot gating (PLE/Engram), Sinkhorn mHC mixing, depth residual bank assembly (`gpu_depth_mix`), and strided RoPE execute directly on GPU buffers without staging readbacks between sublayers.
