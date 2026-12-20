# UMA-Centric Quantization Research & Kernel Lab (`dubu`)

> **Date:** December 2026  
> **Target Stack:** `dubu` (Pure Rust + CubeCL `0.11.4`) across AMD Strix Halo (`gfx1151`), Apple Silicon (`M4` family), and Qualcomm Snapdragon X2 (`Adreno X2-90`)  
> **Empirical Testbed:** Qualcomm Adreno X2-90 GPU (`wgpu` / DX12 backend, 64-wide subgroup, 32 KiB shared memory, 228.0 GB/s unified LPDDR5x)

---

## Executive Summary

Discrete-VRAM inference engines (`llama.cpp` / `ggml`, vLLM/Marlin, TensorRT-LLM) optimize for two constraints that **do not exist** or **invert** on Unified Memory Architecture (UMA) SoCs:

1. **PCIe / HBM separation & tensor-core-dominated FLOPS-to-byte ratios** (e.g., H100's ~300:1 BF16 FLOPS/byte vs Adreno X2-90 / Strix Halo's ~15–40:1 FP32 ALU/byte on LPDDR5x).
2. **Legacy CPU SIMD block structs** (`144 B` `Q4_K`, `18 B` `Q4_0`, `34 B` `Q8_0`) that force unaligned loads and 6-bit scale bit-twiddling inside GPU inner loops.

In this study, we survey the **2024–2026 LLM quantization landscape** through the UMA roofline lens, invent and implement **8 UMA-native weight & KV quantization formats + kernel hacks** in pure Rust + CubeCL `0.11.4`, verify **100% CPU-vs-GPU numerical parity** on live hardware, and benchmark them across synthetic LLM distributions and real matrix shapes up to `14336x6144` (exceeding LLC).

### Headline Measured Wins on Adreno X2-90 (`dubu bench quant-lab --iters 30`)

| Discovery / Format | Footprint | Quality Highlight (`[1024x4096]`) | Speed Highlight (`[14336x6144]` >LLC or `ctx=8192`) |
| --- | --- | --- | --- |
| **`KV Q4` (16-Split Flash-Decoding)** | **2.125 B/elem per head (`3.76x` smaller than F16)** | Hadamard-rotated 4-bit `UE5M3`, `<1e-3` parity vs quantized CPU attention | **`6.07x` faster than F16** at `ctx=8192` (`1.648 ms` vs `10.012 ms`) and **`4.22x`** at `ctx=2048` |
| **`DQ4` (Full 4-bit / Draft 2-bit)** | **4.25 bpw** full / **2.25 bpw** draft | **#1 best LLM-Outlier RelL2 (`0.0655`, 35% lower error than GGML `Q4_K`'s `0.1003`)** | Full `B=1`: **`1.72x`** (`0.434 ms`, `108.0 GB/s`); Draft `B=1`: **`3.11x`** (`0.241 ms`, `366.21 GW/s`); Self-Speculative (`K=3, α=0.85`): **`1.34x`** vs `Q4_K SoA` |

---

## Part 1 — Literature Survey (2024–2026) Through the UMA Roofline Lens

### 1.1 Hardware Physics of UMA vs Discrete GPUs

| Platform | Unified Bandwidth | Subgroup / Plane | Shared Memory | LLC / SLC | Arithmetic-to-Byte Balance |
| --- | --- | --- | --- | --- | --- |
| **AMD Strix Halo (`gfx1151`)** | ~256 GB/s LPDDR5x-8000 | Wave64 (or Wave32) | 64 KiB LDS | 32 MiB MALL | Rich RDNA 3.5 VALU + WMMA |
| **Apple M4 / Pro / Max** | 120 / 273 / 546 GB/s | 32-wide simdgroup | 32 KiB+ dynamic | 16+ MiB SLC | Balanced ALU + AMX/simdgroup |
| **Qualcomm Snapdragon X2 (`Adreno X2-90`)** | ~228 GB/s LPDDR5x | 64-wide subgroup | 32 KiB | ~12 MiB | High ALU, **strict SMEM bank sensitivity**, DX12/WGPU wave uniformity rules |

**Key UMA Architectural Implication:**  
During autoregressive LLM decode (`B = 1..8`), GEMV arithmetic intensity is `~0.25–2.0 FLOP/byte` — completely memory-bandwidth bound. Every bit saved in DRAM transfer directly multiplies decode ceiling, **provided** the dequantization math stays inside vector registers and does **not** trigger:
- Unaligned / strided DRAM bursts,
- Shared memory (`Shared`) bank conflicts across 64 lanes,
- Register spills (`>48–64` live registers/thread on `B=4` kernels), or
- Wave/workgroup under-occupancy (e.g., launching only 32 workgroups for FlashAttention).

### 1.2 Taxonomy of Related Research (2024–2026)

| Family | Key Methods & Citations | Core Mechanism | Fit & Verdict for UMA Engines |
| --- | --- | --- | --- |
| **GGML Block & Dynamic Mixed Precision** | `Q4_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `TQ1_0`, `TQ2_0`; Unsloth Dynamic 2.0/3.0; `HAWQ-V3` | Non-uniform K/I-quant tables + per-tensor mixed-precision knapsack from KLD sensitivity (`crates/dubu-core/src/budget.rs`) | Unaligned `144 B` `Q4_K` hurts GPUs; SoA repacking fixes alignment but inflates `Q4_K` from `4.50` -> `5.00 bpw`. `IQ3_XXS` LUTs suffer SMEM/gather overhead on portable `wgpu`/DX12. |
| **Microscaling FP4 & Adaptive Scaling** | **OCP `MXFP4`**, **NVIDIA `NVFP4`**, **Four-Over-Six (`4/6`)** (MIT Han Lab 2025/2026), **`MR-GPTQ`**, **`Quartet` / `Quartet II`** | Block-scaled `E2M1` FP4 (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`); `4/6` scales block max to `4` or `6` per block to cut near-max step error; `MR-GPTQ` pairs micro-rotations + GPTQ | **High UMA fit!** Even without Blackwell FP4 Tensor Cores, `E2M1` decodes in **4 branchless bitwise ops** (`decode_e2m1_arith`), and replacing `E8M0` with `UE5M3` gives 8x finer scales at the exact same `1 B / 32 weights`. |
| **Rotation / Incoherence & Lattice VQ** | **`QuaRot`**, **`SpinQuant`**, **`FlatQuant`**, **`QuIP#`** ($E_8$), **`QTIP`** (Trellis), **`HIGGS`** (NAACL 2025), **`NestQuant`** (ICML 2025), **`PolarQuant`** (+ QJL) | Orthogonal Hadamard / learned rotations spread weight & activation outliers into near-Gaussian vectors before low-bit scalar or lattice/trellis VQ | **Mixed on Adreno/WGPU, huge win for scalar/bitplane:** Block-32 FWHT runs in **0.029–0.050 ms** using zero-barrier `plane_shuffle_xor` and slashes LLM-Outlier error! However, 4D codebook lookup in `Shared` suffers severe bank conflicts (`0.33–0.44x`), proving pure register arithmetic beats `Shared` VQ tables on Adreno X2-90. |
| **Lookup-Table & Bit-Plane GEMV** | **`LUT-GEMM`**, **`FLUTE`**, **`T-MAC`**, **`FIGLUT`**, **`BitBLAS`** | Decompose weights into bit-planes and precompute activation partial sums (`T-MAC`) or LUTs (`FLUTE`) to replace multiplications with lookups/adds | **Great for bit-plane/offset-binary kernels on UMA when kept in registers!** Register-cached partial sums eliminate SMEM bank conflicts completely. |
| **Bit-Hacks & Low-Bit QAT** | **Marlin / AWQ** magic constant (`0x4B00_0000`), **`ParetoQ`** (Meta) | IEEE-754 mantissa bit-injection avoids `utof` stalls; `ParetoQ` proves 2–3 bit QAT rivals 4-bit | **`u4_to_f32_magic` + `BF16` 1-op shift** works portably across WGSL/SPIR-V/HIP/MSL! |
| **Variable Precision & Speculative Quant** | **`Any-Precision LLM`**, **`BitStack`** (ICLR 2025), **`AnyBCQ`** (ICLR 2026), **`QSpec`** (EMNLP 2025) | Split bit-planes physically so fast low-bit drafting shares weights/KV with high-bit verification | **Breakthrough UMA fit (`DQ4`)!** Progressive 2+2 bit-planes let `B=1` draft stream only `2.25 bpw` (`3.11x` faster) and `B=4` verify read the remaining `2.00 bpw` with zero duplicated model footprint! |
| **Entropy Compression & Sparse Outliers** | **`DFloat11`**, **`NeuZip`**, **`DietGPU`** (rANS); **`SqueezeLLM`**, **`SpQR`** | Huffman/rANS on low-entropy exponents (`DFloat11`/`NeuZip`); dense low-bit + FP16 sparse outliers (`SqueezeLLM`/`SpQR`) | Variable-length Huffman/rANS causes SIMT thread divergence in GEMV, whereas **fixed-count 1-outlier-per-lane sparse rescue (`DQ3X`)** gives **zero divergence** while preserving heavy-tailed outliers. |
| **KV Cache Compression & Split-K Attention** | **`TurboQuant`** (Google/ICLR), **`PolarQuant` + QJL**, **Flash-Decoding** | Hadamard/polar rotation + 2–4 bit KV compression; split-K attention parallelism across sequence chunks | **Massive `6.07x` speedup (`KV Q4`)!** Orthogonal FWHT preserves `Q·K` dot products while `16-split` Flash-Decoding fixes workgroup under-occupancy (`512` vs `32` workgroups). |

---

## Part 2 — Our 8 UMA-Native Inventions & Kernel Hacks

All quantizers/dequantizers live in [`uma_quant`](../../crates/dubu-core/src/uma_quant/mod.rs) and all CubeCL `0.11.4` GPU kernels live in [`uma_quant_kernels`](../../crates/dubu-kernels/src/uma_quant_kernels/mod.rs).

### Shared UMA Primitives

1. **`UE5M3` 8-Bit Unsigned Float Scale (`0.25 bpw / 32w`)**:  
   5-bit exponent (bias 17, normal exponents `1..31`) + 3-bit mantissa covering `[2^-16 ≈ 1.526e-5, 30720.0]`, giving **8x finer scale resolution** than OCP `E8M0` at identical 1-byte cost, decoded branchlessly in 3 ops:
   ```rust
   let bits = (((b >> 3u32) + 110u32) << 23u32) | ((b & 7u32) << 20u32);
   select(b == 0u32, 0.0f32, f32::reinterpret(bits))
   ```
2. **Row-Quad 4-Row-in-1-`u32` Scale Packing**:  
   Each 64-lane plane computes **4 output rows** simultaneously (`row0..row3`), reusing `x` from registers 4x. All 4 rows' `UE5M3` bytes for block `b` are packed into **one `u32` (`scales[rq * blocks_per_row + b]`)**, cutting scale DRAM transactions by **4x**.
3. **Zero-Barrier Online `FWHT_32(x)`**:  
   `fwht_block32_shuffle_kernel` executes 5 `plane_shuffle_xor(v, 1/2/4/8/16)` butterflies in registers (`0` shared memory, `0` barriers), matching `fwht_blocks32` CPU reference within `<1e-4`.
4. **IEEE-754 Magic-Constant `u4 -> f32` & Bitwise `E2M1`**:
   - `u4_to_f32_magic`: `f32::reinterpret(0x4B00_0000u32 | nib) - 8388608.0f32`.
   - `decode_e2m1_arith`: `((nib & 8) << 28) | ((126 + (m >> 1)) << 23) | select(m == 1, 0, (m & 1) << 22)` (4 integer ops + bitcast, zero SMEM).

### Summary of the 8 Implemented Formats

| Format | Bit / Byte Layout per Block | Nominal bpw | Key Hack |
| --- | --- | --- | --- |
| **1. `DQ4`** | Block 32 (FWHT): `plane_hi` (`8 B`) + `1 B` `UE5M3` \| `plane_lo` (`8 B`) | **2.25 / 4.25** | Self-speculative 2+2 split: draft reads `2.25 bpw`, verify `B=4` reads both for exact 4-bit |
| **2. `q4` (`KV Q4`)** | Head 128 (FWHT): `1 x u32` (`4 x UE5M3`) + `16 x u32` 4-bit K/V (`68 B/head`) | **4.25** | Barrier-free 1-plane subgroup softmax + `16-split` Flash-Decoding (`512` workgroups in flight) |

---

## Part 3 — Kernel design lessons

The [Linear quantization report](https://linear.app/minhee-dev/document/2026-12-21-adreno-kernel-trials-quantization-and-kv-fidelity-313a9f66169d) contains reconstruction, kernel, speculative decode and KV measurements.

### 3.5 Candid Root-Cause Analysis: What Won & What Hit Hardware Limits

1. **Why Shared Memory LUTs Lost**:  
   All 64 threads in an Adreno X2-90 subgroup hitting a 16/64/256-entry `Shared` array simultaneously serialize on LDS/SMEM bank conflicts. Replacing `Shared` LUTs with **pure register arithmetic** and bit-plane partial sums eliminated SMEM bank-conflict stalls.
2. **Why Non-Uniform `plane_shuffle` Failed DX12**:  
   DX12/HLSL `WaveReadLaneAt` requires a wave-uniform lane index; non-uniform per-lane E2M1 nibbles returned incorrect reads, confirming that register-file LUTs via `plane_shuffle` are unsafe as a portable `wgpu` primitive.
3. **Why Register Pressure Matters on Multi-Batch Decode**:  
   `gemv_uprog24_verify_kernel` originally spilled registers at `B=4` (`2.086 ms` in Row-Quad). Switching to **Row-Pair (`2 rows/plane`) + sequential 16-element halves** cut latency in half to `1.049 ms` (`2.85x eff/tok`).
4. **Why Unsplit Decode Attention Was Latency-Bound**:  
   Launching only `n_heads = 32` workgroups left most GPU CUs idle while each workgroup chased `8192` dependent DRAM steps (`~10 ms` regardless of `F16`, `Q8`, or `4-bit`). Adding **16-split Flash-Decoding** (`512` concurrent workgroups) unlocked a **`6.07x` speedup** (`1.648 ms`).

---

## Part 4 — Production Integration & Cross-Platform Validation

1. **Production Tiering (`.dubu` + `dubu-kv`):**  
   The canonical unversioned Row-Quad ladder (`DQ2_64`, `DQ2`, `DQ3`, `DQ3X`, `DQ4`, `DQ4R`, `DQ5`, `DQ6`, `DQ8`) and split-K `q4`/`k4v3`/`k4v2` KV kernels (`flash_attention_kv_q4h_split` in [`attention`](../../crates/dubu-kernels/src/attention/mod.rs)) are integrated across [`dubu-core`](../../crates/dubu-core/src/uma_quant/mod.rs), [`dubu-kv`](../../crates/dubu-kv/src/lib.rs), and [`dubu-models`](../../crates/dubu-models/src/weights/mod.rs).
2. **Cross-Platform Validation Targets:**  
   Re-run `dubu --backend hip bench quant-lab --iters 30` on **AMD Strix Halo (`gfx1151`, 32 MiB MALL)** and `dubu --backend metal-native bench quant-lab --iters 30` on **Apple M4/Max** to calibrate `DQ4`/`DQ3X` `ksplit` and `n_splits` per hardware profile.

---

## Part 5 — Quality-Preserving Compression & Budget-Constrained Pipeline

Building on 2025–2026 scaling laws and anti-collapse guidelines, `dubu-core`, `dubu-bench`, and `dubu-cli` now implement the following offline quantization, memory-budgeting, and validation optimizations without changing `.dubu` wire layouts or GPU kernels:

1. **Higher-Precision Offline Quantizers (`crates/dubu-core/src/uma_quant.rs`):**
   - **Dense `UE5M3` Scale Search (`search_best_ue5m3_byte`):** Replaces sparse 5-point probing with exhaustive small-span search or 16-point coarse scan + local neighborhood polish across `[lo-2 .. hi+2]`.
   - **Exact Diagonal-Hessian FWHT-32 Coordinate Descent (`refine_fwht_block32_with_imatrix`):** Exploits $H_{jk}^2 = 1/32$ to compute exact activation-weighted $\Delta E = 2\delta g_k + \delta^2 \bar{d}$ coordinate moves in `DQ4`, `DQ3`, `DQ2`, and `DQ2_64` when `--imatrix` is provided.
   - **Imatrix-Aware Asymmetric `(scale, min)` Clipping & WLS (`quantize_uq4_bf_with_imatrix`):** Searches range clipping ratios (`1.00..0.78`) around the importance-weighted block mean followed by 2x2 weighted least squares fitting before BF16 packing.
   - **Imatrix Outlier Ranking (`DQ3X`):** Ranks sparse BF16 rescue slots by `imp[c] * w^2`.
2. **Budget-Constrained Mixed-Precision Knapsack Planner (`crates/dubu-core/src/budget.rs`):**
   - Run `dubu quantize -i <model> --recipe budget --budget-gb <GB> --workload <reasoning|code|json-tools|general|knowledge> [--ctx <N>] [--batch <B>] [--d-over-n <ratio>] [--analyze]`.
   - Protects `lm_head`, `token_embd`, indexers, `attn_k/v/o`, shared experts, dense lead layers, and early/late/periodic-3rd `ffn_down` super-weights while solving marginal distortion per saved byte across `Q8_0 -> DQ6 -> DQ5 -> DQ4 -> DQ3` (enforcing a 3-bit floor on dense layers).
   - Co-optimizes `q8` vs `q4` KV cache against the `~4.2 GiB` (`WEIGHT_EVICTION_THRESHOLD_BYTES`) boundary and surfaces workload/overtraining (`D/N > 1000`) advisories.
3. **Anti-Collapse Evaluation Gates & Memory-Matched Pareto (`crates/dubu-bench/`):**
   - `dubu eval compare --preset prod-4bit` enforces `<= +1.5%` overall PPL, `<= +2.0%` worst single-domain PPL, `KLD P95 <= 0.15`, `KLD P99 <= 0.30`, and `<= 1.0 pp` drops on `json_schema` and `tool_call`, emitting symptom-guided `RemediationAdvice` diagnostics when gates fail.
   - `dubu eval frontier --include-kv` evaluates Pareto optimality against total resident memory (weights + KV cache + scratch).

## Hard-Roof Setup Profiles & Quantization Architecture

### Hard-Roof Budget Schema & Runtime Behavior

- **Profile naming (`catalog/profiles/*.json`)**: 10 LLM hard-roof memory profiles (`limit_gib` in GiB): `20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `100gb`, `180gb`, `200gb-2node` (`[100,100]`), `400gb-4node` (`[100,100,100,100]`), and `480gb`.
- **Quantization floor & unquantized rule**: No general 2-bit quantizations (`Q2_K`, `IQ2_*`, `IQ1_*`) and no `IQ3_XXS` in `QuantRecipe::Budget` (`crates/dubu-core/src/budget.rs`), except MoE cold-tail expert offload (`DQ2`/`DQ2_64` gate/up + `DQ3` down + `Q8_0` dense/attention/shared/indexer/mHC + SSD-offloaded `F8_E4M3`+`F8_E8M0` Engram in `engram.dubu`). Unquantized (`BF16`) is kept only where both memory and speed remain practical; `lazy_table` SSD offload (`--ssd-offload ssd`) is enabled without a cap on Engram/PLE tables where decode throughput holds.
- **Planner & runtime behavior (`crates/dubu-core/src/budget.rs`, `crates/dubu-models/`, `crates/dubu-cli/src/quantize.rs`, `crates/dubu-gguf/src/reader.rs`)**:
  - `dubu quantize --recipe budget --budget-gb <N>` treats `<N>` directly as the LLM hard roof (no hidden OS reserve subtraction).
  - MoE 3D expert tensors (`spec.count > 1 || _exps.`) select from the canonical MoE ladder (`DQ2_64 | DQ2 | DQ3 | DQ4 | Q8_0`), `ffn_gate_exps`/`ffn_up_exps` pairs stay dtype-matched per layer, and `TokenEmbedding` stays locked to `Q8_0`.
  - Packed `DType::Q5_1` MoE tensors route through parallel `Q8_0_SoA` requantization (`crates/dubu-models/src/arch/mod.rs`).
  - Metadata-only GGUF split shard headers (`tensor_count == 0`) set `data_offset = c.pos` without corrupting alignment (`crates/dubu-gguf/src/reader.rs`).
  - Streaming 2D TP quantizer (`write_streaming_host_2d` in `crates/dubu-cli/src/quantize.rs`) slices `BF16` and `Q8_0` column-wise on `shard_axis = Some(1)`.

### Kept Profile Matrix

| Hard-Roof Profile | Nodes (`limit_gib`) | Kept Generation Models & Primary Quants | Notes |
| --- | --- | --- | --- |
| `20gb` | 1 (`[20]`) | `inkling-2-mini` (`UD-Q4_K_M` GGUF lock / `inkling2-mini-20gb` Dubu shard) | `inkling2-mini-20gb` (`14.85 GiB` resident) fits 24 GiB M4 UMA; `gemma-4-31b` and `qwen4-35b-a3b` exceed 24 GiB M4 comfortable headroom |
| `28gb` | 1 (`[28]`) | `gemma-4-31b` (`Q4_K_M`), `inkling-2-mini` (`UD-Q4_K_M` / `inkling2-mini-28gb`), `qwen4-35b-a3b` (`UD-Q4_K_XL` / `qwen4-28gb` + SSD `lazy_table`) | `gemma-4-31b` `Q4_K_M` avoids `Q5_K_M` `wgpu` TDR; `inkling2-mini-28gb` (`22.45 GiB`) beats `UD-Q4_K_M` (`25.90 GiB`) |
| `42gb` | 1 (`[42]`) | `gemma-4-31b` (`Q8_0`), `inkling-2-mini` (`Q8_0`), `qwen4-35b-a3b` (`Q8_0` + SSD `lazy_table`) | `Q8_0` baseline for sub-40B models |
| `56gb` | 1 (`[56]`) | `gemma-4-31b` (`Q8_0`, 64K ctx), `inkling-2-mini` (`Q8_0`, 64K ctx), `qwen4-35b-a3b` (`Q8_0` + SSD `lazy_table`, 64K ctx) | 64 GB laptop/workstation tier |
| `84gb` | 1 (`[84]`) | `gemma-4-31b` (`BF16`), `inkling-2-mini` (`Q8_0`), `qwen4-35b-a3b` (`BF16` + SSD `lazy_table`) | Single-node 96 GB class |
| `100gb` | 1 (`[100]`) | Adds `qwen3-8-flash-next` (`UD-Q4_K_XL` + SSD `lazy_table`, `87.35 GiB`), `hy4-flash` (`Q4_K_M_MTP_Q8_0` + SSD Engram) | Single-node 128 GB Strix Halo class |
| `180gb` | 1 (`[180]`) | Adds `qwen3-8-flash-next` (`Q8_0` + SSD `lazy_table`), `hy4-flash` (`Q8_0` + SSD Engram) | Single-node 192 GB class |
| `200gb-2node` | 2 (`[100,100]`) | Adds `minimax-m3-1-flash` (`UD-Q3_K_XL` / `m31-1m-hq` TP2), `deepseek-4-1-flash` (`deepseek41-2node-hq` TP2 + `188.83 GiB` SSD Engram), `qwen3-8-flash-next` (`UD-Q4_K_XL` PP2 or `Q8_0`) | Strix Halo TP2/PP2 dual-node over USB4-RDMA |
| `400gb-4node` | 4 (`[100,100,100,100]`) | Adds `minimax-m3-1-flash` (`UD-Q8_K_XL`), `deepseek-4-1-flash` (`UD-Q8_K_XL`), `qwen3-8-flash-next` (`BF16`), `inkling-2-small` (`Q8_0`) | Strix Halo 4-node cluster |
| `480gb` | 1 (`[480]`) | `BF16` for sub-180B dense/MoE + `minimax-m3-1-flash` (`UD-Q8_K_XL`), `deepseek-4-1-flash` (`UD-Q8_K_XL`), `inkling-2-small` (`UD-Q8_K_XL`) | Single-node 512 GB class |

---

### `.dubu`: Unified Offset-Binary Row-Quad Ladder & SSD Co-Design

`.dubu` embeds `StorageTier` classification and 4096-byte (`SHARD_SSD_ALIGN`) alignment on SSD-tierable cold experts, progressive LSB refinement slices, and KV/Engram/PLE blocks (`SHARD_HEADER_ALIGN` remains 64 B for resident UMA tensors).

#### 1. Canonical Format Ladder (Row-Quad 4×32 `vec4<u32>` Planar SoA + UE5M3 Scales)

Every canonical integer format eliminates `v_mul_lo_u32` via offset-binary SWAR unpacking (`0`-SMEM LUTs, wave-uniform `plane_shuffle_xor` reductions) and exposes both decode (`B=1..8`, `dp4a`/`Q8_1_BlockSum` or bitwise `u8 -> f16` FMA on backends without HW `dp4a`) and prefill (`B>=32`, tiled GEMM / Metal 4 `cooperative_tensor` on Apple M5+):

| Format | Effective bpw | Row-Quad Layout | Progressive / Prefix Views | Role |
| --- | --- | --- | --- | --- |
| `DQ2_64` | `2.125` | `2×vec4<u32>` + UE5M3/64 | — | Ultra-compact cold MoE tail |
| `DQ2` | `2.250` | `2×vec4<u32>` + UE5M3/32 | — | Default cold MoE tail / 2b base |
| `DQ3` | `3.250` | `2×vec4<u32>` (`b2`) + `1×vec4<u32>` (`b1`) + UE5M3/32 | `2b` (`2.25`) + `1b` | Primary 3-bit MoE tier |
| `DQ3X` | `3.375–3.50` | `DQ3` + `u16\|bf16` sorted outlier table | `2b` / `3b` + sparse delta | Residual-outlier MoE / dense shield |
| `DQ4` | `4.250` | `2×vec4<u32>` (`hi`) + `2×vec4<u32>` (`lo`) + UE5M3/32 | `2b` (`2.25`) + `2b` | Primary 4-bit prod tier (0-mul SWAR) |
| `DQ4R` | `4.500` | Independent `2b` base (+ `s_base`) + `2b` residual (+ `s_res`) | `2.25` / `4.50` decoupled | High-fidelity 2b draft + 4b verify |
| `DQ5` | `5.250` | `4×vec4<u32>` (`b4`) + `1×vec4<u32>` (`b1`) + UE5M3/32 | `4b` (`4.25`) + `1b` | Prefill +1b SSD refine & hot shield |
| `DQ6` | `6.250` | `4×vec4<u32>` (`b4`) + `2×vec4<u32>` (`b2`) + UE5M3/32 | `4b` / `5b` / `6b` | High-precision dense / attention |
| `DQ8` | `8.250` | `8×vec4<u32>` (`i8`) + UE5M3/32 | — | Near-lossless & MLA `c_KV` protection |

#### 2. Calibration, Kernel, Speculation, KV, and SSD Co-Design

- **Second-order calibration & mixed precision (`dubu quantize --recipe budget --block-ldlq`)**: `HessianMatrix` rotation (`rotate_fwht32`), `UpperLdlFactor`, `BlockLDLQ` error feedback, E2E-QP scale recovery, token-count-adaptive Tikhonov damping for cold MoE experts, recurrent `LockedF32` protection, Kumar/QiD scaling-law degradation estimation, expert-mass KLD knapsack, and `stratified_calibration_corpus()` in `dubu-bench`.
- **Decode & Prefill kernel fusion**: SWAR zero-mul `DQ4`, `fwht_rows_block32_q8_1_blocksum`, `fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum`, `MoESpecBudgetConfig` / `prune_moe_batch_to_expert_budget` (`EngineConfig::moe_spec_expert_budget` & `GenerateParams::moe_spec_expert_budget`), plus `moe_forward_u3_sliced` and `moe_forward_u2_i8`.
- **Asymmetric KV & MLA safety**: `KvDType::K4V3` (`13 u32/128` V stride) and `KvDType::K4V2` (`9 u32/128` V stride) using fixed Gaussian Lloyd-Max centroids without QJL. Single-latent MLA layers (`kv_tied_k_v && n_kv_heads == 1`) automatically promote to `Q8` via `effective_layer_kv_dtype()`.
  See [File Format Conventions & `.dubu-cache` Retirement Plan](architecture.md#file-format-conventions--dubu-cache-retirement-plan) for `.dubu` role-tagged filenames and auxiliary file extensions.
- **SSD tiering primitives (`dubu_core::ssd`)**: Exact `B*(Δbpw)` prefill refinement crossover (`compute_ssd_refinement_crossover_batch` / `should_stream_ssd_refinement`), generation-tagged 4 KiB-aligned `FixedBufferPool`, `AsyncBlockStore`, `CrossLayerRouterPredictor`, and 3-tier Clock-LFU `ColdExpertSsdTier`.
- **Platform adaptation (`crates/dubu-core/src/profile.rs`, `crates/dubu-engine/src/lib.rs`)**: Size-only model/recipe selection (`20gb`..`480gb`, `dubu quantize --size <SIZE>`), while `PlatformComputePlan` selects per-platform `DecodeKernelPath`, `PrefillGraphPath`, `SyncGraphPolicy` (`PeriodicLayerSync { every_n_layers: 4 }` on Apple/Adreno vs `EndOfForwardOnly` on ROCm), microbatch caps (`32` M4 / `64` Adreno / `1536` Strix Halo), WDDM `DEVICE_LOCAL` heap cap (`~0.53 × RAM`), and automatic KV step-down (`Q8 -> Q4`). Sub-1 GiB `wgpu` chunking (`WeightMatrix::RowChunked`) slices oversized `Q8_0` matrices for Adreno X2-90 (`1.00 GiB` max allocation).

### Evaluation

See [quantization, cross-host and long-context results in Linear](https://linear.app/minhee-dev/document/2026-12-21-adreno-kernel-trials-quantization-and-kv-fidelity-313a9f66169d) for synthetic reconstruction, end-to-end quality and memory tradeoffs.
