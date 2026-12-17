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

### Headline Measured Wins on Adreno X2-90 (`dubu bench --quant-lab --iters 30`)

| Discovery / Format | Footprint | Quality Highlight (`[1024x4096]`) | Speed Highlight (`[14336x6144]` >LLC or `ctx=8192`) |
| --- | --- | --- | --- |
| **`KV_Q4_H` (16-Split Flash-Decoding)** | **2.125 B/elem per head (`3.76x` smaller than F16)** | Hadamard-rotated 4-bit `UE5M3`, `<1e-3` parity vs quantized CPU attention | **`6.07x` faster than F16** at `ctx=8192` (`1.648 ms` vs `10.012 ms`) and **`4.22x`** at `ctx=2048` |
| **`U_PROG24` (Full 4-bit / Draft 2-bit)** | **4.25 bpw** full / **2.25 bpw** draft | **#1 best LLM-Outlier RelL2 (`0.0655`, 35% lower error than GGML `Q4_K`'s `0.1003`)** | Full `B=1`: **`1.72x`** (`0.434 ms`, `108.0 GB/s`); Draft `B=1`: **`3.11x`** (`0.241 ms`, `366.21 GW/s`); Self-Speculative (`K=3, α=0.85`): **`1.34x`** vs `Q4_K SoA` |
| **`U_SPQ3` (3-bit + 64 BF16 Outliers/row)** | **3.58–3.75 bpw** | Beats GGML `Q4_K` on Heavy-Tailed LLM Outliers (`0.0966` vs `0.1003`) at ~20% fewer bits | **`2.17x` faster than `Q4_K SoA`** (`0.344 ms`, `114.9 GB/s` / `50.4%` peak, `255.91 GW/s`) |
| **`U3_TMAC` (3-bit Reg-LUT Bit-Plane)** | **3.25 bpw** | `0.1471` LLM-Outlier RelL2 (beats `U3_BP`'s `0.1654`) | **`1.62x` faster than `Q4_K SoA`** (`0.461 ms`, `191.10 GW/s`) |
| **`UQ4_BF` (`vec4` / scalar Row-Quad)** | **4.50 bpw** (vs `5.00 bpw` `Q4_K SoA`) | `20.95 dB` SQNR (`0.9960` Gauss cosine) | **`1.38x`** on `[4096x4096]` (`0.095 ms`), **`1.13x–1.22x`** on `[14336x6144]` |
| **`U_TQ16` (`MulShift` Base-3 Ternary)** | **1.80 bpw** | 5 trits/byte decoded via exact `(u * 171) >> 9` | **`1.67x` faster than `Q4_K SoA`** (`0.449 ms`, `196.31 GW/s`), beating SMEM LUT by `1.48x` |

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
| **Rotation / Incoherence & Lattice VQ** | **`QuaRot`**, **`SpinQuant`**, **`FlatQuant`**, **`QuIP#`** ($E_8$), **`QTIP`** (Trellis), **`HIGGS`** (NAACL 2025), **`NestQuant`** (ICML 2025), **`PolarQuant`** (+ QJL) | Orthogonal Hadamard / learned rotations spread weight & activation outliers into near-Gaussian vectors before low-bit scalar or lattice/trellis VQ | **Mixed on Adreno/WGPU, huge win for scalar/bitplane:** Block-32 FWHT runs in **0.029–0.050 ms** using zero-barrier `plane_shuffle_xor` and slashes LLM-Outlier error! However, 4D codebook lookup (`U4D_LAT`) in `Shared` suffers severe bank conflicts (`0.33–0.44x`), proving pure register arithmetic beats `Shared` VQ tables on Adreno X2-90. |
| **Lookup-Table & Bit-Plane GEMV** | **`LUT-GEMM`**, **`FLUTE`**, **`T-MAC`**, **`FIGLUT`**, **`BitBLAS`** | Decompose weights into bit-planes and precompute activation partial sums (`T-MAC`) or LUTs (`FLUTE`) to replace multiplications with lookups/adds | **Great for 3-bit on UMA when kept in registers!** Our `U3_TMAC` keeps the 8 half-sums of 4 activations in scalar **registers** (zero SMEM!) and hits **`1.62x`** (`191.10 GW/s`) on `[14336x6144]`. |
| **Bit-Hacks & Low-Bit QAT** | **Marlin / AWQ** magic constant (`0x4B00_0000`), **`ParetoQ`** (Meta) | IEEE-754 mantissa bit-injection avoids `utof` stalls; `ParetoQ` proves 2–3 bit QAT rivals 4-bit | **`u4_to_f32_magic` + `BF16` 1-op shift** works portably across WGSL/SPIR-V/HIP/MSL! |
| **Variable Precision & Speculative Quant** | **`Any-Precision LLM`**, **`BitStack`** (ICLR 2025), **`AnyBCQ`** (ICLR 2026), **`QSpec`** (EMNLP 2025) | Split bit-planes physically so fast low-bit drafting shares weights/KV with high-bit verification | **Breakthrough UMA fit (`U_PROG24`)!** Progressive 2+2 bit-planes let `B=1` draft stream only `2.25 bpw` (`3.11x` faster) and `B=4` verify read the remaining `2.00 bpw` with zero duplicated model footprint! |
| **Entropy Compression & Sparse Outliers** | **`DFloat11`**, **`NeuZip`**, **`DietGPU`** (rANS); **`SqueezeLLM`**, **`SpQR`** | Huffman/rANS on low-entropy exponents (`DFloat11`/`NeuZip`); dense low-bit + FP16 sparse outliers (`SqueezeLLM`/`SpQR`) | Variable-length Huffman/rANS causes SIMT thread divergence in GEMV, whereas **fixed-count 1-outlier-per-lane sparse rescue (`U_SPQ3`)** gives **zero divergence** and **`2.17x` speedup** with `<Q4_K` error on outliers! |
| **KV Cache Compression & Split-K Attention** | **`TurboQuant`** (Google/ICLR), **`PolarQuant` + QJL**, **Flash-Decoding** | Hadamard/polar rotation + 2–4 bit KV compression; split-K attention parallelism across sequence chunks | **Massive `6.07x` speedup (`KV_Q4_H`)!** Orthogonal FWHT preserves `Q·K` dot products while `16-split` Flash-Decoding fixes workgroup under-occupancy (`512` vs `32` workgroups). |

---

## Part 2 — Our 8 UMA-Native Inventions & Kernel Hacks

All quantizers/dequantizers live in [`uma_quant.rs`](../../crates/dubu-core/src/uma_quant.rs) and all CubeCL `0.11.4` GPU kernels live in [`uma_quant_kernels.rs`](../../crates/dubu-kernels/src/uma_quant_kernels.rs).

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
| **1. `UQ4_BF`** | Block 64: `8 x u32` nibbles (`32 B`) + `1 x u32` BF16 `(scale, neg_min)` (`4 B`) | **4.50** | 128-bit `Vector<u32, Const<4>>` loads + 1-op BF16 decode + factored dot `s*Σ(q*x) - m*Σx` |
| **2. `UMX4_H`** | Block 32 (FWHT): `1 x Vector4<u32>` E2M1 (`16 B`) + `1 B` `UE5M3` (4/6 search) | **4.25** | Hadamard rotation + MIT Four-Over-Six (`{4,5,6}` MSE search) + bitwise E2M1 decode |
| **3. `U3_BP` / `U3_TMAC`** | Block 32 (FWHT): `3 x u32` bit-planes (`12 B`) + `1 B` `UE5M3` | **3.25** | `U3_BP`: Gaussian Lloyd-Max `[0.2451, 0.7560, 1.3440, 2.1519]`; `U3_TMAC`: 8-entry in-register activation half-sum LUT |
| **4. `U4D_LAT`** | Block 32 (FWHT): `2 x u32` (`8 x` 1B `[4b sign \| 4b shape]`) + `1 B` `UE5M3` | **2.25** | Sign-factored 4D spherical/$D_4$ VQ using a 256-byte (`64 x f32`) codebook |
| **5. `U_PROG24`** | Block 32 (FWHT): `plane_hi` (`8 B`) + `1 B` `UE5M3` \| `plane_lo` (`8 B`) | **2.25 / 4.25** | Self-speculative 2+2 split: draft reads `2.25 bpw`, verify `B=4` reads both for exact 4-bit |
| **6. `U_TQ16` / `U_DTQ34`** | Block 40: `2 x u32` (5 trits/byte base-3) + `1 B` `UE5M3` (x2 for `U_DTQ34`) | **1.80 / 3.60** | Exact base-3 reciprocal multiply-shift `(u * 171) >> 9 == u / 3` (`0..242`), 9-level residual additive ternary |
| **7. `U_SPQ3`** | Block 32 (un-rotated): `3 x u32` bit-planes + `1 B` `UE5M3` + `64 x u32` `(u16 col \| bf16 delta)`/row | **3.58–3.75** | Zero-divergence 1-outlier-per-lane sparse BF16 rescue (`64` outliers = `1` per Wave64 lane) |
| **8. `KV_Q4_H`** | Head 128 (FWHT): `1 x u32` (`4 x UE5M3`) + `16 x u32` 4-bit K/V (`68 B/head`) | **4.25** | Barrier-free 1-plane subgroup softmax + `16-split` Flash-Decoding (`512` workgroups in flight) |

---

## Part 3 — Real Empirical Results on Qualcomm Adreno X2-90 (228 GB/s UMA)

All results below were measured on an Adreno X2-90 test system (`Qualcomm(R) Adreno(TM) X2-90 GPU`, `wgpu`, `plane_dim=64`) with `.\target\release\dubu.exe bench --quant-lab --iters 30` after explicit GPU clock warmup and 100% unit-test parity pass (`cargo test --workspace`: all 35 tests passing).

### 3.1 Part A — Reconstruction & MatVec Quality (`[1024 x 4096]`)

| Format | bpw | Weight SQNR (dB) | Gauss CosSim | Gauss RelL2 | **LLM-Outlier RelL2** | **Sparse-FFN RelL2** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q8_0` (GGML ref) | 8.50 | 45.43 | 0.99999 | 0.0051 | 0.0106 | 0.0102 |
| `Q4_K` (GGML base) | 4.50 | 22.12 | 0.99702 | 0.0774 | 0.1003 | 0.1069 |
| `UQ4_BF` | 4.50 | 20.95 | 0.99603 | 0.0894 | 0.1444 | 0.1480 |
| `UMX4_H` (`4/6` + FWHT) | **4.25** | 20.32 | 0.99501 | 0.0999 | **0.0864** | **0.0901** |
| **`U_PROG24_F` (Full 4b)** | **4.25** | **21.09** | 0.99580 | 0.0915 | **0.0655** | **0.0697** |
| `U_SPQ3` (3b + 64 BF16) | **3.75** | 15.84 | 0.98700 | 0.1612 | **0.0966** | 0.2064 |
| `U_DTQ34` (9-level Tern) | 3.60 | 13.78 | 0.98084 | 0.2065 | 0.5905 | 0.5352 |
| `U3_BP` (Lloyd-Max) | 3.25 | 14.87 | 0.98478 | 0.1739 | 0.1654 | 0.1616 |
| `U3_TMAC` (Linear 3b) | 3.25 | 14.24 | 0.98242 | 0.1893 | 0.1471 | 0.1580 |
| `U4D_LAT` (4D VQ) | 2.25 | 9.89 | 0.95191 | 0.3067 | 0.3108 | 0.3082 |
| `U_PROG24_D` (Draft 2b) | 2.25 | 8.88 | 0.93586 | 0.3585 | 0.2720 | 0.2930 |
| `U_TQ16` (Ternary) | 1.80 | 7.38 | 0.89759 | 0.4419 | 0.7039 | 0.6778 |

**Quality Insights:**
- **Hadamard rotation (`FWHT_32`) dominates on realistic heavy-tailed LLM matrices:** Without FWHT, `UQ4_BF` degrades from `0.0894` -> `0.1444` RelL2 under outliers, whereas `U_PROG24_F` (`4.25 bpw`) drops LLM-Outlier RelL2 to **`0.0655`** (**35% lower error than GGML `Q4_K`**!) and Sparse-FFN RelL2 to **`0.0697`**.
- **Outlier rescue (`U_SPQ3`) shines specifically on weight-outlier matrices (`0.0966` < `Q4_K`'s `0.1003`)**, while `UMX4_H` (`0.0864` / `0.0901`) wins uniformly across both weight outliers and sparse FFN channels.

### 3.2 Part B — GPU Kernel Roofline Across Real LLM Shapes (`Adreno X2-90`)

> Note: Online `FWHT_32(x)` overhead was measured at `0.0497 ms` (`4096`), `0.0292 ms` (`4096`), and `0.1400 ms` (`6144`) in the final pass (and `0.0264–0.0354 ms` in the pre-tuning pass) and is **amortized once per layer norm** across Q/K/V and Gate/Up projections.

| Kernel | bpw | `[4096x4096]` ms (Speedup) | `[14336x4096]` ms (Speedup) | `[14336x6144]` >LLC ms | GB/s (% Peak) | **GW/s** | **Speedup vs `Q4_K SoA`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q4_K SoA` (best k=1/2) | 5.00 | 0.131 (1.00x) | 0.402 (1.00x) | 0.747 (k=2) | 73.8 (32.4%) | 117.90 | 1.00x |
| `UQ4_BF (scalar)` | 4.50 | 0.112 (1.17x) | **0.341 (1.18x)** | 0.659 | 75.3 (33.0%) | 133.61 | 1.13x |
| `UQ4_BF (vec4-128b)` | 4.50 | **0.095 (1.38x)** | 0.531 (0.76x) | 0.659 | 75.3 (33.0%) | 133.61 | 1.13x |
| `UMX4_H (SMEM-LUT)` | 4.25 | 0.213 (0.62x) | 0.798 (0.50x) | 1.009 | 46.5 (20.4%) | 87.33 | 0.74x |
| `UMX4_H (Arith)` | 4.25 | 0.121 (1.08x) | 0.631 (0.64x) | 0.838 | 55.9 (24.5%) | 105.05 | 0.89x |
| `U3_BP (Lloyd-Max)` | 3.25 | 0.112 (1.17x) | 0.459 (0.87x) | 0.568 | 63.2 (27.7%) | 155.15 | 1.32x |
| **`U3_TMAC (Reg-LUT)`** | 3.25 | 0.114 (1.15x) | 0.409 (0.98x) | **0.461** | 77.8 (34.1%) | 191.10 | **1.62x** |
| `U4D_LAT (4D-VQ)` | 2.25 | 0.333 (0.40x) | 1.207 (0.33x) | 1.689 | 14.7 (6.5%) | 52.15 | 0.44x |
| **`U_PROG24 Draft B=1`** | 2.25 | **0.064 (2.07x)** | 0.525 (0.76x) | **0.241** | **103.3 (45.3%)** | **366.21** | **3.11x** |
| **`U_PROG24 Full B=1`** | 4.25 | **0.093 (1.41x)** | 0.530 (0.76x) | **0.434** | **108.0 (47.4%)** | **202.87** | **1.72x** |
| **`U_PROG24 Verify B=4`** | 4.25 | 0.230 (2.28x/tok) | 1.136 (1.41x/tok) | 1.049 | 44.9 (19.7%) | **335.87** | **2.85x eff/tok** |
| `U_TQ16 (SMEM-LUT)` | 1.80 | 0.153 (0.86x) | 0.589 (0.68x) | 0.665 | 30.0 (13.2%) | 132.48 | 1.12x |
| **`U_TQ16 (MulShift)`** | 1.80 | 0.111 (1.18x) | 0.605 (0.66x) | **0.449** | 44.5 (19.5%) | 196.31 | **1.67x** |
| `U_DTQ34 (9-lvl)` | 3.61 | 0.244 (0.54x) | 0.858 (0.47x) | 1.106 | 36.0 (15.8%) | 79.64 | 0.68x |
| **`U_SPQ3 (Outlier)`** | 3.58–3.75 | **0.096 (1.36x)** | 0.446 (0.90x) | **0.344** | **114.9 (50.4%)** | **255.91** | **2.17x** |

### 3.3 Part C — Self-Speculative `U_PROG24` (`K=3` Drafts) on `[14336x6144]`

Using actual measured primitives (`Q4_K SoA = 0.747 ms`, `UQ4_BF = 0.659 ms`, `Draft B=1 = 0.241 ms`, `Verify B=4 = 1.049 ms`, total cycle `1.771 ms`):

| Draft Acceptance ($\alpha$) | $E[\text{tokens}] = \sum_{i=0}^{3} \alpha^i$ | Effective ms/tok | Speedup vs `Q4_K SoA` | Speedup vs `UQ4_BF` |
| --- | ---: | ---: | ---: | ---: |
| $\alpha = 0.65$ | 2.35 | 0.754 ms | 0.99x | 0.87x |
| $\alpha = 0.75$ | 2.73 | 0.648 ms | **1.15x** | **1.02x** |
| $\alpha = 0.85$ | 3.19 | **0.556 ms** | **1.34x** | **1.19x** |

*(Note: tuning `gemv_uprog24_verify_kernel` from Row-Quad to register-light Row-Pair cut `Verify B=4` from `2.086 ms` -> `1.049 ms`, flipping self-speculation from `0.50x` to `1.15x–1.34x`!)*

### 3.4 Part D — `KV_Q4_H` Flash-Decoding vs `F16` & `Q8_0` (`n_heads=32, n_kv_heads=8, head_dim=128`)

| Context | Format | Latency (ms) | KV Memory | Speedup vs `F16` |
| --- | --- | ---: | ---: | ---: |
| `ctx=2048` | `F16` (baseline) | 2.426 ms | 8.00 MiB | 1.00x |
| `ctx=2048` | `Q8_0` (baseline) | 2.373 ms | 4.50 MiB | 1.02x |
| `ctx=2048` | `KV_Q4_H` (1-plane, unsplit) | 2.451 ms | **2.12 MiB** | 0.99x |
| **`ctx=2048`** | **`KV_Q4_H` (16-split Flash-Decoding)** | **0.575 ms** | **2.12 MiB** | **4.22x** |
| `ctx=8192` | `F16` (baseline) | 10.012 ms | 32.00 MiB | 1.00x |
| `ctx=8192` | `Q8_0` (baseline) | 9.943 ms | 18.00 MiB | 1.01x |
| `ctx=8192` | `KV_Q4_H` (1-plane, unsplit) | 10.180 ms | **8.50 MiB** | 0.98x |
| **`ctx=8192`** | **`KV_Q4_H` (16-split Flash-Decoding)** | **1.648 ms** | **8.50 MiB** | **6.07x** |

### 3.5 Candid Root-Cause Analysis: What Won & What Hit Hardware Limits

1. **Why Shared Memory LUTs Lost (`UMX4_H`, `U_TQ16`, `U4D_LAT`)**:  
   All 64 threads in an Adreno X2-90 subgroup hitting a 16/64/256-entry `Shared` array simultaneously serialize on LDS/SMEM bank conflicts. Replacing `Shared` LUTs with **pure register arithmetic** improved `UMX4_H` (`1.009 -> 0.838 ms`) and `U_TQ16 MulShift` (`0.665 -> 0.449 ms`, `1.67x`), while `U3_TMAC` kept its 8-entry LUT strictly in **registers** (`1.62x`).
2. **Why Non-Uniform `plane_shuffle` Failed DX12**:  
   DX12/HLSL `WaveReadLaneAt` requires a wave-uniform lane index; non-uniform per-lane E2M1 nibbles returned incorrect reads, confirming that register-file LUTs via `plane_shuffle` are unsafe as a portable `wgpu` primitive.
3. **Why Register Pressure Matters on Multi-Batch Decode**:  
   `gemv_uprog24_verify_kernel` originally spilled registers at `B=4` (`2.086 ms` in Row-Quad). Switching to **Row-Pair (`2 rows/plane`) + sequential 16-element halves** cut latency in half to `1.049 ms` (`2.85x eff/tok`).
4. **Why Unsplit Decode Attention Was Latency-Bound**:  
   Launching only `n_heads = 32` workgroups left most GPU CUs idle while each workgroup chased `8192` dependent DRAM steps (`~10 ms` regardless of `F16`, `Q8_0`, or `4-bit`). Adding **16-split Flash-Decoding** (`512` concurrent workgroups) unlocked a **`6.07x` speedup** (`1.648 ms`).

---

## Part 4 — Production Integration & Cross-Platform Validation

1. **Production Tiering (`.dubu-shard` + `dubu-kv`):**  
   `U_PROG24` (4.25 bpw, zero-extra-VRAM self-speculative drafting), `UQ4_BF` (4.50 bpw), `U_SPQ3` (3.58–3.75 bpw), `U3_TMAC` (3.25 bpw), and split-K `KV_Q4_H` (`flash_attention_kv_q4h_split` in [`attention.rs`](../../crates/dubu-kernels/src/attention.rs)) are integrated across [`dubu-core`](../../crates/dubu-core/src/uma_quant.rs), [`dubu-kv`](../../crates/dubu-kv/src/lib.rs), and [`dubu-models`](../../crates/dubu-models/src/weights.rs).
2. **Cross-Platform Validation Targets:**  
   Re-run `dubu --backend hip bench --quant-lab --iters 30` on **AMD Strix Halo (`gfx1151`, 32 MiB MALL)** and `dubu --backend metal-native bench --quant-lab --iters 30` on **Apple M4/Max** to calibrate `U_PROG24`/`U_SPQ3` `ksplit` and `n_splits` per hardware profile.

---

## Part 5 — Quality-Preserving Compression & Budget-Constrained Pipeline

Building on 2025–2026 scaling laws and anti-collapse guidelines, `dubu-core`, `dubu-bench`, and `dubu-cli` now implement the following offline quantization, memory-budgeting, and validation optimizations without changing `.dubu-shard` wire layouts or GPU kernels:

1. **Higher-Precision Offline Quantizers (`crates/dubu-core/src/uma_quant.rs`):**
   - **Dense `UE5M3` Scale Search (`search_best_ue5m3_byte`):** Replaces sparse 5-point probing with exhaustive small-span search or 16-point coarse scan + local neighborhood polish across `[lo-2 .. hi+2]`.
   - **Exact Diagonal-Hessian FWHT-32 Coordinate Descent (`refine_fwht_block32_with_imatrix`):** Exploits $H_{jk}^2 = 1/32$ to compute exact activation-weighted $\Delta E = 2\delta g_k + \delta^2 \bar{d}$ coordinate moves in `U_PROG24`, `U3_TMAC`, `U3_TMAC_64`, and `U2_TMAC` when `--imatrix` is provided.
   - **Imatrix-Aware Asymmetric `(scale, min)` Clipping & WLS (`quantize_uq4_bf_with_imatrix`):** Searches range clipping ratios (`1.00..0.78`) around the importance-weighted block mean followed by 2x2 weighted least squares fitting before BF16 packing.
   - **Expanded `4/6` + `FOCUS` Scale Search (`quantize_umx4_h_with_imatrix`) & Imatrix Outlier Ranking (`quantize_uspq3_with_imatrix`):** Searches `{6.0, 5.5, 5.0, 4.5, 4.0, 3.5}` plus ±1 `UE5M3` neighbors for `UMX4_H`, and ranks `U_SPQ3` sparse BF16 rescue slots by `imp[c] * w^2`.
2. **Budget-Constrained Mixed-Precision Knapsack Planner (`crates/dubu-core/src/budget.rs`):**
   - Run `dubu quantize -i <model> --recipe budget --budget-gb <GB> --workload <reasoning|code|json-tools|general|knowledge> [--ctx <N>] [--batch <B>] [--d-over-n <ratio>] [--analyze]`.
   - Protects `lm_head`, `token_embd`, indexers, `attn_k/v/o`, shared experts, dense lead layers, and early/late/periodic-3rd `ffn_down` super-weights while solving marginal distortion per saved byte across `Q8_0 -> U_PROG24 -> U3_TMAC -> U3_TMAC_64` (enforcing a 3-bit `U3_TMAC_64` floor with no 2-bit `U2_TMAC` degradation).
   - Co-optimizes `Q8_0` vs `Q4_H` KV cache against the `~4.2 GiB` (`WEIGHT_EVICTION_THRESHOLD_BYTES`) boundary and surfaces workload/overtraining (`D/N > 1000`) advisories.
3. **Anti-Collapse Evaluation Gates & Memory-Matched Pareto (`crates/dubu-bench/`):**
   - `dubu eval compare --preset prod-4bit` enforces `<= +1.5%` overall PPL, `<= +2.0%` worst single-domain PPL, `KLD P95 <= 0.15`, `KLD P99 <= 0.30`, and `<= 1.0 pp` drops on `json_schema` and `tool_call`, emitting symptom-guided `RemediationAdvice` diagnostics when gates fail.
   - `dubu eval frontier --include-kv` evaluates Pareto optimality against total resident memory (weights + KV cache + scratch).

## Hard-Roof Setup Profiles & Multi-Host Benchmarks (2026-12-14..16)

### Hard-Roof Budget Schema & Runtime Fixes

- **Profile naming (`catalog/profiles/*.json`)**: Replaced machine-specific reserve names with 10 LLM hard-roof memory profiles (`limit_gib` in GiB): `20gb`, `28gb`, `42gb`, `56gb` (merged 64 GB laptop/workstation tier), `84gb`, `100gb`, `180gb`, `200gb-2node` (`[100,100]`), `400gb-4node` (`[100,100,100,100]`), and `480gb`.
- **Quantization floor & unquantized rule**: No general 2-bit quantizations (`U2_TMAC`, `Q2_K`, `IQ2_*`, `IQ1_*`) and no `IQ3_XXS` in `QuantRecipe::Budget` (`crates/dubu-core/src/budget.rs`), except the dedicated DeepSeek-V4.1-Flash 2-node recipe (`deepseek41-2node-hq`, using `U2_TMAC` gate/up + `U3_TMAC_64` down + `Q8_0` dense/attention/shared/indexer/mHC + SSD-offloaded `F8_E4M3`+`F8_E8M0` Engram in `engram.dubu-shard`). Unquantized (`BF16`) is kept only where both memory and speed remain practical (so impractical dense `Inkling-2-Mini-BF16` at `1.60 tok/s` is excluded in favor of `Q8_0`); `lazy_table` SSD offload (`--ssd-offload ssd`) is enabled without a cap on Engram/PLE tables where decode throughput holds.
- **Planner & runtime hardening (`crates/dubu-core/src/budget.rs`, `crates/dubu-models/`, `crates/dubu-cli/src/quantize.rs`, `crates/dubu-gguf/src/reader.rs`)**:
  - `dubu quantize --recipe budget --budget-gb <N>` treats `<N>` directly as the LLM hard roof (no hidden OS reserve subtraction).
  - MoE 3D expert tensors (`spec.count > 1 || _exps.`) filter out 2D-only `U3_TMAC` (selecting `U3_TMAC_64 | U_PROG24 | Q8_0`), `ffn_gate_exps`/`ffn_up_exps` pairs stay dtype-matched per layer, and `TokenEmbedding` stays locked to `Q8_0`.
  - Packed `DType::Q5_1` MoE tensors (`Qwen3.8-Flash-Next-UD-Q4_K_XL`) route through parallel `Q8_0_SoA` requantization (`crates/dubu-models/src/arch/mod.rs`), enabling clean `100gb` 1-node (`87.35 GiB`) and `PP2` runs.
  - Metadata-only GGUF split shard headers (`tensor_count == 0`, e.g., shard 1 of 4/5/7 in Unsloth splits) set `data_offset = c.pos` without corrupting alignment (`crates/dubu-gguf/src/reader.rs`).
  - Streaming 2D TP quantizer (`write_streaming_host_2d` in `crates/dubu-cli/src/quantize.rs`) slices `BF16` and `Q8_0` column-wise on `shard_axis = Some(1)`, fixing `MiniMax-M3.1-Flash` dense layer `ffn_down.weight` TP2 sharding (`PPL 7.06M -> 53.84`, `84.6%` behavioral).

### Kept Profile Matrix Across the 8 Target Models

| Hard-Roof Profile | Nodes (`limit_gib`) | Kept Generation Models & Primary Quants | Notes |
| --- | --- | --- | --- |
| `20gb` | 1 (`[20]`) | `inkling-2-mini` (`UD-Q4_K_M` GGUF lock / `inkling2-mini-20gb` Dubu shard) | `inkling2-mini-20gb` (`14.85 GiB` resident) required for 24 GiB M4 UMA; `gemma-4-31b IQ4_NL` disqualified (`55.38 GiB` F16 bloat on HIP, OOM on M4) and `qwen4-35b-a3b` removed after 24 GiB M4 swap thrashing |
| `28gb` | 1 (`[28]`) | `gemma-4-31b` (`Q4_K_M`), `inkling-2-mini` (`UD-Q4_K_M` / `inkling2-mini-28gb`), `qwen4-35b-a3b` (`UD-Q4_K_XL` / `qwen4-28gb` + SSD `lazy_table`) | `gemma-4-31b` `Q4_K_M` (`105.1`/`7.78 tok/s`, `90.6%`) beats `Q5_K_M` (`wgpu` hang, 9.4x slower HIP prefill); `inkling2-mini-28gb` (`22.45 GiB`) beats `UD-Q4_K_M` (`25.90 GiB`); `UD-Q4_K_M` `Qwen4` fails (`IQ4_XS` unsupported) |
| `42gb` | 1 (`[42]`) | `gemma-4-31b` (`Q8_0`), `inkling-2-mini` (`Q8_0`), `qwen4-35b-a3b` (`Q8_0` + SSD `lazy_table`) | `Q8_0` baseline for all three sub-40B models |
| `56gb` | 1 (`[56]`) | `gemma-4-31b` (`Q8_0`, 64K ctx), `inkling-2-mini` (`Q8_0`, 64K ctx), `qwen4-35b-a3b` (`Q8_0` + SSD `lazy_table`, 64K ctx) | Merged `mac-64gb` + `uma-56gb`; `Inkling-2-Mini-BF16` excluded (`1.60 tok/s`) |
| `84gb` | 1 (`[84]`) | `gemma-4-31b` (`BF16`), `inkling-2-mini` (`Q8_0`), `qwen4-35b-a3b` (`BF16` + SSD `lazy_table`) | Single-node 96 GB class (`qwen3-8-flash-next` moved to `100gb` after measuring `87.35 GiB` resident GPU weights) |
| `100gb` | 1 (`[100]`) | Adds `qwen3-8-flash-next` (`UD-Q4_K_XL` + SSD `lazy_table`, `87.35 GiB`), `hy4-flash` (`Q4_K_M_MTP_Q8_0` + SSD Engram) | Single-node 128 GB Strix Halo class |
| `180gb` | 1 (`[180]`) | Adds `qwen3-8-flash-next` (`Q8_0` + SSD `lazy_table`), `hy4-flash` (`Q8_0` + SSD Engram) | `ernie-5-5-flash` removed (OOM / ROCm page fault `exit 139`, non-target) |
| `200gb-2node` | 2 (`[100,100]`) | Adds `minimax-m3-1-flash` (`UD-Q3_K_XL` / `m31-1m-hq` TP2), `deepseek-4-1-flash` (`deepseek41-2node-hq` TP2 + `188.83 GiB` SSD Engram), `qwen3-8-flash-next` (`UD-Q4_K_XL` PP2 or `Q8_0`) | Strix Halo TP2/PP2 dual-node over USB4-RDMA |
| `400gb-4node` | 4 (`[100,100,100,100]`) | Adds `minimax-m3-1-flash` (`UD-Q8_K_XL`), `deepseek-4-1-flash` (`UD-Q8_K_XL`), `qwen3-8-flash-next` (`BF16`), `inkling-2-small` (`Q8_0`) | Strix Halo 4-node cluster |
| `480gb` | 1 (`[480]`) | `BF16` for sub-180B dense/MoE + `minimax-m3-1-flash` (`UD-Q8_K_XL`), `deepseek-4-1-flash` (`UD-Q8_K_XL`), `inkling-2-small` (`UD-Q8_K_XL`) | Single-node 512 GB class |

### Empirical Cross-Host Benchmarks (2026-12-14: `win01`, `mac01`, `gpu01`, `gpu02`)

Eval settings: `dubu-engine-native` (`wgpu` on Qualcomm Adreno X2-90 `win01`, `metal-native` on 24 GiB Apple M4 `mac01`, `rocm-hip` on AMD Radeon 8060S `gpu01`/`gpu02`), `--ctx 4096 --kv-dtype q8_0 --decode-tokens 32`, `PPL`/`KLD` vs `Q8_0` reference logits on `gpu01`.

#### 1. `Inkling-2-Mini` (`dubu-shard` vs Unsloth GGUF)

| Host / Variant | Weights + KV + Scratch (bpw) | Prefill 512 | Decode 512 | PPL | KLD Mean (vs Q8_0) | Behavioral |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `mac01` `UD-Q4_K_M.gguf` | Requests `25.41 GiB` (`24.95 GiB` weights) | - | - | - | - | Rejected by M4 UMA admission (`> 20.40 GiB`) |
| `mac01` `dubu-20gb` (`.dubu-shard`) | `14718 + 432 + 58 MiB` (`14.85 GiB`, `4.78 bpw`) | `22.8 tok/s` | `7.50 tok/s` | `10.0777` | - | Zero swap on 24 GiB M4 |
| `win01` `Q8_0.gguf` | `26520 + 576 + 109 MiB` (`26.57 GiB`, `8.61 bpw`) | `43.4 tok/s` | `7.81 tok/s` | `9.3363` | - | Baseline |
| `win01` `UD-Q4_K_M.gguf` | `25550 + 576 + 109 MiB` (`25.62 GiB`, `8.29 bpw`) | `42.9 tok/s` | `7.94 tok/s` | `9.6580` | - | Larger & slower prefill than `dubu-28gb` |
| `win01` `dubu-28gb` (`Q8_0+U_PROG24`) | `22984 + 576 + 109 MiB` (`23.11 GiB`, `7.46 bpw`) | `50.4 tok/s` | `7.68 tok/s` | `9.4433` | - | Beats `UD-Q4_K_M` on size, prefill & PPL |
| `win01` `dubu-20gb` (`.dubu-shard`) | `14718 + 576 + 109 MiB` (`15.04 GiB`, `4.78 bpw`) | `22.8 tok/s` | `7.41 tok/s` | `10.3166` | - | Fits `20gb` hard roof |
| `gpu01` `Q8_0.gguf` | `26520 + 768 + 1220 MiB` (`27.84 GiB`, `8.61 bpw`) | `44.1 tok/s` | `7.91 tok/s` | `9.6780` | `ref` | `34.4%` (`11/32`, `6.25%` degen) |
| `gpu01` `UD-Q4_K_M.gguf` | `25550 + 768 + 1220 MiB` (`26.89 GiB`, `8.29 bpw`) | `40.0 tok/s` | `7.88 tok/s` | `9.5423` | `0.020526` | `34.6%` (`9/26`, `0%` degen) |
| `gpu01` `dubu-28gb` (`Q8_0+U_PROG24`) | `22984 + 768 + 1220 MiB` (`24.39 GiB`, `7.46 bpw`) | `56.7 tok/s` | `8.06 tok/s` | `9.5205` | `0.034157` | `38.5%` (`10/26`, `0%` degen, beats `Q8_0` & `UD-Q4_K_M`) |
| `gpu01` `dubu-20gb` (`.dubu-shard`) | `14718 + 768 + 1220 MiB` (`16.31 GiB`, `4.78 bpw`) | `110.2 tok/s` | `8.30 tok/s` | `10.5275` | `0.079966` | `34.6%` (`9/26`, 2.75x prefill vs `UD-Q4_K_M`, beats Dec 13 `Q5_K_M` PPL `10.9304`) |

#### 2. `Gemma-4-31B-it` (`Q4_K_M` vs `UD-Q4_K_XL` vs `Q5_K_M` vs `Q8_0`)

| Host / Variant | Weights + KV + Scratch (bpw) | Prefill 512 | Decode 512 | PPL | KLD Mean (vs Q8_0) | Behavioral / RULER |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `mac01` `Q4_K_M` | `19.26 GiB` weights | - | - | - | - | Swapped `9.18 GiB` on 24 GiB M4 (stopped; `> 20gb`) |
| `win01` `Q4_K_M` | `19259 + 2180 + 274 MiB` (`21.20 GiB`, `4.09 bpw`) | `27.6 tok/s` | `5.22 tok/s` | `27.4848` | - | `90.6%` (`29/32`), `RULER 100%` |
| `win01` `UD-Q4_K_XL` | `19736 + 2180 + 274 MiB` (`21.67 GiB`, `4.19 bpw`) | `10.6 tok/s` | `5.07 tok/s` | `32.3119` | - | 2.6x slower prefill & higher PPL than `Q4_K_M` |
| `win01` `Q5_K_M` | `22440 MiB` weights | - | - | - | - | Failed (`cubecl_wgpu` device lost even at `--max-batch 128`) |
| `gpu01` `Q8_0` | `31207 + 2600 + 3181 MiB` (`36.12 GiB`, `6.63 bpw`) | `141.4 tok/s` | `6.13 tok/s` | `24.9340` | `ref` | `90.6%` (`29/32`), `RULER 100%` |
| `gpu01` `Q5_K_M` | `22440 + 2600 + 3181 MiB` (`27.56 GiB`, `4.77 bpw`) | `11.2 tok/s` | `6.18 tok/s` | `25.3593` | `0.131645` | `88.5%` (`23/26`), `RULER 100%` (slow untiled prefill) |
| `gpu01` `UD-Q4_K_XL` | `19736 + 2600 + 3181 MiB` (`24.92 GiB`, `4.19 bpw`) | `54.5 tok/s` | `6.86 tok/s` | `27.2838` | `0.241168` | `88.5%` (`23/26`), `RULER 100%` (1.9x slower prefill vs `Q4_K_M`) |
| `gpu01` `Q4_K_M` | `19259 + 2600 + 3181 MiB` (`24.45 GiB`, `4.09 bpw`) | `105.1 tok/s` | `7.78 tok/s` | `27.5186` | `0.309671` | `90.6%` (`29/32`), `RULER 100%` (recommended `28gb` winner) |

#### 3. `Qwen4-35B-A3B` (`gpu01` + `win01`, SSD Engram vs Resident)

| Host / Variant | Weights + KV + Scratch (bpw) | Prefill 512 | Decode 512 | PPL | Behavioral / RULER |
| --- | --- | ---: | ---: | ---: | --- |
| `gpu01` `Q8_0` (`--ssd-offload ssd`) | `36484 + 66 + 3163 MiB` (`38.78 GiB`, `9.01 bpw`) | `642.5 tok/s` | `37.62 tok/s` | `4.2833` | `57.7%`, `RULER 100%` |
| `gpu01` `dubu-28gb` (`--ssd-offload ssd`) | `25895 + 66 + 3163 MiB` (`28.44 GiB`, `6.39 bpw`) | `439.4 tok/s` | `29.55 tok/s` | `4.2491` | `53.8%`, `RULER 100%` (beats `UD-Q4_K_XL` prefill 4.1x & decode +21%) |
| `gpu01` `UD-Q4_K_XL` (`ssd` vs resident) | `24322 + 66 + 3163 MiB` (`26.90 GiB`, `6.00 bpw`) | `106.9` (`106.8`) | `24.34` (`24.39`) | `4.2189` (`4.2221`) | `50.0%`, `RULER 100%`; zero decode penalty from SSD offload |
| `win01` `dubu-20gb` (`--ssd-offload ssd`) | `18178 + 55 + 270 MiB` (`18.07 GiB`, `4.49 bpw`) | `115.7 tok/s` | `29.61 tok/s` | `4.1903` | Fast on Adreno WGPU, but swaps/times out on 24 GiB M4 (dropped from `20gb`) |

#### 4. Verified Two-Node GPU Runs (`gpu01` + `gpu02` over USB4-RDMA, 2026-12-15..16)

| Model / Variant / Mode | Memory (Weights / Resident) | Prefill (`@512` / `@2048`) | Decode (`@512` / `@2048`) | PPL | Behavioral / RULER / Degen |
| --- | --- | ---: | ---: | ---: | --- |
| `Qwen3.8-Flash-Next-UD-Q4_K_XL` (`PP2`, `--ssd-offload ssd`) | `43.79 + 43.57 GiB` weights (`46.40 GiB` head resident) | `57.7 / 74.1 tok/s` | `1.99 / 10.17 tok/s` | `3.8014` | `19.2%` overall, `33.3%` RULER (`2/6`), `0.00%` degen |
| `Qwen3.8-Flash-Next-UD-Q4_K_XL` (`1-node` on `gpu02`) | `87.35 GiB` weights (`90.00 GiB` resident; fits `100gb`) | `61.0 / 63.7 tok/s` | `3.64 / 12.15 tok/s` | `3.7929` | `19.2%` overall, `33.3%` RULER (`2/6`), `0.00%` degen |
| `MiniMax-M3.1-Flash` (`m31-1m-hq` + imatrix, `TP2`, `KV_Q4_H`) | `89.40 GiB` weights/node (`93.83 GiB` resident/node) | `151.6 / 155.1 tok/s` | `11.37 / 10.10 tok/s` | `53.8418` | `84.6%` overall (`22/26`), `83.3%` RULER (`5/6`), `0.00%` degen |
| `DeepSeek-V4.1-Flash-1214` (`deepseek41-2node-hq`, `TP2` + SSD Engram, `KV_Q8_0`) | `85.83 GiB` weights/node (`89.07 GiB` resident/node) + `188.83 GiB` SSD `engram.dubu-shard` | `123.5 / 57.9 tok/s` | `4.11 / 4.06 tok/s` | `4.5947` | `23.1%` overall (`chat_template` null fallback), `66.7%` RULER (`4/6`), `3.85%` degen |

#### 5. Large-Model Single/Multi-Node Reference (`gpu01` + `gpu02`, Dec 13)

- **`hy4-flash` (`Q4_K_M` TP2 with SSD Engram offload, `gpu01+gpu02`, Dec 13)**: `52.881 GiB`, `11.05 tok/s`, `PPL 14.3374`, `HumanEval+ 90%`.
- **`ernie-5-5-flash`**: Removed after `MXFP4-BF16` OOMed (`exit 137`) and `ernie55-2node-hq` hit ROCm page fault (`exit 139`).

---

### `.dubu-shard` v3: Unified Offset-Binary Row-Quad Ladder & SSD Co-Design (Dec 16)

`.dubu-shard` v3 preserves full v2 reader backward compatibility while extending tensor headers with `StorageTier` classification and 4096-byte (`SHARD_SSD_ALIGN`) alignment on SSD-tierable cold experts, progressive LSB refinement slices, and KV/Engram/PLE blocks (`SHARD_HEADER_ALIGN` remains 64 B for resident UMA tensors).

#### 1. Canonical Format Ladder (Row-Quad 4×32 `vec4<u32>` Planar SoA + UE5M3 Scales)

Every canonical integer format eliminates `v_mul_lo_u32` via offset-binary SWAR unpacking (`0`-SMEM LUTs, wave-uniform `plane_shuffle_xor` reductions) and exposes both decode (`B=1..8`, `dp4a`/`Q8_1_BlockSum` or bitwise `u8 -> f16` FMA on backends without HW `dp4a`) and prefill (`B>=32`, tiled GEMM / Metal 4 `cooperative_tensor` on Apple M5+):

| Format | Effective bpw | Row-Quad Layout | Progressive / Prefix Views | Role |
| --- | --- | --- | --- | --- |
| `U2_I8_64` | `2.125` | `2×vec4<u32>` + UE5M3/64 | — | Ultra-compact cold MoE tail |
| `U2_I8` | `2.250` | `2×vec4<u32>` + UE5M3/32 | — | Default cold MoE tail / 2b base |
| `U_XSH_TCQ` *(Hyp.)* | `3.250` | Sliding trellis word + UE5M3/32 | Non-progressive | Quant Lab XOR-shift trellis hypothesis |
| `U3_SLICED` | `3.250` | `2×vec4<u32>` (`b2`) + `1×vec4<u32>` (`b1`) + UE5M3/32 | `2b` (`2.25`) + `1b` | Primary 3-bit MoE tier |
| `U_SPQ3_LDLQ` | `3.375–3.50` | `U3_SLICED` + `u16\|bf16` sorted outlier table | `2b` / `3b` + sparse delta | Residual-outlier MoE / dense shield |
| `U_PROG24` | `4.250` | `2×vec4<u32>` (`hi`) + `2×vec4<u32>` (`lo`) + UE5M3/32 | `2b` (`2.25`) + `2b` | Primary 4-bit prod tier (0-mul SWAR) |
| `U_RES24` | `4.500` | Independent `2b` base (+ `s_base`) + `2b` residual (+ `s_res`) | `2.25` / `4.50` decoupled | High-fidelity 2b draft + 4b verify |
| `U_PROG45` | `5.250` | `4×vec4<u32>` (`b4`) + `1×vec4<u32>` (`b1`) + UE5M3/32 | `4b` (`4.25`) + `1b` | Prefill +1b SSD refine & hot shield |
| `U_PROG46` | `6.250` | `4×vec4<u32>` (`b4`) + `2×vec4<u32>` (`b2`) + UE5M3/32 | `4b` / `5b` / `6b` | High-precision dense / attention |
| `U8_H` | `8.250` | `8×vec4<u32>` (`i8`) + UE5M3/32 | — | Near-lossless & MLA `c_KV` protection |

#### 2. Calibration, Kernel, Speculation, KV, and SSD Co-Design Upgrades

- **Second-order calibration & mixed precision (`dubu quantize --recipe v3-ladder --block-ldlq`)**: Adds `HessianMatrix` rotation (`rotate_fwht32`), `UpperLdlFactor`, `BlockLDLQ` error feedback, E2E-QP scale recovery, token-count-adaptive Tikhonov damping for cold MoE experts, recurrent `LockedF32` protection, Kumar/QiD scaling-law degradation estimation, expert-mass KLD knapsack, and `stratified_calibration_corpus()` in `dubu-bench`.
- **Decode & Prefill kernel fusion**: SWAR zero-mul `U_PROG24`, `fwht_rows_block32_q8_1_blocksum`, `fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum`, `MoESpecBudgetConfig` / `prune_moe_batch_to_expert_budget` (`EngineConfig::moe_spec_expert_budget` & `GenerateParams::moe_spec_expert_budget`), plus `moe_forward_u3_sliced` and `moe_forward_u2_i8`.
- **Asymmetric KV & MLA safety**: Added `KvDType::K4V3H` (`13 u32/128` V stride) and `KvDType::K4V2H` (`9 u32/128` V stride) using fixed Gaussian Lloyd-Max centroids without QJL. Single-latent MLA layers (`kv_tied_k_v && n_kv_heads == 1`) automatically promote to `Q8_0` via `effective_layer_kv_dtype()`.
- **SSD tiering primitives (`dubu_core::ssd`)**: Exact `B*(Δbpw)` prefill refinement crossover (`compute_ssd_refinement_crossover_batch` / `should_stream_ssd_refinement`), generation-tagged 4 KiB-aligned `FixedBufferPool`, `AsyncBlockStore`, `CrossLayerRouterPredictor`, and 3-tier Clock-LFU `ColdExpertSsdTier`.

#### 3. Verbatim WIN01 Quant Lab Measurements (`Adreno X2-90`, `wgpu`, `--iters 10`, Dec 16)

Host: Windows / `aarch64`, `Qualcomm(R) Adreno(TM) X2-90 GPU` (`wgpu`, Wave64, `FP16 shader ALU: false`, `Native DP4A: false`, `Peak est. BW: 228.0 GB/s`, `48.0 GiB` single-channel SMBIOS topology).

- **Synthetic Reconstruction SQNR (`[256 × 1024]`, Gaussian vs `0.3% × 25×` Outlier)**:
  - `U2_I8_64` (`2.125 bpw`): `9.46 dB` Gauss / `10.71 dB` Outlier
  - `U2_I8` (`2.250 bpw`): `9.67 dB` Gauss / `12.49 dB` Outlier
  - `U_XSH_TCQ` *(Hyp., `3.250 bpw`)*: `14.44 dB` Gauss / `15.64 dB` Outlier
  - `U3_SLICED` (`2.250 -> 3.250 bpw`): `9.13 -> 15.26 dB` Gauss / `11.99 -> 18.05 dB` Outlier
  - `U_SPQ3_LDLQ` (`3.375 bpw`): `16.54 dB` Gauss / `19.09 dB` Outlier
  - `U_PROG24` (`2.250 -> 4.250 bpw`): `8.81 -> 21.19 dB` Gauss / `12.00 -> 23.99 dB` Outlier
  - `U_RES24` (`2.250 -> 4.500 bpw`): `9.21 -> 21.07 dB` Gauss / `9.63 -> 22.78 dB` Outlier
  - `U_PROG45` (`4.250 -> 5.250 bpw`): `20.84 -> 27.18 dB` Gauss / `23.60 -> 29.91 dB` Outlier
  - `U_PROG46` (`4.250 -> 5.250 -> 6.250 bpw`): `20.73 -> 26.83 -> 33.13 dB` Gauss / `23.47 -> 29.55 -> 35.86 dB` Outlier
  - `U8_H` (`8.250 bpw`): `44.89 dB` Gauss / `47.61 dB` Outlier
- **Live `wgpu` Decode GEMV (`[4096 × 4096]`, `B=1`) & Prefill GEMM (`[1024 × 1024]`, `B=64`)**:
  - `GEMV B=1`: `U2_I8_64` `0.104 ms` (`43.1 GB/s`), `U2_I8` `0.111 ms` (`42.6 GB/s`), `U3_SLICED` `0.221 ms` (`30.9 GB/s`), `U_SPQ3_LDLQ` `0.138 ms` (`51.5 GB/s`), `U_PROG24 (0-mul)` `0.155 ms` (`57.6 GB/s`, vs `0.134 ms` `66.9 GB/s` standalone `B=1`), `U_RES24` `0.170 ms` (`55.7 GB/s`), `U_PROG45` `0.150 ms` (`73.3 GB/s`), `U_PROG46` `0.170 ms` (`77.1 GB/s`), `U8_H` `0.221 ms` (`78.3 GB/s`), `U_XSH_TCQ (Hyp)` `0.220 ms` (`78.8 GB/s`).
  - `GEMM B=64`: `U2_I8` `0.984 ms` (`136.4 GFLOP/s`), `U3_SLICED` `1.011 ms` (`132.7 GFLOP/s`), `U_RES24` `1.037 ms` (`129.5 GFLOP/s`), `U_PROG45` `0.991 ms` (`135.5 GFLOP/s`), `U_PROG46` `1.006 ms` (`133.4 GFLOP/s`), `U8_H` `1.042 ms` (`128.8 GFLOP/s`).
- **Correlated-Hessian `BlockLDLQ` vs Diagonal imatrix (`[64 × 256]`)**:
  - `U3_SLICED` corr-H MSE: `0.028021 -> 0.004623` (`-83.5%`)
  - `U2_I8` corr-H MSE: `0.102968 -> 0.044072` (`-57.2%`)
- **Asymmetric KV, MoE-Spec Budget Sweep, & SSD Crossover `B*(+1b / +2b)`**:
  - KV Values (`128d`): `KV_Q4_H` `20.15 dB` (`17 u32/128`), `KV_Q3_H` `14.92 dB` (`13 u32`, `-11.8%` KV), `KV_Q2_H` `9.36 dB` (`9 u32`, `-23.5%` KV).
  - Synthetic `MoE-Spec (32E K=2 B=4)` router mass retained (unrenormalized): `B_exp=3` `68.8%`, `B_exp=4` `80.0%`, `B_exp=5` `88.8%`, `B_exp=6` `95.0%`.
  - Analytical `B*(+1b / +2b)` at `Gen4 (7 GB/s)` / `Gen5 (14 GB/s)` / `RAID0 (26 GB/s)` *(Quant Lab hypotheses for Strix Halo / M4 / M5)*:
    - `Strix Halo (35 TF eff)`: `312/625` | `156/312` | `84/168`
    - `Apple M5 (14 TF est)`: `125/250` | `62/125` | `34/67`
    - `Apple M4 (3.6 TF)`: `32/64` | `16/32` | `9/17`
    - `Adreno X2 (7.58 TF)`: `68/135` | `34/68` | `18/36`

#### 4. Cross-Host Quant Lab Comparison (`win01` Adreno X2-90 vs `mac01` Apple M4 vs `gpu01` Strix Halo, Dec 16)

All three platforms ran `dubu bench --quant-lab --iters 10` on the `.dubu-shard` v3 ladder (`[4096 × 4096]` `B=1` decode GEMV, `[1024 × 1024]` `B=64` prefill GEMM, `[64 × 256]` correlated-Hessian `BlockLDLQ`):

| Primitive / Kernel | `win01` Adreno X2-90 (`wgpu`, `228 GB/s` est) | `mac01` Apple M4 (`metal-native`, `120 GB/s` est) | `gpu01` Strix Halo (`rocm-hip`, `256 GB/s` est) |
| --- | ---: | ---: | ---: |
| `GEMV B=1 U2_I8_64` (`2.125 bpw`) | `0.053 ms` (`85.2 GB/s`, `37.4%`) | `0.407 ms` (`11.0 GB/s`, `9.2%`) | `0.091 ms` (`49.3 GB/s`, `19.3%`) |
| `GEMV B=1 U2_I8` (`2.250 bpw`) | **`0.052 ms` (`91.3 GB/s`, `40.0%`)** | `0.395 ms` (`12.0 GB/s`, `10.0%`) | `0.124 ms` (`38.2 GB/s`, `14.9%`) |
| `GEMV B=1 U3_SLICED` (`3.250 bpw`) | `0.089 ms` (`77.0 GB/s`, `33.8%`) | `0.563 ms` (`12.1 GB/s`, `10.1%`) | `0.110 ms` (`62.1 GB/s`, `24.2%`) |
| `GEMV B=1 U_SPQ3_LDLQ` (`3.375 bpw`) | `0.140 ms` (`50.6 GB/s`, `22.2%`) | `0.564 ms` (`12.6 GB/s`, `10.5%`) | `0.134 ms` (`53.1 GB/s`, `20.7%`) |
| `GEMV B=1 U_PROG24 (0-mul)` (`4.250 bpw`) | `0.409 ms` (`21.8 GB/s`, `9.6%`) | `0.456 ms` (`19.6 GB/s`, `16.3%`) | `0.115 ms` (`77.3 GB/s`, `30.2%`) |
| `GEMV B=1 U_RES24` (`4.500 bpw`) | `0.192 ms` (`49.3 GB/s`, `21.6%`) | `0.738 ms` (`12.8 GB/s`, `10.7%`) | `0.120 ms` (`78.6 GB/s`, `30.7%`) |
| `GEMV B=1 U_PROG45` (`5.250 bpw`) | `0.181 ms` (`60.9 GB/s`, `26.7%`) | `0.585 ms` (`18.8 GB/s`, `15.7%`) | `0.150 ms` (`73.3 GB/s`, `28.6%`) |
| `GEMV B=1 U_PROG46` (`6.250 bpw`) | `0.691 ms` (`19.0 GB/s`, `8.3%`) | **`0.260 ms` (`50.6 GB/s`, `42.1%`)** | **`0.108 ms` (`121.6 GB/s`, `47.5%`)** |
| `GEMV B=1 U8_H` (`8.250 bpw`) | `0.231 ms` (`75.1 GB/s`, `32.9%`) | `0.347 ms` (`49.8 GB/s`, `41.5%`) | **`0.127 ms` (`136.1 GB/s`, `53.2%`)** |
| `GEMV B=1 U_XSH_TCQ (Hyp)` (`3.250 bpw`) | `0.234 ms` (`74.1 GB/s`, `32.5%`) | `0.628 ms` (`27.6 GB/s`, `23.0%`) | `0.165 ms` (`105.2 GB/s`, `41.1%`) |
| `GEMM B=64 U2_I8`..`U8_H` (Range) | `110.6–135.3 GFLOP/s` | `226.4–256.1 GFLOP/s` | **`1043.4–1183.7 GFLOP/s`** |
| `BlockLDLQ` vs Diag MSE (`U3_SLICED` / `U2_I8`) | `-83.5%` / `-57.2%` | `-83.1%` / `-57.3%` | `-83.5%` / `-57.2%` |

*(Part G1 `[256 × 1024]` SQNR and Part G4 KV/MoE-Spec/SSD bounds matched across all 3 platforms within +/-0.05 dB.)*

#### 5. End-to-End `.dubu-shard` v3 vs Unsloth GGUF vs Original `Q8_0`/`BF16` vs Dec 14 v2 (Dec 16, 2026)

All v3 shards were quantized with `--recipe v3-ladder --block-ldlq` (calibrated `4^{-b}` distortion, `ModelArch::Gemma4` SWA/tied-KV sizing, no 2-bit `U2_I8` on dense FFNs). Evals used `--ctx 4096 --kv-dtype q8_0` (unless `-q4h` noted) with `--decode-tokens 32`, `--ruler-lengths 512[,2048]`, and exact KLD against `Q8_0` reference logits:

1. **`Inkling-2-Mini` (`v3` vs `v2` vs Unsloth `UD-Q4_K_M` / `UD-Q8_K_XL` / `Q8_0`):**

| Host / Variant | Weights + KV + Scratch (bpw) | Prefill 512 | Decode 512 | PPL | KLD Mean / P95 (vs Q8_0) | Behavioral (Degen) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `gpu01` `Q8_0.gguf` (Dec 14 Ref) | `27.82 GiB` total (`8.61 bpw`) | `44.1 tok/s` | `7.91 tok/s` | `9.6780` | `ref` | `34.4%` (`11/32`, `6.25%`) |
| `gpu01` `UD-Q4_K_M.gguf` | `16.61 GiB` total (`8.29 bpw`) | `40.0 tok/s` | `7.88 tok/s` | `9.5423` | `0.0205 / 0.0752` | `34.6%` (`9/26`, `0%`) |
| `gpu01` `v2-20gb` (Dec 14) | `15.44 GiB` total (`4.78 bpw`) | `110.2 tok/s` | `8.30 tok/s` | `10.5275` | `0.0800 / 0.2961` | `34.6%` (`9/26`) |
| **`gpu01` `v3-20gb`** (`U_PROG24+U_PROG46+Q8_0`) | `17602 + 768 + 1232 MiB` (`18.47G`, `5.71 bpw`) | **`100.1 tok/s`** | `8.27 tok/s` | **`9.7639`** | **`0.0506 / 0.1936`** | `25.0%` (`8/32`, `12.50%`) |
| **`gpu01` `v3-28gb`** | `25738 + 768 + 1232 MiB` (`27.00G`, `8.36 bpw`) | `43.6 tok/s` | `8.01 tok/s` | **`9.5345`** | **`0.0347 / 0.1236`** | `31.2%` (`10/32`, `9.38%`) |
| `win01` `Q8_0.gguf` (Dec 14) | `27.82G` (`8.61 bpw`) | `43.4 tok/s` | `7.81 tok/s` | `9.3363` | - | - |
| `win01` `UD-Q4_K_M.gguf` (Dec 14) | `16.61G` (`8.29 bpw`) | `42.9 tok/s` | `7.94 tok/s` | `9.6580` | - | - |
| `win01` `v2-20gb` (Dec 14) | `15.44G` (`4.78 bpw`) | `22.8 tok/s` | `7.41 tok/s` | `10.3166` | - | - |
| **`win01` `v3-20gb`** | `17602 + 576 + 110 MiB` (`18.47G`, `5.71 bpw`) | **`54.9 tok/s`** | **`9.08 tok/s`** (`133.3%`) | **`9.7319`** | **`0.0498 / 0.2046`** | `34.6%` (`9/26`, `3.85%`) |
| **`win01` `v3-28gb`** | `25738 + 576 + 110 MiB` (`27.00G`, `8.36 bpw`) | `49.3 tok/s` | `8.09 tok/s` (`175.1%`) | `9.5841` | `0.0321 / 0.1207` | `38.5%` (`10/26`, `0%`) |
| `mac01` `v2-20gb` (Dec 14) | `15.44G` (`4.78 bpw`) | `22.8 tok/s` | `7.50 tok/s` | `10.0777` | - | - |
| **`mac01` `v3-20gb` (Post-Fix + Auto-Plan)** | `17602 + 432 + 33 MiB` (`18.47G`, `5.71 bpw`) | `25.8 tok/s` | `4.49 tok/s` (`79.9%`) | **`9.7075`** | **`0.0506 / 0.2008`** | **`26.9%` (`7/26`, `3.85%` degen — drift fixed!)** |

2. **`Gemma-4-31B-it` (`v3` Pre-Fix vs Post-Fix Ablation, `gpu02` + `win01` vs Unsloth `Q4_K_M` / `UD-Q4_K_XL` / `Q5_K_M` / `Q8_0`):**

| Host / Variant | Weights + KV + Scratch (bpw) | Prefill 512 | Decode 512 | PPL | KLD Mean / P95 | Behavioral / RULER (Degen) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `gpu01` `Q8_0.gguf` (Ref) | `32.64G` (`6.63 bpw`) | `141.4 tok/s` | `6.13 tok/s` | `24.9340` | `ref` | `90.6%` (`29/32`), `RULER 100%` |
| `gpu01` `Q5_K_M.gguf` | `21.66G` (`4.77 bpw`) | `11.2 tok/s` | `6.18 tok/s` | `25.3593` | `0.1316 / 0.3125` | `88.5%` (`23/26`), `RULER 100%` |
| `gpu01` `UD-Q4_K_XL.gguf` | `18.82G` (`4.19 bpw`) | `54.5 tok/s` | `6.86 tok/s` | `27.2838` | `0.2412 / 0.9251` | `88.5%` (`23/26`), `RULER 100%` |
| `gpu01` `Q4_K_M.gguf` | `18.32G` (`4.09 bpw`) | `105.1 tok/s` | `7.78 tok/s` | `27.5186` | `0.3097 / 1.2310` | `90.6%` (`29/32`), `RULER 100%` |
| `gpu02` `v3-20gb` **pre-fix** *(Ablation: `18.2% u2_i8`)* | `13372 + 2600 + 3217 MiB` (`14.03G`, `2.84 bpw`) | `103.0 tok/s` | `5.53 tok/s` | `19.8735` | `0.9599 / 5.3307` | `93.8%` (`30/32`), `19.47%` flip (sub-3b KLD drift) |
| **`gpu02` `v3-20gb` post-fix** (`0% u2_i8`) | `16452 + 2600 + 3217 MiB` (`17.26G`, `3.50 bpw`) | **`123.5 tok/s`** | `5.62 tok/s` | **`26.9262`** | **`0.3530 / 1.4752`** | **`90.6%` (`29/32`), `RULER 12/12`, `ifeval 6/6`, `tool_call 4/4` (`0%`)** |
| `gpu02` `v3-28gb` **pre-fix** *(Ablation: missing SWA/k_eq_v)* | `18168 + 2600 + 3217 MiB` (`19.06G`, `3.86 bpw`) | `103.1 tok/s` | `5.04 tok/s` | `26.3615` | `0.3931 / 1.8753` | `93.8%` (`30/32`, `12.11%` flip) |
| **`gpu02` `v3-28gb` post-fix** (`6.73 bpw` disk) | `24642 + 2600 + 3217 MiB` (`25.85G`, `5.24 bpw`) | **`125.8 tok/s`** | `5.61 tok/s` (`70.8%`) | **`26.3111`** | **`0.1167 / 0.2789`** | **`87.5%` (`28/32`), `RULER 12/12`, `tool_call 4/4` (`0%`), `5.23%` flip** |
| `win01` `Q4_K_M.gguf` (ref-logged) | `19259 + 2180 + 277 MiB` (`18.32G`, `4.09 bpw`) | `27.6 tok/s` | `4.98 tok/s` (`82.2%`) | `27.4848` | `0.3240 / 1.2901` | `88.5%` (`23/26`), `RULER 6/6` (`0%`) |
| **`win01` `v3-20gb` post-fix** (`RowChunked`) | `16452 + 2180 + 277 MiB` (`17.26G`, `3.50 bpw`) | `3.8 tok/s` | **`5.69 tok/s`** (`80.2%`) | **`27.3197`** | `0.3543 / 1.5923` | **`88.5%` (`23/26`), `RULER 6/6`, `ifeval 6/6`, `tool_call 4/4` (`0%`)** |
| **`win01` `v3-28gb-auto`** (no KV/batch flags) | `24642 + 935 + 144 MiB` (`25.12G`, `5.24 bpw`) | `3.3 tok/s` | `4.18 tok/s` (`88.2%`) | **`24.0550`** | `0.3381 / 1.5985` | **`88.5%` (`23/26`), `RULER 6/6`, `ifeval 6/6`, `tool_call 4/4` (`0%`)** |
| `win01` `Q5_K_M.gguf` | `21.66G` | - | - | - | - | Failed at 51s: `cubecl_wgpu device_poison: wgpu device was lost` (TDR) |
| `mac01` `Q4_K_M.gguf` / `v3-20gb` (`q8_0` & `q4_h`) | `18.32G` / `17.26G` + KV | - | - | - | - | Exceeded `20.40 GiB` M4 allocatable RAM (`7.59 GiB` / `4.82 GiB` / `4.11 GiB` swap, `kIOGPU` timeout on `q8_0`) |

3. **`Qwen4-35B-A3B` (`v3` vs `v2` vs Unsloth `UD-Q4_K_XL` / `UD-Q4_K_M` / `Q8_0`, `--ssd-offload ssd`):**

| Host / Variant | Weights + KV + Scratch (bpw) | Prefill 512 | Decode 512 | PPL | KLD Mean / P95 | Behavioral / RULER (Degen) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `gpu01` `Q8_0.gguf` (`ssd`, Ref) | `38.23G` (`9.01 bpw`) | `642.5 tok/s` | `37.62 tok/s` | `4.2833` | `ref` | `57.7%` (`15/26`), `RULER 100%` |
| `gpu01` `UD-Q4_K_XL.gguf` (`ssd`) | `24.72G` (`6.00 bpw`) | `106.9 tok/s` | `24.34 tok/s` | `4.2189` | `0.0393 / 0.1113` | `50.0%` (`13/26`), `RULER 100%` |
| `gpu01` `v2-20gb-ssd` (Dec 14 Collapse) | `40.83G` (`4.49 bpw`) | `540.4 tok/s` | `30.50 tok/s` | `13.8300` | `1.3569 / 6.3640` | `46.2%` (`12/26`) |
| **`gpu01` `v3-20gb-ssd`** (`92.2% U_PROG24`) | `18464 + 66 + 3170 MiB` (`41.13G`, `4.56 bpw`) | **`562.1 tok/s`** | `25.59 tok/s` | **`4.2228`** | **`0.1067 / 0.3366`** | **`68.8%` (`22/32`), `RULER 12/12`, `tool_call 4/4` (`0%`)** |
| **`gpu01` `v3-28gb-ssd`** | `26316 + 66 + 3170 MiB` (`49.36G`, `6.50 bpw`) | **`441.1 tok/s`** | **`27.94 tok/s`** | `4.2437` | **`0.0947 / 0.3191`** | `59.4%` (`19/32`), `RULER 12/12`, `tool_call 2/4` (`0%`) |
| **`win01` `v3-20gb-ssd`** | `18464 + 55 + 271 MiB` (`41.13G`, `4.56 bpw`) | `99.4 tok/s` | **`28.22 tok/s`** (`48.6%`) | **`4.2023`** | **`0.0951 / 0.3405`** | **`61.5%` (`16/26`), `RULER 6/6`, `tool_call 4/4` (`0%`)** |
| `win01` `UD-Q4_K_M.gguf` / `v3-28gb-ssd` | `IQ4_XS` / `26316 MiB` | - | - | - | - | `UD-Q4_K_M` fails (`IQ4_XS` unmapped); `v3-28gb-ssd` hits WDDM ~26 GiB `vkAllocateMemory: ERROR_INITIALIZATION_FAILED` |
| `mac01` `v2/v3-20gb-ssd` | `18.46 GiB` + PLE mmap | - | - | - | - | `6.04–6.56 GiB` swap thrash (`STAT U`) on 24 GiB M4 (stopped) |

#### 6. Frontier Targets: `ERNIE-5.5-Flash`, `Qwen3.8-Flash-Next`, & `HY4-Flash` (Dec 16–17)

All frontier evaluations used `--ssd-offload ssd --ctx 4096 --decode-tokens 32 --ruler-lengths 512 --skip-model-hash`:

| Model / Host / Variant | Weights + KV + Scratch (Disk / Mode) | Prefill (`@512` / `@2048`) | Decode (`@512` / `@2048`) | PPL | KLD Mean / P95 (vs Q8_0 Ref) | Behavioral / RULER (Degen) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| **`ERNIE-5.5-Flash` `gpu01+gpu02` `v3-84gb-2node`** | `81909 + 194 + 4089 MiB/node` (`80.00G/node`, `TP2`) | `75.0 / 52.4 tok/s` | `3.52 / 1.72 tok/s` | `13.7606` | `—` | **`92.3%` (`24/26`), `100%` ifeval/json/tools/RULER (`0%`)** |
| `Qwen3.8-Flash-Next` `gpu01+gpu02` `Q8_0.gguf` (Ref) | `63821 + 36 + 2646 MiB` (`PP2`) | `218.1 / 301.9 tok/s` | `17.37 / 3.42 tok/s` | `3.7441` | `ref` | `23.1%` (`6/26`, `33.3%` RULER, `0%`) |
| `Qwen3.8-Flash-Next` `gpu02` `UD-Q4_K_XL.gguf` | `87.35 GiB` weights (`1-node`) | `61.0 / 63.7 tok/s` | `3.64 / 12.15 tok/s` | `3.7929` | `—` | `19.2%` (`5/26`, `33.3%` RULER, `0%`) |
| **`Qwen3.8-Flash-Next` `gpu02` `v3-100gb`** | `99852 + 72 + 2646 MiB` (`149G` disk, `1-node`) | **`180.5 / 146.1 tok/s`** | **`17.34 / 12.83 tok/s`** | `3.8700` | `0.0455 / 0.1690` (`87.24%` Top-5) | `15.4%` (`4/26`, `33.3%` RULER, `0%`) |
| `HY4-Flash` `gpu01+gpu02` `Q8_0.gguf` (Ref) | `80488 + 126 + 4007 MiB/node` (`TP2`) | `51.0 / 51.1 tok/s` | `11.32 / 9.85 tok/s` | `11.9703` | `ref` | `19.2%` (`5/26`, `50%` RULER, `0%`) |
| **`HY4-Flash` `gpu01+gpu02` `v3-200gb-2node`** | `79393 + 126 + 4007 MiB/node` (`141.46G/node`, `TP2`) | **`54.3 / 52.9 tok/s`** | **`10.89 / 10.82 tok/s`** | `12.9321` | `0.1309 / 0.4955` (`85.83%` Top-5) | `15.4%` (`4/26`, `33.3%` RULER, `0%`) |
| **`HY4-Flash` `gpu02` `v3-100gb`** | `98607 + 126 + 4007 MiB` (`160.23G` disk, `1-node`) | `34.5 / 32.8 tok/s` | `9.48 / 9.56 tok/s` | `11.1711` | `0.2676 / 1.1877` (`79.89%` Top-5) | `15.4%` (`4/26`, `33.3%` RULER, `0%`) |

#### 7. Size-Only Selection, Automatic `PlatformComputePlan`, & Runtime Fixes Landed

- **Gemma-4 & Budget Distortion Calibration (`crates/dubu-cli/src/quantize.rs`, `crates/dubu-core/src/budget.rs`):** Added explicit `ModelArch::Gemma4` SWA `head_dim_swa` + `k_eq_v` weight accounting in `build_model_budget_plan_ex`, updated `dtype_distortion` to convex `4^{-b}` scaling, and removed 2-bit `U2_I8` from dense (`!is_moe`) `BulkFfnOrExpert` ladders — recovering Gemma-4 `v3-20gb` KLD from `0.9599 -> 0.3530` and eliminating `v2` Qwen4-35B `20gb` collapse (`13.83 -> 4.22` PPL, `1.3569 -> 0.1067` KLD).
- **Sub-1 GiB `wgpu` Allocation Chunking (`crates/dubu-models/src/{weights,scratch}.rs`):** Added `WeightMatrix::RowChunked` to slice `Q8_0` matrices exceeding `dev.max_alloc_bytes` (`1.00 GiB` on Adreno X2-90 `wgpu`, e.g., Gemma-4 `262144 × 5376` `token_embd.weight` = `1.41 GB`) into 64-aligned horizontal `Q8_0SoA` chunks, unblocking both `win01-gemma4-31b-v3-20gb` and `win01-gemma4-31b-v3-28gb-auto`.
- **`metal-native` `U_PROG24` MoE Dispatch Fix & `AppleCmma8x8` Prefill (`crates/dubu-kernels/src/{moe,uma_quant_v3_kernels}.rs`):** Excluded `can_tiled_vec2` from `can_vec4` / `will_fuse` in `moe_stage1_uprog24_act` and added `!fuse_fwht` guard in `moe_stage1_uprog24_with_tiles` so Metal `batch >= 32` MoE paths no longer skip `fwht_rows_block32` — resolving `mac01` `Inkling-2-Mini` `v3-20gb` drift (`13.10 -> 9.7075` PPL, `0.2701 -> 0.0506` KLD, `80.77% -> 3.85%` degen, `54/54` Metal kernel tests passing). Added `gemm_v3_cmma8_64x64_metal_kernel` for native Apple `cmma8` v3 prefill.
- **Pure Size-Based Selection & Automatic `PlatformComputePlan` (`crates/dubu-core/src/profile.rs`, `crates/dubu-engine/src/lib.rs`):** Standardized model/recipe naming on size-only tiers (`20gb`..`480gb`, `dubu quantize --size <SIZE>`), while `PlatformComputePlan` automatically selects per-platform `DecodeKernelPath`, `PrefillGraphPath`, `SyncGraphPolicy` (`PeriodicLayerSync { every_n_layers: 4 }` on Apple/Adreno vs `EndOfForwardOnly` on ROCm), safe microbatch caps (`32` M4 / `64` Adreno / `1536` Strix Halo), WDDM `DEVICE_LOCAL` heap cap (`~0.53 × RAM`), and automatic KV step-down (`Q8_0 -> Q4H` verified without CLI flags on `win01-gemma4-31b-v3-28gb-auto`).
- **Pending Follow-Up:** `DeepSeek-V4.1-Flash-1214` (`gpu01:~/work/deepseek41-220gb-20261216/`) remains ready for follow-up TP2 `--recipe v3-ladder --budget-gb 100 --block-ldlq` quantization and evaluation.

---

### Optimization Follow-Up: Kernel Saturation, `io_uring` Tiering, & Kill-Criterion Verdicts (Dec 17, 2026)

#### A. Track A–C Cross-Host Quant Lab & Zero-Override End-to-End Gains

1. **Strix Halo `gfx1151` (`gpu01` / `gpu02`, `rocm-hip`):**
   - `[14336x6144 >LLC]` `B=1` DP4A (`v_dot4_i32_iu8`) Quant Lab GEMV vs `Q8_0 STREAM Ref (226.4 GB/s)`:
     - `U2_I8_64` `235.8 GB/s` (`104.1%`), `U2_I8` `244.4 GB/s` (`107.9%`), `U3_SLICED` `206.3 GB/s` (`91.1%`), `U_SPQ3_LDLQ` `184.4 GB/s` (`81.4%`), `U_PROG24` `203.6 GB/s` (`89.9%`), `U_RES24` `204.8 GB/s` (`90.4%`), `U_PROG45` `206.6 GB/s` (`91.2%`), `U_PROG46` `210.5 GB/s` (`92.9%`), `U8_H` `218.1 GB/s` (`96.3%`).
   - `[1024x1024]` `B=64` WMMA Prefill GEMM: `1452.0–1615.8 GFLOP/s` (`89.1–99.1%` of `Q8_0` `1630.5 GFLOP/s`).
   - **End-to-End `Qwen4-35B-A3B v3-20gb` (`gpu01`):** `pp512` `562.1 -> 668.9 tok/s` (`+19.0%`), `tg32` `25.59 -> 38.03 tok/s` (`+48.6%`), `PPL 4.2228 -> 4.2014`, `KLD 0.106703 -> 0.098791`, `RULER 12/12 (100%)`, `degen 0.00%`.
   - **End-to-End `Gemma-4-31B v3-28gb` (`gpu02`):** `pp512` `125.8 -> 128.4 tok/s`, `tg32` `5.61 -> 7.11 tok/s` (`+26.7%`, `89.6% BW`), `PPL 26.3111 -> 25.7990`, `KLD 0.116684 -> 0.102103`, Behavioral `87.5% (28/32)`, `RULER 12/12 (100%)`.

2. **Adreno X2-90 (`win01`, `wgpu` Wave64):**
   - `[14336x6144]` `B=1` GEMV: `U_PROG24 98.8 GB/s`, `U_PROG45 106.0 GB/s`, `U_PROG46 108.5 GB/s` (all above `85 GB/s`); `GEMM B=64` jumped from `132.3–136.0 GFLOP/s` (`17.5–18.0% Q8_0`) to **`560.0–904.6 GFLOP/s`** (`70.3–113.6% Q8_0`, with `U2_I8` `840.2` / `105.5%` and `U_PROG46` `904.6` / `113.6%`).
   - **Zero-Override `Gemma-4-31B v3-28gb-auto` (`win01`, auto `Q4H` KV `935.00 MiB`):** `pp512` `3.3 -> 19.3 tok/s` (**`5.85x` prefill speedup**), `tg32` `3.58 tok/s` (`BW 75.6%`), `PPL 24.0550`, `KLD 0.338090`, Behavioral `88.5% (23/26)`, `RULER 6/6 (100%)`, `degen 0.00%`.

3. **Apple M4 (`mac01`, `metal-native` Wave32):**
   - Native `u32 -> f32` cast in `dot4_codes_f32` (`f32::cast_from`) + two-pass `gemv_ures24_rowquad_kernel` + SWA FWHT dedup (`inkling2.rs`): `[14336x6144]` `B=1` GEMV `U2_I8 61.8`, `U3_SLICED 61.8`, `U_RES24 62.4`, `U_PROG24 94.6`, `U_PROG45 97.1`, `U_PROG46 100.8`, `U8_H 99.2 GB/s` (`Q8_0 STREAM Ref = 104.4 GB/s`); `cmma8` `GEMM B=64` `1205.0–1332.7 GFLOP/s` (`94.0–104.0% Q8_0`).
   - **Zero-Override `Inkling-2-Mini v3-20gb` (`mac01`):** `pp512` `25.8 -> 29.3 tok/s`, `tg32` `4.49 -> 5.08 tok/s` (`+13.1%`, **`90.4% BW`** of M4 DRAM ceiling for `17.60 GiB` resident weights), `PPL 9.7075 <= 9.71`, `KLD mean 0.050604 <= 0.051`, Behavioral `26.9% (7/26)`, `dubu-kernels` `56/56` and `dubu-models` `36/36` passing.

#### B. Track D: `U_XSH_TCQ` Verdict, `MiniMax-M3.1` Mixed-Precision + E2E-QP, `MoE-Spec`, & `DeepSeek-V4.1`

- **`U_XSH_TCQ` Verdict — KILLED:** At equal `3.250 bpw`, `U_XSH_TCQ` correlated-Hessian MSE (`0.119023`) is **`+2406.4%` (`mac01`) / `+2474.3%` (`win01`/`gpu01`) worse** than `U3_SLICED BlockLDLQ+E2E_QP` (`0.004623–0.004749`), and its `[14336x6144]` `B=1` GEMV reaches only `123.4 GB/s` (`54.5%` `Q8_0` STREAM) on `gpu01` and `60.9 GB/s` (`58.3%` `Q8_0` STREAM) on `mac01`. Kept in Quant Lab strictly as a rejected reference baseline.
- **`MiniMax-M3.1` Mixed-Precision + `--e2e-qp` & `MoE-Spec` Kill-Criterion Sweep (`gpu01` `Qwen4-35B-A3B v3-20gb`, `DUBU_QWEN4_ALLOW_2BIT_SELF_DRAFT=1`):** Wired `solve_expert_mixed_precision_plan` (`4.25`/`3.25`/`2.25 bpw`) and `--e2e-qp` into `dubu quantize`, added 4 KiB coalesced `(gate+up+down)` cold-expert clusters (`write_coalesced_cold_expert_clusters`), and wired `--moe-spec-expert-budget <B_EXP>` + speculative flags through `ExecutionScratch`, `qwen4`/`minimax_m3`, `dubu-engine`, `NativeEngineTarget`, and `dubu eval run`. Sweep verdict — **KILLED for 2-bit self-drafting** (both kill criteria tripped: `< 1.25x` net speedup and `-25.0 pp` `json_schema` regression at `B_exp <= 5`; `--moe-spec-expert-budget` remains off by default and `DUBU_QWEN4_ALLOW_2BIT_SELF_DRAFT` remains opt-in):

| Configuration (`Qwen4-35B-A3B v3-20gb`, `q8_0` KV) | `bench` `tg64` (tok/s) | Self-Draft Accept | `eval` Decode (tok/s) | Behavioral Overall | `ifeval` | `json_schema` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (no speculative decoding) | **37.68** | - | **34.50** | **45.0%** (9/20) | 0.0% | **25.0%** |
| Self-draft `k=3`, unconstrained (`B_exp=none`) | 19.69 (`0.52x`) | 44/55 (`80.0%`) | - | - | - | - |
| Self-draft `k=3`, `--moe-spec-expert-budget 3` | 24.10 (`0.64x`) | 44/55 (`80.0%`) | 14.72 (`0.43x`) | 25.0% (5/20) | 0.0% | 0.0% (`-25.0 pp`) |
| Self-draft `k=3`, `--moe-spec-expert-budget 4` | 21.47 (`0.57x`) | 42/62 (`67.7%`) | 14.32 (`0.42x`) | 30.0% (6/20) | 0.0% | 0.0% (`-25.0 pp`) |
| Self-draft `k=3`, `--moe-spec-expert-budget 5` | 22.62 (`0.60x`) | 44/55 (`80.0%`) | 11.92 (`0.35x`) | 40.0% (8/20) | 0.0% | 0.0% (`-25.0 pp`) |
| Self-draft `k=3`, `--moe-spec-expert-budget 6` | 22.90 (`0.61x`) | 44/57 (`77.2%`) | 10.47 (`0.30x`) | **45.0%** (9/20) | 0.0% | **25.0%** (`0.0 pp`) |

- **`DeepSeek-V4.1-Flash-1214` TP2 `v3-100gb` Quantization & USB4-RDMA Eval (`gpu01` + `gpu02`):**
  - Quantized all `40/40` layers + both `94.42 GiB` Engram tables (`--tp 2 --recipe v3-ladder --size 100gb --block-ldlq`, without `--imatrix`) from `~/work/deepseek41-220gb-20261216/hf-model` (`476G`, `48/48` shards): `rank0.dubu-shard` (`96.42 GiB`, `1122` tensors: `451 F32`, `43 Q8_0`, `428 U_PROG24`, `80 U_SPQ3_LDLQ`, `83 U3_SLICED`, `37 U2_I8`), `rank1.dubu-shard` (`96.42 GiB`), `engram.dubu-shard` (`188.83 GiB`, `2 F8_E4M3` tables). Auto budget plan: `hot(U_PROG24)=76`, `warm(U3_SLICED)=77`, `cold_ssd(U2_I8)=231`.
  - **Live TP2 `usb4-rdma` Eval (`ctx=16384`, `Q8_0` KV `400.00 MiB`, `98725.19 MiB` resident weights + `3271.81 MiB` scratch per rank, `188.83 GiB` SSD Engram):**
    - `pp512`: `60.6 tok/s` (`TTFT 8449.6 ms`) / `tg32`: `4.39 tok/s` (`avg_comm_ms 415.9 ms`, `86,156` launches); `pp2048`: `53.7 tok/s` (`TTFT 38126.6 ms`) / `tg32`: `4.31 tok/s` (`avg_comm_ms 1535.7 ms`).
    - **Tier 2 PPL (`1984` tokens):** `35.3465 ± 10.6936` (chat `29.11`, code `33.59`, multilingual `27.89`, prose `59.81`, reasoning `35.75`); **0.00% degeneracy (`0/28`)**.
    - **RULER (`4K`/`8K` @ 50%/65%):** **`75.0%` (`6/8`)** — exact retrieval on `S-NIAH` (`HALO-73E6`, `HALO-EBCE`), `MK-NIAH 4K` (`KEY-7803`), `VT 8K` (`VT-916`), and `CWE` (`indium`, `nickel`). Behavioral `ifeval`/`json_schema`/`reasoning_code`/`tool_call` scored `0/20` (missing `chat_template_sha256: None` + ChatML fallback triggering untemplated `"Let me think."` preamble under short `max_tokens` + sub-3-bit `2.98 bpw` uncalibrated PTQ without `--imatrix`, identifying `--imatrix` + `chat_template` wiring as the next `DeepSeek-V4.1` quality lever).

#### C. Track E: Bare-Metal Linux `io_uring` SSD Tiering & Long-Context `K4V3H`/`K4V2H`

- **Bare-Metal Linux `io_uring` Verification (`gpu01`):** Implemented zero-dependency `linux_uring::IoUringContext` (`IORING_SETUP_SQPOLL | IORING_SETUP_IOPOLL` with automatic submit-time downgrade to `SQPOLL` / plain `io_uring` on `EINVAL`/`EOPNOTSUPP`, `IORING_REGISTER_BUFFERS`, and `IORING_OP_READ_FIXED`) + `ColdExpertSsdRuntime` in `crates/dubu-core/src/ssd.rs` and `crates/dubu-models/src/weights.rs`. Bare-metal `dubu-core-test ssd --nocapture` passed **`11/11`** on both `/tmp` (`tmpfs`) and `/home/minhee/work/quant-v3-opt/cache` (NVMe `xfs`), reporting `backend=LinuxIoUringSqpollIopoll io_uring=true fixed_buffers_registered=true`.
- **FWHT KV Architecture Guard (`crates/dubu-engine/src/lib.rs`, `inkling2.rs`):** Only `Gemma4` and `MiniMaxM3` implement FWHT-quantized (`Q4H`/`K4V3H`/`K4V2H`) attention end-to-end (`uses_fwht()`); `Qwen4` / `Inkling2` / `Inkling2Loop` / `Ernie55` / `DeepSeek41` / `Hy4Flash` previously fell back to unquantized `F16` layouts when forced onto `Q4H`, corrupting `Qwen4` `32K` retrieval (`0%` RULER). Tightened `auto_kv_fallback` and `Engine::load` to a positive allowlist (`!matches!(model.config.arch, ModelArch::Gemma4 | ModelArch::MiniMaxM3)`), rejecting unsupported `--kv-dtype` FWHT overrides with an explicit `ModelError::Unsupported` message.
- **128K Context KV Scaling & 32K RULER Retrieval (`gpu02` `Gemma-4-31B v3-28gb-fix`, `24.06 GiB` resident weights):** Verified `q8_0`, `q4h`, `k4v3h`, and `k4v2h` at `ctx=131072` (`bench pp512/tg32`) and `32768` RULER (`15%`/`50%` depths, `chunks=1, chunk-size=64`):

| KV Dtype (`Gemma-4-31B v3-28gb-fix`) | `ctx=131072` KV Size | `128K` UMA Footprint | `128K` `pp512` / `tg32` (tok/s) | `32K` RULER (`15%`/`50%`) | `32K` Behavioral Overall | Degeneracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q8_0` | 83200.00 MiB | 108.46 / 112.69 GiB | **127.32** / **6.61** | **4/4 (100.0%)** | 83.3% (20/24) | 0.00% |
| `q4h` | 29920.00 MiB (`-64.0%`) | 56.42 / 112.69 GiB | 86.54 / 6.53 | **4/4 (100.0%)** | **87.5%** (21/24) | 0.00% |
| `k4v3h` | 26400.00 MiB (`-68.3%`) | 52.99 / 112.69 GiB | 82.49 / 6.48 | **4/4 (100.0%)** | **87.5%** (21/24) | 0.00% |
| `k4v2h` | **22880.00 MiB** (`-72.5%`) | **49.55 / 112.69 GiB** | 84.95 / 6.53 | **4/4 (100.0%)** | 79.2% (19/24) | 0.00% |

  `k4v3h` achieves **`-68.3%` KV memory vs `q8_0` (`-11.8%` vs `q4h`)** at `128K` while matching `q4h` behavioral accuracy (`87.5%`, `100.0%` `ifeval`, `100.0%` `32K` RULER, `0.00%` degeneracy).
