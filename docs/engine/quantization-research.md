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
