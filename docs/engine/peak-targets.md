# Theoretical Reachable Peak Performance Targets & Roofline Roadmap

> **Worktree / Baseline Reference:** `dubu-stack` @ `da30201` across **AMD Strix Halo (`gfx1151`, `gpu01`/`gpu02`)**, **Qualcomm Adreno X2-90 (`win01`)**, and **Apple M4 24 GiB (`mac01`)**.

---

## 1. Roofline Physics Ceilings

Every model in `dubu-stack` operates in two distinct hardware regimes:

1. **Autoregressive Decode (`B = 1`) — Memory-Bandwidth + Launch + Comm + SSD Bound:**
   $$\text{tok/s}_{\text{ideal, 1-node}} = \frac{\text{BW}_{\text{STREAM}}}{B_{\text{weights, active}} + B_{\text{KV, active}}}$$
   $$\text{tok/s}_{\text{ideal, TP2}} = \frac{1}{\dfrac{B_{\text{node, active}}}{\text{BW}_{\text{STREAM}}} + N_{\text{AR}} \cdot t_{\text{RDMA, min}} + t_{\text{SSD}}}$$
   * Measured sustained STREAM Read ceilings (`dubu bench --synthetic`):
     * `gpu01` / `gpu02` (**Strix Halo `gfx1151`**, `256 GB/s` theoretical): **`238.1 GB/s`** (`93.0%` theoretical; cluster 2-node **`476.2 GB/s`**; dense `Q8_0` GEMV hits `235.7 GB/s` synthetic, practical dense model ceiling **`80–86%` STREAM** = `190–205 GB/s`; sparse MoE + routing/norm ceiling **`65–78%` STREAM** = `155–185 GB/s`).
     * `win01` (**Adreno X2-90 `wgpu`**, `228 GB/s` theoretical): **`113.1 GB/s`** Read / **`152.1 GB/s`** Copy (practical `wgpu` ceiling **`105–125 GB/s`**).
     * `mac01` (**Apple M4 24 GiB `metal-native`**, `120 GB/s` theoretical): **`108.1 GB/s`** (`90.1%` theoretical).
   * Measured dual-node USB4-RDMA minimum floor (`N_AR` all-reduces per token):
     * Over USB4-RDMA (`opt1` vs `profile`), minimum IPC+RDMA exchange floor is **`~45–65 µs/AR`** when zero-copy/fused (`~5.4–7.8 ms/tok` for 120 ARs on MiniMax-M3.1-Flash, `~3.6–5.2 ms/tok` for 80 ARs on DeepSeek-V4.1-Flash).

2. **Prompt Prefill (`B >= 128..512`) — Compute (`WMMA` / `CMMA`) + Activation-Reuse Bound:**
   * `gpu01` / `gpu02` (`gfx1151` `16×16×16` WMMA): `~59 TFLOPS` FP16 peak (`~455–643 tok/s` measured on `Qwen4-35B-A3B-Q8_0`, `~141 tok/s` measured on `Gemma-4-31B-Q8_0`).

---

## 2. Theoretical Reachable Peak Target Matrix (`gpu01`/`gpu02`, `win01`, `mac01`)

Active bytes (`bpd`) below reflect per-token weight+KV traffic (`gpu01` single-node or per-node on `TP2`/`PP2`). Wait: for `Inkling-2-Mini`, baseline `bpd = 25.43 GiB` was inflated by a `gpu_bytes` accounting bug summing all experts and `1` pass instead of `n_experts_used` and looped `n_passes`; fixing `Inkling2Weights::gpu_bytes` gives the exact active footprint.

| Model / Variant | Host / Mode | Active Bytes / Token | Physics Ceiling | Measured Baseline (`da30201`) | Reachable Target | Key Bottlenecks to Eliminate |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`Gemma-4-31B-it` `Q8_0`** | `gpu01` (`42gb+`) | `30.47 GiB` | `7.81 tok/s` | `6.13` (`200.7 GB/s`), `pp 141.4` | **`6.4–6.8 tok/s`** (`~205 GB/s`) | Already near dense ceiling (84% STREAM) |
| **`Gemma-4-31B-it` `Q4_K_M`** | `gpu01` (`28gb`) | `18.80 GiB` | `12.66 tok/s` | `7.78` (`157.1 GB/s`), `pp 105.1` | **`9.8–10.6 tok/s`** (`~195–205 GB/s`), `pp >= 115` | `Q4K`/`Q6K` `dp4a` (`Q8_1`) GEMV + 2-row `gate_up_act` + `Q8_1` chain |
| **`Gemma-4-31B-it` `Q4_K_M`** | `win01` (`28gb`) | `18.80 GiB` | `~6.0–8.1 tok/s` | `5.22` (`105.5 GB/s`), `pp 27.6` | **`5.6–6.2 tok/s`**, `pp >= 30` | 2-row-per-plane `Q4K` `gate_up_act` on Adreno `wgpu` |
| **`Gemma-4-31B-it` `BF16`** | `gpu01` (`84gb+`) | `57.18 GiB` | `4.16 tok/s` | `2.61` (`160.4 GB/s`), `pp 33.0` | **`3.2–3.5 tok/s`**, **`pp 125–155`** | ROCm Wave32 `16×16×16` WMMA in `gemm_f16_packed` (was scalar VALU!) |
| **`Qwen4-35B-A3B` `Q8_0`** (`ssd`) | `gpu01` (`42gb+`) | `3.39 GiB` | `70.2 tok/s` | `@512: 37.62`, **`@2048: 18.94`**, `pp 642.5` | **`40–46 tok/s` (`@512` & `@2048`)** | Cold-JIT `split_kv=16` & sparse QSA warmup + indexer prealloc/fusion |
| **`Qwen4-35B-A3B` `dubu-28gb`** (`ssd`) | `gpu01` (`28gb`) | `2.40 GiB` | `99.2 tok/s` | `@512: 29.55`, `@2048: 18.67`, `pp 439.4` | **`45–54 tok/s` (`@512` & `@2048`)** | `uprog24_u8x4` 4× `v_mul_lo_u32` wall + `CubeDim=64` Stage 2 + shared `dp4a` |
| **`Qwen4-35B-A3B` `UD-Q4_K_XL`** (`ssd`) | `gpu01` (`28gb`) | `2.95 GiB` | `80.7 tok/s` | `@512: 24.34`, `@2048: 16.75`, **`pp 106.9`** | **`36–44 tok/s`**, **`pp 450–580`** | `GgmlRaw` LDS+WMMA grouped MoE, decoupled Stage 1/2, `Q5_K` tile8 fix |
| **`Inkling-2-Mini` `Q8_0`** | `gpu01` (`42gb+`) | Looped + top-K (fix `gpu_bytes`) | `~25–30 tok/s` | `@512: 7.91`, **`@2048: 5.36`**, `148K` kern | **`18–24 tok/s` (`@512` & `@2048`)** | Split-KV `relpos_flash_attention`, append-only `DepthBank`, fused loop/dp4a |
| **`Inkling-2-Mini` `dubu-28gb`** | `gpu01`/`win01` (`28gb`) | Looped + top-K | `~28–34` / `~14–18` | `gpu01`: `8.06 / 5.40`; `win01`: `7.68` | **`20–26`** / **`11–14 tok/s`** | Same + mul-free `U_PROG24` + `dp4a` dense/ctrl |
| **`Inkling-2-Mini` `dubu-20gb`** | `mac01` (`20gb`) | Looped + top-K | `~14–18 tok/s` | `@512: 7.50` (`111%` buggy BW) | **`11–14 tok/s`** | Append-only `DepthBank` + `relpos` split-KV + `cmma8`/Metal fusion |
| **`Qwen3.8-Flash-Next` `UD-Q4_K_XL`** | `gpu02` (`100gb`) | `6.10 GiB` | `39.0 tok/s` | `@512: 3.64`, `@2048: 12.15`, `pp 63.7` | **`22–28 tok/s`**, **`pp 260–380`** | `moe_stage2_ggml_raw_with_scratch` + LDS LUTs + `Q5_1` `dp4a` + F16/GgmlRaw WMMA |
| **`Qwen3.8-Flash-Next` `UD-Q4_K_XL`** | `gpu01+gpu02` `PP2` | `~3.05 GiB/node` | `~36–42 tok/s` (serial PP) | `@512: 1.99`, `@2048: 10.17` | **`20–26 tok/s`** | Same + warmup cell eliminating `@512` JIT cliff |
| **`HY4-Flash` `Q4_K_M_MTP_Q8_0`** | `gpu01`/`gpu01+02` | SSD Engram + ~`5 GiB` | `~35–42` / `~22–28` | Dec 13 TP2: `11.05 tok/s` | **`18–24 tok/s`** | Split-KV `relpos`/attention + LDS-WMMA `GgmlRaw` + fused `Q4K` `dp4a` |
| **`MiniMax-M3.1-Flash` `m31-1m-hq`** | `gpu01+gpu02` `TP2` | `3.63 GiB/node` | `~38–42 tok/s` (`15.3 ms` DRAM + `~8 ms` RDMA) | `11.37 tok/s` (`95.8 ms`), `pp 155` | **`22–26 tok/s` (`38–46 ms`)**, `pp >= 240` | Fused RMSNorm+FWHT+`Q8_1`, `U_PROG24` dp4a Stage2, mul-free `U_PROG24`, register `U3_TMAC_64`, zero-copy RDMA, parallel router |
| **`DeepSeek-V4.1-Flash-1214` `deepseek41-2node-hq`** | `gpu01+gpu02` `TP2` (`200gb-2node`) | `3.00 GiB/node` + `189G` SSD | `~32–36 tok/s` (`12.6 ms` DRAM + `~5 ms` RDMA + SSD) | `4.11 tok/s` (`68.5K` kern), `pp 123.5` | **`16–22 tok/s`**, `pp >= 220` | GPU CSA2 top-K (kill CPU sync), zero logits round-trip, batched `wo_a`, fused mHC/TP-AR, `Q8_0` `dp4a`, reg `U2`/`U3_64`, split-KV `csa2_flash_attn`, interleaved SSD Engram |
| **`DeepSeek-V4.1-Flash-1214` `deepseek41-220gb-hq`** | `gpu01+gpu02` `TP2` (`220 GiB` total) | `~3.85 GiB/node` + `189G` SSD | `~27–31 tok/s` (`16.2 ms` DRAM + `~5 ms` RDMA + SSD) | New (`105.92 GiB/node` weights) | **`14–20 tok/s`**, `pp >= 220` | Zero 2-bit (`U3_TMAC_64` + 5-layer `U_PROG24` down_exps + `Q8_0` dense + lossless `F8_E4M3` SSD Engram); `<= 109.77 GiB/node` @32K ctx |
| **`Inkling-2-Small` `Q8_0`** | `400gb-4node` | ~`12–14 GiB/node` (looped) | `~12–15 tok/s` (4-node) | `Q8_0` Stage 1/2 packed | **`10–13 tok/s`** | Benefits automatically from all `Inkling2` `DepthBank` + split-KV `relpos` + `dp4a` fixes |

---

## 3. Execution Waves

- **Wave 1A (`perf-peak-roofline`)**: Fix `Inkling2` `gpu_bytes` accounting; warm up `split_kv`/sparse-QSA in `perf.rs`; preallocate QSA indexer buffers; enable `moe_stage2_ggml_raw_with_scratch` + `Q5_K` tile8 + LDS IQ3/IQ4 LUTs in `moe.rs`; add ROCm Wave32 `16×16×16` WMMA to `gemm_f16_packed`; add 2-row `gate_up_act` + `dp4a` `Q4K` decode in `gemv.rs`/`gemma4.rs`; implement split-KV + GQA `relpos_flash_attention`, append-only `DepthBank`, and `dp4a` dense in `inkling2.rs`/`attention.rs`. Verify live on `win01` + `gpu01`.
- **Wave 1B / Wave 2 (`perf-peak-roofline`)**: Eliminate `U_PROG24` `v_mul_lo_u32` bottleneck + Stage-2 `dp4a`/`CubeDim=256`; register-only `U3_TMAC_64` & `U2_TMAC`; LDS+WMMA grouped MoE for `GgmlRaw`; DeepSeek GPU CSA2 top-K + zero logits round-trip + batched `wo_a` + fused mHC + split-KV `csa2_flash_attention` + interleaved SSD Engram; MiniMax fused `RMSNorm+FWHT+Q8_1` + parallel router + zero-copy RDMA. Verify live on `gpu01+gpu02` (`MiniMax-M3.1-Flash`, `DeepSeek-V4.1-Flash-1214`, `Qwen3.8-Flash-Next`).
