# Peak Performance Targets & Verified Benchmarks

## 1. Roofline Physics Ceilings

Every model in `dubu-stack` operates in two distinct hardware regimes:

1. **Autoregressive Decode (`B = 1`) — Memory-Bandwidth + Launch + Comm + SSD Bound:**
   $$\text{tok/s}_{\text{ideal, 1-node}} = \frac{\text{BW}_{\text{STREAM}}}{B_{\text{weights, active}} + B_{\text{KV, active}}}$$
   $$\text{tok/s}_{\text{ideal, TP2}} = \frac{1}{\dfrac{B_{\text{node, active}}}{\text{BW}_{\text{STREAM}}} + N_{\text{AR}} \cdot t_{\text{RDMA, min}} + t_{\text{SSD}}}$$
   * Measured sustained STREAM Read ceilings (`dubu bench synthetic`):
     * **Strix Halo `gfx1151`** (`256 GB/s` theoretical): **`238.1 GB/s`** (`93.0%` theoretical; cluster 2-node **`476.2 GB/s`**; dense `Q8_0` GEMV hits `235.7 GB/s` synthetic, practical dense model ceiling **`80–86%` STREAM** = `190–205 GB/s`; sparse MoE + routing/norm ceiling **`65–78%` STREAM** = `155–185 GB/s`).
     * **Adreno X2-90 `wgpu`** (`228 GB/s` theoretical): **`113.1 GB/s`** Read / **`152.1 GB/s`** Copy (practical `wgpu` ceiling **`105–125 GB/s`**).
     * **Apple M4 24 GiB `metal-native`** (`120 GB/s` theoretical): **`108.1 GB/s`** (`90.1%` theoretical).
   * Measured dual-node USB4-RDMA minimum floor (`N_AR` all-reduces per token):
     * Over USB4-RDMA, minimum IPC+RDMA exchange floor is **`~45–65 µs/AR`** when zero-copy/fused (`~5.4–7.8 ms/tok` for 120 ARs on MiniMax-M3.1-Flash, `~3.6–5.2 ms/tok` for 80 ARs on DeepSeek-V4.1-Flash).

2. **Prompt Prefill (`B >= 128..512`) — Compute (`WMMA` / `CMMA`) + Activation-Reuse Bound:**
   * Strix Halo (`gfx1151` `16×16×16` WMMA): `~59 TFLOPS` FP16 peak.

---

## 2. Verified AMD Strix Halo Performance & `llama.cpp` Comparison

### Single-Node (`gfx1151`, `rocm-hip`, `Q8` KV, `ctx=4096`)

Compared against `llama-bench` (`87a9305`, `-ngl 999 -fa 1 -ctk q8_0 -ctv q8_0`). Docker runs using Linux `io_uring` pass `--security-opt seccomp=unconfined` because the default seccomp profile blocks `io_uring_setup` (`EPERM`); environments without `io_uring` fall back automatically to the parallel `io_pool` reader.

| Model / Variant | Mode | `llama-bench` `pp512` / `pp2048` | `dubu` `pp512` / `pp2048` | `dubu` `tg64` (tok/s) | PPL (`--tiers quant`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `qwen4-35b-a3b-20gb` | `--ssd-offload mmap` | `849.51–859.29` / `855.49–861.83` (`UD-Q3`/`UD-Q4`) | **`885.88`** / **`863.86`** | **`44.03`** / `27.67` | `3.8005 ± 0.9022` |
| `qwen4-35b-a3b-20gb` | `--ssd-offload ssd` | `849.51–859.29` / `855.49–861.83` (`UD-Q3`/`UD-Q4`) | `796.32` / **`862.69`** | **`44.41`** / `29.47` | `3.8005 ± 0.9022` |
| `muse-glimmer-1.5-30b-28gb` | resident | `243.56` / `241.38` (`Q8_0`) | **`250.69`** / **`245.49`** | `7.90` (`98.2%` peak) / `7.51` | `2.8698 ± 0.5603` |
| `muse-glimmer-1.5-30b-20gb` | resident | `262.48` / `259.98` (`Q6_K`) | `256.93` / `243.30` | `10.61` (`87.6%` peak) / `9.92` | `2.8915 ± 0.5651` |
| `mistral-5-nano-42gb` | resident | `199.57` / `199.65` (`UD-Q4`) | **`441.68`** / **`486.46`** (**2.21× / 2.44×**) | **`31.25`** / `24.02` | `5.0145 ± 1.5936` |

- `qwen4-35b-a3b-20gb` (`--ssd-offload ssd`) keeps the `19.07 GiB` PLE `qs` plane on SSD via 8-ring `O_DIRECT` `io_uring` while keeping the `1.19 GiB` `scales` plane mmap-backed, matching `99.86%` of in-RAM `mmap` `pp2048` throughput (`862.69` vs `863.86 tok/s`).

### Dual-Node `TP2` (`usb4-rdma` `8b22b85`, `BF16` wire, `Q8` KV, `ctx=512`)

| Model / Variant | Topology | Prefill (`pp512`) | TTFT P50 (ms) | Decode (warm) | TPOT P50 (ms) | PPL (tokens) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `DeepSeek-V4.1-Flash` | `TP2` (`usb4-rdma`) | **`107.51 tok/s`** | **`4762.34`** | **`15.63 tok/s`** | **`63.98`** | `3.7284` (4,077) |

---

## 3. Theoretical Reachable Peak Target Matrix

Active bytes (`bpd`) reflect per-token weight+KV traffic (Strix Halo single-node or per-node on `TP2`/`PP2`).

| Model / Variant | Host / Mode | Active Bytes / Token | Physics Ceiling | Reachable Target | Key Bottlenecks to Eliminate |
| --- | --- | ---: | ---: | ---: | --- |
| **`Gemma-4-31B-it` `Q8_0`** | Strix Halo (`42gb+`) | `30.47 GiB` | `7.81 tok/s` | **`6.4–6.8 tok/s`** (`~205 GB/s`) | Already near dense ceiling (84% STREAM) |
| **`Gemma-4-31B-it` `Q4_K_M`** | Strix Halo (`28gb`) | `18.80 GiB` | `12.66 tok/s` | **`9.8–10.6 tok/s`** (`~195–205 GB/s`), `pp >= 115` | `Q4K`/`Q6K` `dp4a` (`Q8_1`) GEMV + 2-row `gate_up_act` + `Q8_1` chain |
| **`Gemma-4-31B-it` `Q4_K_M`** | Adreno X2-90 (`28gb`) | `18.80 GiB` | `~6.0–8.1 tok/s` | **`5.6–6.2 tok/s`**, `pp >= 30` | 2-row-per-plane `Q4K` `gate_up_act` on Adreno `wgpu` |
| **`Gemma-4-31B-it` `BF16`** | Strix Halo (`84gb+`) | `57.18 GiB` | `4.16 tok/s` | **`3.2–3.5 tok/s`**, **`pp 125–155`** | ROCm Wave32 `16×16×16` WMMA in `gemm_f16_packed` |
| **`Qwen4-35B-A3B` `Q8_0`** (`ssd`) | Strix Halo (`42gb+`) | `3.39 GiB` | `70.2 tok/s` | **`40–46 tok/s` (`@512` & `@2048`)** | Sparse QSA warmup + indexer prealloc/fusion |
| **`Qwen4-35B-A3B` `dubu-28gb`** (`ssd`) | Strix Halo (`28gb`) | `2.40 GiB` | `99.2 tok/s` | **`45–54 tok/s` (`@512` & `@2048`)** | `uprog24_u8x4` MUL wall + `CubeDim=64` Stage 2 + shared `dp4a` |
| **`Qwen4-35B-A3B` `UD-Q4_K_XL`** (`ssd`) | Strix Halo (`28gb`) | `2.95 GiB` | `80.7 tok/s` | **`36–44 tok/s`**, **`pp 450–580`** | `GgmlRaw` LDS+WMMA grouped MoE, decoupled Stage 1/2, `Q5_K` tile8 |
| **`Inkling-2-Mini` `Q8_0`** | Strix Halo (`42gb+`) | Looped + top-K | `~25–30 tok/s` | **`18–24 tok/s` (`@512` & `@2048`)** | Split-KV `relpos_flash_attention`, append-only `DepthBank`, fused loop/dp4a |
| **`Inkling-2-Mini` `dubu-28gb`** | Strix Halo / Adreno X2-90 (`28gb`) | Looped + top-K | `~28–34` / `~14–18` | **`20–26`** / **`11–14 tok/s`** | Same + mul-free `DQ4` + `dp4a` dense/ctrl |
| **`Inkling-2-Mini` `dubu-20gb`** | Apple M4 (`20gb`) | Looped + top-K | `~14–18 tok/s` | **`11–14 tok/s`** | Append-only `DepthBank` + `relpos` split-KV + `cmma8`/Metal fusion |
| **`Qwen3.8-Flash-Next` `UD-Q4_K_XL`** | Strix Halo (`100gb`) | `6.10 GiB` | `39.0 tok/s` | **`22–28 tok/s`**, **`pp 260–380`** | `moe_stage2_ggml_raw_with_scratch` + LDS LUTs + `Q5_1` `dp4a` + F16/GgmlRaw WMMA |
| **`Qwen3.8-Flash-Next` `UD-Q4_K_XL`** | 2× Strix Halo `PP2` | `~3.05 GiB/node` | `~36–42 tok/s` (serial PP) | **`20–26 tok/s`** | Same + warmup cell for `@512` JIT |
| **`HY4-Flash` `Q4_K_M_MTP_Q8_0`** | Strix Halo (1-node / 2-node) | SSD Engram + ~`5 GiB` | `~35–42` / `~22–28` | **`18–24 tok/s`** | Split-KV `relpos`/attention + LDS-WMMA `GgmlRaw` + fused `Q4K` `dp4a` |
| **`MiniMax-M3.1-Flash` `m31-1m-hq`** | 2× Strix Halo `TP2` | `3.63 GiB/node` | `~38–42 tok/s` (`15.3 ms` DRAM + `~8 ms` RDMA) | **`22–26 tok/s` (`38–46 ms`)**, `pp >= 240` | Fused RMSNorm+FWHT+`Q8_1`, `DQ4` dp4a Stage2, mul-free `DQ4`, `DQ3` DP4A, zero-copy RDMA, parallel router |
| **`DeepSeek-V4.1-Flash-1214` `deepseek41-2node-hq`** | 2× Strix Halo `TP2` (`200gb-2node`) | `3.00 GiB/node` + `189G` SSD | `~32–36 tok/s` (`12.6 ms` DRAM + `~5 ms` RDMA + SSD) | **`16–22 tok/s`**, `pp >= 220` | GPU CSA2 top-K, zero logits round-trip, batched `wo_a`, fused mHC/TP-AR, `Q8_0` `dp4a`, `DQ2`/`DQ3`, split-KV `csa2_flash_attn`, interleaved SSD Engram |
| **`DeepSeek-V4.1-Flash-1214` `deepseek41-220gb-hq`** | 2× Strix Halo `TP2` (`220 GiB` total) | `~3.85 GiB/node` + `189G` SSD | `~27–31 tok/s` (`16.2 ms` DRAM + `~5 ms` RDMA + SSD) | **`14–20 tok/s`**, `pp >= 220` | Zero 2-bit (`DQ3` + 5-layer `DQ4` down_exps + `Q8_0` dense + lossless `F8_E4M3` SSD Engram); `<= 109.77 GiB/node` @32K ctx |
| **`Inkling-2-Small` `Q8_0`** | `400gb-4node` | ~`12–14 GiB/node` (looped) | `~12–15 tok/s` (4-node) | **`10–13 tok/s`** | Benefits automatically from all `Inkling2` `DepthBank` + split-KV `relpos` + `dp4a` optimizations |

---

## 4. Cross-Platform Hardware Limits

- **Qualcomm Adreno X2-90 (`wgpu`):** `32,768` B shared-memory ceiling. Wide-residual shared buffers are capped via `sh_cap` so `nemochonk_synthetic_cpu_gpu_parity` passes (`3/3` `nemochonk` tests).
- **Apple M4 24 GiB (`metal-native`):** `20.40 GiB` allocatable and `32,768` B shared-memory ceiling. `gemma-4-31b-20gb` (`17.27 GiB` weights) hits `kIOGPUCommandBufferCallbackErrorTimeout` even at `batch=1, decode=4`.
