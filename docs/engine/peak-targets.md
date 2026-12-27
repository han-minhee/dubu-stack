# Peak performance targets

## 1. Roofline Physics Ceilings

Every model in `dubu-stack` operates in two distinct hardware regimes:

1. **Autoregressive Decode (`B = 1`) — Memory-Bandwidth + Launch + Comm + SSD Bound:**
   $$\text{tok/s}_{\text{ideal, 1-node}} = \frac{\text{BW}_{\text{STREAM}}}{B_{\text{weights, active}} + B_{\text{KV, active}} + B_{\text{SSM, R+W}}}$$
   $$\text{tok/s}_{\text{ideal, TP2}} = \frac{1}{\dfrac{B_{\text{node, active}}}{\text{BW}_{\text{STREAM}}} + N_{\text{AR}} \cdot t_{\text{RDMA, min}} + t_{\text{SSD}}}$$
   * **Unit convention:** `BW_STREAM` is decimal `GB/s` (`10^9 B/s`), while file sizes and KV/SSM buffers are reported in binary `GiB`/`MiB` (`1 GiB = 1.073741824 GB`). All ceilings below convert binary sizes to decimal bytes before dividing by `BW_STREAM`.
   * Measured sustained STREAM Read ceilings (`dubu bench hardware --suite synthetic`):
     * **Strix Halo `gfx1151`** (`256.0 GB/s` theoretical LPDDR5x-8000): **`238.1 GB/s`** (`93.0%` theoretical; 2-node cluster **`476.2 GB/s`**; dense `Q8_0` GEMV hits `235.7 GB/s` synthetic; practical dense model ceiling **`80–86%` STREAM** = `190–205 GB/s`; sparse MoE + routing/norm ceiling **`65–78%` STREAM** = `155–185 GB/s`).
     * **Adreno X2-90 `wgpu`** (`228.0 GB/s` theoretical): **`113.1 GB/s`** Read / **`152.1 GB/s`** Copy (practical `wgpu` ceiling **`105–125 GB/s`**).
     * **Apple M4 24 GiB `metal-native`** (`120.0 GB/s` theoretical): **`108.1 GB/s`** (`90.1%` theoretical).
   * Measured dual-node USB4-RDMA minimum floor (`N_AR` all-reduces per token):
     * Current IPC+RDMA exchange floor: **`~45–65 µs/AR`** (`55 µs/AR` midpoint; `~7.1 ms/tok` for 129 ARs on NemoChonk-Flash-422B, `~4.4 ms/tok` for 80 ARs on DeepSeek-V4.1-Flash, `~6.6 ms/tok` for 120 ARs on MiniMax-M3.1-Flash).
     * UMA zero-copy target (`hipHostRegister` mapped MRs + fused epilogue): **`~25–35 µs/AR`**.

2. **Prompt Prefill (`B >= 128..512`) — Compute (`WMMA` / `CMMA`) + Activation-Reuse Bound:**
   * Strix Halo (`gfx1151` `16×16×16` WMMA): **`~59.0 TFLOPS`** FP16/BF16 peak per node (`118.0 TFLOPS` 2-node TP2); **`~59.4 TOPS`** INT8 WMMA (`v_wmma_i32_16x16x16_iu8`, `118.8 TOPS` 2-node TP2) and **`~118.8 TOPS`** INT4 WMMA per node (`237.6 TOPS` 2-node TP2).
   * Apple M4 (`mac01`, 10 GPU cores, `8×8×8` `simdgroup_matrix`): **`~4.3 TFLOPS`** FP16 peak, **`108.1 GB/s`** sustained STREAM Read (`120.0 GB/s` theoretical).

3. **Campaign Peak Targets (`gpu01`, `gpu02`, `mac01` — Non-Speculative vs Speculative):**

| Model / Host | Metric | Baseline | Physics Ceiling | Non-Spec Target | Speculative Target |
| --- | --- | ---: | ---: | ---: | ---: |
| `qwen4-35b-a3b` `dubu-20gb` (`gpu01` 1N) | `tg64` / `pp512` | `45.70` / `945.11` | `86.8–91.7` / `10,409` | **`65–72`** / **`2,200–3,500`** | **`110–140 tok/s`** (MTP/Suffix) |
| `nemochonk-nano-42gb` (`gpu01` 1N) | `tg64` / `pp512` | `35.50` / `469.98` | `42.0` / `4,755` | **`38–40`** / **`1,100–1,600`** | **`65–85 tok/s`** (Native MTP) |
| `gemma-4-31b` `q8-0` (`gpu02` 1N) | `tg64` / `pp512` | `6.35` / `216.51` | `7.15` / `961` | **`6.6–6.8`** / **`450–600`** | **`9–13 tok/s`** (Suffix) |
| `gemma-4-31b` `dubu-28gb` (`gpu02` 1N) | `tg64` / `pp512` | `7.71` / `191.78` | `8.97` / `961` | **`8.1–8.4`** / **`450–600`** | **`11–16 tok/s`** (Suffix) |
| `muse-glimmer-1.5` `dubu-20gb` (`gpu02` 1N) | `tg64` / `pp512` | `10.95` / `288.22` | `13.98` / `1,172` | **`12.2–12.8`** / **`600–750`** | **`25–35 tok/s`** (DFlash2/Suffix) |
| `deepseek-4-1-flash` `200gb-2node` (TP2) | `tg32` / `pp512` | `17.98` / `123.31` | `30.7–33.5` / `3,777` | **`24–27`** / **`500–900`** | **`35–50 tok/s`** (Suffix/MTP) |
| `nemochonk-flash-422b` `200gb-2node` (TP2) | `tg32` / `pp512` | `15.34` / `229.88` | `19.7–20.8` / `2,766` | **`17.5–19.0`** / **`600–1,000`** | **`25–35 tok/s`** (Suffix/MTP) |
| `gemma4-20gb` / `muse-20gb` (`mac01` M4) | Full decode & `B=8..32` | Timeout / `L0 6.91ms` | `~6.0` / `~6.4 tok/s` | **No timeout; `>= 85%` STREAM (`92–100 GB/s`); `1.3–1.8×` prefill** | **`1.4–2.5×`** (Suffix/DFlash2) |
| `starter.gguf` (`mac01` M4) | Greedy decode | `126.93 tok/s` | — | **`>= 135 tok/s`** | — |

---

## 2. Primary Catalog Models — Strix Halo (`gfx1151`) Peak Matrix

Decode ceilings assume `238.1 GB/s` STREAM Read per node, `Q8` KV cache (`kv_row_pad_bytes = 128`) at `ctx = 2048`, and `55 µs/AR` midpoint for TP2 (`25–35 µs/AR` zero-copy target noted in parentheses where applicable). `bpd` excludes `token_embd` (single row lookup) and includes `output_head`.

| Model / Variant | Topology | Active Weights / Node | Non-Weight / Tok (KV + SSM + AR) | Physics Ceiling (Weights Only) | Physics Ceiling (+KV/SSM@2K & AR) | Reachable Decode Target | Linear Prefill Ceiling (`59 TF/N`) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **`gemma-4-31b` `bf16`** | 1N (`gpu01`) | `57.20 GiB` | `650 MiB` KV | `3.88 tok/s` | **`3.83 tok/s`** | **`3.2–3.5 tok/s`** | `961 tok/s` |
| **`gemma-4-31b` `q8-0`** | 1N (`gpu01`) | `30.39 GiB` | `650 MiB` KV | `7.30 tok/s` | **`7.15 tok/s`** | **`6.2–6.6 tok/s`** | `961 tok/s` |
| **`gemma-4-31b` `dubu-28gb`** | 1N (`gpu01`) | `24.08 GiB` | `650 MiB` KV | `9.21 tok/s` | **`8.97 tok/s`** | **`7.5–8.2 tok/s`** | `961 tok/s` |
| **`gemma-4-31b` `q4-k-m`** | 1N (`gpu01`) | `17.07 GiB` | `650 MiB` KV | `12.99 tok/s` | **`12.53 tok/s`** | **`10.2–11.2 tok/s`** | `961 tok/s` |
| **`gemma-4-31b` `dubu-20gb`** | 1N (`gpu01`) | `16.08 GiB` | `650 MiB` KV | `13.79 tok/s` | **`13.26 tok/s`** | **`10.8–11.8 tok/s`** | `961 tok/s` |
| **`muse-glimmer-1-5` `q8-0` / `dubu-42gb`** | 1N (`gpu01`) | `26.25 GiB` | `104 MiB` KV | `8.45 tok/s` | **`8.42 tok/s`** | **`7.1–7.6 tok/s`** | `1,172 tok/s` |
| **`muse-glimmer-1-5` `dubu-28gb`** | 1N (`gpu01`) | `23.74 GiB` | `104 MiB` KV | `9.34 tok/s` | **`9.30 tok/s`** | **`7.7–8.3 tok/s`** | `1,172 tok/s` |
| **`muse-glimmer-1-5` `ud-q6-k-xl`** | 1N (`gpu01`) | `23.11 GiB` | `104 MiB` KV | `9.59 tok/s` | **`9.55 tok/s`** | **`7.8–8.5 tok/s`** | `1,172 tok/s` |
| **`muse-glimmer-1-5` `dubu-20gb`** | 1N (`gpu01`) | `15.76 GiB` | `104 MiB` KV | `14.07 tok/s` | **`13.98 tok/s`** | **`11.2–12.2 tok/s`** | `1,172 tok/s` |
| **`muse-glimmer-1-5` `ud-q4-k-xl`** | 1N (`gpu01`) | `13.58 GiB` | `104 MiB` KV | `16.33 tok/s` | **`16.21 tok/s`** | **`12.8–14.0 tok/s`** | `1,172 tok/s` |
| **`qwen4-35b-a3b` `bf16`** (`ssd` PLE) | 1N (`gpu01`) | `~6.23 GiB` | `120 MiB` SSM + `30 MiB` KV | `35.6 tok/s` | **`34.8 tok/s`** | **`24–29 tok/s`** | `10,409 tok/s` |
| **`qwen4-35b-a3b` `q8-0` / `dubu-42gb`** (`ssd` PLE) | 1N (`gpu01`) | `3.31–3.39 GiB` | `120 MiB` SSM + `30 MiB` KV | `65.4–67.0 tok/s` | **`62.5–64.1 tok/s`** | **`45–53 tok/s`** | `10,409 tok/s` |
| **`qwen4-35b-a3b` `ud-q4-k-xl`** (`ssd` PLE) | 1N (`gpu01`) | `2.73–2.95 GiB` | `120 MiB` SSM + `30 MiB` KV | `75.2–81.3 tok/s` | **`71.5–77.1 tok/s`** | **`48–58 tok/s`** | `10,409 tok/s` |
| **`qwen4-35b-a3b` `dubu-20gb`** (`ssd` PLE) | 1N (`gpu01`) | `2.27–2.40 GiB` | `120 MiB` SSM + `30 MiB` KV | `92.4–97.9 tok/s` | **`86.8–91.7 tok/s`** | **`58–70 tok/s`** | `10,409 tok/s` |
| **`nemochonk-nano-95b-a7b-preview` `mxfp4`** | 1N (`gpu01`) | `~9.20 GiB` | `48 MiB` SSM + `12 MiB` KV | `24.1 tok/s` | **`23.9 tok/s`** | **`17–20 tok/s`** | `4,755 tok/s` |
| **`nemochonk-nano-95b-a7b-preview` `dubu-56gb`** | 1N (`gpu01`) | `~5.54 GiB` | `48 MiB` SSM + `12 MiB` KV | `40.0 tok/s` | **`39.5 tok/s`** | **`28–33 tok/s`** | `4,755 tok/s` |
| **`nemochonk-nano-95b-a7b-preview` `dubu-42gb`** | 1N (`gpu01`) | `~5.21 GiB` | `48 MiB` SSM + `12 MiB` KV | `42.5 tok/s` | **`42.0 tok/s`** | **`30–35 tok/s`** | `4,755 tok/s` |
| **`nemochonk-flash-422b-a24b-preview` `mxfp4`** | 1N (`480gb`) | `~31.64 GiB` | `100 MiB` SSM + `18 MiB` KV | `7.01 tok/s` | **`6.98 tok/s`** | **`5.5–6.2 tok/s`** | `1,383 tok/s` |
| **`nemochonk-flash-422b-a24b-preview` `dubu-180gb`** | 1N | `~16.13 GiB` | `100 MiB` SSM + `18 MiB` KV | `13.75 tok/s` | **`13.65 tok/s`** | **`10.5–11.8 tok/s`** | `1,383 tok/s` |
| **`nemochonk-flash-422b-a24b-preview` `dubu-200gb-2node`** | 2N TP2 | `~9.62 GiB/N` | `50 MiB` SSM + `18 MiB` KV + `129 ARs` (`~7.1→3.9 ms`) | `23.0 tok/s` (DRAM) | **`19.7 tok/s`** (`~20.8` zc) | **`14.5–17.0 tok/s`** | `2,766 tok/s` |
| **`deepseek-4-1-flash` `dubu-200gb-2node`** (`ssd` Engram) | 2N TP2 | `~5.88–6.03 GiB/N` | `22 MiB` KV + `80 ARs` (`~4.4→2.4 ms`) + `~0.5–1 ms` SSD | `36.8–37.7 tok/s` (DRAM) | **`30.7–31.8 tok/s`** (`~33.5` zc) | **`21–26 tok/s`** | `3,777 tok/s` |

*(Notes: `qwen4-35b-a3b` `dubu-28gb` is held back pending mixed-precision investigation. `gemma-4-31b` `q4-k-m` file size is `17.07 GiB`, corrected from legacy `18.80 GiB`. `deepseek-4-1-flash` `dubu-200gb-2node` active per-node weights are `~5.88–6.03 GiB/N` for `Q8_0` dense/attn/shared/head + `DQ2/DQ3` routed experts, replacing the inconsistent legacy `3.00 GiB/node` figure.)*

---

## 3. Secondary / Non-Catalog Reference Targets (Corrected Units)

| Model / Variant | Host / Mode | Active Weights / Node | Physics Ceiling (`238.1 GB/s`) | Reachable Target | Key Bottlenecks |
| --- | --- | ---: | ---: | ---: | --- |
| **`Gemma-4-31B-it` `Q4_K_M`** | Adreno X2-90 (`28gb`) | `17.07 GiB` | `~6.2–8.3 tok/s` | **`5.6–6.2 tok/s`**, `pp >= 30` | 2-row-per-plane `Q4K` `gate_up_act` on Adreno `wgpu` |
| **`Inkling-2-Mini` `Q8_0` / `dubu-28gb`** | Strix Halo (`42gb+` / `28gb`) | Looped + top-K | `~23–28` / `~26–32 tok/s` | **`18–24`** / **`20–26 tok/s`** | Split-KV `relpos_flash_attention`, append-only `DepthBank`, fused `dp4a` |
| **`Inkling-2-Mini` `dubu-20gb`** | Apple M4 (`20gb`) | Looped + top-K | `~13–17 tok/s` | **`11–14 tok/s`** | Append-only `DepthBank` + `relpos` split-KV + `cmma8`/Metal fusion |
| **`Qwen3.8-Flash-Next` `UD-Q4_K_XL`** | Strix Halo (`100gb`) | `6.10 GiB` | `36.3 tok/s` | **`22–28 tok/s`**, `pp 260–380` | `GgmlRaw` grouped MoE, LDS LUTs, `Q5_1` `dp4a`, F16/GgmlRaw WMMA |
| **`HY4-Flash` `Q4_K_M_MTP_Q8_0`** | Strix Halo (1N / 2N) | SSD Engram + `~5 GiB` | `~33–40` / `~21–27 tok/s` | **`18–24 tok/s`** | Split-KV attention + LDS-WMMA `GgmlRaw` + fused `Q4K` `dp4a` |
| **`MiniMax-M3.1-Flash` `m31-1m-hq`** | 2× Strix Halo TP2 | `3.63 GiB/N` | `~43 tok/s` (`16.4 ms` DRAM + `~6.6 ms` RDMA) | **`22–26 tok/s`**, `pp >= 240` | Fused RMSNorm+FWHT+`Q8_1`, `DQ4`/`DQ3` DP4A, zero-copy RDMA, parallel router |
| **`DeepSeek-V4.1-Flash-1214` `deepseek41-220gb-hq`** | 2× Strix Halo TP2 (`220 GiB`) | `~6.5–7.0 GiB/N` + `189G` SSD | `~26–29 tok/s` (incl. RDMA+SSD) | **`14–20 tok/s`**, `pp >= 220` | Zero 2-bit (`DQ3` + 5L `DQ4` `down_exps` + `Q8_0` dense + `F8_E4M3` SSD Engram) |
| **`Inkling-2-Small` `Q8_0`** | `400gb-4node` | `~12–14 GiB/N` (looped) | `~11–14 tok/s` (4-node) | **`10–13 tok/s`** | Shared `Inkling2` `DepthBank` + split-KV `relpos` + `dp4a` |

---

## 4. Cross-Platform Hardware Limits

- **Qualcomm Adreno X2-90 (`wgpu`):** `32,768` B shared-memory ceiling. Wide-residual shared buffers are capped via `sh_cap` so `nemochonk_synthetic_cpu_gpu_parity` passes (`3/3` `nemochonk` tests).
- **Apple M4 24 GiB (`metal-native`):** `20.40 GiB` allocatable and `32,768` B shared-memory ceiling. `periodic_batch_sync_stride = Some(4)` prevents `kIOGPUCommandBufferCallbackErrorTimeout` on 20 GiB UMA models (including `gemma-4-31b-20gb` and `muse-glimmer-1.5-30b-20gb`).

---

## 5. Verified Shipping Defaults & Opt-In Knobs

Detailed per-run measurements, baselines, hardware provenance, parity logs, and limits are recorded externally in the DUBU Linear project (`Benchmarks` and `Worklogs`) rather than in Git.

### Shipping defaults (enabled automatically when eligible)

| Platform / Scope | Behavior | Guard / Details |
| --- | --- | --- |
| **AMD Strix Halo `gfx1151` (HIP)** | T1 Wave32 WMMA `Q8_0SoA` prefill GEMM (`128×128×64`, single-buffer `36,864 B` LDS) | `k_split == 1` and `batch >= 64` on `with_scratch` path; split-K enabled when `batch >= 64` and `t1_tiles * k_split >= 48`. Disable with `DUBU_DEV_Q8_GEMM_T1=0`. |
| **AMD Strix Halo `gfx1151` (HIP)** | Vectorized MoE UProg24 LDS weight commits (`uint4` / `ds_store_b128`) | Always active on eligible Wave32 `gfx1151` MoE paths; zero VGPR spills. |
| **AMD Strix Halo `gfx1151` (HIP)** | Paged-KV LDS FlashAttention-2 (`D = 64..512`) | Automatically selected when scratch `> 256 MiB` (or forced via `DUBU_DEV_PAGED_LDS_FA=1`; disable via `DUBU_DEV_NO_PAGED_LDS_FA=1`). |
| **Apple M4 `metal-native` (`<= 32 GiB`)** | Model-size-aware prefill microbatch (`ComputePlan::prefill_batch_cap`) | Total weights `<= 6 GiB` -> `128` (requires `AppleCmma8x8`); `> 6 GiB` -> `32`. Explicit `engine.max_batch` / `--max-batch` remains a cap. |
| **Apple M4 `metal-native`** | Periodic prefill batch sync stride (`Some(4)`) | Prevents `IOGPU` command-buffer timeouts on 20 GiB UMA models. Override with `DUBU_METAL_SYNC_STRIDE`. |
| **Qualcomm Adreno X2-90 (`wgpu`)** | Compact `148 B` `Q4_K` SoA scale layout (`-7.50%` weight bytes) | Default on for `QualcommAdreno` when layout-supported; off on all non-Adreno devices. Disable with `DUBU_Q4K_COMPACT=0`. |
| **Qualcomm Adreno X2-90 (`wgpu`)** | CubeCL `DEFAULT_TASKS_MAX = 16` & Vulkan-WGSL no-FMA lowering | Pinned via `dubu-cubecl` `c830d3c9`; reduces decode submit latency. |
| **Speculative Decoding (all backends)** | Sparse-MoE `ngram` verify gate (`n_experts >= 32 && used >= 4`) | Disables ungraphed sparse-MoE verify when `1 + draft_k` exceeds graphed verify batch and no `expert_budget` is set (`DUBU_SPEC_MOE_GATE=0` opts out). |
| **Speculative Decoding (`Gemma4`)** | Bit-exact `Q8_1_BlockSum` verify projections, `draft_k <= 7` (`verify_k <= 8`), and `kv_span < 64` verify gate | Shared `context_safe_verify_draft` gate across ngram, MTP, self-draft, NPU draft, dflash2, batcher suffix, and distributed verify callers. |

### Opt-in experimental & diagnostic knobs (default OFF)

| Env var / config | Purpose | Why kept opt-in |
| --- | --- | --- |
| `DUBU_QWEN4_MOE_SUPERTILE=3` | Qwen4 32-slot expert super-tile MoE prefill (`0..=3`) | Large-batch prefill win (`pp512`), but ~5 s one-time strict HIPRTC compile and small-batch (`pp64`) regression. |
| `DUBU_QWEN4_HC_FAST=1` | Qwen4 fused 64-token HC collapse + slim norm | Prefill-only win when combined with `SUPERTILE=3`. |
| `DUBU_DEV_Q8_T1_DIET=1` + `DUBU_DEV_Q8_T1_GATE_UP=1` | T1 loop-diet + Variant C fused gate/up + strict GLU epilogue | Win on `gemma-4-31B` Q8_0 `pp512`, but diet alone slightly regresses non-fused GEMMs and `M=100` shapes. |
| `DUBU_DEV_Q8_GEMM_T1_XQ8=1` / `_RASTER=moe` / `DUBU_DEV_HIPRTC_MCUMODE=1` | Pre-quantized X, MoE raster, `-mcumode` HIPRTC flags | Not bit-identical (`XQ8`) or slower on measured dense shapes. |
| `DUBU_Q4K_PREFILL_DP4A=1|2` | Adreno Q4_K SoA `dp4a` (`=1`) or exact f32 nibble (`=2`) prefill | `=1` drifts greedy tokens on multi-prompt Gemma4 and Qwen3 checks; `=2` is exact but ~23–29% slower. |
| `DUBU_DN_PREFILL_WY=1` | Wave32 chunked WY DeltaNet prefill | Regresses `B=512` vs register-only path on measured models. |
| `DUBU_DEV_HIPRTC_MOE_WMMA=1` | Grouped tile-16 INT8 WMMA MoE | Opt-in pending broader model parity coverage. |
| `DUBU_QWEN4_GPU_GRAPH=1` / `DUBU_STANDARD_GPU_GRAPH=1` | HIP graph capture toggles | `qwen4` graph diverges on legacy path; `Standard` decode is bandwidth-bound. |
| `DUBU_SPEC_ADAPTIVE_K=1` | Acceptance-EMA adaptive ngram draft horizon | Workload-dependent opt-in (`1..=8` LowBit, `1..=15` Q8_0). |
| `engine.speculative.suffix_batcher=true` (`DUBU_SPEC_SUFFIX_BATCHER=1`) | Batcher suffix speculation with `strategy=suffix` | Opt-in; `kv_span < 64` gate active on `Gemma4`. |
| `CUBECL_METAL_CONCURRENT=adaptive` | Metal adaptive concurrent dispatch with large-grid guard | Helps small Qwen3 prefill; default remains serial for 20 GiB UMA stability. |
| `DUBU_UNSAFE_MAX_BATCH=1` | Bypasses safe platform microbatch caps | Can cause swap thrash or timeouts on constrained UMA hosts. |
