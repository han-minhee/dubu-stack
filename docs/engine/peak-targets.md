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
   * Strix Halo (`gfx1151` `16×16×16` WMMA): **`~59.0 TFLOPS`** FP16/BF16 peak per node (`118.0 TFLOPS` 2-node TP2); **`~118.0 TOPS`** INT8 WMMA (`v_wmma_i32_16x16x16_iu8`) per node (`236.0 TOPS` 2-node TP2).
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
- **Apple M4 24 GiB (`metal-native`):** `20.40 GiB` allocatable and `32,768` B shared-memory ceiling. `gemma-4-31b-20gb` (`17.27 GiB` weights) hits `kIOGPUCommandBufferCallbackErrorTimeout` even at `batch=1, decode=4`.

---

## 5. Verified Cross-Stack Campaign Measurements (2026-12-25)

Measured with verified task branches (companion repos kept unpushed during local verification):
- `dubu-stack` `feat/gfx1151-peak-opt` (HIP graphs w/ `qwen4` `layer.ple.is_none()` guard, zero-copy UMA TP2 RDMA, fused `dsv41_mhc_post_add_peer_bf16_w32`, multi-wave `gemv_u3_u2_sdot4_mw_w32`, `B=2..8` batch sweep kernels)
- `dubu-stack` `feat/metal-m4-peak` (`2006e715ffbf717fefad8ebe88ca90d4f5f0b2cf`: Apple M4 `cmma8` `64x8`/`64x16`/`64x32`, branchless `u32` RQ loader, `hc=4` warp-shuffle Sinkhorn)
- `cubecl` `feat/cubecl-peak-opt` (`9644d590d03bab7bb85ec369d942a0c66cf45f91`: native HIP `__builtin_amdgcn_sudot4`/`sdot4`, 32-slot stack binding array, Metal `MTLMathMode::Relaxed` + `Precise`, non-`Shared` `simdgroup_store` barrier drop, `__restrict__` MSL signatures)
- `usb4-rdma` `feat/rdma-peak-opt` (`71e640af1073031a407abb88c8ae7eca6afa22b7` + `32e072a7df5259ef6cdc57549d3ff2d7a9ac7d41`: direct `DirectRings` zero-copy `io_uring` worker, express `ctrl_tx_slots`, `64 KiB` pre-registered `WriteFixed` staging)

### Strix Halo (`gpu01` + `gpu02`, `gfx1151`, `dubu-p4` + `cubecl` `9644d590` + `usb4-rdma` W2)

| Model / Variant | Topology | `pp512` (tok/s) | Decode (tok/s) | Eff. BW | Launches | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`qwen4-35b-a3b` `dubu-20gb`** | 1N | **`945.11`** (P2 `804.43`, **+17.5%**) | `tg64 45.70` | `89.37 GB/s` (37.4%) | `55,745` | Exact greedy parity; `qwen4` PLE graph guard |
| **`nemochonk-nano-42gb`** | 1N | `431.39` (P2 `469.98`, cold warmup) | **`tg64 35.50`** (P2 `34.24`, **+3.7%**) | `111.29 GB/s` (46.5%) | `20,196` | Exact greedy parity |
| **`gemma-4-31b` `q8-0`** | 1N | `216.51` (P2 `216.76`) | `tg64 6.35` | `207.79 GB/s` (87.2%) | **`24,878`** (P2 `39,038`, **-36.3%**) | Reverted regressing `gate_up_act_64x64` (`-20%`) |
| **`gemma-4-31b` `dubu-28gb`** | 1N | `191.78` (P2 `191.96`) | `tg64 7.71` | `199.09 GB/s` (83.6%) | **`40,232`** (P2 `65,012`, **-38.1%**) | Reverted regressing `uprog45/46/u8_h` + `rq_64x128` |
| **`muse-glimmer-1.5` `dubu-20gb`** | 1N | `288.22` (P2 `288.74`) | `tg64 10.95` | `185.08 GB/s` (77.7%) | **`45,457`** (P2 `70,209`, **-35.3%**) | Exact greedy parity |
| **`deepseek-4-1-flash` `200gb-2node`** | 2N TP2 | **`123.31`** (P2 `121.23`, **+1.7%**) | `tg32 17.98` (P0 `16.18`, **+11.1%**) | `154.31 GB/s` (32.3%) | **`43,504`** (P2 `46,064`, **`-2,560`**) | Fused zero-copy `dsv41_mhc_post_add_peer_bf16_w32`; `ssd stall=3,279 ms` (`DirectBlockPool`) |
| **`deepseek-4-1-flash` (`[dsv41-prof]`)** | 2N TP2 | `pp64 82.30` | `tg16 15.91` (P2 `15.69`) | `136.50 GB/s` | `24,427` (P2 `25,627`) | `mhc_engram 10.96 -> 8.06 ms` (**-26.5%**); `comm (1280 AR) 172.0 -> 94.8 ms` (**-44.9%**, `74.1 µs/AR`) |
| **`nemochonk-flash-422b`** | 2N TP2 | **`229.88`** (P2 `222.66`, **+3.2%**) | **`tg32 15.34`** (P2 `15.27`) | **`224.99 GB/s`** (47.1%) | `23,462` | `comm (4160 AR) 562.5 -> 440.3 ms` (**-21.7%**); coherent greedy parity restored |

*(Opt-in note: HIPRTC dense GEMV dispatches `try_gemv_u3_u2_sdot4`/`try_gemv_uprog24_sdot4` are gated behind `DUBU_DEV_HIPRTC_GEMV=1` after A/B showed native CubeCL `sudot4` outperformed them on decode and resolved TP2 `nemo-flash` greedy divergence. `qwen4` `can_graph_qsa_ffn` was removed after `synthetic_qwen4_uma_shard_uprog24_q8_ple_parity` caught `batch=3` `mad=0.9067`.)*

### Apple M4 (`mac01`, `metal-native`, `feat/metal-m4-peak` `2006e715` + `cubecl` `9644d590`)

- **`gemma4-20gb L0` (KV=0)**: `B=8` `18.339 -> 7.004 ms` (**2.62x**; w/ `cubecl` `6.910 ms`), `B=16` `24.337 -> 9.540 ms` (**2.55x**; w/ `cubecl` `9.231 ms`), `B=32` `25.178 -> 15.477 ms` (**1.63x**; w/ `cubecl` `14.530 ms`).
- **`gemma4-20gb L5` (KV=0)**: `B=8` `25.045 -> 8.790 ms` (**2.85x**, FFN **3.12x**), `B=16` `32.038 -> 12.418 ms` (**2.58x**), `B=32` `33.305 -> 20.694 ms` (**1.61x**).
- **`muse-20gb L0` (KV=0)**: `B=8` `15.051 -> 7.479 ms` (**2.01x**; w/ `cubecl` `7.439 ms`), `B=16` `29.121 -> 9.812 ms` (**2.97x**), `B=32` `30.035 -> 15.226 ms` (**1.97x**).
- **Synthetic (`cubecl` `9644d590`)**: `Prefill GEMM Q4_K SoA B=64` `1.246 -> 1.172 ms` (`1.83 eff TFLOPS`, beats `metal` `1.240 ms`); `dq4_full [12288x6144] B=128` `8.085 -> 7.392 ms` (**-8.6%**); `Sinkhorn mHC` `0.037 -> 0.031 ms` (`0.030 ms` w/ `cubecl`); `starter.gguf` `126.93 tok/s` (vs `metal` `122.05 tok/s`).

### Physical Dual-Stream `USB4STREAM` (`gpu01` + `gpu02`, `usb4-rdma` `71e640af` + `32e072a7`)

- Progression `opt3 -> W1 -> W2` (`-b uring`, Gen3x2 single cable, 50.03%/49.97% link balance):
  - `64 B rdma_send_recv` p50: `73.4 -> 13.7 -> 13.4 µs` (**5.48x**)
  - `64 B rdma_write` p50: `60.4 -> 49.6 -> 43.2 µs` (**-28.5%**)
  - `4 KiB rdma_read` p50/p99: `50.0/79.9 -> 30.5/36.3 -> 30.1/33.6 µs` (**-39.8% / -57.9%**)
  - `4 KiB rdma_send_recv` p50/p99: `80.5/1058 -> 19.2/22.4 -> 18.7/23.6 µs` (**4.30x p50**)
  - `1 MiB rdma_read_uni`: `0.676 -> 2.472 -> 2.521 GB/s` (**3.73x**); `1/4/16 MiB rdma_duplex` W1 peak **`5.435 / 5.443 / 5.278 GB/s`**, W2 `5.227 / 5.176 / 5.025 GB/s`
  - Host `f32` SUM AllReduce `64 KiB` p50/p99: `95.9/107.2 -> 80.3/97.9 -> 77.1/87.6 µs` (**-19.6%**)

---

## 6. Verified Crazy-Peak Campaign Measurements (2026-12-25, `feat/crazy-peak-opt`)

Measured across `dubu-stack` `feat/crazy-peak-opt` (off `999a81e`), `cubecl` `feat/cubecl-peak-opt` (`9644d590` + `'g'` tier `(64, 384, 512, 3)`), and live `usb4-rdma` Wave 2 (`32e072a`, `-b uring`).

### Strix Halo (`gpu01`, `gpu02`, `gfx1151`, TP2 via `192.168.1.20:18640`)

| Model / Variant | Topology | Mode / Build | `pp512` (tok/s) | Decode (tok/s) | Eff. BW | Launches | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **`qwen4-35b-a3b` `dubu-20gb`** | 1N (`gpu01`) | `dubu-w3` (non-spec) | `803.45–945.97` | `tg64 45.28` | — | `55,745` | `QWEN4_W3_PARITY_EXACT`; persistent `scratch.q4_ple_emb`; `qwen4` graphs reverted (`QWEN4_GRAPH_PARITY_DIFF`); `ngram` regressed to `31.92` |
| **`nemochonk-nano-42gb`** | 1N (`gpu01`) | `dubu-w2` (non-spec) | **`470.32`** (W1 `388.53`, **+21.1%**) | `tg64 35.41` | — | **`13,116`** | `LinuxIoUringSqpollIopoll` (`direct_io=true`); `WY=1` slower (`385.29 / 32.90`); `ngram` regressed to `27.02` |
| **`gemma-4-31b` `q8-0`** | 1N (`gpu02`) | `dubu-w2` (I8 WMMA ON) | **`216.96`** (OFF `214.02`, **+1.4%**) | `tg64 6.20` (OFF `6.23`) | `202.82 GB/s` | — | `GEMMA4_Q8_I8_PARITY_EXACT` token-for-token |
| **`gemma-4-31b` `dubu-28gb`** | 1N (`gpu02`) | `dubu-w2` (I8 WMMA ON) | **`186.18`** (OFF `171.43`, **+8.6%**) | `tg64 7.51` | — | — | Double-buffered RQ/uprog24 + W8A8 INT8 WMMA |
| **`gemma-4-31b` `dubu-28gb`** | 1N (`gpu02`) | `dubu-w2` (`ngram` spec) | `191.11` | **`tg64 10.09`** (**+34.4%** vs `7.51`) | **`260.56 GB/s`** (`127.2%`) | — | `29/29 = 100%` draft acceptance |
| **`muse-glimmer-1.5` `dubu-20gb`** | 1N (`gpu02`) | `dubu-w2` (non-spec / `ngram`) | `288.64` | `tg64 10.74` -> **`12.19`** (**+13.5%**) | **`206.03 GB/s`** (`100.6%`) | — | `29/29 = 100%` draft acceptance |
| **`deepseek-4-1-flash` `200gb-2node`** | 2N TP2 | Baseline -> W1 -> W2 | `123.31 -> 128.73 -> 126.70` | `tg32 17.98 -> tg64 18.41 -> 18.40` | — | `80,574 ->` **`53,938`** (**-33.1%**) | `pre-attn` + `wo` HIP graphs; `stall=3,279 -> 1,746.85 ms` (`LinuxIoUringSqpoll`) |
| **`deepseek-4-1-flash` `200gb-2node`** | 2N TP2 | W3 Doorbell OFF -> **ON** | `141.62 -> 129.42` | `tg64 18.91 ->` **`19.14`** (**+6.5%** vs `17.98`) | **`164.27 GB/s`** | `53,938` | `comm (5120 AR): 544.7 ->` **`425.8 ms`** (`106.4 -> 83.2 µs/AR`, **-21.8%**) |
| **`nemochonk-flash-422b` `200gb-2node`** | 2N TP2 | Baseline -> W1 (`NO_FUSE`/`FUSE`) | `229.88 -> 221.80 / 208.61` | `tg32 15.34 -> tg64 15.63 / 15.97` | — | `41,704 -> 37,776` | Packed `moe-b12` AR: `8,320 -> 6,052 ARs` (**-27.3%**) |
| **`nemochonk-flash-422b` `200gb-2node`** | 2N TP2 | W3 Doorbell OFF -> **ON** | `230.99 -> 229.68` | `tg64 16.23 ->` **`16.58`** (**+8.1%** vs `15.34`) | **`243.15 GB/s`** (`59.4%`) | **`37,410`** | `comm (6052 AR): 536.5 ->` **`533.5 ms`** (`88.2 µs/AR`, **-33.7%** vs W1 `804.7 ms`) |

*(Key findings: `qwen4-35b-a3b` 512-token prefill profile showed MoE experts `243.61 ms (44.1%)`, DeltaNet `132.63 ms (24.0%)`, HC `102.70 ms (18.6%)`. `ngram` speculative decoding yielded strong speedups on dense models while regressing on sparse MoE due to ungraphed `batch=6` and extra active experts. Coherent UMA GPU-to-CPU doorbell ran cleanly across 11,172+ ARs with zero timeouts.)*

### Apple M4 (`mac01`, `metal-native`, `cubecl-metal` `'g'` tier `(64, 384, 512, 3)`)

| Model / Variant | Mode / Tier | Prefill (tok/s) | Decode (tok/s) | Eff. BW | Launches | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`gemma4-20gb` full model** | Non-spec (`g=32`, clean pre-swap) | `pp32 30.10` | **`tg16 5.64`** | **`97.23 GB/s`** (**90.0%** STREAM) | — | Previously timed out; zero timeout (`934M` swap recheck: `g=64 3.81`, `g=32 4.46`) |
| **`gemma4-20gb` layers** | `g=32`, KV=0 vs 2026-12-24 | `L0 B=4: 17.206 -> 5.107 ms` (**3.37×**); `B=32: 26.181 -> 15.197 ms` (**1.72×**) | `L0 B=1: 3.432 -> 3.124 ms` (**1.10×**) | — | — | `L5 B=4: 24.841 -> 6.122 ms` (**4.06×**); `L5 B=32: 40.413 -> 19.063 ms` (**2.12×**) |
| **`muse-20gb` layers** | `g=32`, KV=0 vs 2026-12-24 | `L0 B=4: 28.981 -> 6.011 ms` (**4.82×**); `B=32: 28.670 -> 20.085 ms` (**1.43×**) | `L0 B=1: 3.716 -> 3.675 ms` | — | — | `L3 B=4: 30.020 -> 7.352 ms` (**4.08×**); `L3 B=32: 29.377 -> 22.902 ms` (**1.28×**) |
| **`muse-20gb` full model** | Non-spec (`dubu-m4b`, `g=64`) | `pp32 35.43` | **`tg16 5.95`** | **`100.66 GB/s`** (**93.1%** STREAM) | `19,802` | Zero timeout |
| **`muse-20gb` full model** | `ngram` spec (`dubu-m4-final`, `g=64`) | `pp32 37.10` | **`tg16 8.97`** (**+50.8%** vs `5.95`) | **`151.66 GB/s`** (`195.2%`) | **`10,388`** | `6/6 = 100%` draft acceptance |
| **`starter.gguf`** | Non-spec (`dubu-m4b`, `g=64`) | **`pp128 986.36`** | `tg64 122.64` (`100.0%`) | — | `24,671` | `metal-native` `g=32`: `961.23 / 116.64` |
| **`starter.gguf`** | `ngram` spec (`dubu-m4-final`, `g=64`) | `pp128 968.38` | **`tg64 207.09`** (**+63.2%** vs `126.93`) | **`131.14 GB/s`** (`168.8%`) | **`10,847`** | `36/36 = 100%` draft acceptance |

---

## 7. Verified Single-Node Peak Measurements (2026-12-26, Waves 1–4A)

Measured with `dubu-stack` (`feat/single-node-peak-opt`) and `cubecl` (`feat/cubecl-single-node-peak` -> `dubu`). `win02` was unreachable (SSH port 22 closed/timeout).

### Strix Halo `gfx1151` (`gpu01` / `gpu02`, ROCm HIP)

- **Wave 1 (`cubecl`):** `STREAM Read 237.0 -> 239.8 GB/s`; `GEMV Q8_0 +31.8%`, `SwiGLU +61.5%`, `DQ4 +12–38%`.
- **Waves 2–3B (`dubu-w3` / `dubu-w3b`, exact greedy parity on default paths):**
  - `gpu01` `qwen4-35b-a3b-20gb`: `pp512 933.91 -> 967.77 (+3.6%)`, `tg256 45.11` (`88.22 GB/s`). Opt-in `DUBU_QWEN4_GPU_GRAPH=1` dropped `tg256` launches `221,863 -> 46,163` but diverged after `" Paris,"` and dipped to `44.53 tok/s`; kept opt-in pending state-capture fix.
  - `gpu01` `mistral-5-nano-42gb`: `pp512 467.42 -> 491.30 (+5.1%)`, `tg64 35.58 -> 35.71` (`111.96 GB/s`).
  - `gpu02` `gemma-4-31b-28gb`: `pp512 191.41 -> 224.12 (+17.1%)`, `tg64 7.70` (`198.86 GB/s`, `97.1%` peak).
  - `gpu02` `Qwen3-4B-Q4_K_M`: `pp512 1855.05 -> 1859.64`, `tg256 52.83 -> 52.96` (`134.46 GB/s`, `65.7%` peak). Opt-in `DUBU_STANDARD_GPU_GRAPH=1` cut `tg256` launches **33×** (`121,649 -> 3,683`) with exact greedy parity; decode is `Q4_K` GEMV-bandwidth-bound rather than launch-bound.
  - `gpu02` `muse-glimmer-1.5-30b-20gb`: `pp512 288.91 -> 286.27`, `tg64 10.99 -> 11.00` (`185.92 GB/s`).
  - `gpu02` `gemma-4-31B-it-Q4_K_M`: `pp512 281.06 -> 281.01`, `tg64 10.43 -> 10.42` (`193.89 GB/s`).
- **Wave 2D opt-in gates:** `deltanet_wy_prep_w32`/`recurrence_w32` (`DUBU_DN_PREFILL_WY=1`) and `causal_flash_attn_paged_wmma_d*` (`DUBU_DEV_PAGED_LDS_FA=1` or scratch `> 256 MiB`) are opt-in after `B=512` ablations showed regressions; `moe_wmma_i8_enabled()` (`DUBU_DEV_HIPRTC_MOE_WMMA`) is opt-in and `DQ5`/`DQ6` INT8 WMMA gate at `batch >= 192`.
- **Root cause fixed:** `Engine::load_dist` unconditionally sets `Some(npu)` even when `NpuMode::Off`, so `npu.is_none()` had silently disabled HIP graphs in `qwen4` and `Standard`; updated to `npu.is_none_or(|n| !n.has_gemm_executor())`.

### Apple M4 `Mac16,12` (`mac01`, `metal-native`, fanless 24 GiB UMA)

- **Wave 1 (`cubecl`):** `STREAM Read 90.3 -> 104.4 GB/s (+15.6%)`; cool `Qwen3-4B pp128 167.56 -> 168.54 / tg64 33.61 -> 33.86`; `muse-20gb tg16 4.23 -> 4.64 (+9.7%)`; `gemma-4-31b-20gb pp32 3.15 -> 10.79 (+3.4×)` (`13.26` peak, zero IOGPU timeout); exact greedy parity.
- **Wave 4A (`cmma8_64x32` + `DUBU_METAL_SYNC_STRIDE`/`DUBU_METAL_MAX_PREFILL_BATCH`):** `Qwen3-4B` exact greedy parity; interleaved thermal bracket `W1 (1) 149.70/14.13 -> W4A def 75.40/14.40 -> W4A B=64 83.99/15.64 (23,935 vs 24,803 launches) -> W1 (2) 55.31/11.61`. Default `periodic_batch_sync_stride` remains `Some(4)` until cool `muse-20gb`/`gemma-4-31b-20gb` runs verify no stall or timeout.

### Qualcomm Adreno X2-90 (`win01`, `DUBU_NPU__MODE=off`)

- **Wave 1 DX12 `wgpu`:** exact greedy parity (`--temperature 0`); `STREAM Read/Copy 113.7/140.2 -> 119.2/152.3 GB/s`; `Prefill GEMM Q4_K B=64 1.867 -> 1.405 ms`; `dq4_full B=128 11.465 -> 10.562 ms`; `Fused Add+RMSNorm 0.049 -> 0.018 ms`; `Fused SwiGLU 0.041 -> 0.013 ms`; `GEMV Q4_K Row-Pair 0.098 -> 0.082 ms (128.9 GB/s, +20%)`; `Qwen3-4B pp128/tg64`: `194.81/34.36` (P0) vs `192.01/33.84` (W1).
- **Wave 1 Vulkan SPIR-V:** exact greedy parity; `Qwen3-4B pp128 150.70 / tg64 16.15` (`launches 23,935`). DX12 `wgpu` leads Vulkan SPIR-V by **2.1×** decode and **1.27×** prefill; `CUBECL_VULKAN_SUBGROUP_SIZE=128` regresses GEMV `10×–15×` and must not be enabled.

---

## 8. Verified Swarm Wave Measurements (2026-12-26)

Measured with local, unpushed task branches and companion snapshots:
- `dubu-stack` `feat/oc-hip` (`35a8c18`; integrated on `feat/opencode-perf-20261226` as `8e2a8dd`: MoE UProg24 tile16 vectorized `sh_w` LDS commits)
- `cubecl` snapshot `e60c5af3` (`78a489b8` + `67a090d5` + `e60c5af3`, local/unpushed; same snapshot for both A/B arms)

### Strix Halo (`gpu01`, `gfx1151`, `qwen4-35b-a3b` `dubu-20gb` `model.dubu`, MoE UProg24 tile16 vectorized LDS commits)

*Settings: `dubu bench run --preset quick --profile`; greedy parity `dubu run -m /models/qwen4/model.dubu -p "The capital of France is" -n 32 --temperature 0 --json` (32 generated tokens, `28,098` launches).*

| Cell (units) | base 1 | cand 1 | base 2 | cand 2 | mean base -> cand | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`pp512` (tok/s)** | `944.09` | **`951.85`** | `945.72` | **`953.53`** | `944.9 -> 952.7` | **+0.8%** |
| `pp128` (tok/s) | `371.84` | `371.50` | `373.98` | `373.51` | `372.9 -> 372.5` | -0.1% |
| `pp64` (tok/s) | `181.10` | `180.76` | `179.94` | `180.13` | `180.5 -> 180.4` | -0.1% |
| `tg64` (tok/s) | `45.33` | `45.38` | `45.36` | `45.23` | `45.35 -> 45.31` | -0.1% |
| `tg32` (tok/s) | `38.65` | `38.80` | `38.86` | `38.71` | `38.76 -> 38.76` | `0.0%` |
| **MoE experts B=512 (ms)** | `243.40` | **`239.98`** | `243.83` | **`239.87`** | `243.6 -> 239.9` | **-1.5%** |
| MoE experts B=64 (ms) | `66.63` | `65.87` | `66.48` | `65.88` | `66.56 -> 65.88` | -1.0% |
| MoE experts decode (ms) | `7.08` | `7.05` | `7.02` | `7.07` | `7.05 -> 7.05` | `0.0%` |
| launches `pp512` / `pp64` | `55,745` / `28,079` | same | same | same | — | exact |
| layer `L0` B=512 FFN/MoE (ms) | `7.632` | `7.609` | — | — | — | -0.3% |
| layer `L2` B=512 FFN/MoE (ms) | `7.728` | `7.703` | — | — | — | -0.3% |

- **Fresh baseline control (`dubu-w2base`, cubecl `e60c5af3`) vs old `dubu-w1` (cubecl `97a3e869`):** `pp512` **`947.84`** vs `920.62 tok/s` (**+3.0%** from CubeCL stream/event work; MoE experts B=512 `243.33` vs `243.96 ms`, `-0.3%`), `tg64` `45.39` vs `45.52 tok/s`, launches `55,745` exact. Greedy parity matches `w1` byte-for-byte, so `67a090d5` FMA is parity-safe on the HIP LLVM codegen path.
- **Zero-spill evidence (`gfx1151`):** HIPRTC gate `54/54` kernels `private_segment_fixed_size 0`, zero `vgpr`/`sgpr` spills, no scratch/dynamic stack (`moe_stage1_uprog24_sdot4_w32` `116 VGPR` unchanged); CubeCL LLVM candidate gate/up **`95 VGPR`**, down **`84 VGPR`** (w1-dump reference `105`/`92`), private `0` / dynamic stack `0` / zero spills, `CUBECL_REFUSE_REGISTER_SPILLS=1` passes; loop body `643 -> 624` instrs (gate/up), `369 -> 355` (down); `sh_w` row stride `132 -> 136` f16 (LDS `29,952 B`, 2 WGs/CU).
- **Greedy parity (`--temperature 0`):** exact byte-identical 32-token output across `w1`, fresh baseline, and candidate: `" Paris, and the capital of Spain is Madrid. This relationship can be expressed as a function: if a country is France, then its capital is Paris; if"`.

*(A/B arms were `dubu-w2base` sha256 `be7af056...` vs candidate `dubu-w2moew` sha256 `43f4bbc1...`, interleaved base/cand/base/cand on idle `gpu01`, both built on cubecl `e60c5af3`. Base-column ISA numbers come from the w1/`97a3e869` dump; a fresh-baseline `e60c5af3` ISA dump spot-check is queued post-`exp-2` (non-blocking). Half-wave direct-register B-fragment decode was parity-exact but regressed MoE B=512 by `+41.5%` (`pp512` `947.84 -> 800.63 tok/s`) and was not kept.)*

### Adreno X2-90 (`win01`, `Adreno X2-90`, `wgpu` auto Vulkan-WGSL, `DUBU_NPU__MODE=off`, compact 148 B Q4_K scales)

- **Repo / branch / commits:** `dubu-stack` `feat/oc-adreno` (`521f090` compact layout + `c2ada8f` fmt + `e6788d2` explicit legacy test baseline; integrated on `feat/opencode-perf-20261226` as `4d9eef8` + `1a0c8e6` + `948ac04`). CubeCL snapshot `dc082057` (local/unpushed; same snapshot for both A/B arms).
- **Layout / gate:** env `DUBU_Q4K_COMPACT=1` **and** Adreno family only, **default OFF**; legacy 160 B/block stays default and unchanged (WGSL/PLIR delta `+1/+3` integer adds), Q5_K/Q6_K untouched, layout auto-detected from `scales_mins.len`.
- **Models:** Qwen3-4B-Q4_K_M and gemma-4-31B-it-Q4_K_M. Repacked Q4_K bytes **-7.50%** (Qwen `1870.31 -> 1730.04 MiB`, gemma `15900.94 -> 14708.37 MiB`); gemma resident `19162.99 -> 18066.88 MiB`, **host spill `96.47 -> 0.00 MiB`**, UMA `20.77 -> 19.61 GiB`; Qwen resident `2609.07 -> 2468.79 MiB`, host spill `0.00` in both; no new spill.
- **Greedy parity (`--temperature 0 -n 32`, `"The capital of France is"`):** exact byte-identical output across old p0 / env0 (legacy) / env1 (compact) on both models. Launches unchanged: greedy `12,903` (Qwen) / `23,008` (gemma); bench `pp64/pp128` `14,019` / `28,471` exact.

| Qwen3-4B-Q4_K_M (8 interleaved env0/env1 pairs) | env0 legacy | env1 compact | Delta | pairs env1 > env0 |
| --- | ---: | ---: | ---: | ---: |
| `pp64` (tok/s) | `194.47` | `197.37` | **+1.49%** | 6/8 |
| `tg32` (tok/s) | `30.05` | **`35.80`** | **+19.12%** | 8/8 |
| `pp128` (tok/s) | `186.00` | **`195.00`** | **+4.84%** | 8/8 |
| `tg64` (tok/s) | `29.67` | **`32.06`** | **+8.04%** | 6/8 |

- **gemma-4-31B-it-Q4_K_M (6-pair v2 table):** `pp128` `21.64 -> 22.21 tok/s` (**+2.6%**), `tg32` `4.335 -> 4.192 tok/s` (**-3.3%**). The tg32 delta is judged **inconclusive**: the W2 host was 15–22% below W1 even for the unchanged p0 binary (p0 muse `5.30/5.78` vs W1 `6.81 tok/s`), with high run variance; quiet-host counterbalanced re-validation is pending, so no gemma decode win or default flip is claimed.
- **Caveats:** same-revision env0/env1 A/B isolates the compact layout; the separate cross-revision p0 -> env0 Qwen decode gap (`tg64` `34.94 -> 29.97`, `pp128` unchanged) is not attributed to this change and was routed to `@cubecl-worker` (suspected `78a489b8` bind-group cache scan). CubeCL `8c3be0f` bind-group cache fix and the `CUBECL_WGPU_MAX_TASKS` sweep came **after** these measurements (W3), so absolute decode targets here predate those fixes.

#### Adreno W3 validation (`cubecl` `8c3be0f` + `c556108`, 2026-12-26)

- **Settings:** `win01` Adreno X2-90 `wgpu` auto Vulkan-WGSL, `DUBU_NPU__MODE=off`; CubeCL `8c3be0f970f375b8697f391dbb46b54f484a28b2` (bind-group cache fix; gemma A/B with explicit `CUBECL_WGPU_MAX_TASKS=16`) and `c556108fa561341ceebf8f5ee1d11f741dd94226` (`DEFAULT_TASKS_MAX=16`, **no** `CUBECL_WGPU_MAX_TASKS` override; both commits live on the `cubecl` branch). `DUBU_Q4K_COMPACT` remains env-gated and **default OFF** (Adreno only); no per-model gate needed.
- **Default 16 confirmed:** the residual env0 decode gap was the default `CUBECL_WGPU_MAX_TASKS=128` (from `78a489b8`): on `8c3be0f` env0 `tg64` was `29.63` at 128 vs `33.07` at 16. With `c556108` default 16, Qwen env0 `tg64` `32.82` matches the sweep-16 result and prefill is unchanged within ±5% run noise, no material regression (raw `pp128` spans: default 128 `188.10`, tasks 32 `192.79`, tasks 16 `193.33`, `c556108` c0 `186.35` / c1 `194.68`, W1 p0 `186.32`; `pp64` `195.08`/`192.58` vs W2 `194.47`).
- **Greedy parity (`--temperature 0 -n 32`):** env0 vs env1 completion **byte-identical** on both `8c3be0f` and `c556108` and matching p0/W1 — Qwen 150 B sha256 `c1bbad43…`, gemma 132 B sha256 `e0dd7d1f…`.

| Qwen3-4B-Q4_K_M (`c556108` default 16, 4 interleaved pairs) | env0 legacy | env1 compact | Delta |
| --- | ---: | ---: | ---: |
| `pp64` (tok/s) | `195.08` | `192.58` | -1.3% |
| `tg32` (tok/s) | `34.11` | `34.81` | +2.1% |
| `pp128` (tok/s) | `186.35` | **`194.68`** | **+4.5%** |
| `tg64` (tok/s) | `32.82` | **`35.75`** | **+8.9%** |

| gemma-4-31B-it-Q4_K_M (counterbalanced `A B B A` pairs) | env0 legacy | env1 compact | Delta |
| --- | ---: | ---: | ---: |
| `8c3be0f` + `MAX_TASKS=16` (4 pairs) `pp128` (tok/s) | `21.84` | `22.12` | **+1.3%** |
| `8c3be0f` + `MAX_TASKS=16` (4 pairs) `tg32` (tok/s) | `4.243` | `4.470` | **+5.4%** |
| `c556108` default 16 (2 pairs) `pp128` (tok/s) | `21.77` | `22.50` | **+3.3%** |
| `c556108` default 16 (2 pairs) `tg32` (tok/s) | `4.255` | `4.520` | **+6.2%** |

- **gemma revalidation:** the earlier -3.3% tg32 was host/task-batch-128 noise; counterbalanced runs show compact tg32 **+5.4–6.2%** and pp128 **+1.3–3.3%**. Layer L10 profiling (`--iters 30`, `c556108`) shows no reproducible 21/84-block-row compact penalty (P50 `2.707` vs `2.745 ms`, synced total `3.745` vs `3.739 ms`). The `8c3be0f` gemma 4-pair run noted ~37% host CPU background contention, hence the counterbalanced ordering. Compact c1 Qwen `tg64` `35.75` now exceeds p0 `34.94`.
- **Verdict:** compact Q4_K env-gated win confirmed on both models (Qwen `tg64` +8.9% > p0; gemma counterbalanced `tg32` +5.4–6.2%), `DUBU_Q4K_COMPACT` stays default OFF/Adreno-only with no per-model gate; CubeCL `c556108` default 16 is runtime-validated (sweep 16 `33.07` vs `29.63` at 128; default-16 c0 `32.82`; prefill unchanged).

#### Adreno W6 compact Q4_K default-on (2026-12-26)

- **Repo / branch / commits:** `dubu-stack` `feat/oc-adreno` (`baeb655` default-on resolver + 4 host tests, parent `e6788d2`; integrated on `feat/opencode-perf-20261226` as `a10ba64`; earlier compact commits `521f090`/`c2ada8f`/`e6788d2` integrated as `4d9eef8`/`1a0c8e6`/`948ac04`). CubeCL snapshot `e32ef334` (win01 w6 build, external patch; canonical `Cargo.lock` remains `97a3e869`). Source: `reports/verify-adreno-w6.md`.
- **Gate / resolver:** compact 148 B Q4_K SoA layout is now **DEFAULT ON** for Adreno: unset = on when the device family is `QualcommAdreno` and the layout guard holds; `DUBU_Q4K_COMPACT=0` disables; `=1` forces compact only where eligible (cannot bypass non-Adreno/layout guards); non-Adreno default off. Legacy 160 B path, direct-Q4_K path, and `scales_mins.len` layout auto-detect are unchanged; Q5_K/Q6_K untouched. Family flag is set in `Device::new` from `TargetFamily::QualcommAdreno`.
- **win01 A/B (unset default vs `DUBU_Q4K_COMPACT=0` legacy, CubeCL `c556108` default tasks 16, W5):** Qwen3-4B `tg64` `34.86 -> 36.50 tok/s` (**+4.7%**, ≥ p0 `34.94`), `tg32` `34.22 -> 36.76` (**+7.4%**), `pp64` **+2.7%**, `pp128` ~flat; gemma-4-31B `pp128` `21.82 -> 22.29 tok/s` (**+2.1%**), `tg32` `4.39 -> 4.52` (**+2.9%**). W6 3-round Latin-square (unset / `0` / `1`): unset ≡ explicit `1` within noise (Qwen `tg64` `35.77` vs `37.49`; gemma `pp128` `22.27` vs `22.23`); vs `0` Qwen `tg64` `35.77` vs `33.77` (+5.9%), gemma `tg32` `4.80` vs `4.44` (+8.1%), `pp128` `22.27` vs `22.06` (+1.0%); small negative deltas (`-1.9%` to `-2.6%`) are n=3 shared-laptop noise.
- **Memory:** Q4_K bytes **-7.50%** (Qwen `1870.31 -> 1730.04 MiB`, gemma `15900.94 -> 14708.37 MiB`); gemma GPU resident `19162.99 -> 18066.88 MiB`, **host spill `96.47 -> 0.00 MiB`**, UMA `20.77 -> 19.61 GiB`; Qwen resident `2609.07 -> 2468.79 MiB`, host spill `0.00` in both.
- **Greedy parity (`--temperature 0 -n 32`):** byte-identical completions across unset / `0` / `1` and the W1/W4/W5 baseline — Qwen `150 B` sha256 `c1bbad43…`, gemma `132 B` sha256 `e0dd7d1f…`. Launches identical: Qwen bench `pp64/tg32` `14,019` and `pp128/tg64` `28,471` (greedy `12,903`); gemma bench `23,008` / `50,507` (greedy `23,008`).
- **Tests / win02:** 4 new resolver/layout tests; targeted `q4k_compact q4k_soa_layout_detection` **5 passed**; host check `exit 0` (**50 host tests**, readiness `ok`). win02 is Intel Core Ultra 7 356H + Xe3 (non-Adreno); win01's ARM64 binary cannot run on x64 win02, so no win02 runtime smoke — non-Adreno default-off is proven by pure resolver tests (`resolve_q4k_compact_layout(false, true, None/Some(true)) == false`) and `Device::new` family wiring.

#### Qwen4 MoE super-tile (exp-2, `DUBU_QWEN4_MOE_SUPERTILE=3`, 2026-12-26)

- **Repo / branch / commits:** `dubu-stack` `feat/oc-exp-2` (`7f5923d` host planner + 6 unit tests, `a35531b` runtime win, `c2d4e4b` fmt/no-hip cfg follow-up; integrated on `feat/opencode-perf-20261226` as `2c6340c` + `261f759` + `95617fc`). CubeCL snapshot `dc082057` (local/unpushed; same snapshot for both GPU A/B arms).
- **Host / model:** `gpu01` (`gfx1151`), `qwen4-35b-a3b-20gb/model.dubu` (Qwen4 35B-A3B, 40 layers, `h=2048`, `d_ff=512`, 256 experts top-8; gate/up DQ4 all layers, down DQ4 34 layers / DQ3 6 layers).
- **Gate / settings:** env `DUBU_QWEN4_MOE_SUPERTILE=0..3`, **default `0` (OFF)**; the full win requires **`=3`** (Qwen4 path, gfx1151 strict IEEE HIPRTC). `=1` is builder-only (super-tile + legacy tile16 metadata, legacy WMMA kernels — **not** the full win: worker `988.23 tok/s` / `219.86 ms`, verifier `992.91 tok/s` / `220.31 ms`); `=2` adds stage 1 (gate+up+SwiGLU+FWHT-32); `=3` adds stage 2 (DQ4/DQ3 `down_proj` + fused reduce). Bench settings: `dubu bench run --preset quick --profile --prompt-len 512 --gen-len 64 --skip-model-hash`; greedy parity `dubu run ... --temperature 0 --json`.
- **A/B results (lvl0 -> lvl3, mean):** worker `pp512` `947.57 -> 1076.33 tok/s` (**+13.59%**), MoE experts `243.77 -> 180.05 ms` (**-63.72 ms / -26.1%**); independent verifier `pp512` `948.30 -> 1073.53 tok/s` (**+13.21%**), MoE experts `243.72 -> 180.25 ms` (**-63.47 ms / -26.04%**). `tg64` `45.28 -> 45.39 tok/s` (noise); launches `55,745` unchanged.
- **Gates:** greedy `--temperature 0` parity byte-identical on 4 prompt sets (3 supertile-path prompts at 10/11/19 prompt tokens + 1 legacy fallback below `batch<8`); strict gfx1151 ISA compile **58 kernels, 0 spills** (private `0`, no scratch/dynamic stack; supertile VGPR `10/123/121/121`, LDS `10,240/23,040 B`).
- **Caveats:** one-time **~5 s** strict HIPRTC compile on the first MoE call per fresh process at lvl>=1 (`+4.86–5.36 s` TTFT, cached via `OnceLock`; steady-state bench and default-off unaffected; future hsaco cache follow-up). Small-batch prefill regresses at lvl3: 64-token prefill profile `457.62 -> 466.63 ms` (**+9.01 ms / +1.97%**, MoE `66.86 -> 77.79 ms`), opt-in only — the claimed win is large-batch prefill (`pp512`).
- **Verdict:** env-gated prefill win confirmed (`DUBU_QWEN4_MOE_SUPERTILE=3`, default OFF); keep default `0`.

#### Qwen4 HC prefill fusion (exp-2, `DUBU_QWEN4_HC_FAST=1`, 2026-12-26)

- **Repo / branch / commits:** `dubu-stack` `feat/oc-exp-2` (`e58eeec`; integrated on `feat/opencode-perf-20261226` as `918f240`). CubeCL snapshot `c556108fa561341ceebf8f5ee1d11f741dd94226` (local/unpushed; same snapshot for both A/B arms). Source: `reports/verify-exp2-w7.md`.
- **Host / model / settings:** `gpu01` (`gfx1151`, HIP), `qwen4-35b-a3b-20gb/model.dubu` (Qwen4 35B-A3B, 40 layers, `h=2048`, `hc_lr=256`). Both arms `DUBU_QWEN4_MOE_SUPERTILE=3` to isolate HC; env `DUBU_QWEN4_HC_FAST=1`, **default OFF** (no behavior change unless set; fast path guarded by `can_rq_prefill_hc`: `batch > 8`, `hc=4`, full-channel gate, `h%32=0`, `hc_lr%64=0`, DQ4 up / FWHT down_inject). Bench: `dubu bench run --preset quick --profile --prompt-len 512 --gen-len 64 --skip-model-hash`; greedy parity `--temperature 0`.
- **Kernel / change:** 64-token × 32-d v2 up/collapse WMMA (8 warps, one per stream and 32-token half, all 32 gate fragments committed once, sigmoid collapse + block-32 FWHT epilogue by `(token, d)` with lane `d`, no `sh_cur` round-trip), plus slim norm/inject writing residual + `inv_rms` (in `q4_xn` head) + FWHT buffer only and reconstructing `xn = (streams * inv_rms) * norm_w` exactly in the collapse epilogue; f16x4 vector LDS stores.
- **gpu01 A/B (verifier interleaved 2× A→B→A, n=4 base / n=2 cand):** `pp512` `1072.60 -> 1105.55 tok/s` (**+3.07%**; worker `1075.19 -> 1105.34`, **+2.80%**), HC mix/inject `102.92 -> 88.94 ms` (**-13.6%**, -13.98 ms), synced prefill `488.69 -> 475.15 ms`, prefill-64 HC `33.21 -> 32.36 ms` (**-2.6%**; the rejected DIFUSED variant's 28.6 ms belongs to that variant, not this committed path), `tg64` `45.39 -> 45.34 tok/s` (noise), launches `55,745 / 1,284` exact (`pp512` / prefill). Candidate default-off (env unset): `1075.18 tok/s`, HC `102.42 ms`, launches `55,745 / 1,284` — matches baseline.
- **Layer profile (B=512, p50):** L0 `13.099 -> 12.552 ms` (-4.2%), L15 `11.682 -> 11.387 ms` (-2.5%), L31 `10.721 -> 10.348 ms` (-3.5%); projected full-model prefill `523.6 -> 508.4 ms` (`977.8 -> 1007.1 tok/s`, **+3.0%**).
- **ISA (gfx1151 JIT, verifier-corrected) / host gate:** v2 up/collapse `105 VGPR / 28 SGPR` slim (plain `105 / 32`), LDS `58,880 B`, 16 `v_wmma`, 0 spills; slim norm/inject `19–25 VGPR`, 0 spills; host `DUBU_CHECK_HOST_ONLY=1 bash scripts/check.sh` exit 0, 4 new host tests pass.
- **Greedy parity (`--temperature 0`):** 4/4 prompts byte-identical + identical launches (5/10/11/121 prompt tokens; verifier correction: long prompt is 121 tokens, not ~108); default-off matches baseline.
- **Rejected variants:** fused `down_inject` + SiLU/FWHT epilogue (72-CTA grid, 1.8 CTAs/CU, dequant only 4/8 warps), tile64 DI, and UPV2 alone (neutral). Residual `down_inject` opportunity (~43 ms, 41% of HC) needs a 4-warp/2-accumulator 64-token layout or split-K redesign.
- **Verdict:** env-gated prefill win confirmed (`DUBU_QWEN4_HC_FAST=1`, default OFF); keep default OFF.

#### Engine speculative-decoding gate (2026-12-26)

- **Repo / branch / commits:** `dubu-stack` `feat/oc-engine` (`cbc0b24` sparse-MoE ngram verify gate, `aa7be1f` adaptive ngram draft horizon controller, `2735f5f` suffix continuation overlap clamp; integrated on `feat/opencode-perf-20261226` as `64c781a` + `86e42c1` + `8422190`); baseline `c712ede`.
- **Snapshot / host / models:** `cubecl` snapshot `c556108fa561341ceebf8f5ee1d11f741dd94226` (local/unpushed; same snapshot both A/B arms), `gpu01` (`gfx1151`, HIP), `qwen4-35b-a3b-20gb/model.dubu` (`Qwen4`: 256 experts top-8, 40 layers) and `mistral-5-nano-42gb/model.dubu` (loads as `NemoChonk`; NemoChonk-Nano-95B-A7B Preview 42gb: 512 experts top-10).
- **Settings:** `-s engine.speculative.strategy=ngram` (default), `DUBU_NPU` n/a; bench `dubu --backend hip bench run --prompt-len 512 --gen-len 64 --skip-model-hash /model/model.dubu`; greedy parity `dubu --backend hip --json run ... --temperature 0`.
- **Gate efficacy (base ngram -> candidate gate default):** qwen4 `tg64` `30.62 -> 45.34 tok/s` (**+48.1%**; matches non-spec `45.37 tok/s`), launches `52,917 -> 55,745`, drafts `28/28 -> 0/0`; nemo `27.53 -> 35.97 tok/s` (**+30.7%**; matches non-spec `35.64 tok/s`), launches `47,098 -> 13,116`, drafts `27/27 -> 0/0`. Gate fires with `n_experts=256 n_experts_used=8 draft_k=5` (qwen4) / `512/10/5` (nemo).
- **Opt-out / opt-in:** `DUBU_SPEC_MOE_GATE=0` reproduces the regression (qwen4 `30.87 tok/s`, 52,917 launches, 28/28; nemo `27.43`, 47,098, 27/27); `engine.speculative.expert_budget=8/10` opt-in bypasses the gate and runs spec (qwen4 `30.74`, nemo `27.44`).
- **Non-spec perf-neutral:** candidate non-spec vs base non-spec qwen4 `45.36/45.65` vs `45.37/45.39` (mean **+0.28%**), nemo `35.64/35.72` vs `35.64/35.68` (mean **+0.06%**), launches identical (`55,745` / `13,116`).
- **Greedy parity (`--temperature 0`):** exact byte-identical A1=A0, A3=A1, A5=A1, A2=A4 across short/prose/empty prompts on both models (A6=A2 short). Pre-existing `c712ede` qwen4 short-prompt ngram spec divergence at char 94 (`f` vs `i`) is reproduced by the unmodified baseline binary and fixed by the gate (A3/A5 exact A0/A1); **not** introduced by these commits. (The `long` prompt file was absent on gpu01; those runs were empty-prompt and their throughput numbers are deliberately not cited here.)
- **Caveats:** adaptive-k is **default OFF** (`DUBU_SPEC_ADAPTIVE_K=1` opt-in; positive path pending gpu02 dense/Q8 A/B — both gpu01 models hit gate `max_k=0`); suffix overlap clamp host spec 18/18 (dense/batcher GPU validation pending); nemo gated `+0.8–0.9%` over non-spec is a bench `warmup_gen=6` vs `2` harness artifact, not a code-path gain.

#### Engine dense/Q8 validation (2026-12-26)

- **Repo / branch / commits:** `dubu-stack` `feat/oc-engine` (`cbc0b24` sparse-MoE ngram verify gate, `aa7be1f` adaptive ngram draft horizon controller, `2735f5f` suffix continuation overlap clamp; integrated on `feat/opencode-perf-20261226` as `64c781a` + `86e42c1` + `8422190`); baseline `c712ede`.
- **Snapshot / host / models:** `cubecl` snapshot `c556108fa561341ceebf8f5ee1d11f741dd94226` (local/unpushed; same snapshot both A/B arms), `gpu02` (`gfx1151`, HIP), `gemma-4-31b-28gb/model.dubu` (`Gemma4`, dense `n_experts=0`, 25.8 GB) and `muse-glimmer-1.5-30b-20gb/model.dubu` (`MuseGlimmer`, dense `n_experts=0`, 18.4 GB). Byte-weighted dtypes classify both as **LowBit** (gemma: Q8_0 42.25%, DQ6 36.59%, DQ5 21.14%; muse: DQ6 39.89%, DQ4 38.50%, DQ5 13.79%, Q8_0 7.79%), so adaptive bounds are `1..=8`; the `Q8_0` bounds `1..=16` clamped to effective `k<=15` (`MAX_SPEC_VERIFY_K-1`) are **host-tested only, GPU-untested** (no Q8_0-dominant dense `.dubu` on gpu02).
- **Settings:** `-s engine.speculative.strategy=ngram` (default), `DUBU_SPEC_ADAPTIVE_K=1` opt-in (default OFF); bench `dubu --backend hip bench run --prompt-len 512 --gen-len {64,32} --skip-model-hash /model/model.dubu`; greedy parity `dubu --backend hip --json run ... --temperature 0`.
- **Non-spec perf-neutral:** candidate vs base non-spec gemma `tg64` `7.70` vs `7.70` (`tg32` `7.66` vs `7.66/7.63`), muse `tg64` `10.97` vs `11.00/10.99` (`tg32` `10.97` vs `10.96/10.95`, ~`10.96`); launches identical `40,232/21,158` (gemma) and `45,457/23,535` (muse).
- **Gate does not disable dense spec:** `0` gate lines; candidate ngram (gate default) vs baseline ngram gemma `tg64` `10.10` vs `10.10/10.12 tok/s`, `tg32` `9.86`, launches `35,215/18,909`, drafts `29/29` & `13/13`; muse `tg64` `12.21` vs `12.21`, `tg32` `11.28` vs `11.24–11.27`, launches `33,132/18,010`, drafts `29/29` & `13/13`; prior ngram refs `10.09` (gemma) / `12.19` (muse) reproduced.
- **Adaptive-k (`DUBU_SPEC_ADAPTIVE_K=1`, default OFF):** no regression — gemma `tg64` `10.11–10.12` (baseline ngram `10.10–10.13`), `tg32` `9.87–9.88` (vs `9.86`), events `5→6→7→8` capped at 8; muse `tg64` `12.21/12.19` (vs `12.20–12.21`), `tg32` `11.29/11.27` (vs `11.24–11.28`), events `5→4→3→2→…→8` with EMA `0.680→0.989` (transient cost-slope backoff on 1-token drafts, recovers); launches and drafts identical to fixed ngram.
- **Opt-in gains (workload-dependent):** muse `repeat` n=160 fixed `18.39` -> adaptive `20.70 tok/s` (**+12.6%**; bracket +12.5–12.7%), launches `28,361 -> 22,691` (**-20.0%**), exact `826` chars; muse long-match n=128 `19.05 -> 22.62 tok/s` (**+18.7%**), launches `21,744 -> 16,915` (**-22.2%**), exact `575` chars; gemma long-match launches `23,613 -> 18,815` (**-20.3%**) but tok/s neutral (`19.85 -> 19.80`, **-0.2%**); gemma `repeat` n=160 neutral (launches `84,842` unchanged).
- **Greedy parity (`--temperature 0`):** exact byte-identical `B1=B0`, `B3=B2`, `B4=B3`, `B4=B1` on short/prose and real 1,625 B `long_repeat` (314 prompt tokens; gemma 260 chars, muse 333 chars) on both models, plus exact extended-run outputs; all adaptive events keep `k` within `1..=8` (no `k=0`).
- **Suffix overlap clamp (`2735f5f`):** host-tested correctness fix (`spec::` 18/18 at `2735f5f`); the server/CLI path is dormant (spec-active requests bypass the batcher, and `enable_suffix_spec` defaults `false` with no config/env/CLI key), so **no GPU suffix claim**.
- **Suffix-batcher config exposure (`e47f296`, integrated as `e5f2b60`):** batcher suffix spec is now reachable for validation via `engine.speculative.suffix_batcher=true` (default off) or `DUBU_SPEC_SUFFIX_BATCHER=1` plus `strategy=suffix`; default-off behavior unchanged; GPU/server validation pending (`gemma-4-31b-28gb`, server-based).
- **Caveats:** adaptive gains are opt-in and match-length/verify-width dependent (gemma long-match and repeat neutral); both gpu02 artifacts are LowBit so only `k<=8` is GPU-exercised; tiny-draft cost-slope backoff (`muse` bench `5→2→8`, gemma B5 `5→4→5`) is bounded and parity-exact (tuning follow-up only). W3 gpu01 `long` numbers were empty-prompt runs and are not cited.

#### Gemma4 verify parity + suffix gates (2026-12-26)

- **Repo / branch / commits:** `dubu-stack` `feat/oc-engine` (`5d4176f` match Gemma4 verify Q8_1 block-sum projections, `8948983` cap Gemma4 verify width and gate long-context suffix; integrated on `feat/opencode-perf-20261226` as `51daa44` + `a4434d8`, parent `075b667`). CubeCL snapshot `c556108fa561341ceebf8f5ee1d11f741dd94226` (local/unpushed; same snapshot both A/B arms); `gpu02` (`gfx1151`, HIP), `gemma-4-31b-28gb/model.dubu` (`Gemma4`, dense `n_experts=0`, 25.8 GB; byte-weighted Q8_0 42.25%, DQ6 36.59%, DQ5 21.14% -> LowBit). Sources: `reports/verify-engine-w8.md`, `reports/verify-engine-w9.md`.
- **Root cause (W8):** Gemma4 verify batches (`verify_k > 1`) projected DQ6/DQ5 weights with the f32 FWHT batched GEMV (`linear()` -> `fwht_rows_block32` -> `linear_pre_fwht`), while batch-1 decode used `Q8_1_BlockSum` dp4a; per-row arithmetic differed, so rejected verify rows persisted perturbed KV after rollback/acceptance and flipped near-tie greedy tokens (suffix `seq4_prose` chose "process" instead of "phenomenon", first diff at byte 37; reproduced at `k=1..5`).
- **Fix (W8 `5d4176f`):** bit-exact batched UProg45/UProg46 `Q8_1_BlockSum` GEMV kernels (`gemv_uprog45/46_q8_1_blocksum_batched`) whose per-row arithmetic matches batch-1 (token loop inside the block loop, weights read once per 8-token group, identical dp4a/scale-bias/plane_sum order); wired only for Gemma4 speculative verify batches via `linear_with_q8_1_blocksum_verify` / `linear_with_q8_1_reuse_x_blocksum_verify` and the `verify_exact` gate (`verify_k > 1`, `batched_decode == None`, `batch == cur_batch == verify_k`, `2..=16`). Prefill, plain decode, concurrent batched decode, and other models keep the prior dispatch. Integration conflict resolution keeps both features orthogonal: `verify_exact` takes precedence for verify batches, and the env-gated T1 loop-diet/fused gate-up path (`DUBU_DEV_Q8_T1_DIET=1`, `DUBU_DEV_Q8_T1_GATE_UP=1`, default OFF) remains the final `else` for normal prefill/plain decode after the NPU offload branch.
- **W8 GPU parity (gpu02, greedy `--temperature 0`):** S0-S5 all 5 requests byte-identical (25/25 pairs), stream vs non-stream exact, concurrent pair exact, post-fix `k=1` (`verify_k=2`) exact 167 chars (1/0 drafts); `seq4_prose` exact `"...because of a phenomenon..."`; drafts repeat 20/20, repeat_again 25/25, short 19/19, stream 25/25; batcher end counters admitted/completed 7/7, `decode_steps` **93** (S0 187, **-50.3%**), `decode_tokens` 217 (unchanged), suffix 102/99.
- **W8 gains (single-run sequential fresh process, tok/s; indicative only):** `seq1_repeat` `6.97 -> 8.87/9.22/8.88` (**1.27–1.32x**), `seq2_repeat_again` `7.51 -> 20.49/20.68/20.55` (**2.73–2.75x**), `seq3_short` `7.60 -> 12.40/12.56/11.77` (**1.55–1.65x**), `seq5_repeat_stream` `7.51 -> 21.48/21.50/21.49` (**2.86x**), `seq4_prose` `7.58 -> 7.38/7.37/7.37` (**-2.8%** small regression); concurrency pair wall `6956.1 -> 6269.3/6177.4/6325.3 ms` (~0.90–0.94x).
- **Cap / gate (W9 `8948983`):** Gemma4 Q8_0 projections and tied Q8_0 lm_head leave the bit-exact small-batch GEMV path (`dense_gemv_max_batch.min(8)`) for Q8_0 GEMM at `verify_k >= 9`; `GEMMA4_EXACT_VERIFY_K = 8` caps `draft_k <= 7` (`verify_k <= 8`) via `clamp_draft_k_for_model`, `AdaptiveKController::for_model`, `adaptive_ngram_max_k(arch, ...)`, fixed suffix, and fixed/adaptive ngram, leaving other architectures and quant-tier bounds unchanged. Batch-1 decode attention switches to split-KV at `SPLIT_KV_MIN_KV_SPAN = 64` while batched verify stays single-pass; suffix draft horizons are trimmed so every verified position stays `checkpoint + verify_k <= 63` (`58->4, 59->3, 60->2, 61->1, 62->0`), suffix speculation is disabled from checkpoint 62 with debug logs (`suffix long-context gate` / `suffix speculation disabled`), and `suffix_batcher` remains default OFF.
- **W9 GPU parity / tests (gpu02, 10-request matrix x 6 configs):** **60/60** request outputs (text + finish_reason) byte-identical to S0 (50/50 candidate configs), including stream, prose near-tie (167 chars "phenomenon"), `prose64` (331 chars, crosses 64), `longctx` (314+24, 93 chars, suffix `0/0` gated), `rep64` (290 chars). Logs: S1/S2 max `verify_k=6`; S5 adaptive max 7 (`5->6->7`, never 8); S5K8 initial clamp 209x (`requested_k=8 -> draft_k=7 -> verify_k=8`); S1K8 fixed clamp 152x; **no `verify_k >= 9`** and every suffix step `checkpoint + verify_k <= 63`. Host: `spec::` **22/22**, `kernels::t1_` **44/44**, W8 dispatch/gate host tests **3/3** (GPU-only `uprog45_46_batched_blocksum_matches_batch1_tokens` compiled/listed, not executed on GPU), `DUBU_CHECK_HOST_ONLY=1 bash scripts/check.sh` exit 0 (fmt, clippy `-D warnings`, usb4-rdma check, 50 host tests, readiness ok).
- **W9 gains (single-run sequential fresh containers, tok/s; indicative only):** short `seq3_short` `7.60 -> 12.41–12.66` (19/19), `short64` `7.56 -> 18.70–20.49`, `adaptcap` `7.55 -> 21.12–23.76`; crossing `seq2_repeat_again`/`seq5` `7.50–7.51 -> 11.5–12.3` (~1.6x, 15/15 vs W8 25/25 ~2.7x because late drafts >= 64 are gated); `rep64` `7.47 -> 9.18–9.23`; `longctx` flat `6.99` (0/0); decode steps e.g. `seq2_repeat_again` 31->16, `short64` 63->16, `adaptcap` 23->4; `seq4_prose` `7.58 -> 7.37–7.38` (3/0, -2.8%).
- **Caveats / follow-ups:** direct ngram on Gemma4 is capped `draft_k <= 7` but **context-ungated** (uses `forward_verify_last_k` without the `kv_span < 64` gate; extend the gate or land bit-exact split-KV verify attention before any Gemma4 speculative default-on); **kernel split-vs-plane parity test pending** (planned, not executed; arithmetic inspection confirms non-bit-exactness and justifies the gate); GPU kernel parity test for the new batched UProg45/46 kernels not executed on GPU; `suffix_batcher` stays opt-in/default OFF; W9 tok/s are single-run sequential, not interleaved A/B; GPU builds used scratch CubeCL `c556108` while repo `Cargo.lock` pins `97a3e869` (unchanged).

### Apple M4 Metal verification (2026-12-26)

- **Environment:** `mac01` (Mac16,12, Apple M4, 24 GiB, macOS 27.0.1, fanless), `metal-native`. Maintenance Sleep caused 20–30 s stalls, so all measurements ran under `caffeinate -dimsu` on an idle host, `thermalState=0` (nominal), with ≥15 s cooldowns and sha256-verified binaries. 81 benchmark invocations (`rc=0`), **zero** `IOGPU`/`CallbackError`/`Timeout`/`Hang`/`fault` errors. Source: `reports/verify-metal-w2.md`.
- **Integration:** no code cherry-pick from this wave — the batch cap uses existing knobs, sync-stride is weak/env-gated on `feat/oc-metal`, and graph replay is not a perf win (stays on `feat/oc-metal-graph`).
- **Prefill batch cap (existing knobs, no code change):** `DUBU_UNSAFE_MAX_BATCH=1` + `--max-batch 64|128` on Qwen3-4B-Q4_K_M: `pp128` `168.53/168.93 -> 311.09 tok/s` (`b64`, **+84.4%**) / `339.47 tok/s` (`b128`, **+101.2%**), TTFT `411.5`/`377.1 ms`, `tg64` `33.79 -> 34.10/34.15 tok/s`, launches `24,803 -> 23,935/23,501`. Greedy parity: **8/8 prompts × 64 tokens token-ID + text exact** (PPL `45.93238629086383`), 362-token run text byte-identical (pp `149.7 -> 264.7/289.8 tok/s`).
- **20 GB safety (`--ctx 512 -s engine.reserve_ram_fraction=0.25`, pp32/pp128, b64/b128):** gemma4-20gb and muse-20gb show **zero timeouts/errors/thrash**, GPU-resident/SSD-offload unchanged, decode unchanged; `pp128` prefill gemma `32.65 -> 33.42/36.17 tok/s` (**+2.4%/+10.8%**), muse `39.60 -> 46.11/48.80 tok/s` (**+16.4%/+23.2%**). At b128: scratch/UMA gemma `277.36 MiB` / `16.58 of 18.00 GiB` (`1.42 GiB` headroom), muse `144.54 MiB` / `17.24 of 18.00 GiB` (`0.76 GiB` headroom). **ctx2048+ is not validated** (gemma KV shrinks headroom by ~0.7 GiB); default stays `32` on ≤32 GiB Apple.
- **Sync stride (`DUBU_BATCH_SYNC_STRIDE`, env-gated):** default `4` unchanged; stride `0`/`8` on gemma4-20gb `pp32` `+1.4%/+1.6%` vs unset mean — noise-level, no stronger claim; parity exact; stays env-gated on `feat/oc-metal`.
- **Metal graph (`feat/oc-metal-graph` `63f2291`, `DUBU_METAL_GRAPH=1`, default OFF):** parity **8/8 prompts × 64 tokens exact**, launches `24,803 -> 3,386` (`tg64`) and `95,087 -> 5,426` (`tg256`), but `tg` **-1.4%/-1.1%** — **not a perf win**, stays out of integration pending CubeCL barrier work (`unset`/`=0` keeps `24,803` launches).
- **Concurrent (`cubecl` `4c435d4`, `CUBECL_METAL_CONCURRENT=1`):** Qwen3 `pp128` **+4.4%** confirmed (`168.88 -> 176.32 tok/s`), `tg` neutral; gemma `+3.5%` **not reproduced** (`2/9` severe prefill outliers `13.77`/`20.33` vs normal `30.57–32.19`; all-9 mean `28.44`); muse `tg` `-4.3%` **not reproduced** (`tg16` noise `±3–5%`). Default remains serial; adaptive policy (`06889bb`) under A/B.

#### Metal wave-3 cubecl A/B (2026-12-26)

- **Repo / snapshot / host:** `mac01` (Apple M4 24 GiB, `metal-native`, fanless, `caffeinate -dimsu`, `thermalState=0`). CubeCL exact `git archive 06889bb5e87cb652d309380696a3f3646a88b798` (includes `65ad4431` env caps, `fa19aec7` range barriers, `06889bb` adaptive concurrency); `dubu-stack` sync binary `feat/oc-metal` `d14796a` (graph absent) and graph binary `feat/oc-metal-graph` `63f2291` (`DUBU_METAL_GRAPH` present). **No dubu-side code change** this wave; defaults unchanged. Source: `reports/verify-metal-w3.md` (all PASS, wording corrections applied), `metal/w3-cubecl-metal.md`.
- **Graph replay (`cubecl` `fa19aec7`, `feat/oc-metal-graph` `63f2291`, `DUBU_METAL_GRAPH=1`, default OFF):** Qwen3-4B pp128/tg64 rotated 3 cycles: eager `34.26` -> range `33.99` (**-0.79%**) -> full barriers `33.83` (**-1.26%**) tok/s; `tg256` eager `34.16` -> range `33.92` (**-0.70%**). Range coalescing recovers **+0.47–0.49%** vs full barriers but still loses to eager; debug log shows only **37/363 ICB commands (10.2%)** become barrier-free (decode is a scratch-buffer dependency chain). Launches `24,803 -> 3,386` (`tg64`) and `95,087 -> 5,426` (`tg256`). Parity **8/8 prompts × 64 tokens token-ID + text exact** (PPL `45.93238629086383`), 362-token text byte-identical. **Not a perf win** — stays out of integration (`feat/oc-metal-graph` preserved; remaining cost is `prime()`/`useResources`/ICB copy). Wave-2 verifier steady graph baseline was **-1.4% tg64 / -1.1% tg256** (not the worker-reported -1.8%).
- **Adaptive concurrency (`cubecl` `06889bb`, `CUBECL_METAL_CONCURRENT=adaptive`, default SERIAL):** Qwen3-4B `pp128` `168.67 -> 176.16 tok/s` (**+4.44%**; `=1` `176.54`, **+4.67%**), `tg64` `34.26 -> 34.22` (neutral); adaptive windows `799` (`72` Concurrent / `727` Serial, `4` changes; prefill Concurrent, decode Serial). gemma4-20gb adaptive mean `31.32` vs normal serial mean `30.84` (`+1.6%`, n=3 vs n=2; adaptive spread `29.44–32.64` overlaps serial, **not statistically decisive**; 0/3 outliers is a small sample), and the first-run serial-a outlier `8.18 / 3.69` proves severe stalls can hit serial too; gemma adaptive stays **99.7% Concurrent** (`582/584` windows, median `6/32` conflict-free) due to the 4–7/32 hysteresis band -> hysteresis bias, default stays serial pending tuning. muse adaptive `39.88` vs serial `38.49` (`+3.63%` headline) is confounded — cold first serial run drifted `37.24 -> 38.84 -> 39.38` and adaptive-b vs serial-c was **-0.9%** -> **no regression / uncertain gain**, not a confirmed +3.63%. All concurrency arms exact parity, zero IOGPU timeouts.
- **Cap env wiring (`cubecl` `65ad4431`):** `DUBU_METAL_MAX_OPS_PER_BATCH=128` (`168.62 / 34.25 tok/s`) and `DUBU_METAL_IDLE_KICK_OPS=0` (`168.86 / 34.28`) work — launches `24,803`, parity exact (`8/8×64`, PPL `45.93238629086383`); default `168.60 / 34.20`. `DUBU_METAL_MAX_OPS_PER_BATCH=1` diagnostic (cross-config `pp16/tg16` vs the `pp128/tg64` baseline) drops `tg` from ~`34` to `23.62`, launches `5,390`, proving the env is read. **No override improves** defaults beyond noise; keep defaults `64/384/512/3/kick12`.
- **Batch-cap recipe (`DUBU_UNSAFE_MAX_BATCH=1 --max-batch`):** Qwen3 `pp128` `169.22 -> 313.96 tok/s` (b64, **+85.5%**) / `341.97` (b128, **+102.1%**), `tg64` ~`34.2`, launches `24,803 -> 23,935/23,501`, zero timeouts. ctx2048 gemma4 b128: worker-reported `rc=0` and zero IOGPU/timeout (rc/wall/thermal/swap not in the mirrored artifact) with UMA `17.31/18.00 GiB` but `tg16` collapsed to **0.29 tok/s** -> timeout-safe but **not performance-safe**; keep default `max_batch 32` on 24 GiB.
- **Methodology note:** some Qwen3/caps/batch/glong arms used 6–12 s cooldowns, below the ≥15 s fanless practice (20 GB arms used 15 s); low risk given 2–4 s runs and `thermalState=0` on the 52 wrapped logs (pp32/qshort/ctx2048 logs lack wrapper markers). Zero `IOGPU`/`CallbackError`/`Timeout`/`Hang`/`fault` errors across all `w3-*` logs.

#### Metal wave-4 adaptive v2 / graph priming (2026-12-26)

- **Repo / snapshot / host:** `mac01` (Apple M4 24 GiB, `metal-native`, fanless, `caffeinate -dimsu`, `thermalState=0`), all arms zero IOGPU timeouts and ≥15 s cooldowns. CubeCL exact `e50ff62d` (includes `d34650f9` adaptive v2 + `e50ff62d` graph priming/usage on `06889bb5`); `dubu-stack` sync binary `feat/oc-metal` `d14796a` (graph absent) and graph binary `feat/oc-metal-graph` `63f2291` (`DUBU_METAL_GRAPH` present). **No dubu-side code change** this wave; defaults unchanged. Source: `metal/w4-cubecl-metal-v2.md`.
- **Adaptive v2 (`d34650f`, `CUBECL_METAL_CONCURRENT=adaptive`, default SERIAL):** large-grid guard forces Serial for a window mean **>2,048** threadgroups plus a **32-low-grid-window cooldown**. Qwen3-4B pp128/tg64 decisions byte-identical across runs (`799` windows, `72` Concurrent / `727` Serial, `4` changes, `0` large-grid): serial `169.02` -> adaptive `176.24 tok/s` (**+4.27%**), `tg64` `34.27 -> 34.22` (noise), parity **8/8 prompts × 64 tokens token-ID + text exact** (PPL `45.93238629086383`), logging overhead nil (clean `176.20` vs logged `176.26`). gemma4-20gb: `584` windows, `3` Concurrent / `581` Serial, `2` changes; `62` large-grid windows all Serial (`5,649–48,819` threadgroups; non-large max `1,663`), cooldown holds; normal-run means serial (n=4) `30.83` pp / `4.42` tg vs adaptive (n=2) `30.50` pp / `4.44` tg (**-1.1%** pp, **+0.5%** tg; small n, overlapping). Severe stalls hit **both** arms — serial `2/6` (`17.61`/`23.73` pp), adaptive `1/3` (`14.02` pp, `3.20` tg) — so the guard does **not** fix stalls and no improvement is claimed. muse-20gb decisions unchanged (`687` windows, `60` Concurrent / `627` Serial, `4` changes): pp `37.87 -> 38.93 tok/s` (**+2.80%** headline; pairwise `+4.23/+3.81/+0.30%` mixed), `tg16` `5.08 -> 5.05` (**-0.59%**) -> **no regression / uncertain gain**.
- **`avg_bytes` telemetry:** added; per-model window medians Qwen `14.0 MiB`, muse `19.5 MiB`, gemma `33.7 MiB`, and per-model ranges overlap -> threadgroups remain the clean separator (Qwen ≤`849`, muse ≤`444`, gemma large ≥`5,649` vs non-large ≤`1,663`), **no bytes gate**.
- **Graph priming / usage (`e50ff62d`, `feat/oc-metal-graph` `63f2291`, `DUBU_METAL_GRAPH=1`, default OFF):** debug counts `363` dispatches, `10` primers (`59/60` binds after dedup), `621` declared resources (`545` read-only / `76` written), range barriers `326/363`; bind dedup removed only **`1/60`** binds, and `CUBECL_METAL_GRAPH_SPLIT_USAGE=1` moves `545/621` buffers to `Read` (still `2` `useResources` calls) with **no consistent timing effect**. Qwen3 `tg64`: eager `33.75` (excl outlier) vs graph `33.89` (**+0.44%** excl) vs split `33.81` (**+0.20%** excl), first pass **-0.42%/-0.27%**; `tg256`: eager `34.07` vs graph `33.90` (**-0.50%**) vs split `33.98` (**-0.26%**); launches `24,803 -> 3,386` (`tg64`) / `95,087 -> 5,426` (`tg256`). Parity eager/graph/split **8/8 prompts × 64 tokens token-ID + text exact**, PPL identical `45.93238629086383`. Graph **never consistently beats eager** -> keep default OFF and split usage default off.
- **Verdict / defaults:** keep default serial concurrency, graph OFF, and cap/batch defaults (`64/384/512/3/kick12`, `max_batch 32` on 24 GiB). Adaptive v2 is a **safe conservative opt-in** (Qwen **+4.3%** pp retained; gemma `99.5%` Serial with large-grid markers but no measured perf/stall improvement; no bytes gate needed).

#### Metal wave-5 size-aware prefill batch default (2026-12-26)

- **Repo / branch / commit / host:** `mac01` (Apple M4 24 GiB, `metal-native`, fanless, `caffeinate -dimsu`, `thermalState=0`, ≥15 s cooldowns), zero IOGPU timeouts. `dubu-stack` `feat/oc-metal` `09b1387` (parent `d14796a`; integrated on `feat/opencode-perf-20261226` as `6bb08d1`); CubeCL snapshot `e50ff62d` (same snapshot both A/B arms). Source: `reports/verify-metal-w5.md` (`metal/w5-batch-defaults.md`).
- **Policy (`ComputePlan::prefill_batch_cap` / `resolve_prefill_batch`):** Apple `metal-native` `<= 32 GiB` resolves the prefill microbatch from total weight bytes (GPU + host + SSD-offloaded): `<= 6 GiB` -> `128`; the conservative `6..16 GiB` gap and `>= 16 GiB` -> `32`. `DubuConfig::for_hardware` raises the hardware default to `128` so unmodified configs pick it up; explicit `engine.max_batch` / `--max-batch` remain caps, `DUBU_UNSAFE_MAX_BATCH` bypasses all safe caps (`requested.max(1)`), and `DUBU_BATCH_SYNC_STRIDE` is untouched. Server `native_model` uses `prefill_batch_cap(model.resident_bytes())` (unknown bytes fall back to `32`; manifest `microbatch` remains a cap). Effective `128` requires `PrefillGraphPath::AppleCmma8x8` (platform bound `<= 32`); older Apple GPUs (e.g. `TiledF32`) clamp to `32` at load.
- **Qwen3-4B-Q4_K_M pp128/tg64 (no env, interleaved n=3):** old default `32` `168.82 tok/s` (TTFT `758.2 ms`, `tg64 34.08`, `24,803` launches, `41.32 MiB` scratch) -> new default `339.52 tok/s` (**+101.1%**, TTFT `377.0 ms`, `tg64 34.10`, `23,501` launches, `147.82 MiB` scratch); explicit `--max-batch 128` `339.39 tok/s`; `DUBU_UNSAFE_MAX_BATCH=1 --max-batch 64` `311.26 tok/s` (TTFT `411.2 ms`, `23,935` launches, `76.82 MiB` scratch). Greedy quant parity **8/8 prompts × 64 tokens token-ID + text exact** (PPL `45.93238629086383`, `75` scored tokens); greedy `--temperature 0 -n 16` text byte-identical across old32/newdef/exp128.
- **gemma4-20gb safety (`--ctx 512 -s engine.reserve_ram_fraction=0.25`):** stays at effective `32` (scratch `76.92 MiB`, launches `20,632`, KV `247.50 MiB`, UMA `16.38/18.00 GiB`); explicit `--max-batch 128` without unsafe also clamps to `32` (`76.92 MiB`, `20,632` launches). Normal `pp128`/`tg16` within noise of old (old normal `31.47`/`4.36` vs new default `30.15`/`4.37`; run spread `26.91–32.84` pp, tg `4.28–4.41`); intermittent stalls hit both old and new arms with zero timeouts (not commit-related).
- **Caveat:** configs pinning `engine.max_batch = 32` remain capped at `32`; unset `engine.max_batch` (or remove the line) to adopt the `128` default for small models.

---

### HIP T1 Q8_0SoA prefill GEMM (default-on, 2026-12-26)

- **Repo / branch / commits:** `dubu-stack` `feat/oc-hip` (`d429f27` opt-in T1 kernel family, `600e404` split-K guard, `8c80421` default-on gate; integrated on `feat/opencode-perf-20261226` as `c7e4b59` + `8d08db6` + `c9400a5`; baseline `35a8c18`). CubeCL snapshot `e60c5af3` (local/unpushed; same snapshot both A/B arms). Source: `reports/verify-hip-t1-final.md`.
- **Kernel / gate:** gfx1151 Wave32 WMMA T1 family (`gemm_q8_0_t1_128x128_bk64`, `+_moe`, `+_xq8`), `128x128x64` tile, 256 threads, single `36,864` B LDS buffer, register-staged next-tile prefetch, `s_setprio`, branchless clamped loads. `Q8_0SoA` `with_scratch` / `with_prequantized_scratch` is **default-ON** iff `k_split == 1` and `batch >= 64` (baseline `pick_gemm_ksplit` mirrored); `DUBU_DEV_Q8_GEMM_T1=0` disables everywhere, `=1` forces T1 including the opt-in strided/generic `linear()` path while still honoring both guards. `XQ8`, `RASTER=moe`, and `MCUMODE` stay off by default. Split-K shapes fall back to the baseline GEMM + reduce.
- **gemma-4-31B-it Q8_0 (gpu02, default-on env unset):** `pp512` `216.61 -> 273.75 tok/s` (**+26.38%**), `pp128` `156.20 -> 190.45 tok/s` (**+21.93%**), `pp64` `82.33 -> 83.05`, `tg64` `6.38–6.39` (flat); launches exact (`24,878` pp512 / `24,998` pp128 / `13,220` pp64); prefill profile `2,377.43 -> 1,881.79 ms` (**-20.85%**), layers L0/L5 B=512 `-21.7%`; `DUBU_DEV_Q8_GEMM_T1=0` restores base (`pp512` `216.67`), `=1` `273.37`. Greedy `--temperature 0` parity **byte-exact** short and long across base / cand-unset / `T1=0`.
- **Microbench:** `k_split == 1` geomean **`1.526x`** (14 shapes; min `1.15x`, max `2.29x`), all 26 shapes incl. fallback `1.254x`; T1 full-K vs base full-K **bit-exact `26/26`** (`1.429x`); split-K fallback exact after `600e404` (`26/26`). **6 real gemma prefill projection shapes geomean `1.504x`** (7 incl. `h×h` reference `1.474x`), M=512 `k_split==1` 11-shape `1.325x`.
- **qwen4 no-op control (gpu01):** qwen4 has no Q8_0SoA linear weights (dump has `0` `gemm_q8_0_soa*`/`gemm_q8_0_t1*` launches); `pp512` `952.29 -> 950.05 tok/s` (`-0.23%`, noise), `tg64` `45.42 -> 45.38`, launches exact `55,745`. Long greedy run-to-run nondeterminism (base `2/14` distinct continuations vs cand `2/7`, all `29,609` launches) is **pre-existing** on qwen4 and cannot come from T1.
- **ISA / host gate:** `57/57` kernels zero-spill on the T1 branch (`61/61` on the integrated tree incl. super-tile; `private_segment_fixed_size 0`, `ScratchSize 0`, `vgpr/sgpr_spill_count 0`, no scratch/dynamic stack; WGP T1 VGPR `231/231/238`, SGPR `24/23/23`, LDS `36,864 B`); runtime HIPRTC compile clean. Host: `t1_layout` `11/11` tests, `supertile` `6/6` tests, `DUBU_CHECK_HOST_ONLY=1 bash scripts/check.sh` exit 0 (fmt/clippy/usb4-rdma/50 host tests/readiness).
- **Caveats:** `batch >= 64` guard excludes the measured M=32 wide-N `32×21504×5376` `0.873x` regression (a 64-row T1 tile is a deferred follow-up); generic `linear()` / `gemm_q8_0_soa_strided` stays opt-in because its legacy i8 baseline differs from T1 f32 by `rel_l2 ~0.53%`; split-K T1 support is deferred (`1.4–1.7x` left on split-K tails; fallback exact); `XQ8` (~`0.53%` drift, ~`9.5%` slower), `RASTER=moe` (neutral), and `MCUMODE` (`+19.5%` T1 time) remain off.
- **Split-K follow-up (`4f2823b` + test-only clippy fix `1b930a6`; integrated as `f7929b0` + `cbbc196`, `gemma-4-31B-it-Q8_0.gguf` on `gpu02`, CubeCL `e60c5af3`):** adds `gemm_q8_0_t1_128x128_bk64_split`, which partitions K with the baseline `ceil(k_tiles / k_split)` ranges on `T1_BK = 64` boundaries, writes partial outputs to `partial_scratch` at `split_id * batch * rows`, and reuses `reduce_gemm_ksplit` in split order. **Split-K is default-ON iff** `batch >= 64` and `t1_tiles * k_split >= 48` (gated tails incl. `100x300x5376` and batch-32 shapes fall back exact); `k_split == 1` dispatch is unchanged and `DUBU_DEV_Q8_GEMM_T1=0` restores the baseline. Source: `reports/verify-hip-t1-splitk.md`.
- **Split-K microbench / parity:** 13 enabled split shapes geomean **`1.324x`** (10 shapes `>= 1.15x` geomean **`1.405x`**; min `1.173x` `512x260x8192`, max `1.921x` `512x1664x4096`); parity **exact 21/21 hashes** and **63/63 raw dumps `bitdiff=0`**; gated tails fallback exact.
- **Split-K E2E gemma-4-31B-it Q8_0 (gpu02, CubeCL `e60c5af3`):** `pp128` `190.40 -> 229.43 tok/s` (**+20.5%**), `pp64` quick `83.35 -> 129.94` (**+55.9%** — **mostly avoided lazy CubeCL JIT ~260–300 ms inside TTFT**; steady-state B=64 projected only **+0.8%** time due to QKV full-K row waste), `pp512` `273.76 -> 273.71` (flat), `tg64` `6.38` (flat), launches exact `13,220 / 24,998 / 24,878` (prefill `729` / decode `546`), `T1=0` restores baseline `pp512` `215.93`; greedy short+long **byte-exact**.
- **Split-K ISA / host / follow-ups:** `58/58` kernels zero-spill (split kernel VGPR `231` / SGPR `29` / LDS `36,864 B`, priv `0`); integrated host gate `DUBU_CHECK_HOST_ONLY=1 bash scripts/check.sh` exit 0 (fmt, clippy `-D warnings`, usb4-rdma check, 50 host tests, readiness; `1b930a6` clears 3 test-only clippy lints). Follow-ups: 64-row T1 tile or batch-64 gate for QKV at batch 64, then fused gate/up GeGLU epilogue.

#### T1 loop-diet + fused gate/up (exp-1, env-gated, 2026-12-26)

- **Repo / branch / commits:** `dubu-stack` `feat/oc-exp-1-t1diet` (`84d3c09` fused gate/up epilogue prototype, `3f7dbee` loop-diet + Variant C prototype, `5f4c7b7` env-gated dispatch + strict-module hooks, `f673c6c` gfx1151 scalar RNE f16-convert fix, `20bc21b` NPU-session guard fix; integrated on `feat/opencode-perf-20261226` as `9f297ae` + `329e4fb` + `bfb02dd` + `06c74c2` + `49073b6`, plus test-only clippy lint fix `dbb57d7`). Host `gpu02` (`gfx1151`), `gemma-4-31B-it-Q8_0.gguf`, CubeCL snapshot `e60c5af3` (same snapshot both A/B arms). Source: `reports/verify-exp1-w7-gpu.md`.
- **Kernel / gates (default OFF):** `DUBU_DEV_Q8_T1_DIET=1` selects `gemm_q8_0_t1_128x128_bk64_diet_{unit,scaled}` for the T1 full-K path (unit-scale X convert when `cols <= 16384`); `DUBU_DEV_Q8_T1_GATE_UP=1` (requires `DIET=1`) launches Variant C `gemm_q8_0_t1_gate_up_c_128x128_bk64_{geglu,swiglu}{,_unit}` from the strict no-fast-math HIPRTC module in the gemma4 dense prefill FFN, replacing gate GEMM + up GEMM + `fused_geglu` with one launch. Variant C: 512 threads, 128 tokens x 128 features (256 weight rows), 55,296 B LDS, virtual gate/up row interleave over existing `Q8_0SoA` buffers (no repack), in-register GLU, strict GeGLU/SwiGLU epilogue; guards cover gfx11, `k_split == 1`, `batch >= 64`, XQ8 off, f16-WMMA mode, aligned strides/X, i32 bounds, weight-buffer capacity and N/M tails. `DUBU_DEV_Q8_GEMM_T1=0` disables all T1/diet/fused paths. Split-K geometry/dispatch (`q8_gemm_baseline_geom`, `pick_gemm_ksplit_elems`, `gemm_q8_0_t1_128x128_bk64_split` + shared `reduce_gemm_ksplit`) is preserved; `q8_soa_baseline_ksplit` shares `pick_gemm_ksplit_elems` for the fused gate.
- **Diet alone (microbench, 27 shapes x 2 cells):** neutral/slightly negative — T1-eligible geomean **`0.984x` / `0.993x`** (all cells `0.987x` / `0.994x`, gemma6 `0.998x` / `0.989x`, M=512 `1.007x` / `0.997x`), with stable regressions `0.954–0.974x` (**-2.6% to -4.6%**) on `512/100/191/192x21504x5376`; e2e `pp512` **-1.84%** (`273.94 -> 268.90 tok/s`). Keep diet alone OFF.
- **Fused C microbench (vs separate T1-diet gate + up + GLU):** 12-shape GeGLU/SwiGLU geomean **`1.180x`** (all 24 cells `1.180x`); main `512x21504x5376` **`1.169x`** (`1.170x` / `1.168x`); min per-shape mean `1.0165x` (`100x21504x5376`), max `1.6894x` (`100x2150x128` SwiGLU).
- **Fused C E2E (`gemma-4-31B-it-Q8_0`, gpu02, 55 s cooldowns, avg of 2 interleaved runs):** `pp512` `273.94 -> 286.99 tok/s` (**+4.76%**, TTFT `1869.0 -> 1784.1 ms`), `pp128` `190.45 -> 190.98` (+0.28%), `pp64` `83.69 -> 84.15` (+0.55%), `tg64` `6.38 -> 6.39` (flat); launches `24,878 -> 24,758` / `24,998 -> 24,878` / `13,220 -> 13,100` (**-120** each); prefill synced launches `729 -> 609`; per-layer launches L0/L5 `14 -> 12`; prefill profile `1883.67 -> 1799.85 ms` (**-4.45%**), FFN `1249.25 -> 1155.74 ms` (**-7.49%**), QKV `+2.42%`, O `+0.60%`; layers L0 **-4.50%**, L5 -3.71%. Controls: `cand-off` `273.88` (-0.02%), `gateup-only` (DIET unset) `273.98` (+0.01%), `T1=0` `216.88`, launches exact.
- **Parity:** diet **54/54 hashes** (27 shapes) and **52/52 raw dumps bit-identical** vs base T1; fused pre-activation **12/12 shapes bit-exact**; GeGLU+SwiGLU **24/24 `bitdiff=0`, `maxabs=0`, `rel_l2=0`, `max_ulp=0`**; greedy `--temperature 0` short (132 B) + long (126 B) output **byte-identical across all arms** (`prompt_tokens`/`generated_tokens` equal; `T1=0` control exact).
- **ISA / host gate:** `f673c6c` replaced the invalid gfx1151 `v_cvt_pk_f16_f32` inline asm with scalar RNE `v_cvt_f16_f32` `.l`/`.h` converts; corrected instruction counts: diet **`365 -> 278`** per 32 WMMA (8.69, **-23.8%** both unit and scaled), Variant C **`365 -> 262`** (8.19, **-28.2%**, all modes); the earlier `255 / -30.1%` and `254` claims are obsolete. Merged HIPRTC source: **`70/70` kernels zero-spill** (`-O3` and `-mcumode`; `private_segment_fixed_size 0`, `ScratchSize 0`, `vgpr/sgpr_spill_count 0`, no scratch/dynamic stack; diet VGPR `236` / LDS `36,864 B`, Variant C VGPR `189` / LDS `55,296 B`). Host: `kernels::t1_` **44/44** tests (t1_diet 16, t1_gate_up 12, t1_layout 16 incl. split-K), `DUBU_CHECK_HOST_ONLY=1 bash scripts/check.sh` exit 0 (fmt, clippy `-D warnings`, usb4-rdma check, 50 host tests, readiness).
- **Caveats / default-on not justified:** e2e coverage is one model/arch (gemma-4-31B-it Q8_0, GeGLU, gfx1151); SwiGLU is validated only at micro level; no 28gb / Qwen4 no-op e2e. At `M=100` fused is **`~0.977x`** vs base T1 (`1.0165` fused x `~0.961` diet/base) and `pp64`/`pp128` are neutral-to-slightly-negative (`+0.55%` / `+0.28%` within noise), so a default-on `batch >= 64` gate is not justified; fused C also drags the diet tax onto QKV/O/down (QKV `+2.42%`, O `+0.60%`) — decoupling non-fused GEMMs from DIET is worth ~0.4–0.5% `pp512` before any default flip. Keep `DUBU_DEV_Q8_T1_DIET` / `DUBU_DEV_Q8_T1_GATE_UP` opt-in default OFF.
