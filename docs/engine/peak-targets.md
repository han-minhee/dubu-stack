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
   * Strix Halo (`gfx1151` `16×16×16` WMMA): **`~59.0 TFLOPS`** FP16/BF16 peak per node (`118.0 TFLOPS` 2-node TP2).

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
