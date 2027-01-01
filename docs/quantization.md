# Quantization

dubu-stack runs GGUF directly and adds `.dubu` Row-Quad formats (`DQ2`–`DQ8`) and rotated KV cache for unified memory.

## Why .dubu

- **GPU-aligned layouts:** Avoids GGML unpacking overhead and lookup-table stalls on GPUs.
- **Finer scales:** `UE5M3` gives 8× finer resolution than power-of-two `E8M0` at the same 1 byte per 32 weights.
- **Mixed precision:** Keeps sensitive layers accurate and packs cold MoE experts down to 2 bits.

## Pareto comparisons vs GGUF

Measured on AMD Strix Halo (`gfx1151`, ROCm HIP, `q8` KV) vs `llama.cpp b13559`.

### Gemma 4 31B (`lm-eval` 4-task suite, `n=117`)

| Format | Artifact Size | `pp512` (tok/s) | Decode `tg64` (tok/s) | `avg4` | GSM8K / IFEval / MATH-500 / BBH | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`.dubu 28gb` (`6.73 bpw`)** | **24.08 GiB (`−20.8%`)** | **226.2 (`1.13×`)** | **7.72 (`1.19×`)** | **88.98% (`+3.33 pt`)** | **83.3% / 93.3% / 86.7% / 92.6%** | **1,743** |
| `Q8_0` GGUF (`llama.cpp` / `dubu`) | 30.39 GiB | 199.4 | 6.47 | 85.65% | 83.3% / 83.3% / 83.3% / 92.6% | 1,815 |
| `Q4_K_M` GGUF (`llama.cpp`, ref) | 17.07 GiB | 212.5 | 10.61 | 88.15% | 86.7% / 90.0% / 83.3% / 92.6% | 1,896 |

### 4-bit & 30B class (`.dubu 20gb --recipe dynamic-hq` vs GGUF)

| Model & Format | Disk / GPU Weight | PPL | KLD Mean / P99 | Top-1 Flip | `pp512` (tok/s) | Decode `tg64` (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma 4 31B `.dubu 20gb` (`dynamic-hq` I3)** | **16.08 / 16.07 GiB (`−7.3%` GPU)** | **22.87 (`−19.3%`)** | **0.2775 / 5.56 (`−17.5% / −28.7%`)** | **10.12%** | **268.5 (`1.26×` vs `llama.cpp`)** | **10.51** |
| Gemma 4 31B `Q4_K_M` GGUF (`dubu` / `llama.cpp`) | 17.07 / 17.34 GiB | 28.34 | 0.3363 / 7.79 | 10.67% | 270.3 / 212.5 | 10.47 / 10.61 |
| **Muse Glimmer 1.5 30B `.dubu 20gb` (`dynamic-hq`)** | **17.08 GiB res (`−32.2%`)** | **2.8855 (`−0.0015`)** | **0.0164 / 0.2014** | **3.66%** | **350.2** (`85W`, `1.33×`) / **547.9** (`120W`) | **11.29** (`85W`, `1.48×`) / **12.0** (`120W`) |
| Muse Glimmer 1.5 30B `UD-Q6_K_XL` GGUF | 24.43 GiB / 25.19 GiB res | 2.8870 | — (ref) | — | 263.9 (`llama.cpp`) | 7.62 (`llama.cpp`) |

### Apple M4 24 GiB UMA (Metal, `18.62 GiB` working-set ceiling)

| Model & Format | Disk / GPU Res | `pp512` (tok/s) | Decode `tg64` (tok/s) | Quality / Fit |
| --- | ---: | ---: | ---: | --- |
| **Muse Glimmer 1.5 30B `.dubu 20gb`** | `17.09 / 17.08 GiB` | **47.38** | **5.89** (`99.5 GB/s`) | PPL **`2.8866`**, **`91.2%` T3** (`100%` RULER), KLD `0.0521` vs `Q4_K_XL` |
| Muse Glimmer 1.5 30B `UD-Q4_K_XL` (`dubu` / `llama.cpp`) | `14.60 / 15.00 GiB` | 50.52 / 50.81 | 6.59 / 6.76 | `UD-Q6_K_XL` (`24.43 GiB`) exceeds 24 GiB UMA |
| **Gemma 4 31B `.dubu 20gb`** | `16.08 / 16.07 GiB` | **36.55** | **5.48** (`94.2 GB/s`) | **`1.95×` decode** vs `dubu Q4_K_M` (`2.82`) |
| Gemma 4 31B `Q4_K_M` (`llama.cpp`) | `17.05 GiB` file | **OOM** (`pp128`: `45.9`) | `5.52` (`-p 0`) | `kIOGPUCommandBufferCallbackErrorOutOfMemory` on `pp512` |

- On `lm-eval` (`n=117`, `temp=0.0`, `seed=42`), 1 item shifts a task score by `3.3–3.7 pt`.
- Gemma 4 31B `Q8_0` ref PPL is `25.02`. `dynamic-hq` I6 reaches `9.38%` Top-1 flip; the `v3` prefill kernel hits `277.4 tok/s` `pp512` (`1.31×` vs `llama.cpp`) and `10.55 tok/s` `tg64`.
- On a 24 GiB Mac, `qwen4-35b-a3b-20gb` (`18.0 GiB` GPU + `20.75 GiB` host PLE = `39.0 GiB` UMA) and `ggml-org` Qwen4 GGUFs (`Q2_K` = `25.95 GiB`) exceed UMA without SSD offloading.

## Formats

Blocks pack 4 rows × 32 weights (4 × 64 for `DQ2_64`) into 128-bit slices (`64 B` resident, `4096 B` SSD-aligned).

| Format | bpw | Progressive | Role |
| --- | ---: | --- | --- |
| `DQ2_64` | 2.125 | — | Cold MoE tail |
| `DQ2` | 2.250 | — | Cold MoE tail / 2b base |
| `DQ3` | 3.250 | 2b + 1b | 3-bit MoE tier |
| `DQ3X` | 3.375–3.50 | 2b / 3b + outliers | Heavy-tailed MoE / dense |
| `DQ4` | 4.250 | 2b + 2b | Default 4-bit tier |
| `DQ4R` | 4.500 | 2.25 / 4.50 | 2b draft + 4b verify |
| `DQ5` | 5.250 | 4b + 1b | Prefill refinement / shield |
| `DQ6` | 6.250 | 4b / 5b / 6b | Sensitive dense / attention |
| `DQ8` | 8.250 | — | Near-lossless / MLA `c_KV` |

## Primitives

- **`UE5M3` scales:** 1 byte per 32 weights, `[2^-16, 30720.0]` range, branchless `f32` decode.
- **Block-32 `FWHT-32`:** Register-only Hadamard rotation spreads outliers without shared memory or barriers.
- **Progressive planes:** Prefix planes stay contiguous (`DQ4` 2b+2b, `DQ4R` draft/verify, `DQ5` 4b+1b, `DQ6` 4b/5b/6b).

## Budget planner & Dynamic HQ (`--recipe dynamic-hq`)

```sh
dubu quantize model.gguf --size 28gb --workload code --analyze

dubu quantize model.gguf -o ./model-28gb --size 28gb --recipe dynamic-hq \
  --workload reasoning --auto-calibrate [--calibrate-out ./cal] [--calibrate-chunks 6] \
  [--calibration-corpus code=./code.txt] [--lora adapter.gguf]
```

- **Targets:** `20gb`–`480gb` tiers for `reasoning`, `code`, `json-tools`, `general`, or `knowledge`.
- **Dynamic HQ:** Optimizes tail-aware KLD (`mean + 0.25×p99 + 0.10×max`), detects super-weights (`peak/RMS >= 18.0`), runs GSQ on sub-4-bit and BlockLDLQ/E2E-QP on `DQ4`–`DQ6`, and supports `--auto-calibrate`.
- **Protection:** Keeps norms/biases/routers/SSM in `F32` and embeddings in `Q8_0`; floors attention/output/SSM/PLE/HC projections at `DQ4+`; protects `lm_head`, shared experts, dense leads, and super-weight `ffn_down`.
- **Calibration flags:** `--imatrix`, `--block-ldlq`, `--e2e-qp`, `--gsq`, `--empirical`, `--hessians` (`DUBUHES1`), `--sensitivity`, `--auto-calibrate`, and `--lora`.
- **Tiered MoE:** Hot experts stay in UMA; cold tails stream from NVMe SSD (`ssd.offload=auto`).

## Rotated KV

| KV format | Bytes / 128-dim head | RAM vs `f16` |
| --- | ---: | --- |
| `f16` | 256 B | 1.0× |
| `q8` (default) | 136 B | **1.88× smaller** |
| `q4` (rotated) | 68 B | **3.76× smaller** |

`q4` applies `FWHT-32` before packing to preserve long-context quality. `k4v3` and `k4v2` pair 4-bit rotated keys with 3-bit or 2-bit values. MLA layers promote to `q8`; memory pressure steps `q8 -> q4` automatically.

## Benchmarks

- `dubu bench compare --preset prod-4bit` — PPL drift, KLD P95/P99, and structured-output checks.
- `dubu bench frontier --include-kv` — Pareto ranking by resident memory.

[Why dubu-stack](why-dubu.md) · [Formats](formats.md) · [Serve models](serving.md) · [Engine spec](engine/quantization.md)
