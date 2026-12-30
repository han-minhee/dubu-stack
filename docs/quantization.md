# Quantization

dubu-stack runs GGUF directly and adds `.dubu` Row-Quad formats (`DQ2`–`DQ8`) plus rotated KV cache for unified memory.

## Why .dubu

- **GPU-aligned reads:** CPU-oriented GGML layouts cause unpacking overhead and LUT stalls on GPUs.
- **Finer scales:** OCP `E8M0` restricts scales to powers of two (2× jumps per step).
- **Mixed precision:** Uniform bit-widths waste RAM on cold MoE experts and under-protect sensitive layers.

## Pareto comparisons vs GGUF

Measured on AMD Strix Halo (`gfx1151`, ROCm HIP, `q8` KV) against `llama.cpp b13559` GGUF baselines.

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
| **Muse Glimmer 1.5 30B `.dubu 20gb` (`dynamic-hq`)** | **17.90 GiB (`−26.8%` / `−6.54 GiB`)** | **2.8839 (`−0.0031`)** | — | — | **324.2** | **10.85** |
| Muse Glimmer 1.5 30B `UD-Q6_K_XL` GGUF | 24.44 GiB | 2.8870 | — | — | — | — |

- Small-`n` caveat: on `lm-eval` (`n=117`, `temp=0.0`, `seed=42`, `q8` KV), 1 question shifts a task score by `3.3–3.7 pt`.
- Gemma 4 31B `Q8_0` reference PPL is `25.02` (`ctx=4096`, `q8` KV). On `dynamic-hq` I6, Top-1 flip improves further to `9.38%`; the separate `v3` prefill kernel reaches `277.4 tok/s` `pp512` (`1.31×` vs `llama.cpp`) and `10.55 tok/s` `tg64`.
- Matched `UD-Q6_K_XL` `pp512`/`tg64` throughput for Muse Glimmer 1.5 30B was not benchmarked on `llama.cpp`.

## Formats

Each block packs 4 rows × 32 weights (4 × 64 for `DQ2_64`) into 128-bit `vec4<u32>` slices (`64 B` resident, `4096 B` SSD-aligned).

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

- **`UE5M3` scales:** 1 byte per 32 weights (same as `E8M0`), 8× finer resolution over `[2^-16, 30720.0]`, branchless `f32` decode.
- **Block-32 `FWHT-32`:** Orthogonal Hadamard rotation spreads outliers in GPU registers (`plane_shuffle_xor`), using zero shared memory or barriers.
- **Progressive planes:** Offset-binary mid-riser coding keeps prefix planes contiguous (`DQ4` 2b+2b, `DQ4R` decoupled draft/verify, `DQ5` 4b+1b, `DQ6` 4b/5b/6b).

## Budget planner & Dynamic HQ (`--recipe dynamic-hq`)

```sh
dubu quantize model.gguf --size 28gb --workload code --analyze

dubu quantize model.gguf -o ./model-28gb --size 28gb --recipe dynamic-hq \
  --workload reasoning --auto-calibrate [--calibrate-out ./cal] [--calibrate-chunks 6] \
  [--calibration-corpus code=./code.txt] [--lora adapter.gguf]
```

- **Targets:** `20gb`–`480gb` size tiers (or host RAM) and workloads `reasoning`, `code`, `json-tools`, `general`, `knowledge`.
- **Dynamic HQ (`--recipe dynamic-hq`):** Uses Riemannian Constrained Optimization (`RCO`) with tail-aware KLD (`kld_mean + 0.25*kld_p99 + 0.10*kld_max`), auto-enables empirical distortion & kurtosis/peak-to-RMS (`>= 18.0`) super-weight detection, applies GSQ to sub-4-bit (`DQ2`/`DQ3`/`DQ3X`) and fast BlockLDLQ/E2E-QP to `DQ4`/`DQ5`/`DQ6`, and supports native `--auto-calibrate`.
- **Protection:** Locks norms/biases/routers/SSM in `F32`, `TokenEmbedding` in `Q8_0`, promotes `attn_v`/`attn_output`/`attn_gate`/`ssm_out`/`linear_attn.out_proj`/`ple_key`/`ple_value`/`hc_*_up`/`hc_*_down` to `AttnValueOrOutput` (floor `>= DQ4`, never `DQ3`), and protects `lm_head`, indexers, shared experts, dense leads, and super-weight `ffn_down` (`SuperWeightDownProj`).
- **Calibration:** Dense `UE5M3` scale search, `--imatrix` diagonal-Hessian coordinate descent, `--block-ldlq`, `--e2e-qp`, `--gsq` (annealed Gumbel-Softmax joint code/scale refinement), `--empirical` sampled-row distortion & super-weight profiling, `--hessians` binary Hessian archive (`DUBUHES1`), `--sensitivity` KLD/Max-KLD JSON overrides, `--auto-calibrate`, and `--lora` fold-in during quantization.
- **Tiered MoE:** Keeps hot experts pinned in UMA, mid experts in UMA cache, and cold tail experts in `DQ2`/`DQ2_64` on NVMe SSD (`ssd.offload=auto` by default at serve time).

## Rotated KV

Byte size per 128-dim attention head (shorter = less RAM for long context):

| KV format | Bytes / 128-dim head | RAM vs `f16` |
| --- | ---: | --- |
| `f16` | 256 B | 1.0× (baseline) |
| `q8` (default) | 136 B | **1.88× smaller** |
| `q4` (rotated) | 68 B | **3.76× smaller** |

- **`q4` rotated** applies `FWHT-32` Hadamard rotation before 4-bit packing to spread outliers and preserve long-context accuracy.
- **`k4v3` / `k4v2`:** 4-bit rotated keys paired with 3-bit or 2-bit Gaussian Lloyd-Max values.
- **Safeguards:** Auto `q8` promotion on MLA layers and automatic `q8 -> q4` step-down under memory pressure.

## Benchmarks

- `dubu bench compare --preset prod-4bit` — PPL drift, KLD P95/P99, and structured-output checks.
- `dubu bench frontier --include-kv` — Pareto ranking against total resident memory.

[Why dubu-stack](why-dubu.md) · [Formats](formats.md) · [Serve models](serving.md) · [Engine spec](engine/quantization.md)
