# Quantization

dubu-stack runs GGUF directly and adds `.dubu` Row-Quad formats (`DQ2`–`DQ8`) plus rotated KV cache for unified memory.

## Why .dubu

- **GPU-aligned reads:** CPU-oriented GGML layouts cause unpacking overhead and LUT stalls on GPUs.
- **Finer scales:** OCP `E8M0` restricts scales to powers of two (2× jumps per step).
- **Mixed precision:** Uniform bit-widths waste RAM on cold MoE experts and under-protect sensitive layers.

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

## Budget planner

```sh
dubu quantize model.gguf --size 28gb --workload code --analyze

dubu quantize model.gguf -o ./model-28gb --size 28gb --recipe budget \
  --workload code --imatrix imatrix.gguf --block-ldlq --e2e-qp [--gsq] [--empirical] \
  [--hessians model.dubu-hes] [--sensitivity sensitivity.json] [--lora adapter.gguf]
```

- **Targets:** `20gb`–`480gb` size tiers (or host RAM) and workloads `reasoning`, `code`, `json-tools`, `general`, `knowledge`.
- **Allocation:** Riemannian Constrained Optimization (`RCO`) solves exact-budget mixed-precision selection across coupled tensor groups (selecting the better feasible solution vs greedy marginal knapsack), using empirical `--imatrix` expert router counts when present.
- **Protection:** Locks norms/biases/routers/SSM in `F32`, `TokenEmbedding` in `Q8_0`, and protects `lm_head`, indexers, `attn_k/v/o`, shared experts, dense leads, and super-weight `ffn_down`.
- **Calibration:** Dense `UE5M3` scale search, `--imatrix` diagonal-Hessian coordinate descent, `--block-ldlq`, `--e2e-qp`, `--gsq` (annealed Gumbel-Softmax joint code/scale refinement), `--empirical` sampled-row distortion profiling, `--hessians` binary Hessian archive (`DUBUHES1`), `--sensitivity` KLD/distortion JSON overrides, and `--lora` fold-in during quantization.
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
