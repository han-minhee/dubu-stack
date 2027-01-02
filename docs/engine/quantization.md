# Quantization and `.dubu` Format

`.dubu` stores weights and tables in UMA-aligned Row-Quad planar layouts (`SHARD_ALIGN` 64 B for resident tensors, `SHARD_SSD_ALIGN` 4096 B for SSD-tierable cold experts, progressive LSB refinement slices, and Engram/PLE tables).

## Row-Quad Format Ladder

All canonical formats live in [`crate::core::rowquad`](../../crates/dubu/src/core/rowquad/mod.rs) with GPU kernels in [`crate::kernels::quant`](../../crates/dubu/src/kernels/quant/mod.rs).

| Format | bpw | Layout | Progressive / Prefix | Role |
| --- | ---: | --- | --- | --- |
| `DQ2_64` | 2.125 | `2×vec4<u32>` + UE5M3/64 | — | Compact cold MoE tail |
| `DQ2` | 2.250 | `2×vec4<u32>` + UE5M3/32 | — | Cold MoE tail / 2b base |
| `DQ3` | 3.250 | `2×vec4<u32>` (`b2`) + `1×vec4<u32>` (`b1`) + UE5M3/32 | 2b + 1b | 3-bit MoE tier |
| `DQ3X` | 3.375–3.50 | `DQ3` + `u16\|bf16` sorted outlier table | 2b / 3b + sparse delta | Residual-outlier MoE / dense shield |
| `DQ4` | 4.250 | `2×vec4<u32>` (`hi`) + `2×vec4<u32>` (`lo`) + UE5M3/32 | 2b + 2b | Default 4-bit production tier |
| `DQ4R` | 4.500 | 2b base (`s_base`) + 2b residual (`s_res`) | 2.25 / 4.50 decoupled | 2b draft + 4b verify |
| `DQ5` | 5.250 | `4×vec4<u32>` (`b4`) + `1×vec4<u32>` (`b1`) + UE5M3/32 | 4b + 1b | Prefill +1b refinement / hot shield |
| `DQ6` | 6.250 | `4×vec4<u32>` (`b4`) + `2×vec4<u32>` (`b2`) + UE5M3/32 | 4b / 5b / 6b | Sensitive dense / attention |
| `DQ8` | 8.250 | `8×vec4<u32>` (`i8`) + UE5M3/32 | — | Near-lossless & MLA `c_KV` |

### Shared Primitives

- **`UE5M3` scale** (1 byte per 32 weights, bias 17, `0 -> 0.0`): branchless decode `select(b == 0, 0.0, bitcast(((b >> 3) + 110) << 23 | ((b & 7) << 20)))`. Use `f32_to_ue5m3_checked` and `audit_rowquad_ue5m3_scales` to audit block scales against `[UE5M3_MIN_NORMAL, UE5M3_MAX_VAL]` (`2^-16..30720.0`) for underflow, saturation, or non-finite values without changing the zero-overhead `f32_to_ue5m3` encoder.
- **Format tiers (`QuantFormatTier`) & codec registry (`QuantCodecRegistry`)**: `DType::quant_tier()` and `MediaQuantFormat::tier()` classify formats into `Floating`, `Production` (`DQ2`, `DQ4`, `DQ6`, `DQ8`, `Q8_0`, `W8A8Int8ConvRot`, `Fp8E4M3Scaled`), `Experimental` (`DQ2_64`, `DQ3`, `DQ3X`, `DQ4R`, `DQ5`, `MXFP4`, `NVFP4`, `SvdQuantW4A4`), and `LegacyGguf`. `builtin_quant_codecs()` exposes these entries with defaulted `tier`, `format_version`, and `media_compatible` flags; FP4 (`mxfp4`, `nvfp4`) encoders live in `dubu_quant::quant::fp4` (Four Over Six adaptive block scaling and MR-GPTQ block-Hadamard rotation).
- **Media `comfy_quant` & W8A8 LoRA fold-in**: `parse_and_validate_comfy_quant` strictly validates `format` (`int8_tensorwise`, `float8_e4m3fn`, `svdquant_w4a4`), `schema_version` (`1`), `convrot_groupsize` (`16 | 64 | 256` when `convrot: true`), and SVDQuant `rank` (`16 | 32 | 64`). Offline `apply_lora_delta_f32` and `quantize_w8a8_int8_convrot_with_lora` fold `scale * (B @ A)` before regular Hadamard `convrot` rotation (`(W + ΔW) H_G = W H_G + ΔW H_G`).
- **Row-Quad scale packing**: 4 output rows share one `u32` scale word per block (`scales[rq * blocks_per_row + b]`).
- **Block-32 FWHT**: register-only `plane_shuffle_xor` butterfly (`fwht_block32_shuffle_kernel`), zero shared memory and zero barriers.
- **Branchless nibble/BF16 unpack**: magic-constant `u4 -> f32` and shift-only `bf16 -> f32` across all GPU backends.

## Offline Quantization & Budget Planner

```sh
dubu quantize <model> --size <SIZE> --recipe <budget|dynamic-hq> \
  --workload <reasoning|code|json-tools|general|knowledge> \
  [--auto-calibrate] [--calibrate-out <dir>] [--calibrate-chunks <n>] \
  [--calibration-corpus <domain=path>] [--imatrix <path>] [--block-ldlq] \
  [--e2e-qp] [--gsq] [--empirical] [--hessians <path>] [--sensitivity <path>]
```

- **Size-only profiles**: `20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `100gb`, `180gb`, `200gb-2node`, `400gb-4node`, `480gb`.
- **Planner rules** ([`crates/dubu/src/core/budget/`](../../crates/dubu/src/core/budget/mod.rs)): solves exact-budget mixed-precision selection via Riemannian Constrained Optimization (`BudgetAllocationSolver::Rco`, selecting the better feasible plan vs greedy knapsack). When empirical KLD/Max-KLD telemetry (`TensorKldMetrics`) is available, optimizes `kld_mean + 0.25*kld_p99 + 0.10*kld_max` directly (×`1.5` for super-weights); otherwise lifts the KLD clamp to `64.0`, boosts auto-detected super-weights `4.0×`, and blends worst-row distortion. Promotes `ssm_out`, `linear_attn.out_proj`, `attn_gate`, `ple_key`/`ple_value`, and `hc_*_up`/`hc_*_down` to `AttnValueOrOutput` (floor `>= DQ4`), separates `SuperWeightDownProj` (`6.5`) and `DownProj` (`3.0`) from `BulkFfnOrExpert` (`1.0`), keeps MoE experts within `{Q8_0, DQ4, DQ3, DQ2}` with matched `ffn_gate_exps`/`ffn_up_exps` dtypes, keeps `TokenEmbedding` at `Q8_0`, and co-optimizes `q8` vs `q4` KV against `WEIGHT_EVICTION_THRESHOLD_BYTES`.
- **Dynamic HQ (`--recipe dynamic-hq`)**: activates RCO with precision-sensitive floor guards, auto-enables `--empirical` (including kurtosis/peak-to-RMS `>= 18.0` super-weight detection), applies `--gsq` on sub-4-bit (`DQ2..DQ3X`) and fast `BlockLDLQ`/`E2E-QP` on `DQ4`/`DQ5`/`DQ6`, and integrates with `--auto-calibrate`.
- **Calibration**: Hessian-aware `UE5M3` scale search, exact diagonal-Hessian FWHT-32 coordinate descent with `--imatrix`, optional `BlockLDLQ` error feedback, E2E-QP scale recovery, `--gsq` Gumbel-Softmax joint code/scale refinement ([`gsq.rs`](../../crates/dubu/src/core/gsq.rs)), `--empirical` sampled-row distortion & super-weight profiling, `--hessians` binary archives (`DUBUHES1`), `--sensitivity` KLD/Max-KLD JSON profiles, and `--auto-calibrate`.
- **Evaluation gates**: `dubu bench compare --preset prod-4bit` checks PPL drift, KLD P95/P99, and structured-output regressions; `dubu bench frontier --include-kv` ranks candidates against total resident memory.

### Local Build Profiles

| Model | Profiles |
| --- | --- |
| DeepSeek V4.1 Flash | `200gb-2node` |
| Gemma 4 31B | `20gb`, `28gb` |
| Muse Glimmer 1.5 | `20gb`, `28gb`, `42gb` |
| NemoChonk-Flash-422B-A24B-Preview | `180gb`, `200gb-2node` |
| NemoChonk-Nano-95B-A7B-Preview | `42gb`, `56gb` |
| Qwen4 35B A3B | `20gb`, `42gb` |

## KV Cache, SSD Tiering, and Runtime Adaptation

- **KV dtypes**: `f16`, `q8`, rotated `q4`, asymmetric `k4v3` and `k4v2`. Single-latent MLA layers (`kv_tied_k_v && n_kv_heads == 1`) auto-promote to `q8` via `effective_layer_kv_dtype()`.
- **SSD tiering** ([`crate::core::ssd`](../../crates/dubu/src/core/ssd/mod.rs)): `ColdExpertSsdTier`, `CrossLayerRouterPredictor`, 4 KiB-aligned `FixedBufferPool`, Linux `io_uring` with `DirectBlockFile` fallback, and `B*` crossover gating for prefill refinement streaming.
- **Speculative expert cap**: `--moe-spec-expert-budget <N>` limits active experts verified per token during speculative decode.
- **Platform adaptation** ([`ComputePlan`](../../crates/dubu/src/core/profile/mod.rs)): selects `DecodeKernelPath`, `PrefillGraphPath`, `SyncGraphPolicy`, microbatch caps, `WeightMatrix::RowChunked` splitting, WDDM heap spillover, and automatic KV step-down at load time without changing `.dubu` artifacts.
