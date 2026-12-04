# Strix Halo ablation results

## Roofline and profiling rerun

The Radeon 8060S reached 242.60 GB/s on the 512 MiB streaming workload,
94.8% of the nominal 256 GB/s memory link. The register-resident WMMA
microbenchmarks reached 53.43 TFLOP/s FP16, 48.91 TFLOP/s BF16, and 50.30
TOP/s UINT8. These rates establish ceilings for the corresponding kernels.

The pinned ROCprofiler 10.1 container needed a writable working directory
and `HOME`, plus the native benchmark library directory in
`LD_LIBRARY_PATH`. With those settings, the 16-token Qwen3.8 27B Q5_K_M
decode trace completed with HIP graphs off. MMVQ accounted for 95.09% of
1,412.47 ms of summed GPU kernel time. Gated DeltaNet accounted for 1.44%
and activation quantization for 0.72%. The trace prioritizes MMVQ for this
decode workload.

The Q3 Wave32 study passed 11 selected ROCm operator cases under each of
the default, one-, two-, and four-wave layouts. The fastest single-token
dense result for each type on the 4,096 × 14,336 shape was:

| Format | Default µs | Best µs | Waves |
| --- | ---: | ---: | ---: |
| Q3_K | 70.53 | 68.64 | 1 |
| IQ3_XXS | 90.41 | 87.30 | 4 |
| IQ3_S | 103.32 | 97.26 | 4 |

Four waves increased the single-token indexed Q3_K result from 18.56 to
19.67 µs. The host recorded five swap-ins during the sweep. Keep the layout
opt-in pending clean, matched model runs.

## Thermal pacing on a live request

The Inkling mixed artifact completed its 12 native timing requests with
11 pause-and-resume cycles. The hottest pacing sample was 88.125°C. At
30,720 prompt tokens it reached a median 407.63 prefill tok/s and 26.67
decode tok/s, including pauses. The log verified 49 layers on ROCm.
Five swap-ins and failed serving canaries kept the profile unqualified.

The later screen of the same Inkling weights (`019157a5`) also completed
all 12 timings with 49 layers on ROCm. At 30,720 prompt tokens the median
was 182.44 prefill tok/s, 18.43 decode tok/s, and 168.40 s to the first
visible token. It recorded 11 swap-ins and failed all three canaries with
reasoning disabled. A separate held-out comparison scored these weights
103/164 on HumanEval against 114/164 for the published UD-Q4_K_M control.

An idle lease verified that the driver accepted `low` DPM and restored
`auto` at exit. This GPU exposes PPT telemetry. The 65 W setting is a
feedback target on this host.

The later Gemma 4 31B Q4_K_M one-node run completed 11 of 12 requests with
all 61 layers offloaded to ROCm. It reached 84°C and 72.89 W sampled PPT
with the 65 W feedback target. Both the GPU clock limit and container CPU
quota were active for 1,142 samples. At 512 prompt tokens the three
requests had medians of 108.46 prefill tok/s and 3.45 decode tok/s. At
30,720 tokens the two completed requests had medians of 74.72 and 2.67
tok/s. The 1,400-second reservation expired during the third long
request, and the node recorded 37 swap-ins. These timings describe the
partial, power-governed run.

The Qwen3.8 27B Q5_K_M candidate (`5b61e13d`, 19.64 GB) completed
all 12 timing requests with 66 layers on ROCm. Each row reports the median
of three uncached requests in the same 32K, single-slot Q8_0 profile.

| Prompt tokens | Prefill tok/s | Decode tok/s | First visible token, s |
| ---: | ---: | ---: | ---: |
| 512 | 93.84 | 3.60 | 5.46 |
| 2,048 | 118.22 | 3.65 | 17.33 |
| 8,192 | 122.46 | 3.49 | 66.90 |
| 30,720 | 105.40 | 3.84 | 291.46 |

The reservation expired during the canary step. The host recorded 39
swap-ins from timing start through cleanup. This run supplies observed
serving timings and leaves the Q5_K_M profile unqualified.

## Paired Qwen 27B quantization and row-wave screens

Two counterbalanced blocks on one Strix Halo node completed all ten
model and kernel arms with 66/66 layers on ROCm. The pinned HIP study
build used Flash Attention, Q8_0 KV, batch 2,048, and microbatch 256.
Each entry is the median of the two block medians, with two samples per
block. Prefill adds 512 prompt tokens, and decode generates 64 tokens.
Rates are tokens/s.

| Artifact and layout | Weights, GB | Prefill at 0 | Decode at 0 | Prefill at 8,192 | Decode at 8,192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy Unsloth UD-Q4_K_M (`322e194f`) | 16.46 | 213.59 | 4.99 | 139.97 | 5.32 |
| Unsown solver (`e70fe83d`), default waves | 19.33 | 193.35 | 4.40 | 147.28 | 4.32 |
| Unsown Q5_K_M (`5b61e13d`) | 19.64 | 184.64 | 4.31 | 117.98 | 4.44 |
| Unsown solver, one row wave | 19.33 | 211.70 | 4.31 | 144.62 | 4.34 |
| Unsown solver, two row waves | 19.33 | 204.75 | 4.36 | 156.11 | 4.42 |

The published quant led decode at both depths. The Unsown solver with two
row waves improved its own 8,192-depth prefill by 6.4% and decode by
2.4%, with a 0.9% decode slowdown at depth zero. All reverse-order arms
recorded zero swap or OOM events. The first publisher, solver default,
and solver one-wave arms recorded host paging. The paired screen leaves
runtime selection pending clean paired evidence and matching quality.

## Matched 32K Gemma quantization screen

A second Strix Halo node ran Unsloth's Q4_K_M and both Unsown builds using
llama.cpp-unsown `b425fb9ac`, Flash Attention, 256-token microbatches, and
one 32,768-token slot with Q8_0 KV. All 61 layers offloaded to ROCm on
every arm. Each entry gives the median of two uncached requests per
prompt length. Each request generated 64 tokens.

| Artifact | Size, GB | Prefill tok/s at 512 | Decode tok/s at 512 | First token at 512, s | Prefill tok/s at 30,720 | Decode tok/s at 30,720 | First token at 30,720, s | Host swap-ins during timings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unsloth Q4_K_M (`38bd64c8`) | 18.32 | 133.16 | 3.57 | 4.52 | 77.59 | 2.69 | 395.94 | 59 |
| Unsown Q4_K_M (`48e5ac96`) | 18.32 | 113.23 | 3.66 | 5.13 | 77.50 | 2.70 | 396.42 | 61 |
| Unsown IQ4_NL (`dd6b43a9`) | 17.65 | 180.33 | 3.64 | 3.74 | 75.71 | 2.88 | 405.79 | 33 |

IQ4_NL reduced the artifact size by 3.7%. At 30,720 tokens it decoded
7.1% faster and took 2.5% longer to emit the first visible token. The
512-token prefill rates varied substantially between repeats. All three
arms passed the arithmetic and retrieval canaries and produced the same
failing JSON-canary output hash. There were no swap-outs or OOM kills.
The swap-ins and JSON results leave these timing screens unqualified.

A separate run of the same Unsloth weights reproduced that JSON output
hash. The model wrapped the correct object in a Markdown code fence. An
explicit request for plain JSON, API JSON-object mode, and API JSON-schema
mode each returned the expected parseable object. This probe tested the
published control and matched the output hash from all three arms.

The first node completed a separate depth sweep with the same Unsown Q4_K_M
weights (`48e5ac96`). Each row reports the median of three uncached
requests with the same Q8_0 KV and full 61-layer ROCm placement.

| Prompt tokens | Prefill tok/s | Decode tok/s | First visible token, s |
| ---: | ---: | ---: | ---: |
| 512 | 156.64 | 3.82 | 3.27 |
| 2,048 | 97.87 | 4.50 | 20.93 |
| 8,192 | 100.07 | 3.37 | 81.86 |
| 30,720 | 74.74 | 2.67 | 411.04 |

The depth sweep recorded 48 timed swap-ins, zero swap-outs, and zero OOM
kills. Its JSON output hash matched the second node's original probe.

### Bilingual perplexity on the serving backend

The `b425fb9ac` native evaluator ran fixed English and Korean held-out
fixtures on the second Strix Halo node. Lower perplexity is better. These
values apply to the fixed text and its scoring setup.

| Artifact | English perplexity | Korean perplexity |
| --- | ---: | ---: |
| Unsloth Q4_K_M (`38bd64c8`) | 17,874.8782 | 593.1178 |
| Unsown Q4_K_M (`48e5ac96`) | 17,419.8233 | 560.8305 |
| Unsown IQ4_NL (`dd6b43a9`) | 8,608.5283 | 495.3134 |

IQ4_NL lowered perplexity by 51.8% in English and 16.5% in Korean relative
to the publisher control. This cleared the threshold to start the matched
164-task HumanEval and nine-canary comparison on the same backend.

A first-node cross-check used the same Unsown Q4_K_M weight and the first four
English chunks. The Q8_0, microbatch 256 arm reproduced the second node's
four-chunk estimate exactly. CPU evaluation of the same text also
returned high absolute perplexity.

| Backend | KV | Flash Attention | Microbatch | English perplexity |
| --- | --- | --- | ---: | ---: |
| ROCm | Q8_0 | On | 256 | 9,861.0312 |
| ROCm | Q8_0 | On | 128 | 9,872.9932 |
| ROCm | F16 | On | 256 | 10,000.8748 |
| ROCm | F16 | Off | 256 | 10,709.5800 |
| CPU | F16 | Off | 256 | 9,745.9514 |

All ROCm arms placed 61 layers on the GPU. The four-chunk comparison
checks the score scale and sensitivity to runtime settings. The matched
coding and canary evaluation supplies separate generated-output evidence.

## Swap attribution during native evaluation

A 180-second kernel trace covered part of the Gemma held-out perplexity
run on the second Strix Halo node. It attributed all seven swap reads
during that window to the container control plane. Five came from
`dockerd` and two from `containerd`. The host swap-in counter rose by
seven, with zero swap-outs and zero OOM kills. The attribution applies
to this trace window.

For the serving-backend replay, use a Linux process descriptor to watch
the native evaluator during timing. Record host counters and the
evaluator cgroup's memory counters alongside the timing output.

## K and IQ format comparison

On gfx1151 at fork tip `b425fb9ac`, the dense HIP matmul benchmark used the
same 4,096 × 14,336 weight shape and F32 activations for each type. Values
are microseconds per dispatch. The activation width separates single-token
matvec from prefill-shaped matmul.

| Weight type | One activation column | 512 activation columns |
| --- | ---: | ---: |
| Q3_K | 70.01 | 3,900.64 |
| IQ3_XXS | 95.22 | 3,525.37 |
| IQ3_S | 104.70 | 3,538.58 |
| Q4_K | 93.62 | 2,991.04 |
| IQ4_XS | 64.64 | 3,361.63 |
| IQ4_NL | 74.91 | 3,350.09 |
| Q5_K | 186.20 | 3,643.15 |
| Q6_K | 218.82 | 5,665.35 |

Q3_K took less time at width one and more at width 512 than either IQ3
type. IQ4_XS took less time at width one and more at width 512 than Q4_K.
These timings isolate one shape. A published K-XL GGUF can mix IQ and K
types, and the whole-model rate depends on that mix and its storage cost.

The whole-model comparison used the pinned Unsloth Qwen3.8 27B GGUFs on
one Strix Halo node. Every cell used the same HIP build, full GPU layer
offload, Flash Attention, microbatch 256, and three repeats. Prefill
columns use 2,048 prompt tokens. Decode columns use 64 generated
tokens. All rates are tokens/s.

| Weight mix | KV | Prefill | Decode | Prefill at depth 8,192 | Decode at depth 8,192 |
| --- | --- | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | Q8_0 | 351.99 | 12.24 | 309.23 | 11.94 |
| UD-IQ4_XS | Q8_0 | 363.38 | 14.55 | 319.90 | 14.09 |
| UD-Q4_K_XL | Q4_0 | 346.67 | 12.21 | 307.29 | 11.94 |
| UD-IQ4_XS | Q4_0 | 361.77 | 14.53 | 319.57 | 14.17 |

The 17.66 GB UD-Q4_K_XL contains 8.42 GB of Q5_K and 3.89 GB of IQ4_XS.
The 14.35 GB UD-IQ4_XS contains 8.06 GB of IQ4_XS. Its measured decode
lead was 18–19% at both depths. The host recorded 2–9 swap-ins per
configuration, zero swap-outs and zero OOM kills. The highest temperature
was 89.125 °C. The results provide a speed screen for these specific
artifacts. [Pinned weight locks](../searches/qwen3-8-27b.json)
The later legacy UD-Q4_K_M control reached the 90 °C guard during the
depth sweep. It has no complete row in this comparison.

### Routed MiniMax projection shapes

The gfx1151 row-wave study `eca6d0473` measured single-token indexed
matvec for both MiniMax expert projection shapes. Each dispatch uses
four of 128 experts. The harness compares every output to a CPU dot
product of the same dequantized weights and FP32 inputs. The worst
normalized mean squared error was `2.28e-8`. Every process recorded zero
host swap-ins, swap-outs, and OOM kills.

Values are microseconds per dispatch. Each cell averages the medians
from two process runs in opposite layout order. Each median uses seven
groups of 128 dispatches.

| Weight type | Output rows × input columns | Active weight MB | Default | One wave | Two waves | Four waves |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q3_K | 3,072 × 6,144 | 32.44 | 105.65 | 101.54 | 104.75 | 104.30 |
| Q3_K | 6,144 × 3,072 | 32.44 | 108.31 | 106.76 | 107.40 | 106.68 |
| IQ3_XXS | 3,072 × 6,144 | 28.90 | 137.71 | 139.39 | 139.29 | 135.80 |
| IQ3_XXS | 6,144 × 3,072 | 28.90 | 141.37 | 142.16 | 140.80 | 140.23 |
| IQ3_S | 3,072 × 6,144 | 32.44 | 180.18 | 159.45 | 159.30 | 159.39 |
| IQ3_S | 6,144 × 3,072 | 32.44 | 160.03 | 160.52 | 161.83 | 159.31 |
| Q4_K | 3,072 × 6,144 | 42.47 | 196.96 | 194.50 | 194.54 | 195.03 |
| Q4_K | 6,144 × 3,072 | 42.47 | 240.13 | 188.50 | 190.46 | 195.22 |

Q3_K and IQ3_S use the same active bytes at both shapes. Under the
one-wave layout, Q3_K took 36% and 33% less time at the two shapes.
The default IQ3_S and Q4_K timings for one shape each differed
substantially between the two processes. Use the full-model matrix to
test the mixed publisher GGUFs. Repeated deterministic inputs also
permit cache reuse, so use the streaming test for physical bandwidth.

Separate ROCProfiler runs disabled HIP graphs to record kernel time.
Indexed matvec accounted for 97.8% of summed GPU kernel time in both
layouts. Q8_1 activation quantization accounted for about 2.2%. Q3_K's
kernel median fell from 98.46 to 87.20 microseconds for 3,072 output rows
and from 103.15 to 82.27 for 6,144 rows. The one-wave kernel used 56
vector registers versus 48 for the default, with zero scratch spills.
The graph-enabled dispatch results above show smaller changes.

To build the [routed matvec harness](gfx1151-routed-matvec.cpp) against
the exact native study build, set `GGML_LIB` to the directory holding
its GGML shared libraries.

### Q3_K signed-byte unpacking

An `eca6d0473` study variant expanded each high bit into the signed byte
before issuing one dot product. Both builds matched the CPU dot-product
oracle at each projection shape, with maximum NMSE `1.95e-8`. The variant
passed four selected ROCm operator cases at each wave setting. All eight
timed processes recorded zero swap-ins, swap-outs, and OOM kills.

Each cell averages the medians from two counterbalanced processes with
HIP graphs enabled. The table gives microseconds per dispatch.

| Output rows × input columns | Row layout | Baseline | Signed-byte variant | Time increase |
| --- | --- | ---: | ---: | ---: |
| 3,072 × 6,144 | Default | 96.44 | 101.18 | 4.9% |
| 3,072 × 6,144 | One wave | 91.16 | 97.53 | 7.0% |
| 6,144 × 3,072 | Default | 96.59 | 105.67 | 9.4% |
| 6,144 × 3,072 | One wave | 94.83 | 102.16 | 7.7% |

With graphs disabled, ROCProfiler one-wave kernel medians increased from
85.48 to 96.60 and 88.96 to 93.01 microseconds. Both builds used 56 vector
registers and zero scratch at these shapes. The increased dispatch time
keeps this unpacking variant out of the runtime. The one-wave baseline
remains a candidate for the full-model Q3_K comparison.

The baseline and signed-byte HIP libraries had SHA-256 prefixes `d297627e`
and `da5f3933`. The experimental diff was `048d4fb9` and the harness binary
was `fc1f6b25`.

A second variant replaced high-bit expansion with a packed add and XOR.
The addition fits in each byte and the XOR produces the same signed value.
Native parity and the CPU dot-product oracle passed again, with zero
paging and OOM kills. The baseline and variant dispatch medians were
97.12/97.09 and 94.11/95.53 microseconds at 3,072 × 6,144 for the default
and one-wave layouts. At 6,144 × 3,072 they were 99.40/101.73 and
96.15/97.19 microseconds. The one-wave baseline cut dispatch time by 3.1%
and 3.3%. These measurements favor testing the existing
one-wave layout in the full model. The packed add/XOR variant stays out of
the runtime.

```sh
c++ -O2 -std=c++17 -I"$LLAMA_SRC/ggml/include" gfx1151-routed-matvec.cpp \
  -L"$GGML_LIB" -lggml -lggml-base -o "$SCRATCH/routed-matvec"
LD_LIBRARY_PATH="$GGML_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  GGML_HIP_HALO_MMVQ_ROW_WAVES=1 "$SCRATCH/routed-matvec" "$GGML_LIB"
```

## One-node screen at the November 30 fork tip

The native study used `65bf2b3af` plus the indexed MMQ destination-ID change
in `01a5e3a1c`. The Radeon 8060S reported gfx1151, Wave32, and 112 GiB
GPU-visible memory. Its 40 RDNA 3.5 CUs share LPDDR5X with the CPU. The
streaming kernel reached 242.19 GB/s, or 94.6% of the 256 GB/s nominal
LPDDR5X-8000 link rate. The register-resident WMMA test peaked at 52.82
TFLOP/s FP16, 47.90 TFLOP/s BF16, and 50.41 TOP/s UINT8. These are
microbenchmarks with two operations counted per multiply-add.
[AMD hardware specifications](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html),
[RDNA 3.5 WMMA intrinsics](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html)

| Model | pp512 tok/s | pp2048 tok/s | Decode tok/s | Decode at 30,720 tokens |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 31B IT Q4_K_M | 296.33 | 282.67 | 11.21 | — |
| Qwen3.8 27B Unsloth UD-Q4_K_M control | 364.13 | 365.04 | 13.06 | — |
| Qwen3.8 27B calibrated Q5_K_M | 328.87 | 327.96 | 11.29 | 10.05 |
| Inkling 2 Mini Unsown mixed quant | 653.39 | 629.00 | 30.96 | 26.88 |
| Inkling 2 Mini with direct indexed IDs | 648.82 | 627.82 | 30.99 | — |

Rows use full HIP layer offload, Q8_0 KV, a 256-token microbatch, and
three short or two deep repeats. The Qwen Q5_K_M rebuild produced
19,635,966,336 bytes and matched the SHA-256 of the earlier
[diagnostic quality screen](../docs/strix-quant-frontier.md#qwen-physical-screen).
The sealed quality and interactive serving gates still need separate runs.

The indexed MMQ path replaces a shared-memory setup pass and barrier with
the existing expert-specific destination-ID load. The kernel builds on the
RDNA 3.5 MMQ tiles already in upstream llama.cpp. Both arms passed all 108
selected indexed ROCm operator cases. The short Inkling screen found no
promotion-sized gain. ROCProfiler crashed for both arms in this environment,
including the kernel-only run with HIP graphs disabled.
[Upstream RDNA 3.5 MMQ tile tuning](https://github.com/ggml-org/llama.cpp/pull/28195)

### 32K serving screen

The native server ran a single 32,768-token slot with Q8_0 KV, microbatch
256, prompt caching disabled, and 64 generated tokens per request. There
was one request per depth. The paired runs explicitly required a local
and remote GPU. TCP worker Ethernet RX increased by 39.85 GB for Flash
Next and 166.40 GB for MiniMax across loading and inference. The worker
held 33.5 GiB of GTT while Flash Next was loaded.

| Model | Placement | Prompt tokens | Prefill tok/s | Decode tok/s | First visible token, s |
| --- | --- | ---: | ---: | ---: | ---: |
| Flash Next IQ4_NL control | One node | 512 | 510.32 | 25.46 | 1.005 |
| Flash Next IQ4_NL control | One node | 30,720 | 450.57 | 21.97 | 68.19 |
| Flash Next IQ4_NL control | Two nodes, TCP | 512 | 431.42 | 20.76 | 1.189 |
| Flash Next IQ4_NL control | Two nodes, TCP | 30,720 | 771.60 | 18.09 | 39.82 |
| Flash Next IQ4_NL control | Two nodes, bonded USB4 | 512 | 405.88 | 21.12 | 1.263 |
| Flash Next IQ4_NL control | Two nodes, bonded USB4 | 30,720 | 699.96 | 18.30 | 43.89 |
| MiniMax M3.1 Flash Maya-XS IQ1_S control | Two nodes, TCP | 512 | 221.93 | 12.42 | 2.309 |
| MiniMax M3.1 Flash Maya-XS IQ1_S control | Two nodes, TCP | 30,720 | 95.03 | 8.87 | 323.28 |

Flash Next recorded five host swap-ins during one-node timing. The TCP
head recorded two swap-ins for Flash Next and 28 for MiniMax during timing.
Those runs fail the required zero-paging gate. The measurements are single
samples and do not establish latency percentiles. MiniMax prefill slowed
as context filled, reaching an average of 95.03 tok/s at 30,720 tokens.
Flash Next over bonded USB4 sent 38.11 GB to the worker, split across both
cables, with zero head paging during timing. Worker counters cover loading
and inference together and recorded four swap-ins across the run.
MiniMax reached both USB4 links, but the head hit the 90 °C CPU thermal
guard during loading. The cold retry with six head CPU threads reached
the same guard. The USB4 screen yielded no MiniMax timing sample.

### Offline appliance smoke

The candidate appliance selected the one-node manifest from its offline
catalog directory. An unauthenticated request returned HTTP 401.
Authenticated chat streams reached visible output and finished on all
three generation profiles. The short requests decoded at 11.15 tok/s
for Gemma, 11.46 for Qwen Q5_K_M, and 27.17 for Inkling. Qwen and Inkling
each required two activation retries. This verifies model switching and
authenticated serving on the appliance's pinned backend.

A second OCI build used fork tip `b425fb9ac` with the HIP synchronization
fix. It also returned HTTP 401 without a key and finished authenticated
streams on all three profiles. The output cap for this smoke was 128
tokens.

### 1M allocation probes

Inkling allocated 1,048,576 context tokens and Qwen3.8 27B Q5_K_M allocated
1,000,000 with YaRN. Each generated eight tokens from a short prompt.
Inkling recorded about 1.64 GiB of host swap-outs on allocation and generation.
Qwen recorded zero swap or OOM deltas in the same probe. In the subsequent
131,072-context retrieval test, Qwen reached 83,968 of 122,880 prompt tokens
before the 90 °C guard stopped it. The host recorded 26 swap-ins and no
swap-outs or OOM kills. The run produced no retrieval answer.

The 2026-11-29 native screen used a Ryzen AI Max+ 395 with Radeon 8060S
(`gfx1151`), 112 GiB of GPU-visible memory, Linux x86_64, and ROCm
`10.1.0-3`. The fork tip was `2c5ee61b5fb898c1d7e62db13d57d5ad405aa851`
over upstream `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`. Each comparison
used one warmup and seven interleaved pairs with matched GGUF hashes.

## Native Qwen3.8 27B

The stock `UD-Q4_K_M` GGUF ran with 66 of 66 layers on ROCm, Flash
Attention, Q8_0 KV, and non-mmap loading. The screen used zero prefix
depth. All completed pairs kept swap and OOM counters unchanged.
Percentages are medians of within-pair changes.

| Candidate | Metric | Change | Paired 95% CI |
| --- | --- | ---: | ---: |
| HIP graphs off | Decode 128 | -1.8% | -9.6% to +8.0% |
| HIP graphs off | Prefill 512 | -1.6% | -5.4% to +0.1% |
| HIP graphs off | Prefill 2,048 | -0.4% | -4.1% to +16.1% |
| Gated DeltaNet cutoff at 512, matched microbatch 512 | Prefill 512 | -0.3% | -6.9% to +4.8% |
| Gated DeltaNet cutoff at 512, matched microbatch 512 | Prefill 2,048 | -0.1% | -13.9% to +0.3% |
| Small-batch WMMA starts at 2 columns | Prefill 4 | -15.7% | -35.9% to -0.6% |
| Small-batch WMMA starts at 2 columns | Prefill 16 | -13.0% | -35.6% to -2.5% |
| MMVQ 2 waves, 2 rows | Decode 128 | -0.6% | -1.2% to +1.4% |
| MMVQ 2 waves, 2 rows | Prefill 512 | +0.3% | +0.1% to +4.9% |

All four MMVQ builds passed 238 selected Q4_K matrix and indexed-matrix
backend cases on ROCm, including odd row counts. The Q4_K
`MUL_MAT` microbenchmark at `m=k=4096` measured the following latency
in microseconds per run.

| Waves x rows | 1 column | 2 columns | 4 columns |
| --- | ---: | ---: | ---: |
| Upstream | 23.56 | 32.19 | 35.03 |
| 2x1 | 24.24 | 38.40 | 54.13 |
| 2x2 | 24.05 | 41.42 | 35.66 |
| 4x1 | 46.52 | 58.48 | 64.66 |
| 4x2 | 44.24 | 71.50 | 62.47 |

Each kernel tuning remained below the promotion gate.

### Previous appliance pin

A matched native comparison from `171527522610996f5f0acf12334e185156ca8f44`
to the fork tip used the upstream tuning defaults on both arms.
The paired change was +1.6% for 32-token decode (95% CI -7.5% to +2.7%)
and -0.4% for 512-token prefill (95% CI -15.2% to -0.2%). The completed
comparison followed two discarded warmups with swap activity. All
samples in the completed comparison had zero swap and OOM deltas.

## Microbatch

Raising the Qwen microbatch from 256 to 2,048 improved 2,048-token prefill
from 311.0 to 331.4 median tokens/s. The paired gain was +7.0% (95% CI
+5.9% to +10.0%). Decode changed by +1.1% (95% CI -8.5% to +8.9%).

Each candidate exceeded the prefill-logit KLD limits on a matched
4,096-token corpus. The 2,048 microbatch matched greedy tokens on all
three serving prompts.

| Microbatch | Mean KLD | p99 KLD |
| ---: | ---: | ---: |
| 256 self-check | 0.000000 | 0.000005 |
| 512 | 0.014241 | 0.224814 |
| 1,024 | 0.012740 | 0.126762 |
| 2,048 | 0.012332 | 0.144545 |

Disabling HIP graphs at microbatch 2,048 produced the same KLD result at
the reported precision.

## Embeddings and profiling

For the catalog Qwen3 Embedding 0.6B Q8_0 model, disabling graphs changed
4,096-token embedding throughput by +0.7% (paired 95% CI +0.1% to
+2.1%). The default builds passed 852 selected Q4_K and Q8_0 ROCm backend
cases.

In a 32-token stock Qwen decode trace, MMVQ accounted for 90.3% of summed
GPU kernel duration. Host-to-device and device-to-host copy events totaled
1.1 ms in the 4.31 s dispatch window. The HIP API trace contained
`hipMemcpyAsync` and zero `hipMemcpyWithStream` calls in that window.
This run covered ordinary decode. MTP rollback requires a separate trace.

## Native MTP serving

Authenticated `/completion` requests used the same embedded draft head and
three frozen prompts. Each request generated 64 greedy tokens at 4,096
context with one slot. These figures are per-prompt observations.

| Draft max | Prose tok/s | Code tok/s | Context tok/s | Exact greedy parity |
| ---: | ---: | ---: | ---: | ---: |
| Off | 9.67 | 9.88 | 9.67 | Reference |
| 1 | 14.95 | 15.46 | 14.56 | 2/3 |
| 3 | 19.77 | 22.72 | 18.57 | 2/3 |
| 4 | 18.58 | 24.87 | 23.48 | 2/3 |

Each draft length diverged on the context prompt. MTP remains unqualified
for the default serving profile.

Following stew675's parity guidance, both the plain and four-token draft
arms were rerun with small-batch WMMA disabled. The draft arm reached
26.0 tok/s on code versus 10.9 tok/s for plain decode. The context result
still diverged at generated token 28. [RDNA Boosts greedy parity guide](https://github.com/stew675/llama-cpp-rdna-boosts/blob/ae1a89d3cd8d96ec9bcdab708d344117d826fa5e/GREEDY-PURITY.md)

## Build checks

All four fork commits replayed from `git format-patch` on a clean
upstream checkout. The resulting Git tree matched the published patch
branch exactly.

The candidate Linux amd64 runtime and tools images built with the pinned
USB4 C ABI. Dynamic linkage, the restricted packaged server and RPC
worker startup checks, converter help, and the tools CLI passed. The
converter source payload fell from 237.3 MB for the source checkout to
80.9 MB in the tools image at the same revision. The packaged ROCm
backend completed all five authenticated streaming requests across
concurrency 1 and 4, rejected unauthenticated requests, and returned a
normalized 1,024-dimensional embedding. Source checks included Python
tests, Rust tests, Clippy, Rust formatting, ShellCheck, and the emulated
USB4 transport smoke.

## Qualification status

Gemma 4 31B benchmarking was blocked by repeated timeouts in the pinned
weight transfer. The incomplete temporary download was removed before
the previous-pin comparison. The second Strix GPU was occupied, leaving
physical TCP and USB4 qualification and the pooled Flash Next and MiniMax
measurements open. The local screens used zero prefix depth. Deep-context
and two-node release qualification remain pending.

## Thin HIP candidate on current upstream

The candidate `d3431272f1684fd1569b039eac7fe831bdb2fcad` is three commits
over `918fe468dbaae80bcdaf975c1b368023f2578ead`. Replaying the exported
series with `git am` produced tree `ac48ab2489074322060ac286f9202074b8496122`.
The appliance's RPC patch passed `git apply --check` against the replay.
The slim build is the first patch. The other two carry the opt-in Q4_K
dispatch and K-split, Q8_0 attention, and KV stride experiments.

The Linux x86_64 ROCm `10.1.0-3` validation build linked the HIP backend,
server, bench, perplexity, and backend test binary on Strix Halo. Dynamic
linkage passed `ldd -r`. Device enumeration showed ROCm0, gfx1151, Wave32,
and 114,688 MiB of device-visible memory. With the study option left at
its default, the generated HIP build excluded the MMVQ study variants.

The Linux CPU build passed the generated-model context tests and all four
padded F16/BF16 attention cases. The appliance Python suite ran 189 tests
with 16 skips and zero failures.

Two idle-window checks on the available Strix host ended while its GPU
was busy. The other Strix host was also occupied. These runs establish
native build and device discovery. GPU operator checks, paired model
throughput, logit and greedy parity, and physical transport qualification
remain open. No Gorgon Halo host was available for the >128 GiB case.
The appliance backend pin remains on its previous qualified revision.

## Physical roofline and decode tuning

The 2026-11-29 run used two Ryzen AI Max+ 395 hosts and the same stock
Qwen3.8-27B UD-Q4_K_M weights. Existing GPU workloads were interrupted
before measuring. The base was the thin HIP candidate `d3431272f`.
The streaming test used 512 MiB and 1 GiB device buffers and took the
median of seven groups of eight GPU-event-timed reads per launch shape.
The [streaming benchmark source](gfx1151-roofline.hip) rebuilds with
`/opt/rocm/llvm/bin/clang++ -O3 --offload-arch=gfx1151 --rocm-path=/opt/rocm -x hip`.

| Measurement | Result |
| --- | ---: |
| Streaming read ceiling, first Strix Halo | 242.80 GB/s |
| Streaming read ceiling, second Strix Halo | 243.26 GB/s |
| 47.25 MiB Q4_K matvec, stock, one column | 222.22 µs, 222.96 GB/s effective |
| 47.25 MiB Q4_K matvec, two-wave K-split, one column | 218.23 µs, 227.03 GB/s effective |
| 58.44 MiB Q5_K matvec, two-wave K-split, one column | 267.17 µs, 229.35 GB/s effective |
| 45.16 MiB IQ4_XS matvec, two-wave K-split, one column | 209.28 µs, 226.25 GB/s effective |
| Qwen 27B stock single-stream decode, second host | 13.10 tokens/s |
| Qwen 27B Q4_K two-wave K-split, second host | 13.13 tokens/s, paired +0.13% |
| Qwen 27B Q4_K two output rows per wave, first host | 13.14 tokens/s, paired −0.26% |
| Qwen 27B Q5_K two-wave K-split, first host | 13.22 tokens/s versus 13.18, three-repeat screen |
| Qwen 27B packed independent row waves, first host | 13.20 tokens/s versus 13.17, three-repeat screen |

The large Q4_K, Q5_K, and IQ4_XS matvecs reached 93–94.5% of measured
streaming bandwidth. The full
model streamed an estimated 15.39 GB of active tensor payload per token
after excluding the input embedding table and the dormant MTP layer.
The resulting weights-only ceiling is about 15.8 tokens/s. The fastest
screen reached about 84% of that estimate. This excludes KV traffic,
activations, and fixed per-token runtime costs.

The 32-token HIP trace attributed 2.22 seconds, 94.5% of summed GPU
kernel time, to MMVQ. The decode window contained 0.54 ms of memory-copy
events and zero `hipMemcpyWithStream` calls. Q5_K and IQ4_XS were among
the largest fused projection costs. The narrow K-split and row grouping
trials improved a few projection shapes while their model-level changes
remained below the default-promotion gate.

ROCm `MUL_MAT` checks passed for stock, both Q4_K K-split widths, and
the wider dense dispatch. `MUL_MAT_ID` passed 94 cases, padded attention
passed four, deep Q8_0 attention passed five, and `GATED_DELTA_NET` passed
65. Both independent-row-wave layouts passed their selected matmul cases.

At an 8,192-token prefix, routing Q8_0 decode attention through the tile
kernel changed generation from 5.19 to 5.10 tokens/s. The paired change
was −2.19%, with a 95% interval of −7.97% to +0.53%. The warmup decode
sample was 11.56 tokens/s on the baseline. That spread makes the paired
speed result unsuitable as an estimate of steady-state deep decode.

An isolated 8,192-token-prefix profile ran at 12.37 tokens/s. MMVQ still
accounted for 92.7% of GPU kernel time and vector attention for 2.85%.
The profiled decode window contained 0.63 ms of copy events. The GPU
sensor reached 100 °C during the sustained profiling run. These results
support repeating the deep-context benchmark under controlled thermal
conditions before selecting an attention default.

### Single-stream MTP

The four-token embedded draft ran against the same binary and GGUF at
4,096 context with one slot. One warmup and seven interleaved pairs per
prompt used temperature zero with prompt caching disabled. Greedy token
arrays matched on all 21 measured pairs.

| Prompt | Plain tokens/s | MTP tokens/s | Paired change and 95% interval | Median request time |
| --- | ---: | ---: | ---: | ---: |
| Prose | 13.11 | 24.73 | +88.7% [+88.4%, +119.5%] | 5.14 s → 2.91 s |
| Code | 13.12 | 30.68 | +149.2% [+134.6%, +168.8%] | 5.13 s → 2.40 s |
| Context | 13.06 | 32.42 | +148.4% [+148.3%, +215.9%] | 4.68 s → 3.90 s |

Speculation amortizes target weight reads across accepted tokens. It can
exceed the plain-decode weights-only ceiling while using the same LPDDR5X
interface. In the profiled context prompt and generation window, copy events
accounted for 11.38 ms across 4.44 seconds, with zero `hipMemcpyWithStream`
calls. [Opt-in serving command](../docs/gfx1151.md#qwen38-27b-single-stream-mtp)

## Three-model screen at 80 W and 90 °C

Two Ryzen AI Max+ 395 hosts ran ROCm `10.1.0-3` with HIP candidate
`d3431272f1684fd1569b039eac7fe831bdb2fcad`. The firmware acknowledged
80 W for STAPM and both package power limits, and 90 °C for Tctl. The
firmware power table was unavailable for readback. Package energy
sampled at 0.5-second intervals reached 80.37 W on the Gemma host and
80.29 W on the other host. Each thermal guard waited for the CPU and
GPU sensors to reach 65 °C or less and interrupted its benchmark when
either sensor reached 90 °C. [RyzenAdj v0.19.0](https://github.com/FlyGoat/RyzenAdj/releases/tag/v0.19.0)

All model layers ran on one GPU. The tests used `-ngl 999 -lm none -fa on
-ctk q8_0 -ctv q8_0 -b 2048`, zero starting prefix depth, and three
repeats per cell unless specified. Flash Next used `-lzm on` for its
token table. The rates are mean tokens/s. `pp` measures prompt processing
and `tg` measures single-stream generation.

| Model | GPU layers | Microbatch | pp512 | pp2048 | tg64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next IQ4_NL | 49/49 | 256 | 481.79 | 589.71 | 26.25 |
| Qwen3.8-Flash-Next IQ4_NL | 49/49 | 512 | 625.84 | 653.08 | 26.26 |
| MiniMax M3.1 Flash Maya-XS-IQ1_S | 61/61 | 256 | 159.12 | 170.52 | 14.93 |
| MiniMax M3.1 Flash Maya-XS-IQ1_S | 61/61 | 512 | 220.99 | 211.08 | 14.00 |
| Gemma 4 31B IT Q4_K_M | 61/61 | 256 | 292.51 | 284.10 | 11.23 |
| Gemma 4 31B IT Q4_K_M | 61/61 | 512 | 305.40 | 296.27 | 11.21 |

Flash Next gained 10.7% at pp2048 with similar variability in both arms.
Its 29.9% pp512 increase came from a cold screen where the 256 arm had
a standard deviation of 148.52 tokens/s. The Flash Next and Gemma
initial sweeps peaked at 84 °C and 83 °C on the GPU sensor. MiniMax
reached 90 °C after its 512-token prefill cell. The remaining pp2048
and tg64 cells used two repeats in separate cooled runs. They peaked at
84 °C and 81 °C, respectively.

At pp8192, Flash Next averaged 542.69 tokens/s at microbatch 256,
615.34 at 512, and 588.25 at 1024. Each cell used two repeats and a
separate cooled start. The gain at 512 was 13.4%. The fastest cell
peaked at 86 °C. This test processes 8,192 prompt tokens from zero
prefix depth.

### Numerical checks

Each row compares a frozen single-chunk logit replay with a microbatch
256 reference using the same cache and attention setting. The study
limits are mean KLD at most `1e-5` and p99 KLD at most `1e-4`.

| Model | Context | KV | Flash Attention | Replay microbatch | Mean KLD | p99 KLD | Top-1 agreement |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Flash Next | 1024 | Q8_0 | On | 512 | 0.000000 | 0.000008 | 100.000% |
| Flash Next | 4096 | Q8_0 | On | 512 | 0.000000 | 0.000029 | 100.000% |
| MiniMax | 1024 | Q8_0 | On | 256 | 0.000001 | 0.000037 | 100.000% |
| MiniMax | 1024 | Q8_0 | On | 512 | 3.264506 | 14.968967 | 37.965% |
| Gemma 4 | 2048 | Q8_0 | On | 256 | 0.000000 | 0.000023 | 100.000% |
| Gemma 4 | 2048 | Q8_0 | On | 512 | 0.758174 | 11.033297 | 86.315% |
| Gemma 4 | 2048 | Q8_0 | On | 1024 | 0.759744 | 10.909025 | 86.706% |
| Gemma 4 | 2048 | F16 | On | 512 | 0.838648 | 13.389649 | 85.728% |
| Gemma 4 | 2048 | F16 | Off | 512 | 0.907983 | 12.629513 | 86.022% |

In Flash Next single-slot serving at context 8192, the two short greedy
prompts matched at 256 and 512. The 2,885-token prompt took 5.83 s at 256
and 4.93 s at 512. Its generated token IDs changed when repeated at
either setting with prompt caching disabled, so the longer serving
comparison failed exact parity despite passing the logit gate. A follow-up
at context 2048 matched one of four requests across settings, and the
1,417-token request failed repeat parity at both settings. The appliance
retains microbatch 256 for Flash Next as well.

MiniMax and Gemma retain microbatch 256. Gemma's drift persisted with
F16 KV and with Flash Attention disabled. A separate Gemma pp2048 sweep
reached 301.28 tokens/s at microbatch 1024 and 301.83 at 2048. The tested
512 and 1024 speedups failed the logit gate. In greedy serving on the
same GGUF, 256 and 512 returned identical token IDs on two short prompts.
Both requests with a 2,828-token prompt diverged at generated token 4.
Using `--swa-full` at microbatch 512 with Q8_0 KV also failed the gate
against the original 256 reference.

### Decode trace

These 32-token HIP traces cover the window from the first quantized
matrix-vector kernel to the end of the last one. Shares use summed
GPU kernel time. The traced rates include profiler overhead.

| Model | Quantized matvec time | Share | Copy events | `hipMemcpyWithStream` calls |
| --- | ---: | ---: | ---: | ---: |
| Flash Next | 857 ms | 80.7% | 0.45 ms | 0 |
| MiniMax | 1,825 ms | 87.8% | 0.55 ms | 0 |
| Gemma 4 | 2,646 ms | 94.8% | 0.79 ms | 0 |

Within quantized matvec time, Q8_0 accounted for 71% on Flash Next,
Q5_K for 61% on MiniMax, and Q4_K for 82% on Gemma. These are the
kernel types seen in the trace, including mixed-precision tensors.

On Gemma, the two-way Q4_K K-split trial at microbatch 256 changed
median tg64 from 11.06 to 11.16 tokens/s over four alternating pairs.
The median paired gain was 0.89%. Exact greedy tokens matched in three
of four requests, with a mismatch on the code prompt. The trial failed
the default-promotion gate.

### Weights-only roofline

At the same power settings, the [streaming read benchmark](gfx1151-roofline.hip)
reached 242.54 GB/s on the Gemma host and 243.14 GB/s on the other host.
The payload estimate uses GGUF tensor offsets. It keeps Gemma's tied
output projection, excludes row-lookup tables, and counts 10 of 512
routed experts for Flash Next and 4 of 128 for MiniMax. The estimate
assumes a full read of each active weight tensor per token. It excludes
KV, activation, and dispatch costs, and does not measure actual DRAM
transactions.

| Model | Estimated active weights per token | Estimated weights-only ceiling | Baseline tg64 as share |
| --- | ---: | ---: | ---: |
| Flash Next | 5.94 GB | 40.9 tokens/s | 64% |
| MiniMax | 11.19 GB | 21.7 tokens/s | 69% |
| Gemma 4 | 18.31 GB | 13.2 tokens/s | 85% |

## Single-wave and grouped-wave matvec

The matched comparison uses clean upstream `918fe468d`, the base of
the Unsown HIP series. Candidate `c8a9dfe8b` adds single-token Q8_0, Q4_K,
Q5_K, Q6_K, IQ1_S, IQ4_NL, and IQ4_XS layouts for gfx1151. Each wave
computes an independent row using the original reduction order. The
one-wave layout skips the workgroup barrier. The two- and four-wave
layouts group complete sets of rows for dense and indexed matvec. The
study flag selects the layout, with the existing path as the control.

Both hosts retained 80 W STAPM and fast and slow power limits and a
90 °C Tctl target. The highest GPU sensor reading was 84 °C. The
instrumented windows peaked at 80.31 W in 0.5-second package samples.
Decode used 64 generated tokens from zero starting
prefix depth, Q8_0 KV, Flash Attention, microbatch 256, and full layer
offload. Flash Next used lazy token table loading in all arms. Each
screen cell used three repeats. Reported screen rates use the median
because cold first repeats were slower in several cells.

| Model | Stock HIP | Unsown control | One wave | Two waves | Four waves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 Flash Next IQ4_NL | 26.247 | 26.258 | 26.346 | 26.295 | 26.336 |
| MiniMax M3.1 Flash Maya-XS-IQ1_S | 15.010 | 14.992 | 15.051 | 15.132 | 15.084 |
| Gemma 4 31B IT Q4_K_M | 11.230 | 11.234 | 11.277 | 11.263 | 11.233 |
| Inkling 2 Mini UD-Q4_K_M | 31.270 | 31.181 | 31.448 | 31.334 | 31.249 |

Rates are decode tokens/s. The Unsown control uses the same study build
with the layout switch off to isolate the kernel change. On Gemma and
Inkling, the standalone `d3431272f` Unsown build measured 11.239 and
31.294 tokens/s, respectively. The matched `MUL_MAT` and `MUL_MAT_ID`
operator checks passed 93 cases for each wave layout.

The independent retest alternated the control and selected layout over
two loads each, with two timed `tg64` repetitions per load. It uses the
median of the second repetition across loads. Greedy checks used the
same single-slot 4,096-token context, disabled prompt caching, and
compared all 32 generated token IDs for four requests, including a
repeated context prompt.

| Model | Selected layout | Warm control | Warm candidate | Change | Exact greedy vs stock and control |
| --- | --- | ---: | ---: | ---: | ---: |
| Flash Next | One wave | 26.165 | 26.341 | +0.67% | 4/4 on each |
| MiniMax | Two waves | 15.020 | 15.112 | +0.61% | 4/4 on each |
| Gemma 4 | One wave | 11.230 | 11.276 | +0.40% | 4/4 on each |
| Inkling 2 Mini | Four waves, with NVFP4 | 31.312 | 31.626 | +1.00% | 4/4 on each |

The Inkling trace attributed 65% of GPU kernel time to quantized matvec,
of which 44% was NVFP4. Candidate `4e4e4519a` routes NVFP4 through the
independent wave layouts. Four waves measured 31.626 tokens/s in the
warm retest, versus 31.312 with the switch off, for a 1.0% gain. All four
greedy requests matched stock and the Unsown control. The NVFP4 operator
checks passed 34 cases at each of the one- and four-wave settings.
Summed NVFP4 kernel time in a 16-token trace fell from 121.37 ms on the
original control to 118.20 ms with the four-wave candidate.

The six-patch series applies to `918fe468d` and reproduces candidate
tree `546a91794aa8ef1fe45d250dd53ab6d67035a650`. Stock and the initial
candidate passed dynamic linkage checks on Linux ROCm.

The activation-sharing experiment (`62f9c179a`) uses two rows per wave.
It passed 93 operator cases and had the following screening medians.
The gains from the independent layouts were larger on all four models.

| Model | Row-pair control | Row pair | Change |
| --- | ---: | ---: | ---: |
| Flash Next | 26.233 | 26.120 | −0.43% |
| MiniMax | 15.013 | 14.585 | −2.85% |
| Gemma 4 | 11.237 | 10.934 | −2.70% |
| Inkling 2 Mini | 31.300 | 31.314 | +0.04% |

The study builds with `-DGGML_HIP_HALO_MMVQ_STUDY=ON`. Use
`GGML_HIP_HALO_MMVQ_ROW_WAVES=1`, `2`, or `4` for the independent layouts
and `GGML_HIP_HALO_MMVQ_ROW_PAIR=1` for the activation-sharing row pair.
The benchmark control leaves both switches off.

The weights-only roofline estimates for Flash Next, MiniMax and Gemma
use the preceding capped streaming measurement. Inkling 2 Mini's
estimate includes 8 of 128 experts and three executions of layers 6
through 17 per token. Its estimated active weights are 3.95 GB and its
weights-only ceiling is 61.4 tokens/s on the 242.54 GB/s host.
The selected layouts reached about 64% of the weights-only ceiling on
Flash Next, 70% on MiniMax, 85% on Gemma, and 51% on Inkling. The layouts
remain opt-in studies under the repository's promotion gate.

The appliance Python check passed on Linux with 189 tests and 11 skips.
A Windows publication-test failure reproduced on the preceding commit.
The Windows CMake suite passed 71 of 73 tests. The two converter checks
could not launch the configured Python executable.

## RDNA 3.5 execution and serving study

The 64-row MMQ tiles from the Strix Halo prefill work are already in
the upstream base used here. AMD's UMA guidance favors dynamic GTT
and a small firmware reservation. Increasing the carve-out would use
the same LPDDR5X. Model weights and KV fit the existing GTT budgets in
the shallow HIP tests. [Upstream MMQ change](https://github.com/ggml-org/llama.cpp/pull/28195) · [AMD Strix Halo guide](https://rocm.docs.amd.com/en/docs-7.2.0/how-to/system-optimization/strixhalo.html)

RDNA Boosts measured dispatch gaps after fusing quantized projections.
Hipfire uses shape-specific wave32 WMMA and custom quantization. Those
results motivate testing the dispatch path on the existing GGUFs before
changing their weight format. Nathan Wilson's RADV attention work motivates
a separate Vulkan arm at the same upstream revision. [RDNA Boosts profiling](https://github.com/stew675/llama-cpp-rdna-boosts/blob/main/benchmarks/v2-results.md) · [Hipfire kernel notes](https://hipfire.dev/learn/rdna-wmma/) · [Strix Halo Vulkan experiments](https://github.com/Nathanw1014/strix-halo-llamacpp/blob/master/EXPLORING.md)

Clean upstream is `918fe468d`. The Unsown arms used the preceding
selected matvec settings and the same 80 W and 90 °C envelope. Every HIP
arm used full GPU allocation, Flash Attention, Q8_0 KV, and microbatch
256. The shallow `tg96` screen reports the median of the last two of
three repetitions. The server checks used 48 greedy tokens, one slot,
4,096 context, no prompt cache reuse, and shared prose, code, context,
and repetitive NDJSON fixtures. The hottest GPU reading was 85 °C and
there were zero thermal aborts. Instrumented package samples peaked at
80.66 W. The firmware acknowledged the same limits after the runs.

### HIP graph scheduling

Stock and control both use the default chunk size of 512 ggml nodes.
Set `GGML_CUDA_GRAPH_CHUNK_SIZE=0` to capture each graph as one unit, or
`128` to split it into smaller chunks. `GGML_CUDA_DISABLE_GRAPHS=1`
tests direct dispatch. These are per-process settings in the stock source.

| Model | Stock | Unsown control | One capture | 128-node capture | Direct dispatch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 31.48 | 31.75 | 29.51 | 31.44 | 31.83 |
| Gemma 4 31B | 11.23 | 11.27 | 11.27 | 11.25 | |
| Flash Next | 25.94 | 25.18 | 25.49 | 26.12 | 26.46 |
| MiniMax M3.1 Flash | 15.01 | 15.11 | 15.12 | 15.03 | |

Rates are `tg96` tokens/s. Gemma's separate Q/K/V stream scheduling
trial with `GGML_CUDA_GRAPH_OPT=1` reached 11.20 tokens/s.
At an 8,192-token prefix, Flash Next reached 25.29 tokens/s with direct
dispatch and 25.21 with the default chunk size, a 0.3% difference in the
second `tg96` repetition. A counterbalanced shallow retest with two
loads per setting gave 26.39 tokens/s for the default and 26.48 for
direct dispatch, also about 0.3%. Direct dispatch matched all four
serving fixtures against both the graph control and stock HIP.

In the Inkling decode trace, the same 119,703 GPU kernels ran in the
measured window for the default graph chunks, single capture, and
direct dispatch. The corresponding HIP graph launch counts were 660,
30, and zero. Reducing host graph calls left GPU kernel work near the
same level. The unprofiled single-capture screen was still 7.1% slower.

The 16, 4, 1, 16 CPU-thread sweep used one load per model and compared
the second `tg64` repetition for each setting. The spread stayed below
0.5% for all four models at this single-stream GPU workload.

### Stock Vulkan RADV

The isolated Mesa 25.2.8 runtime enumerated Radeon 8060S as Vulkan0 with
about 112 GiB of accessible memory and KHR cooperative matrices.
The stock Vulkan build of `918fe468d` offloaded every model layer. With
the same Q8_0 KV and decode shape, Vulkan measured 15.34 tokens/s on
Inkling and 11.15 on Gemma. The paired stock HIP screens reached 31.48
and 11.23 tokens/s, respectively.

Reusing the exact Vulkan binaries with Mesa 26.2.7 gave 14.84 tokens/s
on Inkling and 11.19 on Gemma. Both RADV runs reported KHR cooperative
matrices and no accelerated integer dot path in llama.cpp's device log.
With Mesa 26.2.7, raising `GGML_VK_MAX_NODES_PER_SUBMIT` from 100 to 512
and 1024 gave Inkling 15.80, 16.05, and 17.30 tokens/s in the second
`tg64` repetition. The same settings gave Gemma 11.21, 11.15, and 11.13
tokens/s. Both models' HIP rates were higher in the matched screens.

### Speculation and sampler placement

The `ngram-simple` trial used a 6-token match and 12 draft tokens. The
72-token repeat used four NDJSON requests with caches disabled. The
table reports decode rate medians across those requests. Both models
matched all generated tokens and produced zero drafts on the additional
prose request.

| Model | Plain NDJSON decode | N-gram decode | Change | Accepted per request |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 31B | 11.14 | 24.80 | +123% | 42/51 |
| Inkling 2 Mini | 31.15 | 41.69 | +34% | 47/68 |

Rates are in tokens/s. The speedups above are for repetitive output on
the same GGUF and apply to the [opt-in server profile](../docs/gfx1151.md#repetitive-structured-output-on-strix-halo).
Median server time spent on prefill plus decode fell from 6.95 s to
3.43 s on Gemma and from 2.70 s to 2.13 s on Inkling.
On the 48-token Flash Next screen, n-gram speculation moved the code
request from 26.31 to 32.82 tokens/s with exact tokens. The NDJSON output
diverged with the 12-token draft, so that Flash Next setting failed the
four-request greedy gate. At a six-token match, the four-token draft
setting matched eight requests and emitted zero drafts. The matcher
requires a draft at least as long as the match. [Matcher implementation](https://github.com/ggml-org/llama.cpp/blob/918fe468dbaae80bcdaf975c1b368023f2578ead/common/ngram-map.cpp)
Six-token drafts matched both NDJSON requests at 28.84 and 29.10
tokens/s versus 26.30 for the graph-matched control. The code output
diverged at generated token 22 in both repeats, leaving six exact
matches out of eight requests. The result supports the structured
fixture and falls short of mixed-request parity.

MiniMax reached 18.07 versus 14.95 tokens/s on the 48-token NDJSON
screen, with 15 of 16 draft tokens accepted. Its code, context, and
NDJSON outputs diverged. Backend sampling preserved all 16 greedy
outputs across the four models. Against matched graph settings its
decode change varied by request, with most changes under 2%.

## Flash Next and MiniMax HIP follow-up

The matched GPU runs used a Ryzen AI Max+ 395 with ROCm 10.1 and the
same split GGUF files under clean upstream `918fe468d` and Unsown study
`c8a9dfe8b`. All 49 Flash Next layers and 61 MiniMax layers ran on
gfx1151. Both hosts were set to 80 W for STAPM and the fast and slow
power limits, and 90 °C for Tctl. Flash Next used lazy token table
loading. Both builds used Q8_0 KV, Flash Attention, and microbatch 256.
The rates are means from two repeats per cell at zero starting depth.

| Model | HIP build | pp512 | pp2048 | tg96 | Change in tg96 vs stock |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8 Flash Next IQ4_NL | Stock | 517.35 | 589.99 | 26.06 | |
| Qwen3.8 Flash Next IQ4_NL | Unsown, one wave per block | 519.37 | 583.36 | 26.40 | +1.29% |
| MiniMax M3.1 Flash Maya-XS-IQ1_S | Stock | 156.82 | 175.19 | 14.96 | |
| MiniMax M3.1 Flash Maya-XS-IQ1_S | Unsown, two independent waves per block | 153.47 | 170.27 | 15.07 | +0.72% |

The Unsown rates equal 64.6% and 69.4% of the earlier weights-only
bandwidth estimates of 40.9 and 21.7 tokens/s. These are estimates from
active weight bytes and a streaming read benchmark. The application
also spends time on KV traffic, intermediate tensors and dispatches.
The pp512 standard deviations ranged from 22.58 to 59.42 tokens/s.

Separate ROCProfiler runs traced pp512 and tg32. The shares use summed
kernel time within the quantized matrix-multiply or matrix-vector
window. The copy totals within the decode window exclude model loading.

| Model | Leading decode formats, share of kernel time | Quantized matmul share in prefill | Decode copies | `hipMemcpyWithStream` |
| --- | --- | ---: | ---: | ---: |
| Flash Next | Q8_0 57.4%, IQ4_NL 23.2% | 71.5% | 0.44 ms | 0 |
| MiniMax | Q5_K 51.0%, IQ1_S 20.6%, Q6_K 9.8% | 92.2% | 0.55 ms | 0 |

The most expensive prefill kernel was the indexed 16-column IQ4_NL
tile on Flash Next (350 ms) and the indexed 16-column IQ1_S tile on
MiniMax (2,010 ms). Dense 128-column Q8_0 and Q5_K kernels also used up
to 248 vector registers per thread in the baseline traces.

The first candidate, `3c1b846ff`, unrolls two K-loop iterations for
single-token Q8_0 and Q5_K matvec while preserving the wave layout and
accumulation order. It builds under the existing gfx1151 study option.
`GGML_HIP_HALO_MMVQ_UNROLL=1` enables it for the one- or two-wave layout.
The model retest alternated control and candidate loads in both orders
and used the second repetition of tg96 from each load. Greedy checks
compare all 48 tokens from four requests against stock and the same-build
control. The native operator check passed 37 cases at each wave setting.

| Model | Warm control tg96 | Warm unrolled tg96 | Paired changes | Dominant kernel with unroll |
| --- | ---: | ---: | --- | --- |
| Flash Next | 26.330 | 26.435 | −0.30%, +1.10% | Q8_0: 605.80 to 604.44 ms. VGPRs rose from 16–24 to 24–32. |
| MiniMax | 15.026 | 15.007 | −0.04%, −0.20% | Q5_K: 1,013.15 to 1,011.28 ms. VGPRs rose from 32–48 to 56. |

All four greedy requests matched both references on each model. The
candidate stayed below the promotion threshold on both models. Both
kernel measurements cover 32 profiled decode steps, with zero scratch
spills for the target matvec kernels.

The server concurrency trial issued four pairs of requests and measured
512 generated tokens over the summed wall time of the pairs, including
prefill. Each request generated 64 greedy tokens. Both configurations
kept 4,096 context tokens per slot, with prompt caching disabled.

| Model | One slot, aggregate tok/s | Two slots, aggregate tok/s | Change | Median request latency | Exact greedy parity |
| --- | ---: | ---: | ---: | --- | ---: |
| Flash Next | 20.51 | 28.00 | +36.5% | 4.06 s to 4.55 s | 2/8 |
| MiniMax | 10.26 | 13.76 | +34.1% | 7.44 s to 9.33 s | 0/8 |

The serving profiles require exact greedy parity and retain one slot.

The second candidate, `dee997e77`, limits the dense Q8_0 and Q5_K
prefill tiles to 64 columns with `GGML_HIP_HALO_MMQ_DENSE_J_MAX=64`.
It uses the existing RDNA 3.5 tile configurations. Four alternating
loads per model used the second pp2048 repetition from each load.

| Model | Warm control pp2048 | Warm 64-column pp2048 | Change |
| --- | ---: | ---: | ---: |
| Flash Next | 587.30 | 586.80 | −0.08% |
| MiniMax | 183.31 | 176.66 | −3.63% |

Both models fell below the screening threshold for logit replay. The
physical dense matmul oracle matched in five of six synthetic shapes.
One Q5_K shape produced NaN on both the CPU reference and ROCm with the
tile cap enabled and disabled, leaving that shape inconclusive.

The ROCm build passed dynamic linkage for all four GGML libraries.
The patch series replayed on upstream `918fe468d` and reproduced the
study branch tree. The model runs peaked at 86.0 °C on the GPU and
86.125 °C on Tctl with zero thermal aborts. The 0.5-second package
samples during tuning peaked at 80.36 W. Both experiments remain on
the study branch.

## Quality-first Strix screening

The physical Strix roofline reached 242.74 GB/s on a 512 MiB streaming
read. Register-resident WMMA reached 52.29 TFLOP/s for FP16 and 47.75
TFLOP/s for BF16. The roofline window recorded zero swap and OOM deltas.

The table gives medians of three native samples with full ROCm offload,
Q8_0 KV, Flash Attention, and microbatch 256. Prefill starts at depth zero.
The Q6_K row uses the current fork study build. The first three rows use
the retained Strix build. Compare their rates as screens before running a
matched weight and backend comparison.

| Artifact | Prefill 2,048 tok/s | Decode 96 tok/s | Host swap-ins |
| --- | ---: | ---: | ---: |
| Gemma 4 31B Unsown Q4_K_M | 283.00 | 11.22 | 0 |
| Qwen3.8 27B Unsown Q5_K_M | 330.98 | 11.32 | 0 |
| Inkling 2 Mini Unsown mixed Q4 | 632.63 | 31.07 | 1 |
| Qwen3.8 27B Q6_K | 254.51 | 9.99 | 1 |

The Q6_K artifact is 22,430,994,816 bytes. The build verified the locked
BF16 reference and the 253-chunk importance matrix. Its SHA-256 is
`ddcb189909f0f080cb36d3e0bb39115125c9e1d9cdf718a4455a4210ba748bb6`.
In two held-out 8K windows per language, perplexity moved from 7.4434 to
7.4257 in English and from 6.3956 to 6.3855 in Korean. Both differences
fell within the reported uncertainty. All four runs recorded zero swap
and OOM deltas. Quality at the intended serving context remains open.

In retained ROCprofiler traces, quantized matvec accounted for 94.6% of
Gemma decode kernel time, 95.0% for Qwen, and 64.6% for Inkling. Inkling
spent another 12.0% in depth mixing and the loop controller. Quantized
matmul accounted for 87.3%, 85.6%, and 59.9% of the three prefill traces,
respectively. These shares use summed kernel duration.

The authenticated Gemma candidate evaluated all 32,512 prompt tokens
and returned all three archive keys placed across the prompt. Native
timings were 188.63 prefill and 7.43 decode tok/s, with no swap or OOM
delta. This was a single synthetic retrieval canary. The 65,280-token
follow-up reached the 90 °C stop threshold during prefill.

The isolated appliance's optimized controller reached readiness in
60.04 s. Authenticated streams completed for Gemma, Qwen, and Inkling
with decode rates of 11.13, 11.24, and 31.01 tok/s, respectively. First
visible-token latencies were 0.42, 15.35, and 19.68 s. The Qwen and
Inkling latencies include activation and model loading. The request
window recorded zero swap and OOM deltas.

The opt-in routed matvec experiment groups four output rows per wave for
Q4_K, Q5_K, and IQ4_NL on gfx1151. Both layouts passed all 25 selected
operator checks. For a Q4_K indexed projection with 128 experts, eight
selected experts, 768 output rows, and K=2048, seven counterbalanced
blocks measured a 5.54% median speed gain at four tokens (paired 95%
interval 5.13% to 6.43%). The interval at eight tokens was −3.05% to
3.94%. The timing window had one host-wide swap-in page. The experiment
then gained 1.63% at microbatch four and lost 0.67% at microbatch eight in
three matched Inkling prefill pairs with unchanged paging counters.
ROCprofiler confirmed both specializations. VGPRs increased from 40 to 56
with zero scratch in both arms. The experiment remains a study build.

The second Strix host remained occupied. Flash Next and MiniMax pooled
quality, direct USB4 serving, recovery, and soak still need a paired run.

## December 1 integrated HIP and USB4 screen

The integrated fork at `1f1bea07d` carries the Strix MMQ, MMVQ and fusion changes from
`766f8f2aa`. The following native llama-bench measurements used a Radeon 8060S in
wave32 mode, full layer offload, Flash Attention, Q8_0 KV, batch 2048 and microbatch 256.
Each cell averages three repetitions. The depth-zero columns show the original and
integrated kernels with the same weights. The last column starts after 8,192 tokens.

| Weights | Prefill 2,048, original → integrated (tok/s) | Decode 64, original → integrated (tok/s) | Integrated decode at depth 8,192 (tok/s) |
| --- | ---: | ---: | ---: |
| Gemma 4 31B publisher Q4_K_M | 281.39 → 292.93 | 11.06 → 11.42 | 9.63 |
| Qwen3.8 27B fused mixed | 360.18 → 362.49 | 13.15 → 13.35 | 12.97 |
| Qwen3.8 Flash Next mixed | 554.42 → 585.31 | 26.22 → 26.38 | 25.04 |
| Inkling 2 Mini calibrated Q5_K_M | 590.50 → 609.89 | 31.60 → 31.80 | 30.39 |

Two 2,048-token chunks at matched precision gave 100% top-token agreement between
the rebuilt HIP backend and its baseline on all four fixed artifacts. The p99 KL
divergences were 0.000026, 0.000024, 0.000018 and 0.000000 in table order. This
experiment measures kernel parity. Quantization quality requires a higher-precision
weight reference.

Gemma's 512-token prefill trace spent 73.05% of summed kernel time in Q4_K MMQ.
Flash Next's 32-token decode spent 39.15% in unfused Q8_0 MMVQ and 10.90% in a
fused Q8_0 shape. Its prefill used several weight formats, including IQ3_XXS,
IQ4_NL and Q8_0. A separate gfx1151-only 16-byte Q8_0 fragment experiment passed
seven native operator cases. Alternating five-repeat Gemma decode runs gave
11.377 and 11.363 tok/s at baseline and 11.371 and 11.358 tok/s with the wider
fragment. `GGML_HIP_HALO_Q8_MMVQ_WIDE` remains off by default.

A single negotiated 40 Gbit/s USB4STREAM link carried two concurrent tensor uploads,
verified downloads and an RPC graph after 35 seconds idle. For 48 transfers
totaling 402,656,448 application bytes, median elapsed time over three runs was
0.673 s at the previous appliance pin and 0.657 s after updating the fabric and RPC
adapter. The updated runs ranged from 0.464 to 0.720 s. This sample shows substantial
variance. The second controller timed out activating its DMA path during this session.

AMD documents the 40-CU gfx1151 device and its wave matrix operations.
[ROCm GPU specifications](https://rocm.docs.amd.com/en/docs-7.14.1/reference/gpu-specs.html)
and [AMD GPUOpen WMMA](https://gpuopen.com/learn/wmma_on_rdna3/).

### December 2 interactive API screen

Authenticated streaming requests used one 32,768-token slot on the same Strix
hosts. Each cell is one uncached request. Prefill is the native prompt evaluation
rate, and decode is the wall rate after the first visible token. The screen
targeted a 65 W GPU package limit.

| Model | Nodes used | Prompt tokens | First visible token (s) | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B publisher Q4_K_M | 1 | 512 | 5.36 | 95.96 | 4.58 |
| Gemma 4 31B publisher Q4_K_M | 1 | 2,048 | 15.76 | 130.03 | 4.17 |
| Gemma 4 31B publisher Q4_K_M | 1 | 8,192 | 70.67 | 115.96 | 3.86 |
| Gemma 4 31B publisher Q4_K_M | 1 | 30,720 | 357.26 | 86.01 | 3.10 |
| Qwen3.8 27B fused mixed | 1 | 512 | 5.54 | 95.24 | 5.88 |
| Qwen3.8 27B fused mixed | 1 | 2,048 | 13.96 | 154.57 | 6.10 |
| Qwen3.8 27B fused mixed | 1 | 8,192 | 54.68 | 151.85 | 5.17 |
| Qwen3.8 27B fused mixed | 1 | 30,720 | 236.13 | 130.21 | 4.73 |
| Qwen3.8 Flash Next mixed | 1 | 512 | 2.07 | 294.69 | 11.55 |
| Qwen3.8 Flash Next mixed | 1 | 2,048 | 7.78 | 274.93 | 10.43 |
| Qwen3.8 Flash Next mixed | 1 | 8,192 | 32.79 | 252.58 | 18.37 |
| Qwen3.8 Flash Next mixed | 1 | 30,720 | 145.22 | 211.85 | 9.79 |
| MiniMax M3.1 Flash mixed Q3_K | 2 | 512 | 7.68 | 72.19 | 3.74 |
| MiniMax M3.1 Flash mixed Q3_K | 2 | 2,048 | 27.29 | 76.82 | 3.50 |
| MiniMax M3.1 Flash mixed Q3_K | 2 | 8,192 | 121.64 | 67.72 | 3.34 |
| MiniMax M3.1 Flash mixed Q3_K | 2 | 30,720 | 815.42 | 37.70 | 3.57 |

Gemma's initial prompts stopped after two tokens. The table uses a revised
prompt that elicited all 64 requested tokens at each depth. Inkling 2 Mini
Q5_K_M produced no visible text at the 64-token cap with a zero reasoning
budget. With reasoning set to off and a 256-token cap, it answered the short
English, Korean, and JSON canaries. The prose benchmark continued to return
empty visible streams at all four depths.

MiniMax used the 30:31 layer split, Q4_0 KV, and one direct USB4STREAM link.
The server offloaded all 61 layers and allocated 84,999 MiB on the head GPU
and 94,906 MiB on the remote GPU. The head submitted 128.34 GB over the direct
link during the combined startup and request window, and received 219.28 MB.
Peer counters accounted for the transfer in both directions, and neither node
reported forwarded frames. A sampled interval during the long prompt alone
included 110.52 GB of head-to-worker traffic at an average of 151 MB/s.
Host-wide counters recorded paging on both nodes and zero OOM kills.
Repeated warm runs, held-out quality comparisons, and bonded USB4 remain
open for qualification.

Two new GGUFs were built and checksummed. The Qwen3.8 27B experiment
changed 61 fused feed-forward tensors from IQ4_XS to Q4_K and produced
16,632,369,536 bytes. Its GGUF header matched all 770 assignments in
the tensor rules. The fresh Gemma 4 31B Q4_K_M build without an
importance matrix produced 18,687,064,288 bytes and preserved the
names and dimensions of all 833 source tensors.

| Experiment | GGUF SHA-256 |
| --- | --- |
| Qwen3.8 27B mixed Q4_K | `74bfec77c512a06d1f373a94c62d8136f31ef385b2697eb3b30913847df78897` |
| Gemma 4 31B Q4_K_M | `b60a53bdf75408af369a24bdba6847c727feb46e9577dea2039f1602c95a3253` |

These builds await matched hardware and quality comparisons against the
serving candidates in the table.
