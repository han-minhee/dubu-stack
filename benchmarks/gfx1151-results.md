# Strix Halo ablation results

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
