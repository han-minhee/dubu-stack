# Qualification

| Gate | Status |
| --- | --- |
| Source and catalog structure | Linux source checks passed. Gemma and all three pinned Qwen GGUFs passed hash, GGUF, and KV budget verification for each tier. |
| Linux OCI build and gateway perimeter | The Qwen ROCm image passed linkage and restricted HTTP and HTTPS gateway checks with and without embeddings. Its local OCI archive has verified SPDX and SLSA attestations. GitHub Actions is disabled by owner decision. The signed GHCR candidate remains pending. |
| Private Hugging Face publication | [Qwen3 candidate revision](https://huggingface.co/han-minhee/halo-models/commit/e03d75c7aa88821c73772f1fb52651e4ed8e143f) contains the 1-, 2-, and 4-node manifests in one commit. Private visibility and all three files were verified. |
| Single Strix end-to-end | On test host 6, all six HTTPS routes passed with the Qwen default and each larger opt-in. All three active variants also passed together. A generation-only manifest on the same image returned JSON 404 for embeddings. |
| Direct USB4 on two Strix hosts | Default Qwen profile generation passed on one direct cable and the two-cable bond. Per-cable counters matched at both peers. |
| Local release guardrails | The Qwen bonded soak completed. The receipt verifier rejected release promotion for one worker host-wide swap-in page in the short runs and 10 GbE mean RTT above 0.6 ms in both directions. |
| Three- and four-node, mixed Gorgon Halo | Candidate coverage. Physical devices and topology still required. |

## Transport evidence

The C ABI stream built by GitHub Actions ran on the physical test host 6 and test host 5
pair with the same binaries on both nodes. The payload was echoed byte for
byte after 11 seconds idle. The private 10 GbE path carried bootstrap
metadata. Daemon counters show payload on each selected USB4 cable.

| Direct link | Head TX / RX payload bytes | Worker TX / RX payload bytes |
| --- | ---: | ---: |
| One cable | 786,450 / 786,449 | 786,449 / 786,450 |
| Bond, cable 0 | 393,233 / 393,216 | 393,216 / 393,233 |
| Bond, cable 1 | 393,217 / 393,233 | 393,233 / 393,217 |

Ten 10 GbE ICMP probes in each direction had zero packet loss. Mean RTT was
0.632 ms from the head and 0.537 ms from the worker. The head-to-worker
sample exceeded the 0.6 ms target. The adapter run measured payload integrity,
not model placement or inference latency.

## Native inference evidence

The pinned HIP backend discovered ROCm0 as Radeon 8060S (`gfx1151`) with
120,000 MiB reported memory on gpu02. Gemma 4 31B Q4_K_M with Flash
Attention measured 262.01 ± 5.24 tokens/s for a 64-token prompt and
11.08 ± 0.08 tokens/s for 16-token generation over two repeats.
This was a native `llama-bench` run on the compiled backend. The API check
used that backend and the pinned catalog against a locally packaged image
(`sha256:03867b35b19c27a64034ce1b8e088b1f76b5a4575d43b429f0b019f8448ba977`).

The clean build from `f880b48c678624f5aff957b9e32c95be333a9026` also passed
all six native SDK routes over HTTPS on test host 6 and streaming at concurrency
one and four over both bonded USB4 cables. Its local OCI index is
`sha256:b2f7eef9f82fdc0fe6561848e4985d342c6ca5ffc9248c1bae78059e95437b1e`.
The SPDX SBOM and SLSA provenance statements both name its Linux amd64
runtime manifest.

The two-node profile ran Gemma 4 31B Q4_K_M on test host 6 and gpu01. The head
logged GTT inputs of 117 and 112 GiB and effective layer weights of 104:104
after applying the manifest reserves. The worker registered a gfx1151
device, received about 9.3 GB during model loading over USB4, and reported
10.4 GiB of occupied GTT after loading. The read-only Fedora worker used a
confined USB4 sidecar with SELinux enforcing. The runs used localhost HTTP and two requests at
concurrency one or four requests at concurrency four.

| Native API path | Median time to first token, concurrency 1 | Median time to first token, concurrency 4 |
| --- | ---: | ---: |
| test host 6 only | 0.379 s | 0.617 s |
| Two nodes, private 10 GbE TCP | 0.475 s | |
| Two nodes, direct USB4, one cable | 0.574 s | 1.218 s |
| Two nodes, direct USB4, two-cable bond | 0.571 s | 1.213 s |

During the six requests per USB4 run, the one-cable worker returned 517,460,056
payload bytes. The bonded worker returned 262,540,640 bytes on cable 0 and
254,919,560 bytes on cable 1. The head counters match the worker on both
paths. Host counters recorded zero OOM kills and zero swap-outs during the
request windows. Swap-ins advanced by 13 pages on the head during the bond
run and by one page on the worker during the one-cable run.

The pinned Nomic backend returned 768-dimensional embeddings and capped the
requested 8,192-token context at its reported 2,048-token training context.

Killing the task-owned worker after the first streamed content produced an
SSE error 2.13 seconds after the kill. Restarting the worker and the head
restored inference on the same bonded fabric.

The two original Gemma BF16 source shards passed SHA-256 verification. The
pinned converter completed the BF16 GGUF for calibration on gpu02. The
calibration corpus covers code, math, JSON tool schemas, prose, and multilingual
text.

The resulting mixed-precision GGUF is 19,327,238,592 bytes and passed SHA-256,
tensor-offset, and KV geometry validation. Its Q8_0 KV budget is 2,941,255,680
bytes for four 4,096-token slots. These initial short runs used the clean
ROCm build on test host 6, Flash Attention,
and two repeats of each benchmark.

| Gemma 4 31B quantization | Prompt, 64 tokens | Generation, 16 tokens |
| --- | ---: | ---: |
| Pinned Q4_K_M | 254.23 ± 7.13 tokens/s | 11.27 ± 0.05 tokens/s |
| Calibrated mixed precision | 273.09 ± 6.96 tokens/s | 10.72 ± 0.05 tokens/s |

## Earlier two-model rehearsal

The three corrected candidate manifests passed model hash, GGUF, and tier
budget checks. On two test host 6 starts, Nomic loaded a 2,048-token slot. All six
SDK routes passed over HTTPS, including 768-dimensional embeddings. These
measurements belong to the retired two-model runtime.

The retained OCI index above contains 304,637,190 compressed runtime layer
bytes. The running images on test host 6 and test host 5 matched its layer contents and
runtime configuration. The packaged HIP backend has 200 `gfx1151` offload
bundles. Linux Compose, restricted HTTP and HTTPS smoke, and emulated
USB4 C ABI checks passed.

The current Strix fleet has two verified nodes. The packaged backend detected
the `gfx1151` Radeon 8060S on test host 5 independently of the paired run. Both
hosts exposed two USB4STREAM devices.

A native HIP trace on test host 6 recorded Flash Attention dispatches including
`flash_attn_ext_f16`, `flash_attn_ext_vec`, and `flash_attn_tile`.
The traced `flash_attn_ext_f16` specialization contained
`v_wmma_f32_16x16x16_f16` instructions in its `gfx1151` code object.

| HTTPS path | Median TTFT at concurrency one | Median TTFT at concurrency four | Swap-in pages on test host 6 |
| --- | ---: | ---: | ---: |
| test host 6 only | 0.328 s | 0.333 s | 8 |
| Private 10 GbE TCP | 0.409 s | 0.559 s | 3 |
| One direct USB4 cable | 0.575 s | 1.207 s | 9 |
| Two bonded USB4 cables | 0.568 s | 1.101 s | 5 |

Each latency measurement used four requests. The head requested all model
layers on ROCm0 and RPC0 with a 104:104 split. Both GPUs were active during
the paired generation tests. The worker returned 748,243,280 bytes on one
cable and 379,641,328 and 368,601,744 bytes on the bonded cables. All
per-cable counts matched at the head. The worker remained under SELinux
enforcement. Host counters recorded zero OOM kills, zero swap-outs, and no
swap-ins on gpu01. The test host 6 swap-ins leave the zero-swap-I/O gate open.

The private Ethernet interface negotiated 10 Gb/s with MTU 1500. All 20
probes arrived in each direction. Mean RTT was 0.973 ms from test host 6 and
0.975 ms from test host 5, above the 0.6 ms target. The bonded worker interruption
produced an SSE error in 2.23 seconds and authenticated inference recovered
after restarting the worker and head.

A separate bonded diagnostic used the same image with a read-only logging
override. The Gemma loader offloaded all 61 offloadable layers, assigning
31 to the local ROCm0 device and 30 to RPC0. Generation passed over HTTPS.

The recovered two-cable bond completed 612 HTTPS streams at concurrency four
over 60 minutes and 11 seconds. Median TTFT was 1.599 s. The worker returned
40,954,308,240 and 40,016,625,952 bytes on the two cables, matching the head
receive counters. Both hosts recorded zero OOM kills and swap-outs. test host 6
recorded 49 swap-in pages and test host 5 recorded 12, so the soak missed the
zero-swap-I/O gate. The counters cover each whole host. The CPU-only
perplexity tool build overlapped the short paired runs and the opening
minutes of the soak.

## Held-out Gemma comparison

Both models used the pinned ROCm backend on test host 6 with Q8_0 KV. HumanEval and
the structured-output and retrieval checks used four 4,096-token slots.
The held-out evaluator used checksum-verified English and Korean Wikipedia
corpora and all 164 HumanEval tasks. The calibrated model passed the
existing held-out gate.

| Quality measure | Pinned Q4_K_M | Calibrated mixed precision |
| --- | ---: | ---: |
| English perplexity | 13,171.02 | 8,728.52 |
| Korean perplexity | 509.08 | 446.50 |
| HumanEval | 162/164 | 161/164 |
| JSON and retrieval checks | 9/9 | 9/9 |

Ten paired native trials used Flash Attention, alternating model order, and
matched 64-token prompts and 16-token decode runs. Mean paired prefill changed
by −1.11%, with a 95% bootstrap interval from −9.76% to +7.88%. Mean paired
decode changed by −9.57%. Ten matched HTTPS trials at concurrency four
showed a mean paired TTFT decrease of 9.36%. Prefill missed the +5%
improvement requirement and decode exceeded the 5% regression limit.
The calibrated model stays a candidate and Q4_K_M remains the generation
control.

## Generation-only rehearsal

The OCI archive built from `bd794f50fbda37a75e0aafb9ac781b93eca6e2c4`
has index `sha256:03cdf900c93e7fca73423035f3fc401dee68249f8fee41ace47e411343bf70fb`.
Both hosts imported that exact index. Its verified SPDX and SLSA subjects
name the Linux amd64 runtime manifest. Compressed runtime layers total
304,631,950 bytes.

Two test host 6 starts used a mounted manifest that matched the published
generation-only catalog revision. The running appliance listed only
`gemma-4-31b`, and the SDK authentication and route checks passed over HTTPS.
The generation-only manifests remain candidates until the signed release
and native gates pass.

The same image served four concurrent streams over private Ethernet, one
direct USB4 cable, and a two-cable bond. The bonded worker interruption
produced an SSE error in 2.19 seconds, and the restarted head and worker
served the recovery request. Twenty Ethernet probes passed in each
direction. Mean RTT was 1.061 ms from test host 6 and 0.882 ms from test host 5, above
the 0.6 ms release target.

## Qwen3 Embedding rehearsal

The local OCI index `sha256:af3c9a34af72c38c82e0d6cefae09608297991772c5df98fc2ca7bac4b9cef92`
was built from `0bd473d2489ca8f992876d57e990030f00b168d3` and imported
identically on both Strix hosts. Its SPDX and SLSA subjects match the
Linux amd64 runtime. The pinned Qwen manifests passed full GGUF inspection
and were read back from private catalog revision `e03d75c7aa88821c73772f1fb52651e4ed8e143f`.

On test host 6 the 0.6B model appeared by default and both larger model IDs were
rejected until selected. The 4B and 8B opt-ins passed individually and when
enabled together with the default. The OpenAI SDK verified finite,
L2-normalized embeddings and single and batch order at 1,024, 2,560, and
4,096 dimensions. The Anthropic and OpenAI generation paths also passed.
The image accepted the prior generation-only manifest and returned JSON
404 for its embeddings route.

With the default Qwen profile active, four requests each passed at
concurrency one and four in all four topologies. The two-host generation
split was 103:104 GiB with Qwen head-local. A bonded worker interruption
returned an SSE error in 2.23 seconds, and generation recovered after
restarting the worker and head.

The bonded run completed 604 HTTPS streams in 60 minutes and 3 seconds at
concurrency four. Median TTFT was 1.597 s. The worker sent 40,337,114,632
and 39,412,008,848 bytes on the two cables. All per-cable deltas matched
between the peers. Both hosts recorded zero swap I/O and OOM kills during
the soak. The short qualification windows recorded one worker swap-in
page, and 20 Ethernet probes in each direction averaged 1.087 ms and
0.829 ms with zero losses. Those measurements failed the release gate.

In a separate bonded diagnostic with a read-only logging override, the
Gemma loader offloaded all 61 eligible layers, 31 on test host 6 and 30 on gpu01.
The head-local 0.6B model had zero RPC peers. Short and 3,002-token inputs
returned normalized 1,024-dimensional embeddings. The embedding requests
left both USB4 payload counters unchanged.

## Native inference procedure

Use `bin/check_sdk.py` in a Python environment with the OpenAI and Anthropic
SDKs. Use `bin/bench_api.py` for matched client timings and soak runs. Supply
a task-owned key file and private endpoint to each tool.

For each native run, retain host and GPU identities, image digest, catalog
commit, model and settings hashes, route/SSE results, model and KV GPU
placement logs, and swap and OOM deltas. Test repeated starts, four concurrent
requests, and a 60-minute soak. Capture per-peer and per-cable byte counters
before and after generation on both hosts. Stop a task-owned worker during
streaming and require bounded request failure followed by successful inference
once the worker and head have restarted. Compare single-node, private TCP,
single-cable direct, and bonded direct runs with matched prompts and settings.
## Five-model campaign

The initial test host 6 control used the pinned ROCm image and private catalog
revision `e03d75c7aa88821c73772f1fb52651e4ed8e143f`. Gemma 4 31B Q4_K_M ran
with four 4,096-token slots, Q8_0 KV and Flash Attention. The default Qwen3
0.6B embedding had its own 4,096-token slot. Native SDK checks passed all six
HTTPS routes, including the three streaming APIs. The authentication and
management checks returned the expected 401 and JSON 404, respectively.

| Private HTTPS screen | Completed streams | Median TTFT | Median per-stream decode | Wall completion rate |
| --- | ---: | ---: | ---: | ---: |
| 1 client | 4/4 | 0.326 s | 11.24 tok/s | 10.76 tok/s |
| 4 clients | 4/4 | 0.337 s | 9.68 tok/s | 30.77 tok/s |

Host swap and OOM counters were unchanged in the timed window. Startup
separately recorded seven host swap-ins. These short samples are a baseline
screen. The Qwen3.8 27B UD-Q4_K_M control verified by checksum on both hosts.
It failed ROCm loading on test host 5 and test host 6 with the default load mode and
with mmap, including a one-slot test host 6 test with automatic fitting disabled.

The updated head from `5157283d50c1bb37819969fb0739a4cb0da23a92` passed
40 Linux unit tests and the confined HTTP and HTTPS gateway checks. A
physical ROCm test switched between two different Gemma weight hashes under
separate model IDs and back, passing native SDK checks across all six routes.
test host 6 then switched port 8000 to this runtime with the original Gemma control
and Qwen3 Embedding 0.6B. A later cutover added the checksum-verified Inkling
UD-Q4_K_M control. Both generation IDs and embeddings passed the six SDK
routes through the same endpoint, including a switch back to Gemma.
The image uses the previously built ROCm and Lemonade layers and has local
image ID `sha256:3563c9e32a6eebb7a42c3e8bc8467c744399896cb886a6f71739e3f81bc5c2b2`.

With the new head, the one-client screen completed eight streams at 0.333 s
median first token and 10.91 tok/s median decode. Four clients completed eight
streams at 0.696 s median first token and 13.39 tok/s wall completion rate.
Host swap and OOM counters were unchanged. A short alternating comparison
of the two head images saw substantial throughput drift on both arms. The
result is inconclusive for router overhead.

The Inkling control ran with four 4,096-token slots, 697 MiB of Q8_0
attention KV and automatic fitting disabled. Four one-client streams using
the same short answer prompt completed with median visible first-token
latency of 2.149 s and median decoding of 29.78 tok/s, including streamed
reasoning. The SDK check used 192 output tokens to leave room for Inkling's
reasoning. The Gemma and Inkling screens used different prompts.

The live endpoint then completed four warm requests per model with an
identical two-sentence engineering prompt and a 256-token output budget.

| Live profile | Median visible first token | Median decode | Output tokens per request |
| --- | ---: | ---: | ---: |
| Gemma 4 31B Q4_K_M | 0.201 s | 11.34 tok/s | 37 |
| Inkling 2 Mini UD-Q4_K_M | 5.948 s | 28.22 tok/s | 213 |

Decode covers streamed reasoning and answer tokens. Keep Gemma warm for low
visible latency. Inkling used its full 192-token output budget on a longer
prompt before emitting answer content, so allow headroom when testing larger
requests.

Fresh 20-probe wired runs passed in both directions with zero packet loss.
Mean RTT was 0.167 ms from test host 6 and 0.542 ms from gpu01. A fresh two-cable
USB4 test on the pinned ROCm baseline completed four concurrent authenticated
streams at 1.263 s median first token. Matched head-to-worker and
worker-to-head payloads were 11,549,042 and 159,901,760 bytes on cable 0,
then 11,398,137 and 156,658,056 bytes on cable 1. Both hosts recorded zero
swap I/O and OOM deltas during the streams. The concurrent build makes
this a transport and correctness result. Release still requires a complete
receipt for the candidate digest, including worker recovery and the soak.

A fresh Gemma Q4_K_M candidate produced from the publisher BF16 conversion
and locked importance matrix is 18,687,064,512 bytes with SHA-256
`99fedc787e13a14889bfb2d0766af56b3484d47f4f07ae7e3e64dcd9750b1c58`.
The catalog validator confirmed the GGUF structure and 2,941,255,680 bytes
of Q8_0 KV capacity. Both variants offloaded 61 of 61 layers to ROCm0.
In ten matched trials, the candidate took prompt processing from 244.99 to
223.78 tok/s at 64 tokens and decode from 9.27 to 9.08 tok/s at 16 tokens.
The comparison recorded 98 swap-ins, 1,182 swap-outs and zero OOMs. The
incumbent remains the serving profile. The new weight is staged as a
candidate pending quality and performance qualification.

Publisher checkpoint acquisition is in progress for Qwen3.8 27B and Inkling.
Flash Next and DeepSeek are queued behind the capped NAS staging job. The
DeepSeek installation has matching two-rank binaries and model files, and
its current configuration lacks the verification markers and current
transport mounts required by the runbook. Those three larger profiles are
pending model admission. The local appliance archive was copied to test host 29
and verified by SHA-256. GHCR signing and optimized weight publication are
pending.

See the [publisher recipes](../catalog/README.md) for the remaining model
generation and qualification work.
