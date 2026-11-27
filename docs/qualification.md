# Qualification

## Active five-model matrix

On November 27, 2026, the host A appliance served Gemma and Inkling over
authenticated HTTPS on port 8000. Its read-only runtime returned 401 for
anonymous model listing and 404 for the two management routes, with no
`Server` header.

The live Gemma profile passed streaming and non-streaming Chat Completions,
Responses, Completions, and Messages through OpenAI SDK 3.60.0 and Anthropic
SDK 2.14.0. Each completed response returned the requested model ID. Legacy
Completions SSE contained visible text, usage of 6 prompt and 11 completion
tokens, a `stop` finish reason, and `[DONE]`. The default Qwen3 embedding
profile returned unit-normalized vectors in the requested batch order.

The strict benchmark client completed one authenticated Chat Completions
stream against the resident Gemma profile. At the 32-token cap, it measured
0.346 s to the first visible token and recorded 24 prompt tokens,
22 completion tokens, a `stop` finish, and `[DONE]`. The live container and
generation process kept the same identities during the check.

| Model | Serving and optimization evidence | Remaining qualification |
| --- | --- | --- |
| Gemma 4 31B IT | The matched stock and publisher rebuild runs completed 105 authenticated streams each. The rebuild matched all 833 tensor formats, offloaded all 61 layers, and passed the coding, canary, and perplexity gates. | Clean-run qualification for the rebuild. |
| Inkling 2 Mini | The UD-Q4_K_M control passed 114/164 held-out coding tasks. The publisher and fixed recipes passed 103/164 and 100/164. All three passed 6/9 canaries. Both calibrated recipes loaded 49/49 layers on ROCm and completed 105/105 streams each. The stock profile passed the strict packaged gateway smoke and 3/3 schema-constrained checks. | Full stock matrix and plain-prompt JSON qualification. |
| Qwen3.8 27B | Both calibrated candidates fit below 18 GiB. The solver passed 157/164 coding tasks and the fixed recipe and stock control each passed 155/164. All three passed 9/9 canaries. The solver completed separate strict 105-stream matrices through the native server and packaged gateway on Strix Halo, with all 66 layers on ROCm and zero host swap or OOM. The isolated ROCm NF4 backend passed all four generation routes. | Integrate the alternate backend. |
| Qwen3.8 Flash Next | All six Q8_0 shards verified. Three authenticated streams completed across two hosts, with all 49 eligible layers offloaded. | Clean two-host runs at higher concurrency and publisher-derived calibration. |
| MiniMax M3.1 Flash | The two-host IQ1_S control streamed a visible assistant answer and offloaded all 61 eligible layers. Publisher vocabulary conversion and a real 128-expert split conversion passed. | Clean full-matrix serving and publisher-derived calibration. |

Planning against the five real GGUF inventories used four 4,096-token slots
and Q8_0 K and V. The 1-, 2-, and 4-node budgets reserve memory for embeddings
and the appliance runtime.

| Recipe screened | Total attention KV | Tiers that passed memory planning |
| --- | ---: | --- |
| Gemma 4 31B IT, incumbent-format rebuild | 2,805 MiB | 1, 2, 4 |
| Inkling 2 Mini, Q8_0 with IQ4_NL expert rules | 697 MiB | 1, 2, 4 |
| Qwen3.8 27B, 18 GiB solver | 544 MiB | 1, 2, 4 |
| Qwen3.8 Flash Next, IQ4_NL with a lazy lookup table | 255 MiB | 1, 2, 4 |
| MiniMax M3.1 Flash, Q3_K_M | 1,262.25 MiB | 2, 4 |

The Flash Next and MiniMax estimates use the stock control inventories.
Flash Next's one-node estimate assumes the lookup table stays outside
the GPU-resident weight budget. The pinned native MiniMax dry run sized
Q3_K_M at 188.89 GiB. The planner now includes native Q4_K down-projection
promotion and Q5_K in the first three layers. The six native dry runs
wrote no GGUFs.

Q3_K_M with Q8_0 attention, embeddings, and output sized at 193.28 GiB.
Adding IQ3_XXS gate and up expert overrides sized at 181.26 GiB and
requires a complete importance matrix. Both recipes fit the nominal
two-node tier. The occupied pair had 166.70 GiB available for weights
after reserves, embedding, and KV in the sampled window. Both models
still need physical qualification of the publisher-derived weights.

The native dry run of
`catalog/minimax-m3-1-flash-gfx1151.types` assigned IQ3_XXS to all 171
routed gate, up, and down tensors and Q8_0 to the main attention,
embedding, and output tensors. It sized the stock inventory at
169,879,365,120 bytes (158.21 GiB) without a tensor-format fallback.
A fresh occupied-pair sample left 8.34 GiB of aggregate headroom after
reserves and KV. The publisher conversion, full importance matrix,
per-device placement, and quality checks are pending.

On host A, the pinned HIP backend passed two routed IQ3_XXS `MUL_MAT_ID`
correctness cases on the Radeon 8060S (`gfx1151`). Both matched the
upstream CPU reference at width 512, inner dimension 256, four expert
matrices, and two selected experts, with one and 32 token rows.
The test container recorded zero swap and OOM, and the host recorded
one swap-in page and zero swap-outs or OOMs. GTT returned to its prior
value and the production API stayed healthy. This verifies the two
kernel cases before the publisher-derived MiniMax model is available.

The pinned MiniMax publisher tokenizer counted 115,704 tokens in the
calibration corpus, enough for 225 complete 512-token chunks. This is the
planning count. Native calibration requires a fresh count from the sealed
converted GGUF and the complete publisher checkpoint.

Flash Next's read-only staging fixture packed a 32 MiB sample of publisher
BF16 bytes into a 26,099,712-byte SquashFS image. Host B separately verified
both shards of a synthetic image, 128 random mmap reads, write rejection,
and that the mount was removed. On the staging host, the pinned native tools produced
identical importance matrices and matching Q8_0 tensor hashes from a
synthetic GGUF and its mounted copy. Full-checkpoint capacity, calibration
performance, and ROCm placement remain pending.

The release evidence below includes earlier images and catalog revisions.

### Local OCI package for the active matrix

Host B built the first gfx1151 matrix appliance from `f6e9130b2792`.
The verified Linux amd64 runtime has 304,644,065
bytes of compressed layers. The 307,589,120-byte OCI archive was copied
to the staging host and rehashed after transfer. Both GPU hosts imported the same
OCI index.

- OCI index `sha256:01f86880dc1a3b7a92f8cc4b43fcfd3065ad87ace6755c7365bb5f489b747ff3`
- Linux amd64 runtime manifest `sha256:e7830be9942d95944de88201ea56ce26ca25eed652b91e70f2868d256de3ed78`
- Archive SHA-256 `f5d1562e90b01fbb7acaf61820f0b82bba99c33131a5b4337a1fb421bb67fe68`

The SPDX and SLSA attestations both name the runtime manifest. The local
package passed build-time linkage, binary startup, and read-only HTTP
and HTTPS smoke tests with embeddings enabled and disabled. The signed
GHCR release and the physical qualification of this exact image remain
pending.

Host B subsequently built and imported the 307,590,144-byte archive from
`50e32822c482`, which includes the Inkling loop KV planner. It passed
restricted HTTP and HTTPS smoke tests with embeddings enabled and
disabled. Both attestations bind to the Linux amd64 runtime manifest.

- OCI index `sha256:fe75b4606b8c4ceb1f8abfa41c12ff24cb4b4648ba327b2b4ad26bcee0be8f20`
- Linux amd64 runtime manifest `sha256:fd63bbf1356b4ac3fcaa08288063f5b144aba483ed9a151b197deb24bb8d482e`
- Archive SHA-256 `593a8c008e2e7b85c58f1b28d396a0f42b3c0dd2c53dabe9d9e47748aad908c7`

The staging host built the patched Lemonade daemon from `1dfd113e61aa` and verified
its dynamic linkage under the restricted runtime identity. The exact
binary loaded a synthetic native backend through its private HTTP
interface in 625.10 s, returning HTTP 200 and listing that backend as
the sole resident model. The test used a read-only container with a
loopback-only network namespace. Physical pooled Flash Next activation
and the complete appliance build at that source revision remain pending.

The staging host also imported the exact runtime config and layers from the
`50e32822c482` archive and exercised the packaged `llama-quantize`
binary in a read-only, CPU-only container. With a 14 GiB memory limit
and zero swap, a 557,792-byte synthetic F32 GGUF produced a 148,736-byte
Q8_0 and a 98,112-byte Q4_K_M file. Both passed GGUF header and tensor
inspection. This verifies the constrained CPU writer used for the
calibration handoff. Full-size writeback remains pending.

The staging host built and sealed a USB4 appliance from `9ee5c5efca57`.
The 307,614,720-byte Linux amd64 OCI archive pins usb4-rdma `436acdb`
and uses the digest-pinned Rust 1.100 toolchain. A second verifier
checked the archive and both attestations against the runtime manifest.

- OCI index `sha256:5bd3beba2b77126b6659fdddb9195ebe16073e54f4457b9f1ee0e60151452217`
- Linux amd64 runtime manifest `sha256:c4c9e6142dfa8198e40818f4ec9eb66e0f6737bb78843b39051cb9a062a5c106`
- Archive SHA-256 `5cf6463c934ab44a7b3004fed92f067cd8357b25bd97f187864ec0afd758af15`

The local runtime passed linkage and restricted HTTP and HTTPS smoke
tests in both embedding modes. The smoke tests exercised authentication,
route isolation, headers, and unbuffered SSE. Host A imported the original
OCI archive and verified the index, runtime manifest, config, and ordered
filesystem layers while the existing API container stayed online. The
signed GHCR release and the two-node inference replay remain open.

Host B exported the 307,617,280-byte Linux amd64 archive from `ff0ee5717419`.
The image pins `usb4-rdma` at `bcb6478` and passed dynamic linkage checks.
Its device-free smoke passed HTTP and HTTPS authentication, route isolation,
headers, and unbuffered SSE with embeddings enabled and disabled. The
original build wrapper exited 1 after recording 50 host swap-ins, zero
swap-outs, and zero OOM kills. That run failed its zero-swap gate.

Windows and the staging host independently verified the archive. The staging host retained a
checksum-verified copy with the original smoke and host-counter evidence.
Both attestations bind to the Linux amd64 runtime manifest.

- OCI index `sha256:88c058b5e5a4fb8547f3e30e84b2156db242c8ec4221dfd5edd6282415cc9aaf`
- Linux amd64 runtime manifest `sha256:faefa858b0bb1a390838da5d1ddd2aed2003b4184cdc59d48943e8cd53f17052`
- Archive SHA-256 `b02d9c0a84d3e28a2494a216dc3ded57a4af3778574132f48f7850555039cee0`

## Prior release gates

| Gate | Status |
| --- | --- |
| Source and catalog structure | Linux source checks passed. Gemma and all three pinned Qwen GGUFs passed hash, GGUF, and KV budget verification for each tier. |
| Linux OCI build and gateway perimeter | The Qwen ROCm image passed linkage and restricted HTTP and HTTPS gateway checks with and without embeddings. Its local OCI archive has verified SPDX and SLSA attestations. GitHub Actions is disabled by owner decision. The signed GHCR candidate remains pending. |
| Private Hugging Face publication | [Qwen3 candidate revision](https://huggingface.co/han-minhee/halo-models/commit/e03d75c7aa88821c73772f1fb52651e4ed8e143f) contains the 1-, 2-, and 4-node manifests in one commit. Private visibility and all three files were verified. |
| Single Strix end-to-end | On host A, all six HTTPS routes passed with the Qwen default and each larger opt-in. All three active variants also passed together. A generation-only manifest on the same image returned JSON 404 for embeddings. |
| Direct USB4 on two Strix hosts | Default Qwen profile generation passed on one direct cable and the two-cable bond with the prior transport. The current revision passed physical transport checks for each direct cable and the bond. |
| Local release guardrails | The Qwen bonded soak completed. The receipt verifier rejected release promotion for one worker host-wide swap-in page in the short runs and 10 GbE mean RTT above 0.6 ms in both directions. |
| Three- and four-node, mixed Gorgon Halo | Candidate coverage. Physical devices and topology still required. |

## Transport evidence

The C ABI stream built by GitHub Actions ran on the physical host A and host B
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

A fresh wired sample after the MiniMax copy used 40 probes in each direction
at MTU 1500. It recorded zero packet loss with mean RTT of 0.833 ms from
Host B and 0.789 ms from host A. Both directions exceeded the 0.6 ms target.

The current USB4 fabric passed a fresh byte-for-byte echo after 11 seconds
idle in each mode. The one-cable run repeated the counts above. The bond
recorded head TX/RX of 393,233/393,233 bytes on cable 0 and 393,217/393,216
bytes on cable 1. The worker counters matched those values in reverse.
The first bond attempt hit the test echo socket's `TIME_WAIT` state.
The retry used fresh loopback ports and completed the payload. The head
daemon reported peer loss during teardown after the counters were
captured. Both hosts released the test listeners and stream devices.
Host B ran the local fixed-recipe Qwen evaluation concurrently, and
Host A's authenticated API stayed available. This test measured the
transport payload.

## Native inference evidence

The pinned HIP backend discovered ROCm0 as Radeon 8060S (`gfx1151`) with
120,000 MiB reported memory on host A. Gemma 4 31B Q4_K_M with Flash
Attention measured 262.01 ± 5.24 tokens/s for a 64-token prompt and
11.08 ± 0.08 tokens/s for 16-token generation over two repeats.
This was a native `llama-bench` run on the compiled backend. The API check
used that backend and the pinned catalog against a locally packaged image
(`sha256:03867b35b19c27a64034ce1b8e088b1f76b5a4575d43b429f0b019f8448ba977`).

The clean build from `f880b48c678624f5aff957b9e32c95be333a9026` also passed
all six native SDK routes over HTTPS on host A and streaming at concurrency
one and four over both bonded USB4 cables. Its local OCI index is
`sha256:b2f7eef9f82fdc0fe6561848e4985d342c6ca5ffc9248c1bae78059e95437b1e`.
The SPDX SBOM and SLSA provenance statements both name its Linux amd64
runtime manifest.

The two-node profile ran Gemma 4 31B Q4_K_M on host A and host B. The head
logged GTT inputs of 117 and 112 GiB and effective layer weights of 104:104
after applying the manifest reserves. The worker registered a gfx1151
device, received about 9.3 GB during model loading over USB4, and reported
10.4 GiB of occupied GTT after loading. The read-only Fedora worker used a
confined USB4 sidecar with SELinux enforcing. The runs used localhost HTTP and two requests at
concurrency one or four requests at concurrency four.

| Native API path | Median time to first token, concurrency 1 | Median time to first token, concurrency 4 |
| --- | ---: | ---: |
| Host A only | 0.379 s | 0.617 s |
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
pinned converter completed the BF16 GGUF for calibration on host A. The
calibration corpus covers code, math, JSON tool schemas, prose, and multilingual
text.

The resulting mixed-precision GGUF is 19,327,238,592 bytes and passed SHA-256,
tensor-offset, and KV geometry validation. Its Q8_0 KV budget is 2,941,255,680
bytes for four 4,096-token slots. These initial short runs used the clean
ROCm build on host A, Flash Attention,
and two repeats of each benchmark.

| Gemma 4 31B quantization | Prompt, 64 tokens | Generation, 16 tokens |
| --- | ---: | ---: |
| Pinned Q4_K_M | 254.23 ± 7.13 tokens/s | 11.27 ± 0.05 tokens/s |
| Calibrated mixed precision | 273.09 ± 6.96 tokens/s | 10.72 ± 0.05 tokens/s |

## Earlier two-model rehearsal

The three corrected candidate manifests passed model hash, GGUF, and tier
budget checks. On two host A starts, Nomic loaded a 2,048-token slot. All six
SDK routes passed over HTTPS, including 768-dimensional embeddings. These
measurements belong to the retired two-model runtime.

The retained OCI index above contains 304,637,190 compressed runtime layer
bytes. The running images on host A and host B matched its layer contents and
runtime configuration. The packaged HIP backend has 200 `gfx1151` offload
bundles. Linux Compose, restricted HTTP and HTTPS smoke, and emulated
USB4 C ABI checks passed.

The current Strix fleet has two verified nodes. The packaged backend detected
the `gfx1151` Radeon 8060S on host B independently of the paired run. Both
hosts exposed two USB4STREAM devices.

A native HIP trace on host A recorded Flash Attention dispatches including
`flash_attn_ext_f16`, `flash_attn_ext_vec`, and `flash_attn_tile`.
The traced `flash_attn_ext_f16` specialization contained
`v_wmma_f32_16x16x16_f16` instructions in its `gfx1151` code object.

| HTTPS path | Median TTFT at concurrency one | Median TTFT at concurrency four | Swap-in pages on host A |
| --- | ---: | ---: | ---: |
| Host A only | 0.328 s | 0.333 s | 8 |
| Private 10 GbE TCP | 0.409 s | 0.559 s | 3 |
| One direct USB4 cable | 0.575 s | 1.207 s | 9 |
| Two bonded USB4 cables | 0.568 s | 1.101 s | 5 |

Each latency measurement used four requests. The head requested all model
layers on ROCm0 and RPC0 with a 104:104 split. Both GPUs were active during
the paired generation tests. The worker returned 748,243,280 bytes on one
cable and 379,641,328 and 368,601,744 bytes on the bonded cables. All
per-cable counts matched at the head. The worker remained under SELinux
enforcement. Host counters recorded zero OOM kills, zero swap-outs, and no
swap-ins on host B. The host A swap-ins leave the zero-swap-I/O gate open.

The private Ethernet interface negotiated 10 Gb/s with MTU 1500. All 20
probes arrived in each direction. Mean RTT was 0.973 ms from host A and
0.975 ms from host B, above the 0.6 ms target. The bonded worker interruption
produced an SSE error in 2.23 seconds and authenticated inference recovered
after restarting the worker and head.

A separate bonded diagnostic used the same image with a read-only logging
override. The Gemma loader offloaded all 61 offloadable layers, assigning
31 to the local ROCm0 device and 30 to RPC0. Generation passed over HTTPS.

The recovered two-cable bond completed 612 HTTPS streams at concurrency four
over 60 minutes and 11 seconds. Median TTFT was 1.599 s. The worker returned
40,954,308,240 and 40,016,625,952 bytes on the two cables, matching the head
receive counters. Both hosts recorded zero OOM kills and swap-outs. Host A
recorded 49 swap-in pages and host B recorded 12, so the soak missed the
zero-swap-I/O gate. The counters cover each whole host. The CPU-only
perplexity tool build overlapped the short paired runs and the opening
minutes of the soak.

## Held-out Gemma comparison

Both models used the pinned ROCm backend on host A with Q8_0 KV. HumanEval and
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

Two host A starts used a mounted manifest that matched the published
generation-only catalog revision. The running appliance listed only
`gemma-4-31b`, and the SDK authentication and route checks passed over HTTPS.
The generation-only manifests remain candidates until the signed release
and native gates pass.

The same image served four concurrent streams over private Ethernet, one
direct USB4 cable, and a two-cable bond. The bonded worker interruption
produced an SSE error in 2.19 seconds, and the restarted head and worker
served the recovery request. Twenty Ethernet probes passed in each
direction. Mean RTT was 1.061 ms from host A and 0.882 ms from host B, above
the 0.6 ms release target.

## Qwen3 Embedding rehearsal

The local OCI index `sha256:af3c9a34af72c38c82e0d6cefae09608297991772c5df98fc2ca7bac4b9cef92`
was built from `0bd473d2489ca8f992876d57e990030f00b168d3` and imported
identically on both Strix hosts. Its SPDX and SLSA subjects match the
Linux amd64 runtime. The pinned Qwen manifests passed full GGUF inspection
and were read back from private catalog revision `e03d75c7aa88821c73772f1fb52651e4ed8e143f`.

On host A the 0.6B model appeared by default and both larger model IDs were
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
Gemma loader offloaded all 61 eligible layers, 31 on host A and 30 on host B.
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

The initial host A control used the pinned ROCm image and private catalog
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
It failed ROCm loading on host B and host A with the default load mode and
with mmap, including a one-slot host A test with automatic fitting disabled.

The updated head from `5157283d50c1bb37819969fb0739a4cb0da23a92` passed
40 Linux unit tests and the confined HTTP and HTTPS gateway checks. A
physical ROCm test switched between two different Gemma weight hashes under
separate model IDs and back, passing native SDK checks across all six routes.
Host A then switched port 8000 to this runtime with the original Gemma control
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
Mean RTT was 0.167 ms from host A and 0.542 ms from host B. A fresh two-cable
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

The local appliance archive was copied to the staging host and verified by SHA-256.
GHCR signing and optimized weight publication are pending.

See the [publisher recipes](../catalog/README.md) for the remaining model
generation and qualification work.

## Initial quantization integration

The standard pipeline passed 45 Linux tests. Real-input planning used the
available files at 4,096 context tokens and four slots. The Gemma test used
the BF16 reference. The other entries used the staged controls. The later
matched screen covers MiniMax M3.1 Flash and updates the placement results.

| Model | Pipeline result |
| --- | --- |
| Gemma 4 31B | Both tiers planned. The one-slot native run generated its imatrix, quantized to Q8_0 and wrote a validated candidate manifest. The CPU generation canary passed. Both ROCm load trials returned allocation errors. |
| Inkling 2 Mini | Both tiers planned with the measured control KV layout. |
| Qwen3.8 27B | Both tiers planned with the hybrid attention KV calculation. Earlier ROCm control loads failed on both hosts. |
| Qwen3.8 Flash Next | The six-shard control passed header and inventory checks. Native quantization admission requires a verified KV layout. |

The new Gemma Q8_0 artifact is 32,635,677,120 bytes with SHA-256
`af1cb699af1a7fa6285373bac8b860c6a486320ef6486024e71b65ee9f85795d`.
The structural and CPU checks establish the artifact's basic validity.
GPU serving and held-out quality qualification are pending for this variant.

## Matched model screen

The benchmark and planner changes passed 53 Linux tests. On host A, the
authenticated quick API matrix reused the same prose prompts and a
384-token output cap on the deployed four-slot, 4,096-token Q8_0 cache
profiles. Inkling's unconstrained arm exhausted its output cap without
visible answers on all five warm requests. The arm with a 96-token
reasoning budget completed all five. The benchmark restored Gemma afterward.

| Deployed control | c1 visible first token | c1 decode | c4 median visible first token | c4 wall completion rate | Completed warm streams |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B Q4_K_M | 0.408 s | 11.27 tok/s | 0.967 s | 36.27 tok/s | 5/5 |
| Inkling 2 Mini UD-Q4_K_M, reasoning budget 96 | 3.953 s | 27.96 tok/s | 6.552 s | 62.09 tok/s | 5/5 |

The token rates include reasoning where the model emits it. During the
budgeted screen, host counters advanced by 50 swap-ins, zero swap-outs
and zero OOM kills. These are short serving measurements.

The planner read the real model inputs at the same context, slots and
cache settings.

| Input | Native attention and index KV | Outcome |
| --- | ---: | --- |
| Gemma 4 31B BF16 reference | 2,941,255,680 bytes | Both tiers planned. Three additional ROCm load trials of the Q8_0 derivative failed. |
| Inkling 2 Mini UD-Q4_K_M control | 730,857,472 bytes | Both tiers planned with the measured explicit KV layout. |
| Qwen3.8 27B UD-Q4_K_M control | 570,425,344 bytes | Both tiers planned. Three additional ROCm load trials failed. |
| Qwen3.8 Flash Next Q8_0 control | 267,386,880 bytes | The planner read all six shards from the staging host. The current Q8_0 control needs both nodes, including with lazy lookup. The one-node IQ4_NL and optional lazy Q5_K_M are recipe estimates. |
| MiniMax M3.1 Flash publisher metadata | 1,336,934,400 bytes | The official 48-shard base checkpoint is pinned and staging on the staging host. Full publisher conversion and device testing are pending. |

Flash Next has a further 472,154,112 bytes of recurrent state at these
settings. Its resident Q8_0 weights are estimated at 133,792,284,160
bytes with the lookup table lazy.

The four-node planner accepted the verified Flash Next shard set and
selected Q8_0 under the 440 GiB tier policy. The four-node tier has
planning and manifest-validation coverage. The physical test hosts
provide two GPU nodes.

The Flash Next Q8_0 control completed three authenticated single-stream
requests at 4,096 context tokens and one slot. The median visible first
token arrived in 2.373 s and the three responses generated 90 tokens.
The loopback RPC path used two authenticated SSH forwards. With tensor
split 68:80, host A held 23 repeating layers and host B held 25 plus the
output layer. The loader reported all 49 eligible layers offloaded and
demand-paged the separate 51,880 MiB lookup table.
Native cold loading took 611.7 s in this run.

The canary's first placement check included a trailing comma in device
names and incorrectly rejected the logged split. The corrected parser
verified placement from the archived log. Host samples during loading
already showed 14,121 swap-ins and 19,691 swap-outs on host A, and 163
swap-ins and 12,461 swap-outs on host B, with zero OOM kills. The source
receipt remains failed. This screen establishes two-host inference
coverage, and the clean-run gate remains open.

The checksum-verified MiniMax M3.1 Flash Maya XS IQ1_S control loaded in
299.7 s at 1,024 context tokens with one slot and Q8_0 KV. The 61:61 tensor
split put repeating layers 0–30 on host A and 31–59 plus the output layer on
Host B. The backend reported all 61 eligible layers offloaded. The main
and index cache buffers together occupied approximately 79 MiB.

The native request completed its 48-token decode at 10.59 tok/s and sent
the SSE usage and terminal marker. It spent the entire output cap on
reasoning and produced an empty visible answer, so the canary failed.
Through cleanup, host A recorded 33 swap-ins and 187 swap-outs, and host B
recorded 9 swap-ins and 143 swap-outs. Both recorded zero OOM kills. The
existing host A service passed its authenticated check after cleanup. The
original receipt SHA-256 is
`9c9724d6d6afca93bcec8532d40940c2ead5b01ca0e297bd73712e5ab7fa64de`.

The two-host stock control replay used the same 1,024-token context,
one slot and 61:61 split, with a 256-token output cap and a 96-token
reasoning budget. All 61 eligible layers offloaded, with 31 on host A and
30 on host B including the output layer. An authenticated stream returned
visible text at 7.385 s and completed in 10.815 s with 85 reported
completion tokens, a `stop` finish and `[DONE]`. The anonymous model
list request returned 401. Through cleanup, host A recorded 12,217
swap-ins and 15,824 swap-outs. Host B recorded 16 swap-ins and no
swap-outs. Neither host recorded an OOM kill. The incumbent API passed
its authenticated check after cleanup. This is a single stock correctness
canary. The clean full-matrix gate remains open. The receipt SHA-256 is
`ac891a76f9a095d36845af3b663a88072fa8c5c704b6685f32c7b4ba29361d3f`.

### Candidate weights and alternate backends

The private model catalog published the Gemma 4 31B publisher rebuild and
Qwen3.8 27B solver at revision `6a448524dc9ee5c90e917194be069652cfe958c8`.
Both published weight SHA-256 digests matched the local artifacts. All
three manifests matched the verified local bytes. The one-node manifest
lists both profiles as candidates and retains `gemma-4-31b` as its default.
[Private catalog revision](https://huggingface.co/han-minhee/halo-models/tree/6a448524dc9ee5c90e917194be069652cfe958c8)

The Gemma publisher conversion and its checksum-verified importance matrix
produced two smaller variants. Both passed native GGUF inspection and
one-node candidate manifest validation at the 4,096-token, four-slot
settings.

| Gemma candidate | File size | Reduction from the live Q4_K_M |
| --- | ---: | ---: |
| Q4_K_S | 17,763,166,656 bytes | 3.06% |
| IQ4_NL | 17,651,001,792 bytes | 3.67% |

The paired ROCm comparison completed two trials per arm in opposite
order, with three repetitions per workload. All trials offloaded all
61 layers. Rates are medians across six repetitions, in tokens per second.

| Gemma quantization | Prefill 64 | Prefill 512 | Decode 16 | Decode 64 |
| --- | ---: | ---: | ---: | ---: |
| Live Q4_K_M | 196.57 | 290.42 | 3.92 | 3.77 |
| Calibrated Q4_K_S | 214.49 | 297.42 | 3.91 | 3.90 |
| Calibrated IQ4_NL | 178.86 | 259.95 | 3.94 | 3.93 |

The paired window recorded 155 swap-ins, 239 swap-outs and zero OOM kills.
The subsequent held-out run passed 158 of 164 HumanEval tasks, against
162 for the control. The 2.44 percentage-point loss exceeded the
two-point gate. Both models passed all nine JSON and retrieval
checks. The held-out run recorded 1,006 swap-ins, no swap-outs and no OOM
kills. Q4_K_M remains the serving control.

The Q4_K_S candidate changed the stored formats of 56 tensors relative to
the incumbent. It lowered the format of 25 attention value projections
and 30 feed-forward down projections, and raised the token embeddings to
Q6_K. Dry quantization from the publisher BF16 reference with
`catalog/gemma-4-31b-control.types` and the pinned importance matrix
matched all 833 incumbent tensor formats. Its predicted tensor payload was
17,459.77 MiB. This is the format-matched control for testing the effect
of rebuilding from the verified publisher reference.

The rebuild produced a validated 18,323,732,928-byte candidate with
SHA-256 `48e5ac96f9e153ed4462ed7954439d462dc253e2fcb921107a3e0522260e94ff`.
The completed GGUF matched all 833 incumbent tensor shapes and
formats. It remains a candidate until held-out and serving checks finish.

The isolated rebuild completed five authenticated ROCm streams with all
61 layers offloaded. At concurrency one the first visible token arrived
in 0.403 s and decode measured 11.24 tok/s. At concurrency four the
median first visible token arrived in 0.972 s and aggregate output
measured 33.75 tok/s. This quick screen used four 4,096-token slots,
Q8_0 KV and a 192-token output cap. It recorded 70 swap-ins, four
swap-outs and no OOM kills. The live Q4_K_M service remained online.

On host A the publisher rebuild passed 160 of 164 HumanEval tasks while
the incumbent passed 162. The 1.22 percentage-point loss was within the
two-point gate. Both passed all nine JSON and retrieval canaries. The
rebuild used all 61 ROCm layers and recorded 541 swap-ins, zero swap-outs
and zero OOM kills. The service still returned its three authenticated
profiles after cleanup.

The separate matched perplexity comparison used 32 chunks of 512 tokens
per language and per arm, Q8_0 KV and all 61 layers on ROCm. The rebuild
scored 12,123.23 versus 13,171.02 in English and 483.08 versus 509.08 in
Korean. These are relative reductions of 7.96% and 5.11%, respectively.
The English corpus still produced unusually high absolute values.
Together with the coding and canary results, these comparisons passed
the held-out quality gate. This measurement window recorded 2,512
swap-ins, 3,505 swap-outs and zero OOM kills. Clean-run qualification
remains open.

The isolated publisher rebuild completed all 105 authenticated streams
across 15 standard cells on host A. It used four 4,096-token slots, Q8_0
KV, a 384-token output cap, and the exact local `f6e9130` runtime.
The loader offloaded 61/61 layers and allocated a 17,459.85 MiB ROCm0
weight buffer.

| Workload | C1 median first visible token (s) | C4 median first visible token (s) | C4 aggregate output (tok/s) |
| --- | ---: | ---: | ---: |
| Prose | 0.340 | 1.138 | 13.33 |
| Code | 0.669 | 1.185 | 14.06 |
| Structured output | 0.753 | 1.315 | 12.28 |
| Korean | 0.729 | 1.422 | 13.82 |
| Context retrieval | 4.770 | 19.637 | 2.82 |

Host counters recorded 845 swap-ins, eight swap-outs, and zero OOM
kills through cleanup. GTT returned to its starting level. The cleanup
wrapper rejected the presence of a separate transport sidecar.
Independent verification checked all streams, the removal of the test
container, and the authenticated health of the same live appliance.
The matrix SHA-256 is
`6501b73cad7b5e06d953782a0b1c760d6f0d985c8ed832c7aeb65293d7efab65`.

A stock Q4_K_M replay on the same host and runtime completed all 105
streams. The comparator matched all 15 cells by prompt hash, concurrency,
and serving profile. The publisher rebuild reduced median time to first
visible token in 13 of 15 cells and increased aggregate output rate in
13 of 15. The median cell changes were 1.39% lower first-token latency
and 0.89% higher output rate. At concurrency two, context retrieval fell
from 2.48 to 2.06 tok/s. Some prose and Korean responses emitted different
numbers of tokens between arms.

| Workload at concurrency four | Stock first visible token (s) | Rebuild first visible token (s) | Stock aggregate output (tok/s) | Rebuild aggregate output (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Prose | 1.393 | 1.138 | 12.88 | 13.33 |
| Code | 1.193 | 1.185 | 14.04 | 14.06 |
| Structured output | 1.509 | 1.315 | 12.16 | 12.28 |
| Korean | 1.448 | 1.422 | 13.43 | 13.82 |
| Context retrieval | 19.914 | 19.637 | 2.79 | 2.82 |

The stock run recorded 2,598 swap-ins, 3,902 swap-outs, and zero
OOM kills. By service readiness it had already recorded 2,574 of those
swap-ins and all of the swap-outs. The paired run qualifies streaming
performance and leaves the zero-swap gate open. The matched comparison
SHA-256 is `a9671ecb30e63070e47f3a7ce9568f7b61ce262df70da4d82d2ddf4f4613ac87`.

A repeat of the publisher rebuild used a 56 GiB container memory limit
and disabled container swap. All 105 streams completed with 61/61
layers on ROCm. The cgroup peaked at 17.00 GiB of accounted memory and
recorded zero container swap and zero OOM events. GPU GTT returned to
its starting level, and the live appliance still returned HTTP 200.

Across the same 15 cells, relative to the unrestricted rebuild, the
median cell change was 0.89% higher first-token latency and 0.30% lower
aggregate output rate. The host recorded 295 swap-ins, 746 swap-outs,
and zero OOM kills through cleanup. Of these, 266 swap-ins and 735
swap-outs occurred before readiness. The container cap passed its own
resource checks. The zero-host-swap gate remains open.
The capped comparison SHA-256 is
`6634cdd403c6295e67c8a054c3588b72eba44e3b84d2298eaa7220844cfd36eb`.

The incumbent Q4_K_M reproduced unusually high absolute perplexity in
two 512-token chunks per language. These diagnostics used the same
checksum-verified corpora and llama.cpp revision `1715275`.

| Diagnostic backend and KV precision | English perplexity | Korean perplexity |
| --- | ---: | ---: |
| CPU, F16 | 17,146.50 | 865.32 |
| ROCm, F16 | 15,104.50 | 768.17 |
| ROCm, Q8_0 | 14,648.96 | 725.22 |

A separate measurement used the ROCm F16 path and scored the first
English chunk's 255 held-out positions directly from the model logits.
It obtained 9,330.465085 against the tool's 9,330.4650, with all 61 layers
offloaded. A CPU-only tokenizer comparison against the locked publisher
matched all 512 input IDs, including the 255 scored labels, after applying
the evaluator's explicit BOS token. The same 255 labels produced
perplexity 8,984.69 for publisher BF16 and 9,330.47 for Q4_K_M, with F16 KV
and all 61 layers on ROCm in both lanes. The two lanes agreed on the
highest-scoring token at 217 positions. The high absolute perplexity is
present in both weight formats under this GGUF runtime. The diagnostic
recorded 27,230 swap-ins, 90,231 swap-outs and no OOM kills. Perplexity
qualification remains open.

The rebuilt Q4 control scored 5,241.74 on the same 255 fixed labels and
offloaded all 61 layers. That result improves on the incumbent in this
fixture. The abbreviated run recorded 10,040 swap-ins, 16,107 swap-outs
and no OOM kills. A CPU forward on the original publisher safetensors
using native Transformers scored 8,933.65 on the same labels. The
publisher CPU and GGUF BF16 runs agreed on the highest-scoring token at
240 of 255 positions. This independent execution also reproduced the
high raw-fixture perplexity. It recorded 659 swap-ins, 766 swap-outs,
and no OOM kills. These are bounded comparisons, and a broader held-out
check remains necessary.

Host B completed the native Qwen 27B control with zero ROCm weight layers
and with its output layer on ROCm. The latter log confirmed 1 of 66 GPU
layers and 994.65 MiB of ROCm weight buffers. Full GPU loading remains
unqualified. The small diagnostic runs recorded swap traffic.

The pinned Qwen 27B publisher checkpoint converted to a 54,657,728,704-byte
BF16 GGUF with SHA-256
`ef0a31617483c41be447d5f4040db04db54d2aab4a9489f064daff2b4aa7d93c`.
The optimizer dry plan accepted an 18 GiB output target with the catalog's
Qwen tensor rules and 570,425,344 bytes of KV at four 4,096-token slots.
The exact gfx1151 runtime completed 253 calibration chunks of 512 tokens
on the publisher-derived model with 25 of 66 layers offloaded during
calibration. The resulting solver candidate has 19,326,943,616 bytes and
SHA-256 `e70fe83d4f1a1af659543e42e774199c34c5cc6924b0419201ccd9378628e1ee`.
It passed the GGUF and one-node manifest checks with 409,216 bytes below
the 18 GiB file limit. The fixed Q4_K_S profile reused the identical
importance matrix and passed the same checks at 19,275,764,096 bytes and
SHA-256 `cb07e709a1c215eaaa55c8d4ec8c0982fb185d2413fd6b5ffd163f277b6bbeb3`.
The matched ROCm inference runs are pending.

The Inkling publisher conversion produced a 52,226,509,568-byte GGUF with
SHA-256 `5b93a91df892051e878cd84e6bf8f13a528f4db04a5a20b534ca239cc1702cff`.
Its 704 tensors comprise 478 F32 and 226 BF16 tensors. The optimizer uses
these payload types for the requantization check because the converter
retains the source file type in the header. Its Q8_0 dry plan accepted
730,857,472 bytes of KV at four 4,096-token slots.
Calibration completed 289 chunks of 512 tokens, with 25 of 49 layers
offloaded during calibration. The Q8_0 candidate with IQ4_NL experts
has 17,627,940,832 bytes and SHA-256
`019157a5bbbe74746d03a1b49d916934901114b8c0d66ee44b25048c20c6db21`.
The fixed-profile candidate uses Q4_K gate/up experts and IQ4_NL down
experts. It reused the identical importance matrix, has the same number
of bytes and has SHA-256
`aeec64d681b34d11d5676cde1f6ad42dc803ddf39dfa8a7d578187528b5f9cc7`.
Both candidates passed GGUF and manifest checks.

The two Qwen 27B and two Inkling artifacts each reached native server
readiness on host B on the exact gfx1151 image. All trials used Flash
Attention, four 4,096-token slots and Q8_0 K and V. The strict harness
stopped each run on host-wide swap activity before recording completed
benchmark cells.

| Candidate | ROCm layers | Swap-ins | Swap-outs | OOM kills |
| --- | ---: | ---: | ---: | ---: |
| Qwen 27B solver | 66/66 | 27 | 0 | 0 |
| Qwen 27B fixed Q4_K_S | 66/66 | 174 | 3 | 0 |
| Inkling Q8_0 with IQ4_NL experts | 49/49 | 8 | 0 | 0 |
| Inkling Q8_0 with Q4_K gate/up and IQ4_NL down experts | 49/49 | 10 | 0 | 0 |

The separate swap diagnostics kept measuring after the swap counter
changed and maintained native placement and memory admission checks.
Both initial Inkling trials spent the entire 192-token cap on reasoning.
The matched Inkling reruns set a 96-token reasoning budget inside that cap.
Each arm below completed one concurrency-one and four concurrency-four
requests using the same prose prompts within each model.

| Candidate | C1 first visible token (s) | C1 decode (tok/s) | C4 median first visible token (s) | C4 aggregate output (tok/s) | Swap-ins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 27B solver | 0.315 | 11.22 | 0.658 | 35.92 | 146 |
| Qwen 27B fixed Q4_K_S | 0.324 | 11.29 | 0.667 | 34.85 | 15 |
| Inkling Q8_0 with IQ4_NL experts | 4.157 | 26.20 | 6.520 | 62.82 | 4 |
| Inkling Q8_0 with Q4_K gate/up and IQ4_NL down experts | 4.183 | 26.12 | 6.685 | 61.75 | 326 |

No measured arm recorded swap-outs or OOM kills. The decode and aggregate
output rates include reasoning tokens for Inkling. These single-repeat
diagnostics establish visible native streaming. Clean-run qualification
remains open.

Each Qwen recipe completed all 105 requests across 15 cells on host B.
The comparison checked the exact prompt hashes, request order, four
4,096-token slots, and Q8_0 KV. The first fixed-recipe attempt stopped
when a separate CPU test container triggered the host exclusivity check.
The completed replay supplied the fixed-recipe results below.

| Concurrency-four workload | Solver median first visible token (s) | Fixed median first visible token (s) | Solver aggregate (tok/s) | Fixed aggregate (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Prose | 0.791 | 0.832 | 22.37 | 17.60 |
| Code | 0.921 | 0.908 | 16.22 | 13.96 |
| Structured output | 1.094 | 1.099 | 15.03 | 12.84 |
| Korean | 0.884 | 0.960 | 14.01 | 14.04 |
| Context retrieval | 12.535 | 12.914 | 4.00 | 3.84 |

The host recorded 3,901 swap-ins for the solver and 92 for the fixed
recipe. Both measurements recorded zero swap-outs and OOM kills. Both
failed the zero-swap gate. The solver led in aggregate throughput on four
workloads in this pair. The fixed recipe used 51,179,520 fewer bytes on
disk. The held-out comparison and strict solver replay below report the
later correctness and pressure results.

A strict Qwen solver replay stopped at cold start after one host-wide
swap-in. The candidate and Docker service swap counters stayed fixed
during that interval. The replay ended before completing a measured
stream. It retained the host-wide zero-swap requirement.

A subsequent observed strict replay completed one concurrency-one and
four concurrency-four prose streams. All 66 layers ran on ROCm with four
4,096-token slots, Q8_0 KV, and a 192-token output cap. The median visible
first-token latency was 0.317 s at concurrency one and 0.700 s at
concurrency four. Aggregate output at concurrency four was 17.23 tok/s.
Host swap-in, swap-out, and OOM counters stayed fixed through cleanup.
The observer recorded startup and cleanup independently of the timed
requests.

A cache-off solver run on host B disabled the 8,192 MiB host prompt
cache with `--cache-ram 0`. It used four 4,096-token slots, Q8_0 KV and
the 192-token cap. The runner waited for 90 consecutive seconds of
quiet admission after verifying the weight. All 66 layers loaded on
ROCm. Nine prose streams finished across the concurrency-one and
concurrency-two cells before one host swap-in stopped the run in the
concurrency-four cell. At that point the candidate and Docker service
swap counters were unchanged. The two completed cells reached aggregate
rates of 11.09 and 20.12 tok/s. The candidate was removed, GTT returned
to its starting value and the incumbent passed its authenticated check.
The run failed the host-wide zero-swap gate. The result SHA-256 is
`7680555d65276efad4d5053fbe53c6049e8842c9063bcd4a023ce763c29614c8`.

A third cache-off run passed weight verification and 91 seconds of quiet
admission. Its final cold check recorded 27.08 GB of free memory and no
memory or I/O pressure. One host swap-in stopped the run during container
startup, before the model reported ready. The cgroup samples attribute the
4 KiB page-in to `containerd.service`. Candidate and Docker daemon swap
counters stayed fixed. The candidate was removed, GTT returned to its
starting value, and the incumbent returned authenticated HTTP 200. The
result SHA-256 is
`01ba22682aabd692e0f4ae1041581cfe5ff950c0bcf4a1933b756d1fff2d1abc`.

The next strict run used the pinned `7212e0efeb355` appliance's native
llama.cpp server on host B. The runner verified the 19,326,943,616-byte
solver with direct I/O in 18.11 seconds inside the measured window.
All 66 layers loaded on ROCm0 with Flash Attention, four 4,096-token
slots, Q8_0 K and V, and the host prompt cache disabled. All 105
authenticated streams completed across 15 cells at concurrency one,
two, and four with a 192-token output cap.

| Workload | C1 median first visible token (s) | C1 aggregate (tok/s) | C4 median first visible token (s) | C4 aggregate (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Prose | 0.29 | 11.10 | 0.70 | 29.65 |
| Code | 0.39 | 6.92 | 0.98 | 17.63 |
| Structured output | 0.46 | 4.49 | 0.88 | 16.24 |
| Korean | 0.49 | 4.80 | 0.94 | 14.38 |
| Context retrieval | 3.15 | 2.90 | 12.14 | 3.93 |

Host B recorded zero host swap-ins, swap-outs, and OOM kills from before
weight verification through candidate removal. GTT returned to its
starting value and the host A incumbent returned authenticated HTTP 200
after cleanup with the same container and model roster. The run used an
isolated native server and its own authentication. The catalog solver's
Lemonade gateway path remains a separate acceptance item. The result
SHA-256 is `5bee669466784c7b75ffd9dd7ff9aeab883c82ad59c04964d5ef62fd602650c1`.

The stock Qwen 27B UD-Q4_K_M control passed 155 of 164 HumanEval tasks
and all nine functional canaries on host B, with all 66 layers on ROCm.
The run retained 137 results from a checksum-verified prefix and
generated the remaining 27. Two resumed streams had buffered UTF-8
with fewer emitted token IDs than generated tokens. The evaluator used
the complete visible text. The resumed window recorded four swap-ins,
zero swap-outs and no OOM kills. This provides the coding baseline for
the two calibrated recipes. The result receipt SHA-256 is
`9a81f082c7ce5f8acc34696d6b4ef3bcad56992d6e96ee7bdc6b0323f8396601`.

The publisher-calibrated solver passed 157 of the same 164 tasks and all
nine canaries. It passed every task the control passed and two additional
tasks. Both used the same evaluator image and offloaded all 66 layers.
The solver's 19,326,943,616-byte GGUF has SHA-256
`e70fe83d4f1a1af659543e42e774199c34c5cc6924b0419201ccd9378628e1ee`.
The held-out window recorded 3,841 swap-ins, zero swap-outs, and no OOM
kills. The result receipt SHA-256 is
`1021ab63b0bbf5b791cc15e1ce61fed182a190d760f466b6cce719ce0b0a6eb2`.

The calibrated fixed recipe passed 155 of the same 164 tasks and all nine
canaries. The fixed recipe and stock control each solved one task that
the other missed. The solver passed every task the fixed recipe passed
and two additional tasks. The 19,275,764,096-byte fixed GGUF has SHA-256
`cb07e709a1c215eaaa55c8d4ec8c0982fb185d2413fd6b5ffd163f277b6bbeb3`.
All 66 layers ran on ROCm. The held-out window recorded 82 swap-ins, zero
swap-outs, and no OOM kills. The result receipt SHA-256 is
`5f0dfc6864b33f70ed192bb24faeb392e51f95ebd46663b443ac311481035224`.

Both Inkling expert recipes also completed 105 authenticated streams
across 15 matched cells on host B. The comparison checked the prompt
hashes and request order. Both arms offloaded 49/49 layers to ROCm using
four 4,096-token slots, Q8_0 KV, Flash Attention, a 384-token output cap
and a 96-token reasoning budget.

| Concurrency-four workload | IQ4_NL median first visible token (s) | Mixed Q4_K and IQ4_NL median first visible token (s) | IQ4_NL aggregate (tok/s) | Mixed Q4_K and IQ4_NL aggregate (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Prose | 5.968 | 6.238 | 65.42 | 63.15 |
| Code | 5.860 | 6.055 | 66.97 | 65.29 |
| Structured output | 4.860 | 5.032 | 68.16 | 65.22 |
| Korean | 6.092 | 6.172 | 68.32 | 66.16 |
| Context retrieval | 17.257 | 19.134 | 22.06 | 20.28 |

The IQ4_NL expert recipe had lower visible first-token latency and
higher aggregate throughput in all five concurrency-four workloads.
Aggregate output includes reasoning tokens. The IQ4_NL run recorded
151 host swap-ins and the mixed recipe recorded 223. Both recorded zero
swap-outs and zero OOM kills. Both failed the zero-swap gate.
The matched held-out HumanEval comparison on host B used the same 164
prompts, evaluator, model-serving arguments and ROCm appliance image. All
49 layers offloaded on every arm. The control used the complete coding
checkpoint from its earlier run with the same configuration. It reran the
canaries for this comparison.

| Inkling weights | HumanEval passes | Functional canaries | Host swap-ins | Host swap-outs |
| --- | ---: | ---: | ---: | ---: |
| UD-Q4_K_M control | 114/164 | 6/9 | 0 | 21 |
| Q8_0 with IQ4_NL experts | 103/164 | 6/9 | 9 | 67 |
| Q8_0 with Q4_K gate/up and IQ4_NL down experts | 100/164 | 6/9 | 3 | 33 |

Every arm passed all six context-retrieval canaries and failed all three
strict JSON canaries. The calibrated recipes trailed the control by
6.71 and 8.54 percentage points on HumanEval, outside the allowed
two-point loss. Keep the stock control. All three arms recorded host swap
activity and zero OOM kills. The fixed recipe result receipt SHA-256 is
`96cc0ac38bd3aa76f23a7053fdf232aac178e0f3e47d058ae74efbd507bca584`.

A repeat with explicit `reasoning_effort=none` returned 6/9 canaries for
each arm. Every strict JSON reply ended with the expected object after
unmarked reasoning text, so its full response failed JSON parsing. All
18 retrieval requests passed. The stock and publisher arms recorded
zero swap and OOM deltas during this replay. The fixed arm recorded
22 swap-outs and zero swap-ins or OOM kills. The stock canary report
SHA-256 is
`fc0269218e630796e2cd09ea4c8f7b23a93401b7c3792d0ecbd5c65f12ebc158`.

A separate isolated host B check requested `response_format.type=json_schema`
on authenticated `/v1/chat/completions` with the stock weights. It kept
the same prompt, seed 1234, temperature zero and 128-token cap.
It explicitly requested `reasoning_effort=none`. The
schema required a string name, a Boolean enabled flag and an array of
exactly two integer ports. One buffered reply and two SSE replies
returned the expected JSON values as the entire visible content. All
three finished with `stop` and reported 118 completion tokens. The
streaming replies included usage and `[DONE]`. Tagged reasoning
appeared in a separate field. The schema probe verifies compatibility
for this request. The plain-prompt score remains 6/9. The isolated
run recorded 57 swap-ins, 21 swap-outs and zero OOM kills, and verified
removal of its container, listener and cache clone. The probe receipt
SHA-256 is
`c24dec0774cef5154dd6bd925a9d9196dbba5ce4b22c13fa7711864f2c498ee7`.

Native quantizer dry runs in the exact gfx1151 appliance measured these
tensor payload sizes. The Flash Next runs used the control's tensor
inventory. The Qwen 27B and Inkling runs used publisher-derived GGUFs.

| Model and trial | Planned tensor payload | Planned GPU-resident weight payload |
| --- | ---: | ---: |
| Qwen 27B Q4_K_S, Q8_0 Q/K/V and SSM, Q5_K attention output | 18,372.32 MiB | 18,372.32 MiB |
| Qwen 27B Q4_K_S, original Q8_0 attention and SSM rules | 18,563.57 MiB | 18,563.57 MiB |
| Inkling Q8_0 with Q4_K gate/up and IQ4_NL down experts, layers 0–19 | 16,799.89 MiB | 16,799.89 MiB |
| Inkling Q8_0 with IQ4_NL experts for layers 0–19 | 16,799.89 MiB | 16,799.89 MiB |
| Flash Next Q4_K_S with Q4_0 lookup table | 102,300.22 MiB | 74,834.27 MiB |
| Flash Next IQ4_NL with Q4_0 lookup table | 98,062.33 MiB | 70,596.38 MiB |

The first Qwen trial fits the 18 GiB target on tensor payload size.
Verify serialized size and hardware behavior on the actual candidate.
Pure Q4_K experts in Inkling caused 20 shape-driven substitutions to
Q5_0 at the 1,152-wide down projections and raised size to 17,609.89 MiB.
The mixed recipe explicitly keeps those projections at IQ4_NL.
Flash Next estimates assume native lazy placement of the 27,465.95 MiB
Q4_0 lookup table. Its Q4_K_S estimate required 146 tensor format
substitutions for shapes, compared with seven for IQ4_NL. Both variants
still need publisher-derived weights and a physical run.

The alternate ROCm NF4 canary on host B completed an authenticated chat
request and a 22-token stream in an isolated container. First visible
output arrived in 0.689 s and decode measured 10.27 tok/s on that stream.
The initial backend reached readiness in 126.51 s. Anonymous requests
returned 401. Host counters recorded one swap-in, 36 swap-outs and zero
OOM kills. The fixture kept its generated libraries in a private
executable tmpfs.

The image's bundled OpenAI SDK returned 500 on Responses. A hash-pinned
OpenAI 2.38.0 overlay then passed Chat Completions, Completions, Responses
and Messages, each with a non-streaming response and a stream through
its terminal event. The OpenAI and Anthropic SDK checks used single-turn
stateless text. Anonymous model listing returned 401 and the backend
became ready in 123.20 s. The isolated container had a read-only root
and only a loopback interface. GTT returned to its starting level after
cleanup. Host counters recorded 85 swap-ins, zero swap-outs and zero
OOM kills. The alternate backend remains outside the appliance.

The standard matrix on host A completed 105 authenticated streams per
model across prose, code, JSON, Korean and context retrieval at
concurrency one, two and four. It used a 384-token output cap and
Inkling's 96-token reasoning budget.

| Standard prose control | c1 visible first token | c1 median decode | c4 median visible first token | c4 wall completion rate |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 31B Q4_K_M | 0.449 s | 3.88 tok/s | 1.565 s | 13.03 tok/s |
| Inkling 2 Mini UD-Q4_K_M | 7.706 s | 14.12 tok/s | 10.658 s | 32.46 tok/s |

Context retrieval at concurrency four completed at 2.74 tok/s for Gemma
and 14.57 tok/s for Inkling. The full window recorded 22,868 swap-ins,
17,207 swap-outs and zero OOM kills. Gemma was restored afterward.
The earlier quick screen used a shorter measurement window. The
standard matrix measures serving and streaming. Held-out correctness
and the zero-swap release gate use separate evidence.

MiniMax M3.1 Flash is the fifth candidate. Its sparse-attention planner
includes the main GQA cache and both allocated MSA index tensors. The
table reports tensor payload from the SHA-verified publisher configuration.
HIP buffer padding and rotation matrices consume additional runtime memory.
The current text campaign uses the base model without the separate DSpark
draft. On the staging host, a CPU fixture from the first SHA-verified publisher
shard exercised the pinned converter's NVFP4 and MXFP8 paths. One packed
expert block preserved all 64 weight codes and four scale bytes. One
dense block matched the expected 32 F32 values after E8M0 scaling. The
fixture covers those conversion primitives. The locked MiniMax index
contains 171 complete groups of 128 experts. Each group and its three
scale inputs are in the same source shard. The disk-backed converter
produced five byte-identical files in a split writer fixture. A real
128-expert group from a verified publisher shard produced three valid
GGUF files and checked 256 reciprocal weight and input scales. The
isolated CPU process peaked at 6.66 GiB under its enforced 14 GiB
memory cap with swap disabled. Full checkpoint conversion and inference
remain pending.

A separate CPU fixture quantized synthetic MiniMax NVFP4 expert weights
to Q3_K_M and verified byte-for-byte preservation of the external weight
and input scales. Its output had 16.3% normalized root-mean-square error
with the scales applied once, 60.7% with the scales omitted, and 114.1%
with the scales applied twice. This measured scale handling on the fixture.
The receipt SHA-256 is
`6bd3dd0ddac059f6ca6a53eadb3b6ef448cdc327cb3f93ed191024363c6b247b`.

### Transactional USB4 RPC

At usb4-rdma revision `9ff81f6cd0cbd0d3580e2c2784565b7d3d296db0`,
the Linux relay test passed a fragmented 2 MiB echo, a 35-second idle
period, peer closure, incompatible bootstrap rejection from both sides,
and the private peer allowlist. Both upstream and Halo GGML fixtures
loaded tensors concurrently and executed a real graph after 35 seconds
idle. Each fixture compared payload counters across the two emulated
peers. The Linux Rust workspace and native io_uring tests passed. The
readiness backend also passed a ConfigFS profile test covering
`busy_poll=0` and moderation `8192`, as configured on the two Strix hosts.

Those results cover Linux emulation and the native io_uring completion
path. The physical runs above used an earlier revision.

The appliance and relay fixture share the usb4-rdma pin in
`appliance/backend-pins.env`. The registered-receive update at
`436acdb19c67600585b74ef963fef4b035a00f85` adds a relay check that a competing
call times out during the 35-second idle period and that the connection
still completes its next transfer. The Linux Rust workspace passed 49 tests
and the native io_uring checks passed both cases. The upstream and Halo
GGML RPC fixtures each passed concurrent tensor loading and graph execution
after 35 seconds idle in Linux emulation, with matching transmit and
receive payload counts across the peers. The RDMA-only daemon bandwidth
suite passed 12 cases in each emulated topology. It covered one-sided
reads, one-sided writes, and full-duplex transfers from 64 KiB to 16 MiB
with CRC checks and matching per-link payload counts across the peers.

On host A and host B the same revision passed a fragmented echo after 35
seconds idle on each physical cable and on the bond. The matched RDMA-only
bandwidth profile passed all 12 CRC-verified cases in each of those
three configurations. It used one stream per cable and a 64 MiB target
per direction per test point.

| Physical topology | 16 MiB write (Gbit/s) | 16 MiB read (Gbit/s) | 16 MiB full duplex, aggregate (Gbit/s) |
| --- | ---: | ---: | ---: |
| Cable 0 | 9.59 | 8.30 | 10.04 |
| Cable 1 | 9.64 | 8.44 | 11.69 |
| Two-cable bond | 19.33 | 17.13 | 11.86 |

The bond carried 256 MiB per direction on each cable, with exact peer
counter matches. At 16 MiB it roughly doubled one-sided write and read
goodput over the faster cable. Full-duplex goodput at that size rose from
11.69 to 11.86 Gbit/s. All six scoped test processes and listener sets
cleared, and the authenticated live API returned 200 after each run.
The bonded bandwidth report SHA-256 is
`5dbd3a1697ec07b0850f2020121e2430a615b8ee39268441c9b2825e2b3d7735`.
One-cable and two-cable bonded inference used appliance source
`9ee5c5efca57`, usb4-rdma `436acdb`, the stock Gemma 4 31B profile,
Q8_0 KV, four 4,096-token slots and an 81:87 split. Each topology
completed five authenticated streams with the same prompt and 192
completion tokens per stream. Both GPU hosts showed native placement.

| Topology | C1 first visible token (s) | C1 decode (tok/s) | C4 median first visible token (s) | C4 aggregate (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| One cable | 0.553 | 10.71 | 1.252 | 32.34 |
| Two-cable bond | 0.536 | 10.74 | 1.215 | 32.35 |

The peers matched 9,639,219,784 head-to-worker bytes and 1,114,779,213
worker-to-head bytes in each topology. The bond split head-to-worker
payload across the two cables at 4,822,526,485 and 4,816,693,299 bytes,
with reverse traffic of 562,582,384 and 552,196,829 bytes. On the one-cable
run the head recorded 681 swap-ins and 3,249 swap-outs and the worker
recorded one swap-out. On the bonded run the head recorded 131 swap-ins
and 942 swap-outs and the worker recorded no swap. One-second host
samples placed 537 of the bonded head's swap-outs during loading and the
remaining 405 at the start of the first request. Both topologies
recorded zero OOM kills and verified scope cleanup plus incumbent API
health. These runs establish inference over both physical topologies.
Both failed the zero-swap qualification gate.

The usb4-rdma update `bcb6478` stops the benchmark CLI's duplex
timer after both write loops complete. CRC verification and exact
payload counting are still required. The physical duplex numbers
above include the responder's CRC time. The new CLI passed 12 cells
each in one-link and bonded Linux emulation, plus 12 each with an older
client and an older responder. The rebuilt RPC library has the same
SHA-256 as the previous build.

The physical `bcb6478` CLI completed all 12 cells on one cable and on
the bond. Both peers used the same verified binary. The profile used
one stream per cable and 64 MiB per size and direction. Every duplex
cell reported `transfer_completion`, passed CRC verification and
matched the peer payload counts.

| Physical topology | 16 MiB write (Gbit/s) | 16 MiB read (Gbit/s) | 16 MiB full duplex, aggregate (Gbit/s) |
| --- | ---: | ---: | ---: |
| Cable 0 | 9.64 | 8.14 | 8.60 |
| Two-cable bond | 20.64 | 16.32 | 11.77 |

Both single-cable daemons exited zero. The bonded worker exited 1
during cleanup with a closed-link report while local stop was
requested. The strict zero-exit check failed for that run. Both runs
verified that the scoped owners and listeners were gone and the
incumbent API returned authenticated HTTP 200. The 12-cell bonded
bandwidth report SHA-256 is
`90473026047637505ad60783af4368e93252017abfeb301f014b1947b031d4a4`.

USB4 revision `7812c9b` added an opt-in shutdown handshake
over a private supervisor descriptor. In the physical bond replay, both
daemons acknowledged the stop before either was released. Both daemons
and both supervisors exited zero. All 12 cells passed CRC and exact
per-cable peer counter checks. At 16 MiB the bond measured 19.11 Gbit/s
write, 16.85 Gbit/s read, and 11.49 Gbit/s aggregate duplex. The scope's
processes and listeners cleared, the worker reservation was released,
and the incumbent API returned authenticated HTTP 200. The bandwidth
report SHA-256 is
`e3c973d41853dfc9a023c7577719f7b7b2d851e55a629784ac32f87410a00350`.

The appliance-side control bridge also exercised the exact `7812c9b`
daemon in Linux software emulation. Both daemons acknowledged before
release and exited zero with one or two links. Closing the supervisor's
control descriptors after both acknowledgments caused both daemons to
exit 1 with a control-closed error.

The local ROCm appliance built from `0d169594c136` produced OCI index
`sha256:7e01ce4d534f89fd1b8e37b649656850a5ce4ee50e40d68c86472620ba2f64bc`.
The archive SHA-256 is
`d11915535521834f33ad96803a299a17c7604fe4672d4f95f71aa1980bd7140a`.
It verified with SPDX and SLSA attestations and was imported by exact
index on host B and host A. The device-free build passed the linkage
check and the non-root HTTP and HTTPS authentication, API routing, and
unbuffered SSE tests with embeddings enabled and disabled. It embedded
zero UI assets. The build host recorded 13 swap-ins, zero swap-outs,
and zero OOM kills.

The exact-image fixture passed on both hosts. The application saw its
fabric mount read-only and had no access to the sidecar control path.
Both emulated daemons acknowledged before a delayed release and exited
zero on one and two links. Both exited nonzero on unexpected control
EOF. Both isolated container sets were removed, and the host A
incumbent kept the same process identity.

A physical one-cable replay on that image completed five authenticated
Gemma 4 31B IT streams at 192 completion tokens each. It used the stock
Q4_K_M profile, Q8_0 KV, four 4,096-token slots, and an 81:87 GPU
split. The runtime reported per-process GTT residency on both hosts.
The direct transport reported matching peer totals of 9,639,219,784
bytes from head to worker and 1,114,779,213 in reverse.

| C1 first visible token (s) | C1 decode (tok/s) | C4 median first visible token (s) | C4 aggregate (tok/s) |
| ---: | ---: | ---: | ---: |
| 0.547 | 10.70 | 1.238 | 32.51 |

The replay failed strict qualification. Host swap-in and swap-out
deltas were 16 and 60 on the head and 1 and 1 on the worker. Both
recorded zero OOM kills. After the streams finished, the benchmark
controller failed inside the placement check and invoked its fallback
cleanup. Both fabric daemons exited 1. A later audit confirmed the
scoped containers and listeners were gone and the incumbent API returned
authenticated HTTP 200. Strict one-cable and bonded inference on this
image and signed GHCR publication remain pending.

## Direct cache verification

On host A, buffered and direct reads produced the same SHA-256 for a
cold 1 GiB slice of the private Gemma cache. Buffered verification
took 0.900 s and left 1 GiB resident in page cache. Direct verification
took 0.633 s and left zero bytes resident. On host B's XFS volume, the
same direct verifier checked the entire 19,326,943,616-byte Qwen3.8 27B
solver artifact in 18.129 s with zero growth in its cgroup file-cache
charge and zero host swap.

The exact appliance from `17fd081acec0` supports the opt-in
`HALO_CACHE_VERIFY_MODE=direct`. It verified as OCI index
`sha256:bdf93b6e743ec73022469234ecb25575167b31c456595ca7f382513e504a9ed2`
with SPDX and SLSA attestations. Both nodes imported that index and
passed the device-free fabric and control-mount fixture. The host B build
passed all four gateway modes and verified the sealed headless native
payload. Its build window recorded seven host swap-ins.

The packaged verifier on host A checked all 18,962,884,032 bytes of the
Gemma and embedding cache in 11.35 s with zero growth in its cgroup
file-cache charge.
Host A recorded two host swap-ins during image import and two during
the packaged verifier run. These windows recorded zero host swap-outs
and zero OOM kills.

A physical replay of the same image stopped during fabric setup. The
private bridge still required the older diagnostic scope prefix and
exited before starting the USB4 daemon on both hosts. The head recorded
five swap-ins during setup. The worker recorded zero. Neither host
recorded swap-outs or OOM kills. The replay produced no new inference
measurements. The isolated containers and listeners were removed, and
the incumbent returned authenticated HTTP 200 with the same three
resident model IDs.

## Pinned Inkling control

The stock Inkling 2 Mini UD-Q4_K_M profile references the immutable
publisher artifact. Its upstream file ends in `.gguf_file` and the
catalog stages it under the canonical local `.gguf` filename. On
Host B, the verifier rehashed all 16,610,544,608 bytes and the GGUF
planner measured 730,857,472 bytes of Q8_0 KV for four 4,096-token
slots. The 16.22 s check recorded zero host swap and OOMs. The
consumer tests also verified that an interrupted download can resume
under the canonical filename.

The device-free appliance built from `ff5873976aa1` verified the
installed catalog parser, the pinned filename, and rejection of
unlocked or unsafe paths. Its OCI index is
`sha256:e40f2c234e0a24e0c5f4217a5f19152a4ebb4b00d8fa43ff85c7b6edfe0b4661`.
The 304,810,496-byte archive SHA-256 is
`804c28fe13be712d95de5ba4e01fd4673ca0f2607bf02e0a16705b8dac803eb1`.
It passed all four gateway smoke modes and verified the same 29 native
binary and library paths as the sealed headless backend. The build
recorded 24 host swap-ins, zero swap-outs, and zero OOM kills.
Both GPU hosts verified the image by OCI index. Host A retained its
incumbent appliance and authenticated API health throughout the import.

On host A, the packaged verifier checked the 18,962,884,032-byte Gemma
and embedding cache in 11.24 s. Both files retained their original
resident page counts, and the container's file-cache charge stayed at
176,128 bytes. The host recorded zero swap-ins, swap-outs, and OOM
kills during the device-free check.

The private Hugging Face catalog added Inkling as a head-local choice
for 1, 2, and 4 nodes. All three published manifest checksums matched the
validated local files. Gemma 4 31B remains the default generation
profile. [Published tier manifests](https://huggingface.co/han-minhee/halo-models/tree/8e8afc300cc791adaf63c3a738f945797e4c430a/configs)

## Repaired one-cable startup

The exact `ff58739` image and repaired private bridge passed on both
hosts in a device-free run that exercised the bridge entry point.
The pinned USB4 daemon acknowledged before release and exited zero
in one- and two-link emulation. Closing both control descriptors
caused both daemons to exit nonzero. The appliance had a read-only
fabric mount and could not access the bridge's private control path.

A physical one-cable replay on the same image completed all five
authenticated stock Gemma 4 31B IT streams with 192 completion tokens
each. The head used direct cache verification, Q8_0 KV, and an 81:87
GPU split. Both hosts reported native GTT residency. Their fabric
counters matched at 9,639,219,784 bytes from head to worker and
1,114,779,213 bytes in reverse.

| C1 first visible token (s) | C1 decode (tok/s) | C4 median first visible token (s) | C4 aggregate (tok/s) |
| ---: | ---: | ---: | ---: |
| 0.541 | 10.71 | 1.244 | 32.54 |

Both physical daemons acknowledged before release and exited zero.
The replay failed the zero-swap gate with 10 swap-ins and one swap-out
on the head, and one swap-in and one swap-out on the worker. Neither
host recorded an OOM kill, and both streaming phases had zero swap
deltas. The head recorded six of its swap-ins during fabric setup and
two during loading. The observer had insufficient evidence to assign
the swap to an individual cgroup. Scoped cleanup passed on both hosts,
and the incumbent returned authenticated HTTP 200 with the same
three model IDs. The strict one-cable gate remains open before a
new bonded inference replay.

## Measured GTT admission and native sizing

The optimizer now shares the appliance's GTT reserve calculation. On the
real MiniMax control inventory, the nominal two-node plan accepted a
180 GiB solver target. Using the 95 GiB per-node deployment envelope
produced an 81:87 split after reserves and embeddings. The model's KV
left 166.77 GiB for weights, so the planner rejected that target.

With the same measured limits, the base Q3_K_M estimate was too large.
The installed native quantizer sized the fixed MiniMax recipe with
IQ3_XXS routed experts and Q8_0 attention and boundary tensors at
158.21 GiB. The six-shard Flash Next control also passed a native
inventory sizing check. Its IQ4_NL format with a Q4_0 lazy lookup
required an estimated 68.94 GiB resident against 80.75 GiB for
one-node weights. The fully resident version exceeded that budget.
These device-free checks used the installed pinned quantizer, wrote
no model weights, and used the control inventories. The Flash Next
lazy placement and both publisher-derived calibrations still need
physical verification.

Docker Compose 5.7.1 rendered the USB4 socket read-only for both roles
and selected the matching SELinux level from the project environment.
A later environment file selected TCP and omitted the USB4 mount and
SELinux overlay. A shell export selected single-node local mode.

The device-free appliance built from `7212e0e` verified all three
published Inkling catalog tiers and tested the installed GTT check.
The 95 GiB pair reached staging at an 81:87 split. An oversized
head-local profile and invalid capacity declarations failed before
staging. Four gateway smoke modes passed. Both hosts verified OCI
index `sha256:6448699830fcad44bde1998398074cac5eeab2ada77eb8245c8e807e6b34b2f2`
with SPDX and SLSA attestations. The build host recorded 45 swap-ins,
zero swap-outs, and zero OOM kills. A device-free fixture on each
host exercised the repaired bridge entry point in one- and two-link
emulation, including coordinated release and lost control connections.

On host A, the packaged direct verifier checked the 18,962,884,032-byte
Gemma and embedding cache in 11.56 s. It kept both model page counts
and the container file-cache charge flat, with zero host swap and
OOM events during the check.

The exact extracted Flash calibration toolchain resolved the imatrix
and HIP plugin libraries inside its own ROCm closure on host B. Its
imatrix executable enumerated the Radeon 8060S as ROCm0, and KFD
reported gfx1151 for the selected render node. No model was loaded.

### Physical replay after quiet admission

Both hosts recorded zero swap and OOM events during a 35.14-second
overlapping observation before the `7212e0e` replay. Their counters
were still unchanged when the owned fabric started.

The replay completed five authenticated Gemma streams at 192 tokens
each with Q8_0 KV and the 81:87 split. Concurrency one reached the
first visible token in 0.540 s and decoded at 10.69 tok/s. At
concurrency four the median first token was 1.252 s and aggregate
output was 32.44 tok/s. Both hosts reported native GTT residency.
Peer byte counts matched and both daemons acknowledged the stop
before release and exited zero.

The replay failed qualification. Host A recorded eight swap-ins and
Host B recorded three swap-outs, with zero OOM kills. Both Linux
owners verified cleanup. The initial Windows listener snapshot
failed the cleanup check. A later check confirmed that the exact
forwarding port, owning SSH processes, and Linux scopes had cleared.
The incumbent returned authenticated HTTP 200 with its three
original model IDs.

### Resumed downloads and direct verification

The device-free appliance built from `d3b66a1` used OCI index
`sha256:f53428fb2c62f04dcc97e707da252e5f18c8b56af409127dfb147d6f1f161f9b`.
Its nonroot, read-only runtime verified completed and resumed partial
files with direct I/O and retained their inodes when promoting them to
the verified cache. A replaced partial failed verification. The fixture
recorded three direct checks and zero buffered hash calls. The build
host recorded 12 swap-ins, zero swap-outs, and zero OOM kills.

A separate host A Linux check used a 639,150,592-byte copy of the pinned
Qwen embedding file and the same catalog implementation. Direct
verification took 0.50 seconds and left zero file pages resident before
and after the hash. The copy kept its inode when promoted. An isolated
Host A loopback check also verified the owned SSH forward's removal, the
incumbent's authenticated response, and zero host swap or OOM through
cleanup.

### Direct verification on a physical USB4 link

The `d3b66a1` replay used one direct USB4 cable and an independent
head cache. The packaged appliance promoted the exact 639,150,592-byte
embedding partial to its final name with the same inode. The role
observer recorded the paired rename event during platform startup.

All five Gemma streams finished with native GPU residency and the 81:87
split. At concurrency one the first visible token arrived in 0.642 s
and decoding reached 10.46 tok/s. At concurrency four the median first
visible token arrived in 1.248 s and aggregate output reached 32.31 tok/s.
Both USB4 daemons acknowledged coordinated shutdown and exited zero.
Linux role teardown and the Windows forward both verified closure. The
incumbent returned authenticated HTTP 200 after cleanup.

The replay failed the zero-swap gate. Host A recorded 18 swap-ins and
88 swap-outs. Host B recorded no swap activity. Both hosts recorded zero
OOM kills. The complete host timeline captured the page-outs during
model load, with the largest bursts coinciding with activity in the
shared Docker service. The measurement remains a physical diagnostic.

### Prompt-cache configuration and current USB4 pin

The `e846ad3` appliance built and verified on both GPU hosts at OCI index
`sha256:d91c32597070032750d23ca5f277aa1c890bb61a3a5a886c6ce91bcf6d5b9cf6`.
Its nonroot device-free check verified that a locked generation profile
produced one native `--cache-ram 0` option. It rejected invalid catalog
values and conflicting launch options. It also verified the default
generation and embedding settings and repeated the direct partial-file
tests.

Halo tracks USB4 `464c6cf` for ConfigFS endpoint and character-device
paths in startup errors. The change covers readiness, busy polling,
and io_uring startup. Twelve Linux CLI tests and a build check with the
default features disabled passed on Rust 1.100. The coordinated-stop
measurements above used `7812c9b`.

### Current USB4 one-cable measurement

The standalone Linux CLI built from `464c6cf` passed linkage and all
12 C ABI symbol checks. Both GPU hosts verified the same CLI before
testing cable 0 with the production-side host as head and the second
Strix host as worker.

| Physical topology | 16 MiB write (Gbit/s) | 16 MiB read (Gbit/s) | 16 MiB full duplex, aggregate (Gbit/s) |
| --- | ---: | ---: | ---: |
| Cable 0, `464c6cf` | 9.43 | 8.06 | 7.65 |

All three transfer-completion cells passed CRC and the peer counters
matched 134,217,728 bytes in each direction. Both daemons acknowledged
the coordinated stop before either received release. The daemons and
supervisors exited zero, the worker reservation was released, and
Linux and Windows listener cleanup passed. The production API returned
authenticated HTTP 200 with the original model roster. The bandwidth
report SHA-256 is
`8cc5cfd860d2040b6fcb86aa70ce0ee4f19ea20764551c7059e2d5020c2e87cb`.

### Appliance at the current USB4 pin

The image from `dc556ea` built and imported on both GPU hosts at OCI index
`sha256:6bf32657ac99870fea3668ebe78699386e262751003c4f357c5cf3803f21f9d0`.
It passed the restricted device-free gateway, direct partial-file, and
prompt-cache checks. The packaged USB4 shared library was byte-identical
to the one in `e846ad3`. The Linux source suite passed 148 tests and
skipped four optional SDK tests.

The Qwen solver loaded all 66 layers on ROCm in the latest packaged
gateway. The test host recorded two swap-outs during startup and one
swap-in during cleanup, with zero OOM kills and zero candidate cgroup
swap in the captured samples. The strict probe stopped before the first
benchmark stream. GTT returned to its original value and the production
API remained available.

A follow-up used 50.8 GB of measured free host memory at cold admission
after reclaiming file pages from two closed benchmark files. The solver
kept the same weights and cache links. The packaged gateway completed all
five authenticated prose streams with a 192-token cap, four 4,096-token
slots, Q8_0 K and V, Flash Attention, and the host prompt cache disabled.
All 66 layers ran on ROCm. At concurrency one the first visible token
arrived in 0.367 seconds and decoding reached 22.42 tok/s. At concurrency
four the median first visible token arrived in 0.769 seconds and aggregate
output reached 64.18 tok/s.

Anonymous model listing returned 401 and the management probe returned
404. The host and candidate recorded zero swap and OOM through cleanup,
and GTT returned to its original value. The five-stream report SHA-256 is
`00a80d465907301970ee14aabba3d2499e5cab4c9d595fa185bdb0187296c720`.

### Standard Qwen gateway matrix

The same image and solver passed the separate activation stream and
all 105 measured streams across 15 workload and concurrency cells.
The 384-token cap applied uniformly. Eleven requests reached it.
The run produced 15,750 output tokens at concurrency 1, 2, and 4,
with all 66 layers on ROCm, four 4,096-token slots, Q8_0 K and V,
and the host prompt cache disabled.

| Workload | C1 median visible TTFT (s) | C1 median decode (tok/s) | C4 median visible TTFT (s) | C4 aggregate output (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Prose | 0.316 | 21.16 | 1.017 | 60.13 |
| Code | 0.406 | 20.94 | 1.148 | 45.86 |
| Structured output | 0.452 | 14.16 | 1.327 | 25.84 |
| Korean | 0.430 | 8.05 | 1.221 | 21.68 |
| Long-context retrieval | 3.248 | 20.23 | 13.179 | 5.35 |

The test host recorded zero swap or OOM events through cleanup and
restored its original GTT availability. The production API returned
authenticated HTTP 200 with the same roster. The matrix report SHA-256 is
`a3a89d9c110d1c46faad36370c44f9dfd72f10368dbe781975c9ff2d06668857`.
The earlier native matrix used a 192-token cap.

### Paired Gemma inference on the current image

The `dc556ea` appliance with USB4 `464c6cf` completed five authenticated
Gemma streams over cable 0 with the production-side host as test head
and the other Strix host as worker.
The 81:87 split used native GTT on both roles. At concurrency one
the first visible token arrived in 0.554 seconds and decoding reached
10.68 tok/s. At concurrency four the median first visible token arrived
in 1.276 seconds and aggregate output reached 32.13 tok/s.

Peer byte counts matched in both directions. The head promoted the
639,150,592-byte embedding partial to its final name with the same inode.
Both daemons acknowledged the stop before release and exited zero.
Linux and Windows cleanup passed, and the production API returned
authenticated HTTP 200 with the same roster.

The run missed the zero-swap gate after nine swap-ins on the test head. Both
hosts recorded zero swap-outs and zero OOM kills, and the worker recorded
zero swap-ins. The terminal report SHA-256 is
`22963087d1ff6a1dd0f826f1146d43ca2a88075e6f759ace7dc9d349015268bc`.
Strict paired qualification and the signed GHCR release remain open.

### Stock Inkling gateway smoke

The `dc556ea` appliance completed an activation probe and five warm
authenticated prose streams on Strix Halo with the stock Inkling 2 Mini
UD-Q4_K_M weights. All 49 layers ran on ROCm with Flash Attention,
four 4,096-token slots, Q8_0 K and V, and the stock prompt-cache setting.
The native reasoning flag was `off` and the client requested a 96-token
reasoning budget. All five measured requests reached the 192-token cap.
The native server recorded exhaustion of the requested reasoning budget
on all five streams.

| Concurrency | Streams | Median visible TTFT (s) | Aggregate output (tok/s) |
| --- | ---: | ---: | ---: |
| 1 | 1 | 4.188 | 25.12 |
| 4 | 4 | 7.242 | 58.20 |

The packaged cache used the verified reflink for its release alias.
Anonymous model listing returned 401 and the management probe returned
404. The host and candidate recorded zero swap or OOM events through
cleanup. The test host restored its original GTT availability, and the
production API returned authenticated HTTP 200. The five-stream
matrix report SHA-256 is
`9b8773a0c0b96285bd6ed1b770a8f49db41cff8e23de3869be597df3caee44db`.

The following standard-matrix attempt verified the same weights and stopped
at cold admission. Free memory fell below 40 GiB and the host did not sustain
the 90-second quiet window. The attempt started no model container and
recorded zero swap and OOM events. The production API and GTT checks passed.
