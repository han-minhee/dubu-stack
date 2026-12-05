# Strix Halo ablation results

## December 2 authenticated 32K screen

Each request used a 32,768-token slot, a 32,512-token uncached prompt, and
64 generated tokens. The same server binary ran the local and TCP RPC cases.
The three canaries cover arithmetic, JSON, and retrieval.

| Model | Nodes | KV | Prefill tok/s | Decode tok/s | Canaries |
| --- | ---: | --- | ---: | ---: | ---: |
| Gemma 4 31B Q4_K_M | 1 | Q8_0 | 195.09 | 7.50 | 2/3 |
| Qwen3.8 27B Halo lean | 1 | Q8_0 | 288.49 | 11.48 | 3/3 |
| Inkling 2 Mini Q5_K_M | 1 | Q8_0 | 435.99 | 26.82 | 0/3 |
| Qwen3.8 Flash Next pooled Q4 | 2 | Q8_0 | 752.23 | 20.31 | 3/3 |
| MiniMax M3.1 Flash Q3 | 2 | Q4_0 | 88.20 | 7.65 | 3/3 |
| Hy4 Flash IQ3_XXS | 2 | Q8_0 | 319.50 | 9.21 | 3/3 |
| ERNIE 5.5 Flash Preview MXFP4/BF16 | 2 | F16 | 264.01 | 7.44 | 0/3 |

The Inkling rerun with reasoning disabled measured 445.16 prefill and 26.93
decode tok/s. It missed all three canaries again and recorded 18 swap-ins.

On the same Q5_K_M weights, the legacy 64-token requests with a zero
reasoning budget reproduced the three misses. With `reasoning_effort=none`
and a 256-token cap, the rendered prompts matched the publisher template
and all three canaries passed after the 32K prefill. Requests used 33, 60,
and 84 generated tokens. The raw publisher-formatted token prompts also
passed all three and stopped at EOS. This run measured 435.35 prefill and
26.72 decode tok/s and recorded 14 host swap-ins with zero swap-outs or
OOM kills. [Pinned publisher template](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/chat_template.jinja)

Host swap-ins occurred in every cell. At microbatch 256, the MiniMax head
recorded 2,328 swap-ins and 5,812 swap-outs. Its worker recorded 1,626
swap-ins and 3,125 swap-outs. The server reported 4.26 GiB and 7.81 GiB of
actual compute buffers on the head and worker.

Both two-node models also completed 32K with a read-only root and writable
`/tmp` on both nodes. Flash Next measured 749.02 prefill and 20.33 decode
tok/s with 3/3 canaries and 2,923 head swap-ins. MiniMax at microbatch 128
measured 93.45 prefill and 7.55 decode tok/s with 3/3 canaries. Compute
buffers fell to 2.15 GiB and 3.92 GiB. Head paging reached 58,048 swap-ins
and 77,726 swap-outs during this run. Keep the two runs as serving diagnostics
until matched quality and swap-free physical runs pass.

### Full ERNIE on two nodes

The 162.20 GB GGUF preserved 126 MXFP4 expert tensor groups across 43
transformer layers. The first TCP run loaded in 109.16 s and reached its
first token in 123.16 s. The head recorded 38 swap-ins and 1,771
swap-outs. The worker recorded 43 swap-ins and zero swap-outs.
Neither host recorded an OOM kill. During the prefill window, the head
sent 6.86 GB over Ethernet and median GPU utilization was 92.5% on
the head and 87.0% on the worker.

An independent comparison with the pinned publisher Safetensors
matched 1,134 packed MXFP4 blocks in the full GGUF. The audit sampled
three experts and three block positions in each of the 126 routed tensor
groups and compared the FP4 codes and scale byte. [Pinned publisher weights](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/tree/ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe)

In the full model's 64-token decode window, eight head samples covered
7.02 seconds. Median head GPU utilization was 46%. The head transmitted
19.0 MB and received 44.6 MB across that sampled interval. The weight
inventory estimates 19.61 GB per token if each dense weight and routed
expert selected for the token is read once. Dense and shared weights
account for 16.80 GB. At the measured 242.63 GB/s streaming rate, that
gives a weights-only estimate of 12.38 tok/s for sequential layer
placement. The actual run decoded at 7.44 tok/s. The estimate excludes
KV traffic, kernel dispatch, and RPC latency.

The native quantizer dry run selected 379 BF16 dense projections for
Q8_0 and reduced the estimated full payload from 162.19 to 156.24 GB.
On the three-layer slice, the generated GGUF preserved the tensor shapes
and planned types. Eleven tokenizer metadata fields and sampled bytes
from all 77 unchanged tensors matched. A single Strix Halo with F16 KV
and 30,720 tokens of existing context decoded at 67.47 tok/s across two
64-token repetitions, compared with 55.28 tok/s for the BF16 slice.
Full-model performance and quality remain pending.

The same artifact with ERNIE's publisher chat format measured 264.37
prefill and 7.41 decode tok/s. Arithmetic, JSON, retrieval, and a
system/multiturn check passed before and after the 32K sample. Verbose
placement showed 44/44 eligible layers offloaded and 291.75 MiB of
F16 key buffers across both GPUs. The buffers were 264.00 MiB of MLA
keys, 18.50 MiB of raw HCA keys, and 9.25 MiB of compressed HCA keys.
[Publisher chat renderer](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/cf778e9c1cc74d4da3ac40c66c473082d3c3dd07/encoding_ernie.py)

The built-in template and stop-token fix matched the publisher renders
after normal BOS handling. All four checks passed before and after the
32K request. With the host prompt cache and context checkpoints
disabled, prefill was 263.03 tok/s and decode was 7.43 tok/s. Neither host
recorded swap-outs during the observed window. The head and worker
recorded 580 and 36 swap-ins, respectively.

On the full GGUF with F16 KV and two-node TCP, the streaming evaluator
scored 4.4826 on held-out English Wikipedia and 4.3898 on Korean
Wikipedia. Each run scored two 32,768-token chunks of the pinned corpus.
The head and worker recorded 2,590 and 23 swap-ins in English and 112
and 47 in Korean. Both runs recorded zero swap-outs and OOM kills.

The full GGUF passed 119 of 164 HumanEval tasks (72.6%) with one 32K slot,
F16 KV, and two-node TCP. The native JSON and retrieval canaries both
passed. During the coding run the worker recorded 1,271 swap-ins and 29
swap-outs with zero OOM kills.
These are absolute results for the converted weights.

The full dense-Q8 assembly quantized 379 BF16 dense projections on CPU in
144.78 s (`156,253,222,144` file bytes, `156,244,768,604` planned payload
bytes vs `162,194,126,684` input payload bytes) and passed layout and
metadata verification. In a two-node A/B comparison over RPC (F16 KV, `44/44` layers offloaded, `32,512`-token prompt,
matching output hash), the dense-Q8 artifact loaded in 89.12 s vs
94.13 s for the BF16 baseline, reached first token in 118.22 s
(`275.02` tok/s) vs 124.87 s (`260.39` tok/s), and increased decode
throughput from 7.44 to 10.50 tok/s (+41.0%), with `4/4` post-32K
canaries passing on both arms and head vmstat deltas of `65/0/0` vs
`175/0/0` swap-ins/swap-outs/OOM kills. In
matched 32K F16 KV scoring after verifying unchanged sampled tensor
hashes (`1,092` tensors, `2a524498557d67498352ff7e18e7d3ffd586dbfe273cfe00fcf80c3bedb54212`),
dense-Q8 passed the relative quality gate (`passed: true`, zero new
canary failures, worker restored) with full release gates still pending.

| Metric (32K, F16 KV) | BF16 / MXFP4 baseline | Dense-Q8 candidate | Delta |
| --- | ---: | ---: | ---: |
| English Wikipedia (2 chunks) | 4.4826 | 4.4818 | −0.02% |
| Korean Wikipedia (2 chunks) | 4.3898 | 4.3924 | +0.06% |
| HumanEval (164 tasks) | 119 / 164 (72.6%) | 119 / 164 (72.6%) | 0.0 pp |

### Direct I/O on the two-node head

The same Flash Next weights, Q8_0 KV, and 32K prompt loaded in 48.04 s with
`--load-mode dio`, down from 63.05 s. The run measured 745.50 prefill and
20.22 decode tok/s with 3/3 canaries and the same sampled output hash.
Head swap-ins fell from 2,923 to 15. The worker recorded 86 swap-ins,
and neither host swapped out pages during this run.

A follow-up build capped the direct-I/O staging window for large RPC tensors
at 64 MiB plus alignment. Flash Next loaded in 47.05 s and measured 739.68
prefill and 20.33 decode tok/s. The sampled output and three smoke canaries
matched the earlier direct-I/O run. The head and worker recorded 48 and 62
swap-ins respectively. Neither host recorded swap-outs or OOM kills.

The bounded staging build also ran two fixed Flash Next layer splits with
the same weights, prompt and 32K slot. Automatic placement gave the best
prefill in this screen. All three placements matched the sampled output
hash and passed all three smoke canaries.

| Layer split | RPC weight buffer | Load, s | Prefill tok/s | Decode tok/s | Head / worker swap-ins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Automatic | 32.63 GiB | 47.05 | 739.68 | 20.33 | 48 / 62 |
| 32:16 | 20.11 GiB | 36.03 | 554.70 | 20.27 | 45 / 37 |
| 16:32 | 43.76 GiB | 56.05 | 636.01 | 20.30 | 135 / 21 |

On the same pooled Flash Next GGUF, the original direct-I/O loader and
bounded staging build produced identical held-out perplexity to four
decimal places. Both processed two 32,768-token chunks in each language
with identical input hashes and scoring options.

| Corpus | Original loader | Bounded staging |
| --- | ---: | ---: |
| English Wikipedia | 5.2094 | 5.2094 |
| Korean Wikipedia | 5.4860 | 5.4860 |

This comparison covers the loader change on one weight artifact. The
pooled Q4 candidate also passed 139 of 164 HumanEval tasks (84.8%) in a
single 32K slot. During a six-minute coding sample, both container cgroups
recorded zero swap-ins and swap-outs. The host counters rose by 48 and 12
swap-ins on the head and worker respectively. The pinned weight control
and swap-free timed measurements are still needed for qualification.

The Flash Next Q4 candidate passed the JSON and retrieval canaries after
an uncached 32,512-token prefill at 739.26 tok/s and 64 decode tokens at
20.27 tok/s. Time to first token was 44.00 s. The canary receipt binds
the prompts and request parameters for comparison with the pinned
IQ4_NL control. The head and worker recorded 10 and 133 swap-ins,
respectively, with zero swap-outs or OOM kills.

The pinned IQ4_NL control and the Q4 candidate have matching tokenizer
metadata and 48 trunk layers, with 1,056 tensors in the control and
1,086 in the candidate, and identical first 65,536 token IDs on each
frozen Wikipedia corpus. The verified IQ4_NL control (`102,048,909,152`
bytes across two shards) loaded in 54.08 s on the 32K serving canary
pass and measured 757.59 prefill and 19.96 decode tok/s (42.93 s time to
first token, 9/249 head and 13,504/19,656 worker swap-ins/swap-outs,
zero OOM kills), passing the retrieval canary and producing the same
markdown-fenced JSON output as the candidate. Under identical 32K Q8_0
scoring (`benchmarks/quality-gate.py --require-context 32768`), the
pooled Q4 candidate passed the relative quality gate against the pinned
IQ4_NL control (zero new canary failures; worker recorded 189 swap-ins,
661 swap-outs, and zero OOM kills during the control PPL and coding
phases). Full release gates (swap-free serving, SDK, physical transport,
recovery, soak, and signed packaging) remain pending.

| Metric (32K, Q8_0 KV) | Pinned IQ4_NL control | Pooled Q4 candidate | Delta |
| --- | ---: | ---: | ---: |
| English Wikipedia (2 chunks) | 5.2177 | 5.2094 | −0.16% |
| Korean Wikipedia (2 chunks) | 5.4949 | 5.4860 | −0.16% |
| HumanEval (164 tasks) | 133 / 164 (81.1%) | 139 / 164 (84.8%) | +3.66 pp |

The Q4 candidate includes one embedded draft block. With a three-token
draft enabled, the same 32K sample decoded at 37.62 tok/s. Prefill fell
to 624.23 tok/s and time to first token rose from 44.00 to 52.09 s.
The 64 generated tokens
matched the baseline output hash, all 47 proposed draft tokens were
accepted, and both canaries passed. The head and worker recorded 8 and
266 swap-ins respectively, with zero swap-outs or OOM kills.

The mixed-prompt follow-up kept the same Q4 weights, two-node TCP setup,
and 32,768-token slot. Each request greedily generated 96 tokens. All
four prompts reproduced every token across two draft-off runs. The
three-token draft diverged on three of four prompts. The one-token draft
diverged on all four. The default serving configuration keeps MTP off.

| Request | Draft off tok/s | One-token draft tok/s | First difference | Three-token draft tok/s | First difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose | 23.89 | 29.36 | 9 | 30.43 | 49 |
| Python | 23.90 | 32.15 | 41 | 40.81 | Exact |
| Retrieval summary | 23.04 | 30.89 | 65 | 35.39 | 69 |
| NDJSON | 24.02 | 33.05 | 44 | 42.30 | 44 |

MiniMax Q3 at microbatch 256 loaded in 131.11 s with direct I/O, compared
with 227.32 s in the earlier buffered run. It measured 87.38 prefill and
7.57 decode tok/s with 3/3 canaries. The head recorded 4,027 swap-ins and
11,669 swap-outs. The worker recorded 91 swap-ins and no swap-outs. Both
direct I/O cases remain serving diagnostics.

With the bounded staging build, MiniMax loaded in 131.11 s and measured
87.36 prefill and 7.65 decode tok/s. The sampled output and all three
canaries matched the initial direct-I/O run. The head recorded 317 swap-ins
and one swap-out. The worker recorded 425 swap-ins and 1,613 swap-outs.
Neither host recorded an OOM kill.

Head Ethernet transmit counters increased by 104 GB through model load
and 143 GB through the subsequent requests. Cumulative prefill fell from
202 tok/s at 12,288 tokens to 92 tok/s at 30,720 tokens. Median head GPU busy
fell from 66% in the early prefill window to 26% in the late window while
the median GPU temperature fell from 72 to 59 °C. The load time and late
prefill are separate targets.

A separate 12,288-token MiniMax trace, including the smoke canaries,
observed 99.52 GB of weight uploads in requests of at most 64 MiB. After
the first graph, the worker received 25.39 GB through tensor writes. The
attention mask and four similarly sized copies of a graph leaf accounted
for 24.45 GB. These volumes use the sizes printed by the worker trace.

Sharing immutable per-stream mask views across layers let the scheduler
reuse each backend copy. The same build used `LLAMA_MINIMAX_COMPACT_MASKS=1`
to transmit the position and attention masks as FP16 and add them to FP32
scores. On the same 32,512-token prompt, prefill increased from 87.36 to
165.28 tok/s and decode moved from 7.65 to 7.73 tok/s. Time to first token
fell from 372.18 to 196.72 s. Post-load head Ethernet traffic fell from
143.25 to 8.07 GB. The sampled output hash and all three canary hashes
matched. These measurements combine both changes in one run.

At shutdown the reported compute buffers were 527.53 MiB on the head and
449.39 MiB on the worker, compared with 4,364.82 MiB and 7,999.93 MiB in
the previous run. The head recorded 285 swap-ins and 2,757 swap-outs. The
worker recorded 56 swap-ins and no swap-outs. Neither host recorded an OOM
kill. Three mixed-precision ROCm operator checks and 72 native CTest cases
passed. The held-out and swap-free runs remain pending.

With shared views and compact masks disabled, the same prompt ran at 150.24
prefill and 7.63 decode tok/s, with a 216.41 s time to first token. Post-load
traffic was 6.93 GB, the sampled output hash matched, and all three smoke
canaries passed. Head and worker swap-ins were 88 and 26. Neither host
recorded swap-outs or OOM kills. This isolates the bulk of the traffic
reduction to sharing mask views. Repeat the comparison to rank the two
mask formats on prefill and paging.

On the same Q3 weights and Q4_0 KV, the legacy and shared-mask builds
both scored 657.3973 on two English 4K chunks. In the matched candidate
run, the shared-mask build loaded in 130.16 s, measured 147.58 prefill
(220.31 s TTFT) and 7.52 decode tok/s with JSON and retrieval canaries
passing (`572/227/0` swap-ins/swap-outs/OOM kills), and scored 2,145.7282
in English and 55,879.6036 in Korean on two 32K chunks per language before
HumanEval hit a per-task timeout and exited 137 at task 123/164 (worker
exited 0). The 4K result establishes parity at that context, while the
32K scores show the seven-shard candidate remains collapsed ahead of the
pinned weight control.

The MiniMax cache comparison used the same Q3 weights, backend, corpus
hashes, layer split, and batch settings. Each arm used the same type for
both K and V.

| KV type | Two 4K English chunks | First 32K English chunk |
| --- | ---: | ---: |
| Q4_0 | 657.3973 | 1,918.7377 |
| Q8_0 | 364.7468 | 1,976.3072 |
| F16 | 391.1739 | 1,881.5602 |

Q8_0 had the lowest 4K score and raised perplexity by 3.0% on the
matched first 32K chunk compared with Q4_0. During that 32K Q8_0 run,
the head and worker recorded 63 and 21 swap-ins, respectively. The worker
recorded 4,716 swap-outs. The sampled container cgroup swap peak was zero
on both hosts. F16 lowered perplexity by 1.9% against Q4_0 on the same
32K chunk. It recorded 118 and 7,928 swap-ins and 1,222 and 7,806
swap-outs on the head and worker. The single English chunk is a cache
diagnostic. Swap-free serving at F16 KV remains pending; bilingual quality
against the pinned weight control under Q4_0 KV is recorded below.

The streaming evaluator reproduced 1,881.5602 on the same English 32K
chunk with F16 KV and identical scoring arguments. The measured pass
took 331.70 s, compared with 327.12 s for the original evaluator. Peak
sampled head cgroup memory fell from 16.72 GB to 3.67 GB. Both cgroups
showed zero swap in the streaming samples. Host swap-ins fell from 118
to 42 on the head and from 7,928 to 23 on the worker. Host swap-outs
fell from 1,222 to 31 on the head and from 7,806 to zero on the worker.
Both runs recorded zero OOM kills.

The 175.45 GB MiniMax UD-IQ3_S control has indexer weights in all 60
layers. Its GGUF omits the indexer mask. The original server and scorer
stopped at 1,179 of 1,191 tensors during metadata load. Both passed the
same metadata probe after the fallback detected the stored indexers.
The control headers matched all 1,191 shared tensor shapes and all 12
tokenizer fields. The candidate has 168 additional expert projection
scales. The patched native scorer's loader produced identical first
65,536 token IDs on each frozen Wikipedia corpus in a metadata-only
probe. The 32K Q4_0 KV budget for this control is 1,415,577,600 bytes.

The gfx1151 study build at `3f708eca3` folds a contiguous per-expert
Q3_K weight scale into single-token matvec. On the Radeon 8060S,
ROCProfiler counted two fewer scale launches across two operator cases.
Both matvec variants used 48 vector registers per thread and no scratch.
Four native operator checks passed with the switch on and off, including
strided-scale and two-token cases that use the existing epilogue.

| MiniMax projection shape | Separate scale (µs) | Fused scale (µs) | Latency change |
| --- | ---: | ---: | ---: |
| Gate/up, K=6144 and 3072 rows | 94.88 | 91.27 | −3.8% |
| Down, K=3072 and 6144 rows | 96.42 | 92.39 | −4.2% |

Each median uses three runs with warm weights and four selected experts.
In the third pair, the fused variant was slightly slower for both shapes.
The timing window recorded 50 host swap-ins and zero swap-outs or OOM kills.
`GGML_HIP_HALO_Q3_K_EXPERT_SCALE=1` is opt-in pending a full-model comparison.

A weight audit compared 27 groups of four expert rows across layers 3,
29, and 59 with the pinned IQ3_S control. The median candidate-to-control
norm ratio was 13,447 before applying the stored scales and 0.982 after
applying both artifacts' scales. The scaled ratios ranged from 0.980 to
0.999. Three sampled Q3_K projections gave bitwise-identical results on
direct ROCm and loopback TCP RPC. Relative RMSE against the native CPU
backend ranged from 0.58% to 1.38% in that operator check.

In 28 sampled dense tensors, the first layer's Q3_K gate and up projections
had 16.0% and 16.1% relative RMSE against Q6_K. Sampled attention, embedding,
and output rows had at most 1.9% error. Sampled F32 indexer projections and
norms matched exactly. The assembled trial replaces the six gate and up
projections in the first three layers with Q6_K, adding 176,947,200 logical
bytes to the last shard. The native metadata probe opened all seven shards
and 60 layers and reproduced the first 65,536 original token IDs in each
frozen corpus, and source sealing verified all six extracted byte ranges
against the pinned IQ3_S second shard (`49,433,893,696` bytes). In the
one-chunk English 32K F16 KV diagnostic on two nodes, the partial Q6_K
trial scored `2,087.8856 ± 97.29193` in `325.72 s` (`168/245` head and
`1,375/1,571` worker swap-ins/swap-outs, zero OOM kills; worker restored)
vs `1,881.5602 ± 87.67476` for the original candidate (`+10.97%`, release
gate `false`), confirming that upgrading only those six projections does
not recover candidate perplexity.

In the matched two-node 32K baseline run on the pinned
5-shard `MiniMax-M3.1-Flash-UD-IQ3_S` control (`175,450,454,084` bytes,
`1,191` tensors, SHA-verified in the model receipt;
`Q4_0` KV, `30,31` layer split, compact masks and updated indexer), the pinned
control closely matched the Q3_K_M candidate at 32K:
- **32K Serve (`32,512` prompt tokens)**: loaded in `119.16 s` (vs `130.16 s`
  for the candidate), reached first token in `217.31 s` (`149.62` prefill
  tok/s vs `147.58`), decoded at `7.78` tok/s (vs `7.52`), passed `retrieval`
  and failed `json` (Markdown code fence) canaries, and recorded `63/0/0` head
  phase (`16/0/0` in `measure.json`) and `10/25/0` worker vmstat deltas.
- **Bilingual 32K Q4_0 PPL (2 chunks per language)**: EN Wikipedia
  `2,109.2844 ± 69.22208` (vs `2,145.7282 ± 71.86828` for the candidate,
  `+1.73%`) and KO Wikipedia `49,096.3588 ± 1134.19351` (vs `55,879.6036 ±
  1323.81739`, `+13.82%`), with `136/88/0` head and `51/7/0` worker vmstat
  deltas (`zero` OOM kills). Both the pinned upstream `UD-IQ3_S` control and
  the Q3_K_M candidate exhibit collapsed 32K Q4_0 perplexity on this stack.
- **HumanEval (32K Q4_0 KV)**: reached `137` of `164` task generations before
  hitting the `6,500 s` timeout (vs `123/164` for the candidate), with a
  `411/1/0` worker vmstat delta.

In a follow-up two-node diagnostic on the same pinned `UD-IQ3_S` control,
`llama-perplexity` on one `4,096`-token English Wikipedia chunk
scored `341.2481 ± 39.64562` on raw text (`Q4_0` KV, FA/MSA on), `384.6004 ±
41.66262` with `]~b]` prepended, `340.1124 ± 36.75811` with `]~!b[]~b]`
prepended, and `265.1607 ± 30.39497` with `--flash-attn off` and `F16` KV
(dense attention fallback). On the same loaded `8,192`-context server (`115.18 s`
load, `Q4_0` KV), `HumanEval/0` degenerated under raw `/completion` (`"""`),
emitted closing minimax tool tokens after `]~b]`, began solving the function
before looping after `]~!b[]~b]`, and produced a coherent `<mm:think>` trace and
valid JSON canary output under `/v1/chat/completions`, showing that plain-text
perplexity and raw `/completion` HumanEval elicit degenerate behavior from the
chat-framed checkpoint. Using ROCm binaries from `01ecb6ee1`, `test-llama-archs -a '^minimax-m3$'` passed both `ROCm0`
(`gfx1151` `NMSE vs. CPU 4.86e-07`, `Roundtrip OK`, `Mixed batch 0.00e+00`) and
`CPU` (`0.00e+00`, `7.05e-13`; `2/2` passed). [Pinned control](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF/tree/b17b7f5459c0b8f127ea12ee774409b282521d6a/UD-IQ3_S)

### Hy4 Flash on two nodes

The verified 87.80 GB IQ3_XXS GGUF loaded in 35.05 s with direct I/O.
The run used Q8_0 KV and lazy loading for the 35.64 GB Engram table.
Time to first token was 101.77 s after a 32,512-token uncached prompt.
Arithmetic, JSON, and retrieval passed after the 64-token decode sample.
The head recorded 8 swap-ins and 2 swap-outs. The worker recorded 67
swap-ins and zero swap-outs. Neither host recorded an OOM kill.

Approximate prefill and decode windows were aligned using the native log
timestamp. Peak sampled GTT use was 27.26 GB on the head and 26.18 GB
on the worker. Median GPU busy time was 93% and 81% during prefill and
53% and 45% during decode, respectively. The worker received 5.16 GB
across 101 prefill samples. Both container cgroups reported zero swap in
the sampled readings.

Counting dense weights and 16 of 512 experts per routed group gives
an estimated 8.65 GB of weights per generated token. At the measured
242.63 GB/s streaming bandwidth, sequential layer placement gives a
weights-only estimate of 28.05 tok/s. The estimate excludes Engram
lookups, KV, kernel dispatch, and RPC latency.

The IQ3_XXS candidate scored 36.9607 ± 0.97687 on English Wikipedia and
13.9655 ± 0.28275 on Korean Wikipedia. Each run scored two 32,768-token
chunks with Q8_0 KV over TCP. The worker recorded 335 and 21 swap-ins
respectively, zero swap-outs and OOM kills, and restored its previous
service after each run. On the same two-node 32K Q8_0 setup, IQ3_XXS
passed 40 of 164 HumanEval tasks (24.4%); the JSON canary passed and the
retrieval canary appended a closing thinking tag (`correct=false`), while
the worker recorded 5,159 swap-ins, 26 swap-outs, and zero OOM kills.

In the matched two-node 32K comparison with Q8_0 KV,
`Hy4-flash-IQ3_XXS` (`nace-iq3-xxs`) was compared directly
against the pinned `Hy4-flash-Q4_K_M` baseline (`angelslim-q4-k-m`):
- **32K Serve (`32,512` prompt tokens)**: `nace-iq3-xxs` loaded in `32.05 s`,
  reached first token in `102.84 s` (`316.16` prefill tok/s), decoded at
  `9.25` tok/s, and passed `3/3` canaries (`72/0/0` head and included in
  `90/0/0` worker vmstat); `angelslim-q4-k-m` loaded in `57.10 s`, reached first
  token in `105.34 s` (`308.65` prefill tok/s), decoded at `8.77` tok/s, and
  passed `1/3` canaries (`arithmetic` and `json` failed; `18/0/0` head vmstat).
- **Bilingual 32K PPL (2 chunks)**: EN Wikipedia `40.5574 ± 1.13576`
  (baseline) vs `36.9607 ± 0.97687` (candidate, `-8.87%`, `passed: true`; head
  `21/0/0` vs `46/0/0`, worker `123/0/0`); KO Wikipedia `12.4465 ± 0.25441`
  (baseline) vs `13.9655 ± 0.28275` (candidate, `+12.20%`, `passed: false`; head
  `13/0/0` vs `37/0/0`, worker `109/0/0`).
- **HumanEval (164 tasks, 32K Q8_0 KV) and Gate Verdict**: `29/164` (`17.7%`,
  `174/0/0` head vmstat) baseline vs `40/164` (`24.4%`, `-6.71 pp` loss /
  `+6.71 pp` gain, `passed: true`, `573/0/0` head and `1,699/0/0` worker vmstat).
  However, a new coding retrieval canary failure and the `+12.20%` Korean PPL
  increase failed `quality-gate.py` overall (`quality-verdict.json`
  `passed: false`, `quality-verdict.exit: 1`, zero OOM kills).

In the follow-up two-node experiment
(`LLAMA_HY4_POOL_CACHE` in `llama.cpp-uma` commit `01ecb6ee1`), persisting
pooled Hy4 indexer keys inside the DSA KV cache passed single-node `ROCm0`
(`gfx1151`) and CPU parity (`steps=23 max_abs_diff=0.000e+00`, `hy_v4_flash`
`NMSE vs. CPU 5.92e-07`, `Mixed batch 0.00e+00`, `2/2` passed) and raised
two-node 32K `Hy4-flash-IQ3_XXS.gguf` decode throughput by `+50.39%`. On the
same verified weights and runtime (`32,512`-token prompt, `Q8_0` KV, worker
restored), `LLAMA_HY4_POOL_CACHE=0` loaded in `31.05 s`, reached first token in
`103.42 s` (`314.39` prefill tok/s), and decoded at `9.41` tok/s (`3/3` canaries
passed, `6/0/0` head vmstat), while `LLAMA_HY4_POOL_CACHE=1` loaded in
`30.04 s`, reached first token in `103.71 s` (`313.53` prefill tok/s, `-0.28%`),
and decoded at `14.15` tok/s with identical 32K output SHA-256 and `3/3` canaries
(`13/0/0` head and `81/0/0` worker vmstat delta, zero OOM kills).

Repeating the same `LLAMA_HY4_POOL_CACHE` A/B on the pinned
`Hy4-flash-Q4_K_M` weights (`angelslim-q4-k-m`, `32,512`-token prompt, `Q8_0` KV)
yielded a `+50.49%` decode speedup: `LLAMA_HY4_POOL_CACHE=0` loaded in
`62.07 s`, reached first token in `103.07 s` (`315.48` prefill tok/s), and
decoded at `8.87` tok/s (`18/0/0` head vmstat), while `LLAMA_HY4_POOL_CACHE=1`
loaded in `55.09 s`, reached first token in `103.44 s` (`314.33` prefill tok/s,
`-0.36%`), and decoded at `13.34` tok/s with bit-identical 32K output SHA-256
and canary hashes (`14/0/0` head and `15/0/0` combined worker vmstat delta,
zero OOM kills).

### Live single-cable USB4 32K measurements

Using the unified `llama.cpp-uma` (`01ecb6ee1`) + `usb4-rdma` (`0bb20b0`,
`libusb4_rpc.so` host-staging transport) runtime over the active single-cable
USB4 link at 20.0 Gb/s,
all four two-node 32K serving runs completed with zero OOM kills, zero swap-outs
(`pswpout=0`), exact byte conservation between peer USB4 fabric counters:

- **ERNIE 5.5 Flash Preview Dense-Q8** (`F16`
  KV, `32,512` prompt tokens, `legA.head.exit=0`, `legA.worker.exit=0`): loaded
  in `96.10 s`, reached first token in `124.34 s` (`261.49` prefill tok/s),
  and decoded at `10.51` tok/s (`8/8` template-match cases matched, `8/8`
  cold + after-32K chat canaries passed, `193/0/0` head vmstat delta). Peer
  USB4 delta: `84,107,925,866` B TX (`78.33` GiB) / `99,002,296` B RX.
- **Hy4 Flash `IQ3_XXS`** (`Q8_0` KV,
  `LLAMA_HY4_POOL_CACHE=1`): loaded in `32.03 s`, reached first token in
  `114.03 s` (`285.13` prefill tok/s), and decoded at `14.32` tok/s (`3/3`
  canaries passed, `18/0/0` head vmstat delta). Peer USB4 delta:
  `29,871,312,719` B TX (`27.82` GiB) / `208,396,256` B RX.
- **Hy4 Flash `Q4_K_M`** (`Q8_0` KV,
  `LLAMA_HY4_POOL_CACHE=1`): loaded in `59.06 s`, reached first token in
  `113.16 s` (`287.34` prefill tok/s), and decoded at `13.38` tok/s (`1/3`
  canaries passed, `retrieval: true`, `2/0/0` head vmstat delta). Peer USB4
  delta: `51,138,958,135` B TX (`47.63` GiB) / `237,679,372` B RX. Combined Leg A
  worker USB4 totals matched the exact sum (`165,118,196,720` B RX,
  `545,077,924` B TX; `145/0/0` worker vmstat delta).
- **Qwen3.8 Flash Next `IQ4_NL`** (`Q8_0` KV,
  `legB.head.exit=0`, `legB.worker.exit=0`): loaded in `52.07 s`, reached first
  token in `44.50 s` (`730.81` prefill tok/s), and decoded at `20.08` tok/s
  (`retrieval` canary passed with `UMBRA-8247`, raw `json` canary returned
  fenced markdown JSON, `5/0/0` head and `9/0/0` worker vmstat deltas). Peer
  USB4 delta: `40,347,232,919` B TX (`37.58` GiB) / `793,626,428` B RX on
  the head, conserved 1:1 on the worker.

Over the same 20.0 Gb/s USB4 link, worker interruption recovery and MiniMax
`Q3_K_M` 32K serving completed with model weights on local NVMe storage. An
initial Flash Q4 load over SSHFS exceeded the 420 s deadline with direct I/O.

- **Flash Next `IQ4_NL` USB4 worker recovery** (`32K Q8_0 KV`): pre-kill chat check returned `"46"`; killing ONLY the
  scoped USB4 worker triggered `early EOF` in `4.44 s`
  (`killed_after_content: true`, `normal_completion: false`), and post-recovery
  restart passed `"42"` (`126/0/0` head vmstat delta, `73,252,947,804` B TX /
  `252,469,320` B RX).
- **MiniMax M3.1 Flash `Q3_K_M` candidate (`30,31` split, `Q4_0` KV,
  `LLAMA_MINIMAX_COMPACT_MASKS=1`)** on local XFS NVMe (`32,512` prompt
  tokens, `64` decode tokens): loaded in `137.17 s`, reached first token in
  `205.32 s` (`158.35` prefill tok/s), decoded at `7.14` tok/s, passed `3/3`
  chat-framed canaries (`arithmetic`, `json`, `retrieval`), recorded `48/0/0`
  head vmstat delta (`13/90/0` combined Leg 1 worker vmstat delta),
  and transmitted `103,514,923,385` B TX / `777,872,520` B RX (`176,767,871,189`
  B combined RX / `1,030,341,840` B TX exact 1:1 conservation on the worker).
- **ERNIE 5.5 Flash Preview Dense-Q8 USB4 worker recovery** (`32K F16 KV`):
  pre-kill check returned `"46"`; stopping the USB4 worker
  triggered `early EOF` in `0.090 s` (`killed_after_content: true`,
  `normal_completion: false`), post-recovery restart passed `"42"`, head/worker
  vmstat deltas were `37/0/0` and `6/0/0`, and peer USB4 traffic was
  `148,701,297,955` B TX / `74,790,304` B RX conserved 1:1.

### Linux source, appliance, and MiniMax chat HumanEval-16 diagnostic

- **Linux source, appliance Rust, and emulated USB4 transport checks**: `python3 -m unittest discover -s tests`
  passed (`Ran 292 tests in 14.701s`, `OK (skipped=14)`), both Docker Compose
  and SELinux security-opt config validations exited `0`, and inside
  `rust:1.100.0-bookworm` against exported `usb4-rdma` (`0bb20b0`),
  `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings`,
  `cargo test --locked --manifest-path appliance/Cargo.toml` (`6` library, `1`
  deploy, `3` catalog parity, and `2` gateway smoke passed with `1` ignored
  `packaged_pingap_contract`), and all `4` cases of `tests/transport_smoke.cpp`
  (`server/client`, `server/incompatible`, `rogue-server/client-reject`,
  `server/client-reject`, `2,097,170` / `2,097,171` byte conservation) exited
  `0`. (`shellcheck`, `actionlint`, `crane`, and full OCI candidate image builds
  were outside this run.)
- **Matched chat-framed MiniMax HumanEval-16 diagnostic**: on single-cable
  USB4 (`8192` ctx, `Q4_0` KV, `LLAMA_MINIMAX_COMPACT_MASKS=1`, `-ts 30,31`,
  model weights on local NVMe storage), evaluating `HumanEval/0` through
  `HumanEval/15` via `/v1/chat/completions` (`temperature=0`, `seed=1`,
  `reasoning_budget_tokens=0`) scored **`16/16` (`100.0%`)** on both
  `Q3_K_M` candidate (`136.19 s` load, `1,338` tokens in `178.24 s`, `13/0/0`
  head vmstat delta, `99,991,431,212` B TX / `1,114,828,328` B RX) and pinned
  `UD-IQ3_S` baseline (`125.18 s` load, `1,742` tokens in `211.06 s`, `4/0/0`
  head vmstat delta, `92,522,110,182` B TX / `1,458,959,592` B RX; combined
  `192,513,541,394` B RX / `2,573,787,920` B TX conserved 1:1 with `6/0/0`
  worker vmstat delta). This confirms that the earlier `r30`/`r50` coding
  failures came from raw `/completion` prompts rather than `/v1/chat/completions`
  quality, while full 164-task 32K release qualification remains separate.

### Full 4-model USB4 recovery, MiniMax 32K chat HumanEval-164, and SDK checks

- **Compact MiniMax FP16 sparse masks enabled by default (`395e4f2df` on
  `llama.cpp-uma`)**: `LLAMA_MINIMAX_COMPACT_MASKS` now defaults on (disable
  with `0`). Verified `minimax-m3` parity with both `compact=1` (`ROCm0` `NMSE`
  `3.32e-07`, `Mixed batch` `0.00e+00`, `CPU` `0.00e+00` / `4.79e-13`; `2/2`
  passed) and `compact=0` (`ROCm0` `NMSE` `4.04e-07`, `Mixed batch` `0.00e+00`,
  `CPU` `0.00e+00` / `1.63e-12`; `2/2` passed), alongside CPU parity on a second host with the default setting
  (`0.00e+00` / `2.79e-12`) and with compact masks disabled
  (`0.00e+00` / `8.20e-13`), and
  `ctest test-hy4-pool-cache` (`0.21 s`, passed).
- **Single-cable USB4 worker-interruption recoveries
  (`--reasoning-format none` for `check_worker_recovery.py`)**:
  - **Hy4 Flash `Q4_K_M` (`angelslim-q4-k-m`, `LLAMA_HY4_POOL_CACHE=1`, `32K
    Q8_0` KV)**: pre-check passed, `check_worker_recovery.py` detected `early
    EOF` in `0.067 s`, post-recovery restart succeeded (`6/0/0` head vmstat
    delta, `90,718,286,545` B TX / `9,451,088` B RX).
  - **MiniMax M3.1 Flash `Q3_K_M` (`30,31` split, `Q4_0` KV, `32K`)**:
    pre-check passed (`<mm:think></mm:think>46`), `check_worker_recovery.py`
    detected `early EOF` in `5.11 s`, post-recovery restart succeeded
    (`<mm:think></mm:think>42`), `9/0/0` head and `52/0/0` worker vmstat
    deltas, and `199,067,967,452` B TX / `12,007,424` B RX conserved `1:1`.
- **Matched chat-framed Hy4 HumanEval-16 diagnostic (`usb4-qual-r57`)**:
  over live single-cable USB4 (`8192` ctx, `Q8_0` KV, `LLAMA_HY4_POOL_CACHE=1`,
  `/v1/chat/completions`, `reasoning_budget_tokens=0`), `angelslim-q4-k-m`
  (`Q4_K_M`) scored **`16/16` (`100.0%`)** (`59.08 s` load, `1,330` tokens in
  `104.15 s`, `1/0/0` head vmstat, `45,849,610,064` B TX / `718,523,056` B RX)
  vs. `nace-iq3-xxs` (`IQ3_XXS`) **`15/16` (`93.75%`)** (`34.05 s` load,
  `1,888` tokens in `130.50 s`, `5/0/0` head and `0/0/0` worker vmstat,
  `25,925,501,909` B TX / `999,219,092` B RX conserved `1:1`).
- **Full 164-task 32K matched chat-framed MiniMax HumanEval**:
  over live single-cable USB4 (`32768` ctx, `Q4_0` KV, `-ts 30,31`,
  `LLAMA_MINIMAX_COMPACT_MASKS=1`, local XFS NVMe weights, `/v1/chat/completions`
  `temperature=0`, `seed=1`, `max_tokens=512`, `reasoning_budget_tokens=0`,
  sandboxed execution via `humaneval-execution.py`, worker restored):
  - **`Q3_K_M` candidate**: **`148/164` (`90.24%`)**, `136.19 s` load,
    `16,696` tokens in `2,168.14 s`, `31/0/0` head vmstat delta,
    `105,393,723,632` B TX / `14,211,223,688` B RX.
  - **Pinned `UD-IQ3_S` baseline**: **`149/164` (`90.85%`)**, `125.17 s` load,
    `16,998` tokens in `2,114.43 s`, `56/0/0` head vmstat delta,
    `97,834,536,783` B TX / `14,461,892,776` B RX (`delta: -0.61 pp`,
    combined `203,228,260,415` B RX / `28,673,116,464` B TX conserved `1:1`
    with `19/0/0` worker vmstat delta and zero swap-outs or OOM kills).
- **Authenticated OpenAI and Anthropic SDK checks over single-cable USB4**:
  using `openai` `3.62.2` and `anthropic` `2.16.0`, both **ERNIE 5.5 Flash Preview
  Dense-Q8** (`ernie-5-5-flash-preview-2node`, `32K F16` KV, `0/0/0` head /
  `2/0/0` worker vmstat, `74,440,301,933` B TX / `152,443,100` B RX conserved
  `1:1`) and **Qwen3.8 Flash Next `IQ4_NL`** (`qwen3-8-flash-next`, `32K Q8_0`
  KV, `9/0/0` head / `9/0/0` worker vmstat, `37,060,812,258` B TX /
  `656,364,028` B RX conserved `1:1`) passed `401` unauthorized rejection,
  `/v1/models`, `/v1/chat/completions` (non-stream + SSE), `/v1/completions`
  (non-stream + SSE), `/v1/responses` (non-stream + SSE), and Anthropic
  `/v1/messages` (non-stream + SSE).

### Bonded USB4 recovery and 32K measurements

Two USB4 links negotiated 40.0 Gb/s each for 80.0 Gb/s aggregate. Both hosts
used the same runtime with `llama.cpp-uma` `395e4f2df` and `usb4-rdma`
`0bb20b0`. The build enabled `LLAMA_HY4_POOL_CACHE` and
`LLAMA_MINIMAX_COMPACT_MASKS` by default.

- **Bonded USB4 `rpc-stream.py` (`0bb20b0`, 8 rounds, CRC32
  verified)**: with default 1-window sends, `4,096` B after `1,000 ms` idle
  measured **`176.89 µs`** p50 (`412.73 µs` p99) and `16,777,233` B bulk
  measured **`12.26 Gbit/s`** (`10.94 ms` p50). Enabling `USB4_RPC_PIPELINE_SEND=1`
  measured **`182.68 µs`** p50 idle and **`12.67 Gbit/s`** bulk (`10.59 ms`
  p50, vs `7.12 Gbit/s` single-cable), with cumulative `302,063,922` B (`cable0`
  `150,999,193` B + `cable1` `151,064,729` B) and `144` B checksum ACKs (`72` +
  `72` B) conserved `1:1`.
- **Two-node bonded USB4 32K matrix (`395e4f2df` + `0bb20b0`,
  local NVMe weights, `0/0/0` swap-ins/swap-outs/OOM kills on
  both hosts across all 10 phases)**:
  - **Leg A (`286,462,533,265` B TX /
    `1,417,508,580` B RX conserved `1:1` across `cable0` `143.02 GB` /
    `714.88 MB` and `cable1` `143.44 GB` / `702.63 MB`)**:
    - **ERNIE 5.5 Flash Preview Dense-Q8 (`32K F16` KV)**: `63.07 s` load
      (vs `96.10 s` single cable), `106.23 s` TTFT (`306.06` prefill vs
      `261.49`), `10.28` decode tok/s, `8/8` template & `8/8` chat canaries; SDK
      `6/6` routes; 20-request bonded soak **`20/20` passed (`16.144 s`, p50
      `0.805 s`)**; `check_worker_recovery.py` **`0.117 s`**.
    - **Hy4 Flash `angelslim-q4-k-m` (`32K Q8_0` KV, default pool cache)**:
      `40.05 s` load (vs `59.06 s`), `100.20 s` TTFT (`324.48` prefill vs
      `287.34`), `7.71` decode tok/s under sustained back-to-back thermal
      pacing, `1/3` raw canaries (`retrieval: true`); SDK `6/6` routes
      (`--reasoning-format none`); recovery **`0.075 s`**.
    - **Hy4 Flash `nace-iq3-xxs` (`32K Q8_0` KV, default pool cache)**:
      `23.03 s` load (vs `32.03 s`), `99.13 s` TTFT (`328.00` prefill vs
      `285.13`), `8.80` decode tok/s, **`3/3` canaries**.
  - **Leg B (`312,442,092,800` B TX /
    `5,810,761,472` B RX conserved `1:1` across `cable0` `155.61 GB` /
    `2.91 GB` and `cable1` `156.83 GB` / `2.90 GB`)**:
    - **Qwen3.8 Flash Next `IQ4_NL` (`32K Q8_0` KV)**: `36.05 s` load (vs
      `52.07 s` single cable), `37.31 s` TTFT (`871.68` prefill vs `730.81`),
      `20.56` decode tok/s, **`3/3` canaries**; SDK `6/6` routes; 20-request
      bonded soak **`20/20` passed (`8.666 s`, p50 `0.440 s`)**; recovery
      **`14.94 s`**.
    - **Qwen3.8 Flash Next 9-shard (`configs/2-node.json`, `32K Q8_0` KV)**:
      `28.04 s` load, `39.01 s` TTFT (`833.59` prefill), `21.31` decode tok/s,
      `2/3` raw canaries (`arithmetic: true`, `retrieval: true`).
    - **MiniMax M3.1 Flash `Q3_K_M` (`32K Q4_0` KV, `-ts 30,31`, default compact
      FP16 masks)**: `92.13 s` load (vs `137.17 s` single cable), `205.99 s` TTFT
      (`157.84` prefill), `6.95` decode tok/s, **`3/3` canaries**; SDK `6/6`
      routes (`--reasoning-format none`); recovery **`5.25 s`**.
- **Full 164-task 32K matched chat-framed Hy4 HumanEval**: over bonded USB4
  (`32768` ctx, `Q8_0` KV, `humaneval-execution.py`, `0/0/0` vmstat deltas on
  both hosts across both arms):
  - **`angelslim-q4-k-m` (`Q4_K_M`)**: **`153/164` (`93.29%`)**, `40.06 s` load,
    `13,417` tokens in `1,048.87 s`, `51,164,941,581` B TX / `7,403,425,280` B
    RX conserved `1:1`.
  - **`nace-iq3-xxs` (`IQ3_XXS`)**: **`151/164` (`92.07%`)**, `23.03 s` load,
    `20,290` tokens in `1,366.08 s` (delta `+1.22 pp`, `153` vs `151`).
- **One-node 32K and authenticated SDK checks (`395e4f2df`,
  `32K Q8_0` KV, `0/0/0` vmstat deltas)**:
  - **Gemma 4 31B (`Q4_K_M`)**: `6 s` load, `154.42 s` TTFT (`210.55` prefill,
    `7.12` decode tok/s), **`3/3` canaries**, **`6/6` SDK routes**.
  - **Qwen3.8 27B (`lean`)**: `5 s` load, `104.67 s` TTFT (`310.62` prefill,
    `8.00` decode tok/s), **`3/3` canaries**, **`6/6` SDK routes**.
  - **Inkling 2 Mini (`Q5_K_M`)**: `6 s` load, `68.48 s` TTFT (`474.75`
    prefill, `20.06` decode tok/s); reproduced `0/3` canaries and
    `/v1/chat/completions` `<|content_thinking|><|end_message|>` loop under
    `reasoning_budget_tokens=0` (with `5/6` SDK routes passing: `401`, `/v1/models`,
    `/v1/completions`, `/v1/responses`, `/v1/messages`), consistent with the
    December 2 `reasoning_effort=none` behavior note above.

### Two-node decode bandwidth at 32K

The GGUF inventories count one read of the dense and shared weights and
the selected routed experts per token. The Flash Next draft block is
disabled. The estimate counts one input embedding row where a separate
output tensor exists and excludes the lazy Engram tables. It assumes
serial layer placement and uses the slower measured streaming rate of
242.63 GB/s. KV, activation traffic, kernel launches, and RPC are outside
this estimate. The observed column uses the native 32,512-prompt-token,
64-output-token TCP runs above.

| Model | Active weight GB per token | Weights-only tok/s | Observed tok/s | Observed share |
| --- | ---: | ---: | ---: | ---: |
| Flash Next pooled Q4, draft off | 5.78 | 41.95 | 20.27 | 48% |
| MiniMax Q3, shared mask views | 16.68 | 14.55 | 7.63 | 52% |
| Hy4 IQ3_XXS | 8.65 | 28.05 | 9.21 | 33% |
| ERNIE MXFP4/BF16, built-in chat | 19.61 | 12.38 | 7.43 | 60% |

Hy4 has the largest gap to its weights-only estimate, about 73 ms per
token. In an approximately six-second decode sample, head GPU busy was
53% median, receive averaged 15.6 MB/s and transmit averaged 10.5 MB/s.
The head cgroup recorded zero major faults in that interval. MiniMax
with shared views averaged 86.2 MB/s head transmit and 16.1 MB/s receive,
with 43.5% median GPU busy. These interface averages leave room on the
10 Gbit/s link. The samples cannot resolve per-call RPC stalls or the
cost of Hy4's Engram lookup.

The MiniMax leading-Q6 trial adds 176.95 MB of active weights, or 0.73 ms
per token at the streaming rate. The full ERNIE dense-Q8 plan cuts 5.95 GB
from the active estimate and raises the weights-only rate to 17.77 tok/s.
If the rest of the measured latency holds steady, that saves about 24.5 ms
per token and yields 9.08 tok/s. All three changes have now been measured on
two nodes. ERNIE dense-Q8 achieved `10.50` vs `7.44` baseline decode tok/s
(`+41.0%`). The MiniMax one-chunk English F16 diagnostic showed `+10.97%` PPL.
The Hy4 pool cache achieved `14.15` decode tok/s on `Hy4-flash-IQ3_XXS.gguf` (`50%`
of the `28.05` tok/s weights-only rate).

### Worker startup

The failing worker launch had a read-only root without a writable `/tmp`.
Using the same ROCm libraries, a test allocated 33,414 and 94,000 MiB buffers
and attempted a padding write and segmented upload. Both padding writes
failed without a writable `/tmp`, including with unlimited memlock. Both
sizes passed with the Compose-style `/tmp` tmpfs while the root stayed
read-only. The subsequent TCP runs loaded both complete GGUFs.

## December 2 physical screen

The two Ryzen AI Max+ 395 nodes sustained 242.63 and 243.26 GB/s on the
1 GiB streaming read, or 94.8% and 95.0% of the nominal 256 GB/s link.
Register-resident FP16 WMMA reached 51.38 and 52.24 TFLOP/s, or 85.6%
and 87.1% of the published 60 TFLOP/s peak. These ceilings apply to the
corresponding microbenchmarks. [AMD Ryzen AI Max+ 395 specifications](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html) · [RDNA3 and RDNA3.5 WMMA reference](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html).

| Model and weights | Prefill at 512 tok/s | Decode at 64 tok/s |
| --- | ---: | ---: |
| Gemma 4 31B Q4_K_M | 294.06 | 11.26 |
| Qwen3.8 27B Halo lean | 365.52 | 13.37 |
| Inkling 2 Mini Halo Q5_K_M | 582.94 | 31.69 |
| Qwen3.8 Flash Next Halo mixed | 570.76 | 26.75 |

These are native ROCm smoke measurements with three repetitions and Q8_0
KV. The first three rows used the staged benchmark binaries. The Flash Next
row used the ERNIE-capable study build. Host swap-ins occurred during the
screen. Use clean paired serving runs for tier qualification.

| F16 lightning indexer, 64 heads, one token | Stock | Fused heads | Lower kernel time |
| --- | ---: | ---: | ---: |
| 4,096 keys | 13.62 µs | 10.24 µs | 24.8% |
| 65,536 keys | 148.14 µs | 127.88 µs | 13.7% |

Mean timings come from two interleaved runs per arm. The gfx1151 variant
reduces the weighted head scores in Wave32 registers, removing the shared
score tile and one barrier per head chunk. It passed CPU comparisons on an
8,193-key tail and a four-token 32,768-key case. Use
`GGML_HIP_HALO_LID_FUSED_HEADS=1` to opt into this dispatch during qualification.

GSQ refined one real Q3_K tensor in the Halo lean Qwen artifact. It
reduced the activation-weighted reconstruction score from 11.37057 to
11.37029. Both GGUFs were 16,462,467,456 bytes. The matched HIP smoke
measured 362.18 and 356.57 prefill tok/s, then 13.37 and 13.36 decode
tok/s for the seed and GSQ builds respectively. Two 512-token perplexity
windows measured mean KLD 0.000636 relative to the seed and 96.67% top
token agreement. The host recorded swap-ins during the timed screen.

ROCprofiler's Qwen 27B decode trace recorded 1,245.83 ms of summed GPU
kernel time. Quantized matvec accounted for 1,169.83 ms (93.9%), gated
DeltaNet for 20.94 ms (1.7%), and activation quantization for 11.32 ms
(0.9%). The layer weights and output projection in the lean GGUF total
15.74 GB. Reading them once per token gives a weight-streaming estimate
of 16.27 tok/s at nominal bandwidth and 15.42 tok/s at measured bandwidth,
before KV and activation traffic. The measured 13.37 tok/s is 86.7% of
the latter estimate. Decode tuning should concentrate on reducing
quantized matvec traffic across the full token step.

A three-layer ERNIE 5.5 Flash Preview slice using real publisher weights
and 16 routed experts loaded and ran on ROCm after the converter preserved
MXFP4 and the empty indexer cache skipped rotation. With F16 KV, it processed
512-token prefill at 3,009.43 tok/s and a 32-token decode at 60.35 tok/s.
The slice covers compressed and indexed attention. The full 43-layer model
requires its own throughput and quality run.

On the same slice, RCO compared native logits from two single-projection
Q3_K to Q4_K upgrades. It assigned Q4_K to `blk.0.ffn_up.weight` and kept
`blk.0.ffn_gate.weight` at Q3_K. The assignment used the full 1,513,775,772-byte
tensor payload budget. The optimizer used logit deltas from eight calibration
rows. Measure held-out whole-model quality before selecting this recipe.

The 189.9 GB MiniMax M3.1 Flash Q3 study artifact failed both early two-node TCP
RPC loading attempts. The second used a 30:31 layer split and non-mmap
loading. The worker rejected a host-to-device upload with a ROCm invalid
argument error. Paging counters increased on both hosts during that attempt.
The head exited before producing benchmark results.

The 103.38 GB Flash Next pooled Q4 artifact reached 678.05 prefill and
21.64 decode tok/s at depth zero in the December 1 TCP archive. With the
new native build the worker ran out of ROCm memory during tensor padding
initialization both with its default SDMA setting and with SDMA disabled
in both containers. The archived binaries reproduced the allocation failure
in the read-only worker setup. The authenticated screen above used a worker
with writable scratch.

The locked Hy4 Flash IQ3_XXS transfer resumed from the archived partial file.
The outstanding ranges repeatedly timed out. The complete control and the
higher-precision comparison still need verification before a matched run.

The single-cable USB4 RPC screen verified the data in every 16 MiB + 17-byte
transfer. The optional send pipeline changed application throughput from
7.08 to 7.12 Gbit/s, about one-third of the repository's measured 2.68 GB/s
raw-device rate per cable. The secondary link timed out during kernel DMA
activation, including with fresh paired endpoints. A scoped controller reset
preserved the primary link. The secondary peer still needs to enumerate
before another bonded CRC and throughput run.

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
| UMA solver (`e70fe83d`), default waves | 19.33 | 193.35 | 4.40 | 147.28 | 4.32 |
| UMA Q5_K_M (`5b61e13d`) | 19.64 | 184.64 | 4.31 | 117.98 | 4.44 |
| UMA solver, one row wave | 19.33 | 211.70 | 4.31 | 144.62 | 4.34 |
| UMA solver, two row waves | 19.33 | 204.75 | 4.36 | 156.11 | 4.42 |

The published quant led decode at both depths. The UMA solver with two
row waves improved its own 8,192-depth prefill by 6.4% and decode by
2.4%, with a 0.9% decode slowdown at depth zero. All reverse-order arms
recorded zero swap or OOM events. The first publisher, solver default,
and solver one-wave arms recorded host paging. The paired screen leaves
runtime selection pending clean paired evidence and matching quality.

## Matched 32K Gemma quantization screen

A second Strix Halo node ran Unsloth's Q4_K_M and both UMA builds using
llama.cpp-uma `b425fb9ac`, Flash Attention, 256-token microbatches, and
one 32,768-token slot with Q8_0 KV. All 61 layers offloaded to ROCm on
every arm. Each entry gives the median of two uncached requests per
prompt length. Each request generated 64 tokens.

| Artifact | Size, GB | Prefill tok/s at 512 | Decode tok/s at 512 | First token at 512, s | Prefill tok/s at 30,720 | Decode tok/s at 30,720 | First token at 30,720, s | Host swap-ins during timings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unsloth Q4_K_M (`38bd64c8`) | 18.32 | 133.16 | 3.57 | 4.52 | 77.59 | 2.69 | 395.94 | 59 |
| UMA Q4_K_M (`48e5ac96`) | 18.32 | 113.23 | 3.66 | 5.13 | 77.50 | 2.70 | 396.42 | 61 |
| UMA IQ4_NL (`dd6b43a9`) | 17.65 | 180.33 | 3.64 | 3.74 | 75.71 | 2.88 | 405.79 | 33 |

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

The first node completed a separate depth sweep with the same UMA Q4_K_M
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
| UMA Q4_K_M (`48e5ac96`) | 17,419.8233 | 560.8305 |
| UMA IQ4_NL (`dd6b43a9`) | 8,608.5283 | 495.3134 |

IQ4_NL lowered perplexity by 51.8% in English and 16.5% in Korean relative
to the publisher control. This cleared the threshold to start the matched
164-task HumanEval and nine-canary comparison on the same backend.

A first-node cross-check used the same UMA Q4_K_M weight and the first four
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
artifacts. [Pinned weight locks](../src/dubu_llm/_assets/searches/qwen3-8-27b.json)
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
| Inkling 2 Mini UMA mixed quant | 653.39 | 629.00 | 30.96 | 26.88 |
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
the UMA HIP series. Candidate `c8a9dfe8b` adds single-token Q8_0, Q4_K,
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

| Model | Stock HIP | UMA control | One wave | Two waves | Four waves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 Flash Next IQ4_NL | 26.247 | 26.258 | 26.346 | 26.295 | 26.336 |
| MiniMax M3.1 Flash Maya-XS-IQ1_S | 15.010 | 14.992 | 15.051 | 15.132 | 15.084 |
| Gemma 4 31B IT Q4_K_M | 11.230 | 11.234 | 11.277 | 11.263 | 11.233 |
| Inkling 2 Mini UD-Q4_K_M | 31.270 | 31.181 | 31.448 | 31.334 | 31.249 |

Rates are decode tokens/s. The UMA control uses the same study build
with the layout switch off to isolate the kernel change. On Gemma and
Inkling, the standalone `d3431272f` UMA build measured 11.239 and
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
greedy requests matched stock and the UMA control. The NVFP4 operator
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

Clean upstream is `918fe468d`. The UMA arms used the preceding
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

| Model | Stock | UMA control | One capture | 128-node capture | Direct dispatch |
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
same split GGUF files under clean upstream `918fe468d` and UMA study
`c8a9dfe8b`. All 49 Flash Next layers and 61 MiniMax layers ran on
gfx1151. Both hosts were set to 80 W for STAPM and the fast and slow
power limits, and 90 °C for Tctl. Flash Next used lazy token table
loading. Both builds used Q8_0 KV, Flash Attention, and microbatch 256.
The rates are means from two repeats per cell at zero starting depth.

| Model | HIP build | pp512 | pp2048 | tg96 | Change in tg96 vs stock |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8 Flash Next IQ4_NL | Stock | 517.35 | 589.99 | 26.06 | |
| Qwen3.8 Flash Next IQ4_NL | UMA, one wave per block | 519.37 | 583.36 | 26.40 | +1.29% |
| MiniMax M3.1 Flash Maya-XS-IQ1_S | Stock | 156.82 | 175.19 | 14.96 | |
| MiniMax M3.1 Flash Maya-XS-IQ1_S | UMA, two independent waves per block | 153.47 | 170.27 | 15.07 | +0.72% |

The UMA rates equal 64.6% and 69.4% of the earlier weights-only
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
| Gemma 4 31B UMA Q4_K_M | 283.00 | 11.22 | 0 |
| Qwen3.8 27B UMA Q5_K_M | 330.98 | 11.32 | 0 |
| Inkling 2 Mini UMA mixed Q4 | 632.63 | 31.07 | 1 |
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
