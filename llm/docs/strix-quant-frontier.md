# Strix Halo quantization frontier

The first campaign uses Qwen3.8 27B from the BF16 snapshot in
`catalog/checkpoint-lock.json`. The transfer check uses the pinned Google
Gemma 4 31B IT BF16 snapshot. Results apply to these checkpoints, the pinned
HIP runtime, and the recorded workload.

## Qwen physical screen

The first screen uses twelve 512-token windows each from the archived
WikiText and MATH-500 inputs and the appliance's source pin `1715275`.
Throughput is the median of three native samples per cell. These
measurements describe the tradeoffs on the diagnostic inputs. The screen
recorded paging and lacks sealed-holdout and process-level repeat evidence.

| Artifact | GGUF bytes | Prose KLD | Reasoning KLD | Prefill 2048 tok/s | Decode 64 tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy Unsloth UD-Q4_K_M | 16,464,440,224 | 0.007192 | 0.090112 | 360.31 | 12.841 |
| Current Unsloth UD-Q4_K_M | 16,564,259,744 | 0.006615 | 0.074547 | 358.04 | 12.762 |
| Retained UMA gfx1151 fixed recipe | 19,275,764,096 | 0.011776 | 0.053302 | 353.45 | 11.269 |
| Stock Q4_K_M | 17,005,351,104 | 0.020098 | 0.155525 | 331.84 | 12.612 |
| Pure Q4_K, retained imatrix | 15,388,066,176 | 0.020035 | 0.101510 | 358.02 | 13.831 |
| Protected FFN down | 16,367,604,096 | 0.012273 | 0.082371 | 362.22 | 12.990 |
| Gate edges raised to Q4_K | 16,401,027,456 | 0.011735 | 0.071944 | 361.44 | 12.914 |
| Up edges raised to Q4_K | 16,401,027,456 | 0.012369 | 0.080343 | 361.47 | 12.949 |
| Gate and up raised to Q4_K | 16,729,690,496 | 0.010733 | 0.077261 | 359.41 | 12.759 |
| Q5_K_M, retained imatrix | 19,635,966,336 | 0.004233 | 0.041184 | 322.09 | 11.115 |

Raising gate and up precision across all affected layers lowered prose KLD
by 12.5% from the protected-down seed. At identical bytes, the gate-edge
change gave lower mean and p99 KLD in both corpora than the up-edge change.
The larger gate/up build stayed within 1.2% of legacy Unsloth across the six
throughput medians. Its prose KLD and prose p99 were still 49.2% and 51.1%
higher. Calibrated Q5_K_M improved both mean KLDs and lost 10.6% of 2048-token
prefill and 13.4% of decode at depth zero. Pure Q4_K gained 7.7% in decode
at depth zero and increased both mean KLDs.

The current Unsloth control reduced the legacy point estimates for mean KLD
by 8.0% on prose and 17.3% on reasoning. The paired 95% intervals from twelve
windows included zero for both. It remains the stronger Q4_K_M reference by
observed KLD in this screen.

The BF16 input SHA-256 is
`ef0a31617483c41be447d5f4040db04db54d2aab4a9489f064daff2b4aa7d93c`.
The retained imatrix is
`a6b6e5a7c61dd848018829f76a89cbffdce382ac9206eeecdd07c0bb5ae92348`.
The matrix metadata records 253 chunks of 512 tokens. The run records
preserve the matrix, exact rules, model hashes, build commands, and all
six throughput cells per artifact.

### Publisher-size fused probe

`bin/strix_qwen_fused_rules.py` maps the legacy Unsloth control's 674 shared
tensor types onto the UMA BF16 reference and derives a type for each of its
96 fused projections. It preserves the publisher type where both segments
agree. For the 25 mixed projections the allocator minimizes a row-weighted
squared difference in nominal bits per weight under the published
16,464,440,224-byte file ceiling. The proxy captures precision and storage.
Quality and throughput require matched model runs.

```sh
PYTHONPATH=. python3 bin/strix_qwen_fused_rules.py \
  "$BF16" "$PUBLISHED" "$RULES" "$RECEIPT"
```

The `b425fb9ac` quantizer dry run matched all 770 exact rules and measured
15,689.35 MiB of tensor payload at 4.8173 bits per weight. The completed
GGUF matched all 770 assignments and is 16,462,467,456 bytes, which is
1,972,768 bytes below the publisher control. Its SHA-256 is
`04ef65179d03f829c064c9c3e6e21200bdb7c00fea289d092e62e9802b1c8bda`.

The fused build used the retained 253-chunk importance matrix. The input
embedding, output, and seven projections in the last next-token prediction
block had no importance entries. The matched serving profile disables
speculative decoding. Use the measured serving, bilingual perplexity,
HumanEval, and chat canaries to decide promotion.

## Calibrated Inkling Q5 candidate

The `b425fb9ac` quantizer used the pinned Inkling 2 Mini BF16 conversion
`5b93a91d` and the 867-chunk importance matrix `35ba8a57`. It generated
`Q5_K_M` with `--imatrix` and `--max-buffer-size 1024`. All 704 output
tensor shapes and types matched the native dry run.

| Artifact | GGUF bytes |
| --- | ---: |
| Publisher control (`78fcedcf`) | 16,610,544,608 |
| Calibrated UMA Q4 (`019157a5`) | 17,627,940,832 |
| Calibrated UMA Q5_K_M (`c8d079c1`) | 19,906,436,704 |

The Q5 artifact has 189 Q5_K tensors and 24 native fallback tensors,
split equally between Q5_1 and Q8_0. Compare the three artifacts on matched
32K, Q8_0 KV serving and bilingual held-out scoring before ranking them.

## Inputs and baseline

Use the release-pinned `llama.cpp-uma` converter and inference tools. Save
the conversion receipt, image and binary identities, ROCm and kernel version,
device architecture, and the source and GGUF hashes. A converted reference
needs verified source precision even if the GGUF reports BF16. Record
tokenizer differences, fused tensor dimensions, and embedded or external MTP
before comparing capabilities. Primary measurements use text-only inference,
a shared template, and disabled speculation.

`bin/verify_qwen_fusion.py SOURCE REFERENCE RECEIPT` checks sampled BF16
rows across both fused projection families, including the tiled value-head
permutation, against the originating Safetensors shards. It also verifies
the vocabulary IDs and BPE merges against the publisher tokenizer.

`searches/qwen3-8-27b.json` pins legacy and current Unsloth artifacts and
BaseQuant Medium. Use the current UMA catalog build and pinned stock
`Q4_K_S`, `Q4_K_M`, and `Q5_K_M` as local controls. Preserve their original
bytes and type layouts. Download one published control at a time when the
execution filesystem holds only one working GGUF.

Unsloth describes selective per-layer precision, curated chat calibration,
and separate Wikipedia KLD and MMLU evaluation. Its Qwen release exposes
an imatrix, and the GGUF headers expose the realized tensor layout. The
exact model-specific calibration text and allocation procedure need a
public artifact before they can be considered reproduced.
[Unsloth Dynamic GGUF method](https://www.unsloth.ai/blog/dynamic-v2)

Bartowski publishes rendered Qwen calibration text and an imatrix, and
compares 512 and 2048 contexts. Its Qwen card states that the imatrix does
not exercise MTP. BaseQuant publishes same-size KLD comparisons using
matched full-precision continuations and resampling by prompt.
[Bartowski calibration](https://huggingface.co/blog/bartowski/imatrix-dataset),
[Bartowski Qwen model card](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF),
[BaseQuant evaluation](https://huggingface.co/blog/basecompute/base-quant-v1)

## Run a matched screen

Reserve the physical GPU through the site's native-run lock. Use a
dedicated worktree and scratch outside Git. Ensure the scratch filesystem
can accommodate the largest transient model and logits plus the site's
reserve. Use a recorded thermal guard and collect paging and placement
evidence separately.

```sh
dubu-llm quant fetch-refs qwen3-8-27b --only unsloth-ud-q4_k_m \
  --output "$STORE/references" --aria2
dubu-llm quant fetch-corpora qwen3-8-27b --output "$STORE/corpora-src" --aria2
hf download --repo-type dataset Salesforce/wikitext \
  wikitext-103-raw-v1/train-00000-of-00002.parquet \
  --revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --local-dir "$STORE/corpora-src/wikitext-train"
PYTHONPATH=. python3 bin/strix_frontier_corpora.py \
  "$REFERENCE" "$STORE/corpora-src" "$STORE/corpora"
PYTHONPATH=. python3 bin/strix_frontier.py "$MANIFEST" "$RECEIPTS" "$SCRATCH"
```

The screen manifest names `reference`, `ctx`, `chunks`, `corpora` (label to
rendered text path), `speed` (prompt lengths, decode tokens, context depths,
and repetitions), and ordered `trials`. Each trial takes either a `model`
path with an optional `sha256` or a `recipe` with `base`, `imatrix`,
`rules`, optional `pure`, and optional `ceiling_bytes`. Mark only stock
baselines with `stock_control`. Set `speed` to false for quality-only probes.
Use exact-match substitutions with a checked match count to vary one group
while preserving the rest of a seed rules file.
Continue an interrupted stage with identical inputs and native binaries.
Keep the command logs, input fingerprints, exact rules, output tensor types,
weight hashes, and individual measurements.

Compare calibration contexts on the same rendered file and exact token
budget. The Qwen spec uses a shared `selection_seed` across its two context
variants. Keep a fixed layout for that experiment. A no-imatrix build and a
prose-enriched imatrix supply separate comparisons. Preserve a distinct
confirmation split and record document and prompt overlap checks before
the search. The archived WikiText and math inputs are diagnostic screens.

Use the native dry-run to learn quantizable tensor families and actual
fallback types. Start from uniform Q4_K and a measured mixed seed. Rank
individual group changes by KLD delta and actual byte cost, and use the
allocator to propose mixes at the locked control sizes and larger sizes
that fit the deployment. Check any
activation-weighted ranking against matched end-to-end probes before using
it to remove candidates. Trace real kernel dispatch separately from timing
and compare kernel or runtime changes with identical GGUFs.

`bin/strix_reconstruction.py REFERENCE CANDIDATE IMATRIX RECEIPT` samples
the dense weights with the pinned backend's Python GGUF dequantizer. It
uses input activation second moments per observation and records unmatched
tensors. Compare the same tensor set when layouts differ. Both the quality
and throughput objectives exclude size in a
search spec with `win.size_slack_pct` set to null.

## Confirm gains

Freeze candidate hashes before confirmation. Verify deployment fit with full
offload and the configured context, slots, cache, embedding placement, and
memory reserve. Record peak memory and paging under concurrency.
Use separate prefill and decode
cells with matched offload, cache, batch, microbatch, and context settings.
Run independent counterbalanced process repeats. Score matched token
positions per domain, including mean and tail KLD and long-context KLD. Record
code, tool calls, math, and long-context generation separately.

The retained Inkling mixed artifact (`019157a5`) scored 103/164 on
HumanEval against 114/164 for the pinned Unsloth control. It failed the
coding gate despite similar perplexity. The earlier Qwen publisher
comparison used different candidate weights from the staged Q5_K_M build
and does not clear that build's holdout gate.

The primary Strix profile uses one 32,768-token slot. Run four 32,768-token
slots as a separate concurrency check. Use a dedicated loopback port and the
embedding and runtime reserve for the profile.

```sh
PYTHONPATH=. python3 bin/strix_frontier_fit.py "$MODEL" "$RECEIPTS/fit-1" \
  --context 32768 --slots 1 --decode 64 --port 41911 --reserve-bytes "$RESERVE"
PYTHONPATH=. python3 bin/strix_frontier_fit.py "$MODEL" "$RECEIPTS/fit-4" \
  --context 32768 --slots 4 --decode 64 --port 41914 --reserve-bytes "$RESERVE"
```

`bin/strix_frontier_fit.py MODEL OUTPUT --reserve-bytes BYTES` runs the
4096-token, four-slot serving geometry on a dedicated loopback port and
records full offload, memory, thermals, concurrent outputs, and paging.
Include the deployment's embedding and runtime reserves in `BYTES`.
On a leased Strix Halo node, `strix_frontier_fit.py --ryzenadj PATH`
uses the node's RyzenAdj executable to apply `--power-target-watts`
to the package and optionally `--package-temperature` to the firmware Tctl
limit. It requires firmware readback, preserves tighter existing limits,
and restores the prior values when the fit workload exits. The fit receipt
records both sets of limits.

`dubu_llm.quantsearch.confirmation.compare` takes exact `bytes` and a
`samples` mapping for each artifact. The protocol maps each metric to
`speed`, `mean-kld`, `p99-kld`, or `task`. Use shared document IDs with
arrays of per-token KLD, run-block IDs with throughput, and task IDs with
pass/fail scores. Use a paired block bootstrap with simultaneous intervals
and exact discordance bounds for binary tasks. Report missing evidence as
inconclusive. Bind the candidate's `fits` entries to physical deployment
receipts by profile. A win requires verified fit, no meaningful regression
within the 2% KLD and throughput margins and the 3-point task margin, and a
credible quality or throughput improvement. GGUF bytes are reported for
capacity planning and recipe reproduction.

The optional [KLD export patch](../benchmarks/llama-perplexity-blocks.patch)
writes native per-token KLD in input-block order when `LLAMA_KLD_BLOCKS`
names an output file. Keep its source and binary identity in the quality
receipt. Read the export with `confirmation.load_kld_blocks` and bind its
block IDs to the actual tokenized documents. Keep that instrumented build
separate from throughput timing.

## Run the 32K campaign

Run `bin/strix_calibration.py CONFIG OUTPUT` with the site's existing native
lock, device paths, pinned tools image, BF16 file and task-owned Podman storage.
The config supplies `lease`, `devices`, `image`, `reference`, `podman` (the
command prefix), `corpora` (the public and prose paths), `tokens` and
`segment_tokens`. The runner proves the pinned tool's merge on disjoint
segments before processing the full range. It checks each dense tensor's
observation count and keeps failed attempts. Record the input fingerprints
and preserve completed matrices in durable task storage.

```sh
bash benchmarks/build_strix_instruments.sh "$PINNED_SOURCE" "$NATIVE_UMA" "$INSTRUMENTS"
export LD_LIBRARY_PATH="$INSTRUMENTS:$NATIVE_UMA/lib:$ROCM_LIB"
export STRIX_BENCH_LIBRARY="$INSTRUMENTS/libllama-bench-impl.so"
export STRIX_KLD_LIBRARY="$INSTRUMENTS/libllama-perplexity-impl.so"
PYTHONPATH=. python3 bin/strix_frontier_blocks.py "$TIMING_PROTOCOL" "$RECEIPTS/timing"
PYTHONPATH=. python3 bin/strix_frontier_quality.py "$QUALITY_PROTOCOL" "$RECEIPTS/quality" "$SCRATCH"
PYTHONPATH=. python3 bin/strix_frontier_confirm.py "$FROZEN_PROTOCOL" "$RECEIPT_INDEX" "$VERDICTS"
```

The timing protocol maps `models` to staged GGUF paths and sets
`context_capacity` to 32768, `blocks` to 16 and `max_attempts` to 32.
Measure settings or backend changes in separate pairs using per-arm
`runtime`, `cache` or `env` overrides. The quality protocol pins `reference`
and `artifacts` by path, bytes and SHA-256. Each domain names ordered packs
with `label`, `context`, `text`, `input` identity and `block_ids`. Use one
independent window per 32K pack. The standalone quality runner keeps one
BF16 log-probability file at a time and records the exact token-ID digests.

The verdict protocol supplies `controls`, `candidates`, `artifacts`, `metrics`,
`profiles`, `required_profiles` and the locked `generation_cases` identity.
The receipt index binds quality and fit to artifact hashes and timing to
specific pairs. Run `bin/strix_frontier_profile.py` separately with the same
lease and a config that names the pinned ROCprof SDK image as `profile_image`.

Run calibration, profiling, timing and fit on reserved Strix hardware.
The governor defaults to a 65 W target. Set `power_target_watts` in the
calibration, profiling or timing config, or use `--power-target-watts` for
fit runs. It sets the hardware power cap where available and reduces GPU
clocks at the power target or at 82°C. On hardware with PPT telemetry
only, four consecutive over-target readings trigger a cooldown. A run
also pauses at 87°C and resumes at 79°C once power falls below 90% of
target. The governor restores the prior device settings on exit. Pauses
count toward wall-clock latency. The 90°C limit remains the emergency
threshold. Keep the thermal trace with each receipt.
[Linux amdgpu controls](https://docs.kernel.org/gpu/amdgpu/thermal.html)

### Interactive tier selection

Build candidate manifests with `dubu-llm model build --context 32768 --slots 1`
and the corresponding measured KV layout. Use `dubu-llm evidence bench-matrix
--profile interactive` with a deployed manifest, image and source pins, and prompt files for 512, 2,048, 8,192 and 30,720 rendered tokens. Pass them with
`--prompt-512`, `--prompt-2048`, `--prompt-8192` and `--prompt-30720`. Use the same text and reasoning budget
across variants of each model. The runner verifies actual token counts after
chat templating and asks the server to disable prompt caching for each timed
request.

To rank confirmed variants, add `interactive` to the frozen protocol with
`model`, `tier`, and `control`. Map each label to its interactive benchmark
receipt in the receipt index's `interactive` object. A split artifact's
identity uses total bytes and the canonical JSON digest of its ordered list
of per-shard byte counts and SHA-256 hashes. Candidates must pass confirmation.
The score combines short and long decode and first-token latency equally.
Within 2% of the highest score, the smaller artifact wins.

For one-node Flash Next set `fit_profile` to the required residency profile.
Use `strix_frontier_fit.py --lazy --verify-resident` to sample storage reads
after warmup and use `control_tier: 2` if the control requires pooling. Admission
requires zero post-warmup storage reads, 15 and 10 median decode tok/s, and
p95 first-visible-token latency within 5 and 180 seconds at 512 and 30,720
tokens respectively. MiniMax uses pooled profiles.

### MiniMax two-node control

The [UD-IQ3_S profile](../src/dubu_llm/_assets/configs/profiles/minimax-m3-1-flash-ud-iq3-s.json)
pins 175,450,454,084 weight bytes across five shards. All five headers
meet the Q3 floor. The profile uses one 32,768-token slot and Q4_0 for K
and V. The model's main and indexer caches total 1.31 GiB at Q4_0 and
2.47 GiB at Q8_0. With 112 GiB visible per GPU, 20 GiB of runtime reserves,
and 2 GiB reserved for the head embedding model, the aggregate budget
leaves about 37 GiB after weights and Q4_0 KV. Physical admission still
depends on layer placement, host memory, and compute buffers.
The historical Maya-XS IQ1_S timing is outside the Q3 campaign.

For the first physical comparison, use a `31,30` layer split on TCP and
one 32K slot. The split covers 60 transformer layers plus output placement.
The header inventory assigns about 80.5 and 82.9 GiB to the head and
worker for UD-IQ3_S. The same split assigns 89.0 and 91.6 GiB for
UD-Q3_K_XL. These estimates exclude KV and compute allocations. Repeat
with Q8_0 and Q4_0 KV at the same placement. Require observed per-node
residency and quality evidence before selecting a serving default.

The pinned publisher headers show these formats across 57 routed layers.
The active payload estimate counts four of 128 experts per tensor. [Unsloth MiniMax GGUFs](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF/tree/b17b7f5459c0b8f127ea12ee774409b282521d6a)

| Publisher artifact | IQ3_XXS tensors | IQ4_XS tensors | NVFP4 tensors | Routed active GB per token |
| --- | ---: | ---: | ---: | ---: |
| UD-IQ3_S | 156 | 12 | 3 | 5.12 |
| UD-Q3_K_XL | 112 | 56 | 3 | 5.61 |

The [local K3 rule](../src/dubu_llm/_assets/catalog/minimax-m3-1-flash-q3-k.types) assigns
Q3_K to all 171 routed gate, up, and down tensors. Two dry runs on
the same packed reference and importance matrix with `b425fb9ac`
changed those 171 types from IQ3_XXS to Q3_K and matched every other
assignment. The K3 layout uses 181,150.56 MiB of tensors and the paired
IQ3 layout uses 162,682.56 MiB. At `31,30`, K3 weights account for 87.27
GiB on the head and 89.63 GiB on the worker before KV and compute
allocations. The packed NVFP4 reference makes this a requantization trial.

#### MiniMax test matrices

Use `dubu-llm evidence minimax-matrix plan plan.json` to generate the 12
deployment cells. Each published GGUF runs with Q4_0 and Q8_0 K/V over TCP,
one USB4 cable (`direct_one`), and two bonded USB4 cables (`bond`). Add
`--local-manifest <path>` to each matrix command to include a local Q3 recipe
in six more cells. Add `--local-k3-manifest <path>` for the separate K3
recipe and six matched private IQ3-to-K3 comparisons when both are supplied.
Run `verify-weights --cell <cell> --weights-root <dir>
<receipt>` on the model host to check the shard hashes, all tensor headers
and the expected KV allocation. A local recipe needs that receipt to run.

Export a cell with `manifest --cell <cell> <file>`. Start the matched native
build with one 32,768-token slot, batch 2,048, microbatch 256,
`--device ROCm0,RPC0 --split-mode layer --tensor-split 31,30`, flash attention
on, and prompt caching and context shifting disabled. Use the cell's K and V
type and select its physical transport. Run the collector against the
authenticated loopback endpoint:

```sh
dubu-llm evidence minimax-matrix run --cell "$cell" --phase screen \
  --base-url http://127.0.0.1:41994 --key-file "$key_file" \
  --image-digest "$image_digest" --source-commit "$source_commit" \
  --weights-receipt "$weights_receipt" \
  "$evidence/$cell.screen.json"
dubu-llm evidence minimax-matrix report "$evidence"
```

Use `verify-weights --cell "$cell" --weights-root "$weights" "$weights_receipt"`
on the model host to verify all shards for each published or local quant.
The receipt can be reused across KV types and transports with the same
weight files.

Screening runs three uncached requests at each of 512, 2,048, 8,192 and 30,720
prompt tokens. Confirmation (`--phase confirm`) runs 20 at each of 512 and
30,720. Every request generates 64 tokens. The report compares median
prefill and decode throughput, median and p95 first-visible-token latency,
and holds the token IDs and backend identity constant. Interpret screening
p95 as the maximum of three samples. Arithmetic, structured JSON, and
retrieval canaries run after each phase.

Completed timing windows can appear as `measured` with rejected physical
evidence or failed canaries. Use these comparisons for diagnosis. Catalog
selection requires `screened` and `confirmed` rows with passing canaries.

Run long confirmations as ten independent reservations with
`--confirm-block 1` through `--confirm-block 10`. Each block measures two
requests per depth and alternates the depth order. For manual runs pass a
unique native process identity with `--session-id` and write
`<cell>.confirm-NN.json`. In batch mode the driver supplies `session_id` in
`session.json` and receives `confirm-NN` as its phase argument. Keep the
image, source, and deployment fixed across reservations. The report validates
each block and requires every block's physical receipt before confirmation.

Use `--microbatch 128`, `--microbatch 512`, or
`--tensor-split 30,31` for the MiniMax tuning comparisons. Pass the same
settings to each matrix command. Tuning changes the cell IDs and binds
the overrides in the candidate manifest. Reports for individual settings
retain their own performance and physical receipts.

For sequential runs, use `batch <evidence-dir> --driver <executable>` with
optional repeatable `--cell` and `--phase` filters. The driver receives
`start|before|after|stop <cell-dir> [phase]` and reads the cell directory's
`deployment.json`. Its `start` operation waits for the native service and
writes `session.json` with `base_url`, `key_file`, `image_digest`,
`source_commit` and `weights_receipt`. Its `stop`
operation must release resources and restore any paused services, including
after partial startup. Rerun a failed receipt in a new evidence directory.

After each phase, run `record-physical "$evidence" --cell "$cell" --phase
screen --snapshot "$snapshot"`. Batch mode reads `<phase>.physical-input.json`
in the cell directory after the driver's `after` step. The command writes
`<cell>.<phase>.physical.json` with the timing receipt and native log digests.
The snapshot needs the head `native_log` path relative to the evidence
directory, per-role `vmstat` before/after samples, and per-role
`peak_millidegrees`. Include workload TCP RX/TX deltas
(`worker_tcp_rx_bytes`, `worker_tcp_tx_bytes`) or per-role before/after USB4
monitor snapshots (`links`). The report checks all 61 eligible layers,
device buffers, K/V types, zero paging and OOM kills, temperatures below
90°C, and bidirectional traffic. USB4 payload deltas must match across
peers on each cable.

Run `quality <quality-dir>` to score matched cache, weight, and transport
comparisons. The published matrix has 20 pairs and the matrix with both
local candidates has 52. Use one directory per cell with `binding.json`
containing its `cell` and `deployment_sha256` from the timing receipt.
Include the English and Korean perplexity runs under `ppl/`, the complete
`humaneval.json` and serving `canaries.json` required by the
[quality gate](../benchmarks/quality-gate.py). Match the corpus, evaluator,
and scoring options across each pair. Quality receipts and physical timing
receipts are required to choose defaults.

Use `select <evidence-dir> --quality-dir <quality-dir> --manifest-out <file>`
to rank screened and independently confirmed cells. Each cell must pass
the held-out gate directly against the confirmed control, UD-IQ3_S with
Q8_0 KV on TCP by default. The score equally weights median decode and
first-token latency at both depths. The smallest weights win within 2%
of the top score. The command writes a candidate manifest only when a
cell passes.

### Large-model build inputs

The one-node Flash Next recipe uses IQ3_XXS for the routed gate and up
weights with matrix coverage. Block 48's gate and up tensors use Q4_K
because the staged imatrix did not cover them. The native preflight sizes
the exact tensor layout and checks coverage before starting the write.
Its routed down weights have 640 columns and use IQ4_NL, whose
32-column block fits that shape. The embedding table remains Q4_0 for lazy
loading, and attention, shared experts, and the output projection retain
Q8_0 where their shapes allow it. On the pinned publisher conversion the
native dry run estimated 84,791.36 MiB of tensor payloads. One four-column
convolution tensor falls back to F16. The stock IQ3_XXS recipe attempted to
compress an output hyperconnection tensor absent from the calibration matrix.

The pooled [Q4_K probe rules](../src/dubu_llm/_assets/catalog/qwen3-8-flash-next-2node-q4-k.types)
use Q4_K for the routed gate and up tensors and IQ4_NL for the 640-column
routed down tensors. Q4_K and IQ4_NL take the same space for supported row
shapes. The native dry runs used the same publisher conversion, importance
matrix, and Q4_0 lazy embedding table.

| Pooled comparison | Routed expert tensors | Native payload, MiB |
| --- | --- | ---: |
| IQ4_NL base | 147 IQ4_NL | 98,591.36 |
| Q4_K_M base | 98 Q4_K, 24 Q5_0, 25 Q8_0 | 111,050.81 |
| Q4_K gate and up, IQ4_NL down | 98 Q4_K, 49 IQ4_NL | 98,591.36 |

These estimates come from all 1,086 tensors. The equal-size probe tests
the kernel choice independently of weight size. Serving and held-out
quality measurements are required to select the tier's recipe.

The fallback calibration inputs below have public file identities. Keep
them separate from UMA-generated calibration and evaluate their outputs on
the same holdout as the local recipes. MiniMax's publisher expert tensors
are NVFP4, so compressing them further is a requantization trial.

| Model | Calibration | Revision | SHA-256 |
| --- | --- | --- | --- |
| Flash Next | [Guile matrix](https://huggingface.co/Guile/Qwen3.8-Flash-Next-GGUF/blob/75862fae26e8e9bffc198ca8e0d187004cbceccb/Qwen3.8-Flash-Next-imatrix.gguf) | `75862fae26e8e9bffc198ca8e0d187004cbceccb` | `fed6813d84fa71f2a7b87051e2ff5595a22166809f67e233e81e68296c59f2cb` |
| MiniMax | [Unsloth matrix](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF/blob/b17b7f5459c0b8f127ea12ee774409b282521d6a/imatrix_unsloth.gguf) | `b17b7f5459c0b8f127ea12ee774409b282521d6a` | `35f9b2015be270d0deea2a777394d94fcb0bb91f7da32e8745def1c63d0153a8` |

### Hy4 Flash candidate profiles

The [Hy4 Flash recipe](../src/dubu_llm/_assets/recipes/hy4-flash.json) uses a Q3_K_M base with
a Q4_0 lazy Engram lookup on one node and a Q4_K_M base with a pooled Q8_0
lookup on two nodes. Both target a single 32K slot with Q8_0 cache. The
[search specification](../src/dubu_llm/_assets/searches/hy4-flash.json) uses the publisher-linked
Q4_K_M conversion for calibration and scoring during candidate selection.
For `dubu-llm model build hy4-flash`, pass the first local AngelSlim shard
as `--calibration-reference` and use `--calibration tcp` or `usb4` with the
measured split. The builder verifies the shards, collects one importance
matrix for the selected tiers, and uses it to quantize the converted Tencent
checkpoint.
Distribution requires review under the Tencent Hy License. [Tencent model card](https://huggingface.co/tencent/Hy4-flash)

| Published control | Weights, GiB | Engram lookup, GiB | Screening target |
| --- | ---: | ---: | --- |
| Nace IQ3_XXS | 81.77 | 33.19 | One node, resident |
| Nace Q3_K_M | 100.11 | 33.19 | One node, lazy |
| AngelSlim Q4_K_M | 156.79 | 59.01 | Two nodes, pooled |

The pinned GGUF headers have 30 sliding-window layers and 12 indexed
layers in the trunk. At 32K with one slot and microbatch 256, the K-only
key and indexer buffers account for 345 MiB with Q8_0 or 182.62 MiB with
Q4_0. The embedded draft layer in the AngelSlim conversion is excluded
from this calculation. Confirm cache allocation, Engram residency, and
the absence of paging on the native backend before using these layouts
for qualification. [Nace GGUFs](https://huggingface.co/nace-ai/Hy4-flash-GGUF/tree/4ae9e2a4510f5a0d102f658569924a104a2b4b5c) [AngelSlim GGUFs](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/tree/c50d4dd30be42f2b91138e5731de0e2f32ad56b2)
