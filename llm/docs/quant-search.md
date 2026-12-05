# Quantization search

`dubu-llm quant` searches per-tensor quantization recipes and reports which
measured points beat each locked reference on gfx1151. The search compares file
size, KL divergence (KLD) against reference logits, and prefill and decode
throughput. References include Unsloth and publisher files. A winning recipe
can be promoted as a base quantizer plus a content-named `catalog/*.types`
rules file, so [model recipes](../catalog/README.md), the quality gate and
[qualification](qualification.md) consume it unchanged.

## Search method

Unsloth reports sweeping bit widths by tensor family, ranking candidates by
file size and KLD, and measuring sensitivity to the calibration set. Dynamic
3.0 adds diverse chat, coding and multilingual calibration and measures
32-token greedy agreement on unseen prompts. Its public results describe the
experiments and benchmarks. [Qwen3.5 experiments](https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks)
and [Dynamic 3.0 methodology](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs).

Apply those principles with a pinned source checkpoint and imatrix. Probe the
types for each tensor family and layer band against the same anchor and
calibration. The allocator uses directly measured KLD deltas when available.
Include formats near the target bit width in `budget.sensitivity_types`
because formats with similar storage can have different error and throughput.
Use gfx1151 throughput measurements to estimate decode cost in the allocator
and benchmark the complete recipes before selecting finalists. This follows
the sensitivity and hardware-cost approach used in mixed-precision research.
[HAWQ-V3](https://proceedings.mlr.press/v139/yao21a.html).

Pin representative chat, code, multilingual and reasoning corpora before
searching. Use independent documents for calibration, search and final KLD.
For a release, also compare generated answers or task success, long-context
quality and relevant runtime workloads. Compare the same checkpoint, chat
template, decoding settings, KV cache and model capabilities. Record whether
the source is a native high-precision checkpoint or an upcast.

Flash Next and MiniMax use a locked `scoring_reference` to produce logits when
the publisher input exceeds the worker topology's memory budget. Its vocabulary
and BPE merges must match the converted input. The search reports KLD relative
to that GGUF and ranks candidates against separate locked controls. Import a
verified imatrix with `--imatrix CALIBRATION=PATH`, or set
`calibrate_on_scoring_reference` in a copy of the spec for identical tensor
names and shapes. MiniMax explicitly allows requantization of its publisher-packed
weights. The MiniMax search uses UD-IQ3_S for scoring and UD-Q3_K_XL
as its comparison, with a Q3 floor for every weight tensor.
[Flash Next control](https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF) · [MiniMax controls](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF)

Qwen4 35B-A3B uses Unsloth's UD-Q4_K_M, UD-Q4_K_XL and UD-Q8_K_XL as
comparison weights. Keep both GGUF shards together and disable speculative
decoding for matched text-generation runs.
[Unsloth controls](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/742bc191ff171a5678cc369d5d82436612426e23)

## Search specs

`searches/<model>.json` names a recipe and its references. Each reference is
pinned to an immutable repository revision, with a size and SHA-256 for every
file. The spec also sets these optional fields:

| Field | Default | Purpose |
| --- | --- | --- |
| `size_grid_gib` | reference sizes | Extra size budgets for the allocator |
| `type_palette` | gfx1151 fast types | Types the search may assign: `q4_k q5_k q6_k iq4_nl iq4_xs q8_0` |
| `groups` | none | Regex groups for new tensor families, optionally banded or type-limited |
| `layer_bands` | `edge 2, split 4` | First/last layer bands and middle splits per role |
| `calibration` | `synthetic-v1` | Imatrix corpora to compare: `synthetic-v1`, `chat-v1`, `mixed-v1` |
| `eval` | 4 corpora, ctx 512 | Search corpora, optional final `holdout_corpora`, chunk counts and llama-bench cells |
| `budget` | 120 refinement trials | Sensitivity probe types, refinement trials, nodes per trial |

### Supporting new models

Groups come from tensor names (`blk.N.<role>.weight`), crossed with layer
bands. New architectures therefore need no code. A `--pure` dry-run of the
pinned `llama-quantize` decides which tensors are quantizable, so the
quantizer's own skip list always applies. If a spec group matches no
quantizable tensor, the search stops.

## Phases

1. **Setup** generates reference logits for search corpora, one imatrix per
   calibration corpus, and screen-fidelity evaluations of the locked comparisons.
2. **Seeds:**
   - every palette type applied uniformly;
   - each reference's exact tensor-type mix, re-quantized with our imatrix;
   - the recipe's current rules.
3. **Sensitivity** changes one group at a time from the anchor recipe. The
   table uses measured KLD changes and estimates unmeasured points with
   `c * 2^(-2 * bpw)`.
4. **Allocation** uses a multiple-choice knapsack at each size budget. The
   mean-KLD objective can include a decode-time penalty derived from the
   uniform seeds' measured bytes per second. Additional plans optimize
   individual corpora and the mean relative KLD change across corpora.
5. **Refinement** refits the sensitivity model, splits sensitive bands and
   tests proposed assignments and swaps.
6. **Calibration** rebuilds shortlisted recipes with each alternate corpus.
7. **Final** evaluates the shortlist and references at full fidelity. The
   shortlist keeps the front and the leaders in aggregate KLD, each corpus,
   prefill and decode under each byte cap. With `holdout_corpora`, the final phase generates
   separate logits and uses those corpora for all final quality scores.

Candidates and references use the same binaries, corpora, chunk counts and KV
cache type. New stores pin the recipe's KV cache for quality scoring. When
resuming an older store, use the worker options that produced its reference
logits. The front uses measured values and the promotion rule separately checks
absolute bytes, KLD with standard errors, top-token agreement, tail KLD, and
the throughput floors. A spec without `holdout_corpora` reuses its search
corpora at full fidelity. The report records whether validation used an
independent holdout. The Strix specs for Gemma 4 31B, Inkling 2 Mini and Qwen
3.8 27B include larger weight budgets and 32K held-out KLD. Their promotion
rules allow a quality improvement to justify larger weights and lower
throughput. Benchmarks remain part of the report. Check physical fit and
generated-task quality at the intended serving context before shipping a
selected candidate.

## Running

### Low-bit experiments

Run the experiments in a ROCm PyTorch environment with NumPy. Keep the
search corpus and native evaluation settings fixed across arms.

```sh
dubu-llm quant gsq "$REFERENCE" "$SEED" "$IMATRIX" "$GSQ_DIR" \
  --tensor '^blk\.0\.ffn_up\.weight$' --device cuda
dubu-llm quant rco "$STORE" "$PROBES" "$RCO_RECEIPT" \
  --budget-bytes "$BUDGET" --device cuda
```

GSQ learns assignments and local scale codes within the existing Q2_K or
Q3_K superblock. It retains the seed on unobserved experts and when a proposed
block increases activation-weighted reconstruction error. The receipt records
file hashes, refined expert counts, and the reconstruction screen.
[GSQ paper](https://arxiv.org/abs/2604.18556) · [Reference code](https://github.com/IST-DASLab/GSQ).

For RCO, export teacher, anchor, and one-group type probe logits with the
same `llama-perplexity --save-all-logits` settings and token file. Use a JSON
manifest with `schema: 1`, `teacher`, `anchor`, and `groups`. The groups map
search group IDs to GGML type names and relative export paths. Use `null` for
the anchor type in each group. RCO learns a budget-constrained assignment
from KL loss over combined logit deltas. The receipt supplies tensor-type
rules for a native dry run and measured artifact build. The full model
quality and serving checks determine which arms advance.
[RCO paper](https://arxiv.org/abs/2605.00649) · [Reference code](https://github.com/IST-DASLab/RCO).

Use the tools image on each Linux node. The store must be one shared volume
outside Git.

```sh
dubu-llm quant fetch-refs gemma-4-31b --output "$STORE/references" --aria2
dubu-llm quant fetch-corpora gemma-4-31b --output "$STORE/corpora-src" --aria2
dubu-llm quant init gemma-4-31b "$STORE" --reference "$JOB/reference/reference.gguf" \
  --corpus wikipedia-en=/data/wikipedia-en.txt --corpus wikipedia-ko=/data/wikipedia-ko.txt
dubu-llm quant worker "$STORE"            # on every node
dubu-llm quant advance "$STORE" --watch   # on one node
dubu-llm quant report "$STORE"
dubu-llm quant promote "$STORE" <trial> --tier 1
```

### Pooled models

Start pooled workers with `--nodes 2` (or `4`) and pass RPC devices in
`--gpu-args`. Set `budget.nodes_per_trial` in the spec to the same value.

With `budget.split_quantize`, run a worker with `--capabilities cpu` and a
scoring worker with `--capabilities gpu`. The store filesystem must support
shared `flock` locks and atomic renames. Size the store for the CPU workers'
pending GGUFs. A failed scoring attempt retains its GGUF for retry.

### Results

Every trial keeps its logs and a `receipt.json` under `trials/`. A worker
refuses to run if its native tool hashes differ from those recorded by
`init`. `bench.log` holds JSONL and `bench.stderr.log` records GPU placement.
`quant advance --watch` returns `blocked` when failed trials stop progress.
`quant status --retry-failed` requeues failed trials. Promotion requires a
measured win against every locked reference. Pass the pinned importance
matrix printed by `promote` to `model build --imatrix`.
