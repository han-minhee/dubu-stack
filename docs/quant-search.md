# Quantization search

`halo-llm quant` searches per-tensor quantization recipes until each one is
Pareto-better than every reference GGUF on size, KL divergence (KLD) against
the BF16 reference, and decode tok/s on gfx1151. References include unsloth
and publisher files. The output is a base quantizer plus a `catalog/*.types`
rules file, so [model recipes](../catalog/README.md), the quality gate and
[qualification](qualification.md) consume it unchanged.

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
| `eval` | 4 corpora, ctx 512 | KLD corpora, screen/full chunk counts and llama-bench cells |
| `budget` | 400 trials | Sensitivity probe types, refinement trials, nodes per trial |

### Supporting new models

Groups come from tensor names (`blk.N.<role>.weight`), crossed with layer
bands. New architectures therefore need no code. A `--pure` dry-run of the
pinned `llama-quantize` decides which tensors are quantizable, so the
quantizer's own skip list always applies. If a spec group matches no
quantizable tensor, the search stops.

## Phases

1. **Setup:** BF16 base logits for each eval corpus, one imatrix for each
   calibration corpus, and a screen-fidelity and full-fidelity evaluation of
   every reference.
2. **Seeds:**
   - every palette type applied uniformly;
   - each reference's exact tensor-type mix, re-quantized with our imatrix;
   - the recipe's current rules.
3. **Sensitivity:** starting from an all-Q4_K recipe, raise or lower one group
   at a time. The KLD changes give a per-group cost table, fitted as
   `c * 2^(-2 * bpw)`.
4. **Allocation:** a multiple-choice knapsack at each size budget, with a
   decode-time penalty. The penalty is derived from the uniform seeds' measured
   bytes per second.
5. **Refinement:** mutations of the screen Pareto front.
6. **Calibration:** the best recipes rebuilt with each alternate corpus.
7. **Final:** a full-fidelity evaluation of the front, followed by the report.

Candidates and references use the same binaries, corpora, chunk counts and KV
cache type. New stores pin the recipe's KV cache for quality scoring. When
resuming an older store, use the worker options that produced its reference
logits. Dominance is noise-aware:
- KLD uses the standard errors from llama-perplexity.
- Speed uses the spread of the llama-bench samples.
- A size difference counts only beyond 0.5%.

## Running

Use the tools image on each Linux node. The store must be one shared volume
outside Git.

```sh
halo-llm quant fetch-refs gemma-4-31b --output "$STORE/references" --aria2
halo-llm quant fetch-corpora gemma-4-31b --output "$STORE/corpora-src" --aria2
halo-llm quant init gemma-4-31b "$STORE" --reference "$JOB/reference/reference.gguf" \
  --corpus wikipedia-en=/data/wikipedia-en.txt --corpus wikipedia-ko=/data/wikipedia-ko.txt
halo-llm quant worker "$STORE"            # on every node
halo-llm quant advance "$STORE" --watch   # on one node
halo-llm quant report "$STORE"
halo-llm quant promote "$STORE" <trial> --tier 1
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
