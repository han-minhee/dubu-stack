# Model recipes

These version 1 recipes drive `dubu-llm model plan` and `model build`.
Checkpoint licenses, hashes, and converter revisions come from the existing
[checkpoint lock](../src/dubu_llm/_assets/catalog/checkpoint-lock.json).

| Recipe ID | Initial candidate | Default tiers |
| --- | --- | --- |
| `gemma-4-31b` | Q4_K_M on one and two nodes, Q4_K_S on four | 1, 2, 4 |
| `inkling-2-mini` | Calibrated Q5_K_M on one and two nodes, mixed Q4_K_M on four | 1, 2, 4 |
| `qwen3-8-27b` | Fused 770-tensor allocation on one and two nodes, 18 GiB solver on four | 1, 2, 4 |
| `qwen3-8-flash-next` | IQ4_NL with measured lazy lookup and pooled calibration | 1, 2, 4 |
| `qwen4-35b-a3b` | Q4_K routed experts, protected projections, and a lazy Q4_0 n-gram table | 1 |
| `minimax-m3-1-flash` | Q3_K_M pooled reference screen | 2, 4 |
| `hy4-flash` | Q3_K_M with lazy Engram on one node, Q4_K_M on two nodes | 1, 2 |

`output_gib` is the per-tier disk ceiling. `target_gib` selects the
native size solver, while `quant` selects a fixed quantization.
Optional `rules` files are relative to `catalog/`. Pooled recipes need
`--calibration tcp` or `usb4` with measured peer and tensor placement.
Give complex architectures a backend-derived KV profile using
`--kv-layout`. The planner checks the estimated fit and the builder
rechecks actual shard sizes and KV before admitting a candidate.

A variant can override the recipe's `context` (tokens per request), `slots`, and
`cache`. Set `placement` to `head` for a head-local model or `pooled` to use the
available GPU pool. Pass `--tier-kv-layout 1=single.json --tier-kv-layout 2=pair.json`
when the selected tiers use different measured KV geometry. Each receipt must
match the context, slots, and cache of its tier.
For a measured long prefill, set `request_timeout_seconds` on the affected
variant to cover the observed request idle time. Generation profiles without
an override use the 115-second gateway default.

A recipe file enables a build attempt. Physical qualification determines
the published support matrix. See the [release runbook](../docs/release.md).

Qwen4 builds use the publisher's BF16 checkpoint and the Qwen4 converter pinned
in the checkpoint lock. The text generation build omits vision and draft
weights and requires a measured Qwen4 KV layout. Q5_K protects expert down
projections in the first and last two layers. The router, sparse attention
indexer, and hyper-connection projections retain higher precision.
