# Strix Halo benchmark reference

Use these historical results to choose baselines, workloads, and quality
gates for Halo experiments. For current appliance results, see the
[qualification record](../docs/qualification.md).

- [Benchmark methodology](strix-history/docs/methodology.md) defines timing,
  workload selection, and paired comparisons. The
  [held-out quality gate](strix-history/scripts/quality-gate.py) compares
  baseline and candidate perplexity, coding scores, and response checks.
- [Gemma 4 Vulkan and MTP results](strix-history/data/metrics.json) include
  configuration and aggregate metrics. The
  [per-request data](strix-history/data/request-metrics.json),
  [provenance](strix-history/data/provenance.json), and
  [software versions](strix-history/data/software.json) record the inputs.
- [Gemma 4 ROCm results](strix-history/data/rocm-summary.json) include
  [throughput](strix-history/assets/rocm-gemma4-31b-throughput_tokens_s.png)
  and [first-token latency](strix-history/assets/rocm-gemma4-31b-ttft_seconds.png)
  comparisons.
- The [model results](strix-history/data/model-rocm-summary.json) and
  [serving screens](strix-history/data/comprehensive-serving-summary.json)
  provide historical Qwen, Inkling, DeepSeek, and MiniMax comparisons.
- The [transport results](strix-history/data/transport-campaign-summary.json)
  and [duplex throughput chart](strix-history/assets/transport-16777216_duplex_gbps.png)
  compare physical USB4 and Ethernet configurations.

These selected artifacts came from `han-minhee/gemma4-strix-halo` at
`a871c645395fac2d04ba6f36351c09fe094ec771`. The
[original license](strix-history/LICENSE) accompanies them.
