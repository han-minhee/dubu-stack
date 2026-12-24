# Benchmarks

Dubu's native 4-tier evaluation, quantization fidelity, behavioral, and Pareto pipeline lives in [`crates/dubu/src/bench`](../crates/dubu/src/bench/mod.rs) (`dubu bench run`). See [Benchmark Pipeline](../docs/engine/benchmark-pipeline.md).

This directory holds only external baseline harnesses and low-level hardware instruments:

- `external/llama-cpp/` — Upstream `ggml-org/llama.cpp` patches and comparison script (`run-compare.sh`) for apples-to-apples baselines against `dubu serve` via `dubu bench run --endpoint-kind llama-cpp`.
- `external/probes/` — Replay and media probe scripts (`matched-probe.py`, `media-bench.py`, `qwen4-replica-replay.py`).
- `hardware/` — Low-level `gfx1151` HIP/C++ roofline and routed-matvec microbenchmarks (`gfx1151-roofline.hip`, `gfx1151-routed-matvec.cpp`, `build_strix_instruments.sh`).
- `corpora/` — Behavioral over-refusal corpus (`overrefusal-v1.json`).

## Compare Dubu with llama.cpp

Use one host and the same pinned GGUF file. Run the two engines separately to
avoid competition for GPU time and RAM. Match the backend where possible, and
use the same context, prompt, output length, KV format, and concurrency. Start
with one request at a time, warm each engine, and use the same timed inputs.

Record the source revisions, driver, model SHA-256, output token count, and
prompt and decode rates. Measure process peak resident memory and GPU memory
with the same tools for both runs. Report them separately, with the exact
commands. Keep short and long prompts in separate rows.

Use [the comparison harness](external/llama-cpp/run-compare.sh) for the endpoint run
and [the benchmark pipeline](../docs/engine/benchmark-pipeline.md) for result
formats. Name the engine and revision for any result you cite.

## Replay a fixed request

Run one probe at a time against a local server on port 18912. Trial zero
warms the request path. Keep the three measured JSON lines in task scratch.

```sh
python benchmarks/external/probes/matched-probe.py completion
python benchmarks/external/probes/matched-probe.py chat
```

Use `completion` with llama-server to match the first custom
`dubu bench run --quick --prompt-len 512 --gen-len 32` input. The probe checks
for 512 uncached tokens and 32 outputs. Use a vocabulary of at least 3579
tokens. Use `chat` with a streaming OpenAI-compatible server exposing the
model as `matched`. Chat measures wall time to first text (including reasoning)
and completion. Report template and cache token counts with latency. Compare
the two protocols separately.
