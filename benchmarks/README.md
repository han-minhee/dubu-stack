# Benchmarks

Dubu's native 4-tier evaluation, quantization fidelity, behavioral, and Pareto pipeline lives in [`crates/dubu-bench`](../crates/dubu-bench/src/lib.rs) (`dubu eval`). See [Benchmark Pipeline](../docs/engine/benchmark-pipeline.md).

This directory holds only external baseline harnesses and low-level hardware instruments:

- `llama-cpp/` — Upstream `ggml-org/llama.cpp` patches and comparison script (`run-compare.sh`) for apples-to-apples baselines against `dubu serve` / `dubu-appliance` via `dubu eval run --endpoint-kind llama-cpp`.
- `hardware/` — Low-level `gfx1151` HIP/C++ roofline and routed-matvec microbenchmarks (`gfx1151-roofline.hip`, `gfx1151-routed-matvec.cpp`, `build_strix_instruments.sh`, `gfx1151-results.md`).
- `corpora/` — Behavioral over-refusal corpus (`overrefusal-v1.json`).

Engine optimization guides and Strix Halo cluster results:
- [Quad-Model Strix Halo Serving & Benchmark Reference](../docs/engine/quad-model-strix-halo-serving.md)
- [MiniMax-M3.1-Flash Serving & Optimization](../docs/engine/minimax-m31-flash-optimization.md)

## Compare Dubu with llama.cpp

Use one host and the same pinned GGUF file. Run the two engines separately to
avoid competition for GPU time and RAM. Match the backend where possible, and
use the same context, prompt, output length, KV format, and concurrency. Start
with one request at a time, warm each engine, and use the same timed inputs.

Record the source revisions, driver, model SHA-256, output token count, and
prompt and decode rates. Measure process peak resident memory and GPU memory
with the same tools for both runs. Report them separately, with the exact
commands. Keep short and long prompts in separate rows.

Use [the comparison harness](llama-cpp/run-compare.sh) for the endpoint run
and [the benchmark pipeline](../docs/engine/benchmark-pipeline.md) for result
formats. The [gfx1151 ablation notes](hardware/gfx1151-results.md) include
historical runs. Name the engine and revision for any result you cite.
