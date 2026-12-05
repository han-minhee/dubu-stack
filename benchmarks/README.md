# Benchmarks

Dubu's native 4-tier evaluation, quantization fidelity, behavioral, and Pareto pipeline lives in [`crates/dubu-bench`](../crates/dubu-bench/src/lib.rs) (`dubu eval`). See [Benchmark Pipeline](../docs/engine/benchmark-pipeline.md).

This directory holds only external baseline harnesses and low-level hardware instruments:

- `llama-cpp/` — Upstream `ggml-org/llama.cpp` patches and comparison script (`run-compare.sh`) for apples-to-apples baselines against `dubu serve` / `dubu-appliance` via `dubu eval run --endpoint-kind llama-cpp`.
- `hardware/` — Low-level `gfx1151` HIP/C++ roofline and routed-matvec microbenchmarks (`gfx1151-roofline.hip`, `gfx1151-routed-matvec.cpp`, `build_strix_instruments.sh`, `gfx1151-results.md`).
- `corpora/` — Behavioral over-refusal corpus (`overrefusal-v1.json`).
