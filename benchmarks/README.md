# Benchmarks

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-3f3f46?style=flat-square)](https://han-minhee.github.io/dubu-stack/)
[![Pipeline](https://img.shields.io/badge/pipeline-dubu%20bench%20run-a8446c?style=flat-square)](../docs/engine/benchmark-pipeline.md)

[Pipeline docs](../docs/engine/benchmark-pipeline.md) · [Architecture](../docs/architecture.md) · [usb4-rdma benchmarks](https://han-minhee.github.io/usb4-rdma/benchmarks/)

Dubu's native 4-tier evaluation, quantization fidelity, behavioral, and Pareto pipeline lives in [`crates/dubu/src/bench`](../crates/dubu/src/bench/mod.rs) (`dubu bench run`).

| Directory | Contents |
| --- | --- |
| `external/llama-cpp/` | Upstream `ggml-org/llama.cpp` patches and comparison script (`run-compare.sh`) for apples-to-apples baselines against `dubu serve` via `dubu bench run --endpoint-kind llama-cpp` |
| `external/probes/` | Replay and media probe scripts (`matched-probe.py`, `media-bench.py`) |
| `hardware/` | Low-level `gfx1151` HIP/C++ roofline and routed-matvec microbenchmarks (`gfx1151-roofline.hip`, `gfx1151-routed-matvec.cpp`, `build_strix_instruments.sh`) |
| `corpora/` | Behavioral over-refusal corpus (`overrefusal-v1.json`) |

## Compare CPU Q8_0 projections

Build with `cargo build --locked --release -p dubu-cli --no-default-features --features cpu`.
Use `--backend cpu` and the same local Q8_0 GGUF for both runs. On x86-64
with AVX2, FMA and F16C, the CPU backend uses native SIMD for eligible
dense projections with up to 32 input tokens. It selects AVX-512F when
available. Set `DUBU_CPU_Q8=0` before launch to measure the CubeCL fallback.

Warm both paths, then alternate them with the same greedy prompt and token
limit. Compare output tokens, time to first token and decode rate separately.
Keep `RAYON_NUM_THREADS` fixed within each pair. Sweep it separately to
check whether scheduling overhead outweighs the benefit of additional cores.
The reported effective bandwidth estimates model traffic. Measure sustained
memory reads independently before interpreting it as a percentage of peak.

Run the isolated projection with the same thread count as inference.

```sh
RAYON_NUM_THREADS=8 cargo test --locked --release -p dubu --lib --no-default-features --features cpu cpu_q8_bandwidth -- --ignored --nocapture
```

After warmup, this alternates 21 reads of a 151936 × 1024 Q8_0 matrix with
21 single-token projections. Both rates count the packed weights and scales.
The read rate is a measured reference. Hardware peak depends on the populated
memory channels and transfer rate.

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
