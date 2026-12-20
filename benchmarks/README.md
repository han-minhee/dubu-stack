# Benchmarks

Dubu's native 4-tier evaluation, quantization fidelity, behavioral, and Pareto pipeline lives in [`crates/dubu-bench`](../crates/dubu-bench/src/lib.rs) (`dubu eval`). See [Benchmark Pipeline](../docs/engine/benchmark-pipeline.md).

This directory holds only external baseline harnesses and low-level hardware instruments:

- `llama-cpp/` — Upstream `ggml-org/llama.cpp` patches and comparison script (`run-compare.sh`) for apples-to-apples baselines against `dubu serve` / `dubu-appliance` via `dubu eval run --endpoint-kind llama-cpp`.
- `hardware/` — Low-level `gfx1151` HIP/C++ roofline and routed-matvec microbenchmarks (`gfx1151-roofline.hip`, `gfx1151-routed-matvec.cpp`, `build_strix_instruments.sh`).
- `corpora/` — Behavioral over-refusal corpus (`overrefusal-v1.json`).

## Serving guides

- [Quad-model Strix Halo serving](../docs/engine/quad-model-strix-halo-serving.md)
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
formats. Name the engine and revision for any result you cite.

## Replay a fixed request

Run one probe at a time against a local server on port 18912. Trial zero
warms the request path. Keep the three measured JSON lines in task scratch.

```sh
python benchmarks/matched-probe.py completion
python benchmarks/matched-probe.py chat
```

Use `completion` with llama-server to match the first custom
`dubu bench model --prompt-len 512 --gen-len 32` input. The probe checks
for 512 uncached tokens and 32 outputs. Use a vocabulary of at least 3579
tokens. Use `chat` with a streaming OpenAI-compatible server exposing the
model as `matched`. Chat measures wall time to first text (including reasoning)
and completion. Report template and cache token counts with latency. Compare
the two protocols separately.

## Benchmark history

[Record results and worklogs in Linear](../docs/engine/benchmark-pipeline.md#recording-results).
The following historical gfx1151 measurements use different workloads and revisions.

- [Authenticated 32K, ERNIE and direct I/O](https://linear.app/minhee-dev/document/2026-12-21-gfx1151-authenticated-32k-ernie-and-direct-io-5cc7211a62a8)
- [Hy4, USB4 recovery and startup](https://linear.app/minhee-dev/document/2026-12-21-gfx1151-hy4-usb4-recovery-and-startup-08e2ff8a95e9)
- [Physical rooflines, thermals and quantization](https://linear.app/minhee-dev/document/2026-12-21-gfx1151-physical-rooflines-thermals-and-quantization-82414d07469f)
- [Appliance, MTP and HIP validation](https://linear.app/minhee-dev/document/2026-12-21-gfx1151-appliance-mtp-and-hip-validation-e76981ffc629)
- [Power limits, matvec and scheduling](https://linear.app/minhee-dev/document/2026-12-21-gfx1151-power-limits-matvec-and-scheduling-b491afb6a85c)
- [Flash Next, MiniMax and interactive serving](https://linear.app/minhee-dev/document/2026-12-21-gfx1151-flash-next-minimax-and-interactive-serving-04a5dc7fa863)
