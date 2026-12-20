# Dubu

Use [release signing](docs/release.md#release-signing) for image signatures. Only the public verification key belongs in this tree.

Pure-Rust monorepo for DUBU (Distributed Unified Backend for UMA) — AI inference optimized for integrated GPUs and ComfyUI media serving.

- Start with [llms.txt](llms.txt) and read the owning crate or guide (`docs/architecture.md`, `docs/engine/`, `docs/media/`).
- Record every benchmark and worklog in Linear using the [shared rules](https://github.com/han-minhee/agent-rules/blob/main/global.md#dubu-benchmarks-and-worklogs). See [recording results](docs/engine/benchmark-pipeline.md#recording-results).
- Keep `dubu` pure Rust (`Cargo.toml` workspace); do not add Python packages or re-introduce a `llama.cpp` runtime fork (`llama.cpp` is benchmark-only under `benchmarks/llama-cpp/`, and `usb4-rdma` stays in its separate repository).
- Use strictly size-only model/profile names (`20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `100gb`, `180gb`, `200gb-2node`, `400gb-4node`, `480gb`; `dubu quantize --size <SIZE>`) and let `PlatformComputePlan` adapt decode/prefill graphs, sync cadence, microbatch caps, tensor chunking, and KV step-down automatically per running platform.
- Media serving is ComfyUI-only (`crates/dubu-media`). Behavioral calibration belongs in [Dubu Elastic](https://github.com/han-minhee/dubu-elastic).
- Select language models in [generation.json](catalog/generation.json). Build all five private catalog files with `dubu ops catalog-build` and verify selections with `dubu ops catalog-resolve` as described in [setup](docs/setup.md). Keep the default Hugging Face catalog `dubu-stack/catalog` aligned with [setup](docs/setup.md). Keep it private until launch.
- Use the [benchmark guide](benchmarks/README.md) for matched inputs and timing boundaries.
- Keep model weights, API keys, TLS private keys, and private host state out of Git.
- Verify changes with `cargo fmt --all --check`, `cargo clippy`, and `cargo test` (`scripts/check.sh`); report build, GPU, and physical transport evidence independently.
- Run the [packed expert parity tests](docs/engine/architecture.md#packed-experts) when changing GGUF expert layouts or routing kernels.
- The [Qwen4 replica guide](docs/qwen4-replicas.md) owns the Q8 worker and TLS ingress setup.
