# Dubu

Pure-Rust monorepo for DUBU (Distributed Unified Backend for UMA) — AI inference for integrated GPUs and ComfyUI media serving.

- Start with [llms.txt](llms.txt) and read the owning crate or guide (`docs/architecture.md`, `docs/engine/`, `docs/media/`).
- Keep `dubu` pure Rust (`Cargo.toml` workspace); do not add Python packages or re-introduce a `llama.cpp` runtime fork (`llama.cpp` is benchmark-only under `benchmarks/llama-cpp/`, and `usb4-rdma` stays in its separate repository).
- Use size-only model/profile names (`20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `100gb`, `180gb`, `200gb-2node`, `400gb-4node`, `480gb`; `dubu quantize --size <SIZE>`) and let `ComputePlan` adapt graphs, sync cadence, microbatch caps, tensor chunking, and KV step-down per host.
- Media serving is ComfyUI-only (`crates/dubu-media`). Behavioral calibration belongs in [Dubu Elastic](https://github.com/han-minhee/dubu-elastic).
- Select language models in [generation.json](catalog/generation.json); build and verify private catalog files with `dubu ops catalog-build` and `dubu ops catalog-resolve` ([setup](docs/setup.md)). Keep `dubu-stack/catalog` private until launch.
- Use [release signing](docs/release.md#release-signing) for image signatures; only the public key belongs in `keys/cosign.pub`.
- Keep model weights, API keys, TLS private keys, and private host state out of Git.
- Verify changes with `scripts/check.sh` (`cargo fmt --all --check`, `cargo clippy`, `cargo test`) and run [packed expert parity tests](docs/engine/architecture.md#packed-experts) when changing GGUF expert layouts or routing kernels.
- Use [benchmarks/README.md](benchmarks/README.md) for matched inputs and timing boundaries. Record benchmarks and worklogs externally (not in Git).
- The [Qwen4 replica guide](docs/qwen4-replicas.md) owns the Q8 worker and TLS ingress setup.
