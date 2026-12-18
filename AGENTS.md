# Dubu

Pure-Rust monorepo for Unified Memory Architecture (UMA) AI inference and ComfyUI media serving.

- Start with `agent-workflow start` and read the owning crate or guide (`docs/architecture.md`, `docs/engine/`, `docs/media/`, `docs/heretic.md`).
- Keep `dubu` pure Rust (`Cargo.toml` workspace); do not add Python packages or re-introduce a `llama.cpp` runtime fork (`llama.cpp` is benchmark-only under `benchmarks/llama-cpp/`, and `usb4-rdma` stays in its separate repository).
- Use strictly size-only model/profile names (`20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `84gb-2node`, `100gb`, `180gb`, `200gb-2node`, `400gb-4node`, `480gb`; `dubu quantize --size <SIZE>`) and let `PlatformComputePlan` adapt decode/prefill graphs, sync cadence, microbatch caps, tensor chunking, and KV step-down automatically per running platform.
- Media serving is ComfyUI-only (`crates/dubu-media`). Behavior calibration uses external `heretic` (`dubu ops heretic-prep` + `dubu eval`).
- Keep the default Hugging Face catalog `dubu-stack/catalog` aligned with [setup](docs/setup.md). Keep it private until launch.
- Keep model weights, API keys, TLS private keys, and private host state out of Git.
- Verify changes with `cargo fmt --all --check`, `cargo clippy`, and `cargo test` (`scripts/check.sh`); report build, GPU, and physical transport evidence independently.
- Run the [packed expert parity tests](docs/engine/architecture.md#packed-experts) when changing GGUF expert layouts or routing kernels.
- The [Qwen4 replica guide](docs/qwen4-replicas.md) owns the Q8 worker and TLS ingress setup.
- Record optimization research, verbatim hardware benchmarks, and sprint worklogs in Linear under project **DUBU / Strix Halo UMA Inference** (`P-MIN-1`, team `Infrastructure`, section **DUBU Engineering Docs**) inside **DUBU — Engineering Knowledge Base**:
  - `Research/` — competitor/literature surveys, quantization findings, kernel trade-offs (`YYYY-MM-DD — <Topic>`).
  - `Benchmarks/` — verbatim hardware baselines, roofline/Quant Lab sweeps, end-to-end throughput tables (`YYYY-MM-DD — <Host / Scope>`). Keep raw result dumps out of Git.
  - `Worklogs/` — chronological change logs, root-cause bug fixes, landed commit SHAs, and build/test/GPU verification matrices (`YYYY-MM-DD — <Sprint / Milestone>`).
