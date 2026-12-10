# Dubu

Pure-Rust monorepo for Unified Memory Architecture (UMA) AI inference and ComfyUI media serving.

- Start with `agent-workflow start` and read the owning crate or guide (`docs/architecture.md`, `docs/engine/`, `docs/media/`, `docs/heretic.md`).
- Keep `dubu` pure Rust (`Cargo.toml` workspace); do not add Python packages or re-introduce a `llama.cpp` runtime fork (`llama.cpp` is benchmark-only under `benchmarks/llama-cpp/`, and `usb4-rdma` stays in its separate repository).
- Media serving is ComfyUI-only (`crates/dubu-media`). Behavior calibration uses external `heretic` (`dubu ops heretic-prep` + `dubu eval`).
- Keep model weights, API keys, TLS private keys, and private host state out of Git.
- Verify changes with `cargo fmt --all --check`, `cargo clippy`, and `cargo test` (`scripts/check.sh`); report build, GPU, and physical transport evidence independently.
- The [Qwen4 replica guide](docs/qwen4-replicas.md) owns the Q8 worker and TLS ingress setup.
