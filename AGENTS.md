# dubu-stack

Pure-Rust monorepo for `dubu-stack` — topology-aware, multi-tier AI inference built for Strix Halo, Mac, and iGPUs with a unified backend for all hardware and ComfyUI media serving.

- Start with [llms.txt](llms.txt) and read the owning crate or guide (`docs/architecture.md`, `docs/engine/`, `docs/media/`).
- Keep `dubu` pure Rust (`Cargo.toml` workspace); do not add Python packages or re-introduce a `llama.cpp` runtime fork (`llama.cpp` is benchmark-only under `benchmarks/external/llama-cpp/`, and `usb4-rdma` stays in its separate repository).
- Use size-only model/profile names (`20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `100gb`, `180gb`, `200gb-2node`, `400gb-4node`, `480gb`; `dubu quantize --size <SIZE>`) and let `ComputePlan` adapt graphs, sync cadence, microbatch caps, tensor chunking, and KV step-down per host.
- Media serving is ComfyUI-only (`crates/dubu-media`). Behavioral calibration belongs in [dubu-elastic](https://github.com/han-minhee/dubu-elastic) and the pure-Rust `dubu-jjigae` pipeline (`dubu quantize --lora` folds GGUF/PEFT LoRA adapters during quantization).
- Define models under `catalog/models/*.json` and thin size-tier profiles under `catalog/profiles/*.json` (media lock at `catalog/media/models.json`); build and verify catalog files with `dubu catalog build`, `dubu catalog resolve`, and `dubu catalog verify` ([setup](docs/setup.md)). Keep `dubu-stack/catalog` private until launch.
- Use [release signing](docs/release.md#release-signing) for image signatures; only the public key belongs in `keys/cosign.pub`.
- Keep model weights, API keys, TLS private keys, and private host state out of Git.
- Iterate with `.cargo/config.toml` short aliases (`cargo check-short`, `cargo clippy-short`, `cargo test-short`). Verify full changes with `cargo xtask check` (`cargo fmt --all --check`, `cargo clippy -D warnings`, workspace tests, and catalog verification) and run [packed expert parity tests](docs/engine/architecture.md#packed-experts) when changing GGUF expert layouts or routing kernels. Verify both fully and partially spilled experts against resident weights. Use `cargo xtask verify crates|compose|site|release` for packaging and deployment checks.
- Use [benchmarks/README.md](benchmarks/README.md) for matched inputs and timing boundaries. Record benchmarks and worklogs externally (not in Git).
- The [Qwen4 replica guide](docs/qwen4-replicas.md) owns the Q8 worker and TLS ingress setup.

## CubeCL and CubeK forks

Use [CubeCL latest](https://github.com/han-minhee/cubecl/tree/latest) for runtime and backend support and [CubeK latest](https://github.com/han-minhee/cubek/tree/latest) for reusable kernels and hardware queries. Prefer existing APIs before adding dubu-stack-specific implementations.

- Declare versions and shared features in `[workspace.dependencies]`. Select the forks in the root [Cargo.toml](Cargo.toml) under `[patch.crates-io]`. Member crates inherit with `workspace = true`. Keep local path overrides out of Git.
- Use `--locked` for routine builds and tests. The branches advance independently. [Cargo.lock](Cargo.lock) records the tested pair.
- Keep each fork’s `main` aligned with upstream. Base upstream PRs on upstream `main` and keep dubu-stack-specific wiring on `latest`. Preserve pending fixes during syncs and verify upstream equivalents before dropping patches.

Keep [#2579](https://github.com/tracel-ai/cubecl/pull/2579) on CubeCL `latest` while [#1821](https://github.com/tracel-ai/cubecl/pull/1821) is pending. Isolate its launch API in [the HIPRTC adapter](crates/dubu-kernels/src/hiprtc/mod.rs). Before retiring the patch, verify that the replacement detects rejected submissions before fallback, skips graph planning and recording, and passes HIP stream ordering, GEMM, attention and graph replay tests.

When updating either fork, follow these steps.

1. If both change, update CubeCL first. Point CubeK’s direct CubeCL Git dependencies at the same fork URL and `latest` branch as dubu-stack. Test the affected fork changes before advancing each integration branch.
2. In dubu-stack, run `cargo update -p cubecl` or `cargo update -p cubek` for the intended changes. Review the lockfile diff and `cargo tree --locked -p dubu-kernels`. dubu-stack and CubeK must share one CubeCL revision. Expect one Git revision per fork. Separately released packages such as `cubecl-hip-sys` can come from crates.io.
3. Run `cargo xtask check` and focused tests on affected backends. The fast workspace test tier skips `dubu-kernels`, `dubu-models` and `dubu-engine` (`cargo xtask test --tier gpu` runs them). For shared-memory changes, run `cargo test --locked -p dubu-kernels --lib shared_memory_limit_respects_matrix_reservations`.
4. Commit the tested lockfile with any manifest changes. Record both fork SHAs, hardware, results and gaps in the DUBU worklog.
