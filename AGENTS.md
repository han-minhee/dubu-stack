# dubu-stack

Pure-Rust monorepo for `dubu-stack` — topology-aware, multi-tier AI inference built for Strix Halo, Mac, and iGPUs with a unified backend for all hardware and ComfyUI media serving.

- Start with [llms.txt](llms.txt) and read the owning crate or guide (`docs/architecture.md`, `docs/extending.md`, `docs/engine/`, `docs/media/`).
- Keep `dubu-stack` pure Rust (`Cargo.toml` 7-layer workspace); do not add Python packages or re-introduce a `llama.cpp` runtime fork (`llama.cpp` is benchmark-only under `benchmarks/external/llama-cpp/`, `usb4-rdma` stays in its separate repo, Heretic abliteration lives in `dubu-jjigae`, macro LLM evals/ingest live in `dubu-elastic`, and the unified WebUI lives in `dubu-kimchi`).
- Preserve the strict DAG across workspace crates (Layer 0 `dubu-core` has zero CubeCL dependency; `dubu-tokenizer` and `dubu-catalog` are host-only; `dubu` is a thin SDK facade without `_tooling` or `_server` internal re-exports). See [docs/extending.md](docs/extending.md) for extension registries (`OptimizationRegistry`, `ModelFamilyRegistry`).
- Use size-only model/profile names (`20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `100gb`, `180gb`, `200gb-2node`, `400gb-4node`, `480gb`; `dubu quantize --size <SIZE>`) and let `ComputePlan` and `ExecutionRecipe` (`engine.recipe` / `--recipe <name>` / `[recipes.<name>]`; `auto` selects the best built-in recipe or falls back to `universal`) adapt graphs, kernel paths, sync cadence, microbatch caps, tensor chunking, and KV step-down per host.
- Use `cargo test-host` for hardware-independent tests. For a local host-only check set `DUBU_CHECK_HOST_ONLY=1`. Preserve full device checks in CI and release verification.
- Keep [chat reasoning](docs/serving.md#chat-reasoning) opt-in by default. Test template delimiters and both streaming and complete responses when changing the parser.
- Keep replica routing in `crates/dubu-server/src/gateway.rs`. Preserve per-node streaming limits and test with mock workers. See [serving](docs/serving.md).
- Keep ComfyUI media in `crates/dubu-server/src/media`. Keep inference in `dubu-engine`/`dubu-models` and headless serving in `dubu-server` (no embedded WebUI; `dubu-kimchi serve` hosts the unified WebUI). Keep process management and Ops TUI in `dubu-cli`.
- Define models under `catalog/models/*.json` and thin size-tier profiles under `catalog/profiles/*.json` (media lock at `catalog/media/models.json`); build and verify catalog files with `dubu models build`, `dubu models resolve`, and `dubu models verify` ([setup](docs/setup.md)). Keep discovery metadata-only and scope its fallback cache to endpoint, repository and revision. Publish only the native file index selection through the Hub overlay. Keep recipe-only checkpoints out of downloadable profiles. Run `python scripts/prepare-hub.py --sync` before building and check the [Hub overlay](docs/release.md#local-hub-review). Run `python scripts/check-api.py` for standalone API boundaries.
- Run `python scripts/readiness.py --local` on a clean tree and `python scripts/test-install.py` for installer changes. Keep the [release checks](docs/release.md#final-readiness-check) aligned with the artifact matrix.
- Use [release signing](docs/release.md#release-signing) for image signatures; only the public key belongs in `keys/cosign.pub`.
- Keep model weights, API keys, TLS private keys, and private host state out of Git.
- Iterate with `.cargo/config.toml` short aliases (`cargo check-short`, `cargo clippy-short`, `cargo test-short`). Verify full changes with `cargo xtask check` (`cargo fmt --all --check`, `cargo clippy -D warnings`, workspace tests, and catalog verification) and run [packed expert parity tests](docs/engine/architecture.md#packed-experts) when changing GGUF expert layouts or routing kernels. Verify both fully and partially spilled experts against resident weights. Use `cargo xtask verify crates|compose|site|release` for packaging and deployment checks.
- Use [benchmarks/README.md](benchmarks/README.md) for matched inputs and timing boundaries. Record benchmarks and worklogs externally (not in Git).

Check the [CPU regression tests and archive build prerequisites](docs/release.md) before changing backend packaging. Run CI’s Rust documentation check for all three crates.

Keep the Release workflow target choices aligned with `python scripts/release-assets.py --matrix all`. For CPU release traces, follow [archive qualification](docs/release.md#archive-qualification). Retain the raw PLIRON dumps. Test the median threshold and ordered kernel checks with `python scripts/test-release-parity.py`.

## Backend changes

Follow the [registry rehearsal](docs/release.md#registry-rehearsal) for fork updates. Check all 22 packages with `scripts/stage-registry.py` and retain the exact version alongside the `dubu` Git branch. Keep one CubeCL revision in `cargo tree --locked -p dubu`. Check the [HIPRTC adapter](crates/dubu-kernels/src/kernels/hiprtc/mod.rs) for rejected submissions, stream ordering and graph replay. Run `cargo xtask test --tier gpu` on target hardware and compare packaged builds with the same source build before release.
