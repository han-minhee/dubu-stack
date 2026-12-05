# Architecture

Dubu is a single pure-Rust Cargo workspace organized by runtime layer, paired with declarative catalog data and container deployment definitions. `usb4-rdma` is an external pinned dependency (`crates/dubu-dist`), and `llama.cpp` is used only as an optional external benchmark baseline (`benchmarks/llama-cpp/`).

## Crates

- **Core & Storage**: `dubu-core` (DType, `DeviceProfile`, `UmaMemoryBudget`, quantizers, `.dubu-shard` v2, `.dubu-cache` SoA repacking, imatrix), `dubu-gguf` (zero-copy GGUF v2/v3 reader/writer), `dubu-tokenizer`, `dubu-kv` (heterogeneous paged & row-padded UMA KV cache).
- **Compute & Distributed**: `dubu-kernels` (CubeCL 0.11.4 `#[cube]` kernels for HIP/Vulkan/Metal/WGPU), `dubu-dist` (`inproc`, `tcp`, and optional Linux `usb4-rdma`).
- **Models & Serving**: `dubu-models`, `dubu-engine`, `dubu-server` (OpenAI + `/models/{load,unload}` HTTP backend).
- **Appliance & Media**: `dubu-media` (ComfyUI-only image/video workflow builders, crash-safe atomic job ledger, FFmpeg VCN VA-API transcoding, SHA-256 model lock verification), `dubu-appliance` (Axum + Pingap TLS control plane hosting LLM residency, UMA/thermal admission, and in-process or proxied `dubu-media` routes, plus `dubu-deploy`).
- **Benchmarking & Ops**: `dubu-bench` (`dubu eval`: 4-tier perf/SLO, KLD/PPL quant fidelity, RULER + over-refusal behavioral suites, Pareto gates, `--endpoint-kind llama-cpp`), `dubu-ops` (`dubu ops`: catalog verification, release checks, Heretic study preparation), `dubu-cli` (`dubu` unified binary).

## Declarative Data & Deployment

- `catalog/`: Model recipes (`recipes/`), node tier profiles (`profiles/`), ComfyUI model locks and workflows (`media/`), and Heretic config (`heretic/config.toml`).
- `deploy/`: Pinned external revisions (`pins.env`), Dockerfiles (`docker/appliance.Dockerfile`, `docker/media-comfy.Dockerfile`), Compose overlays (`compose/`), and `host-setup.sh`.
- `benchmarks/`: Upstream `llama.cpp` comparison patches (`llama-cpp/`), low-level `gfx1151` HIP instruments (`hardware/`), and behavioral corpora (`corpora/`).
