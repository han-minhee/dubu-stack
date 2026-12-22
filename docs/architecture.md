# Architecture

DUBU (Distributed Unified Backend for UMA) is a single Rust workspace optimized for integrated GPUs. The CLI, HTTP server, and benchmarks all share the same inference engine.

- **Text engine.** `dubu-engine` runs generation with model code from
  `dubu-models` and CubeCL kernels from `dubu-kernels`. GGUF, tokenization,
  weight layouts, and the KV cache live in their own crates.
- **Serving.** `dubu-server` owns model residency (including Router Mode on-demand
  loading and sleep/wake), OpenAI/Anthropic routes (`/v1/chat/completions`,
  `/v1/embeddings`, `/v1/messages`, `/v1/responses`, `GET /v1/realtime`),
  `/admin/v1/*` control routes, `/healthz`, `/readyz`, `/metrics`, auth,
  admission checks, Pingap TLS supervision, and Compose overlay launch.
- **Media & Audio.** `dubu-media` keeps the prioritized job ledger (`P1_audio` >
  `P2_image` > `P3_video`) and sends image, video, TTS, and STT workflows to
  ComfyUI (or delegates speech/transcription to OpenAI-compatible HTTP
  upstreams). It can share the appliance's admission checks or run on its own.
- **Transport.** `dubu-dist` provides in-process, TCP, cross-OS USB4-IP
  (Windows USB4NET / macOS Thunderbolt Bridge / Linux `thunderbolt-net`), and
  Linux `usb4-rdma` transports. [USB4 setup](usb4.md) covers both the
  heterogeneous Windows/macOS USB4-IP flow and the Linux daemon flow.
- **Tools.** `dubu bench` runs 4-tier evaluations and microbenchmarks (`dubu-bench`).
  `dubu catalog` builds, resolves, and verifies catalogs (`dubu-catalog`).
  `dubu-quant` handles quantization and `.dubu-cache` repacking.
  [Benchmark baselines](../benchmarks/README.md) include external `llama.cpp` comparisons.

Model, tuning, and media definitions live in [catalog](../catalog/).
[Deploy](../deploy/) holds the container and Compose files. For how
Dubu schedules work on integrated GPUs, read [How it works](engine/architecture.md),
[NPU Offloading on UMA](engine/npu.md), and [Stack Configuration](engine/configuration.md).
