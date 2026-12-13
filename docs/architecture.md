# Architecture

Dubu is one Rust workspace. The CLI, the HTTP server, and benchmarks use the
same text engine. The appliance runs that server and routes authenticated
requests to text or media services.

- **Text engine.** `dubu-engine` runs generation with model code from
  `dubu-models` and CubeCL kernels from `dubu-kernels`. GGUF, tokenization,
  weight layouts, and the KV cache live in their own crates.
- **Serving.** `dubu-server` owns model residency, `/v1/chat/completions`,
  `/v1/embeddings`, `/v1/responses` (Responses API with SSE), and
  `GET /v1/realtime` (WebSocket bidirectional streaming for live text models such
  as `qwen4-35b-a3b` and `gemma-4-e4b-it`, with optional TTS/STT bridges).
  `dubu-appliance` stages the catalog, checks memory and thermal headroom,
  launches the native server, and uses Pingap for TLS.
- **Media & Audio.** `dubu-media` keeps the prioritized job ledger (`P1_audio` >
  `P2_image` > `P3_video`) and sends image, video, TTS, and STT workflows to
  ComfyUI (or delegates speech/transcription to OpenAI-compatible HTTP
  upstreams). It can share the appliance's admission checks or run on its own.
- **Transport.** `dubu-dist` provides in-process, TCP, cross-OS USB4-IP
  (Windows USB4NET / macOS Thunderbolt Bridge / Linux `thunderbolt-net`), and
  Linux `usb4-rdma` transports. [USB4 setup](usb4.md) covers both the
  heterogeneous Windows/macOS USB4-IP flow and the Linux daemon flow.
- **Tools.** `dubu eval` runs benchmarks. `dubu ops` validates catalogs and
  release inputs. [Benchmark baselines](../benchmarks/README.md) include
  external `llama.cpp` comparisons.

Model, tuning, and media definitions live in [catalog](../catalog/).
[Deploy](../deploy/) holds the container and Compose files. For the
shared-memory design, read [Inference on shared memory](engine/architecture.md),
[NPU Offloading on UMA](engine/npu.md), and [Stack Configuration](engine/configuration.md).
