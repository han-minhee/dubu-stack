# Architecture

Dubu is one Rust workspace. The CLI, the HTTP server, and benchmarks use the
same text engine. The appliance runs that server and routes authenticated
requests to text or media services.

- **Text engine.** `dubu-engine` runs generation with model code from
  `dubu-models` and CubeCL kernels from `dubu-kernels`. GGUF, tokenization,
  weight layouts, and the KV cache live in their own crates.
- **Serving.** `dubu-server` owns model residency and the text API.
  `dubu-appliance` stages the catalog, checks memory and thermal headroom,
  launches the native server, and uses Pingap for TLS.
- **Media.** `dubu-media` keeps the job ledger and sends workflows to
  ComfyUI. It can share the appliance's admission checks or run on its own.
- **Transport.** `dubu-dist` provides in-process, TCP, and Linux USB4
  transports. [USB4 setup](usb4.md) covers the separate daemon and rank flow.
- **Tools.** `dubu eval` runs benchmarks. `dubu ops` validates catalogs and
  release inputs. [Benchmark baselines](../benchmarks/README.md) include
  external `llama.cpp` comparisons.

Model, tuning, and media definitions live in [catalog](../catalog/).
[Deploy](../deploy/) holds the container and Compose files. For the
shared-memory design, read [Inference on shared memory](engine/architecture.md).
