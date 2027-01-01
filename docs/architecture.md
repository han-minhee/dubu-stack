# Architecture

`dubu-stack` is a layered pure-Rust workspace (Layers 0–7) shared by the `dubu` SDK facade, headless `dubu-server`, `dubu` CLI/Ops TUI, and benchmarks. It targets unified-memory hosts first and scales across discrete GPUs, NPUs, tiered storage, and local clusters. See [Extending dubu-stack](extending.md) for the full dependency DAG and extension registries.

## Subsystems

| Layer | Crate | Responsibility |
| --- | --- | --- |
| **Core (0)** | `dubu-core` | Host-only `core` (dtypes, config, quant math, `ext` registries), `topo`, `ledger`, `objects`, `hal`, `residency`, `plan`, `sched`, `sim`, `gguf` |
| **Foundation (1)** | `dubu-tokenizer`, `dubu-catalog`, `dubu-kernels` | Host-only tokenizer & catalog; CubeCL GPU/CPU kernels (`hiprtc/{cache,rdma}.rs`, `cuda/wmma_cp_async/`) |
| **Runtime (2)** | `dubu-dist`, `dubu-kv`, `dubu-npu` | In-proc/TCP/`usb4-ip`/Linux `usb4-rdma` transport, paged KV cache, NPU probe & backends |
| **Models (3)** | `dubu-models` | LLM & diffusion architectures (`models/npu_bridge/`, `models/registry.rs`), loaders, LoRA/Heretic hooks |
| **Engine (4)** | `dubu-engine` | Runtime loop, batcher, speculative decoding, grammars |
| **Bench (5)** | `dubu-bench` | Roofline, micro, layer, parity, and pipeline benchmarks |
| **Quant (6)** | `dubu-quant` | Budget-guided Row-Quad quantization, auto-calibration, LoRA folding |
| **Apps (7)** | `dubu`, `dubu-server`, `dubu-cli` | Thin SDK facade (`Model`, `ModelBuilder`, optional `research`), headless OpenAI/Responses/Realtime/Media router, `dubu` CLI & Ops TUI |

## Related

- [Extending](extending.md) · [Benchmarks](../benchmarks/README.md) · [Catalog](../catalog/) · [Deploy](../deploy/)
- [Engine internals](engine/architecture.md) · [NPU offloading](engine/npu.md) · [Configuration](engine/configuration.md) · [USB4](usb4.md)
