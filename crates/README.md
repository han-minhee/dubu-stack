# Dubu for Rust

[![Version](https://img.shields.io/badge/version-v0.1.0-a8446c?style=flat-square)](https://github.com/han-minhee/dubu-stack/releases)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-3f3f46?style=flat-square)](https://han-minhee.github.io/dubu-stack/)
[![License: MIT / Apache-2.0](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-52525b?style=flat-square)](https://github.com/han-minhee/dubu-stack#license)
[![GitHub](https://img.shields.io/badge/source-han--minhee%2Fdubu--stack-3f3f46?style=flat-square)](https://github.com/han-minhee/dubu-stack)

Load a model once and reuse it for multiple prompts. No CLI profile is required.

## Workspace crates

| Layer | Crate | Role |
| --- | --- | --- |
| 0 | `dubu-core` | Host-only core types, quantization math, topology, ledger, objects, HAL, residency, plan, scheduler, simulator, GGUF, and extension registries |
| 1 | `dubu-tokenizer`, `dubu-catalog`, `dubu-kernels` | Host-only tokenizer & catalog; CubeCL GPU/CPU kernels |
| 2 | `dubu-dist`, `dubu-kv`, `dubu-npu` | Distributed TP/PP transport (TCP, USB4-IP, USB4-RDMA), paged KV cache, NPU backends |
| 3 | `dubu-models` | Transformer & diffusion architectures, loaders, LoRA/Heretic hooks, `ModelFamilyRegistry` |
| 4 | `dubu-engine` | Inference engine lifecycle, batcher, speculative decoding, grammars |
| 5 | `dubu-bench` | Roofline, micro, layer, parity, and pipeline benchmarks |
| 6 | `dubu-quant` | Budget-guided Row-Quad quantization, auto-calibration, LoRA folding |
| 7 | `dubu`, `dubu-server`, `dubu-cli` | Thin `dubu` SDK facade (`Model`, `ModelBuilder`, optional `research`), headless Axum router, `dubu` CLI & Ops TUI |

## Quickstart

```toml
[dependencies]
dubu = "0.1.0"
dubu-server = "0.1.0"
```

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = dubu::Model::load(std::env::args().nth(1).expect("model path"))?;
    let params = dubu::GenerateParams { max_tokens: 32, ..Default::default() };
    println!("{}", model.generate("The capital of France is", &params)?);
    let _app = dubu_server::router(&model, "local");
    Ok(())
}
```

The embedded router omits admin routes. Pass the router to `axum::serve` on a loopback listener. The caller controls shutdown. Use `Model::stream` with an unbounded Tokio channel for incremental output. Generation blocks the calling thread.

The default backend is `wgpu`. For a specific build disable default features and enable `cpu`, `hip`, `cuda`, `vulkan`, `metal` or `metal-native` consistently across both dependencies. Enable `dubu/research` for `Model::research` and the low-level `dubu::research` modules. See [Extending](docs/extending.md) for adding new model families, optimization passes, or accelerator backends.

Install `dubu-cli` for the `dubu` command (headless server + Ops TUI with `Status`, `Models`, `Console`, `System` tabs and `Ctrl+K` palette). Use [`dubu-kimchi`](https://github.com/han-minhee/dubu-kimchi) (`dubu-kimchi serve`) for the unified WebUI and coding/media agent. The `xtask` package is for maintainers.
