# Dubu for Rust

Load a model once and reuse it for multiple prompts. No CLI profile is required.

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

The default backend is `wgpu`. For a specific build disable default features and enable `cpu`, `hip`, `cuda`, `vulkan`, `metal` or `metal-native` consistently across both dependencies. Enable `dubu/research` for `Model::research` and the low-level `dubu::research` modules. Internal modules can change between releases.

Install `dubu-cli` for the `dubu` command. Launch it in a terminal to configure a local server. The `xtask` package is for maintainers.
