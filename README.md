# DUBU

Dubu (두부) means tofu in Korean.

<img src="docs/assets/dubu-icon.svg" alt="" width="84" height="84">

Dubu is a Rust inference engine for computers with shared CPU and GPU memory. Run a GGUF model locally, serve text through an OpenAI-compatible API, or send image and video jobs to ComfyUI.

Dubu budgets model weights and the KV cache against available RAM. It can repack supported quantized weights for GPU reads. On two Linux hosts, the native engine can split a model by layer and send activations over USB4. [Website & Docs](https://han-minhee.github.io/dubu-stack/) · [How it works](docs/engine/architecture.md) · [Benchmarks](benchmarks/README.md)

## Get started

Install Rust with `rustup` and run the bootstrap script, or build directly from a checkout. See [the setup guide](docs/setup.md) and [the quickstart](docs/quickstart.md) for Hugging Face pulls, appliance scaffolding, and platform backends.

```sh
# One-line setup (Linux / macOS)
curl -fsSL https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.sh | bash

# Or from a checkout
cargo build --locked --release -p dubu-cli
./target/release/dubu init --pull
./target/release/dubu up
```

Or run a pinned local file directly with `dubu run -m /path/to/Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 8`.

## Targets

| Hardware | OS | Target |
| --- | --- | --- |
| AMD Strix Halo | Linux | Engine, appliance, and ComfyUI |
| AMD Gorgon Halo | Linux | HIP engine |
| Apple Silicon | macOS | Metal engine |
| Snapdragon X / X2 | Windows Arm64 | WGPU engine |

[Hardware details](docs/engine/device-matrix.md) · [Easy setup](docs/setup.md) · [Deployment](docs/deployment.md) · [Two hosts over USB4](docs/usb4.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [License](#license) · [Trademarks](TRADEMARKS.md)

## License

Dual-licensed under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

The `DUBU` and `Dubu` marks and official logo/icon artwork (`dubu-icon.svg`) are reserved trademarks of Han, Minhee; see [TRADEMARKS.md](TRADEMARKS.md) and [NOTICE](NOTICE). Third-party models and workflows referenced in `catalog/` remain subject to their upstream licenses (see [compliance](docs/media/compliance.md)).
