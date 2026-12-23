# dubu-stack

Topology-aware, multi-tier AI inference built for Strix Halo, Mac, and iGPUs — with a unified backend for all hardware. dubu (두부) means tofu in Korean.

<img src="docs/assets/dubu-icon.svg" alt="" width="84" height="84">

dubu-stack is a pure-Rust AI inference stack focused on AMD Strix Halo, Apple Silicon Macs, and integrated GPUs, while delivering high performance on discrete GPUs, NPUs, tiered storage, and local appliances through a single unified backend. Run GGUF and `.dubu` models locally with the `dubu` CLI, serve an OpenAI- or Anthropic-compatible API, or route image and video jobs to ComfyUI.

It works out of the box on shared-memory laptops and desktops, and can split larger models across machines over USB4. [Docs](https://han-minhee.github.io/dubu-stack/) · [Why dubu-stack](docs/why-dubu.md) · [How it works](docs/engine/architecture.md) · [Benchmarks](benchmarks/README.md)

## Get started

Install Rust with `rustup` and run the install script, or build from source. See [setup](docs/setup.md) for quickstart commands, Hugging Face pulls, Linux appliance setup, and GPU backends.

```sh
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.sh | bash

# Or build from a checkout
cargo build --locked --release -p dubu-cli
./target/release/dubu init --pull
./target/release/dubu serve
```

To run a local GGUF file directly: `dubu run -m /path/to/Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 8`.

## Targets

| Hardware | OS | Target |
| --- | --- | --- |
| AMD Strix Halo | Linux | Engine, appliance, and ComfyUI |
| AMD Gorgon Halo | Linux | HIP engine |
| Apple Silicon | macOS | Metal engine |
| Snapdragon X / X2 | Windows Arm64 | WGPU engine |

[Hardware details](docs/engine/device-matrix.md) · [Setup](docs/setup.md) · [Deployment](docs/deployment.md) · [Two hosts over USB4](docs/usb4.md) · [Crates](crates/README.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [License](#license) · [Trademarks](TRADEMARKS.md)

## License

Dual-licensed under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

The `dubu-stack`, `dubu`, `DUBU`, and `Dubu` marks and official logo/icon artwork (`dubu-icon.svg`) are reserved trademarks of Han, Minhee; see [TRADEMARKS.md](TRADEMARKS.md) and [NOTICE](NOTICE). Third-party models and workflows referenced in `catalog/` remain subject to their upstream licenses (see [compliance](docs/media/compliance.md)).
