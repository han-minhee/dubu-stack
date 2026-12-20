# DUBU

**D**istributed **U**nified **B**ackend for **U**MA. Dubu (두부) also means tofu in Korean.

<img src="docs/assets/dubu-icon.svg" alt="" width="84" height="84">

Dubu is a Rust AI inference engine optimized for integrated GPUs. Run GGUF models locally, serve an OpenAI-compatible API, or route image and video jobs to ComfyUI.

It works out of the box on shared-memory laptops and desktops, and can split larger models across machines over USB4. [Docs](https://han-minhee.github.io/dubu-stack/) · [Why Dubu](docs/why-dubu.md) · [How it works](docs/engine/architecture.md) · [Benchmarks](benchmarks/README.md)

[UMA source history](docs/uma-history.md) covers both predecessor stacks and their recovery.

## Get started

Install Rust with `rustup` and run the install script, or build from source. See [setup](docs/setup.md) and [quickstart](docs/quickstart.md) for Hugging Face pulls, Linux appliance setup, and GPU backends.

```sh
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.sh | bash

# Or build from a checkout
cargo build --locked --release -p dubu-cli
./target/release/dubu init --pull
./target/release/dubu up
```

To run a local GGUF file directly: `dubu run -m /path/to/Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 8`.

## Targets

| Hardware | OS | Target |
| --- | --- | --- |
| AMD Strix Halo | Linux | Engine, appliance, and ComfyUI |
| AMD Gorgon Halo | Linux | HIP engine |
| Apple Silicon | macOS | Metal engine |
| Snapdragon X / X2 | Windows Arm64 | WGPU engine |

[Hardware details](docs/engine/device-matrix.md) · [Setup](docs/setup.md) · [Deployment](docs/deployment.md) · [Two hosts over USB4](docs/usb4.md) · [Crates](crates/README.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [License](#license) · [Trademarks](TRADEMARKS.md)

## License

Dual-licensed under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

The `DUBU` and `Dubu` marks and official logo/icon artwork (`dubu-icon.svg`) are reserved trademarks of Han, Minhee; see [TRADEMARKS.md](TRADEMARKS.md) and [NOTICE](NOTICE). Third-party models and workflows referenced in `catalog/` remain subject to their upstream licenses (see [compliance](docs/media/compliance.md)).
