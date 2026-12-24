# dubu-stack

Topology-aware, multi-tier AI inference built for Strix Halo, Mac, and iGPUs — with a unified backend for all hardware. dubu (두부) means tofu in Korean.

<img src="docs/assets/dubu-icon.svg" alt="" width="84" height="84">

Run a local AI server with GGUF or native `.dubu` models. The terminal dashboard manages models and chat. Applications can use the OpenAI-compatible HTTP API or load the inference library directly.

It works out of the box on shared-memory laptops and desktops, and can split larger models across machines over USB4. [Docs](https://han-minhee.github.io/dubu-stack/) · [Why dubu-stack](docs/why-dubu.md) · [Quantization](docs/quantization.md) · [How it works](docs/engine/architecture.md) · [Benchmarks](benchmarks/README.md)

## Why dubu-stack

- **UMA-first, scales out:** Optimized for unified memory, while scaling across discrete GPUs, NPUs, and clusters.
- **Row-Quad quantization:** GGUF direct or `.dubu` (`DQ2`–`DQ8`), `UE5M3`, `FWHT-32`, and rotated KV.
- **Multi-tier scaling:** Shared-memory budgets, NVMe SSD tiering, and USB4 clustering.
- **Serving and media:** OpenAI, Anthropic, Realtime, and ComfyUI in one appliance.

## Start a local server

Use the [installer](docs/setup.md#install) for a verified release binary. Then open a terminal and run `dubu`. To build the candidate from this checkout with Rust and Git, run the following commands.

```sh
cargo build --locked --release -p dubu-cli
./target/release/dubu
```

The first launch checks your hardware and suggests a model. Choose a local file or review the download, accept the loopback address and port, then open Chat in the dashboard. Try asking for a one-sentence explanation of shared memory. When you quit, choose whether to keep the server running.

With the default port, check the loaded model from a second terminal.

```sh
curl http://127.0.0.1:13828/v1/models
```

See [setup](docs/setup.md) for unattended hosts, [the Rust API](crates/README.md) for embedding, and [model formats](docs/formats.md) for conversion.

## Find your starting point

- [Select a model](docs/setup.md#hugging-face-catalog) and review [weight licenses](docs/model-licenses.md).
- [Route inference across multiple nodes](docs/serving.md#one-gateway-for-multiple-inference-nodes) with `dubu gateway nodes.json`.
- [Connect an HTTP client](docs/serving.md) or [embed the Rust library](crates/README.md).
- [Develop and benchmark](CONTRIBUTING.md) against the locked [CubeCL fork](https://github.com/han-minhee/cubecl/tree/dubu).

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
