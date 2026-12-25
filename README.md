# dubu-stack

<img src="docs/assets/dubu-icon.svg" alt="dubu-stack icon" width="68" height="68">

Pure-Rust local AI inference for Strix Halo, Mac (Arm), and integrated GPUs. Serves GGUF and native `.dubu` models over OpenAI- and Anthropic-compatible APIs, with NVMe SSD offload and USB4 multi-node support. *dubu* (두부) means tofu in Korean.

[Docs](https://han-minhee.github.io/dubu-stack/) · [Install](docs/setup.md) · [Serve models](docs/serving.md) · [Quantization](docs/quantization.md) · [Architecture](docs/architecture.md) · [Benchmarks](benchmarks/README.md)

## Install

Installers download `v0.1.0` and verify SHA-256 against `SHA256SUMS.txt`. Inspect the script before running it.

```sh
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.sh -o install.sh
bash install.sh
"$HOME/.local/bin/dubu"
```

```powershell
# Windows (PowerShell)
Invoke-WebRequest https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.ps1 -OutFile install.ps1
.\install.ps1 -AddToPath
dubu
```

Build from source with Rust and Git:

```sh
cargo build --locked --release -p dubu-cli
./target/release/dubu
```

First launch checks your hardware, suggests a model, starts the server on `127.0.0.1:13828`, and opens the terminal dashboard.

```sh
curl http://127.0.0.1:13828/v1/models
```

## Highlights

- **Shared-memory first:** Zero-copy unified-memory planning in pure Rust with automatic KV fallback.
- **Row-Quad quantization:** GGUF direct or `.dubu` (`DQ2` to `DQ8`), `UE5M3` scales, `FWHT-32` rotation, and rotated KV.
- **Multi-tier scaling:** NVMe SSD offload (`ssd.offload=auto` by default) and USB4 clustering across hosts.
- **Serving and embedding:** OpenAI, Anthropic, Responses, Realtime, `dubu cluster gateway`, ComfyUI media, and the `dubu` Rust crate.

## Hardware

| Platform | OS | Backend |
| --- | --- | --- |
| AMD Strix Halo & Radeon iGPUs | Linux | ROCm HIP |
| Mac (Arm) | macOS | Metal |
| Snapdragon X series | Windows Arm64 | WGPU |
| Intel Core Ultra & discrete GPUs | Windows / Linux | WGPU, Vulkan, CUDA |

Run `dubu doctor` to check detected devices. See [Tested systems](docs/systems.md) and [Device matrix](docs/engine/device-matrix.md).

## Models

Size-tier profiles (`20gb` to `480gb`) cover Qwen4, Gemma 4, Muse Glimmer, NemoChonk, and DeepSeek V4.1 Flash. See [Serve models](docs/serving.md) and review [weight licenses](docs/model-licenses.md) before downloading.

## Documentation

| Area | Guides |
| --- | --- |
| Getting started | [Install & setup](docs/setup.md) · [Why dubu-stack](docs/why-dubu.md) · [Serve models](docs/serving.md) · [Quantization](docs/quantization.md) · [Formats](docs/formats.md) |
| Deployment & scaling | [Deploy appliance](docs/deployment.md) · [Multi-node USB4](docs/usb4.md) · [Media & audio](docs/media/pipeline.md) · [Qwen4 replicas](docs/qwen4-replicas.md) |
| Architecture & hardware | [Tested systems](docs/systems.md) · [Architecture](docs/architecture.md) · [Stack configuration](docs/engine/configuration.md) · [Device matrix](docs/engine/device-matrix.md) · [NPU offloading](docs/engine/npu.md) |
| Project & crates | [Crates](crates/README.md) · [Benchmarks](benchmarks/README.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Trademarks](TRADEMARKS.md) · [License](#license) |

Browse the published docs site at [han-minhee.github.io/dubu-stack](https://han-minhee.github.io/dubu-stack/).

## License

Dual-licensed under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

The `dubu-stack`, `dubu`, `DUBU`, and `Dubu` marks and official logo/icon artwork (`dubu-icon.svg`) are reserved trademarks of Han, Minhee; see [TRADEMARKS.md](TRADEMARKS.md) and [NOTICE](NOTICE). Third-party models and workflows referenced in `catalog/` remain subject to their upstream licenses (see [compliance](docs/media/compliance.md)).
