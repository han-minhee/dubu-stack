<div align="center">

<img src="docs/assets/dubu-icon.svg" alt="dubu-stack" width="72" height="72">

# dubu-stack

**One stack for all inference — pure Rust, CubeCL kernels, UMA quantization, and N-tier hardware & cluster scaling.**

[![Release](https://img.shields.io/github/v/release/han-minhee/dubu-stack?style=flat-square&color=a8446c)](https://github.com/han-minhee/dubu-stack/releases)
[![CI](https://img.shields.io/github/actions/workflow/status/han-minhee/dubu-stack/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/han-minhee/dubu-stack/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-3f3f46?style=flat-square)](https://han-minhee.github.io/dubu-stack/)
[![Rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-52525b?style=flat-square&logo=rust&logoColor=white)](crates/README.md)
[![USB4: usb4-rdma](https://img.shields.io/badge/USB4-usb4--rdma-a8446c?style=flat-square)](https://github.com/han-minhee/usb4-rdma)
[![License: MIT / Apache-2.0](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-52525b?style=flat-square)](#license)

[Docs](https://han-minhee.github.io/dubu-stack/) · [Install](docs/setup.md) · [Serve](docs/serving.md) · [Quantization](docs/quantization.md) · [Architecture](docs/architecture.md) · [Benchmarks](benchmarks/README.md) · [usb4-rdma](https://han-minhee.github.io/usb4-rdma/)

</div>

---

Serves GGUF and native `.dubu` models over OpenAI-compatible APIs, with NVMe SSD offload and USB4 multi-node clustering via [usb4-rdma](https://github.com/han-minhee/usb4-rdma). *dubu* (두부) means tofu in Korean.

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

- **Pure Rust & CubeCL kernels:** Highly optimized CubeCL GPU kernels across ROCm HIP, Metal, CUDA, and WGPU with zero Python or C++ runtime glue.
- **N-tier hardware & clusters:** Scales across UMA, discrete GPUs, NPUs, NVMe SSD offload (`ssd.offload=auto`), and N-node clusters via [usb4-rdma](https://github.com/han-minhee/usb4-rdma) or TCP.
- **UMA-optimized quantization:** Native `.dubu` Row-Quad (`DQ2`–`DQ8`), `UE5M3` scales, `FWHT-32` rotation, and rotated KV tuned for unified memory, plus direct GGUF loading.
- **Single program, pure-Rust dependencies:** One binary for CLI, OpenAI/Responses/Realtime serving, `dubu cluster gateway`, ComfyUI media, and the embeddable `dubu` crate — cleanly organized as pure-Rust workspace crates.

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
| Deployment & scaling | [Deploy appliance](docs/deployment.md) · [Multi-node USB4](docs/usb4.md) · [usb4-rdma docs](https://han-minhee.github.io/usb4-rdma/) · [Media & audio](docs/media/pipeline.md) |
| Architecture & hardware | [Tested systems](docs/systems.md) · [Architecture](docs/architecture.md) · [Stack configuration](docs/engine/configuration.md) · [Device matrix](docs/engine/device-matrix.md) · [NPU offloading](docs/engine/npu.md) |
| Project & crates | [Crates](crates/README.md) · [Benchmarks](benchmarks/README.md) · [dubu-kimchi](https://github.com/han-minhee/dubu-kimchi) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Trademarks](TRADEMARKS.md) · [License](#license) |

Browse the docs site at [han-minhee.github.io/dubu-stack](https://han-minhee.github.io/dubu-stack/).

## License

Dual-licensed under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

The `dubu-stack`, `dubu`, `DUBU`, and `Dubu` marks and official logo/icon artwork (`dubu-icon.svg`) are reserved trademarks of Han, Minhee; see [TRADEMARKS.md](TRADEMARKS.md) and [NOTICE](NOTICE). Third-party models and workflows referenced in `catalog/` remain subject to their upstream licenses (see [compliance](docs/media/compliance.md)).
