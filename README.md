<div align="center">

<img src="docs/assets/dubu-icon.svg" alt="dubu-stack" width="72" height="72">

# dubu-stack

**N-tier scalable inference engine**

[AMD Strix Halo benchmarks vs. llama.cpp](docs/why-dubu.md#benchmarks)

[![Release](https://img.shields.io/github/v/release/han-minhee/dubu-stack?style=flat-square&color=a8446c)](https://github.com/han-minhee/dubu-stack/releases)
[![CI](https://img.shields.io/github/actions/workflow/status/han-minhee/dubu-stack/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/han-minhee/dubu-stack/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-3f3f46?style=flat-square)](https://han-minhee.github.io/dubu-stack/)
[![Rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-52525b?style=flat-square&logo=rust&logoColor=white)](crates/README.md)
[![USB4: usb4-rdma](https://img.shields.io/badge/USB4-usb4--rdma-a8446c?style=flat-square)](https://github.com/han-minhee/usb4-rdma)
[![License: MIT / Apache-2.0](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-52525b?style=flat-square)](#license)

[Docs](https://han-minhee.github.io/dubu-stack/) · [Install](docs/setup.md) · [Serve](docs/serving.md) · [Quantization](docs/quantization.md) · [Architecture](docs/architecture.md) · [Benchmarks](benchmarks/README.md) · [usb4-rdma](https://han-minhee.github.io/usb4-rdma/)

</div>

---

*dubu* (두부) means tofu in Korean.

## Install

The installer downloads `v0.1.0` and checks the archive against `SHA256SUMS.txt`.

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

To build from a source checkout, run these commands.

```sh
cargo build --locked --release -p dubu-cli
./target/release/dubu
```

Complete setup in the terminal, then list models from a second terminal.

```sh
curl http://127.0.0.1:13828/v1/models
```

## Highlights

- **Pure Rust & CubeCL:** Optimized GPU kernels for ROCm HIP, Metal, CUDA, and WGPU — no Python or C++ runtime.
- **N-tier & clusters:** UMA, dGPU, NPU, NVMe offload (`ssd.offload=auto`), and N-node clusters ([usb4-rdma](https://github.com/han-minhee/usb4-rdma) / TCP).
- **UMA quantization:** Native `.dubu` Row-Quad (`DQ2`–`DQ8`, `UE5M3`, `FWHT-32`, rotated KV) plus direct GGUF.
- **Single program:** One binary and clean Rust workspace for CLI, OpenAI/Responses/Realtime serving, `dubu cluster gateway`, and media.

## Hardware

| Platform | OS | Backend |
| --- | --- | --- |
| AMD Strix Halo & Radeon iGPUs | Linux | ROCm HIP |
| Mac (Arm) | macOS | Metal |
| Snapdragon X series | Windows Arm64 | WGPU |
| Intel Core Ultra | Windows / Linux | WGPU, Vulkan |
| NVIDIA L4 | Linux | CUDA |

Run `dubu doctor` to inspect devices. See [Tested systems](docs/systems.md) and [Device matrix](docs/engine/device-matrix.md).

## Models

Profiles (`20gb`–`480gb`) cover Qwen4, Gemma 4, Muse Glimmer, NemoChonk, and DeepSeek V4.1 Flash. See [Serve models](docs/serving.md) and [weight licenses](docs/model-licenses.md).

## Documentation

| Area | Guides |
| --- | --- |
| Getting started | [Install & setup](docs/setup.md) · [Why dubu-stack](docs/why-dubu.md) · [Serve models](docs/serving.md) · [Quantization](docs/quantization.md) · [Formats](docs/formats.md) |
| Deployment & scaling | [Deploy appliance](docs/deployment.md) · [Multi-node USB4](docs/usb4.md) · [usb4-rdma docs](https://han-minhee.github.io/usb4-rdma/) · [Media & audio](docs/media/pipeline.md) |
| Architecture & hardware | [Tested systems](docs/systems.md) · [Architecture](docs/architecture.md) · [Stack configuration](docs/engine/configuration.md) · [Device matrix](docs/engine/device-matrix.md) · [NPU offloading](docs/engine/npu.md) |
| Project & crates | [Crates](crates/README.md) · [Benchmarks](benchmarks/README.md) · [dubu-kimchi](https://github.com/han-minhee/dubu-kimchi) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Trademarks](TRADEMARKS.md) · [License](#license) |

## License

Dual-licensed under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

The `dubu-stack`, `dubustack`, `dubu`, `DUBU`, and `Dubu` marks and official logo/icon artwork (`dubu-icon.svg`) are reserved trademarks of Han, Minhee; see [TRADEMARKS.md](TRADEMARKS.md) and [NOTICE](NOTICE). Third-party models and workflows referenced in `catalog/` remain subject to their upstream licenses (see [compliance](docs/media/compliance.md)).
