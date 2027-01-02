<div align="center">

<img src="docs/assets/dubu-icon.svg" alt="dubu-stack" width="72" height="72">

# dubu-stack

**One stack for all inference — pure Rust, CubeCL kernels, UMA quantization, N-tier hardware & clusters.**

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

Downloads `v0.1.0` and verifies SHA-256 against `SHA256SUMS.txt`.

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

From source:

```sh
cargo build --locked --release -p dubu-cli
./target/release/dubu
```

For small embedded builds (single model family and backend, no TUI/media/bench):

```sh
cargo build --locked --release --no-default-features --features "cpu,model-qwen4" -p dubu
cargo build --locked --release --no-default-features --features "cpu,model-qwen4,serve" -p dubu-cli
```

See [Feature-gated & embedded builds](docs/extending.md#feature-gated--embedded-builds) for the full feature matrix.

Starts on `127.0.0.1:13828` with hardware detection and terminal UI.

```sh
curl http://127.0.0.1:13828/v1/models
```

## Highlights

- **Pure Rust & CubeCL:** Optimized GPU kernels for ROCm HIP, Metal, CUDA, and WGPU plus **4/4 live on-die NPU vendors** (Apple ANE, AMD XDNA 2, Intel NPU 5000, Qualcomm Hexagon V81) unified under `models/npu_bridge/` across all 11 LLM architectures and 4 native diffusion engines, with GPU-packed `PinnedHipStage` XDNA 2 (`DUBU_XDNA_CPU_PACK=1` opt-in), direct `5376` Intel NPU dispatch (`INTEL_MAX_DIRECT_DIM=5376`), unified `DUBU_NPU_PROFILE=1`, `76.5%` `Qwen3-4B` Tier 3 across `5/5` backends, grouped 4-token multi-ISA CPU MoE, `dubu bench hardware autotune`, `DUBU_ACCEL_ABI_V1` plugins, and automatic verified runtime setup (`runtime.auto_deps=true`, `dubu deps`, `dubu doctor --fix deps|dxc|rdma`) — no Python or C++ runtime.
- **Enterprise `B=64` serving & clusters:** Continuous batching with batched GPU sampling, radix prefix reuse (incl. `qwen4` pinned-boundary snapshots: `66.2%–66.4%` hit, `47.0` `C=1` / `58.8` `C=4` `out_tok/s` @ `85W`), and bounded admission (`+62% C=1 / +30–33% C=4` vs `vLLM`/`SGLang` at `2.7×–3.0×` less VRAM); NVMe offload (`ssd.offload=auto`) and **Multi-node Clusters** ([usb4-rdma](https://github.com/han-minhee/usb4-rdma) / TCP; `+23.8%` TP2 decode & `−72.2%` launches on `ling-3-3-flash`).
- **UMA & media quantization:** Native `.dubu` v1 format (header SHA-256 integrity, Row-Quad `DQ2`–`DQ8`, `UE5M3`, `FWHT-32`, `--recipe dynamic-hq`, rotated KV), `QuantCodecRegistry` (`dubu config formats`), experimental FP4 (`MXFP4`/`NVFP4`), direct GGUF, and `W8A8 INT8 convrot` + `EasyCache` media speed (`−3%` to `−8%` faster than BF16 at `−50%` VRAM; `MAGI-2` `7.23×` DiT / `8.31×` TurboVAED).
- **Serve or embed:** CLI, headless OpenAI/Responses/Realtime, Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`), Ollama discovery (`/api/version`, `/api/tags`, `/api/ps`, `/api/show`), OpenAPI 3.1 (`/v1/openapi.json`), and loopback-safe CORS HTTP server (`/` returns a JSON service descriptor with `quant_codecs`), `dubu cluster gateway`, native GPU diffusion engines (`MAGI-2`, `FLUX.3-Klein`, `Krea 2 Turbo`, `MiniMax-H3`), ComfyUI media (`/v1/media/models`, `/v1/media/workflows`, `/v1/media/comfyui/prompt`), the thin `dubu` Rust SDK crate, and the unified [dubu-kimchi](https://github.com/han-minhee/dubu-kimchi) WebUI (`dubu-kimchi serve`).

## Dubu ecosystem

| Repository | Role |
| --- | --- |
| `usb4-rdma` | Userspace RDMA transport over USB4/Thunderbolt (`usb4-rdmad`, `usb4-rdma-ctl`) |
| `dubu-stack` | Pure-Rust inference runtime, headless OpenAI/Responses/Realtime/Media server, quantizer, catalog, cluster, engine/hardware benchmarks |
| `dubu-kimchi` | Unified user app: Coding Agent, Deep Research, Unified WebUI & TUI Studio (Agent, Media, Voice, 3D, Stack Control) |
| `dubu-jjigae` | Pure-Rust Heretic behavioral calibration & abliteration pipeline |
| `dubu-elastic` | Python/PyTorch research lab: architecture, distillation, Engram grafting, macro LLM benchmarks & leaderboard |
| `dubu-verify` | Pure-Rust + Lean 4 kernel/CubeCL/runtime verification pipeline |

## Hardware

| Platform | OS | Backend |
| --- | --- | --- |
| AMD Strix Halo & Gorgon Halo | Linux | ROCm HIP · XDNA 2 NPU |
| Apple Silicon | macOS | Metal · Apple ANE |
| NVIDIA | Linux / Windows | CUDA, WGPU |
| Snapdragon X Series | Windows Arm64 | WGPU · Hexagon V81 |
| Snapdragon 8 Elite | Android (`aarch64`) | WGPU, Vulkan ([cross-build](docs/engine/android.md)) |
| Intel GPU | Windows / Linux | WGPU, Vulkan · Intel NPU 5000 |
| Multi-node Cluster | Linux / macOS / Windows | `usb4-rdma`, `windows-nd2`, `usb4-ip`, TCP |

Run `dubu doctor` to inspect devices, `dubu bench hardware autotune --save-calibration` to persist v3 calibration, or load custom accelerators via `DUBU_ACCEL_ABI_V1`. See [Tested systems](docs/systems.md) and [Device matrix](docs/engine/device-matrix.md).

## Models

Profiles (`20gb`–`480gb`) cover Qwen4, Gemma 4, Muse Glimmer, NemoChonk, Ling-3-3-Flash, and DeepSeek V4.1 Flash (including uncensored catalog variants), plus 19 pinned image, video, TTS, and STT media models. See [Serve models](docs/serving.md), [Media & audio](docs/media/pipeline.md), and [weight licenses](docs/model-licenses.md).

## Documentation

| Area | Guides |
| --- | --- |
| Getting started | [Install & setup](docs/setup.md) · [Why dubu-stack](docs/why-dubu.md) · [Serve models](docs/serving.md) · [Quantization](docs/quantization.md) · [Formats](docs/formats.md) |
| Deployment & scaling | [Deploy appliance](docs/deployment.md) · [Multi-node USB4](docs/usb4.md) · [Windows USB4 RDMA](docs/windows-usb4-rdma.md) · [usb4-rdma docs](https://han-minhee.github.io/usb4-rdma/) · [Media & audio](docs/media/pipeline.md) |
| Architecture & hardware | [Tested systems](docs/systems.md) · [Architecture](docs/architecture.md) · [Extending](docs/extending.md) · [Stack configuration](docs/engine/configuration.md) · [Device matrix](docs/engine/device-matrix.md) · [NPU offloading](docs/engine/npu.md) · [Android (Snapdragon 8)](docs/engine/android.md) |
| Project & crates | [Crates](crates/README.md) · [Benchmarks](benchmarks/README.md) · [dubu-kimchi](https://github.com/han-minhee/dubu-kimchi) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Trademarks](TRADEMARKS.md) · [Citation](#citation) · [License](#license) |

## Citation

If you use `dubu-stack` in your research or software, please cite it using [CITATION.cff](CITATION.cff) or the following BibTeX entry:

```bibtex
@software{han_2026_dubu_stack,
  author = {Han, Minhee},
  title  = {{dubu-stack}: Pure-Rust AI Inference, ComfyUI Media Gateway, and UMA Appliance Stack},
  year   = {2026},
  url    = {https://github.com/han-minhee/dubu-stack}
}
```

## License

Dual-licensed under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

The `dubu-stack`, `dubustack`, `dubu`, `DUBU`, and `Dubu` marks and official logo/icon artwork (`dubu-icon.svg`) are reserved trademarks of Han, Minhee; see [TRADEMARKS.md](TRADEMARKS.md) and [NOTICE](NOTICE). Third-party models and workflows referenced in `catalog/` remain subject to their upstream licenses (see [compliance](docs/media/compliance.md)).
