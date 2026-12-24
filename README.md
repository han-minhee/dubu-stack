# dubu-stack

<img src="docs/assets/dubu-icon.svg" alt="dubu-stack icon" width="72" height="72">

Pure-Rust local AI inference for unified-memory machines (AMD Strix Halo, Apple Silicon, integrated GPUs, and Windows Arm64). A single CubeCL kernel stack targets HIP, Metal, WGPU, CUDA, and CPU. *dubu* (두부) means tofu in Korean.

Run GGUF or native `.dubu` models locally through the terminal dashboard, serve OpenAI- and Anthropic-compatible HTTP APIs, or embed the Rust crate directly. Larger models can stream cold MoE experts from NVMe SSD or split across machines over USB4.

[Documentation](https://han-minhee.github.io/dubu-stack/) · [Install](docs/setup.md) · [Serve models](docs/serving.md) · [Quantization](docs/quantization.md) · [Architecture](docs/architecture.md) · [Benchmarks](benchmarks/README.md)

## Install and start a local server

The installers download the `v0.1.0` archive for your platform and backend, then verify its SHA-256 digest against `SHA256SUMS.txt` before replacing the executable. Inspect the script before running it.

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

To build from this checkout with Rust and Git instead:

```sh
cargo build --locked --release -p dubu-cli
./target/release/dubu
```

On first terminal launch, `dubu` checks your hardware, suggests a model that fits your memory budget, accepts the loopback address (`127.0.0.1:13828`), and opens the dashboard. When you quit, choose whether to leave the server running.

Verify the running server from a second terminal:

```sh
curl http://127.0.0.1:13828/v1/models

curl http://127.0.0.1:13828/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Explain shared memory in one sentence."}]}'
```

See [setup](docs/setup.md) for unattended hosts and explicit `--backend` options, [the Rust API](crates/README.md) for embedding, and [model formats](docs/formats.md) for conversion.

## Key capabilities

- **Zero-copy unified memory:** `BudgetLedger` tracks alias-deduplicated memory quotas and cgroup v2 page-cache limits, while `ComputePlan` adapts batch caps, chunking, and `q8` to `q4` KV step-down per host.
- **GGUF direct and Row-Quad quantization:** Run GGUF files directly or convert to `.dubu` (`DQ2` to `DQ8`), with 128-bit `vec4<u32>` GPU reads, `UE5M3` scales (8x finer than `E8M0` in 1 byte per 32 weights), register-only `FWHT-32` rotation, progressive bit-planes, and rotated `q4` KV (3.76x smaller than F16).
- **NVMe SSD tiering and USB4 clustering:** `ssd.offload=on` is enabled by default for cold MoE experts and PLE tables. Split larger models across 2 to 8 hosts over `usb4-ip` or Linux `usb4-rdma`.
- **Multi-protocol serving and Rust embedding:** OpenAI (`/v1/chat/completions`, `/v1/embeddings`, `/v1/responses`), Anthropic (`/v1/messages`), WebSocket (`GET /v1/realtime`), multi-node routing via `dubu gateway nodes.json`, a prioritized ComfyUI media queue (`P1_audio`, `P2_image`, `P3_video`), and the `dubu` / `dubu-server` Rust crates.

## Published catalog models

All profiles use size-tier names (`20gb` to `480gb`). Review upstream [weight licenses](docs/model-licenses.md) before pulling or redistributing models.

| Model | CLI alias | Tiers | Notes |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | `qwen4-35b-a3b` | `20gb`, `42gb` | `ssd.offload=on`, Chat, Responses, Realtime |
| Gemma 4 31B | `gemma-4-31b` | `20gb`, `28gb`, `42gb` | KV `q8`, `q4`, `k4v3`, `k4v2` |
| Muse Glimmer 1.5 | `muse-glimmer-1-5` | `20gb`, `28gb`, `42gb` | Single-file native `.dubu` weights |
| NemoChonk-Nano-95B-A7B-Preview | `nemochonk-nano-95b-a7b-preview` | `42gb`, `56gb`, `84gb` | Chat |
| NemoChonk-Flash-422B-A24B-Preview | `nemochonk-flash-422b-a24b-preview` | `180gb`, `200gb-2node`, `400gb-4node`, `480gb` | Single-node `.dubu`, multi-node GGUF/TP |
| DeepSeek V4.1 Flash | `deepseek-4-1-flash` | `200gb-2node`, `400gb-4node`, `480gb` | 2-node TP2 + FP8 Engram on SSD (409.88 GB total) |

## Tested hardware

| Hardware | OS | Backend | Scope |
| --- | --- | --- | --- |
| AMD Strix Halo (`gfx1151`) | Linux | ROCm HIP | 1 and 2 nodes, appliance, and ComfyUI (238.1 GB/s STREAM Read) |
| AMD Gorgon Halo (`gfx1151`) | Linux | ROCm HIP | Engine target |
| AMD Radeon 890M | Linux | ROCm HIP | Gemma 4 31B |
| Apple M4 (24 GiB) | macOS | Metal native | Qwen4-35B-A3B (108.1 GB/s Read; `gemma-4-31b-20gb` times out on 24 GiB M4) |
| Snapdragon X / X2 | Windows Arm64 | WGPU | Gemma 4 31B, Qwen4-35B-A3B (113.1 GB/s Adreno X2-90 Read) |
| Intel Core Ultra | Windows / Linux | WGPU / Vulkan | Engine target (16..32 variable subgroup) |

Check detected devices and store a local calibration profile once per host:

```sh
dubu doctor
dubu bench hardware --suite synthetic --save-calibration
```

## Trade-offs

- **vLLM / SGLang** are a better fit for rack-scale multi-GPU fleets serving hundreds of concurrent users.
- **MLX** is a better fit for Python-first training or research loops running only on Mac.
- **llama.cpp** may support niche or newly released GGUF architectures sooner.

## Guides

[Setup](docs/setup.md) · [Serve models](docs/serving.md) · [Deployment](docs/deployment.md) · [Two hosts over USB4](docs/usb4.md) · [Device matrix](docs/engine/device-matrix.md) · [Why dubu-stack](docs/why-dubu.md) · [Quantization](docs/quantization.md) · [Crates](crates/README.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Trademarks](TRADEMARKS.md) · [License](#license)

Develop and benchmark against the locked [CubeCL fork](https://github.com/han-minhee/cubecl/tree/dubu).

## License

Dual-licensed under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

The `dubu-stack`, `dubu`, `DUBU`, and `Dubu` marks and official logo/icon artwork (`dubu-icon.svg`) are reserved trademarks of Han, Minhee; see [TRADEMARKS.md](TRADEMARKS.md) and [NOTICE](NOTICE). Third-party models and workflows referenced in `catalog/` remain subject to their upstream licenses (see [compliance](docs/media/compliance.md)).
