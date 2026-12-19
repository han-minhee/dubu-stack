# Setup

DUBU (Distributed Unified Backend for UMA) is a Rust AI engine optimized for integrated GPUs.

- `dubu init` detects GPU, NPU, and RAM defaults and writes `config.json` and `dubu.json` (pass `--no-pull` to skip the starter download, or `--mode appliance` for Docker Compose).
- `dubu pull` downloads models from `dubu-stack/catalog` or any Hugging Face `owner/repo` and checks SHA-256 checksums.
- `dubu models` lists installed models, catalog aliases, and paths.
- `dubu doctor` checks GPU drivers, `dubu-npu` runtimes, USB4 interfaces, and config files.
- `dubu up` starts the OpenAI-compatible HTTP server at `http://127.0.0.1:8080/v1`.

## Install

Requires Rust (`rustup`) and Git.

**Linux / macOS:**

```sh
curl -fsSL https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.sh | bash
```

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.ps1 | iex
```

Pass `--check-deps` (Unix) or `-CheckDeps` (Windows) to check build tools, GPU drivers, and `dubu-npu` runtimes without installing. Pass `--from-source .` (`-FromSource .` on Windows) to build from a local checkout.

To build manually for a specific tested backend:

```sh
# Linux (AMD Strix Halo, Radeon 890M)
cargo build --locked --release -p dubu-cli --no-default-features --features hip

# macOS (Apple M4)
cargo build --locked --release -p dubu-cli --no-default-features --features metal-native

# Windows Arm64 (Snapdragon X2 / Adreno X2-90)
cargo build --locked --release -p dubu-cli
```

## Pull a supported model

Dubu focuses on four core models: `qwen4-35b-a3b`, `gemma-4-31b`, `mistral-5-nano`, and `deepseek-4-1-flash`.

```sh
# Initialize hardware defaults without downloading a starter model
dubu init --no-pull

# Pull a pinned GGUF directly from Hugging Face
dubu pull unsloth/gemma-4-31B-it-GGUF --quant Q4_K_M
dubu pull ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF:NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf

# Check installed models and hardware status
dubu doctor
dubu models
```

See [Serve models](serving.md) to run these models locally, over USB4, or with Docker Compose.

## Hugging Face hosting

The default catalog (`dubu-stack/catalog`) is private until launch. Set `HF_TOKEN` with read access before pulling from it, or override a saved `HF_REPO` with `DUBU_HF_REPO=dubu-stack/catalog`. `dubu pull` also works with any public or private Hugging Face `owner/repo`:

```sh
# Pin an exact commit revision
dubu pull Qwen/Qwen3-0.6B-GGUF@23749fefcc72300e3a2ad315e1317431b06b590a:Qwen3-0.6B-Q8_0.gguf
```

### Build and resolve a private catalog

Run from the repository root with an output directory outside the checkout:

```sh
dubu ops catalog-build ../dubu-preview
dubu ops catalog-resolve deepseek-4-1-flash/480gb --registry ../dubu-preview/registry.json
```

Publish the generated files in one commit and pin `DUBU_HF_REVISION` to that commit. Add `--install <dir>` to download every selected shard and write `models/` plus `lock.json`. Language indexes include the four models in [generation.json](../catalog/generation.json). DeepSeek V4.1 Flash uses release 1214 for `400gb-4node` and `480gb` GGUF profiles; its `200gb-2node` native recipe is built locally as `.dubu` shards.

```sh
export DUBU_HF_REPO=dubu-stack/catalog
export DUBU_HF_REVISION=main
export HF_TOKEN=hf_... # for private or gated repos

dubu pull my-model --from-hub
```

## Environment variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `DUBU_HOME` | Base directory for `config.json`, `dubu.json`, and `models/` | `%LOCALAPPDATA%\dubu` (Windows) / `~/.local/share/dubu` (Unix) |
| `DUBU_MODEL_DIR` | Model downloads and `registry.json` | `<DUBU_HOME>/models` |
| `DUBU_CONFIG_PATH` | Hardware-tuned `StackConfig` JSON | `<DUBU_HOME>/config.json` |
| `DUBU_HF_REPO` / `HF_REPO` | Default Hugging Face catalog repository | `dubu-stack/catalog` |
| `DUBU_HF_REVISION` / `HF_REVISION` | Default Hugging Face branch or commit SHA | `main` |
| `DUBU_HF_ENDPOINT` | Custom Hugging Face Hub endpoint | `https://huggingface.co` |
| `DUBU_HF_TOKEN` / `HF_TOKEN` | Bearer token for private repos (stripped on CDN redirects) | unset |

Next: [Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md)
