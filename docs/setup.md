# Setup and Hugging Face models

- `dubu init` (alias `dubu setup`) probes your GPU, NPU, and RAM, writes `config.json` and `dubu.json`, and can pull `qwen3-0.6b`. Add `--mode appliance` for a Docker Compose workspace.
- `dubu pull` downloads and SHA-256-verifies GGUF files from `han-minhee/dubu-catalog` or any Hugging Face `owner/repo`.
- `dubu models` lists installed models, catalog entries, and paths, or deletes cached weights.
- `dubu up` (alias `dubu start`) starts the OpenAI-compatible HTTP server at `http://127.0.0.1:8080/v1`.

## Install script

Requires Rust (`rustup`) and Git.

**Linux / macOS:**

```sh
curl -fsSL https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.sh | bash
```

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.ps1 | iex
```

The scripts build `dubu` with `--locked --release` (`metal-native` on Apple Silicon, `hip` on Linux ROCm/KFD, `wgpu` elsewhere) and run `dubu init --pull`. Pass `--from-source .` (`-FromSource .` on Windows) to build from a local checkout.

## Local commands

```sh
# 1. Write hardware defaults and pull qwen3-0.6b
dubu init --pull

# 2. Start the HTTP server
dubu up

# 3. Inspect catalog aliases or pull another model
dubu models catalog
dubu pull gemma-4-e4b-it
dubu pull unsloth/gemma-4-E4B-it-GGUF --quant IQ4_NL
```

You can pass any installed model ID to `dubu run` or `dubu serve`:

```sh
dubu run -m qwen3-0.6b -p "The capital of France is" -n 16
```

## Linux appliance

Create a Docker Compose directory (`secrets/api_key`, `secrets/model.json`, `.env`, and `head-cache/`):

```sh
dubu init --mode appliance --dir ./dubu-appliance
```

Add `--with-media` for ComfyUI directories (`DUBU_COMFY_URL=http://comfy:8188`), or `--no-tls` for loopback testing without `openssl`. See [Deploy the Linux appliance](deployment.md) for `dubu-deploy` commands.

## Hugging Face hosting

Dubu defaults to `han-minhee/dubu-catalog` on `https://huggingface.co` (matching [compose.yaml](../deploy/compose/compose.yaml)) and pulls any Hugging Face `owner/repo` directly:

```sh
# Pull one file
dubu pull Qwen/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q8_0.gguf

# Auto-pick a quantization from the repo tree
dubu pull unsloth/gemma-4-31B-it-GGUF --quant Q4_K_M

# Pin a commit revision
dubu pull Qwen/Qwen3-0.6B-GGUF@23749fefcc72300e3a2ad315e1317431b06b590a:Qwen3-0.6B-Q8_0.gguf
```

To host your own catalog on Hugging Face, upload:

- `catalog.json` or `configs/1-node.json` (`2-node.json`, `4-node.json` for appliance clusters) matching [catalog/profiles](../catalog/profiles/).
- `weights/<model-id>/<file>.gguf` (or explicit `repo` and 40-char `revision` pins per file).

Point Dubu at that repository via environment variables:

```sh
export DUBU_HF_REPO=han-minhee/dubu-catalog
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
| `DUBU_HF_REPO` / `HF_REPO` | Default Hugging Face catalog repository | `han-minhee/dubu-catalog` |
| `DUBU_HF_REVISION` / `HF_REVISION` | Default Hugging Face branch or commit SHA | `main` |
| `DUBU_HF_ENDPOINT` | Custom Hugging Face Hub endpoint | `https://huggingface.co` |
| `DUBU_HF_TOKEN` / `HF_TOKEN` | Bearer token for private repos (stripped on CDN redirects) | unset |
