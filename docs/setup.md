# Easy Setup & Hugging Face Models

Dubu includes a unified setup and model management flow for local workstations and Linux Docker appliances:

- `dubu init` (alias `dubu setup`) detects your hardware, writes `config.json` and `dubu.json`, recommends a model for your RAM budget, and optionally pulls the starter model (`qwen3-0.6b`). With `--mode appliance`, it scaffolds `secrets/`, `.env`, `model.json`, and cache directories.
- `dubu pull` downloads and SHA-256-verifies GGUF weights from the Dubu catalog (`han-minhee/dubu-catalog` by default) or directly from any public or private Hugging Face repository (`owner/repo`).
- `dubu models` lists installed models, inspects catalog aliases, resolves local paths, or removes cached weights.
- `dubu up` (alias `dubu start`) launches the OpenAI-compatible HTTP server (`http://127.0.0.1:8080/v1`) for your default or named model.

## One-line bootstrap

Requires Rust (`rustup`) and Git. From a shell:

**Linux / macOS:**

```sh
curl -fsSL https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.sh | bash
```

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.ps1 | iex
```

Both scripts build `dubu` with `--locked --release` using the best backend for your hardware (`metal-native` on Apple Silicon, `hip` on Linux ROCm/KFD hosts, `wgpu` elsewhere), install it to your local bin directory, and run `dubu init --pull`. Pass `--from-source .` (`-FromSource .` on Windows) to install from an existing local checkout.

## Local workflow

```sh
# 1. Detect GPU/UMA RAM, write defaults, and download the verified 0.6B starter model
dubu init --pull

# 2. Start the OpenAI-compatible API server
dubu up

# 3. Inspect or pull additional models
dubu models catalog
dubu pull gemma-4-e4b-it
dubu pull unsloth/gemma-4-E4B-it-GGUF --quant IQ4_NL
```

You can also pass an installed model ID directly to `dubu run` or `dubu serve`:

```sh
dubu run -m qwen3-0.6b -p "The capital of France is" -n 16
```

## Appliance workflow (Linux Docker Compose)

To scaffold a locked-down Linux appliance workspace (`secrets/api_key`, `secrets/model.json`, `.env`, and `head-cache/`):

```sh
dubu init --mode appliance --dir ./dubu-appliance
```

Pass `--with-media` to include ComfyUI directories and `DUBU_COMFY_URL=http://comfy:8188`, or `--no-tls` for initial loopback testing when `openssl` is not installed. See [Deploy the Linux appliance](deployment.md) for the `dubu-deploy` launch commands.

## Hosting your own models on Hugging Face

Dubu defaults to `han-minhee/dubu-catalog` on `https://huggingface.co` (matching [compose.yaml](../deploy/compose/compose.yaml)) and works immediately with any direct `owner/repo` GGUF repository:

```sh
# Pull a specific GGUF file
dubu pull Qwen/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q8_0.gguf

# Auto-pick a quantization from a repository tree
dubu pull unsloth/gemma-4-31B-it-GGUF --quant Q4_K_M

# Pin a specific commit revision
dubu pull Qwen/Qwen3-0.6B-GGUF@23749fefcc72300e3a2ad315e1317431b06b590a:Qwen3-0.6B-Q8_0.gguf
```

When you publish your own Dubu model catalog repository on Hugging Face (for example `han-minhee/dubu-catalog`), structure it with:

- `catalog.json` or `configs/1-node.json` (plus `2-node.json`, `4-node.json` for appliance clusters) following the schema in [catalog/profiles](../catalog/profiles/).
- `weights/<model-id>/<file>.gguf` (or explicit `repo` + 40-char `revision` SHA pins per file).

Then point any workstation or appliance at it with zero code changes:

```sh
export DUBU_HF_REPO=han-minhee/dubu-catalog
export DUBU_HF_REVISION=main
# For private/gated Hugging Face repositories:
export HF_TOKEN=hf_...

dubu pull my-model --from-hub
```

## Environment variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `DUBU_HOME` | Base directory for `config.json`, `dubu.json`, and `models/` | `%LOCALAPPDATA%\dubu` (Windows) / `~/.local/share/dubu` (Unix) |
| `DUBU_MODEL_DIR` | Override model download and `registry.json` directory | `<DUBU_HOME>/models` |
| `DUBU_CONFIG_PATH` | Override hardware-tuned `StackConfig` JSON path | `<DUBU_HOME>/config.json` |
| `DUBU_HF_REPO` / `HF_REPO` | Default Hugging Face catalog repository | `han-minhee/dubu-catalog` |
| `DUBU_HF_REVISION` / `HF_REVISION` | Default Hugging Face branch or commit SHA | `main` |
| `DUBU_HF_ENDPOINT` | Custom Hugging Face Hub endpoint URL | `https://huggingface.co` |
| `DUBU_HF_TOKEN` / `HF_TOKEN` | Bearer token for private or gated repositories (stripped on CDN redirects) | unset |
