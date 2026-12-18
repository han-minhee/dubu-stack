# Setup

DUBU (Distributed Unified Backend for UMA) is a Rust AI engine optimized for integrated GPUs. Dubu (두부) means tofu in Korean.

- `dubu init` (alias `dubu setup`) detects GPU, NPU, and RAM defaults, writes `config.json` and `dubu.json`, and pulls `qwen3-0.6b` unless `--no-pull` is passed. Add `--mode appliance` for Docker Compose.
- `dubu pull` downloads GGUF files from `dubu-stack/catalog` or any Hugging Face `owner/repo` and verifies SHA-256 checksums.
- `dubu models` lists installed models, catalog aliases, and file paths, or deletes cached weights.
- `dubu doctor` (alias `dubu check-deps`) checks GPU, `dubu-npu` drivers and runtimes, USB4 interfaces, and workspace config files.
- `dubu up` (alias `dubu start`) starts the OpenAI-compatible HTTP server at `http://127.0.0.1:8080/v1`.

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

The installer checks build tools (`cargo`, `git`, C linker), GPU drivers, and `dubu-npu` runtimes up front (pass `--check-deps` on Unix or `-CheckDeps` on Windows to inspect without installing). It then builds `dubu` with `--locked --release` (`metal-native` on Apple Silicon, `hip` on Linux ROCm/KFD, `wgpu` elsewhere) and runs `dubu init --pull`. Pass `--from-source .` (`-FromSource .` on Windows) to build from a local checkout.

## Local commands

```sh
# Write hardware defaults and pull qwen3-0.6b
dubu init --pull

# Start the HTTP server
dubu up

# List catalog aliases or pull another model
dubu models catalog
dubu pull gemma-4-e4b-it
dubu pull unsloth/gemma-4-E4B-it-GGUF --quant IQ4_NL
```

Pass any installed model ID to `dubu run` or `dubu serve`:

```sh
dubu run -m qwen3-0.6b -p "The capital of France is" -n 16
```

## Linux appliance

Write a Docker Compose directory (`secrets/api_key`, `secrets/model.json`, `.env`, and `head-cache/`):

```sh
dubu init --mode appliance --dir ./dubu-appliance
```

Add `--with-media` for ComfyUI directories (`DUBU_COMFY_URL=http://comfy:8188`), or `--no-tls` for loopback testing without `openssl`. See [Linux appliance](deployment.md) for `dubu-deploy` commands.

## Hugging Face hosting

Built-in starter aliases (such as `qwen3-0.6b`) download directly from pinned public Hugging Face repositories. The default catalog (`dubu-stack/catalog`) is private until launch—set `HF_TOKEN` with read access before pulling from it, or override a saved `HF_REPO` with `DUBU_HF_REPO=dubu-stack/catalog`.

When `--from-hub` or custom catalog lookups are used, Dubu reads `DUBU_HF_REPO` (default `dubu-stack/catalog` on `https://huggingface.co`, matching [compose.yaml](../deploy/compose/compose.yaml)), and `dubu pull` also pulls from any public or private Hugging Face `owner/repo`:

```sh
# Pull one file
dubu pull Qwen/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q8_0.gguf

# Auto-pick a quantization from the repo tree
dubu pull unsloth/gemma-4-31B-it-GGUF --quant Q4_K_M

# Pin a commit revision
dubu pull Qwen/Qwen3-0.6B-GGUF@23749fefcc72300e3a2ad315e1317431b06b590a:Qwen3-0.6B-Q8_0.gguf
```

### Build and resolve a private catalog

Run from the workspace root. Choose a new output directory outside the checkout.

```sh
dubu ops catalog-build ../dubu-preview
dubu ops catalog-resolve krea-2-turbo-bf16/krea2 --adapter retro-anime --registry ../dubu-preview/registry.json
dubu ops catalog-resolve deepseek-4-1-flash/480gb
```

Publish the five generated files in one commit to the private model repository. Pin `DUBU_HF_REVISION` to that commit for reproducibility. The default resolver fetches `catalog.json` and checks the digest of `registry.json`. Use `--registry` with both files side by side for offline resolution. Both indexes use [generation.json](../catalog/generation.json) for language models. The legacy index selects the smallest pinned GGUF for each. The built-in Qwen3 starter remains available to setup and explicit pulls outside the catalog. Embedding and media models are independent. The 20gb profile has only an embedding download. Media clients can use `media-lock.json` and the graphs keyed by filename stem in `workflows.json`.

Browse `registry.json` by task, model or profile. Each pipeline ID selects a complete set of named slots. Recipes without pinned files are build instructions only. A pin identifies bytes and does not certify performance, redistribution rights or workflow execution. Select at most one listed LoRA with `--adapter`.

Resolution prints a lock without pulling weights. Add `--install <private-cache-dir>` to download every selected file, including all shards. Use a separate directory per account on a filesystem supporting hard links. Treat installed files as immutable. The command prints the installation directory containing `models/` and `lock.json`. It does not launch services or install custom nodes.

#### Extend the catalog

- Edit [profiles](../catalog/profiles/) and [recipes](../catalog/recipes/) in Git. Register each media graph in [pipelines.json](../catalog/media/pipelines.json) as an array containing its lockfile model ID followed by supported tasks. The graph may wrap nodes in `prompt` or contain the node map directly.
- For an additional native configuration, add `catalog/configurations/<name>.json` with a profile model entry plus `release`, `profile` and `variant`. Its ID is `<model-id>/<name>`. Give each file a unique `slot`, a `role` such as `weights` or `engram`, a local `path`, optional upstream `source_path`, `repo`, 40-digit `revision`, `bytes` and `sha256`. List each compatible combination explicitly. Identical content shares one blob.
- Keep distinct upstream releases separate. DeepSeek V4.1 Flash uses release 1214 for both GGUF profiles (`400gb-4node` and `480gb`). Its `200gb-2node` native recipe does not provide downloadable shards.

For a legacy-only catalog, upload:

- `catalog.json` or `configs/1-node.json` (`2-node.json`, `4-node.json` for clusters) matching [catalog/profiles](../catalog/profiles/).
- `weights/<model-id>/<file>.gguf` (or explicit `repo` and 40-char `revision` pins per file).

Point Dubu at that repository via environment variables:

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
