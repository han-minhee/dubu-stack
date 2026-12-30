# Setup

Rust AI engine for integrated GPUs. Follow the three steps below to get running, or jump to [source builds](#install), [headless setup](#first-launch), or the [Hugging Face catalog](#hugging-face-catalog).

1. **Install:** Run the platform installer to download and SHA-256-verify `dubu`.
2. **Launch:** Run `dubu` in a terminal to complete guided hardware setup and start `127.0.0.1:13828`.
3. **Pull & serve:** Run `dubu pull gemma-4-31b` and `dubu serve gemma-4-31b` (or `dubu models fit` to rank models for your machine).

## Install

The installers look for a v0.1.0 archive named for your platform and backend. They verify its SHA-256 against `SHA256SUMS.txt` before replacing the executable. If the release lacks that exact archive, build from a checkout instead. Only source builds require Rust and Git.

| Platform | Automatic selection | Other prebuilt options |
| --- | --- | --- |
| Linux x86-64 | HIP with detected ROCm tools and KFD, otherwise WGPU | CUDA, CPU, WGPU, HIP |
| Linux ARM64 | WGPU | CPU |
| macOS Apple silicon | Native Metal | CPU |
| Windows x86-64 | WGPU | CUDA, CPU |
| Windows ARM64 | WGPU | — |

Download and inspect the installer before running it. On Linux and macOS use Bash, curl, tar and sha256sum or shasum.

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

Choose a specific binary with `bash install.sh --backend cuda --version v0.1.0` or `.\install.ps1 -Backend cuda -Version v0.1.0`. Check build prerequisites with `--check-deps` or `-CheckDeps`. Pass `--install-deps` / `-InstallDeps` when building from source to install missing build tools (`--no-auto-deps` / `-NoAutoDeps` skips post-install runtime dependency setup). Use `--source` or `-Source` for Git and `--from-source .` or `-FromSource .` for a local checkout. The installer leaves first launch to you unless you pass initialization options.

Manual build by backend:

```sh
cargo build --locked --release -p dubu-cli --no-default-features --features hip          # Linux AMD
cargo build --locked --release -p dubu-cli --no-default-features --features metal-native # macOS M4
cargo build --locked --release -p dubu-cli --no-default-features --features cuda         # Linux / Windows NVIDIA
cargo build --locked --release -p dubu-cli                                               # Windows Arm64
```

## First launch

Each configuration has its own setup state. On first launch of bare `dubu` in a terminal, setup runs interactively before opening the dashboard. `--help`, `--version`, and all CLI subcommands work immediately with hardware defaults and never trigger setup. During setup, press Enter to accept each suggestion, `:s` to skip straight to the dashboard, or `:q` to cancel. Review imported settings, a model file or catalog download, backend, port and memory reserve. Setup binds to loopback and opens the dashboard.

Setup is per profile. The dashboard, chat, and doctor use `-c` and `-s` to resolve their server address. An explicit URL or `DUBU_URL` takes precedence. File keys apply only to the configured origin.

- Use `DUBU_API_KEY` or `DUBU_ADMIN_KEY` for an explicitly selected remote service.
- To add media workers, run `dubu config set media.extra_comfy_urls=http://127.0.0.1:8189,http://127.0.0.1:8190`.
- Review the resolved profile with `dubu config validate`.

On a headless host run `dubu init` or provision a reviewed [local configuration](../deploy/examples/local.toml) via `DUBU_CONFIG_PATH`. The top-level `setup_version = 1` records completed setup. A mounted configuration may be read-only.

### Recover from setup errors

If a download stops, retry the same model to resume its partial file. Check free space on the model cache volume, including space for SSD-offloaded weights. If the server ignores range requests the file restarts. Choose `auto` if a backend is unavailable. To change an occupied port, retry setup and choose another port. Review model-specific terms in [weight licenses](model-licenses.md).

## Quick commands

```sh
dubu                                            # interactive TUI (in a terminal)
dubu doctor                                     # live server, workspace, and hardware readiness
dubu doctor --fix deps                          # raise soft limits & install verified runtime deps
dubu doctor --fix npu                           # install SHA-256-verified minimal NPU runtimes
dubu init --setup-npu                           # headless setup with optional NPU runtime install
dubu models fit                                 # rank models by UMA/SSD fit and est. speed
dubu pull unsloth/gemma-4-31B-it-GGUF --quant Q4_K_M
dubu pull dubu-stack/gemma-4-31b-it-DUBU --quant 20gb
dubu models show gemma-4-31b                    # placement and memory breakdown
dubu serve                                     # Router Mode on 127.0.0.1:13828 (/v1, /admin/v1, /healthz)
dubu chat                                       # streaming chat against a running server
dubu run "Hello!"                               # one-shot generation with your default model
dubu config completions powershell              # bash, zsh, fish, or powershell
```

### Manual download

Download [Qwen3-0.6B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf) and verify SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`, then run:

```sh
cargo build --locked --release -p dubu-cli
./target/release/dubu init --pull
./target/release/dubu run -m /path/to/Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 8
```

On PowerShell, run `.\target\release\dubu.exe`. `dubu serve` binds `127.0.0.1:13828` by default (`/v1`, `/admin/v1`, `/healthz`, `/readyz`, `/metrics`).

Pass global `--json` before or after any command for machine-readable output (errors use `{"error": {"message", "code"}}` on stderr), `-c/--config <path>` for `dubu.toml`, and repeatable `-s/--set section.key=value` overrides.

`dubu` displays the models from the selected catalog (`DUBU_HUB__REPO`, `dubu.toml`, or `--catalog-dir`, with a built-in fallback outside a checkout) and refreshes the remote catalog in the background.

## Hugging Face catalog

For a two-node deployment, the [DeepSeek V4.1 Flash profile](https://huggingface.co/dubu-stack/DeepSeek-V4.1-Flash-1214-DUBU) requires **both ranks and the separate FP8 Engram table**. The three files total 409.88 GB. Use the same revision for all three. This profile requires two workers with tensor parallelism and SSD offload. It is excluded from single-machine recommendations.

Run `dubu models` to see installed models (`dubu models list --all` includes catalog models, and `dubu models list --media` lists locked media models). Download a model with `dubu pull <model-id>`.

The setup wizard, dashboard, catalog listing and model recommendations refresh the configured Hub registry automatically. The default is `dubu-stack/catalog` at `main`. Dubu checks the registry checksum and falls back to a matching cache or local catalog when the Hub is unavailable. Use `--catalog-dir` for an explicit local catalog. Listing models downloads metadata only.

Complete setup with `dubu` first. Stop the dashboard server before launching another server on its port. Pulling an alias registers it in the local model cache under `DUBU_HOME`. Use that same alias to serve it.

```sh
dubu pull gemma-4-31b
dubu serve gemma-4-31b
```

Use `dubu pull gemma-4-31b --from-hub` to require the configured remote registry. Missing aliases or registry errors stop the pull. To choose an exact tier from a model repository instead, follow the [model cards](../catalog/cards/). Lookup-table SSD streaming defaults to `ssd.offload=auto` (offloads large tables only when they exceed fast memory headroom; use `always` for lowest RAM or `off` to keep tables resident in RAM/GPU).

For private or gated files, supply a read-only token file through `HF_TOKEN_FILE`. An explicit token takes precedence over `HF_TOKEN`, which takes precedence over the file. Avoid putting credentials on the command line. Compose mounts `DUBU_SECRETS_DIR` read-only at `/run/secrets`. Set `HF_TOKEN_FILE_IN_CONTAINER` to the mounted file path. Compose accepts `HF_REPO` and `HF_REVISION` as fallbacks for the names below.

### Inspect metadata offline

```sh
dubu models build ../dubu-preview
dubu models resolve gemma-4-31b/20gb --registry ../dubu-preview/registry.json
dubu models verify
```

The [single-file native index](../catalog/native-weights.json) tracks single-file native `.dubu` weights, and the public catalog covers all six published `dubu-stack/*-DUBU` repositories (including single-node and 2-node TP2 profiles for NemoChonk Flash and DeepSeek V4.1 Flash). The full local registry also includes GGUF sources and build recipes. Resolution without `--install` only inspects metadata.

## Environment

| Variable | Purpose | Default |
| --- | --- | --- |
| `DUBU_HOME` | Config and model cache directory | `%LOCALAPPDATA%\dubu` / `~/.local/share/dubu` |
| `DUBU_HUB__REPO` | Default Hugging Face catalog repo | `dubu-stack/catalog` |
| `DUBU_HUB__REVISION` | Catalog branch or commit SHA | `main` |
| `DUBU_RUNTIME__AUTO_DEPS` | Auto-raise soft limits & install verified runtimes (`DUBU_OFFLINE=1` disables) | `true` |
| `DUBU_NPU_RUNTIME_DIR` | Override managed NPU runtime lookup directory | unset |
| `DUBU_NPU_MIRROR_URL` | Optional mirror base URL for `dubu doctor --fix npu` | unset |
| `HF_TOKEN_FILE` | Path to a read-only Hub token | unset |
| `HF_TOKEN` | Bearer token for private repos | unset |

Next: [Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md)
