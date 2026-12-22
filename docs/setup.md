# Setup

Rust AI engine for integrated GPUs.

## Install

Requires Rust (`rustup`) and Git.

```sh
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.sh | bash
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/han-minhee/dubu-stack/main/scripts/install.ps1 | iex
```

Pass `--check-deps` (`-CheckDeps` on Windows) to inspect deps only, or `--from-source .` (`-FromSource .`) for a local checkout.

Manual build by backend:

```sh
cargo build --locked --release -p dubu-cli --no-default-features --features hip          # Linux AMD
cargo build --locked --release -p dubu-cli --no-default-features --features metal-native # macOS M4
cargo build --locked --release -p dubu-cli                                               # Windows Arm64
```

## Quick commands

```sh
dubu                                            # interactive TUI (in a terminal)
dubu status                                     # live server, active models, and hardware fit
dubu init
dubu models recommend                           # rank models by UMA/SSD fit and est. speed
dubu pull unsloth/gemma-4-31B-it-GGUF --quant Q4_K_M
dubu pull dubu-stack/gemma-4-31b-it-DUBU --quant 20gb
dubu models show gemma-4-31b                    # placement and memory breakdown
dubu doctor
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

`dubu` / `dubu tui` displays the models from the selected catalog (`DUBU_HUB__REPO`, `dubu.toml`, `--hf-repo`, or `--catalog-dir`, with a built-in fallback outside a checkout) and refreshes the remote catalog in the background.

## Private catalog

`dubu-stack/catalog` is private until launch. Set `HF_TOKEN` with read access, or override via `DUBU_HUB__REPO=dubu-stack/catalog`.

### Build and resolve a private catalog

```sh
dubu catalog build ../dubu-preview
dubu catalog resolve deepseek-4-1-flash/480gb --registry ../dubu-preview/registry.json --install <dir>
dubu catalog verify
```

Language catalog entries live under [catalog/models/](../catalog/models/) with thin size-tier profiles under [catalog/profiles/](../catalog/profiles/). DeepSeek V4.1 Flash uses release 1214 for `400gb-4node` and `480gb` GGUF profiles; its `200gb-2node` native recipe is built locally as `.dubu` shards. Mistral 5 Flash uses split MXFP4 GGUFs for `400gb-4node` and `480gb` profiles; its `200gb-2node` and `180gb` native recipes are planned `.dubu` budget builds.

```sh
export DUBU_HUB__REPO=dubu-stack/catalog
export DUBU_HUB__REVISION=main
export HF_TOKEN=hf_...
dubu pull my-model --from-hub
```

## Environment

| Variable | Purpose | Default |
| --- | --- | --- |
| `DUBU_HOME` | Config and model cache directory | `%LOCALAPPDATA%\dubu` / `~/.local/share/dubu` |
| `DUBU_HUB__REPO` | Default Hugging Face catalog repo | `dubu-stack/catalog` |
| `DUBU_HUB__REVISION` | Catalog branch or commit SHA | `main` |
| `HF_TOKEN` | Bearer token for private repos | unset |

Next: [Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md)
