# Setup

1. **Install:** Download and SHA-256-verify `dubu` with the platform installer.
2. **Launch:** Run `dubu` to complete guided setup and start `127.0.0.1:13828`.
3. **Pull & serve:** Run `dubu pull gemma-4-31b` and `dubu serve gemma-4-31b` (or `dubu models fit` to rank models for your host).

Jump to [source builds](#install), [headless setup](#first-launch), or the [Hugging Face catalog](#hugging-face-catalog).

## Install

Installers fetch the `v0.1.0` archive for your platform and verify it against `SHA256SUMS.txt`. Build from source only if no prebuilt archive matches your host.

| Platform | Default binary | Other options |
| --- | --- | --- |
| Linux x86-64 | HIP (if ROCm/KFD found), else WGPU | CUDA, CPU, WGPU, HIP |
| Linux ARM64 | WGPU | CPU |
| macOS Apple silicon | Native Metal | CPU |
| Windows x86-64 | WGPU | CUDA, CPU |
| Windows ARM64 | WGPU | — |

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

Key flags: `--backend cuda --version v0.1.0` (`-Backend` / `-Version`), `--check-deps` (`-CheckDeps`), `--install-deps` (`-InstallDeps`), `--no-auto-deps` (`-NoAutoDeps`), `--source` (`-Source`), and `--from-source .` (`-FromSource .`).

Source build by backend:

```sh
cargo build --locked --release -p dubu-cli --no-default-features --features hip          # Linux AMD
cargo build --locked --release -p dubu-cli --no-default-features --features metal-native # macOS M4
cargo build --locked --release -p dubu-cli --no-default-features --features cuda         # Linux / Windows NVIDIA
cargo build --locked --release -p dubu-cli                                               # Windows Arm64
```

## First launch

First interactive launch of bare `dubu` opens guided setup (`Enter` accepts, `:s` skips, `:q` cancels) and binds to loopback. `--help`, `--version`, and subcommands run immediately without setup.

- Setup state is per profile (`setup_version = 1`). CLI commands resolve the server via `-c`, `-s`, explicit URL, or `DUBU_URL`.
- Pass `DUBU_API_KEY` or `DUBU_ADMIN_KEY` for remote services.
- Add media workers with `dubu config set media.extra_comfy_urls=http://127.0.0.1:8189,http://127.0.0.1:8190`.
- Validate config with `dubu config validate`.
- On headless hosts, run `dubu init` or point `DUBU_CONFIG_PATH` at [local.toml](../deploy/examples/local.toml).

If a download fails, re-run the same command to resume (servers without range support restart). Check free disk space, pick `auto` if a backend fails, and review [weight licenses](model-licenses.md).

## Quick commands

```sh
dubu                                            # zero-config auto-detect & 5-tab Ops TUI (Ctrl+K palette)
dubu chat [model]                               # streamlined interactive streaming chat REPL
dubu run "Hello!"                               # one-shot prompt (pass -i for REPL)
dubu serve [model]                              # headless OpenAI-compatible server on 127.0.0.1:13828
dubu models                                     # matrix view: std/uncensored/media, tiers, fit, status
dubu models --uncensored --fit                  # filter uncensored models fitting on this host
dubu models --media                             # list locked image/video/tts/stt media models
dubu models --installed                         # show only locally installed or loaded models
dubu models fit                                 # rank models by UMA/SSD fit
dubu models pull unsloth/gemma-4-31B-it-GGUF --quant Q4_K_M
dubu pull dubu-stack/gemma-4-31b-it-DUBU --quant 20gb
dubu models show gemma-4-31b                    # placement and memory breakdown
dubu quantize model.gguf --size 20gb            # quantize/shard into .dubu (supports --recipe dynamic-hq)
dubu bench hardware                             # synthetic UMA/NPU/quant-lab microbenchmarks
dubu bench media                                # native diffusion DiT benchmark runner
dubu bench cluster                              # distributed USB4/RDMA transport benchmark
dubu bench matrix --suites hardware,media       # unified multi-suite benchmark runner
dubu cluster status                             # inspect cluster role, USB4 links, and live gateway
dubu server status                              # inspect/control live server (load/unload/sleep/wake)
dubu doctor                                     # hardware, runtime, and server check
dubu doctor --fix                               # apply safe automatic host/runtime dependency fixes
dubu doctor --fix deps                          # raise limits & install verified runtimes
dubu doctor --fix npu                           # install verified NPU runtimes
dubu doctor --fix dxc                           # install pinned Windows DXC (dxcompiler.dll + dxil.dll)
dubu doctor --fix rdma                          # install pinned Windows USB4 RDMA (NDv2) runtime
dubu deps status                                # inspect host/GPU/NPU/RDMA/media readiness & artifacts
dubu deps list [--all]                          # list pinned/manifest runtime artifacts
dubu deps install [all|npu|dxc|rdma]            # download, SHA-256-verify, and install runtimes (--dry-run/--force/--mirror/--manifest)
dubu deps verify                                # verify installed marker files and SHA-256 records
dubu deps clean [--dry-run]                     # remove leftover temporary download files
dubu init --setup-npu                           # headless setup with NPU runtimes
dubu completions bash                           # bash, zsh, fish, powershell (also: dubu config completions)
```

Global flags: `--json` (machine-readable output; errors go to stderr as JSON with actionable `hint` when known), `-c/--config <path>`, `--backend <name>`, `--url <url>`, `--catalog-dir <dir>`, `-q/--quiet`, `-v/--verbose`, and repeatable `-s/--set section.key=value`.

Interactive TUI tabs (`dubu` in a TTY):
- `1 Overview`: live GPU/NPU/CPU/RAM/thermal/W/USB4 telemetry gauges, trend sparkline, spotlight model, server status
- `2 Models`: filterable matrix (`All`, `Installed`, `Fits`, `Uncensored`, `Standard`, `Media`) with one-key pull (`p`/`P`), load/chat (`Enter`/`l`), unload (`u`), bench (`b`), quantize command hint (`Q`), delete (`d`)
- `3 Chat`: streaming REPL with reasoning toggle (`t`), hide/show (`h`), model switcher (`m`), live tok/s & KV meter
- `4 Cluster`: role/rank/TP/PP topology, USB4/Thunderbolt link table, live gateway slots
- `5 Logs`: filterable timestamped ring buffer (`f` filter, `x` clear, `j/k` scroll)
- Overlays: `Ctrl+K` fuzzy command palette, `S` Quick Settings modal, `?` keyboard shortcut help

Manual test download: fetch [Qwen3-0.6B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf) (SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`), then:

```sh
dubu init --pull
dubu run -m /path/to/Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 8
```

## Hugging Face catalog

The default registry is `dubu-stack/catalog` (`main`), checked by checksum with offline cache fallback. Listing commands fetch metadata only (`--catalog-dir` selects a local catalog).

```sh
dubu models                                     # installed models (--all for catalog, --media for media)
dubu pull gemma-4-31b                           # add --from-hub to require remote registry
dubu serve gemma-4-31b
```

- **Two-node DeepSeek V4.1 Flash:** [DeepSeek-V4.1-Flash-1214-DUBU](https://huggingface.co/dubu-stack/DeepSeek-V4.1-Flash-1214-DUBU) requires **both rank shards and the FP8 Engram table** from the same revision (`409.88 GB` total) with TP2 and SSD offload.
- **Exact tiers & offload:** See [model cards](../catalog/cards/). Lookup tables use `ssd.offload=auto` (`always` for lowest RAM, `off` for full RAM residency).
- **Private/gated repos:** Provide a read-only token via `HF_TOKEN_FILE` (`HF_TOKEN` overrides the file; avoid putting tokens on CLI lines). Compose mounts `DUBU_SECRETS_DIR` at `/run/secrets` (`HF_TOKEN_FILE_IN_CONTAINER`; also accepts `HF_REPO`/`HF_REVISION`).
- **Offline inspection:**

```sh
dubu models build ../dubu-preview
dubu models resolve gemma-4-31b/20gb --registry ../dubu-preview/registry.json
dubu models verify
```

The [single-file index](../catalog/native-weights.json) tracks single-file `.dubu` weights; the public catalog covers all six `dubu-stack/*-DUBU` repos.

## Environment

| Variable | Purpose | Default |
| --- | --- | --- |
| `DUBU_HOME` | Config and model cache directory | `%LOCALAPPDATA%\dubu` / `~/.local/share/dubu` |
| `DUBU_HUB__REPO` | Hugging Face catalog repo | `dubu-stack/catalog` |
| `DUBU_HUB__REVISION` | Catalog branch or commit SHA | `main` |
| `DUBU_RUNTIME__AUTO_DEPS` | Auto-install verified runtimes (`DUBU_OFFLINE=1` disables) | `true` |
| `DUBU_NPU_RUNTIME_DIR` | Override NPU runtime directory | unset |
| `DUBU_NPU_MIRROR_URL` | Legacy mirror URL for `dubu doctor --fix npu` | unset |
| `DUBU_DEPS_MIRROR_URL` | Mirror base URL for `dubu deps install` (falls back to `DUBU_NPU_MIRROR_URL`) | unset |
| `DUBU_DEPS_MANIFEST` | Path to JSON manifest extending/overriding pinned runtime artifacts | unset |
| `HF_TOKEN_FILE` | Path to read-only Hub token file | unset |
| `HF_TOKEN` | Bearer token for private repos | unset |

Next: [Serve models](serving.md) · [Tested systems](systems.md) · [Multi-node USB4](usb4.md)
