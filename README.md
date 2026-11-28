# Halo LLM

Halo LLM packages `llama.cpp` (ROCm) and a unified API gateway into a reproducible container appliance and GGUF toolchain for AMD Strix Halo and Gorgon Halo (`gfx1151`).

## What it provides

- **Serving APIs**: OpenAI-compatible (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/embeddings`, `/v1/models`) and Anthropic-compatible (`/v1/messages`) routes with bearer-token auth and optional TLS.
- **Model Catalog**: Pre-configured 1-, 2-, and 4-node tier manifests (`configs/{1,2,4}-node.json`) featuring Gemma 4 31B IT, Qwen3.8 27B, Inkling 2 Mini, and Qwen3 Embeddings (`0.6B` default; `4B` and `8B` opt-in).
- **Cluster Transport**: Single-node ROCm serving, 10 GbE TCP RPC, and userspace USB4 RDMA (`usb4-rdma`) across 2 and 4 hosts.
- **GGUF Toolchain (`halo-llm` CLI)**: Checkpoint staging, `llama.cpp` conversion, imatrix calibration, tier-budget quantization, and Hugging Face Hub publishing.

## Quickstart (single node)

Check host GPU groups and GTT allocation (`bin/host-setup.sh`), download `release-manifest.json` from [Releases](https://github.com/han-minhee/halo-llm/releases), and start the head container on loopback:

```sh
export HALO_IMAGE=$(jq -r '.images.runtime.ref' "$RELEASE_MANIFEST")
export HF_REPO=$(jq -r '.catalog.repo' "$RELEASE_MANIFEST")
export HF_REVISION=$(jq -r '.catalog.revision' "$RELEASE_MANIFEST")
export KFD_GID=$(stat -c %g /dev/kfd)
export RENDER_GID=$(stat -c %g /dev/dri/renderD128)
export HALO_SECRETS_DIR="$HOME/.config/halo-llm/secrets"
export HEAD_CACHE_DIR="$HOME/.local/share/halo-llm/head-cache"
export API_BIND_IP=127.0.0.1 HALO_TLS=0

sudo install -d -o 10001 -g 10001 -m 0700 "$HALO_SECRETS_DIR" "$HEAD_CACHE_DIR"
openssl rand -hex 32 | sudo tee "$HALO_SECRETS_DIR/api_key" >/dev/null
sudo chmod 0600 "$HALO_SECRETS_DIR/api_key" && sudo chown 10001:10001 "$HALO_SECRETS_DIR/api_key"

bin/halo-compose.sh -p halo-llm --profile head up -d
```

Send an authenticated request once weights finish loading:

```sh
api_key=$(sudo cat "$HALO_SECRETS_DIR/api_key")
printf 'header = "Authorization: Bearer %s"\n' "$api_key" |
  curl -fsS --config - http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"gemma-4-31b-1node","messages":[{"role":"user","content":"What does a thermometer measure?"}],"max_tokens":64}'
unset api_key
```

## Build or qualify a model

```sh
halo-llm model plan gemma-4-31b --tier 1
halo-llm release matrix
```

## Documentation

- [Deployment](docs/deployment.md) — Host setup, single-node options, and USB4/Ethernet cluster setup
- [Catalog](docs/catalog.md) — Manifest schema, embedding variants, and Hub publishing
- [Recipes & calibration](catalog/README.md) — Source checkpoints, imatrix calibration, and tier quantization
- [Qualification](docs/qualification.md) — Supported models, measured performance, and verification gates
- [Behavior research](docs/behavior-pipeline.md) — Local style interventions, full-parameter post-training, and calibration
- [Development](docs/development.md) & [Release](docs/release.md) — Building images, running tests, and cutting releases
