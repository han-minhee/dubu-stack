# Halo LLM

Halo LLM builds GGUF model files and serves them on Linux amd64 systems with
AMD Strix Halo or Gorgon Halo (`gfx1151`). One ROCm image runs a standalone
server or the head and workers of a cluster. The tools image builds and
qualifies models separately.

## Release status

The optimized profiles and full hardware matrix are in qualification. Check
[qualification status](docs/qualification.md) before deploying a candidate.
Stable release manifest files will appear on the
[GitHub Releases page](https://github.com/han-minhee/halo-llm/releases).

## Deploy a stable release

Start with [host preflight](docs/deployment.md#host-preflight) to check the
Linux driver, firmware, GPU device groups, and available GTT. Choose a tested
model and topology from the release's `qualification.json`. The quickstart
uses a single host and HTTP on loopback.

Clone the checkout at the release tag. Download `release-manifest.json`
from that release and set `RELEASE_MANIFEST` to the downloaded file.

~~~sh
export HALO_IMAGE=$(jq -r '.images.runtime.ref' "$RELEASE_MANIFEST")
export HF_REPO=$(jq -r '.catalog.repo' "$RELEASE_MANIFEST")
export HF_REVISION=$(jq -r '.catalog.revision' "$RELEASE_MANIFEST")
export KFD_GID=$(stat -c %g /dev/kfd)
export RENDER_GID=$(stat -c %g /dev/dri/renderD128)
export HALO_SECRETS_DIR="$HOME/.config/halo-llm/secrets"
export HEAD_CACHE_DIR="$HOME/.local/share/halo-llm/head-cache"
export API_BIND_IP=127.0.0.1 HALO_TLS=0

sudo install -d -o 10001 -g 10001 -m 0700 "$HALO_SECRETS_DIR" "$HEAD_CACHE_DIR"
sudo install -o 10001 -g 10001 -m 0600 /dev/null "$HALO_SECRETS_DIR/api_key"
openssl rand -hex 32 | sudo tee "$HALO_SECRETS_DIR/api_key" >/dev/null
bin/halo-compose.sh -p halo-llm --profile head up -d
bin/halo-compose.sh -p halo-llm logs --tail 100 head
~~~

Wait for the head to finish verifying and loading its weights. List admitted
models, then send an authenticated request to the default generation profile.

~~~sh
api_key=$(sudo cat "$HALO_SECRETS_DIR/api_key")
printf 'header = "Authorization: Bearer %s"\n' "$api_key" |
  curl -fsS --config - http://127.0.0.1:8000/v1/models
printf 'header = "Authorization: Bearer %s"\n' "$api_key" |
  curl -fsS --config - http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"gemma-4-31b-1node","messages":[{"role":"user","content":"What does a thermometer measure?"}],"max_tokens":64}'
unset api_key
~~~

Use TLS for a LAN deployment and follow the [cluster setup](docs/deployment.md#cluster)
for private workers. OpenAI clients use the `/v1` base URL. Anthropic
clients use the server root. The API supports chat completions, responses,
completions, messages, and Qwen3 embeddings. The 0.6B embedding defaults on,
and the 4B and 8B variants are opt-in. [API and catalog details](docs/catalog.md)

## Build or qualify a model

Install the release wheel or use `python -m halo_llm` from the source
checkout. Start with a disk and configuration estimate.

~~~sh
halo-llm model plan gemma-4-31b --tier 1
halo-llm release matrix
~~~

The [release runbook](docs/release.md) covers checkpoint staging, native
quantization, Hugging Face staging, and exact-digest GHCR promotion.
See [development](docs/development.md) for existing operator entry points
and [benchmarks](benchmarks/README.md) for prior measurements.
