# Unsown LLM

Serve GGUF models on AMD Strix Halo and Gorgon Halo with Pingap, a Rust appliance, and `llama.cpp-unsown` on ROCm. The Python `unsown-llm` CLI builds, evaluates, and publishes models.

## Start a head

On a Linux Unsown host, install the host launcher and run preflight.

```sh
cargo install --locked --path appliance --bin unsown-deploy
bin/host-setup.sh
```

Set `UNSOWN_IMAGE`, `HF_REPO`, and `HF_REVISION` from the release manifest. Prepare the cache and API key as shown in [Deployment](docs/deployment.md), then start the head.

```sh
UNSOWN_TLS=0 bin/unsown-compose.sh --profile head up -d
```

The loopback API serves OpenAI chat, responses, completions, models, and embeddings, plus Anthropic messages. Send `Authorization: Bearer <key>` with each request.

- [Deployment](docs/deployment.md) · [Development](docs/development.md) · [Release](docs/release.md)
- [Catalog](docs/catalog.md) · [Model recipes](catalog/README.md) · [Quantization search](docs/quant-search.md) · [Qualification](docs/qualification.md) · [Behavior](docs/behavior-pipeline.md)
