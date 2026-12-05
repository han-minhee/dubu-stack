# Dubu LLM

<img src="docs/dubu-icon.svg" alt="Dubu" width="96" height="96">

Serve GGUF models on Unified Memory Architecture (UMA) devices with Pingap, a Rust appliance, and `llama.cpp-uma` on ROCm. As part of the `Dubu` stack, `dubu-llm` focuses on UMA devices, with primary development and validation on AMD Strix Halo and Gorgon Halo (`gfx1151`). The Python `dubu-llm` CLI builds, evaluates, and publishes models.

## Start a head

On a Linux UMA host, install the host launcher and run preflight.

```sh
cargo install --locked --path appliance --bin dubu-deploy
bin/host-setup.sh
```

Set `DUBU_IMAGE`, `HF_REPO`, and `HF_REVISION` from the release manifest. Prepare the cache and API key as shown in [Deployment](docs/deployment.md), then start the head.

```sh
DUBU_TLS=0 bin/dubu-compose.sh --profile head up -d
```

The loopback API serves OpenAI chat, responses, completions, models, and embeddings, plus Anthropic messages. Send `Authorization: Bearer <key>` with each request.

- [Deployment](docs/deployment.md) · [Development](docs/development.md) · [Release](docs/release.md)
- [Catalog](docs/catalog.md) · [Model recipes](catalog/README.md) · [Quantization search](docs/quant-search.md) · [Qualification](docs/qualification.md) · [Behavior](docs/behavior-pipeline.md)
