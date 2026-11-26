# halo-llm

A Linux ROCm LLM appliance for AMD Strix Halo and Gorgon Halo (`gfx1151`).
One OCI image provides a single-host server or the head and workers of a cluster.
The head serves the OpenAI and Anthropic inference APIs on port 8000.

The Gemma 4 31B and Qwen3 Embedding profiles are candidates. See the
[verification record](docs/qualification.md) for release status.
The head can admit several generation profiles under one endpoint and change
the resident model on demand. Availability depends on the pinned catalog
and the profiles selected at startup.

| Method | Route |
| --- | --- |
| GET | `/v1/models` |
| POST | `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/messages`, `/v1/embeddings` |

Qwen3 Embedding 0.6B is enabled by default. Enable 4B or 8B as needed.
Clients select an enabled variant by its [model ID](docs/catalog.md#qwen3-embeddings).

Use a bearer API key on every route. OpenAI clients use
`https://HOST:8000/v1` as the base URL. Use `https://HOST:8000` for the current
Anthropic SDK. Management routes return JSON 404.

1. Run [host preflight](docs/deployment.md#host-preflight).
2. [Set up the head](docs/deployment.md#single-node) with a private model cache, key, and TLS files.
3. For additional nodes, [configure private workers](docs/deployment.md#cluster) and use the published `usb4-rdma` daemon on each host for direct USB4.

[Deployment](docs/deployment.md) · [Development](docs/development.md) ·
[Model catalog](docs/catalog.md) · [Optimization results](benchmarks/README.md)
