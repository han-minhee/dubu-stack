# Media & Video Pipeline (`dubu-media`)

Dubu media serving is ComfyUI-only (`crates/dubu-media`), either mounted in-process inside `dubu-appliance` (`DUBU_COMFY_URL`) or run standalone via `dubu media serve`.

## 1. Verify Staged ComfyUI Models

[`catalog/media/lock.json`](../../catalog/media/lock.json) pins all Krea 2, LoRA, MiniMax H3, and Wan 2.2 artifacts by exact byte length and SHA-256:

```sh
dubu media models-verify --root /path/to/dubu-image-models --lock catalog/media/lock.json
```

## 2. Start ComfyUI & Gateway

Follow [the deployment guide](../deployment.md#add-comfyui) to build the
ComfyUI image, set the model and state paths, and start the media service.

Or run the Rust media gateway directly against a local ComfyUI instance:

```sh
dubu media serve \
  --comfy-url http://127.0.0.1:8188 \
  --state-dir /path/to/media-state \
  --model-root /path/to/dubu-image-models \
  --token-file /path/to/api_key
```

Supported routes (with optional `/v1` prefix): `GET /health`, `GET /models`, `GET /loras`, `POST /images/generations`, `POST /media/jobs`, `GET /media/jobs`, `GET /media/jobs/{id}`, `GET /media/jobs/{id}/artifact`, and `DELETE /media/jobs/{id}`.
