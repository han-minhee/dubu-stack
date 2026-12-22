# Deploy the Linux appliance

Use a Strix Halo host with the distribution's `amdgpu` driver, Docker Compose, and access to the GPU devices. Run `dubu doctor --fix ttm` (read-only preview without root) before starting a container. Use [the CLI quickstart](quickstart.md) for a local model without Compose.

## Build and start

From the repository root:

```sh
docker build -t dubu:local -f deploy/docker/dubu.Dockerfile .
docker build -t dubu-image-comfy:gfx1151 -f deploy/docker/media-comfy.Dockerfile .
```

Set `DUBU_IMAGE=dubu:local`. Set `DUBU_CONFIG_FILE` to your `dubu.toml` (start from [deploy/examples/appliance.toml](../deploy/examples/appliance.toml) or [cluster-2node.toml](../deploy/examples/cluster-2node.toml)). Set `DUBU_SECRETS_DIR` and `HEAD_CACHE_DIR` to absolute host directories accessible to the container user. Put the API key in `api_key`, optional admin key in `admin_key`, and TLS files in `tls.crt` and `tls.key`. Bind the API to loopback for the first test. Set `cluster.profile` to a size-tier profile in [catalog/profiles](../catalog/profiles) (`20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `100gb`, `180gb`, `200gb-2node`, `400gb-4node`, `480gb`) matching your memory budget.

```sh
dubu cluster compose --dir deploy/compose --profile head up -d head
```

Pass the API key as a bearer token to `GET /v1/models`, then try `POST /v1/chat/completions` or `POST /v1/messages`. Health probes live at `/healthz` and `/readyz`, metrics at `/metrics`, and admin routes under `/admin/v1/*`. Use a trusted certificate and the name it covers.

## Add ComfyUI & Live / Audio Endpoints

Set `DUBU_MEDIA__COMFY_URL=http://comfy:8188` and `DUBU_IMAGE_RENDER_GID` to the render device's group. Set `DUBU_IMAGE_MODELS` and `DUBU_IMAGE_STATE` to the verified model and state directories. Start the `full` profile with `head comfy`. Follow the [media guide](media/pipeline.md) to verify the files and submit an image, video, TTS, or STT job. If you use an existing ComfyUI service, set its URL and start only `head`.

Optionally set `runtime.live_model` in `dubu.toml` (defaults to the profile's `live_generation`, e.g., `qwen4-35b-a3b`) for `/v1/responses` and `GET /v1/realtime`, and `media.tts_url` / `media.stt_url` to route speech synthesis and transcription to low-latency HTTP sidecars (`--profile audio`).

[Two hosts over USB4](usb4.md) · [Release checks](release.md)

[Qwen4 Q8 replicas behind one ingress](qwen4-replicas.md)
