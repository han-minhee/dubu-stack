# Deploy the Linux appliance

Use a Strix Halo host with the distribution's `amdgpu` driver, Docker Compose, and access to the GPU devices. Run [the host check](../deploy/host-setup.sh) before starting a container. Use [the CLI quickstart](quickstart.md) for a local model without Compose.

## Build and start

From the repository root:

```sh
docker build -t dubu:local -f deploy/docker/appliance.Dockerfile .
docker build -t dubu-image-comfy:gfx1151 -f deploy/docker/media-comfy.Dockerfile .
cargo build --locked --release -p dubu-appliance --bin dubu-deploy
```

Set `DUBU_IMAGE=dubu:local`. Set `DUBU_SECRETS_DIR` and `HEAD_CACHE_DIR` to absolute host directories. Make them accessible to the container user. Put the API key in `api_key` and the TLS certificate and key in `tls.crt` and `tls.key` in the secrets directory. Bind the API to loopback for the first test. Set `DUBU_PROFILE` to one of the hard-roof LLM memory limit profiles in [catalog/profiles](../catalog/profiles) (`20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `100gb`, `180gb`, `200gb-2node`, `400gb-4node`, `480gb`) matching the maximum memory the model and KV cache may take up on your system (for example, pick `56gb` on a 64 GB system).

Use the [one-node Qwen smoke catalog](../deploy/examples/qwen3-1-node.json) for a small test. Copy it to the secrets directory as `model.json`, set `DUBU_MANIFEST_FILE=/run/secrets/model.json` and `DUBU_ALLOW_CANDIDATE=1`, and stage the pinned GGUF as a regular file named by its SHA-256 under `HEAD_CACHE_DIR/models`. Set `DUBU_OFFLINE=1` for a fully staged run.

```sh
./target/release/dubu-deploy compose --root deploy/compose --profile head up -d head
```

Pass the API key as a bearer token to `GET /v1/models`, then try `POST /v1/chat/completions` with the model ID `qwen3-600m`. Use a trusted certificate and the name it covers.

## Add ComfyUI & Live / Audio Endpoints

Set `DUBU_COMFY_URL=http://comfy:8188` and `DUBU_IMAGE_RENDER_GID` to the render device's group. Set `DUBU_IMAGE_MODELS` and `DUBU_IMAGE_STATE` to the verified model and state directories. Start the `full` profile with `head comfy`. Follow the [media guide](media/pipeline.md) to verify the files and submit an image, video, TTS, or STT job. If you use an existing ComfyUI service, set its URL and start only `head`.

Optionally set `DUBU_LIVE_MODEL` (defaults to the profile's `live_generation`, e.g., `qwen4-35b-a3b`) for `/v1/responses` and `GET /v1/realtime`, and `DUBU_TTS_URL` / `DUBU_STT_URL` to route speech synthesis and transcription to low-latency HTTP sidecars (`--profile audio`).

[Two hosts over USB4](usb4.md) · [Release checks](release.md)

[Qwen4 Q8 replicas behind one ingress](qwen4-replicas.md)
