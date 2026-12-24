# Deploy the Linux appliance

Use a Strix Halo host with the distribution's `amdgpu` driver, Docker Compose, and access to the GPU devices. Run `dubu doctor --fix ttm` (read-only preview without root) before starting a container. Use [the setup guide](setup.md) for a local model without Compose.

## Build and start

From the repository root:

```sh
docker build -t dubu:local -f deploy/docker/dubu.Dockerfile .
docker build -t dubu-image-comfy:gfx1151 -f deploy/docker/media-comfy.Dockerfile .
```

Start from [appliance.toml](../deploy/examples/appliance.toml) or generate a directory with
`dubu init --mode appliance` from an initialized CLI. Review the generated files.
Set `DUBU_IMAGE`, `DUBU_CONFIG_FILE`, `DUBU_SECRETS_DIR` and `HEAD_CACHE_DIR`
in the environment or pass the generated file with `--env-file`. Use absolute paths.
Grant the configured container UID access to the secrets and write access to the
cache. Supply distinct `api_key` and `admin_key` files, plus `tls.crt` and
`tls.key` when using TLS. Existing installations must add the admin key path.

In bridge mode, Pingap listens at `0.0.0.0:8000` inside the container.
`API_BIND_IP` and `API_PORT` control the host side and default to loopback
and 8000. Pingap terminates TLS. Its backend listens on loopback port 13305.
Direct `dubu serve` and `dubu gateway` require external TLS termination.
Keep port 13305 private. The model registry lives under
`HEAD_CACHE_DIR/models` and the job ledger under `HEAD_CACHE_DIR/media`.
To start with a fixed model, mount it in the cache and set
`DUBU_HEAD_MODEL=/var/cache/dubu/models/model.dubu`.

```sh
dubu cluster compose --dir deploy/compose --profile head up -d head
```

### Two-node appliance

Review [cluster-2node.toml](../deploy/examples/cluster-2node.toml) on both
nodes. Replace the example bootstrap address with the head's private interface.
Keep the parallel mode and world size identical. Rank zero requires a model
ID or path in `runtime.default_model` or `DUBU_HEAD_MODEL`. A size profile
alone cannot identify a model. Mount rank zero under `HEAD_CACHE_DIR/models`
and rank one under `DUBU_WORKER_MODELS_DIR`. The worker defaults to rank 1.
Use compatible shards from one conversion. Restrict bootstrap traffic to peers.

```sh
# On both machines, before invoking Compose, for the USB4 daemon overlay
export DUBU_CLUSTER__TRANSPORT=usb4
export USB4_SOCKET_DIR=/run/usb4-rdma
# On the head
dubu cluster compose --dir deploy/compose --profile head up -d head
# On the worker
export DUBU_WORKER_MODEL=/models/rank1-of-2.dubu
dubu cluster compose --dir deploy/compose --profile worker up -d worker
```

The cluster overlay uses host networking. Set the transport in the invoking
shell for overlay selection. Use `usb4-ip` for an IP link without the daemon.
Use an explicit reachable ComfyUI origin in host mode. For independent
replicas, register each leader once in the [gateway](serving.md#one-gateway-for-multiple-inference-nodes).

Pass the API key as a bearer token to `GET /v1/models`, then try `POST /v1/chat/completions` or `POST /v1/messages`. Health probes live at `/healthz` and `/readyz`, metrics at `/metrics`, and admin routes under `/admin/v1/*`. Use a trusted certificate and the name it covers.

## Add ComfyUI & Live / Audio Endpoints

Set `DUBU_MEDIA__COMFY_URL=http://comfy:8188` and `DUBU_IMAGE_RENDER_GID` to the render device's group. Set `DUBU_IMAGE_MODELS` and `DUBU_IMAGE_STATE` to the verified model and state directories. Start the `full` profile with `head comfy`. Follow the [media guide](media/pipeline.md) to verify the files and submit an image, video, TTS, or STT job. If you use an existing ComfyUI service, set its URL and start only `head`.

Optionally set `runtime.live_model` in `dubu.toml` (for example, `qwen4-35b-a3b`) for `/v1/responses` and `GET /v1/realtime`, and `media.tts_url` / `media.stt_url` to route speech synthesis and transcription to low-latency HTTP sidecars (`--profile audio`).

[Two hosts over USB4](usb4.md) · [Release checks](release.md)

[Qwen4 Q8 replicas behind one ingress](qwen4-replicas.md)
