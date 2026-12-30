# Deploy the Linux appliance

Target host: Strix Halo with `amdgpu`, Docker Compose, and GPU device access. Run `dubu doctor --fix ttm` first (dry-run without root). For single-host installs without Compose, see [Setup](setup.md).

## Build and start

```sh
docker build -t dubu:local -f deploy/docker/dubu.Dockerfile .
docker build -t dubu-image-comfy:gfx1151 -f deploy/docker/media-comfy.Dockerfile .
```

Start from [appliance.toml](../deploy/examples/appliance.toml) or run `dubu cluster init`. Set absolute paths for `DUBU_IMAGE`, `DUBU_CONFIG_FILE`, `DUBU_SECRETS_DIR`, and `HEAD_CACHE_DIR` (or pass `--env-file`). Provide separate `api_key` and `admin_key` files (plus `tls.crt`/`tls.key` for TLS) readable by the container UID.

Pingap terminates TLS on `0.0.0.0:8000` (mapped to `API_BIND_IP:API_PORT`, default loopback `:8000`) and proxies to loopback port `13305`. Keep `13305` private. Set `DUBU_HEAD_MODEL=/var/cache/dubu/models/model.dubu` to pin a startup model under `HEAD_CACHE_DIR/models`.

```sh
dubu cluster compose --dir deploy/compose --profile head up -d head
```

### Two-node appliance

Use [cluster-2node.toml](../deploy/examples/cluster-2node.toml) on both hosts with matching parallel mode, world size, and shards from the same conversion. Set `runtime.default_model` or `DUBU_HEAD_MODEL` on rank 0, mount rank 0 in `HEAD_CACHE_DIR/models` and rank 1 in `DUBU_WORKER_MODELS_DIR`, and restrict bootstrap traffic to peers.

```sh
export DUBU_CLUSTER__TRANSPORT=usb4
export USB4_SOCKET_DIR=/run/usb4-rdma

# Head (rank 0)
dubu cluster compose --dir deploy/compose --profile head up -d head

# Worker (rank 1)
export DUBU_WORKER_MODEL=/models/rank1-of-2.dubu
dubu cluster compose --dir deploy/compose --profile worker up -d worker
```

Use `usb4-ip` if the RDMA daemon is absent. The cluster overlay uses host networking. Authenticate with `Authorization: Bearer <api_key>` on `/v1/*`; probes live at `/healthz`, `/readyz`, `/metrics`, and `/admin/v1/*`.

## Add ComfyUI & Live / Audio Endpoints

Set `DUBU_MEDIA__COMFY_URL=http://comfy:8188`, `DUBU_IMAGE_RENDER_GID`, `DUBU_IMAGE_MODELS`, and `DUBU_IMAGE_STATE`, then start `head comfy` (or point `DUBU_MEDIA__COMFY_URL` at an existing ComfyUI and run `head` only). See [Media & audio](media/pipeline.md).

Set `runtime.live_model` (e.g., `qwen4-35b-a3b`) for `/v1/responses` and `GET /v1/realtime`, and `media.tts_url` / `media.stt_url` with `--profile audio` for speech sidecars.

[Two hosts over USB4](usb4.md) · [Release checks](release.md)
