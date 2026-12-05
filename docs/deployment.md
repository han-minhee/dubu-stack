# Deployment

Dubu targets Unified Memory Architecture (UMA) Linux hosts (validated on AMD Strix Halo `gfx1151`) with the inbox `amdgpu` driver, Docker Compose, and optional `usb4-rdma` sidecars for multi-node pooling.

## Host Setup

Install `dubu-deploy` (`cargo build --locked --release -p dubu-appliance --bin dubu-deploy`) and run [`deploy/host-setup.sh`](../deploy/host-setup.sh) on each host to verify GPU groups, GTT, TTM `pages_limit`, and USB4 devices (`--write-ttm` as root when needed).

## Containers & Compose

Build the pure-Rust appliance image and external ComfyUI worker image from the repository root:

```sh
docker build -t dubu:latest -f deploy/docker/appliance.Dockerfile .
docker build -t dubu-image-comfy:gfx1151 -f deploy/docker/media-comfy.Dockerfile .
```

Start head, worker, or ComfyUI media services with [`deploy/compose/compose.yaml`](../deploy/compose/compose.yaml) (and `compose.usb4.yaml` / `compose.gpu-groups.yaml` / `compose.usb4.selinux.yaml` overlays):

```sh
dubu-deploy compose --root deploy/compose -p dubu --profile full up -d
```

- Set `DUBU_COMFY_URL=http://comfy:8188` on `head` to serve `dubu-media` routes (`/v1/images/generations`, `/v1/media/jobs`, `/v1/loras`) directly in-process inside `dubu-appliance` with shared UMA/thermal admission and LLM request yielding.
- Set `DUBU_RPC_TRANSPORT=usb4` with `USB4_SOCKET_DIR` and `RPC_PEERS` for pooled multi-node deployments; see [`usb4-rdma`](https://github.com/han-minhee/usb4-rdma) for fabric setup.
