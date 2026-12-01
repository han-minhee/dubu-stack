# Deployment

Use Linux with the inbox `amdgpu` driver, current firmware, Docker Compose, and sufficient GTT. Install `halo-deploy` with `cargo install --locked --path appliance --bin halo-deploy`. Run `bin/host-setup.sh` on each host. It prints the GPU groups, GTT, TTM preview, and USB4 devices. Use `halo-deploy host-setup --write-ttm` as root to write the TTM policy when required.

## Head

Set `HALO_IMAGE` to the runtime digest and `HF_REPO` and `HF_REVISION` to the catalog pin in the release manifest.

```sh
export HALO_SECRETS_DIR="$HOME/.config/halo-llm/secrets"
export HEAD_CACHE_DIR="$HOME/.local/share/halo-llm/head-cache"
sudo install -d -m0700 -o 10001 -g 10001 "$HALO_SECRETS_DIR" "$HEAD_CACHE_DIR"
sudo sh -c 'umask 077; openssl rand -hex 32 > "$1/api_key"; chown 10001:10001 "$1/api_key"' sh "$HALO_SECRETS_DIR"
HALO_TLS=0 bin/halo-compose.sh -p halo-llm --profile head up -d
sudo cat "$HALO_SECRETS_DIR/api_key" |
  awk '{print "header = \"Authorization: Bearer " $0 "\""}' |
  curl -fsS --config - http://127.0.0.1:8000/v1/models
```

Compose publishes on loopback by default. For remote clients, set `API_BIND_IP` and mount readable `tls.crt` and `tls.key` in the secrets directory with `HALO_TLS=1`. For a private Hub catalog, mount `hf_token` there and set `HF_TOKEN_FILE_IN_CONTAINER=/run/secrets/hf_token`.

- Set `HALO_GENERATION_MODEL` for the default and `HALO_GENERATION_MODELS` for the comma-separated allowlist. A switch returns `503` with `Retry-After`.
- Set `HALO_OPTIONAL_EMBEDDINGS` for larger embedding IDs. Allow candidate manifests with `HALO_ALLOW_CANDIDATE=1`.
- Leave 20 GiB of disk headroom for staging. Use `HALO_CACHE_VERIFY_MODE=direct` for O_DIRECT hashing. Offline startup requires `HALO_OFFLINE=1`, a manifest or directory referenced by `HALO_MANIFEST_FILE`, and verified blobs in the cache. A directory selects `<N>-node.json` using the configured head and worker count.

To stage a local candidate, keep task-owned GGUFs and `HEAD_CACHE_DIR` on the same filesystem. On SELinux hosts, use a private copy or reflink for any GGUF also used by another deployment. Run `halo-llm catalog validate --configs "$CONFIGS" --models "$MODELS" --output "$HEAD_CACHE_DIR" --tier 1 --tier 2 --offline-cache "$HEAD_CACHE_DIR/models"`. Pass `--variant MODEL=MANIFEST` for each model-build profile that should replace or extend the tier roster. Start the head with `HALO_MANIFEST_FILE=/var/cache/halo/configs`, `HALO_OFFLINE=1`, and `HALO_ALLOW_CANDIDATE=1`.

## Workers

Use private IPv4 links. Set `HALO_RPC_TRANSPORT=tcp` for Ethernet or `usb4` for the pinned USB4 fabric. USB4 needs a matching daemon socket under `USB4_SOCKET_DIR` on each host, matching user IDs, and private IP bootstrap. The appliance image includes the matching `/opt/halo/bin/usb4-rdma-ctl` for the fabric sidecar and link telemetry. Start a daemon at each end with the same topology and epoch. The worker accepts private IP bootstrap once the fabric is ready. On a pooled run, compare `monitor --links` before and after inference. Each cable’s transmitted bytes must match received bytes at the opposite end. [Pinned USB4 setup](https://github.com/han-minhee/usb4-rdma/blob/5c339eac38d33fe2ffc1a02181ca1c27a84791c6/docs/QUICKSTART.md)

1. On each worker set `RPC_LISTEN_IP`, `HALO_RPC_ALLOWED_PEER` to the head IP, and `WORKER_CACHE_DIR`. Allow TCP `RPC_PORT` from that head IP for both transports. USB4 uses the connection for its handshake. Run `bin/halo-compose.sh -p halo-llm --profile worker up -d`.
2. On the head set `RPC_PEERS` to a comma-separated list of `ip:port` pairs and `NODE_GIB_LIST` to measured GTT GiB, highest-capacity head first. Start the head as above.

For SELinux, run the USB4 daemon in a confined sidecar with the device and read-only ConfigFS mounts. Export the sidecar’s MCS level as `HALO_USB4_SELINUX_LEVEL`. For rootless Podman use `crun`, `--userns=keep-id --group-add=keep-groups`, matching mount ownership, and unlimited memlock.
