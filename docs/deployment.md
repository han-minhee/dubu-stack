# Deploy Halo LLM

## Host preflight

Run Linux with the inbox `amdgpu` driver and current firmware (Ubuntu 24.04 HWE / 26.04+ or Fedora 43/44). Verify device groups, KFD topology, USB4STREAM nodes, and unified GTT sizing (~88% of host RAM via `amdgpu.gttsize`):

```sh
bin/host-setup.sh
```

## Single node

Set runtime variables and prepare secrets/cache directories outside the checkout (UID/GID `10001`):

```sh
export HALO_IMAGE=ghcr.io/han-minhee/halo-llm@sha256:REPLACE
export KFD_GID="$(stat -c %g /dev/kfd)"
export RENDER_GID="$(stat -c %g /dev/dri/renderD128)"
export HEAD_CACHE_DIR="$HOME/.local/share/halo-llm/head-cache"
export HALO_SECRETS_DIR="$HOME/.config/halo-llm/secrets"
export HF_REPO=han-minhee/halo-catalog
export HF_REVISION="${CATALOG_COMMIT:-69170ea9c8abb0f5f08019c83f240b67cadf7102}"
export HALO_ALLOW_CANDIDATE=1

sudo install -d -o 10001 -g 10001 -m 0700 "$HEAD_CACHE_DIR" "$HALO_SECRETS_DIR"
# Place 32-256 char random key in $HALO_SECRETS_DIR/api_key, plus tls.crt/tls.key (or HALO_TLS=0 on loopback)
# For private HF repos, place a read token in $HALO_SECRETS_DIR/hf_token and export HF_TOKEN_FILE_IN_CONTAINER=/run/secrets/hf_token

export API_BIND_IP=127.0.0.1 HALO_TLS=0
bin/halo-compose.sh -p halo-llm --profile head up -d
bin/halo-compose.sh -p halo-llm logs --tail 100 head
```

### Configuration variables

- **Model selection**: Set `HALO_GENERATION_MODEL` (startup default) and `HALO_GENERATION_MODELS` (comma-separated allowed IDs). Requests for an unloaded ID trigger an automatic drain/switch with HTTP 503 + `Retry-After`.
- **Embeddings**: Set `HALO_OPTIONAL_EMBEDDINGS=qwen3-embedding-4b,qwen3-embedding-8b` to enable larger local embedding variants beyond `0.6b`.
- **Cache & offline mode**: Keep at least 20 GiB free headroom. Interrupted downloads resume in place under `HEAD_CACHE_DIR/models`. Set `HALO_OFFLINE=1` for air-gapped starts, `HALO_MANIFEST_FILE` for a local manifest, and `HALO_CACHE_VERIFY_MODE=direct` for O_DIRECT startup hash verification.

## Cluster setup

| Topology | Recommended network |
| --- | --- |
| 2 nodes (USB4) | Direct USB4 cables for `usb4-rdma` RPC data plane + isolated IP link for bootstrap (`MTU 65520` on USB4 IP if used, RTT < 0.6 ms) |
| 2–3 nodes (Ethernet) | Dedicated private links (`10.201.0.0/30`, `10.202.0.0/30`) |
| 3+ nodes (Switched) | Dedicated compute VLAN (e.g., `10.10.0.0/24`, `MTU 9000` across all hops) |

Configure `usb4-rdma` endpoints first using the [usb4-rdma setup guide](https://github.com/han-minhee/usb4-rdma/blob/464c6cf3c55b691db68269a6db52e202ad62b333/docs/QUICKSTART.md) with a fresh shared fabric epoch:

1. **All nodes (USB4 direct mode)**: Export `HALO_RPC_TRANSPORT=usb4`, `USB4_SOCKET_DIR` (containing `node.sock`), and matching `HALO_UID` / `HALO_GID`. (For Ethernet TCP RPC, set `HALO_RPC_TRANSPORT=tcp` and omit `compose.usb4.yaml`.)
2. **Workers**: Set `RPC_LISTEN_IP`, `HALO_RPC_ALLOWED_PEER` (head IP), and `WORKER_CACHE_DIR`, then run:
   ```sh
   bin/halo-compose.sh -p halo-llm --profile worker up -d
   ```
3. **Head (highest-GTT node)**: Set `RPC_PEERS` (comma-separated `ip:port` list) and `NODE_GIB_LIST` (head-first GTT budgets in GiB), then run:
   ```sh
   bin/halo-compose.sh -p halo-llm --profile head up -d
   ```

### Rootless containers and SELinux

- **Rootless Podman**: Ensure `--userns=keep-id --group-add=keep-groups`, `crun`, matching mode-0700 mounts, and unlimited memlock.
- **SELinux enforcing (Fedora)**: Run the pinned `usb4-rdma-ctl` daemon inside a confined sidecar container (endpoints provisioned with `busy_poll=0`) and export its MCS label so the appliance can access `node.sock`:

```sh
export HALO_RPC_TRANSPORT=usb4
docker run -d --name halo-usb4-fabric --read-only --cap-drop ALL \
  --security-opt no-new-privileges=true --network none \
  --user "$HALO_UID:$HALO_GID" --device /dev/tbstream0 --device /dev/tbstream1 \
  -v "$USB4_SOCKET_DIR:/run/fabric:rw,z" \
  --mount type=bind,src=/sys/kernel/config/thunderbolt/stream,dst=/run/config-stream,readonly \
  --entrypoint /run/fabric/usb4-rdma-ctl "$HALO_IMAGE" \
  serve --config /run/fabric/fabric.toml --node "$FABRIC_NODE_ID" \
  --socket /run/fabric/node.sock --backend usb4

export HALO_USB4_SELINUX_LEVEL=$(docker inspect --format '{{.ProcessLabel}}' halo-usb4-fabric | cut -d: -f4-)
docker exec halo-usb4-fabric /run/fabric/usb4-rdma-ctl monitor --socket /run/fabric/node.sock --links
```

Start the worker/head containers once `fabric_ready` is true on every node.
