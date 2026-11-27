# Deploy halo-llm

## Host preflight

Use the Linux inbox amdgpu driver and current firmware. The candidate targets
Ubuntu 26.04+ with kernel 7.0+ and Ubuntu 24.04 LTS HWE. Check the exact distro
and kernel against the ROCm 10.1 APU matrix. Other kernels, including mainline
6.18.4+, need separate validation. Use the distro's inbox module on Halo.

Run `bin/host-setup.sh` to read the driver path, KFD topology and CWSR, device
groups, GTT bytes, and USB4STREAM nodes. A small UMA carve-out leaves memory
available for the OS and shared GTT. Start with a TTM target near 88% of
OS-visible RAM, allowing headroom for host processes. `--write-ttm` is an
explicit provisioning step for a host whose settings you own. It records
the setting without attempting to reload drivers or reboot. Confirm
`mem_info_gtt_total` after the scheduled host maintenance.

## Single node

Set these variables in the operator environment. Use an immutable digest for
`HALO_IMAGE`. The cache and secrets directories go outside the checkout.

~~~sh
export HALO_IMAGE=ghcr.io/han-minhee/halo-llm@sha256:REPLACE
export KFD_GID="$(stat -c %g /dev/kfd)"
export RENDER_GID="$(stat -c %g /dev/dri/renderD128)"
export HEAD_CACHE_DIR="$HOME/.local/share/halo-llm/head-cache"
export HALO_SECRETS_DIR="$HOME/.config/halo-llm/secrets"
export HF_REPO=han-minhee/halo-catalog
export HF_REVISION="$CATALOG_COMMIT"
sudo install -d -o 10001 -g 10001 -m 0700 "$HEAD_CACHE_DIR" "$HALO_SECRETS_DIR"
~~~

Set `CATALOG_COMMIT` to the full commit printed by the
[catalog publisher](catalog.md#validate-and-publish). For an earlier deployment,
reuse its exact repository and commit together.

For the current private candidate, set
`CATALOG_COMMIT=69170ea9c8abb0f5f08019c83f240b67cadf7102` before running the
commands above and export `HALO_ALLOW_CANDIDATE=1`. The pinned manifests are
available for [1, 2, and 4 nodes](https://huggingface.co/han-minhee/halo-catalog/tree/69170ea9c8abb0f5f08019c83f240b67cadf7102/configs).

Store a 32–256 character URL-safe random key in `api_key`, the server certificate
in `tls.crt`, and the private key in `tls.key`. For private Hub artifacts,
put a token with read access to the catalog and each private model repo in
`hf_token` and set
`HF_TOKEN_FILE_IN_CONTAINER=/run/secrets/hf_token`. Set ownership to the
container runtime UID, mode 0600 for secret files and 0700 for the directory.
Use `API_BIND_IP` to select the existing private host address where clients
connect. The default is loopback. For loopback testing set `HALO_TLS=0` and
use `http://127.0.0.1:8000`.

~~~sh
bin/halo-compose.sh -p halo-llm --profile head up -d
bin/halo-compose.sh -p halo-llm logs --tail 100 head
~~~

For an isolated candidate run, set `HALO_ALLOW_CANDIDATE=1` and mount a candidate
manifest into the secrets directory. Set `HALO_MANIFEST_FILE` to that in-container
path. Download the manifest from the selected `HF_REPO` and `HF_REVISION` before
starting an offline head. `HALO_OFFLINE=1` requires a populated cache with blobs named by SHA-256
under `HEAD_CACHE_DIR/models`. The head checks the files before serving.
For an existing cache on a Linux filesystem with direct read support, set
`HALO_CACHE_VERIFY_MODE=direct` to check each cached blob's full SHA-256 with
direct I/O at startup. The default is `buffered`. Use the direct mode when
qualifying cache pressure on the target filesystem. A direct read error
aborts startup and identifies the affected file. The same mode rehashes a
complete or resumed download before publishing its blob in the cache.
For an interrupted online download, reuse the same private cache and
pinned catalog revision on restart. The cache keeps the partial file
under the artifact SHA-256 and resumes from the saved byte offset when
the host supports range requests. A complete file enters the cache
after its size and digest match the manifest.
Keep at least 20 GiB free beyond expected writes on the model and Docker filesystems.

Use the manifest from the matching checkout or its published catalog
revision. For larger local embedding models, enable their IDs with
`HALO_OPTIONAL_EMBEDDINGS` before starting the head.

Set `HALO_GENERATION_MODELS` to the comma-separated IDs of the generation
profiles to advertise. Every ID must exist in the active manifest. The first
ID is the startup default unless `HALO_GENERATION_MODEL` names another ID in
the list. Set only `HALO_GENERATION_MODEL` to advertise a single profile.
The default without either variable is the catalog's default generation ID.

To compare the published Gemma rebuild and Qwen solver on a separate test
head, apply the single-node setup above with dedicated candidate cache
and secrets directories and a token that can read the catalog and both
[Gemma](https://huggingface.co/han-minhee/Gemma-4-31B-IT-halo) and
[Qwen](https://huggingface.co/han-minhee/Qwen3.8-27B-halo) model repos. Fetch the
immutable candidate catalog by leaving the local manifest path empty.

~~~sh
export HF_REPO=han-minhee/halo-catalog
export HF_REVISION=69170ea9c8abb0f5f08019c83f240b67cadf7102
export HALO_MANIFEST_FILE= HALO_OFFLINE=0 HALO_ALLOW_CANDIDATE=1
export HALO_OPTIONAL_EMBEDDINGS=
export HALO_GENERATION_MODEL=gemma-4-31b
export HALO_GENERATION_MODELS=gemma-4-31b,gemma-4-31b-publisher-control,qwen3-8-27b
export API_BIND_IP=127.0.0.1 API_PORT=18000 HALO_TLS=0
bin/halo-compose.sh -p halo-candidate --profile head config --quiet
bin/halo-compose.sh -p halo-candidate --profile head up -d
~~~

The test head starts with the Gemma control and also advertises both
candidate IDs and the default Qwen3 Embedding 0.6B profile. The weights
total 52.73 GiB. Leave room for them and the 20 GiB startup reserve.
The [qualification record](qualification.md) gives the scope of the
verified candidate runs.

Send the chosen ID in the request body. `/v1/models` lists the admitted IDs
while generation uses one resident profile. A request for a different ID
initiates a switch and returns HTTP 503 with `Retry-After`. The head drains
existing streams before freeing the current model and restores it after a
failed activation where the backend can recover. Retry using the header's
delay. Head-local embeddings use their own resident slots.

A generation profile can set `reasoning_budget_tokens` to a nonnegative
integer below its per-slot context. This sets the native backend's default
reasoning budget across API routes. For adaptive models such as MiniMax
M3.1 Flash, qualify the reasoning budget together with the client's total
output cap. Both reasoning and visible answer tokens count toward that cap.

A generation profile can set `"prompt_cache_ram_mib": 0` to disable llama.cpp's
host prompt cache. Integer `0` is the only supported value. Omit the field to
use the native default. KV tensor precision and per-request `cache_prompt`
use separate settings. Pair this field with an appliance image that supports it.

## Cluster

| Layout | Network configuration |
| --- | --- |
| Two direct cables or one direct cable | One topology with one or two endpoints as documented by usb4-rdma. TCP bootstrap can use an existing private Ethernet link or an isolated USB4 networking link. |
| Two nodes with USB4 IP networking | Use an isolated `10.200.0.0/30`, one endpoint per host, MTU 65520 where supported, and no default route. |
| Three switchless nodes | Head connects directly to each worker. Use isolated `10.201.0.0/30` and `10.202.0.0/30` networks. |
| Three or more nodes with a switch | Use a dedicated compute VLAN, for example `10.10.0.0/24`. Set MTU 9000 only where every hop supports it. |

Qualify the link actually used. Verify MTU, zero packet loss, and target
round-trip time below 0.6 ms for bootstrap and explicit TCP runs. Direct mode
also needs matching daemon versions and topology, fabric readiness on all
nodes, and evidence of physical USB4STREAM transfers. Use the pinned
[usb4-rdma setup guide](https://github.com/han-minhee/usb4-rdma/blob/7812c9b37c6eaca7d4aba8c0120056707f0ece5e/docs/QUICKSTART.md).
Use provisioned endpoints dedicated to the task or an operator-approved
existing fabric session. Configure the endpoints on the host.
Use the pinned `usb4-rdma-ctl` and the same Halo appliance revision on
each node. Start a fresh fabric epoch when upgrading from the legacy
`libusb4_rdma` integration.

1. Select the highest-GTT host as head. Configure `HALO_RPC_TRANSPORT=usb4`
   and set `USB4_SOCKET_DIR` to the host daemon directory containing
   `node.sock`. Set `HALO_UID` and `HALO_GID` to the daemon identity on each
   host and make the task directories accessible to that identity.
2. On each worker set `RPC_LISTEN_IP` to its private address and
   `HALO_RPC_ALLOWED_PEER` to the head's source IPv4 address. Restrict the
   worker port to the head in the compute-network firewall. Set
   `WORKER_CACHE_DIR` to a dedicated writable directory. Start the worker
   with `bin/halo-compose.sh -p halo-llm --profile worker up -d`.
3. On the head set `RPC_PEERS` to the ordered comma-separated
   `address:port` list and `NODE_GIB_LIST` to measured GTT GiB in head-first
   order. Start the head with the same Compose overlays and the `head` profile.
   Check model and GPU placement logs before admitting clients.

For the Ethernet control use `HALO_RPC_TRANSPORT=tcp` on each host and omit
`compose.usb4.yaml`. Pin the compute-network route and verify it with
`ip route get`. Run only with known peers. A failed direct session requires
restoring its fabric and restarting the affected inference process.

The launcher resolves `HALO_RPC_TRANSPORT` and `HALO_USB4_SELINUX_LEVEL`
with Compose interpolation, including the project `.env` or leading
`--env-file` options. Shell exports take precedence. A single-node head
defaults to `local`. Workers require an explicit `usb4` or `tcp` selection.

### Rootless engines and SELinux

The Compose launcher reads the host device GIDs and adds the render-group overlay when the groups differ. Resolve GPU access at the container engine boundary. On rootless Podman,
run with the caller's devices and supplementary permissions using
`--userns=keep-id --group-add=keep-groups` with crun and matching mode-0700
mounts. Recheck effective UID, device group permissions, socket identity
and the inherited hard memlock limit. On rootless Docker, device GIDs
must be mapped into the user namespace and exposed by the engine. If the
engine or host policy cannot grant them, the preflight fails with the missing
permission.

With SELinux enforcing, a container can be denied access to the Unix socket of
a host process even when the bind mount has the correct file label. Run the
pinned `usb4-rdma-ctl` in a confined sidecar on that host. Use a dedicated
directory for the binary, its private config, and the socket. Provision the
chosen endpoints with `busy_poll=0` for this sidecar profile, or use a kernel
without that attribute. The readiness backend keeps their configured
moderation. In the config,
replace the local endpoint prefix `/sys/kernel/config/thunderbolt/stream`
with `/run/config-stream`. Apply the same fabric epoch on all nodes and
use a fresh epoch for each session. Set `USB4_SOCKET_DIR` to that directory,
owned by `HALO_UID:HALO_GID` with mode 0700. The example enables two cables.
For a single cable pass only the device corresponding to the chosen endpoint.

~~~sh
export HALO_RPC_TRANSPORT=usb4
docker run -d --name halo-usb4-fabric --read-only --cap-drop ALL \
  --security-opt no-new-privileges=true --network none \
  --user "$HALO_UID:$HALO_GID" --device /dev/tbstream0 --device /dev/tbstream1 \
  -v "$USB4_SOCKET_DIR:/run/fabric:rw,z" \
  --mount type=bind,src=/sys/kernel/config/thunderbolt/stream,dst=/run/config-stream,readonly \
  --entrypoint /run/fabric/usb4-rdma-ctl "$HALO_IMAGE" \
  serve --config /run/fabric/fabric.toml --node "$FABRIC_NODE_ID" \
  --socket /run/fabric/node.sock --backend usb4
HALO_USB4_SELINUX_LEVEL=$(docker inspect --format '{{.ProcessLabel}}' halo-usb4-fabric | cut -d: -f4-)
export HALO_USB4_SELINUX_LEVEL
docker exec halo-usb4-fabric /run/fabric/usb4-rdma-ctl monitor \
  --socket /run/fabric/node.sock --links
~~~

Start the appliance once `fabric_ready` is true on all nodes. The launcher
applies the local sidecar's MCS category to the appliance, which gets the
socket directory read-only. SELinux enforcement and the daemon's device scope
remain in place.
