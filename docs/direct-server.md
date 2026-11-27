# Direct llama-server experiment

Build the `direct` Docker target. It uses the pinned llama.cpp binary as
the head's private model router and omits Lemonade. The default
`runtime` target uses Lemonade and the same native ROCm and USB4 backend,
so the two images can be compared using identical weights and profiles.

~~~sh
docker buildx build --target direct --load --tag halo-direct:check .
docker buildx build --target runtime --load --tag halo-lemonade:check .
bash tests/image_smoke.sh halo-direct:check
~~~

The existing Halo gateway still handles authentication, TLS, model admission,
and draining generation streams before a switch. The native router loads
one generation model and the selected head-local embeddings. Halo polls
load and unload completion before exposing a replacement model. The worker
keeps the private source IPv4 allowlist.

Both targets use the same backend build: llama.cpp and the `usb4-llama-rpc`
plugin at the revisions in `appliance/backend-pins.env`. Run the matching
`usb4-rdma-ctl serve` on each USB4 host as described in
[deployment](deployment.md). Use a separate task-owned fabric session when the
hosts are serving other traffic.

On Linux, `bash tests/transport_smoke.sh` checks the USB4 RPC stream under
emulation. To test the direct router itself with two emulated USB4 daemons, run
`tests/direct_server_smoke.py` with a `llama-server` binary from the backend
build, a small locally verified instruction or text-generation GGUF, the pinned
`usb4-rdma-ctl`, and the usb4-rdma `examples/two-node.toml`. It streams from a
pooled model, switches to a local model and back, checks that embeddings stay
loaded, and compares byte counters from both daemons.

Compare the direct and Lemonade images on the same public API requests
from a task-owned single-host deployment and two-host USB4 deployment.
Collect SDK compatibility, image size, cold activation, warm first-token
latency and decode throughput separately from peer-matched physical link
counters and worker interruption and recovery.
