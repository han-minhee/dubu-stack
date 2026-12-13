# Run one model on two hosts

Dubu splits a model at a layer boundary (or tensor-shards when homogeneous RDMA nodes match). Rank 0 serves the API and runs the first layers. Rank 1 runs the remaining layers. Each rank keeps its own weights and KV cache in its host's memory.

Dubu supports two USB4 / Thunderbolt transports:
- **`usb4-rdma` (Linux)**: zero-copy `memfd` RDMA via `usb4-rdmad` over `USB4STREAM`.
- **`usb4-ip` (Windows / macOS / Linux)**: automatic cross-OS USB4 / Thunderbolt P2P IPv4 transport over Windows `USB4(TM) P2P Network Adapter` (`usb4p2pnetadapter.sys`), macOS `Thunderbolt Bridge` (`bridge0`), and Linux `thunderbolt-net`, using tuned full-duplex multi-stream TCP (`4` parallel stripes by default for bulk frames).

With `--transport auto` (default) or `--transport usb4`, any pair of nodes connected by a direct USB4/Thunderbolt cable automatically upgrades from a LAN bootstrap address (or uses the `169.254.x.x` link directly) to multi-stream `usb4-ip` (or `usb4-rdma` between Linux RDMA peers).

In the transport project's two-host Strix Halo test, the median half-round-trip
time for a 64-byte message was 6.7 µs over dual USB4 and 34.9 µs over 10 GbE TCP.
Use paired model runs to measure the effect on inference. [Transport benchmark](https://github.com/han-minhee/usb4-rdma/blob/main/benchmarks/README.md#host-rdma-and-10-gbe-tcp)

## Heterogeneous Windows + macOS USB4 setup

1. Connect the Windows and macOS hosts with a USB4 / Thunderbolt 4 cable.
2. Verify link detection on both hosts:

   ```sh
   dubu info
   dubu ops net-check
   ```

   Windows discovers the active `USB4(TM) P2P Network Adapter` (link-local `169.254.x.x`), and macOS discovers `Thunderbolt Bridge` (`bridge0`, link-local `169.254.x.x`). Windows USB4NET defaults to MTU `62000` while macOS Thunderbolt Bridge defaults to `1500`; TCP MSS clamps automatically.
3. **Firewall / bootstrap direction**:
   - If the Windows USB4NET interface is in the `Public` firewall profile, either bootstrap over your LAN (`--bootstrap <LAN_IP>:42100 --transport auto`) — `HybridComm` performs a bidirectional upgrade so Windows dials macOS if inbound on Windows is blocked — or host rank 0 on macOS (`--bootstrap <MAC_USB4_IP>:42100 --transport usb4`), or allow `dubu.exe` through Windows Defender Firewall to host rank 0 directly on Windows.
4. **Verify link latency and throughput**:

   ```sh
   # Rank 0 (e.g. macOS)
   dubu rdma-bench --world-size 2 --rank 0 --transport auto --bootstrap 192.168.1.42:42100

   # Rank 1 (e.g. Windows)
   dubu rdma-bench --world-size 2 --rank 1 --transport auto --bootstrap 192.168.1.42:42100
   ```

   Use `--transport tcp` on the same LAN bootstrap address for a control baseline. Tune bulk stream count with `DUBU_TCP_STREAMS=1..8` (default `4` on `usb4-ip`) or override interface detection with `--usb4-addr <IP>` / `DUBU_USB4_IP=<IP>` (`DUBU_USB4_IP=off` disables USB4-IP auto-upgrade).

5. **Run heterogeneous inference (`--dist-mode auto --transport auto --layer-split auto`)**:

   ```sh
   # Rank 0 (e.g. Windows Adreno / RTX)
   dubu serve --model model.gguf --dist-mode auto --transport auto --layer-split auto \
     --world-size 2 --rank 0 --bootstrap <HEAD_IP>:42100

   # Rank 1 (e.g. macOS Apple Silicon)
   dubu worker --model model.gguf --dist-mode auto --transport auto --layer-split auto \
     --world-size 2 --rank 1 --bootstrap <HEAD_IP>:42100
   ```

## Linux `usb4-rdma` setup

Use two supported Linux hosts with a direct USB4 cable. Follow the [usb4-rdma quickstart](https://github.com/han-minhee/usb4-rdma/blob/main/docs/QUICKSTART.md) to start one daemon per host using the revision in [the deployment pins](../deploy/pins.env). Run `usb4-rdma-ctl monitor --socket /path/to/node.sock --links` on both hosts. Confirm that the daemons report the intended live link.

Use a private network for bootstrap. Restrict it to the two hosts. Use an isolated Compose project and leave the API on loopback for the first run.

### Run the two-rank Linux RDMA smoke

1. Follow [the deployment guide](deployment.md) on rank 0 using [the two-node Qwen catalog](../deploy/examples/qwen3-2-node.json). Set `NODE_GIB_LIST` to the measured head and worker capacities in GiB, in that order.
2. On both hosts set `DUBU_RPC_TRANSPORT=usb4`, `DUBU_CLUSTER_BOOTSTRAP` to the head's private IPv4 socket address, `DUBU_CLUSTER_LAYER_SPLIT=14,14`, `DUBU_CLUSTER_CONTEXT=2048`, and `DUBU_CLUSTER_KV=q8_0`. Set `DUBU_CLUSTER_SHA256` to the checksum from [the quickstart](quickstart.md). Set `USB4_SOCKET_DIR` to the local directory containing `node.sock`.
3. On rank 1, set `DUBU_WORKER_MODELS_DIR` to the directory with the pinned Qwen GGUF and `DUBU_WORKER_MODEL_PATH=/models/Qwen3-0.6B-Q8_0.gguf`. Set the same image on both hosts. Start `dubu-deploy compose --root deploy/compose --profile worker up -d worker` on rank 1 and promptly start `dubu-deploy compose --root deploy/compose --profile head up -d head` on rank 0.
4. Send an authenticated chat request with model ID `qwen3-600m`. Compare link counters before and after the request. Check that both ranks report the intended transport. Use the same model and settings with `DUBU_RPC_TRANSPORT=tcp` for a control run.

If the worker is missing, the head cannot complete startup. If a link or rank fails during generation, check both daemons and restart both ranks together. To change the model or layer split, stop both ranks and update their settings before starting again.
