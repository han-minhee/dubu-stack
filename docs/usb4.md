# Multi-node USB4

Dubu splits layers (or tensor-shards on matching RDMA nodes) over **`usb4-rdma`** (Linux, zero-copy `memfd`) or **`usb4-ip`** (Windows/macOS/Linux multi-stream P2P IPv4). Two-host Strix Halo median latency: **`6.7 µs`** over dual USB4 vs `34.9 µs` over 10 GbE TCP.

## Windows + macOS (`usb4-ip`)

1. Connect a USB4 / Thunderbolt cable and check links:
   ```sh
   dubu ops net-check
   ```
2. Benchmark the link:
   ```sh
   dubu rdma-bench --world-size 2 --rank 0 --transport auto --bootstrap <HEAD_IP>:42100
   dubu rdma-bench --world-size 2 --rank 1 --transport auto --bootstrap <HEAD_IP>:42100
   ```
   *(If Windows Firewall blocks inbound on Public profile, run rank 0 on macOS or bootstrap over LAN—auto mode dials bidirectionally.)*
3. Serve:
   ```sh
   # Rank 0
   dubu serve -m model.gguf --dist-mode auto --transport auto --layer-split auto \
     --world-size 2 --rank 0 --bootstrap <HEAD_IP>:42100
   # Rank 1
   dubu worker -m model.gguf --dist-mode auto --transport auto --layer-split auto \
     --world-size 2 --rank 1 --bootstrap <HEAD_IP>:42100
   ```

## Linux (`usb4-rdma`)

1. Start `usb4-rdmad` on both hosts ([usb4-rdma quickstart](https://github.com/han-minhee/usb4-rdma/blob/main/docs/QUICKSTART.md)) and verify:
   ```sh
   usb4-rdma-ctl monitor --socket /path/to/node.sock --links
   ```
2. Launch rank 0 and rank 1 with `--transport usb4-rdma` (see [Serve models](serving.md)) or `dubu-deploy` with `DUBU_RPC_TRANSPORT=usb4` and `USB4_SOCKET_DIR` set.
3. Restart both ranks together if a link drops or the model split changes.

See [Serve models](serving.md) · [Tested systems](systems.md) · [Install](setup.md).
