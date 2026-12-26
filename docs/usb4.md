# Multi-node USB4

Dubu runs one model across two or more machines connected by USB4 or Thunderbolt cables using **`usb4-ip`** (Windows/macOS/Linux) or **`usb4-rdma`** (Linux).

Choose **`usb4-ip`** for mixed-OS pairs (for example, Windows + macOS) or quick setup without kernel configuration. Choose **`usb4-rdma`** on Linux hosts running `usb4-rdmad` for lower-latency RDMA transport.

## Windows + macOS (`usb4-ip`)

1. Connect the cable and check links:
   ```sh
   dubu doctor
   ```
2. Start rank 0 and rank 1 (auto mode detects the USB4 link and balances layers):
   ```sh
   # Rank 0
   dubu -s cluster.mode=auto -s cluster.transport=auto -s cluster.layer_split=auto \
     -s cluster.world_size=2 -s cluster.rank=0 -s cluster.bootstrap=<HEAD_IP>:42100 \
     serve model.gguf
   # Rank 1
   dubu -s cluster.mode=auto -s cluster.transport=auto -s cluster.layer_split=auto \
     -s cluster.world_size=2 -s cluster.rank=1 -s cluster.bootstrap=<HEAD_IP>:42100 \
     cluster worker model.gguf
   ```
   *(If Windows Firewall blocks inbound on a Public network, host rank 0 on macOS or bootstrap over LAN.)*

## Linux (`usb4-rdma`)

1. Start `usb4-rdmad` on both hosts ([usb4-rdma docs](https://han-minhee.github.io/usb4-rdma/) · [repo](https://github.com/han-minhee/usb4-rdma) · [quickstart](https://github.com/han-minhee/usb4-rdma/blob/main/docs/QUICKSTART.md)) and check the link:
   ```sh
   usb4-rdma-ctl monitor --socket /path/to/node.sock --links
   ```
2. Launch both ranks with `-s cluster.transport=usb4-rdma` (see [Serve models](serving.md)) or `dubu cluster compose` with `DUBU_CLUSTER__TRANSPORT=usb4` and `USB4_SOCKET_DIR` set.
3. Restart both ranks together if a link drops or the split changes.

For heterogeneous 2-, 4-, and 8-node layer placement rules, see the [Device matrix](engine/device-matrix.md#2-multi-node-cluster-support-2-4-and-8-nodes).

See [Serve models](serving.md) · [Deploy appliance](deployment.md) · [Tested systems](systems.md) · [Install](setup.md).
