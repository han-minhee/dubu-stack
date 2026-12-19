# Multi-node USB4

Dubu runs one model across two machines connected by a USB4 or Thunderbolt cable using **`usb4-ip`** (Windows/macOS/Linux) or **`usb4-rdma`** (Linux).

## Windows + macOS (`usb4-ip`)

1. Connect the cable and check links:
   ```sh
   dubu ops net-check
   ```
2. Start rank 0 and rank 1 (auto mode detects the USB4 link and balances layers):
   ```sh
   # Rank 0
   dubu serve -m model.gguf --dist-mode auto --transport auto --layer-split auto \
     --world-size 2 --rank 0 --bootstrap <HEAD_IP>:42100
   # Rank 1
   dubu worker -m model.gguf --dist-mode auto --transport auto --layer-split auto \
     --world-size 2 --rank 1 --bootstrap <HEAD_IP>:42100
   ```
   *(If Windows Firewall blocks inbound on a Public network, host rank 0 on macOS or bootstrap over LAN.)*

## Linux (`usb4-rdma`)

1. Start `usb4-rdmad` on both hosts ([usb4-rdma quickstart](https://github.com/han-minhee/usb4-rdma/blob/main/docs/QUICKSTART.md)) and check the link:
   ```sh
   usb4-rdma-ctl monitor --socket /path/to/node.sock --links
   ```
2. Launch both ranks with `--transport usb4-rdma` (see [Serve models](serving.md)) or `dubu-deploy` with `DUBU_RPC_TRANSPORT=usb4` and `USB4_SOCKET_DIR` set.
3. Restart both ranks together if a link drops or the split changes.

See [Serve models](serving.md) · [Tested systems](systems.md) · [Install](setup.md).
