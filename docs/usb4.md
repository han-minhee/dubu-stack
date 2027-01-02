# Multi-node USB4

Split one model across machines linked by USB4 or Thunderbolt using **`usb4-ip`** (Windows/macOS/Linux), **`windows-nd2`** (Windows 11 [`windows-usb4-rdma`](windows-usb4-rdma.md)), or **`usb4-rdma`** (Linux, lower latency).

## Mixed OS (`usb4-ip`)

1. Connect the cable and run `dubu doctor`.
2. Start both ranks (`auto` detects the link and balances layers):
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

1. Start `usb4-rdmad` on both hosts ([docs](https://han-minhee.github.io/usb4-rdma/) · [quickstart](https://github.com/han-minhee/usb4-rdma/blob/main/docs/QUICKSTART.md)) and verify:
   ```sh
   usb4-rdma-ctl monitor --socket /path/to/node.sock --links
   ```
2. Launch with `-s cluster.transport=usb4-rdma` (see [Serve models](serving.md)) or Compose with `DUBU_CLUSTER__TRANSPORT=usb4` and `USB4_SOCKET_DIR`.
3. Restart both ranks together if a link drops or the split changes.

### Shared-PPT APU & Spin-Budget Tuning (Strix Halo)

On dual Strix Halo APUs (`85W` / `85W`, no OS fan/PWM control), leave CPU `boost=0`, `scaling_governor=powersave`, and GPU `dpm=auto` so RDMA polling does not starve shared-PPT prefill (`mistral-5-flash-200gb` `cold C=1`: `5.5 → 14.2 tok/s`, TTFT `8,725 → 1,541 ms`, `87.0 → 68.2°C`; `ling-3.3-flash-200gb`: `3.4 → 9.3 tok/s`, TTFT `14,148 → 2,282 ms`, `93.5 → 68.2°C`). Setting `DUBU_USB4_SPIN_US=2000` (now the default) avoids sleep backoff inside active collectives (`P2P 8 KiB`: `328.1 → 19.3 µs` `17.0×`, `16 KiB`: `12.0×`, `256 KiB`: `4.04×`, raw bidir `4 MiB`: `+18%`, `AllReduce 3 MiB`: `+11%`) while preserving idle-thermal savings.

See [Device matrix](engine/device-matrix.md#2-multi-node-cluster-support-2-4-and-8-nodes) for 2-, 4-, and 8-node placement.

[Serve models](serving.md) · [Deploy appliance](deployment.md) · [Tested systems](systems.md) · [Install](setup.md)
