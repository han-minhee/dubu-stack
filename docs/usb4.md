# Run one model on two hosts

Dubu splits a model at a layer boundary. Rank 0 serves the API and runs the first layers. Rank 1 runs the remaining layers. Each rank keeps its own weights and KV cache in its host's memory. Activations cross the cable via the local `usb4-rdma` daemons. A separate private TCP connection exchanges rank information and carries control traffic.

In the transport project's two-host Strix Halo test, the median half-round-trip
time for a 64-byte message was 6.7 µs over dual USB4 and 34.9 µs over 10 GbE TCP.
Use paired model runs to measure the effect on inference. [Transport benchmark](https://github.com/han-minhee/usb4-rdma/blob/main/benchmarks/README.md#host-rdma-and-10-gbe-tcp)

## Before you start

Use two supported Linux hosts with a direct USB4 cable. Follow the [usb4-rdma quickstart](https://github.com/han-minhee/usb4-rdma/blob/main/docs/QUICKSTART.md) to start one daemon per host using the revision in [the deployment pins](../deploy/pins.env). Run `usb4-rdma-ctl monitor --socket /path/to/node.sock --links` on both hosts. Confirm that the daemons report the intended live link.

Use a private network for bootstrap. Restrict it to the two hosts. Use an isolated Compose project and leave the API on loopback for the first run.

## Run the two-rank smoke

1. Follow [the deployment guide](deployment.md) on rank 0 using [the two-node Qwen catalog](../deploy/examples/qwen3-2-node.json). Set `NODE_GIB_LIST` to the measured head and worker capacities in GiB, in that order.
2. On both hosts set `DUBU_RPC_TRANSPORT=usb4`, `DUBU_CLUSTER_BOOTSTRAP` to the head's private IPv4 socket address, `DUBU_CLUSTER_LAYER_SPLIT=14,14`, `DUBU_CLUSTER_CONTEXT=2048`, and `DUBU_CLUSTER_KV=q8_0`. Set `DUBU_CLUSTER_SHA256` to the checksum from [the quickstart](quickstart.md). Set `USB4_SOCKET_DIR` to the local directory containing `node.sock`.
3. On rank 1, set `DUBU_WORKER_MODELS_DIR` to the directory with the pinned Qwen GGUF and `DUBU_WORKER_MODEL_PATH=/models/Qwen3-0.6B-Q8_0.gguf`. Set the same image on both hosts. Start `dubu-deploy compose --root deploy/compose --profile worker up -d worker` on rank 1 and promptly start `dubu-deploy compose --root deploy/compose --profile head up -d head` on rank 0.
4. Send an authenticated chat request with model ID `qwen3-600m`. Compare link counters before and after the request. Check that both ranks report the intended transport. Use the same model and settings with `DUBU_RPC_TRANSPORT=tcp` for a control run.

If the worker is missing, the head cannot complete startup. If a link or rank fails during generation, check both daemons and restart both ranks together. To change the model or layer split, stop both ranks and update their settings before starting again.
