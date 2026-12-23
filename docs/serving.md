# Serve models

OpenAI-compatible server for core generation models (`20gb`–`480gb` tiers).

| Model | ID | Tiers | Offload | KV cache | Endpoints |
| --- | --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** | `qwen4-35b-a3b` | `20gb`, `28gb`, `42gb` | `--ssd-offload ssd` | `q8` | Chat, Responses, Realtime |
| **Gemma 4 31B** | `gemma-4-31b` | `20gb`, `28gb`, `42gb` | — | `q8`, `q4`, `k4v3`, `k4v2` | Chat |
| **Mistral 5 Nano** | `mistral-5-nano` | `42gb`, `56gb`, `84gb` | — | `q8` | Chat |
| **Mistral 5 Flash** | `mistral-5-flash` | `180gb`, `200gb-2node`, `400gb-4node`, `480gb` | — | `q8` | Chat |
| **DeepSeek V4.1 Flash** | `deepseek-4-1-flash` | `200gb-2node`, `400gb-4node`, `480gb` | `--ssd-offload ssd` | `q8` | Chat |

## Local API

```sh
dubu serve                                                              # Router Mode (127.0.0.1:13828)
dubu serve /path/to/model.dubu --host 127.0.0.1 --port 13828            # direct file
dubu serve /path/to/qwen4-20gb.dubu -s ssd.mode=ssd                     # SSD PLE tables
dubu serve /path/to/model.dubu --engram-graft adapter.safetensors --engram-table engram-L1.dubu -s ssd.mode=ssd
dubu quantize -i /path/to/model.gguf -o ./model-28gb --size 28gb --recipe budget --block-ldlq
```

For post-hoc Layer-1 Engram grafts, pass `--engram-alpha 0.0` for exact parity bypass and `--engram-shuffle` for the shuffled-hash control.

`ComputePlan` sets batch caps, chunking, and KV fallback (`q8 -> q4`) automatically.

```sh
curl http://127.0.0.1:13828/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}]}'
```

`qwen4-35b-a3b` also serves `/v1/messages` (Anthropic), `/v1/responses` (SSE), and `GET /v1/realtime` (WebSocket). Admin controls live under `/admin/v1/*` (loopback-only unless `server.admin_key_file` is configured), with unauthenticated `/healthz`, `/readyz`, and `/metrics`.

## Two hosts over USB4

DeepSeek V4.1 Flash (`200gb-2node`, 2× Linux Strix Halo, `usb4-rdma`):

```sh
# Rank 0
dubu -s cluster.mode=tp -s cluster.transport=usb4-rdma -s cluster.world_size=2 \
  -s cluster.rank=0 -s cluster.bootstrap=<HEAD_IP>:42100 -s ssd.mode=ssd \
  serve /path/to/rank0-of-2.dubu
# Rank 1
dubu -s cluster.mode=tp -s cluster.transport=usb4-rdma -s cluster.world_size=2 \
  -s cluster.rank=1 -s cluster.bootstrap=<HEAD_IP>:42100 -s ssd.mode=ssd \
  cluster worker /path/to/rank1-of-2.dubu
```

Mixed OS / auto split: replace `cluster.mode=tp` / `cluster.transport=usb4-rdma` with `cluster.mode=auto` / `cluster.transport=auto` / `cluster.layer_split=auto`. See [Multi-node USB4](usb4.md).

## Docker Compose (Linux)

```sh
dubu init --mode appliance --dir ./dubu-deploy
docker build -t dubu:local -f deploy/docker/dubu.Dockerfile .
dubu cluster compose --dir deploy/compose --profile head up -d head
```

Set `cluster.profile` (`20gb`–`400gb-4node`) in `dubu.toml` and send `secrets/api_key` as a bearer token. See [deploy/examples/](../deploy/examples/).

Next: [Tested systems](systems.md) · [Formats](formats.md) · [Multi-node USB4](usb4.md) · [Why Dubu](why-dubu.md)
