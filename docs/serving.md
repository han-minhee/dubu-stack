# Serve models

OpenAI-compatible server for four core models (`20gb`–`480gb` tiers).

| Model | ID | Tiers | Notes |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | `qwen4-35b-a3b` | `20gb`, `28gb` (`.dubu`), `42gb` (`Q8_0`) | `--ssd-offload ssd`; `/v1/responses`, `/v1/realtime` |
| Gemma 4 31B | `gemma-4-31b` | `20gb`, `28gb` (`.dubu`/`Q4_K_M`), `42gb` (`Q8_0`) | KV: `q8`, `q4`, `k4v3`, `k4v2` |
| Mistral 5 Nano | `mistral-5-nano` | `42gb`, `56gb` (`.dubu`), `84gb` (`MXFP4`) | `q8` KV, 1-node Strix Halo |
| DeepSeek V4.1 Flash | `deepseek-4-1-flash` | `200gb-2node` (`.dubu`), `400gb-4node`/`480gb` | 2× Strix Halo TP=2, `--ssd-offload ssd` |

## Local API

```sh
dubu up                                                                # default model
dubu serve -m /path/to/model.dubu --host 127.0.0.1 --port 8080         # direct file
dubu serve -m /path/to/qwen4-20gb.dubu --ssd-offload ssd               # SSD PLE tables
dubu quantize -i /path/to/model.gguf -o ./model-28gb --size 28gb --recipe budget --block-ldlq
```

`PlatformComputePlan` sets batch caps, chunking, and KV fallback (`q8 -> q4`) automatically.

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}]}'
```

`qwen4-35b-a3b` also serves `/v1/responses` (SSE) and `GET /v1/realtime` (WebSocket).

## Two hosts over USB4

DeepSeek V4.1 Flash (`200gb-2node`, 2× Linux Strix Halo, `usb4-rdma`):

```sh
# Rank 0
dubu serve -m /path/to/rank0-of-2.dubu --dist-mode tp --transport usb4-rdma \
  --ssd-offload ssd --world-size 2 --rank 0 --bootstrap <HEAD_IP>:42100
# Rank 1
dubu worker -m /path/to/rank1-of-2.dubu --dist-mode tp --transport usb4-rdma \
  --ssd-offload ssd --world-size 2 --rank 1 --bootstrap <HEAD_IP>:42100
```

Mixed OS / auto split: replace `--dist-mode tp --transport usb4-rdma` with `--dist-mode auto --transport auto --layer-split auto`. See [Multi-node USB4](usb4.md).

## Docker Compose (Linux)

```sh
dubu init --mode appliance --dir ./dubu-appliance
docker build -t dubu:local -f deploy/docker/appliance.Dockerfile .
cargo build --locked --release -p dubu-appliance --bin dubu-deploy
./target/release/dubu-deploy compose --root deploy/compose --profile head up -d head
```

Set `DUBU_PROFILE` (`20gb`–`400gb-4node`) and send `secrets/api_key` as a bearer token.

Next: [Tested systems](systems.md) · [Formats](formats.md) · [Multi-node USB4](usb4.md) · [Why Dubu](why-dubu.md)
