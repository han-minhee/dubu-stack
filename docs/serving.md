# Serve models

Dubu serves four core models through an OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/models`, and `/v1/embeddings`). All four use size-only profile tiers (`20gb`–`480gb`).

| Model | ID | Recommended tiers | Notes |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | `qwen4-35b-a3b` | `20gb`, `28gb` (`.dubu`), `42gb` (`Q8_0`) | Pass `--ssd-offload ssd` for lazy PLE tables; supports `/v1/responses` and `/v1/realtime` |
| Gemma 4 31B | `gemma-4-31b` | `20gb`, `28gb` (`.dubu` or `Q4_K_M`), `42gb` (`Q8_0`) | Supports `q8`, `q4`, `k4v3`, and `k4v2` rotated KV cache |
| Mistral 5 Nano (95B-A7B) | `mistral-5-nano` | `42gb`, `56gb` (`.dubu`), `84gb` (`MXFP4`) | Uses `q8` KV cache; single-node on 64–128 GiB Strix Halo |
| DeepSeek V4.1 Flash (1214) | `deepseek-4-1-flash` | `200gb-2node` (TP=2 `.dubu` + SSD Engram), `400gb-4node` / `480gb` (GGUF) | Verified on 2× Strix Halo over `usb4-rdma` with `--ssd-offload ssd` |

## 1. Local OpenAI-compatible server

Start your configured default model:

```sh
dubu up
```

Or serve any `.dubu` or `.gguf` file directly:

```sh
# Gemma 4 31B or Mistral 5 Nano
dubu serve -m /path/to/model.dubu --host 127.0.0.1 --port 8080

# Qwen4-35B-A3B with SSD table offload
dubu serve -m /path/to/qwen4-20gb.dubu --ssd-offload ssd --host 127.0.0.1 --port 8080
```

To build a size-tiered `.dubu` container from a local upstream checkpoint:

```sh
dubu quantize -i /path/to/model.gguf -o ./model-28gb --size 28gb --recipe budget --block-ldlq
```

`PlatformComputePlan` automatically chooses microbatch caps, tensor chunking (for >1 GiB tensors on `wgpu`), sync cadence, and KV step-down (`q8 -> q4` on Adreno X2-90) without manual flags. You can override the KV format explicitly with `--kv-dtype q4` (or `k4v3` / `k4v2` on Gemma 4 31B).

### Test the server

```sh
curl http://127.0.0.1:8080/v1/models

curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Explain unified memory in one sentence."}]
  }'
```

For `qwen4-35b-a3b`, `/v1/responses` (SSE) and `GET /v1/realtime` (WebSocket) are enabled on the same server.

## 2. Multi-node serving over USB4

Use `dubu serve` on rank 0 and `dubu worker` on rank 1. For **DeepSeek V4.1 Flash (`200gb-2node`, TP=2)** on 2× Linux Strix Halo with `usb4-rdma` and SSD-offloaded Engram:

```sh
# Rank 0 (head)
dubu serve -m /path/to/rank0-of-2.dubu \
  --dist-mode tp --transport usb4-rdma --ssd-offload ssd \
  --world-size 2 --rank 0 --bootstrap <HEAD_IP>:42100

# Rank 1 (worker)
dubu worker -m /path/to/rank1-of-2.dubu \
  --dist-mode tp --transport usb4-rdma --ssd-offload ssd \
  --world-size 2 --rank 1 --bootstrap <HEAD_IP>:42100
```

For mixed OSes or automatic layer splitting over USB4 cables (Windows USB4NET, macOS Thunderbolt Bridge, Linux `thunderbolt-net`), use auto mode:

```sh
# Rank 0
dubu serve -m /path/to/model.gguf \
  --dist-mode auto --transport auto --layer-split auto \
  --world-size 2 --rank 0 --bootstrap <HEAD_IP>:42100

# Rank 1
dubu worker -m /path/to/model.gguf \
  --dist-mode auto --transport auto --layer-split auto \
  --world-size 2 --rank 1 --bootstrap <HEAD_IP>:42100
```

See [Multi-node USB4](usb4.md) for link checks, firewall notes, and `usb4-rdma` setup.

## 3. Linux Docker Compose server

On a Linux Strix Halo host with Docker Compose:

```sh
dubu init --mode appliance --dir ./dubu-appliance
```

This creates `secrets/api_key`, `secrets/model.json`, `.env`, and `head-cache/`. Set `DUBU_PROFILE` to the memory tier matching your system (`20gb`, `28gb`, `42gb`, `56gb`, `84gb`, `200gb-2node`, or `400gb-4node`), then build and start the server:

```sh
docker build -t dubu:local -f deploy/docker/appliance.Dockerfile .
cargo build --locked --release -p dubu-appliance --bin dubu-deploy
./target/release/dubu-deploy compose --root deploy/compose --profile head up -d head
```

Pass the contents of `secrets/api_key` as a bearer token when calling `GET /v1/models` and `POST /v1/chat/completions`.

Next: [Tested systems](systems.md) · [Multi-node USB4](usb4.md) · [Why Dubu](why-dubu.md)
