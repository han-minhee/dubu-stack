# Serve models

OpenAI-compatible local inference server for unified-memory hosts and multi-node clusters. `ComputePlan` sets batch caps, chunking, and KV fallback (`q8 -> q4`) automatically per device.

## Supported models and profiles

| Model | ID | Tiers | Offload | KV cache | Endpoints |
| --- | --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** | `qwen4-35b-a3b` | `20gb`, `42gb` | `ssd.offload=auto` (default) | `q8` | Chat, Responses, Realtime |
| **Gemma 4 31B** | `gemma-4-31b` | `20gb`, `28gb`, `42gb` | — | `q8`, `q4`, `k4v3`, `k4v2` | Chat |
| **Muse Glimmer 1.5** | `muse-glimmer-1-5` | `20gb`, `28gb`, `42gb` | — | `q8` | Chat |
| **NemoChonk-Nano-95B-A7B-Preview** | `nemochonk-nano-95b-a7b-preview` | `42gb`, `56gb`, `84gb` | — | `q8` | Chat |
| **NemoChonk-Flash-422B-A24B-Preview** | `nemochonk-flash-422b-a24b-preview` | `180gb`, `200gb-2node`, `400gb-4node`, `480gb` | — | `q8` | Chat |
| **DeepSeek V4.1 Flash** | `deepseek-4-1-flash` | `200gb-2node`, `400gb-4node`, `480gb` | `ssd.offload=auto` (default) | `q8` | Chat |
| **Ling-3.3-flash** | `ling-3-3-flash` | `200gb-2node` | — | `q8` | Chat |

Native `.dubu` weights for the `180gb` and `200gb-2node` NemoChonk Flash profiles are published in `dubu-stack/NemoChonk-Flash-422B-A24B-Preview-DUBU`. The registry also provides upstream GGUF options at `400gb-4node` and `480gb`.

## Local API

```sh
dubu serve                                                              # Router Mode (127.0.0.1:13828)
dubu serve /path/to/model.dubu --host 127.0.0.1 --port 13828            # direct file
dubu serve /path/to/qwen4-20gb.dubu                                     # SSD PLE tables (ssd.offload=auto by default)
dubu quantize /path/to/model.gguf -o ./model-28gb --size 28gb --recipe budget --block-ldlq
```

Send an OpenAI-compatible chat request:

```sh
curl http://127.0.0.1:13828/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}]}'
```

`qwen4-35b-a3b` also serves `/v1/responses` (SSE) and `GET /v1/realtime` (WebSocket). Admin controls live under `/admin/v1/*` (loopback-only unless `server.admin_key_file` is configured), with unauthenticated `/healthz`, `/readyz`, and `/metrics`.

## Enterprise telemetry & load benchmarking

- **Prefix-cache usage reporting:** `/v1/chat/completions`, `/v1/completions`, and `/v1/responses` (both sync and streaming SSE) report cached prompt tokens via `usage.prompt_tokens_details.cached_tokens` (and `usage.input_tokens_details.cached_tokens` on `/v1/responses`).
- **Prometheus metrics (`/metrics`, or `/metrics?format=json`):** exposes vLLM/SGLang-comparable per-model histograms and gauges including `dubu:time_to_first_token_seconds`, `dubu:time_per_output_token_seconds`, `dubu:inter_token_latency_seconds`, `dubu:e2e_request_latency_seconds`, `dubu:request_queue_time_seconds`, `dubu:request_prefill_time_seconds`, `dubu:request_decode_time_seconds`, `dubu:prefix_cache_hit_ratio`, `dubu:kv_cache_usage_ratio`, `dubu:num_requests_running`, `dubu:num_requests_waiting`, and `dubu:num_preemptions_total`.
- **OpenAI-compatible load generator (`scripts/bench_serving.py`):** stdlib-only Python 3 harness supporting `dubu-server`, vLLM, and SGLang across cold and shared-prefix concurrency sweeps:

```sh
python3 scripts/bench_serving.py \
  --base-url http://127.0.0.1:13828 \
  --model qwen4-35b-a3b \
  --concurrency 1,4,8,16,32,64 \
  --mode both --shared-prefix-ratio 0.80 \
  --prompt-words 360 --max-tokens 64
```

Measured on Strix Halo (`AMD Radeon 8060S Graphics`, ROCm HIP, `--kv-dtype q8`, `0` errors / `0` preemptions):

| Model | Workload | `C = 1` out tok/s | Peak out tok/s (`C`) | TTFT P50 (`C = 1` / peak `C`) | Cache Hit % | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen4-35b-a3b-20gb` (`--ctx 65536`) | Cold (`C = 1..64`) | `26.5` | **`51.9`** (`C = 64`, `1.96×`) | `798 ms` / `38.4 s` | `0.0%` | `17.56 GiB` |
| `gemma-4-31b-20gb` (`--ctx 32768`) | Cold (`C = 1..16`) | `5.4` | **`8.6`** (`C = 16`, `1.59×`) | `2,901 ms` / `41.9 s` | `0.0%` | `1.88 GiB` |
| `gemma-4-31b-20gb` (`--ctx 32768`) | 80% shared prefix (`C = 1..16`) | **`7.1`** | **`17.2`** (`C = 16`, `2.00×` vs cold) | **`1,391 ms`** / **`17.8 s`** (`−52%..−66%`) | **`75.4%`** | `1.88 GiB` |

## Chat reasoning

After setup, run `dubu serve <model> --reasoning` to enable reasoning by
default on a local chat worker. Set `DUBU_REASONING=1` for the same default.
Reasoning is off by default. Support depends on the model's chat template.

For a single `POST /v1/chat/completions` request, set
`"chat_template_kwargs":{"enable_thinking":true}`. An explicit boolean
takes precedence over `thinking` in the same object, then `reasoning_effort`,
then the worker default. Use `"reasoning_effort":"none"` or `"off"` to
disable reasoning. Read the answer from `content` and any separate reasoning
from `reasoning_content`.

## One gateway for multiple inference nodes

After first-run setup, save this example as `nodes.json` on the coordinator.
Use trusted worker origins. Each model ID must match the ID served by its worker.

```json
[
  {"url":"https://worker-a.example.org","models":["chat","embed"],"max_in_flight":2,"key_file":"worker-a.key"},
  {"url":"https://worker-b.example.org","models":["chat"],"max_in_flight":2,"key_file":"worker-b.key"}
]
```

Place each worker's bearer key in the indicated file beside the inventory.
Omit `key_file` only for workers that allow unauthenticated requests.
Save the following as `gateway.toml`. For text-only serving omit the media section.

```toml
# For unattended operation, set this after reviewing this profile.
setup_version = 1

[server]
host = "127.0.0.1"
port = 8080

[media]
enabled = true
comfy_url = "http://127.0.0.1:8188"
extra_comfy_urls = ["http://127.0.0.1:8189"]
state_dir = "./media-state"
max_active_jobs = 64
```

```sh
dubu -c gateway.toml cluster gateway nodes.json
# In another terminal
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

The coordinator runs `dubu_server::gateway::serve` without loading a local model.
For a network listener set `server.api_key_file`, terminate TLS and restrict worker
access to the coordinator. Client credentials stay at the gateway. Avoid routing
back to the gateway itself. Restart after changing the inventory.

- `GET /v1/models` combines the configured inventory with enabled media service listings.
  Replica counts describe configuration. `/healthz` checks gateway liveness.
- Authenticated `GET /readyz` probes each node's `/v1/models` with its worker
  key. Dubu workers honor `X-Dubu-Discovery: 1` by skipping cache statistics
  during discovery so generation can continue. The gateway reports eligible replicas per model and node capacity, current
  requests, attempts and failures. It returns 503 when any configured model
  lacks a confirmed replica. Workers without discovery can still accept POSTs.
  Check `/v1/media/health` separately for ComfyUI.
- Send a JSON body with an explicit `model` to `/v1/chat/completions`,
  `/v1/completions`, `/v1/responses` or `/v1/embeddings`.
  Replicas of an ID must implement the same operations. Keep conversation state
  in the client. Node-local response IDs and KV caches are not shared.
- Requests use composite cache- and load-aware scoring combining prefix-block affinity, local in-flight load, and worker-scraped KV usage (`kv_usage_ratio`) and queue depth (`queued_requests`) from `/metrics?format=json`, spilling prefix-hot traffic off KV-saturated replicas (`>= 92%` KV usage) before preemptions occur. A node's capacity covers all its models, including open streams. Saturation returns HTTP 429. A connection failure can try another replica; an upstream HTTP response or interrupted stream is never replayed. The read timeout follows `server.request_timeout_secs` (default 300). Repeated failures open a per-node circuit breaker with bounded exponential backoff (honoring explicit `Retry-After` headers when present) and single-probe half-open recovery. Gateway `/metrics` exports per-node `kv_usage_ratio`, `queue_depth`, `prefix_hit_ratio`, and `breaker_state`.
- For one model split across machines, register its cluster leader once.
  Keep rank workers behind the leader. Use independent leaders for replicas.
  Manage each worker directly for administrative and Realtime operations.

See [media workers](media/pipeline.md#multiple-comfyui-workers) for concurrent image and video jobs.

## Two hosts over USB4

DeepSeek V4.1 Flash (`200gb-2node`, 2× Linux Strix Halo, `usb4-rdma`):

```sh
# Rank 0
dubu -s cluster.mode=tp -s cluster.transport=usb4-rdma -s cluster.world_size=2 \
  -s cluster.rank=0 -s cluster.bootstrap=<HEAD_IP>:42100 \
  serve /path/to/rank0-of-2.dubu
# Rank 1
dubu -s cluster.mode=tp -s cluster.transport=usb4-rdma -s cluster.world_size=2 \
  -s cluster.rank=1 -s cluster.bootstrap=<HEAD_IP>:42100 \
  cluster worker /path/to/rank1-of-2.dubu
```

Mixed OS / auto split: replace `cluster.mode=tp` / `cluster.transport=usb4-rdma` with `cluster.mode=auto` / `cluster.transport=auto` / `cluster.layer_split=auto`. See [Multi-node USB4](usb4.md).

## Docker Compose (Linux)

```sh
dubu cluster init --dir ./dubu-deploy
docker build -t dubu:local -f deploy/docker/dubu.Dockerfile .
dubu cluster compose --dir deploy/compose --profile head up -d head
```

Set `cluster.profile` (`20gb`–`400gb-4node`) in `dubu.toml` and send `secrets/api_key` as a bearer token. See [Deploy appliance](deployment.md) and [deploy/examples/](../deploy/examples/).

Next: [Tested systems](systems.md) · [Formats](formats.md) · [Multi-node USB4](usb4.md) · [Why dubu-stack](why-dubu.md)
