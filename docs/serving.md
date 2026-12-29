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
dubu quantize /path/to/model.gguf -o ./model-28gb --size 28gb --recipe dynamic-hq --block-ldlq
```

Send an OpenAI-compatible chat request:

```sh
curl http://127.0.0.1:13828/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}]}'
```

`qwen4-35b-a3b` also serves `/v1/responses` (SSE) and `GET /v1/realtime` (WebSocket). Admin controls live under `/admin/v1/*` (loopback-only unless `server.admin_key_file` is configured), with unauthenticated `/healthz`, `/readyz`, and `/metrics`.

## Enterprise telemetry, lifecycle & load benchmarking

- **Prefix-cache usage & streaming controls:** `/v1/chat/completions`, `/v1/completions`, and `/v1/responses` (both sync and streaming SSE) report cached prompt tokens via `usage.prompt_tokens_details.cached_tokens` (and `usage.input_tokens_details.cached_tokens` on `/v1/responses`), honor `stream_options.include_usage` (`true`/`false`), accept OpenAI `prompt_cache_key` for sticky gateway prefix routing, coalesce buffered SSE token bursts with zero idle latency penalty, and emit explicit 15 s SSE keepalive comments (`: keepalive`) to hold reverse proxies open during long prefills.
- **Decoupled concurrency & prefill chunk defaults:** `DubuConfig::for_hardware()` scales `server.max_concurrent_requests` automatically by host RAM tier (`<= 24 GiB → 8`, `< 64 GiB → 16`, `< 96 GiB → 32`, `>= 96 GiB → 64`; `ServerStackConfig::default()` = `16`) while keeping `engine.max_batch` (prefill scratch token capacity, e.g. `512` on high-throughput GPUs) independent. Tune HTTP concurrency with `-s server.max_concurrent_requests=<N>` rather than lowering `engine.max_batch` so `ContinuousBatcher` preserves full `512`-token prefill chunks alongside up to `64` concurrent decode slots.
- **Bounded admission queue & graceful SIGTERM/SIGINT drain:** concurrency and KV-page permits are released before emitting the final SSE `[DONE]` frame, and transient bursts above `server.max_concurrent_requests` wait in a bounded admission queue (configurable via `DUBU_SERVER_QUEUE_WAIT_MS`, default up to `30 s` for multi-slot servers) instead of returning spurious `503`/`429` rejections. On shutdown signal, both single-node `dubu serve` and the multi-node gateway wake queued waiters immediately, keep `/healthz` returning `200 OK`, flip `/readyz` and new inference requests immediately to `503 Service Unavailable` with `Retry-After: 5`, and wait up to 30 s for in-flight requests to complete before tearing down workers.
- **Prometheus metrics (`/metrics`, or `/metrics?format=json`):** exposes vLLM/SGLang-comparable per-model histograms and gauges including `dubu:time_to_first_token_seconds`, `dubu:time_per_output_token_seconds`, `dubu:inter_token_latency_seconds`, `dubu:e2e_request_latency_seconds`, `dubu:request_queue_time_seconds`, `dubu:request_prefill_time_seconds`, `dubu:request_decode_time_seconds`, `dubu:prefix_cache_hit_ratio`, `dubu:kv_cache_usage_ratio`, `dubu:num_requests_running`, `dubu:num_requests_waiting`, `dubu:admission_queue_waiting`, `dubu:requests_queued_total`, `dubu:num_preemptions_total`, `dubu:npu_gemm_ops_offloaded_total`, `dubu:npu_concurrent_branch_ops_total`, `dubu:npu_measured_gflops`, `dubu:npu_fallback_total`, `dubu:server_draining`, and `dubu:gateway_draining`.
- **OpenAI-compatible load generator (`scripts/bench_serving.py`):** stdlib-only Python 3 harness supporting `dubu-server`, `llama-server`, vLLM, and SGLang across cold and shared-prefix concurrency sweeps (with optional `--prompt-cache-key`):

```sh
python3 scripts/bench_serving.py \
  --base-url http://127.0.0.1:13828 \
  --model qwen4-35b-a3b \
  --concurrency 1,4,8,16,32,64 \
  --mode both --shared-prefix-ratio 0.80 \
  --prompt-cache-key bench-shared \
  --prompt-words 360 --max-tokens 64
```

Measured on Strix Halo (`AMD Radeon 8060S Graphics`, ROCm HIP, `--kv-dtype q8`, `0` errors / `0` preemptions):

| Model | Workload | `C = 1` out tok/s | Peak out tok/s (`C`) | TTFT P50 (`C = 1` / peak `C`) | Cache Hit % | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen4-35b-a3b-20gb` (`--ctx 65536`) | Cold (`C = 1..64`, 360w) | `26.5` | **`51.9`** (`C = 64`, `1.96×`) | `798 ms` / `38.4 s` | `0.0%` | `17.56 GiB` |
| `qwen4-35b-a3b-20gb` (`--ctx 65536`) | 85% shared prefix (`C = 1..8`, ~3k tok) | **`15.3`** (`2.10×` vs cold `7.3`) | **`17.6`** (`C = 8`, `2.12×` vs cold `8.3`) | **`1,431 ms`** / **`10.5 s`** (`−62%..−49%`) | **`74.0%`** | `15.96 GiB` |
| `gemma-4-31b-20gb` (`--ctx 32768`) | Cold (`C = 1..16`, 360w) | `5.4` | **`8.6`** (`C = 16`, `1.59×`) | `2,901 ms` / `41.9 s` | `0.0%` | `1.88 GiB` |
| `gemma-4-31b-20gb` (`--ctx 32768`) | 80% shared prefix (`C = 1..16`, 360w) | **`7.1`** | **`17.2`** (`C = 16`, `2.00×` vs cold) | **`1,391 ms`** / **`17.8 s`** (`−52%..−66%`) | **`75.4%`** | `1.88 GiB` |

Head-to-head on the same `gemma-4-31B-it-Q4_K_M.gguf` (`--ctx 32768`, `kv=q8`, `360w` prompts, `max_tokens=32`, Strix Halo ROCm HIP; `llama-server -np 16 -c 32768 -fa on -ctk q8_0 -ctv q8_0 -cb --cache-prompt`):

| Workload (`C`) | `dubu-server` Out tok/s | `llama-server` Out tok/s | `dubu-server` TTFT P50 | `llama-server` TTFT P50 | Cache Hit (`dubu` / `llama`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold (`C = 1` / `C = 4`) | **`6.0`** / **`9.6`** | `5.7` / `9.3` | **`2.38 s`** / **`9.57 s`** | `2.92 s` / `9.75 s` | `0.0%` / `0.0%` |
| Cold (`C = 8` / `C = 16`) | `9.2` / `9.4` | **`10.5`** / **`11.7`** | **`19.16 s`** / **`35.54 s`** | `19.81 s` / `38.60 s` | `0.0%` / `0.0–1.5%` |
| 80% shared prefix (`C = 1` / `C = 4`) | **`7.9`** / **`19.4`** (`1.92×`) | `7.7` / `10.1` | **`1.00 s`** / **`2.84 s`** (`3.07×`) | `1.45 s` / `8.71 s` | **`75.6%`** / `75.5–19.8%` |
| 80% shared prefix (`C = 8` / `C = 16`) | **`16.9`** / `18.2` | `16.3` / **`22.9`** (`11.7` unified) | **`6.13 s`** / **`12.68 s`** (`1.37×`) | `11.32 s` / `17.37 s` (`35.76 s` unified) | **`75.4%`** / `56.8–70.5%` |

Steady host RSS during the sweep: **`0.64 GiB`** (`2.06 GiB` peak) on `dubu-server` vs **`12.33 GiB`** (`8.24 GiB` with `--kv-unified`) on `llama-server`. `llama-server` disables cross-slot prompt sharing on sliding-window models unless `--swa-full` is passed, whereas `dubu-server`'s `RadixPrefixIndex` shares prefix blocks automatically across concurrent requests.

Head-to-head on identical GCP NVIDIA L4 (`23034 MiB`, `sm_89`, CUDA `12.9`, `Qwen2.5-7B-Instruct`, `380w` prompts, `max_tokens=64`, `temperature=0.0`):

- **Cold start & VRAM:** `dubu serve` (`Q4_K_M`, `--kv-dtype q8 --ctx 40960`) ready in **`25 s`** (`7.21 GiB` peak VRAM) vs `vLLM 0.36.0` (`BF16`, `155 s`, `19.43 GiB`) and `SGLang 1.0.1` (`BF16`, `188 s`, `21.62 GiB`) — **`6.2×–7.5×` faster cold start** and **`2.7×–3.0×` less VRAM**.

| Mode | `C` | `dubu` (`Q4_K_M`) Out tok/s (TTFT / ITL P50 ms, Hit%) | `vLLM 0.36.0` (`BF16`) Out tok/s (TTFT / ITL P50 ms) | `SGLang 1.0.1` (`BF16`) Out tok/s (TTFT / ITL P50 ms) |
| --- | ---: | --- | --- | --- |
| Cold | `1` | **`27.9`** (`389` / **`32.9`**, `0.0%`) | `17.2` (`156` / `56.5`) | `17.1` (`160` / `56.5`) |
| Cold | `4` | **`65.4`** (`ITL 39.2`, `0.0%`) | `60.5` | `60.2` |
| Cold | `8` | `78.2` (**`ITL 54.6–56.5`**) | `ITL 58.7–59.2` | `ITL 58.7–59.2` |
| Cold | `16` / `32` / `64` | `89.5` / `99.8` / `108.1` | `172.1` / `240.9` / `305.4` | `173.3` / `247.5` / `322.1` |
| 80% shared prefix | `1` | **`28.5`** (**`74.5%`**) | `17.5` (`89` / `56.6`) | `17.6` (`83` / `56.5`) |
| 80% shared prefix | `4` | **`85.6`** (`ITL 40.2`, **`74.4–74.5%`**) | `64.6` (`ITL 58.1`) | `65.9` (`ITL 58.1`) |
| 80% shared prefix | `8` | `114.1` (**lower ITL**) | — | — |
| 80% shared prefix | `16` / `32` / `64` | `143.8` / `151.6` / `155.4` (**`74.4–74.5%`**) | `220.9` / `357.0` / `533.5` | `234.1` / `390.6` / `609.8` |

`dubu` leads interactive `C = 1` (`+62%`), `C = 4` (`+8%` cold / `+30–33%` shared), `C = 8` ITL, cold start (`6.2×–7.5×`), and VRAM footprint (`2.7×–3.0×` less), while high-batch CUDA throughput (`C = 16..64`) remains an active optimization target against `vLLM`/`SGLang`'s BF16 FlashInfer + batched CUDA Graph stack.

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
- Requests use composite cache- and load-aware scoring combining explicit `prompt_cache_key` sticky affinity, prefix-block affinity, local in-flight load, and worker-scraped KV usage (`kv_usage_ratio`) and queue depth (`queued_requests`) from `/metrics?format=json`, spilling prefix-hot traffic off KV-saturated replicas (`>= 92%` KV usage) before preemptions occur. A node's capacity covers all its models, including open streams. Saturation returns HTTP 429; during graceful SIGTERM/SIGINT drain `/healthz` stays `200 OK` while `/readyz` and new requests return `503` with `Retry-After: 5`. A connection failure can try another replica; an upstream HTTP response or interrupted stream is never replayed. The read timeout follows `server.request_timeout_secs` (default 300). Repeated failures open a per-node circuit breaker with bounded exponential backoff (honoring explicit `Retry-After` headers when present) and single-probe half-open recovery. Gateway `/metrics` exports per-node `kv_usage_ratio`, `queue_depth`, `prefix_hit_ratio`, `breaker_state`, and `dubu:gateway_draining`.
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
