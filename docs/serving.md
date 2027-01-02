# Serve models

OpenAI-compatible server for unified-memory hosts and clusters. Batch caps, chunking, and KV step-down (`q8 -> q4`) adapt automatically per device.

## Supported models and profiles

| Model | ID | Tiers | Offload | KV cache | Endpoints |
| --- | --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** | `qwen4-35b-a3b` | `20gb`, `42gb` | `ssd.offload=auto` | `q8` | Chat, Responses, Realtime |
| **Gemma 4 31B** | `gemma-4-31b` | `20gb`, `28gb`, `42gb` | — | `q8`, `q4`, `k4v3`, `k4v2` | Chat |
| **Muse Glimmer 1.5** | `muse-glimmer-1-5` | `20gb`, `28gb`, `42gb` | — | `q8` | Chat |
| **NemoChonk-Nano-95B-A7B-Preview** | `nemochonk-nano-95b-a7b-preview` | `42gb`, `56gb`, `84gb` | — | `q8` | Chat |
| **NemoChonk-Flash-422B-A24B-Preview** | `nemochonk-flash-422b-a24b-preview` | `180gb`, `200gb-2node`, `400gb-4node`, `480gb` | — | `q8` | Chat |
| **DeepSeek V4.1 Flash** | `deepseek-4-1-flash` | `200gb-2node`, `400gb-4node`, `480gb` | `ssd.offload=auto` | `q8` | Chat |
| **Hy4.1-flash** | `hy4-1-flash` | `84gb` | `ssd.offload=auto` | `q8` | Chat |
| **Ling-3.3-flash** | `ling-3-3-flash` | `200gb-2node` | — | `q8` | Chat |

Native `.dubu` weights for NemoChonk Flash (`180gb`, `200gb-2node`) live in `dubu-stack/NemoChonk-Flash-422B-A24B-Preview-DUBU`; GGUF options exist at `400gb-4node` and `480gb`.

## Local API

```sh
dubu serve                                                    # Router Mode (127.0.0.1:13828)
dubu serve /path/to/model.dubu --host 127.0.0.1 --port 13828  # direct file
dubu serve /path/to/qwen4-20gb.dubu                           # SSD PLE (ssd.offload=auto)
dubu quantize /path/to/model.gguf -o ./model-28gb --size 28gb --recipe dynamic-hq --block-ldlq
```

```sh
curl http://127.0.0.1:13828/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}]}'
```

`qwen4-35b-a3b` also serves `/v1/responses` (SSE) and `GET /v1/realtime` (WebSocket). Admin routes live at `/admin/v1/*` (loopback-only unless `server.admin_key_file` is set). `/healthz`, `/readyz`, `/metrics`, and `/v1/openapi.json` are unauthenticated. `dubu-server` is strictly headless (`/` returns a JSON service descriptor with endpoint index and `quant_codecs`); use [`dubu-kimchi`](https://github.com/han-minhee/dubu-kimchi) (`dubu-kimchi serve`) for the full unified WebUI (Agent, Media, Realtime Voice, 3D Studio, and Stack control).

### Compatibility APIs, OpenAPI & CORS

- **Anthropic Messages API:** `POST /v1/messages` and `POST /v1/messages/count_tokens` support `system`, `thinking`, `tool_use`/`tool_result` history, and named SSE events (`message_start`, `message_delta`, `message_stop`), accepting either `Authorization: Bearer <key>` or `x-api-key`. Point Claude Code at a local server with:

  ```sh
  ANTHROPIC_BASE_URL=http://127.0.0.1:13828 claude
  ```

  Set `ANTHROPIC_API_KEY` when `server.api_key_file` is configured.
- **Ollama discovery (read-only):** `GET /api/version`, `GET /api/tags`, `GET /api/ps` (currently loaded slots only), and `POST /api/show` expose registered model metadata for Ollama- and OpenWebUI-compatible clients.
- **OpenAPI 3.1:** `GET /v1/openapi.json` serves the live self-describing OpenAPI 3.1 schema covering OpenAI, Anthropic, Ollama discovery, utility, media/ComfyUI, and admin routes.
- **CORS:** Configured via `server.cors_origins` / `DUBU_SERVER__CORS_ORIGINS` (comma-separated). When empty, defaults safely to loopback development origins (`localhost`, `127.0.0.1`, `[::1]`). Explicit origins echo verbatim (case-insensitive) and `*` returns a wildcard without credentials; preflight `OPTIONS` returns `204` without bypassing auth on API routes.
- **ComfyUI / media discovery:** `GET /v1/media/models` and `GET /v1/media/workflows` advertise `comfy_quant` schema v1 metadata (`int8_tensorwise`, `float8_e4m3fn`, `svdquant_w4a4`). `POST /v1/media/comfyui/prompt` validates a raw ComfyUI workflow graph (`prompt` object with non-empty `class_type` per node, optional `client_id` `<= 128` chars and `priority` `<= 64` chars defaulting to `"P2_comfyui"`), runs the admission gate and concurrency limit, forwards to ComfyUI `POST /prompt`, and returns `202` with `prompt_id` and `status: "queued"` (or `503` `comfy_not_configured` when no ComfyUI upstream is configured).

## Telemetry, lifecycle & load benchmarks

- **Prefix caching & SSE:** `/v1/chat/completions`, `/v1/completions`, and `/v1/responses` report cached prompt tokens (`cached_tokens`), honor `stream_options.include_usage` and `prompt_cache_key`, and send 15 s `: keepalive` comments during long prefills.
- **Concurrency:** `server.max_concurrent_requests` scales by RAM tier (`8/16/32/64/64`, default `16`) independently of `engine.max_batch` (prefill scratch cap). Override with `-s server.max_concurrent_requests=<N>`. *(Avoid shrinking `engine.max_batch` below `64` on MoE models — `dubu serve` logs a warning because `prefill_chunk_size` tracks `engine.max_batch.clamp(1, 512)`.)*
- **Admission & drain:** Bursts above capacity wait in a bounded queue (`DUBU_SERVER_QUEUE_WAIT_MS`, up to `30 s`). On `SIGTERM`/`SIGINT`, `/healthz` stays `200`, `/readyz` and new requests return `503` with `Retry-After: 5`, and in-flight requests drain for up to `30 s`.
- **Metrics (`/metrics` or `/metrics?format=json`):** Exports `dubu:time_to_first_token_seconds`, `dubu:time_per_output_token_seconds`, `dubu:inter_token_latency_seconds`, `dubu:e2e_request_latency_seconds`, `dubu:request_queue_time_seconds`, `dubu:request_prefill_time_seconds`, `dubu:request_decode_time_seconds`, `dubu:prefix_cache_hit_ratio`, `dubu:kv_cache_usage_ratio`, `dubu:num_requests_running`, `dubu:num_requests_waiting`, `dubu:admission_queue_waiting`, `dubu:requests_queued_total`, `dubu:num_preemptions_total`, `dubu:npu_*`, `dubu:server_draining`, and `dubu:gateway_draining`.
- **Load generator:**

```sh
python3 scripts/bench_serving.py \
  --base-url http://127.0.0.1:13828 \
  --model qwen4-35b-a3b \
  --concurrency 1,4,8,16,32,64 \
  --mode both --shared-prefix-ratio 0.80 \
  --prompt-cache-key bench-shared \
  --prompt-words 360 --max-tokens 64
```

Strix Halo (`AMD Radeon 8060S`, ROCm HIP, `kv=q8`, `0` errors / `0` preemptions):

| Model | Workload | `C = 1` out tok/s | Peak out tok/s (`C`) | TTFT P50 (`C = 1` / peak `C`) | Cache Hit | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen4-35b-a3b-20gb` (`--ctx 65536`) | Cold (`C = 1..64`, 360w) | `26.5` (`42.8` `mb=512` @ `85W`) | **`51.9`** (`C = 64`, `1.96×`) | `798 ms` (`572 ms` `mb=512`) / `38.4 s` | `0.0%` | `17.56 GiB` |
| `qwen4-35b-a3b-20gb` (Pass C, `85W`, `mb=512`) | 80% shared (`C = 1` / `C = 4`) | **`47.0`** | **`58.8`** (`C = 4`, **`+67.0%`**) | **`384.8 ms`** / **`1,370 ms`** | **`66.2–66.4%`** | — |
| `qwen4-35b-a3b-20gb` (`--ctx 65536`) | 85% shared (`C = 1..8`, ~3k tok) | **`15.3`** (`2.10×`) | **`17.6`** (`C = 8`, `2.12×`) | **`1,431 ms`** / **`10.5 s`** | **`74.0%`** | `15.96 GiB` |
| `gemma-4-31b-20gb` (`--ctx 32768`) | Cold (`C = 1..16`, 360w) | `5.4` | **`8.6`** (`C = 16`, `1.59×`) | `2,901 ms` / `41.9 s` | `0.0%` | `1.88 GiB` |
| `gemma-4-31b-20gb` (`--ctx 32768`) | 80% shared (`C = 1..16`, 360w) | **`7.1`** | **`17.2`** (`C = 16`, `2.00×`) | **`1,391 ms`** / **`17.8 s`** | **`75.4%`** | `1.88 GiB` |
| `gemma-4-31b-q4km` (`85W`) | 80% shared (`C = 64`) | — | **`35.7`** (`3.28×`) | — | — | — |

Same `gemma-4-31B-it-Q4_K_M.gguf` (`--ctx 32768`, `kv=q8`, `360w`, `max_tokens=32`, Strix Halo HIP vs `llama-server -np 16 -c 32768 -fa on -ctk q8_0 -ctv q8_0 -cb --cache-prompt`):

| Workload (`C`) | `dubu` tok/s | `llama-server` tok/s | `dubu` TTFT P50 | `llama-server` TTFT P50 | Hit (`dubu` / `llama`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold (`C = 1` / `C = 4`) | **`6.0`** / **`9.6`** | `5.7` / `9.3` | **`2.38 s`** / **`9.57 s`** | `2.92 s` / `9.75 s` | `0.0%` / `0.0%` |
| Cold (`C = 8` / `C = 16`) | `9.2` / `9.4` | **`10.5`** / **`11.7`** | **`19.16 s`** / **`35.54 s`** | `19.81 s` / `38.60 s` | `0.0%` / `0.0–1.5%` |
| 80% shared (`C = 1` / `C = 4`) | **`7.9`** / **`19.4`** (`1.92×`) | `7.7` / `10.1` | **`1.00 s`** / **`2.84 s`** (`3.07×`) | `1.45 s` / `8.71 s` | **`75.6%`** / `75.5–19.8%` |
| 80% shared (`C = 8` / `C = 16`) | **`16.9`** / `18.2` | `16.3` / **`22.9`** (`11.7` unified) | **`6.13 s`** / **`12.68 s`** (`1.37×`) | `11.32 s` / `17.37 s` (`35.76 s` unified) | **`75.4%`** / `56.8–70.5%` |

Steady RSS was **`0.64 GiB`** (`2.06 GiB` peak) on `dubu-server` vs **`12.33 GiB`** (`8.24 GiB` `--kv-unified`) on `llama-server`. Unlike `llama-server` (which needs `--swa-full` on sliding-window models), `dubu-server` shares prefix blocks automatically across concurrent slots.

NVIDIA L4 (`23034 MiB`, `sm_89`, CUDA `12.9`, `Qwen2.5-7B-Instruct`, `380w`, `max_tokens=64`, `temperature=0.0`). Cold start and peak VRAM: `dubu` `Q4_K_M` **`25 s` / `7.21 GiB`** vs `vLLM 0.36.0` `BF16` (`155 s` / `19.43 GiB`) and `SGLang 1.0.1` `BF16` (`188 s` / `21.62 GiB`).

| Mode | `C` | `dubu` (`Q4_K_M`) tok/s (TTFT / ITL ms, Hit) | `vLLM 0.36.0` (`BF16`) tok/s | `SGLang 1.0.1` (`BF16`) tok/s |
| --- | ---: | --- | --- | --- |
| Cold | `1` | **`27.9`** (`389` / **`32.9`**, `0.0%`) | `17.2` (`156` / `56.5`) | `17.1` (`160` / `56.5`) |
| Cold | `4` | **`65.4`** (`62.5` Run 2; `ITL 39.2`, `0.0%`) | `60.5` | `60.2` |
| Cold | `8` | `78.2` (**`ITL 54.6–56.5`**) | `ITL 58.7–59.2` | `ITL 58.7–59.2` |
| Cold | `16` / `32` / `64` | `89.5` (`80.6` Run 2) / `99.8` / `108.1` | `172.1` / `240.9` / `305.4` | `173.3` / `247.5` / `322.1` |
| 80% shared | `1` | **`28.5`** (**`74.5%`**) | `17.5` (`89` / `56.6`) | `17.6` (`83` / `56.5`) |
| 80% shared | `4` | **`104.1`** (Run 2, **`+58%`** vs SGLang; `85.6` Run 1) | `64.6` (`ITL 58.1`) | `65.9` (`ITL 58.1`) |
| 80% shared | `8` | `114.1` (**lower ITL**) | — | — |
| 80% shared | `16` / `32` / `64` | `143.8` (`103.8` Run 2) / `151.6` / `155.4` (**`74.4–74.5%`**) | `220.9` / `357.0` / `533.5` | `234.1` / `390.6` / `609.8` |

`dubu` leads at interactive `C=1` (`+62%`), `C=4` (`+8%` cold / **`+58%` shared Run 2**, `B=4` split-KV **`7.43×–7.47×` Attn**), `C=8` ITL, cold start (`6.2×–7.5×`), VRAM (`2.7×–3.0×` less), and hits **`90.0%` HumanEval** (`27/30`). High-batch CUDA throughput (`C=16..64`) trails `vLLM`/`SGLang`'s BF16 FlashInfer stack.

## Chat reasoning

Enable reasoning by default with `dubu serve <model> --reasoning` or `DUBU_REASONING=1` (off by default; depends on the model's chat template).

Per request, `"chat_template_kwargs":{"enable_thinking":true}` overrides `thinking`, then `reasoning_effort`, then the worker default. Set `"reasoning_effort":"none"` or `"off"` to disable. Answers return in `content`; separate reasoning returns in `reasoning_content`.

## One gateway for multiple inference nodes

Save worker entries in `nodes.json` (match each worker's served model IDs and place bearer keys beside the file):

```json
[
  {"url":"https://worker-a.example.org","models":["chat","embed"],"max_in_flight":2,"key_file":"worker-a.key"},
  {"url":"https://worker-b.example.org","models":["chat"],"max_in_flight":2,"key_file":"worker-b.key"}
]
```

Create `gateway.toml` (omit `[media]` for text-only):

```toml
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
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

- Set `server.api_key_file`, terminate TLS, and keep workers private when binding beyond loopback. Restart after editing `nodes.json`.
- `/v1/models` merges configured models and enabled media services. Authenticated `/readyz` probes workers with `X-Dubu-Discovery: 1` and returns `503` if any model has no live replica. Check `/v1/media/health` for ComfyUI.
- Requests to `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/embeddings` require an explicit `model`. Routing scores `prompt_cache_key`, prefix affinity, in-flight load, scraped `kv_usage_ratio`, and queue depth, spilling hot traffic off replicas at `>= 92%` KV usage.
- Full capacity returns `429`; graceful drain returns `503` (`Retry-After: 5`) while `/healthz` stays `200`. Connection errors may fail over; started streams and HTTP responses never replay. Timeout follows `server.request_timeout_secs` (default `300`).
- Per-node circuit breakers back off exponentially (honoring `Retry-After`). `/metrics` exports `kv_usage_ratio`, `queue_depth`, `prefix_hit_ratio`, `breaker_state`, and `dubu:gateway_draining`.
- For multi-node models, register only the cluster leader. Manage admin and Realtime routes on workers directly.

See [media workers](media/pipeline.md#multiple-comfyui-workers) for shared image and video queues.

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

For mixed OS or auto split, use `cluster.mode=auto`, `cluster.transport=auto`, and `cluster.layer_split=auto`. See [Multi-node USB4](usb4.md).

## Docker Compose (Linux)

```sh
dubu cluster init --dir ./dubu-deploy
docker build -t dubu:local -f deploy/docker/dubu.Dockerfile .
dubu cluster compose --dir deploy/compose --profile head up -d head
```

Set `cluster.profile` (`20gb`–`400gb-4node`) in `dubu.toml` and pass `secrets/api_key` as a bearer token. See [Deploy appliance](deployment.md).

Next: [Tested systems](systems.md) · [Formats](formats.md) · [Multi-node USB4](usb4.md) · [Why dubu-stack](why-dubu.md)
