# Media, Audio & Video Pipeline (`dubu-server::media`)

Dubu media and speech serving is orchestrated in pure Rust by `dubu-server::media` (`crates/dubu-server/src/media`), mounted in-process inside `dubu serve --media` (or `dubu cluster appliance` with `[media] enabled = true` in `dubu.toml`).

## Multiple ComfyUI workers

Use the [gateway configuration](../serving.md#one-gateway-for-multiple-inference-nodes)
with either `dubu cluster gateway nodes.json` or `dubu serve --media`. Use direct
ComfyUI URLs on a trusted network and leave `media.upstream_url` unset.
Install the same enabled models, custom nodes and workflows on every worker.
Use a ComfyUI version that honors `prompt_id` on interrupt. Give the
coordinator exclusive use of its state directory.

- `/v1/media/jobs` and `/v1/videos/generations` share one persistent queue.
  Each endpoint claims one job at a time. Upload, rendering, cancellation and
  output retrieval stay on that endpoint. Poll `/v1/media/jobs/{id}` and
  fetch `/v1/media/jobs/{id}/artifact` from the coordinator.
- `media.max_active_jobs` bounds queued plus running jobs (default 64).
  Reusing a matching idempotency key still returns the existing job when full.
  Synchronous image requests use the primary endpoint and a separate admission
  limit of the same size. Excess requests return HTTP 429.
- `GET /v1/media/health` probes all queues concurrently. Reachability does
  not verify remote weights. Each worker checks its queue before claiming work.
  Busy or unreachable endpoints wait and retry. If every endpoint is down,
  pending jobs remain queued. Failed renders are never replayed automatically.
- Active scheduling metadata is rebuilt from the ledger on startup. Interrupted
  renders are marked failed. Terminal records and artifacts are retained until
  the operator archives them. Stop the coordinator before moving terminal
  records and matching artifacts together. Removing a record ends its
  idempotency window. Back up the state directory before maintenance.
- Packaged builds include the model lock and workflows for the default paths
  when both are absent. Weights remain external. Run `python scripts/prepare-hub.py --sync`
  after changing the source assets.

## 1. Model Lineup & Verification

[`catalog/media/models.json`](../../catalog/media/models.json) pins 19 verified H2 2026 image, video, TTS, and STT models and LoRAs by exact byte length and SHA-256 (including uncensored image/video variants):

- **Image generation & editing**: `krea-2-turbo-bf16` (default), `minimax-h3-image` (cover, portrait, and multi-ref `edit`/`reference`/`multiview` up to 16 `<Picture N>` inputs), `flux-3-image-klein` (`unsloth/flux-3-image-klein-GGUF`), `qwen-image-2.1-turbo`, `moss-image-sft`, plus `*-uncensored` variants.
- **Video generation**: `ltx-2.5-distilled` (default on `/v1/videos/generations`), `minimax-h3-video` (First-Last Frame via `first_frame_b64`/`last_frame_b64`, square `768x768`/`1024x1024`, text-to-video + turbo LoRA), `magi-2`, `magi-2-preview` (synchronized audio-video MoE DiT + TurboVAED; see [MAGI-2 audio-video support](magi2.md)), `wan2.2-ti2v-5b`, plus `*-uncensored` variants.
- **Native GPU diffusion engines**: zero-PyTorch CubeCL GPU execution for `FLUX.3-Klein`, `Krea 2 Turbo`, `MiniMax-H3`, and `MAGI-2` / `MAGI-2-TurboVAED` in `crates/dubu/src/models/diffusion/` — see [MiniMax H3 native integration](minimax-h3-native.md) and [MAGI-2 audio-video support](magi2.md).
- **Text-to-Speech (TTS)**: `zonos3-mini` (default), `libra-tts`.
- **Speech-to-Text (STT)**: `cohere-transcribe-2.0` (default), `cohere-transcribe-2.0-nano`.

```sh
dubu models list --media
dubu models verify --media-root /path/to/dubu-image-models --lock catalog/media/models.json
dubu models verify --media-root /path/to/dubu-image-models --modality tts
```

## 2. Start ComfyUI & Gateway

Follow [the deployment guide](../deployment.md#add-comfyui--live--audio-endpoints) to build the
ComfyUI image, set the model and state paths, and start the media service.

Or run the Rust media gateway directly against a local ComfyUI instance (and optional fast-path OpenAI-compatible audio upstreams):

```sh
dubu serve --media \
  -s media.comfy_url=http://127.0.0.1:8188 \
  -s media.state_dir=/path/to/media-state \
  -s media.model_root=/path/to/dubu-image-models \
  -s server.api_key_file=/path/to/api_key
```

Supported routes (under `/v1` on the unified server):

- `GET /healthz`, `GET /v1/models`, `GET /v1/media/loras`, `GET /v1/audio/voices`
- `POST /v1/images/generations`, `POST /v1/images/edits` (multipart or JSON)
- `POST /v1/videos/generations`
- `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`, `POST /v1/audio/translations` (multipart or JSON)
- `POST /v1/media/jobs`, `GET /v1/media/jobs`, `GET /v1/media/jobs/{id}`, `GET /v1/media/jobs/{id}/artifact`, `DELETE /v1/media/jobs/{id}`

Queue scheduling prioritizes interactive speech ahead of stills and video: `P1_audio` (`10s` LLM yield window) > `P2_image` (`30s`) > `P3_video` (`90s`).

## 3. Dedicated UMA Tuning Presets

The default `deploy/compose/compose.yaml` settings (`--lowvram --reserve-vram 84 --disable-dynamic-vram --disable-pinned-memory --cache-none`, `DUBU_IMAGE_MEM_LIMIT=32g`) are conservative for LLM co-residency and force text encoders onto CPU. For dedicated media serving on Strix Halo (`gfx1151`, ROCm 10.2), override:

```sh
DUBU_IMAGE_VRAM_FLAG=--highvram
DUBU_IMAGE_CACHE_FLAG=--cache-classic
DUBU_IMAGE_ATTENTION_FLAG=--use-ck-attention
DUBU_IMAGE_MEM_LIMIT=96g
```

On `flux-3-image-klein` (`1024×1024`, 15 steps, Strix Halo `gfx1151`), `--highvram --cache-classic --use-ck-attention` reduced warmed median execution from `103.19 s` to `37.56 s` (`2.75×` speedup, `39.83 dB` PSNR vs PyTorch SDPA) and outperformed `stable-diffusion.cpp` `sage1` (`57.50 s`).

## 4. Speed-First Quantization & Step Caching (`W8A8 INT8 convrot` + `EasyCache`)

`dubu-stack` ships a pure-Rust safetensors media speed quantizer (`--recipe media-speed-w8a8` for `W8A8 INT8 convrot` with regular Hadamard `H4` rotation, or `--recipe media-speed-fp8` for scaled `FP8 E4M3`), pinned speed manifests in [`catalog/media/speed-quants.json`](../../catalog/media/speed-quants.json), and `EasyCache` step reuse inside `dubu-server::media`:

```sh
dubu quantize model.safetensors -o ./out --recipe media-speed-w8a8
```

- **Verified Strix Halo (`gfx1151`) win (`wan2.2-ti2v-5b`)**: **`1.97×` faster** and **`−49%` VRAM** vs FP16 baseline using `W8A8 INT8 convrot` + `EasyCache`.

See [media peak targets](peak-targets.md) for roofline ceilings and `benchmarks/external/probes/media-bench.py` for matched ComfyUI and `stable-diffusion.cpp` benchmarking.
