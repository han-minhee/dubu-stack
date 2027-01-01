# Media, Audio & Video Pipeline

`dubu-server::media` runs image, video, TTS, and STT orchestration in pure Rust inside `dubu serve --media` or `dubu cluster appliance` (`[media] enabled = true`). For a complete browser UI covering media, ComfyUI/A1111/OpenAI-compatible backends, Realtime Voice, 3D Studio, and agent workflows, use [`dubu-kimchi`](https://github.com/han-minhee/dubu-kimchi) (`dubu-kimchi serve`).

## Hybrid Backend Routing (`auto` / `native` / `comfyui`)

`dubu-server::media` routes each request through `BackendRegistry` according to `media.backend` (`DUBU_MEDIA__BACKEND`):

- **`auto` (default):** Prefer a ready registered backend (`native::{TinyAsr, GroovaMusic, Drama3, DreamLite2}` or custom plugin) for the `(modality, model)` pair; fall back transparently to ComfyUI or upstream HTTP when no native handler is loaded.
- **`native`:** Require a ready registered backend without ComfyUI (`MediaConfig::native_only(...)`). Returns `503 native_backend_unavailable` for unloaded models.
- **`comfyui`:** Bypass registered native backends and always route to ComfyUI / upstream HTTP.

`GET /v1/media/health` reports `backend_mode`, registered `backends`, and `native_compiled_models` (enabled via `model-*` Cargo features). `POST /v1/3d/generations` dispatches to any registered `Modality::ThreeD` backend (such as `dubu-kimchi-3d`).

## Multiple ComfyUI workers

Use the [gateway config](../serving.md#one-gateway-for-multiple-inference-nodes) with `dubu cluster gateway nodes.json` or `dubu serve --media`. Leave `media.upstream_url` unset on trusted direct ComfyUI URLs. Install identical models, custom nodes, and workflows on each worker, and give the coordinator exclusive access to its state directory.

- `/v1/media/jobs` and `/v1/videos/generations` share one persistent queue; each worker claims one job at a time. Poll `/v1/media/jobs/{id}` and download from `/v1/media/jobs/{id}/artifact`.
- `media.max_active_jobs` caps queued + running jobs (default `64`; excess returns HTTP `429`). Matching idempotency keys return existing jobs even when full.
- `GET /v1/media/health` checks all queues concurrently. Busy or offline workers retry later; failed renders never replay automatically.
- Startup rebuilds scheduling state and marks interrupted renders failed. Stop the coordinator before archiving terminal records and artifacts together.

## Models & verification

[`catalog/media/models.json`](../../catalog/media/models.json) pins 21 image, video, TTS, and STT models and LoRAs by byte length and SHA-256:

- **Image:** `krea-2-turbo-bf16` (default), `minimax-h3-image` (up to 16 `<Picture N>` refs), `flux-3-image-klein`, `qwen-image-2.1-turbo`, `moss-image-sft`, plus `*-uncensored` variants.
- **Video:** `ltx-2.5-distilled` (default), `minimax-h3-video` (FL2VA `first_frame_b64`/`last_frame_b64`, `768x768`/`1024x1024`), `magi-2`, `magi-2-preview`, `wan2.2-ti2v-5b`, plus `*-uncensored` variants.
- **Native GPU diffusion:** Zero-PyTorch CubeCL engines for `FLUX.3-Klein` (`TeaCache` `1.88×–2.14×` on W8A8), `Krea 2 Turbo`, `MiniMax-H3` ([notes](minimax-h3-native.md)), and `MAGI-2` / `MAGI-2-TurboVAED`.
- **3D asset pipeline (`dubu-3d`):** Pure-Rust multi-view TSDF/Marching Cubes reconstruction and 6-chart UV baking powered by `minimax-h3-image` + `minimax-h3-video` FL2VA turntables (`0.71 s` @ `64³ / 512²` for `14,400` tris; `2.32 s` @ `128³ / 1024²` for `59,396` tris; watertight `0` boundary edges, `.glb`/`.obj`).
- **TTS / STT:** `zonos3-mini` (default), `libra-tts`, `cohere-transcribe-2.0` (default), `cohere-transcribe-2.0-nano`.

```sh
dubu models list --media
dubu models verify --media-root /path/to/dubu-image-models --lock catalog/media/models.json
dubu models verify --media-root /path/to/dubu-image-models --modality tts
```

## Start ComfyUI & gateway

For Compose, see [Add ComfyUI & audio endpoints](../deployment.md#add-comfyui--live--audio-endpoints). To run directly against an existing ComfyUI server:

```sh
dubu serve --media \
  -s media.comfy_url=http://127.0.0.1:8188 \
  -s media.state_dir=/path/to/media-state \
  -s media.model_root=/path/to/dubu-image-models \
  -s server.api_key_file=/path/to/api_key
```

Routes under `/v1`: `GET /healthz`, `/v1/models`, `/v1/media/loras`, `/v1/audio/voices`; `POST /v1/images/generations`, `/v1/images/edits`, `/v1/videos/generations`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/translations`; and `/v1/media/jobs` (`POST`, `GET`, `/{id}`, `/{id}/artifact`, `DELETE /{id}`).

Queue priority favors interactive speech: `P1_audio` (`10 s` yield) > `P2_image` (`30 s`) > `P3_video` (`90 s`).

## Dedicated UMA tuning

Compose defaults (`--lowvram --reserve-vram 84 --disable-dynamic-vram --disable-pinned-memory --cache-none`, `32g` limit) keep room for co-resident LLMs. For dedicated media on Strix Halo (`gfx1151`, ROCm 10.2):

```sh
DUBU_IMAGE_VRAM_FLAG=--highvram
DUBU_IMAGE_CACHE_FLAG=--cache-classic
DUBU_IMAGE_ATTENTION_FLAG=--use-ck-attention
DUBU_IMAGE_MEM_LIMIT=96g
```

On `flux-3-image-klein` (`1024×1024`, 15 steps), this cut median runtime from `103.19 s` to `37.56 s` (`2.75×`, `39.83 dB` PSNR vs PyTorch SDPA), faster than `stable-diffusion.cpp` `sage1` (`57.50 s`).

## Speed quantization (`W8A8` + `EasyCache`)

Quantize safetensors with `--recipe media-speed-w8a8` (`W8A8 INT8 convrot`) or `--recipe media-speed-fp8` (`FP8 E4M3`), tracked in [`catalog/media/speed-quants.json`](../../catalog/media/speed-quants.json):

```sh
dubu quantize model.safetensors -o ./out --recipe media-speed-w8a8
```

On Strix Halo (`gfx1151`), `wan2.2-ti2v-5b` ran **`1.97×` faster** at **`−49%` VRAM** vs FP16 using `W8A8` + `EasyCache`.

See [media peak targets](peak-targets.md) and `benchmarks/external/probes/media-bench.py`.
