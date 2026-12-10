# Media, Audio & Video Pipeline (`dubu-media`)

Dubu media and speech serving is orchestrated in pure Rust by `dubu-media` (`crates/dubu-media`), either mounted in-process inside `dubu-appliance` (`DUBU_COMFY_URL` / `DUBU_TTS_URL` / `DUBU_STT_URL`) or run standalone via `dubu media serve`.

## 1. Model Lineup & Verification

[`catalog/media/lock.json`](../../catalog/media/lock.json) pins verified H2 2026 image, video, TTS, and STT models and LoRAs by exact byte length and SHA-256:

- **Image generation & editing**: `krea-2-turbo-bf16` (default), `minimax-h3-image`, `flux-3-image-klein` (`unsloth/flux-3-image-klein-GGUF`), `qwen-image-2.1-turbo`, `moss-image-sft`.
- **Video generation**: `ltx-2.5-distilled` (default on `/v1/videos/generations`), `minimax-h3-video` (First-Last Frame / text-to-video + turbo LoRA), `wan2.2-ti2v-5b`.
- **Text-to-Speech (TTS)**: `zonos3-mini` (default), `libra-tts`.
- **Speech-to-Text (STT)**: `cohere-transcribe-2.0` (default), `cohere-transcribe-2.0-nano`.

```sh
dubu media models-list --lock catalog/media/lock.json
dubu media models-verify --root /path/to/dubu-image-models --lock catalog/media/lock.json
dubu media models-verify --root /path/to/dubu-image-models --modality tts
```

## 2. Start ComfyUI & Gateway

Follow [the deployment guide](../deployment.md#add-comfyui) to build the
ComfyUI image, set the model and state paths, and start the media service.

Or run the Rust media gateway directly against a local ComfyUI instance (and optional fast-path OpenAI-compatible audio upstreams):

```sh
dubu media serve \
  --comfy-url http://127.0.0.1:8188 \
  --state-dir /path/to/media-state \
  --model-root /path/to/dubu-image-models \
  --token-file /path/to/api_key
```

Supported routes (with optional `/v1` prefix):

- `GET /health`, `GET /models`, `GET /loras`, `GET /audio/voices`
- `POST /images/generations`, `POST /images/edits` (multipart or JSON)
- `POST /videos/generations`
- `POST /audio/speech`, `POST /audio/transcriptions`, `POST /audio/translations` (multipart or JSON)
- `POST /media/jobs`, `GET /media/jobs`, `GET /media/jobs/{id}`, `GET /media/jobs/{id}/artifact`, `DELETE /media/jobs/{id}`

Queue scheduling prioritizes interactive speech ahead of stills and video: `P1_audio` (`10s` LLM yield window) > `P2_image` (`30s`) > `P3_video` (`90s`).
