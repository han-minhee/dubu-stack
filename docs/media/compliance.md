# Compliance, ROCm 10.2.0, and Co-Location Policy

`dubu-server::media` serves ComfyUI image, video, TTS, and STT workloads on Unified Memory Architecture (UMA) devices (validated on AMD Strix Halo `gfx1151`), with optional HTTP fast-path delegation (`DUBU_TTS_URL`, `DUBU_STT_URL`).

## Model Lock and Licensing Audit

[`catalog/media/models.json`](../../catalog/media/models.json) pins verified artifacts by exact size and SHA-256:

- **Image**:
  - **`krea-2-turbo-bf16`** (`Comfy-Org/Krea-2`, `krea-2-community-license`) with 6 style LoRAs.
  - **`flux-3-image-klein`** (`unsloth/flux-3-image-klein-GGUF`, `flux-3-non-commercial-license` / commercial terms per Black Forest Labs).
  - **`qwen-image-2.1-turbo`** (`Comfy-Org/Qwen-Image-2.1`, Apache 2.0) + turbo LoRAs.
  - **`moss-image-sft`** (`Comfy-Org/MOSS-Image`, Apache 2.0) + edit LoRA.
  - **`minimax-h3-image`** (`MiniMaxAI/MiniMax-H3-Image`, `MiniMax-H3-Image Community License Agreement`): Subject to territorial exclusions and revenue thresholds. Disable via `--disable-model minimax-h3-image` (or `DUBU_IMAGE_DISABLED_MODELS=minimax-h3-image`), returning HTTP `403 model_disabled_by_policy`.
- **Video**:
  - **`ltx-2.5-distilled`** (`unsloth/LTX-2.5-GGUF`, `LTX-2 Community License`), synchronized audio+video MP4 generation.
  - **`minimax-h3-video`** (`Comfy-Org/MiniMax-H3`, `MiniMax-H3 Community License Agreement`): disableable via `DUBU_IMAGE_DISABLED_MODELS=minimax-h3-video`.
  - **`wan2.2-ti2v-5b`** (`Comfy-Org/Wan-2.2`, Apache 2.0): paired with FFmpeg VA-API VCN muxing (`hevc_vaapi`, falling back to `av1_vaapi`, `h264_vaapi`, or `libx265`) and AAC audio pass-through when present.
- **TTS & STT (all Apache 2.0)**:
  - **`zonos3-mini`** (`Zyphra/ZONOS3-Mini`), **`libra-tts`** (`Ekam/Libra-TTS`), **`cohere-transcribe-2.0`** (`CohereLabs/cohere-transcribe-2.0`), **`cohere-transcribe-2.0-nano`** (`CohereLabs/cohere-transcribe-2.0-nano`).

## ROCm 10.2.0 and Attention Pinning

- [`deploy/docker/media-comfy.Dockerfile`](../../deploy/docker/media-comfy.Dockerfile) installs `torch[device-gfx1151]==2.15.0+rocm10.2.0`, `torchvision[device-gfx1151]==0.29.2+rocm10.2.0`, and `torchaudio==2.11.1+rocm10.2.0`.
- `deploy/compose/compose.yaml` sets `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` and pins `${DUBU_IMAGE_ATTENTION_FLAG:---use-pytorch-cross-attention}` on ComfyUI so attention routes deterministically through PyTorch ROCm 10.2 Triton SDPA.

## Unified-Memory Co-Location

- When mounted in-process inside `dubu serve --media` (or `dubu cluster appliance` with `[media] enabled = true`), `dubu-server::media` shares the server's `16 GiB` reserve and `95 C` junction-temperature admission gate (`[admission]`) and yields queued media jobs to active LLM requests (`10s` `P1_audio`, `30s` `P2_image`, `90s` `P3_video`).
