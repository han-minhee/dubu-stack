# Compliance, ROCm 10.2.0, and Co-Location Policy

`dubu-media` serves ComfyUI image and video workloads (`krea-2-turbo-bf16`, `minimax-h3-image`, `wan2.2-ti2v-5b`) on Unified Memory Architecture (UMA) devices (validated on AMD Strix Halo `gfx1151`).

## Model Lock and Licensing Audit

[`catalog/media/lock.json`](../../catalog/media/lock.json) pins verified image artifacts by exact size and SHA-256:

- **`krea-2-turbo-bf16`** (`Comfy-Org/Krea-2`, `krea-2-community-license`): ComfyUI workflow [`catalog/media/workflows/krea2.json`](../../catalog/media/workflows/krea2.json) with 6 Glancey style LoRAs.
- **`minimax-h3-image`** (`MiniMaxAI/MiniMax-H3-Image`, `MiniMax-H3-Image Community License Agreement`): Subject to territorial exclusions and revenue thresholds. In excluded territories, disable local inference via `--disable-model minimax-h3-image` (or `DUBU_IMAGE_DISABLED_MODELS=minimax-h3-image`), which returns HTTP `403 model_disabled_by_policy` while keeping `lock.json` checksums intact.
- **`wan2.2-ti2v-5b`** ([`catalog/media/workflows/wan22_ti2v_5b.json`](../../catalog/media/workflows/wan22_ti2v_5b.json), Apache 2.0): `1280x704` or `832x480` fast tier, up to 121 frames at 24 fps, tiled 3D VAE decode, paired with FFmpeg VA-API VCN muxing (`hevc_vaapi`, falling back to `av1_vaapi`, `h264_vaapi`, or `libx265`).

## ROCm 10.2.0 and Attention Pinning

- [`deploy/docker/media-comfy.Dockerfile`](../../deploy/docker/media-comfy.Dockerfile) installs `torch[device-gfx1151]==2.15.0+rocm10.2.0`, `torchvision[device-gfx1151]==0.29.2+rocm10.2.0`, and `torchaudio==2.11.1+rocm10.2.0`.
- `deploy/compose/compose.yaml` sets `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` and pins `${DUBU_IMAGE_ATTENTION_FLAG:---use-pytorch-cross-attention}` on ComfyUI so attention routes deterministically through PyTorch ROCm 10.2 Triton SDPA.

## Unified-Memory Co-Location

- When mounted in-process inside `dubu-appliance` (`DUBU_COMFY_URL`), `dubu-media` shares `dubu-appliance`'s `16 GiB` reserve and `95 C` junction-temperature admission gate and yields queued media jobs to active LLM requests (`30s` `P2_image`, `90s` `P3_video`).
