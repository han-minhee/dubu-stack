# Compliance, ROCm 10.2.0, and Co-Location Policy

This stack (`dubu-image` and its `dubu-video` workload under `Dubu`) focuses on Unified Memory Architecture (UMA) devices, with AMD Strix Halo (`gfx1151`) as the current validated target.

## Model Lock and Licensing Audit

`src/dubu_image/_assets/models/lock.json` pins 12 verified image artifacts across two base models:

- **`krea-2-turbo-bf16`** (`Comfy-Org/Krea-2`, `krea-2-community-license`): Drop-in ComfyUI Krea 2 workflow (`src/dubu_image/_assets/workflows/krea2.json`) with 6 Glancey style LoRAs. Note this is `Comfy-Org/Krea-2`, not `FLUX.1-Krea-dev`.
- **`minimax-h3-image`** (`MiniMaxAI/MiniMax-H3-Image`, `MiniMax-H3-Image Community License Agreement`): Subject to territorial exclusions (including the United States, the European Union, the United Kingdom, and South Korea) and revenue thresholds. In excluded territories, disable local inference via `DUBU_IMAGE_DISABLED_MODELS=minimax-h3-image` (or `--disable-model minimax-h3-image`), which returns HTTP `403 model_disabled_by_policy` while keeping `src/dubu_image/_assets/models/lock.json` checksums intact.
- **`wan2.2-ti2v-5b`** (`src/dubu_image/_assets/workflows/wan22_ti2v_5b.json`, Apache 2.0): Selected first `dubu-video` workload (`1280x704` or `832x480` fast tier, up to 121 frames at 24 fps, tiled 3D VAE decode) paired with FFmpeg VA-API VCN muxing (`hevc_vaapi`, falling back to `av1_vaapi`, `h264_vaapi`, or `libx265`).

## ROCm 10.2.0 and Attention Pinning

- `Dockerfile` installs `torch[device-gfx1151]==2.15.0+rocm10.2.0`, `torchvision[device-gfx1151]==0.29.2+rocm10.2.0`, and `torchaudio==2.11.1+rocm10.2.0`.
- Roll back to ROCm `10.1.0` without code edits by overriding build arguments:

```sh
docker build \
  --build-arg ROCM_VERSION=10.1.0 \
  --build-arg TORCH_VERSION=2.14.0 \
  --build-arg TORCHVISION_VERSION=0.29.0a0 \
  --build-arg TORCHAUDIO_VERSION=2.11.0.3 \
  -t dubu-image-comfy:rocm10.1 -f Dockerfile .
```

- `compose.yaml` sets `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` and pins `${DUBU_IMAGE_ATTENTION_FLAG:---use-pytorch-cross-attention}` on ComfyUI (never `auto`) so attention stays deterministically routed through PyTorch ROCm 10.2 Triton Flash/Efficient SDPA instead of requiring an external `flash-attn` wheel (`--use-flash-attention`, which is absent from AMD's `whl-next` indexes and remains available via `DUBU_IMAGE_ATTENTION_FLAG` for custom images), bypassing the ROCm 10.2 AOTriton slowdown (`#10098`).

## Unified-Memory Co-Location with `dubu-llm`

- `dubu-image` enforces `DUBU_IMAGE_RESERVE_GIB=16` and `DUBU_IMAGE_MAX_JUNCTION_C=95` before synchronous `/v1/images/generations` and queued `/v1/media/jobs` execution.
- Mount `dubu-llm`'s `DUBU_COORDINATION_FILE` into the gateway and set `DUBU_IMAGE_LLM_COORD_FILE` so queued media jobs yield to active LLM streaming requests with bounded aging (`30s` for `P2_image`, `90s` for `P3_video`).
