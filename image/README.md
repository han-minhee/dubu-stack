# Dubu Image

<img src="docs/dubu-icon.svg" alt="Dubu" width="96" height="96">

ROCm `gfx1151` ComfyUI worker, bounded HTTP gateway, and pinned model-lock tooling for Flowy and Glancey image and video (`dubu-video`) generation. As part of the `Dubu` stack, `dubu-image` focuses on Unified Memory Architecture (UMA) devices, currently validated on AMD Strix Halo.

## Models

Pinned checksums and Hugging Face revisions live in [models/lock.json](src/dubu_image/_assets/models/lock.json):

- **Krea 2 Turbo BF16** (`krea-2-turbo-bf16`): `krea2_turbo_bf16.safetensors`, `qwen3vl_4b_bf16.safetensors`, `qwen_image_vae.safetensors`, plus 6 Glancey style LoRAs (`retro-anime`, `felt-miniature`, `warm-editorial`, `risograph`, `minimalist`, `chibi-pastel-anime`).
- **MiniMax H3 Image** (`minimax-h3-image`): `MiniMax-H3-Image-Pruned-Q4_K_M.gguf`, `qwen3vl_32b_minimax_h3-Q4_K_M.gguf`, `minimax_h3_image_vae_fp16.safetensors` (for Flowy covers and photo-referenced author portraits).

## Quickstart

```sh
python3 -m pip install -e .
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 -m dubu_image.cli models verify --root /path/to/dubu-image-models
python3 -m dubu_image.cli probe-idle gpu-a.example.invalid gpu-b.example.invalid
```

Replace the example names with your GPU hosts' SSH names.

See [docs/pipeline.md](docs/pipeline.md) for NAS staging, GPU idle-window deployment, Flowy H3/Krea rendering, and Glancey `sentence-image-pack/v1` integration.
