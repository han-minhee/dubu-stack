# Changelog

## [0.1.0] - 2026-12-18

### Highlights

- **Pure-Rust UMA Inference Engine**: Native GGUF loader (`dubu-gguf`), BPE/Unigram tokenizers (`dubu-tokenizer`), CubeCL kernels (`dubu-kernels`), paged and quantized KV caches (`dubu-kv`: `Q8_0`, `Q4_H`, `K4V3H`, `K4V2H`), UMA memory admission (`dubu-core`), and native transformer/MoE architectures (`dubu-models`, `dubu-engine`).
- **Multi-Backend GPU & NPU Support**: CubeCL backends for AMD ROCm/HIP (`hip`), Apple Metal (`metal-native`), WebGPU/Vulkan (`wgpu`, `vulkan`), NVIDIA CUDA (`cuda`), and `cpu`, paired with automatic per-platform `PlatformComputePlan` tuning and optional NPU offload (`dubu-npu` for Hexagon HTP, AMD XDNA, Intel NPU, and Apple Neural Engine).
- **OpenAI-Compatible Serving & Linux Appliance**: HTTP/WebSocket serving (`dubu-server` for `/v1/chat/completions`, `/v1/embeddings`, `/v1/responses`, and `/v1/realtime`), ComfyUI media/audio pipeline ledger (`dubu-media`), and hardened Docker Compose appliance supervision with Pingap TLS (`dubu-appliance`).
- **Distributed Multi-Node Execution**: Layer-split pipeline parallel and tensor-parallel execution (`dubu-dist`) over Linux `usb4-rdma`, cross-OS `usb4-ip` (Windows USB4NET, macOS Thunderbolt Bridge, Linux `thunderbolt-net`), and TCP.
- **CLI, Quantization & Evaluation**: Unified `dubu` CLI (`dubu-cli`) for hardware setup (`dubu init`), Hugging Face GGUF pulls with SHA-256 verification (`dubu-ops`), Row-Quad / BlockLDLQ quantization (`dubu quantize`), 4-tier evaluation (`dubu-bench`), and an Astro documentation site (`site/`).
