# Changelog

## [0.0.1] - 2026-12-18

### Highlights

- **Pure-Rust UMA Inference Engine**: Native GGUF loader (`dubu-gguf`), BPE/Unigram tokenizers (`dubu-tokenizer`), CubeCL kernels (`dubu-kernels`), paged and quantized KV caches (`dubu-kv`: `Q8`, `Q4`, `K4V3`, `K4V2`), UMA memory admission (`dubu-core`), `.dubu-cache` GPU-repacked GGUF sidecars, and native transformer/MoE architectures including Muse Glimmer (`dubu-models`, `dubu-engine`).
- **Multi-Backend GPU & NPU Support**: CubeCL backends for AMD ROCm/HIP (`hip`), Apple Metal (`metal-native`), WebGPU/Vulkan (`wgpu`, `vulkan`), NVIDIA CUDA (`cuda`), and `cpu`, paired with automatic per-platform `PlatformComputePlan` tuning and optional NPU offload (`dubu-npu` for Hexagon HTP, AMD XDNA, Intel NPU, and Apple Neural Engine).
- **OpenAI-Compatible Serving & Linux Appliance**: HTTP/WebSocket serving (`dubu-server` binding `0.0.0.0:13828` by default, reachable locally at `http://127.0.0.1:13828/v1`, for `/v1/chat/completions`, `/v1/embeddings`, `/v1/responses`, and `/v1/realtime`), ComfyUI media/audio pipeline ledger (`dubu-media`), and hardened Docker Compose appliance supervision with Pingap TLS (`dubu-appliance`).
- **Distributed Multi-Node Execution**: Layer-split pipeline parallel and tensor-parallel execution (`dubu-dist`) over Linux `usb4-rdma`, cross-OS `usb4-ip` (Windows USB4NET, macOS Thunderbolt Bridge, Linux `thunderbolt-net`), and TCP.
- **CLI, TUI, Quantization & Evaluation**: Unified `dubu` CLI (`dubu-cli`) with an interactive TUI (`dubu` / `dubu tui` for live server control, streaming chat, and dynamic selected-catalog models with built-in fallback), `dubu status`, `dubu models recommend|show|catalog`, `dubu chat`, `dubu completion`, hardware setup (`dubu init`), Hugging Face pulls with SHA-256 verification (`dubu-ops`), Row-Quad / BlockLDLQ quantization (`dubu quantize`), 4-tier evaluation (`dubu-bench`), and an Astro documentation site (`site/`).
