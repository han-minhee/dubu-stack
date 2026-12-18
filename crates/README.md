# Dubu Workspace Crates

DUBU (Distributed Unified Backend for UMA) is a pure-Rust AI inference and media serving stack optimized for integrated GPUs. Dubu (두부) means tofu in Korean.

## Install the CLI

Install `dubu-cli` (`dubu` binary) from crates.io (Rust 1.100+ required):

```sh
cargo install dubu-cli --locked
```

Select a compute backend feature when building for specific accelerators:

```sh
# AMD ROCm / HIP on Linux
cargo install dubu-cli --locked --no-default-features --features hip

# Apple Silicon Metal
cargo install dubu-cli --locked --no-default-features --features metal-native

# NVIDIA CUDA
cargo install dubu-cli --locked --no-default-features --features cuda

# CPU-only fallback
cargo install dubu-cli --locked --no-default-features --features cpu
```

Run `dubu init --pull` to write hardware defaults and download the starter model, then start the OpenAI-compatible server with `dubu up`.

[Repository](https://github.com/han-minhee/dubu-stack) · [Documentation](https://han-minhee.github.io/dubu-stack/docs/) · [Setup guide](https://github.com/han-minhee/dubu-stack/blob/main/docs/setup.md)

## Crates

| Crate | Role |
| --- | --- |
| `dubu-cli` | `dubu` CLI for setup, pulling models, local runs, serving, quantization, and evaluation |
| `dubu-server` | OpenAI-compatible HTTP/WebSocket serving (`/v1/chat/completions`, `/v1/responses`, `/v1/realtime`) |
| `dubu-engine` | Inference engine orchestration, KV scheduling, speculative decoding, and distributed dispatch |
| `dubu-models` | Native transformer and MoE model architectures, weight loaders, and NPU bridge |
| `dubu-kernels` | CubeCL GPU/CPU kernels for attention, GEMM/GEMV, MoE, RoPE, and UMA quantization |
| `dubu-kv` | Paged KV cache management and quantized KV storage (`Q8_0`, `Q4_H`, `K4V3H`, `K4V2H`) |
| `dubu-gguf` | GGUF parser, writer, and tensor layout metadata |
| `dubu-tokenizer` | Native BPE/Unigram tokenizers and chat template rendering |
| `dubu-core` | UMA memory budgeting, hardware profiles, `PlatformComputePlan`, and SSD `io_uring` tiering |
| `dubu-npu` | NPU offload runtime (Hexagon HTP, AMD XDNA, Intel NPU, Apple Neural Engine) |
| `dubu-dist` | Distributed collectives and layer/tensor split over `usb4-rdma`, `usb4-ip`, and TCP |
| `dubu-media` | ComfyUI job ledger and media/audio pipeline client |
| `dubu-appliance` | `dubu-appliance` and `dubu-deploy` Linux container supervisor and Compose tooling |
| `dubu-ops` | Hugging Face catalog pulls, workspace setup, Heretic prep, and release verification |
| `dubu-bench` | 4-tier evaluation, quantization fidelity metrics, behavioral checks, and Pareto ranking |
