# Changelog

All notable changes to `dubu-stack` are documented in this file.

## [0.1.0] - 2026-12-23

### Highlights

- **Pure-Rust UMA inference engine**: CubeCL-based `dubu-kernels` (Vulkan/HIP/Metal/XMX WMMA, split-KV, MoE, K-quants, CubeK shared-memory reservation), `dubu-kv` (paged `f16`/`q8`/`q4`/`k4v3`/`k4v2` KV cache), `dubu-models`, `dubu-engine`, and `dubu-npu` hybrid prefill/draft support.
- **Row-Quad quantization & `.dubu` shards**: Budget-guided `DQ2..DQ8` ladder (`dubu quantize --recipe budget --lora`), LoRA/Heretic runtime hooks, SSD Engram tiering, and schema-2 catalog/profile registry (`dubu-catalog`).
- **Distributed & media serving**: Multi-node TP/PP transport (`auto`, `usb4-ip`, `usb4-rdma` in `dubu-dist`), OpenAI/Anthropic-compatible HTTP/SSE/realtime router (`dubu-server`), and ComfyUI media gateway (`dubu-media`).
- **CLI, TUI & verification tooling**: 14-command `dubu` CLI (`tui`, `init`, `pull`, `run`, `chat`, `serve`, `quantize`, `models`, `bench`, `status`, `config`, `doctor`, `cluster`, `catalog`), Astro documentation site, and `xtask` workspace, `.crate`, Compose, site, and release-readiness verifiers.
