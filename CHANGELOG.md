# Changelog

All notable changes to `dubu-stack` are documented in this file.

## [0.1.0] - 2026-12-23

### Highlights

- **Pure-Rust UMA inference engine**: CubeCL-based `dubu-kernels` (Vulkan/HIP/Metal/XMX WMMA, split-KV, MoE, K-quants, CubeK shared-memory reservation), `dubu-kv` (paged `f16`/`q8`/`q4`/`k4v3`/`k4v2` KV cache), `dubu-models`, `dubu-engine`, and `dubu-npu` hybrid prefill/draft support.
- **Row-Quad quantization & `.dubu` shards**: Budget-guided `DQ2..DQ8` ladder (`dubu quantize --recipe budget --lora`), LoRA/Heretic runtime hooks, SSD Engram tiering, and schema-2 catalog/profile registry (`dubu-catalog`).
- **Distributed & media serving**: Multi-node TP/PP transport (`auto`, `usb4-ip`, `usb4-rdma` in `dubu-dist`), OpenAI/Anthropic-compatible HTTP/SSE/realtime router (`dubu-server`), and ComfyUI media gateway (`dubu-media`).
- **CLI, TUI & verification tooling**: 14-command `dubu` CLI (`tui`, `init`, `pull`, `run`, `chat`, `serve`, `quantize`, `models`, `bench`, `status`, `config`, `doctor`, `cluster`, `catalog`), Astro documentation site, and `xtask` workspace, `.crate`, Compose, site, and release-readiness verifiers.
- **Native Layer-1 Engram graft runtime**: Added pure-Rust `bline-engram-graft-v1` support (`--engram-*` flags on `run`, `serve`, `bench`), DeepSeek-V4.1 HF pre-tokenization in `dubu-tokenizer`, signed Euclidean `DeepSeekL1Hasher` with shuffle control, FP8 E4M3FN NaN sanitization, and Muse Glimmer pre-Layer-1 async-prefetched injection with `alpha == 0.0` bypass.
- **CUDA matrix-load alignment**: Aligned shared-memory WMMA row strides (`16` bytes) across DQ4, Q8, and FlashAttention paths on CUDA while preserving existing layouts on HIP, Vulkan, and Metal.
- **Topology-aware multi-tier runtime**: Added 8 acyclic runtime crates (`dubu-topo`, `dubu-ledger`, `dubu-objects`, `dubu-hal`, `dubu-residency`, `dubu-plan`, `dubu-sched`, `dubu-sim`) with alias-deduplicated `ResourceGraph` and `BudgetLedger`, fence-safe `RetireQueue`, cold/hot `ExecutionTemplate` compilation (`UmaDirectPlan` zero-copy fast path vs `StagedHeteroPlan`), declarative `[memory]`/`[[memory.tiers]]` cascading KV spill (`dubu-kv`) with daily TBW wear guards, `dubu bench sim`, and `dubu doctor --topology`.
