# dubu-stack workspace crates

dubu-stack is a pure-Rust, topology-aware, multi-tier AI inference and media serving stack built for Strix Halo, Mac, and iGPUs, with a unified backend for all hardware. dubu (두부) means tofu in Korean.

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

Run `dubu init --pull` to write hardware defaults (`dubu.toml`) and download the starter model, then start the unified OpenAI/Anthropic Router Mode server with `dubu serve`.

[Repository](https://github.com/han-minhee/dubu-stack) · [Documentation](https://han-minhee.github.io/dubu-stack/docs/) · [Setup guide](https://github.com/han-minhee/dubu-stack/blob/main/docs/setup.md)

## Crates

| Crate | Role |
| --- | --- |
| `dubu-cli` | `dubu` CLI for setup, pulling models, local runs, serving, quantization, and evaluation |
| `dubu-server` | Unified OpenAI/Anthropic HTTP & WebSocket server (`/v1/*`, `/admin/v1/*`, `/healthz`, `/readyz`, `/metrics`), auth, admission, and appliance/Compose supervision |
| `dubu-catalog` | Normalized `catalog/` models/profiles, Hugging Face pulls, workspace init, and hardware-fit ranking |
| `dubu-quant` | Quantization, budget solver, and LoRA folding |
| `dubu-engine` | Inference engine orchestration, KV scheduling, speculative decoding, and distributed dispatch |
| `dubu-models` | Native transformer and MoE model architectures, weight loaders, and NPU bridge |
| `dubu-kernels` | CubeCL GPU/CPU kernels for attention, GEMM/GEMV, MoE, RoPE, and UMA quantization |
| `dubu-kv` | Paged KV cache management and quantized KV storage (`Q8`, `Q4`, `K4V3`, `K4V2`) |
| `dubu-gguf` | GGUF parser, writer, and tensor layout metadata |
| `dubu-tokenizer` | Native BPE/Unigram tokenizers and chat template rendering |
| `dubu-core` | UMA memory budgeting, hardware profiles, `ComputePlan`, and SSD `io_uring` tiering |
| `dubu-topo` | Topology `ResourceGraph`, `BackingGroup` alias deduplication, `ContentionGroup` hyperedges, and probes |
| `dubu-ledger` | Dual-quota `BudgetLedger`, atomic reservation transactions, cgroup v2 budgeting, and TBW tracking |
| `dubu-objects` | Logical object catalog, progressive-plane `Refines` dependencies, `KvState` CoW lifecycle, and `Lease` handles |
| `dubu-hal` | Device/queue/fence traits, `CompiledSubgraph` NPU contract, dual-path storage, transport, and `.dubu` `ShardBacking` |
| `dubu-residency` | Unified `ResidencyEngine`, aligned `PoolAllocator`, generation-tagged `RetireQueue`, and eviction policy |
| `dubu-plan` | Roofline/crossover cost models, contention water-filling, `PlacementPlanner`, and `ExecutionTemplate` compiler |
| `dubu-sched` | Allocation-free decode `ExecutionScheduler`, expert row-grouping, split-submit NPU, and rollback |
| `dubu-sim` | Quarantined deterministic discrete-event topology simulator, Belady MIN oracle, and ablation suite |
| `dubu-npu` | NPU offload runtime (Hexagon HTP, AMD XDNA, Intel NPU, Apple Neural Engine) |
| `dubu-dist` | Distributed collectives and layer/tensor split over `usb4-rdma`, `usb4-ip`, and TCP |
| `dubu-media` | ComfyUI job ledger and media/audio pipeline client |
| `dubu-bench` | 4-tier evaluation, microbenchmarks (`micro/`), quantization fidelity metrics, behavioral checks, and Pareto ranking |
