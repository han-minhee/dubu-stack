# Architecture

`dubu-stack` is one Rust workspace shared by the `dubu` CLI, HTTP server, and benchmarks. It targets unified-memory hosts first and scales across discrete GPUs, NPUs, tiered storage, and local clusters.

## Subsystems

| Layer | Module | Responsibility |
| --- | --- | --- |
| **Inference** | `crate::engine`, `crate::models`, `crate::kernels` | Runtime loop, model graphs (`models/npu_bridge/`, `models/model/forward/prefill_decode/`, `models/diffusion/{gpu_ops,magi2_turbovae,magi2_earvae}/`), CubeCL kernels (`kernels/hiprtc/{cache,rdma}.rs`, `kernels/cuda/wmma_cp_async/`), GGUF/tokenizer, KV cache |
| **Topology** | `crate::topo` | N-tier resource graph, alias deduplication, contention groups, hardware detection (`core/profile/detect/`), TOML validation |
| **Budgets** | `crate::ledger` | Dual quotas, atomic reservations, cgroup v2 page-cache limit, NVMe TBW guards |
| **Objects** | `crate::objects` | Logical objects, progressive quant planes, CoW KV states, recurrent checkpoints |
| **HAL** | `crate::hal` | Queues, fences, compiled subgraphs, storage/transport traits, `.dubu` backing |
| **Residency** | `crate::residency` | Pool allocator, leases, fence-safe deferred reclamation |
| **Planning** | `crate::plan` | Cold-path placement, crossover models, multi-engine splits, execution templates |
| **Scheduling** | `crate::sched` | Lock-free, alloc-free steady-state decode with epoch template swaps |
| **Simulation** | `crate::sim` | Quarantined deterministic simulator, Belady oracle, fault injection, ablations |
| **Serving** | `dubu-server` | Router Mode, OpenAI/Responses/Realtime APIs, admin/health/metrics, TLS, Compose |
| **Media** | `dubu-server::media` | Prioritized queue (`P1_audio` > `P2_image` > `P3_video`) for ComfyUI and audio HTTP |
| **Transport** | `crate::dist` | In-process, TCP, cross-OS `usb4-ip`, and Linux `usb4-rdma` — see [USB4](usb4.md) |
| **Tools** | `dubu bench`, `doctor`, `models` | Evals, autotune (Schema v3), `DUBU_ACCEL_ABI_V1` plugins, catalog, quantization |

## Related

- [Benchmarks](../benchmarks/README.md) · [Catalog](../catalog/) · [Deploy](../deploy/)
- [Engine internals](engine/architecture.md) · [NPU offloading](engine/npu.md) · [Configuration](engine/configuration.md) · [USB4](usb4.md)
