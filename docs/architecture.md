# Architecture

dubu-stack is a single Rust workspace for topology-aware, multi-tier AI inference built for Strix Halo, Mac, and iGPUs, with a unified backend that also scales to discrete GPUs, NPUs, tiered storage, and local appliances. The `dubu` CLI, HTTP server, and benchmarks all share the same inference engine.

## Subsystems

| Layer | Module | Responsibility |
| --- | --- | --- |
| **Text engine** | `crate::engine`, `crate::models`, `crate::kernels` | Generation runtime, model implementations, CubeCL kernels, GGUF/tokenization, weight layouts, and KV cache |
| **Topology** | `crate::topo` | Extensible N-tier `ResourceGraph` (`BackingGroup`, `CustomVolatile`/`CustomStorage`, `CustomAccelerator`, `AllocDomain`, `MappingAlias`, `ComputeNode`, verified `LinkEdge`, `ContentionGroup`) with `ProvenanceTag` quarantine and TOML validation |
| **Budgets** | `crate::ledger` | Alias-deduplicated dual quotas, atomic reservations, 1 Hz cgroup v2 page-cache budgeting, and daily NVMe TBW write guards |
| **Objects** | `crate::objects` | Logical objects, progressive quantization plane `Refines` dependencies, CoW `KvState` transitions, and recurrent checkpoints |
| **HAL** | `crate::hal` | Queue, fence, `CompiledSubgraph` (`start-start-wait-wait`), `StorageIoBackend`, `TransportBackend`, and `.dubu` `ShardBacking` contracts |
| **Residency** | `crate::residency` | `ResidencyEngine`, `PoolAllocator`, lease tracking, and two-phase fence-safe `RetireQueue` reclamation with stale-CQE dropping |
| **Planning** | `crate::plan` | Cold-path placement and crossover models (CPU vs H2D, prefix KV load vs recompute, wear-aware `PlacementPlanner`, multi-engine `solve_hetero_m_split`, `ContentionGroup` NPU throttling) compiling immutable `ExecutionTemplate` plans (`UmaDirectPlan` vs `StagedHeteroPlan`) |
| **Scheduling** | `crate::sched` | Epoch-compiled template swapping and steady-state decode without planner calls, heap allocations, or mutex locks |
| **Simulation** | `crate::sim` | Quarantined deterministic discrete-event simulator, Belady MIN oracle, fault injection, and the 6 RFC Section G ablations (not depended on by `crate::engine` or `dubu-server`) |
| **Serving** | `dubu-server` | Model residency (Router Mode on-demand loading, sleep/wake), OpenAI-compatible routes (`/v1/chat/completions`, `/v1/embeddings`, `/v1/responses`, `GET /v1/realtime`), `/admin/v1/*`, `/healthz`, `/readyz`, `/metrics`, auth, admission, Pingap TLS supervision, and Compose launch |
| **Media & Audio** | `dubu-server::media` | Prioritized job ledger (`P1_audio` > `P2_image` > `P3_video`) routing image, video, TTS, and STT workflows to ComfyUI or OpenAI-compatible HTTP upstreams |
| **Transport** | `crate::dist` | In-process, TCP, cross-OS USB4-IP (Windows USB4NET / macOS Thunderbolt Bridge / Linux `thunderbolt-net`), and Linux `usb4-rdma` transports — see [USB4 setup](usb4.md) |
| **Tools** | `dubu bench`, `dubu doctor`, `dubu models` | 4-tier evaluations, `dubu bench hardware autotune` (Schema v3), `DUBU_ACCEL_ABI_V1` plugins (`crate::npu::plugin`), microbenchmarks (`crate::bench`), topology ablations (`dubu bench hardware sim --seed 42`), RFC Section D.9 topology checks (`dubu doctor --topology <file>`), catalog management (`crate::catalog`), and quantization (`crate::quant`) |

## Related

- [Benchmark baselines](../benchmarks/README.md) (including external `llama.cpp` comparisons)
- [Catalog](../catalog/) — model, tuning, and media definitions
- [Deploy](../deploy/) — container and Compose files
- [How it works](engine/architecture.md) · [NPU Offloading on UMA](engine/npu.md) · [Stack Configuration](engine/configuration.md) · [Multi-node USB4](usb4.md)
