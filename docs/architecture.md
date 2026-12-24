# Architecture

dubu-stack is a single Rust workspace for topology-aware, multi-tier AI inference built for Strix Halo, Mac, and iGPUs, with a unified backend that also scales to discrete GPUs, NPUs, tiered storage, and local appliances. The `dubu` CLI, HTTP server, and benchmarks all share the same inference engine.

- **Text engine.** `crate::engine` runs generation with model code from
  `crate::models` and CubeCL kernels from `crate::kernels`. GGUF, tokenization,
  weight layouts, and the KV cache live in separate modules.
- **Topology-aware multi-tier runtime.** Eight runtime modules separate physical
  backing capacity, alias-safe budgets, logical objects, HAL progress, fence-safe
  residency, cold-path planning, and hot-path execution:
  - `crate::topo` models `ResourceGraph` (`BackingGroup`, `AllocDomain`,
    `MappingAlias`, `ComputeNode`, verified `LinkEdge`, `ContentionGroup`) with
    `ProvenanceTag` quarantine and TOML validation.
  - `crate::ledger` enforces alias-deduplicated dual quotas, atomic reservations,
    1 Hz cgroup v2 page-cache budgeting, and daily NVMe TBW write guards.
  - `crate::objects` tracks logical objects, progressive quantization plane
    `Refines` dependencies, CoW `KvState` transitions, and recurrent checkpoints.
  - `crate::hal` defines queue, fence, `CompiledSubgraph` (`start-start-wait-wait`),
    `StorageIoBackend`, `TransportBackend`, and `.dubu` `ShardBacking` contracts.
  - `crate::residency` provides `ResidencyEngine`, `PoolAllocator`, lease tracking,
    and two-phase fence-safe `RetireQueue` reclamation with stale-CQE dropping.
  - `crate::plan` runs cold-path placement and crossover models (CPU vs H2D,
    prefix KV load vs recompute, `ContentionGroup` NPU throttling) and compiles
    immutable `ExecutionTemplate` plans (`UmaDirectPlan` zero-copy fast path vs
    `StagedHeteroPlan`).
  - `crate::sched` swaps epoch-compiled templates and executes steady-state decode
    without planner calls, heap allocations, or mutex locks.
  - `crate::sim` provides a quarantined deterministic discrete-event simulator,
    Belady MIN oracle, fault injection, and the 6 RFC Section G ablations (not
    depended on by `crate::engine` or `dubu-server`).
- **Serving.** `dubu-server` owns model residency (including Router Mode on-demand
  loading and sleep/wake), OpenAI/Anthropic routes (`/v1/chat/completions`,
  `/v1/embeddings`, `/v1/messages`, `/v1/responses`, `GET /v1/realtime`),
  `/admin/v1/*` control routes, `/healthz`, `/readyz`, `/metrics`, auth,
  admission checks, Pingap TLS supervision, and Compose overlay launch.
- **Media & Audio.** `dubu-server::media` keeps the prioritized job ledger (`P1_audio` >
  `P2_image` > `P3_video`) and sends image, video, TTS, and STT workflows to
  ComfyUI (or delegates speech/transcription to OpenAI-compatible HTTP
  upstreams). It can share the appliance's admission checks or run on its own.
- **Transport.** `crate::dist` provides in-process, TCP, cross-OS USB4-IP
  (Windows USB4NET / macOS Thunderbolt Bridge / Linux `thunderbolt-net`), and
  Linux `usb4-rdma` transports. [USB4 setup](usb4.md) covers both the
  heterogeneous Windows/macOS USB4-IP flow and the Linux daemon flow.
- **Tools.** `dubu bench` runs 4-tier evaluations, microbenchmarks (`crate::bench`),
  and quarantined topology ablations (`dubu bench hardware sim --seed 42`). `dubu doctor
  --topology <file>` validates RFC Section D.9 topology TOML files against
  physical provenance rules. `dubu models` builds, resolves, and verifies
  catalogs (`crate::catalog`). `crate::quant` handles quantization and budget
  solving. [Benchmark baselines](../benchmarks/README.md) include external
  `llama.cpp` comparisons.

Model, tuning, and media definitions live in [catalog](../catalog/).
[Deploy](../deploy/) holds the container and Compose files. For how
dubu-stack schedules work on integrated GPUs, read [How it works](engine/architecture.md),
[NPU Offloading on UMA](engine/npu.md), and [Stack Configuration](engine/configuration.md).
