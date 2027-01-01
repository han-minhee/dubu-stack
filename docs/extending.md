# Extending dubu-stack

`dubu-stack` is organized as a strict layered Rust workspace so new model architectures, hardware backends, quantization formats, transports, and model/system-specific optimizations can be added without modifying unrelated layers.

## Workspace Layer Graph

```text
Layer 0 (host-only, zero GPU deps)
  dubu-core       core, topo, ledger, objects, hal, residency, plan, sched, sim, gguf, ext
Layer 1
  dubu-tokenizer  BPE / SentencePiece / chat templates
  dubu-catalog    model & profile catalog, Hub pulls, hardware fit
  dubu-kernels    CubeCL GPU/CPU kernels, HIPRTC runtime
Layer 2
  dubu-dist       TP/PP transports (TCP, USB4-IP, USB4-RDMA) + HIPRTC RDMA exchange
  dubu-kv         paged KV cache, radix prefix reuse, compaction, SSD spill
  dubu-npu        on-die NPU probes, calibration, and execution bridges (ANE, XDNA 2, Intel, Hexagon)
Layer 3
  dubu-models     LLM & native diffusion architectures, ModelFamilyRegistry, LoRA hooks
Layer 4
  dubu-engine     Engine lifecycle, continuous batching, speculative decoding, grammars
Layer 5
  dubu-bench      roofline, micro, layer, parity, and external benchmark harnesses
Layer 6
  dubu-quant      Row-Quad quantization, auto-calibration, LoRA folding
Layer 7 (public SDK & apps)
  dubu            thin public SDK facade (Model, ModelBuilder, optional `research` feature)
  dubu-server     headless OpenAI / Responses / Realtime / Media HTTP server
  dubu-cli        `dubu` CLI and Ops TUI
```

## Extension Seams

### 1. Model- or System-Specific Optimizations (`dubu_core::ext`)

Use `OptimizationRegistry` to layer composable `OptimizationPassSpec` overrides targeting any combination of:
- `TargetFamily` (e.g. `AmdRdna`, `AppleSilicon`, `NvidiaCuda`, `QualcommAdreno`, `IntelArc`, `Cpu`)
- Optional exact `arch_id` (e.g. `gfx1151`, `sm_120`, `apple-m4`)
- Optional `model_family` (e.g. `qwen4`, `gemma4`, `deepseek-v4.1`)

Matches are merged in ascending `priority` order so general hardware recipes provide defaults while narrow model+device optimizations override only the fields they tune.

### 2. New Model Architectures (`dubu_models::registry`)

1. Add a self-contained module under `crates/dubu-models/src/arch/<family>/` (or `diffusion/<engine>/`).
2. Register a `ModelFamilySpec` (canonical ID, aliases, `ModelCapabilityFlags` for `npu_bridge`, `prefix_cache`, `mtp_spec`, `lora`, `tensor_parallel`, `pipeline_parallel`, `diffusion`, `audio`) in `ModelFamilyRegistry`.
3. Add a catalog entry under `catalog/models/<family>.json` and thin size-tier profiles under `catalog/profiles/`.

### 3. New Hardware Backends / Accelerators

- Implement GPU kernels under `crates/dubu-kernels` behind a Cargo feature flag (`wgpu`, `vulkan`, `metal`, `metal-native`, `hip`, `cuda`, `cpu`) and register descriptor metadata with `AcceleratorDescriptor`.
- Add on-die NPU vendors under `crates/dubu-npu/src/backend/` and register their probe via `dubu_core::topo::register_npu_probe`.
- Load out-of-tree accelerators dynamically via the `DUBU_ACCEL_ABI_V1` plugin interface (`DUBU_ACCEL_PLUGINS`).

### 4. New Quantization Formats

- Implement pack/dequant math in `dubu-core` (host-only, zero GPU deps) and register format metadata via `QuantCodecSpec` (`name`, `bits_per_weight`, `block_size`, `group_alignment`, `supports_gpu_gemv`, `supports_cpu_simd`).
- Add GPU kernels in `dubu-kernels` and budget allocation / calibration logic in `dubu-quant`.

### 5. New Distributed Transports

- Implement `dubu_dist::CommBackend` (and optionally `dubu_core::hal::TransportBackend`) under `crates/dubu-dist/src/`.
- Expose it through `TransportKind` without touching `dubu-models` or `dubu-engine`.

### 6. Pluggable Media Backends (`dubu_server::media::backend`)

Implement `MediaBackend` (supporting `Image`, `Video`, `Tts`, `Stt`, `Music`, and `ThreeD`) and register it on `MediaService::register_backend(...)` (or attach individual loaded models to `NativeMediaBackend`). Configure routing via `media.backend = auto | native | comfyui`. Keep ComfyUI as the Day-0/long-tail worker while graduating proven latency-sensitive or embedded models into native `dubu-models` engines.

### 7. Custom SDK Consumers & Research Tools

- Standard embedding depends only on `dubu` (`Model::load`, `Model::builder()`).
- Research and post-training tools (such as `dubu-jjigae`) enable `dubu` with `features = ["research"]` to access `dubu::research::*` without exposing internal tooling crates.
- Keep unified WebUI/Studio features in `dubu-kimchi`, Heretic/abliteration in `dubu-jjigae`, Python research/macro-benchmarks in `dubu-elastic`, and formal/kernel verification in `dubu-verify`.

## Feature-Gated & Embedded Builds

All runtime crates default to full-featured builds (`wgpu` + `models-all`), while disabling default features lets you compile a small embedded engine for a single model family and hardware backend.

| Group | Features |
| --- | --- |
| Backends | `cpu`, `wgpu`, `vulkan`, `metal`, `metal-native`, `hip`, `cuda`, `usb4-rdma` |
| Frontier LLMs | `model-qwen4`, `model-gemma4`, `model-deepseek41`, `model-inkling2`, `model-minimax-m3`, `model-hy4-flash`, `model-ernie55`, `model-nemochonk`, `model-muse-glimmer`, `model-ling3`, `models-frontier` |
| Diffusion | `diffusion-core`, `model-flux3`, `model-krea2`, `model-magi2`, `model-minimax-h3`, `model-dreamlite2`, `diffusion` |
| Audio | `audio-core` (implies `diffusion-core`), `model-tinyasr`, `model-groova-music`, `model-llada3-live`, `model-drama3`, `audio` |
| Aggregates | `models-all`, `full` |
| `dubu` SDK | `research` (exposes `dubu::research::*`) |
| `dubu-server` | `media`, `realtime`, `gateway`, `full` |
| `dubu-cli` | `tui`, `serve`, `cluster` (implies `serve` + `dubu-server/gateway`), `quantize`, `bench`, `media`, `full` |

```sh
# Minimal embedded Qwen4 CPU engine (SDK crate only)
cargo check --no-default-features --features "cpu,model-qwen4" -p dubu

# Minimal single-model HTTP server (no media/realtime/gateway)
cargo check --no-default-features --features "cpu,model-qwen4" -p dubu-server

# Headless single-model CLI + server (no TUI, quantizer, or bench)
cargo check --no-default-features --features "cpu,model-qwen4,serve" -p dubu-cli

# Single diffusion engine without LLM frontier weights
cargo check --no-default-features --features "cpu,model-dreamlite2" -p dubu-models

# Full default CLI + server + TUI + all models
cargo build --locked --release -p dubu-cli
```
