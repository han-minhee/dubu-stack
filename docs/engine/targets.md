# Hardware targets

Dubu's text engine uses CubeCL. Start with `dubu info` to check the adapter and backend. The Linux appliance and its ComfyUI deployment use the AMD ROCm stack.

| Hardware | OS | Engine backend | Scope |
| --- | --- | --- | --- |
| AMD Strix Halo (`gfx1151`) | Linux | HIP | Primary target for text, the appliance, and ComfyUI |
| AMD Gorgon Halo (`gfx1151`) | Linux | HIP | Engine target |
| Intel Core Ultra (`IntelArcUma`) | Windows / Linux | WGPU / Vulkan | Engine target (`16..32` variable subgroup, Flex Mode topology-aware) |
| Apple Silicon | macOS | Metal | Engine target. Use native Metal or the WGPU build |
| Snapdragon X / X2 | Windows Arm64 | WGPU | Engine target. The Qwen3-0.6B Q8_0 quickstart ran on Adreno X2-90 |

The table lists intended workloads. See [theoretical reachable peak performance targets](peak-targets.md), [comprehensive device & multi-node matrix](device-matrix.md) for all supported/unseen silicon (including `64`/`128`/`192 GiB` Gorgon Halo, `M5 Ultra`, NVIDIA, Intel, and `4`-node clusters) and [benchmark tools](../../benchmarks/README.md) for reproducible comparisons.

## Build for a specific backend

Run these commands from the checkout. Use the same backend when running your model.

```sh
# AMD Linux with ROCm installed
cargo build --locked --release -p dubu-cli --no-default-features --features hip
./target/release/dubu --backend hip info

# Apple Silicon
cargo build --locked --release -p dubu-cli --no-default-features --features metal-native
./target/release/dubu --backend metal-native info
```

```powershell
# Windows Arm64
cargo build --locked --release -p dubu-cli
.\target\release\dubu.exe --backend wgpu info
```

For measured throughput, memory bandwidth and four-tier scores, see [fleet results in Linear](https://linear.app/minhee-dev/document/2026-12-21-fleet-rooflines-four-tier-scores-and-npu-measurements-3c98410e4fac).

[Run a model](../quickstart.md) · [NPU offloading](npu.md) · [Deploy the Linux appliance](../deployment.md)
