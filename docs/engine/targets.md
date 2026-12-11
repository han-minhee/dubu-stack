# Hardware targets

Dubu's text engine uses CubeCL. Start with `dubu info` to check the adapter and backend. The Linux appliance and its ComfyUI deployment use the AMD ROCm stack.

| Hardware | OS | Engine backend | Scope |
| --- | --- | --- | --- |
| AMD Strix Halo (`gfx1151`) | Linux | HIP | Primary target for text, the appliance, and ComfyUI |
| AMD Gorgon Halo (`gfx1151`) | Linux | HIP | Engine target |
| Intel Core Ultra (`IntelArcUma`) | Windows / Linux | WGPU / Vulkan | Engine target (`16..32` variable subgroup, Flex Mode topology-aware) |
| Apple Silicon | macOS | Metal | Engine target. Use native Metal or the WGPU build |
| Snapdragon X / X2 | Windows Arm64 | WGPU | Engine target. The Qwen3-0.6B Q8_0 quickstart ran on Adreno X2-90 |

The table lists intended workloads. See [comprehensive device & multi-node matrix](device-matrix.md) for all supported/unseen silicon (including `64`/`128`/`192 GiB` Gorgon Halo, `M5 Ultra`, NVIDIA, Intel, and `4`-node clusters) and [benchmark results](../../benchmarks/README.md) for the devices, models, and runtimes used in each measurement.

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

## Measured UMA Roofline & Model Throughput

Verified synthetic hardware ceilings (`dubu bench --synthetic`) and real-model benchmarks across the three target systems:

| Host / Device | Backend | STREAM Read / Copy | Synthetic Peaks | End-to-End Real Model (Before -> After) |
| --- | --- | --- | --- | --- |
| `win01` (Adreno X2-90, Wave64, no HW FP16) | `wgpu` | `115.9` / `154.8 GB/s` (`50.8%` / `67.9%` of `228 GB/s`) | `Q4_K` `B=64`: `0.05 -> 1.56 TFLOPS`; `Q4_K` Row-Quad: `81.7 -> 108.3 GB/s`; `FlashAttn`: `5.9/3.4 -> 33.1/21.0 GB/s` | `gemma-4-31B-it-Q4_K_M` (`--ctx 512`): `pp64` `22.73 tok/s`, `tg32` `5.14 -> 5.49 tok/s` (`110.90 GB/s`) |
| `mac01` (Apple M4, Wave32, `8x8x8` CMMA) | `metal-native` | `98.3` / `98.0 GB/s` (`81.9%` / `81.7%` of `120 GB/s`) | `Q4_K` `B=64`: `1.32 -> 2.21 TFLOPS`; `uprog24` `B=128`: `3.0 -> 5.8 GB/s`; `FlashAttn`: `7.9/6.1 -> 51.1/35.1 GB/s` | `Qwen3-4B-Q4_K_M`: `pp128` `136.63 -> 290.87`, `tg64` `29.04 -> 30.72 tok/s` (`84.02 GB/s`); `gemma-4-E2B-it-Q4_0`: `pp128` `617.87 -> 756.21`, `tg32` `47.77 -> 48.83 tok/s` |
| `gpu01` (Strix Halo `gfx1151`, Wave32, `16x16x16` WMMA) | `rocm-hip` | `238.0` / `230.5 GB/s` (`93.0%` / `90.0%` of `256 GB/s`) | `Q8_0` GEMV: `211.0 -> 235.7 GB/s` (`92.1%` peak); `Q4_K` `B=64`: `2.82 -> 3.82 TFLOPS`; `FlashAttn`: `7.9/4.4 -> 50.1/34.1 GB/s` | `Qwen4-35B-A3B-Q8_0`: `pp512` `591.09`, `tg64@512` `32.26 -> 33.04 tok/s`, canary `14.41 -> 17.75 tok/s`; `gemma-4-31B-it-Q8_0`: `pp512` `132.98`, `tg32` `6.56 tok/s` (`214.60 GB/s`) |
| `gpu01` + `gpu02` (TP=2 `usb4-rdma`) | `rocm-hip` | `512.0 GB/s` agg. est. | Fused AllReduce + RMSNorm + zero-alloc `read_bytes_into` BF16 exchange | `gemma-4-31B-it-Q8_0`: `pp128` `169.87 -> 174.94`, `tg32` `10.56 -> 10.64 tok/s`; `Hy4-flash-Q4_K_M`: `pp512` `83.14`, canary `10.50 -> 10.91 tok/s`; `M3.1-Flash` (`q4h`): `pp512` `138.77 / tg64 11.93`, `pp2048` `150.58 / tg64 9.72 tok/s` |

[Run a model](../quickstart.md) · [NPU offloading](npu.md) · [Deploy the Linux appliance](../deployment.md)
