# Hardware targets

Dubu's text engine uses CubeCL. Start with `dubu info` to check the adapter and backend. The Linux appliance and its ComfyUI deployment use the AMD ROCm stack.

| Hardware | OS | Engine backend | Scope |
| --- | --- | --- | --- |
| AMD Strix Halo (`gfx1151`) | Linux | HIP | Primary target for text, the appliance, and ComfyUI |
| AMD Gorgon Halo (`gfx1151`) | Linux | HIP | Engine target |
| Intel Core Ultra (`IntelArcUma`) | Windows / Linux | WGPU / Vulkan | Engine target (`16..32` variable subgroup, Flex Mode topology-aware) |
| Apple Silicon | macOS | Metal | Engine target. Use native Metal or the WGPU build |
| Snapdragon X / X2 | Windows Arm64 | WGPU | Engine target. The Qwen3-0.6B Q8_0 quickstart ran on Adreno X2-90 |

The table lists intended workloads. See [theoretical reachable peak performance targets](peak-targets.md), [comprehensive device & multi-node matrix](device-matrix.md) for all supported/unseen silicon (including `64`/`128`/`192 GiB` Gorgon Halo, `M5 Ultra`, NVIDIA, Intel, and `4`-node clusters) and [benchmark results](../../benchmarks/README.md) for the devices, models, and runtimes used in each measurement.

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
| `win01` (Adreno X2-90, Wave64, no HW FP16) | `wgpu` | `113.1` / `152.1 GB/s` (`49.6%` / `66.7%` of `228 GB/s`) | `Q4_K` `B=64`: `1.42 eff TFLOPS`; `MLP Gate/Up SoA k=1`: `93.8 GB/s`; `FlashAttn`: `25.4/17.3 GB/s` (warm) | `gemma-4-31B-it-Q4_K_M` (`--ctx 2560 --kv-dtype q4_h`): `pp64` `22.38 -> 22.19 tok/s`, `tg32` `4.93 -> 4.97 tok/s` (`100.27 GB/s`, `44.0%` of fixed `228 GB/s` SMBIOS cap) |
| `nas01` (`AMD Radeon 890M`, `gfx1150`, Wave32, WMMA) | `rocm-hip` | `81.2` / `69.3 GB/s` (`67.6%` / `57.8%` of `120 GB/s`) | `Q4_K Row-Pair`: `34.6 -> 61.2 GB/s`; `27B MLP >MALL`: `42.9 -> 67.4 GB/s`; `Q4_K B=64`: `1.26 -> 1.77 TFLOPS` | `gemma-4-31B-it-Q4_K_M` (`--ctx 4096 --kv-dtype q8_0`): `pp128` `44.13 -> 45.21`, **`tg32` `1.79 -> 2.19` (+22.3%)**, **`tg64` `1.82 -> 2.22 tok/s`** (`44.83 GB/s`, decode synced `579.71 -> 454.96 ms`) |
| `mac01` (Apple M4, `24 GiB`, Wave32, `8x8x8` CMMA) | `metal-native` | `108.1` / `99.0 GB/s` (`90.1%` / `82.5%` of `120 GB/s`) | `Q4_K B=64`: `1.89 -> 2.22 eff TFLOPS`; `27B MLP >MALL`: `92.7 -> 96.2 GB/s`; `uprog24` `B=128`: `5.8 GB/s` | `Qwen4-35B-A3B` (`qwen4-flex16`, `15.58 GiB` + `20.27 GiB` SSD PLE): `pp128` `78.77 -> 78.89`, `tg32` `22.65 -> 22.47`, **`tg64` `22.56 -> 23.97 tok/s`** (`54.16 GB/s`, `45.1%` peak) |
| `gpu01` (Strix Halo `gfx1151`, Wave32, `16x16x16` WMMA) | `rocm-hip` | `238.1` / `231.3 GB/s` (`93.0%` / `90.3%` of `256 GB/s`) | `Q4_K Row-Pair`: `198.7 -> 201.2 GB/s` (`78.6%` peak); `Q4_K B=64`: `3.82 -> 3.87 TFLOPS`; `Q8_0 GEMV`: `197.6 GB/s` | `Qwen4-35B-A3B-Q8_0`: **`pp128` `194.28 -> 455.75` (+134.6%)**, **`pp512` `502.55 -> 594.31 tok/s` (+18.3%)**, `tg32` `35.93 -> 36.31`; `gemma-4-31B-it-Q8_0`: `pp128` `113.93 -> 114.86`, `tg32` `6.47 tok/s` |
| `gpu01` + `gpu02` (TP=2 & PP=2 `usb4-rdma`) | `rocm-hip` | `512.0 GB/s` agg. est. | Auto PP MoE memory estimator, distributed `--profile` broadcast, `>= 24` tok/exp WMMA MoE threshold | TP=2 `gemma-4-31B-it-Q8_0`: `pp512` `208.72 -> 213.46`, `tg32` `10.41 tok/s`; PP=2 `Qwen4-35B-A3B-Q8_0`: **`pp128` `171.51 -> 452.50` (+163.8%)**, **`pp512` `476.64 -> 544.37` (+14.2%)**, `tg32` `33.38 tok/s` |

## Fleet 4-Tier Scoring Summary (`dubu eval`)

End-to-end 4-tier evaluation (`dubu eval run --tiers all`) and multi-objective Pareto ranking (`dubu eval frontier`) across `>= 31B` models (all runs reported `0.00%` behavioral degeneracy and `100%` RULER retrieval across every tested context length):

| Run Label | Target / Mode | Model / KV / Ctx | Tier 1 Prefill / Decode (tok/s) | Tier 2 PPL | Tier 3 Acc | RULER 100% | Pareto |
| --- | --- | --- | --- | ---: | ---: | --- | :---: |
| `win01-adreno-gemma4-31b-q4km` | `win01` (`wgpu`) | Gemma4-31B `Q4_K_M` / `Q4H` / `2560` | `512`: `19.9` / `4.69`; `2048`: `15.6` / `4.07` | `24.398` | `90.6%` (`29/32`) | `512`, `2048` | **PARETO** (Smallest `19.45 GiB`) |
| `nas01-890m-gemma4-31b-q4km` | `nas01` (`rocm-hip`) | Gemma4-31B `Q4_K_M` / `Q8_0` / `4096` | `512`: `45.5` / `2.17`; `2048`: `43.0` / `2.13` | `27.732` | `90.6%` (`29/32`) | `512`, `2048` | dominated |
| `mac01-m4-qwen4-35b-flex16` | `mac01` (`metal-native`, SSD) | Qwen4-35B `flex16` / `Q8_0` / `4096` | `512`: `80.6` / `23.11`; `2048`: `80.6` / `21.88` | **`4.178`** | `59.4%` (`19/32`) | `512`, `2048` | **PARETO** (Best PPL, `15.38 GiB` mem) |
| `gpu01-gpu02-tp2-gemma4-31b-q8` | `gpu01+gpu02` (TP=2 `usb4`) | Gemma4-31B `Q8_0` / `Q8_0` / `16384` | `512`: `216.7` / `9.68`; `2048`: `217.6` / `9.38`; `8192`: `194.8` / `8.87` | `25.033` | **`92.1%`** (`35/38`) | `512`, `2048`, `8192` | **PARETO** (Best Behavioral) |
| `gpu01-gpu02-pp2-qwen4-35b-q8` | `gpu01+gpu02` (PP=2 `usb4`) | Qwen4-35B `Q8_0` / `Q8_0` / `16384` | `512`: `543.3` / `30.32`; `2048`: `691.9` / `25.85`; `8192`: `724.2` / `30.58` | `4.285` | `68.4%` (`26/38`) | `512`, `2048`, `8192` | **PARETO** (Fastest) |

[Run a model](../quickstart.md) · [NPU offloading](npu.md) · [Deploy the Linux appliance](../deployment.md)
