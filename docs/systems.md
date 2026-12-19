# Tested systems

These are the four hardware platforms verified end-to-end with Dubu's core models.

| System | OS | Backend | STREAM Read / Copy | Verified models |
| --- | --- | --- | ---: | --- |
| **AMD Strix Halo** (`gfx1151`, 64–128 GiB) | Linux | `rocm-hip` (`--features hip`) | `238.1 / 231.3 GB/s` | All four models (1-node and 2-node `usb4-rdma`) |
| **AMD Radeon 890M** (`gfx1150`) | Linux | `rocm-hip` (`--features hip`) | `81.2 / 69.3 GB/s` | Gemma 4 31B |
| **Apple M4** (`24 GiB`) | macOS | `metal-native` (`--features metal-native`) | `108.1 / 99.0 GB/s` | Qwen4-35B-A3B (with SSD offload) |
| **Qualcomm Snapdragon X2** (`Adreno X2-90`) | Windows Arm64 | `wgpu` (default) | `113.1 / 152.1 GB/s` | Gemma 4 31B, Qwen4-35B-A3B |

## Build and check your system

```sh
# Linux (AMD Strix Halo, Radeon 890M)
cargo build --locked --release -p dubu-cli --no-default-features --features hip

# macOS (Apple M4)
cargo build --locked --release -p dubu-cli --no-default-features --features metal-native

# Windows Arm64 (Snapdragon X2)
cargo build --locked --release -p dubu-cli
```

Check detected hardware and save a local bandwidth calibration once per machine:

```sh
dubu doctor
dubu info
dubu bench --synthetic --save-calibration
```

## Verified model throughput

Measurements come from [build targets](engine/targets.md), [quantization research](engine/quantization-research.md), and [catalog recipes](../catalog/recipes/):

| Model | System | Variant / tier | Prefill (`@512`) | Decode (`@512`) | Notes |
| --- | --- | --- | ---: | ---: | --- |
| **Qwen4-35B-A3B** | AMD Strix Halo | `dubu-20gb-ssd` (`.dubu`) | `668.9 tok/s` | `38.03 tok/s` | `100%` RULER, `0%` degen |
| **Qwen4-35B-A3B** | Snapdragon X2 | `dubu-20gb-ssd` (`.dubu`) | `99.4 tok/s` | `28.22 tok/s` | `100%` RULER, `0%` degen |
| **Qwen4-35B-A3B** | Apple M4 (`24 GiB`) | `flex16` + SSD PLE | `80.6 tok/s` | `23.97 tok/s` | `q8` KV, `100%` RULER |
| **Gemma 4 31B** | AMD Strix Halo | `dubu-28gb` (`.dubu`) | `128.4 tok/s` | `7.11 tok/s` | `89.6%` BW, `100%` RULER |
| **Gemma 4 31B** | 2× Strix Halo (TP=2) | `Q8_0` (`usb4-rdma`) | `216.7 tok/s` | `9.68 tok/s` | `92.1%` behavioral, `100%` RULER |
| **Gemma 4 31B** | Snapdragon X2 | `dubu-28gb-auto` (`.dubu`) | `19.3 tok/s` | `3.58 tok/s` | Auto `q8 -> q4` KV step-down, `100%` RULER |
| **Gemma 4 31B** | AMD Radeon 890M | `Q4_K_M` (`q8` KV) | `45.2 tok/s` | `2.22 tok/s` | `tg64`, `100%` RULER |
| **Mistral 5 Nano** | AMD Strix Halo | `dubu-56gb` (`.dubu`) | `170.6 tok/s` | `22.99 tok/s` | `1.94×` vs `MXFP4`, `100%` RULER |
| **Mistral 5 Nano** | AMD Strix Halo | `dubu-42gb` (`.dubu`) | `192.1 tok/s` | `25.62 tok/s` | `2.16×` vs `MXFP4`, `39.76 GiB` disk |
| **DeepSeek V4.1 Flash** | 2× Strix Halo (TP=2) | `200gb-2node` (`.dubu` + SSD Engram) | `123.5 tok/s` | `4.11 tok/s` | `89.06 GiB/node` resident over `usb4-rdma` |

See [Serve models](serving.md) to run these configurations or [Multi-node USB4](usb4.md) to connect two hosts.
