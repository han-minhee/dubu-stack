# Tested systems

| System | OS / Backend | STREAM (R/W) | Models |
| --- | --- | ---: | --- |
| **AMD Strix Halo** (`gfx1151`, 64–128 GiB) | Linux · `hip` | `238.1 / 231.3 GB/s` | All four (1 & 2 nodes) |
| **AMD Radeon 890M** (`gfx1150`) | Linux · `hip` | `81.2 / 69.3 GB/s` | Gemma 4 31B |
| **Apple M4** (`24 GiB`) | macOS · `metal-native` | `108.1 / 99.0 GB/s` | Qwen4-35B-A3B (SSD) |
| **Snapdragon X2** (`Adreno X2-90`) | Windows Arm64 · `wgpu` | `113.1 / 152.1 GB/s` | Gemma 4 31B, Qwen4-35B-A3B |

```sh
dubu doctor
dubu info
dubu bench --synthetic --save-calibration
```

## Verified throughput (`@512`)

| Model | System | Variant | Prefill | Decode | Notes |
| --- | --- | --- | ---: | ---: | --- |
| Qwen4-35B-A3B | Strix Halo | `dubu-20gb-ssd` | `668.9` | `38.03` | `100%` RULER |
| Qwen4-35B-A3B | Snapdragon X2 | `dubu-20gb-ssd` | `99.4` | `28.22` | `100%` RULER |
| Qwen4-35B-A3B | Apple M4 | `flex16` + SSD | `80.6` | `23.97` | `q8` KV, `100%` RULER |
| Gemma 4 31B | Strix Halo | `dubu-28gb` | `128.4` | `7.11` | `89.6%` BW |
| Gemma 4 31B | 2× Strix Halo (TP=2) | `Q8_0` | `216.7` | `9.68` | `92.1%` behavioral |
| Gemma 4 31B | Snapdragon X2 | `dubu-28gb-auto` | `19.3` | `3.58` | auto `q4` KV |
| Gemma 4 31B | Radeon 890M | `Q4_K_M` | `45.2` | `2.22` | `tg64`, `q8` KV |
| Mistral 5 Nano | Strix Halo | `dubu-56gb` | `170.6` | `22.99` | `1.94×` vs `MXFP4` |
| Mistral 5 Nano | Strix Halo | `dubu-42gb` | `192.1` | `25.62` | `2.16×` vs `MXFP4` |
| DeepSeek V4.1 Flash | 2× Strix Halo (TP=2) | `200gb-2node` | `123.5` | `4.11` | `89.06 GiB/node` |

All throughput numbers are in `tok/s`. See [Serve models](serving.md) · [Multi-node USB4](usb4.md).
