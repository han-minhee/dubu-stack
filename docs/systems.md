# Tested systems

Verified hardware builds, build flags, and tested models across AMD, Apple, NVIDIA, Intel, and Qualcomm platforms.

| System | OS | Backend | Build flag | Tested models |
| --- | --- | --- | --- | --- |
| **AMD Strix Halo** (`gfx1151`) | Linux | ROCm HIP | `--no-default-features --features hip` | All four (1 & 2 nodes), NemoChonk super-tiles (`590.79 pp512`), Gemma 4 `Q4_K_M` (`10.39 tg64`), CDNA 3/4 MFMA & `gfx1250+` ISA-verified (`0` spills) |
| **AMD Gorgon Halo** (`gfx1151`) | Linux | ROCm HIP | `--no-default-features --features hip` | Engine target (capability-first numeric `ArchGen`) |
| **AMD Radeon 890M** | Linux | ROCm HIP | `--no-default-features --features hip` | Gemma 4 31B |
| **Intel Core Ultra** (`Core Ultra 7 356H`, Panther Lake `4-Xe3`) | Windows / Linux | WGPU / Vulkan | default | Muse Glimmer 1.5 (`35.9 pp · 3.59 tok/s`), Gemma 4 31B `Q4_K_M` (`44.6 pp · 3.35 tok/s`, Xe `BK=64` SIMD16/32) |
| **Apple M4** | macOS | Metal | `--no-default-features --features metal-native` | Gemma 4 31B, Muse Glimmer 1.5 (`20.8 pp · 3.19 tok/s`), Qwen4-35B-A3B (Metal `u4_f4` GEMV + `float4` fused RMSNorm, `sync=4L`) |
| **NVIDIA L4** (`24 GiB`, Ada) | Linux (GCP) | CUDA | `--no-default-features --features cuda` | CUDA suite (`Q8_0 557.5 GB/s`, `DQ4 602.2 GB/s`, fused Warp32 DP4A, `standard-full` graphs `3.58×`, `cp.async` for `sm_90+`) |
| **Snapdragon X / X2** (`Adreno X2-90`) | Windows Arm64 | WGPU | default | Muse Glimmer 1.5, Gemma 4 31B `Q4_K_M` (`24.6 pp · 5.11 tok/s`), Wave64 `Q4_K` + opt-in adaptive 15-bit DP4A (`32 KiB` shmem) |

Check detected hardware, list execution recipes, and save a local v2 calibration (`measured_tflops_*`, `TileHints`, `RdmaLinkCalibration`) once per machine:

```sh
dubu --backend hip doctor        # Linux AMD (or metal-native / cuda / wgpu)
dubu config recipes
dubu bench hardware --suite synthetic --save-calibration
dubu bench hardware --suite rdma --save-calibration
```

For per-device memory reserves, batch caps, and automatic tuning rules, see [Stack configuration](engine/configuration.md) and the [Device matrix](engine/device-matrix.md).

See [Setup](setup.md) · [Serve models](serving.md) · [Device matrix](engine/device-matrix.md) · [NPU offloading](engine/npu.md) · [Multi-node USB4](usb4.md).
