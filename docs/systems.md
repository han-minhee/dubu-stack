# Tested systems

Verified hardware builds, build flags, and tested models across AMD, Apple, NVIDIA, Intel, and Qualcomm platforms.

| System | OS | Backend | Build flag | Tested models |
| --- | --- | --- | --- | --- |
| **AMD Strix Halo** (`gfx1151`) | Linux | ROCm HIP | `--no-default-features --features hip` | All four (1 & 2 nodes), appliance & ComfyUI |
| **AMD Gorgon Halo** (`gfx1151`) | Linux | ROCm HIP | `--no-default-features --features hip` | Engine target |
| **AMD Radeon 890M** | Linux | ROCm HIP | `--no-default-features --features hip` | Gemma 4 31B |
| **Intel Core Ultra** (`Core Ultra 7 356H`, Panther Lake `4-Xe3`) | Windows / Linux | WGPU / Vulkan | default | Muse Glimmer 1.5 (`20gb`), Gemma 4 31B `Q4_K_M` (`16..32` variable subgroup) |
| **Apple M4** | macOS | Metal | `--no-default-features --features metal-native` | Gemma 4 31B (`20gb`), Muse Glimmer 1.5 (`20gb`), Qwen4-35B-A3B (`periodic_batch_sync_stride = Some(4)` avoids 24 GiB timeouts) |
| **NVIDIA L4** (`24 GiB`, Ada) | Linux (GCP) | CUDA | `--no-default-features --features cuda` | CUDA kernel suite (`26/26` target tests, `98/98` full), `Q8_0` `557.5 GB/s`, `DQ4` `602.2 GB/s`, `RQ WMMA` `5,958 GFLOP/s` |
| **Snapdragon X / X2** (`Adreno X2-90`) | Windows Arm64 | WGPU | default | Muse Glimmer 1.5 (`20gb`), Gemma 4 31B `Q4_K_M`, Qwen4-35B-A3B (32 KiB shared-memory limit) |

Check detected hardware, list execution recipes, and save a local calibration once per machine:

```sh
dubu --backend hip doctor        # Linux AMD (or metal-native / cuda / wgpu)
dubu config recipes
dubu bench hardware --suite synthetic --save-calibration
```

For per-device memory reserves, batch caps, and automatic tuning rules, see [Stack configuration](engine/configuration.md) and the [Device matrix](engine/device-matrix.md).

See [Setup](setup.md) · [Serve models](serving.md) · [Device matrix](engine/device-matrix.md) · [NPU offloading](engine/npu.md) · [Multi-node USB4](usb4.md).
