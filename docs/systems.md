# Tested systems

Verified hardware builds, build flags, and tested models across AMD, Apple, Intel, and Qualcomm unified-memory platforms.

| System | OS | Backend | Build flag | Tested models |
| --- | --- | --- | --- | --- |
| **AMD Strix Halo** (`gfx1151`) | Linux | ROCm HIP | `--no-default-features --features hip` | All four (1 & 2 nodes), appliance & ComfyUI |
| **AMD Gorgon Halo** (`gfx1151`) | Linux | ROCm HIP | `--no-default-features --features hip` | Engine target |
| **AMD Radeon 890M** | Linux | ROCm HIP | `--no-default-features --features hip` | Gemma 4 31B |
| **Intel Core Ultra** (`IntelArcUma`) | Windows / Linux | WGPU / Vulkan | default | Engine target (`16..32` variable subgroup) |
| **Apple M4** | macOS | Metal | `--no-default-features --features metal-native` | Qwen4-35B-A3B (`gemma-4-31b-20gb` times out on 24 GiB M4) |
| **Snapdragon X / X2** | Windows Arm64 | WGPU | default | Gemma 4 31B, Qwen4-35B-A3B (32 KiB shared-memory limit) |

Check detected hardware and save a local calibration once per machine:

```sh
dubu --backend hip doctor        # Linux AMD (or metal-native / wgpu)
dubu bench hardware --suite synthetic --save-calibration
```

For per-device memory reserves, batch caps, and automatic tuning rules, see [Stack configuration](engine/configuration.md) and the [Device matrix](engine/device-matrix.md).

See [Setup](setup.md) · [Serve models](serving.md) · [Device matrix](engine/device-matrix.md) · [NPU offloading](engine/npu.md) · [Multi-node USB4](usb4.md).
