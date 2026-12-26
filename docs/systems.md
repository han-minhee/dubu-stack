# Tested systems

Use the last column to check what ran on each system. “Engine target” means no model test is listed.

| System | OS | Backend | Build flags | Test coverage |
| --- | --- | --- | --- | --- |
| **AMD Strix Halo** (`gfx1151`) | Linux | ROCm HIP | `--no-default-features --features hip` | Four models on one and two nodes, appliance and ComfyUI |
| **AMD Gorgon Halo** (`gfx1151`) | Linux | ROCm HIP | `--no-default-features --features hip` | Engine target |
| **AMD Radeon 890M** | Linux | ROCm HIP | `--no-default-features --features hip` | Gemma 4 31B |
| **Intel Core Ultra** (`IntelArcUma`) | Windows / Linux | WGPU / Vulkan | default | Engine target (`16..32` variable subgroup) |
| **Apple M4** | macOS | Metal | `--no-default-features --features metal-native` | Qwen3-4B, Gemma 4 31B (`20gb`), Muse Glimmer 1.5 (`20gb`), Qwen4-35B-A3B (`periodic_batch_sync_stride = Some(4)` avoids 24 GiB timeouts) |
| **NVIDIA L4** (`24 GiB`, Ada) | Linux (GCP) | CUDA | `--no-default-features --features cuda` | CUDA kernel suite (`98/98`), NemoChonk graphs (`12/12`), synthetic bench (`259.0 GB/s` STREAM) |
| **Snapdragon X / X2** | Windows Arm64 | WGPU | default | Gemma 4 31B, Qwen4-35B-A3B (32 KiB shared-memory limit) |

Run these commands once per machine to check the hardware and save a calibration.

```sh
dubu doctor
dubu bench hardware --suite synthetic --save-calibration
```

For per-device memory reserves, batch caps, and automatic tuning rules, see [Stack configuration](engine/configuration.md) and the [Device matrix](engine/device-matrix.md).

See [Setup](setup.md) · [Serve models](serving.md) · [Device matrix](engine/device-matrix.md) · [NPU offloading](engine/npu.md) · [Multi-node USB4](usb4.md).
