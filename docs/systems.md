# Tested systems

| System | OS | Backend | Tested models |
| --- | --- | --- | --- |
| **AMD Strix Halo** | Linux | `hip` | All four (1 & 2 nodes) |
| **AMD Radeon 890M** | Linux | `hip` | Gemma 4 31B |
| **Apple M4** | macOS | `metal-native` | Qwen4-35B-A3B |
| **Snapdragon X2** | Windows Arm64 | `wgpu` | Gemma 4 31B, Qwen4-35B-A3B |

Check detected hardware and save a local calibration once per machine:

```sh
dubu doctor
dubu info
dubu bench --synthetic --save-calibration
```

See [Serve models](serving.md) · [Multi-node USB4](usb4.md).
