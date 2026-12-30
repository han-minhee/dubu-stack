# Tested systems

Verified builds and models across AMD, Apple, NVIDIA, Intel, and Qualcomm.

| System | OS | Backend | Build flag | Highlights |
| --- | --- | --- | --- | --- |
| **AMD Strix / Gorgon Halo** (`gfx1151`) | Linux | ROCm HIP · XDNA 2 | `--features hip` | Qwen4 (`1,102.4 pp512`, `58.19` / `67.4` `B=64`), Gemma 4 `20gb` (`277.4 pp512`, `49.1–51.1` `B=64`), Muse Glimmer (`326.0 pp512`), NemoChonk (`590.79 pp512`), `MAGI-2` (`7.23×` DiT / `8.31×` TurboVAED), `wan2.2-ti2v-5b` (`1.97×`, `−49%` VRAM), XDNA 2 (`19.66 TF/s` pre-packed / `8.27 TF/s` zero-copy / `7.52 TF/s` concurrent) |
| **AMD Radeon 890M** | Linux | ROCm HIP | `--features hip` | Gemma 4 31B |
| **Intel Core Ultra 7 356H** (Panther Lake) | Windows / Linux | WGPU / Vulkan · NPU 5000 | default | Muse Glimmer (`35.9 pp · 3.59 tok/s`), Gemma 4 `Q4_K_M` (`44.6 pp · 3.15–3.40` vs `2.88` `llama.cpp`), NPU 5000 (`1.41 TF/s` concurrent) |
| **Apple M4** | macOS | Metal · ANE | `--features metal-native` | Gemma 4 31B, Muse Glimmer (`20.8 pp · 3.19 tok/s`), Qwen4-35B-A3B, `Qwen3-4B` (`36.19 tok/s`, parity w/ `llama.cpp`), ANE (`4.17 TF/s` concurrent), NEON MoE (`149.8 GB/s` eff.) |
| **NVIDIA L4** (`24 GiB`, `sm_89`) | Linux | CUDA | `--features cuda` | `Qwen2.5-7B-Instruct` (`+62% C=1`, `+30–33% C=4` shared vs `vLLM`/`SGLang`, `2.7×–3.0×` less VRAM), `B=2..16` DP4A (`8.40×` `Q6_K`), graphs `3.79×` |
| **Snapdragon X2 Elite** (`Adreno X2-90`) | Windows Arm64 | WGPU · Hexagon V81 | default | Muse Glimmer, Gemma 4 `Q4_K_M` (`24.6 pp · 5.11 tok/s`), Hexagon V81 (`3.08 TF/s` · `2.64 TF/s` concurrent) |
| **Snapdragon 8 Elite** (`Adreno 830`) | Android 15 (`aarch64`) | WGPU / Vulkan | `--target aarch64-linux-android --features wgpu` | Cross-compiled NDK r28b PIE binary (`0` warnings); see [Android](engine/android.md) |
| **Cluster** (`2× Strix Halo`) | Linux / macOS / Windows | `usb4-rdma` / `usb4-ip` / TCP | `--features hip,usb4-rdma` | `ling-3-3-flash` TP2 (`10.60 tok/s`, `+23.8%`, `−72.2%` launches), `1.61 GB/s` link BW |

All non-default `--features` builds use `--no-default-features`. Check devices and save calibration once per host:

```sh
dubu --backend hip doctor        # or metal-native / cuda / wgpu
dubu doctor --fix npu
dubu config recipes
dubu bench hardware autotune --save-calibration
dubu bench hardware synthetic --save-calibration
dubu bench hardware npu --save-calibration
dubu bench hardware rdma --save-calibration
```

[Setup](setup.md) · [Serve models](serving.md) · [Configuration](engine/configuration.md) · [Device matrix](engine/device-matrix.md) · [NPU](engine/npu.md) · [USB4](usb4.md)
