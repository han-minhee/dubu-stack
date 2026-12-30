# Tested systems

Verified hardware builds, build flags, and tested models across AMD, Apple, NVIDIA, Intel, and Qualcomm platforms.

| System | OS | Backend | Build flag | Tested models |
| --- | --- | --- | --- | --- |
| **AMD Strix Halo & Gorgon Halo** (`gfx1151`) | Linux | ROCm HIP · XDNA 2 NPU | `--no-default-features --features hip` | Qwen4 (`1,102.4 pp512`, `58.19` peak / `67.4` `B=64`), Gemma 4 `20gb` (`277.4 pp512`, `49.1–51.1` `B=64`), Muse Glimmer (`326.0 pp512` `+13.8%`), NemoChonk (`590.79 pp512`), `MAGI-2` (`7.23×` DiT / `8.31×` TurboVAED), `wan2.2-ti2v-5b` (`1.97×` / `−49%` VRAM), AMD XDNA 2 (`19.66 TF/s` pre-packed / `8.27 TF/s` zero-copy / `7.52 TF/s` concurrent · `16/16` exact) |
| **AMD Radeon 890M** | Linux | ROCm HIP | `--no-default-features --features hip` | Gemma 4 31B |
| **Intel GPU** (`Core Ultra 7 356H`, Panther Lake `4-Xe3`) | Windows / Linux | WGPU / Vulkan · Intel NPU 5000 | default | Muse Glimmer 1.5 (`35.9 pp · 3.59 tok/s`), Gemma 4 31B `Q4_K_M` (`44.6 pp · 3.35 tok/s`; `3.15–3.40` vs `2.88 tok/s` `llama.cpp`, `+9.4%..+18.1%`), Intel NPU 5000 (`1.41 TF/s` concurrent · `24/24` exact) |
| **Apple Silicon** (`Apple M4`) | macOS | Metal · Apple ANE | `--no-default-features --features metal-native` | Gemma 4 31B, Muse Glimmer 1.5 (`20.8 pp · 3.19 tok/s`), Qwen4-35B-A3B, `Qwen3-4B` (`36.19 tok/s`, `1.00×` `llama.cpp` decode parity), Apple M4 ANE (`4.17 TF/s` concurrent · `32/32` exact), NEON+DotProd CPU MoE (`149.8 GB/s` eff. `Q8_0SoA` / `29.4 GB/s` `UProg24`) |
| **NVIDIA** (`L4 24 GiB`, Ada `sm_89`) | Linux | CUDA | `--no-default-features --features cuda` | `Qwen2.5-7B-Instruct` serve (`+62% C=1`, `+30–33% C=4` shared vs `vLLM 0.36` / `SGLang 1.0.1`, `2.7×–3.0×` less VRAM), `BK=64` WMMA + `B=2..16` DP4A (`8.40×` Q6K), graphs `3.79×` |
| **Snapdragon X Series** (`Adreno X2-90`) | Windows Arm64 | WGPU · Hexagon V81 | default | Muse Glimmer 1.5, Gemma 4 31B `Q4_K_M` (`24.6 pp · 5.11 tok/s`), Hexagon V81 Dual-HMX (`3.08 TF/s` · `2.64 TF/s` `GPU \|\| NPU`) |
| **Snapdragon 8 Elite** (`Adreno 830`, Android 15 / API 35) | Android (`aarch64`) | WGPU / Vulkan | `--target aarch64-linux-android --no-default-features --features wgpu` | Cross-compiled NDK r28b PIE binary verified with `0` warnings; see [Android cross-build](engine/android.md) |
| **Multi-node Cluster** (`2× Strix Halo`) | Linux / macOS / Windows | `usb4-rdma` / `usb4-ip` / TCP | `--no-default-features --features hip,usb4-rdma` | `ling-3-3-flash` TP2 (`10.60 tg32` `+23.8%`, `−72.2%` launches), `usb4-rdma` `1.61 GB/s` (`+23.8%` BW) |

Check detected hardware, list execution recipes, and save a local hardware calibration (`measured_tflops_*`, `TileHints`, `RdmaLinkCalibration`) once per machine:

```sh
dubu --backend hip doctor        # Linux AMD (or metal-native / cuda / wgpu)
dubu doctor --fix npu            # install pinned minimal NPU runtimes
dubu config recipes
dubu bench hardware autotune --save-calibration
dubu bench hardware synthetic --save-calibration
dubu bench hardware npu --save-calibration
dubu bench hardware rdma --save-calibration
```

For per-device memory reserves, batch caps, and automatic tuning rules, see [Stack configuration](engine/configuration.md) and the [Device matrix](engine/device-matrix.md).

See [Setup](setup.md) · [Serve models](serving.md) · [Device matrix](engine/device-matrix.md) · [NPU offloading](engine/npu.md) · [Multi-node USB4](usb4.md).
