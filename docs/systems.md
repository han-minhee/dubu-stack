# Tested systems

Verified builds and models across AMD, Apple, NVIDIA, Intel, and Qualcomm.

| System | OS | Backend | Build flag | Highlights |
| --- | --- | --- | --- | --- |
| **AMD Strix / Gorgon Halo** (`gfx1151`) | Linux | ROCm HIP · XDNA 2 | `--features hip` | Qwen4 `20gb` (`1,309.3 pp512`, `66.5 tg64` @ `120W`, `67.4` `B=64`), Gemma 4 `Q4_K_M` (`91.5%` peak `208.3 GB/s` @ `100W`; `C=64` shared `3.28×` @ `85W`), Muse Glimmer (`547.9 pp512` `20gb` / `211.9 GB/s` `95.2%` peak `Q6_K_XL` @ `120W`), NemoChonk `42gb` (`917.7 pp512`, `46.6 tg64` @ `120W`), `MAGI-2` (`7.23×` DiT / `8.31×` TurboVAED), `wan2.2-ti2v-5b` (`1.97×`, `−49%` VRAM), XDNA 2 (`19.66 TF/s` pre-packed / `9.70 TF/s` zero-copy / `10.06 TF/s` concurrent @ `120W`) |
| **AMD Radeon 890M** | Linux | ROCm HIP | `--features hip` | Gemma 4 31B |
| **Intel Core Ultra 7 356H** (Panther Lake) | Windows / Linux | WGPU / Vulkan · NPU 5000 | default | Muse Glimmer `20gb` (`19.0 pp · 2.49 tg32`, `91.2%` Tier 3), Gemma 4 `Q4_K_M` (`14.7 pp · 2.78 tg32`, `91.2%` Tier 3), NPU 5000 (`1.03 TF/s` `256×4096²` / `1.24×` `256×5376²`, zero `DEVICE_LOST`) |
| **Apple M4** | macOS | Metal · ANE | `--features metal-native` | Gemma 4 `20gb` (`36.3 pp · 5.49 tg64`), Muse Glimmer `Q4_K_XL` (`50.1 pp · 6.56 tg64`), `Qwen3-4B` (`356.2 pp · 35.82 tg64`, `18/18` ANE parity), ANE (`3.71 TF/s` NPU / `4.09 TF/s` concurrent), NEON MoE (`149.8 GB/s` eff.) |
| **NVIDIA L4** (`24 GiB`, `sm_89`) | Linux | CUDA | `--features cuda` | `Qwen2.5-7B-Instruct` (`2,211.4 pp512 · 44.97 tg64`, `C=4` shared `85.2` / `C=16` `87.6 tok/s`, `+62% C=1`, `+30–33% C=4` vs `vLLM`/`SGLang`, `2.7×–3.0×` less VRAM, `85.0%` GSM8K / `86.7%` HumanEval), `Qwen3-4B` (`3,202.2 pp512 · 62.42 tg64`), graphs `3.79×` |
| **Snapdragon X2 Elite** (`Adreno X2-90`) | Windows Arm64 | WGPU · Hexagon V81 | default | Muse Glimmer `20gb` (`27.3 pp · 5.43 tg32`), Gemma 4 `Q4_K_M` (`21.9 pp · 5.62 tg32`, `99.8%` peak), Hexagon V81 (`2.49 TF/s` Dual-HMX · `3.24 TF/s` concurrent) |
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
