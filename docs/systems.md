# Tested systems

Verified builds and models across AMD, Apple, NVIDIA, Intel, and Qualcomm.

| System | OS | Backend | Build flag | Highlights |
| --- | --- | --- | --- | --- |
| **AMD Strix / Gorgon Halo** (`gfx1151`) | Linux | ROCm HIP · XDNA 2 | `--features hip` | Qwen4 `20gb` (`1,445.4 pp512` @ `85W`, `66.5 tg64` @ `120W`, `42.8 out_tok/s` cold `mb=512` / **`47.0` `C=1` & `58.8` `C=4` shared `66.2–66.4%` hit** @ `85W`, `67.4` `B=64`), Gemma 4 `Q4_K_M` (`91.5%` peak `208.3 GB/s` @ `100W`; `C=64` shared `3.28×` @ `85W`), Muse Glimmer (`547.9 pp512` `20gb` / `211.9 GB/s` `95.2%` peak `Q6_K_XL` @ `120W`; `L10 B=16 −25.4%`), NemoChonk `42gb` (`917.7 pp512`, `46.6 tg64` @ `120W`), `Qwen3-4B` Tier 3 **`76.5%`** (`humaneval+ 0.88`, `math500 0.84`, `ifeval 0.76`; `L10 B=16 +30.9%`), `STREAM 128M` Read **`241.4 GB/s` (`94.3%`)**, compact `Q4_K B=64` **`10.01 eff TF/s`** (`2.78×`), `MAGI-2` (`7.23×` DiT / `8.31×` TurboVAED), `wan2.2-ti2v-5b` (`1.97×`, `−49%` VRAM), XDNA 2 (`19.66 TF/s` pre-packed / `9.70` @ `120W` / `9.25` GPU-pack @ `85W` zero-copy / `10.06` @ `120W` / `7.92` @ `85W` concurrent) |
| **AMD Radeon 890M** | Linux | ROCm HIP | `--features hip` | Gemma 4 31B |
| **Intel Core Ultra 7 356H** (Panther Lake) | Windows / Linux | WGPU / Vulkan · NPU 5000 | default | Muse Glimmer `20gb` (`20.5 pp · 3.58 tg32`, **`+43.8%`**, `91.2%` Tier 3), Gemma 4 `Q4_K_M` (`14.7 pp · 2.78 tg32`, `91.2%` Tier 3), `Qwen3-4B` (`108.7 pp128` `compact=1`, `19.1 tg32`, Tier 3 **`76.5%`**), `STREAM 128M` Read **`287.0 GB/s`** (`Copy 363.1`), `Q8_0 SoA` `69.6 GB/s`, NPU 5000 (`1.03 TF/s` `256×4096²` / `0.97 TF/s` `GPU\|\|NPU 256×5376²` **`3.17×`**, zero `DEVICE_LOST`, live `hybrid` `36/36` `fb=0`) |
| **Apple M4** | macOS | Metal · ANE | `--features metal-native` | Muse Glimmer `Q4_K_XL` (**`50.5 pp · 6.59 tg64`**, `100.9 GB/s` — `99.4%`/`97.5%` of `llama.cpp`), Gemma 4 `20gb` (`36.6 pp · 5.48 tg64`), `Qwen3-4B` (`356.3 pp · 35.82 tg64`, `76.5%` Tier 3, `18/18` ANE parity, zero `auto` overhead), `STREAM 128M` Read `109.0 GB/s` (`90.9%`), `27B MLP` compact `103.5 GB/s` (`86.3%`), ANE (`3.64 TF/s` `256×4096²` / `3.78–4.09 TF/s` concurrent), NEON MoE (`149.8 GB/s` eff.) |
| **NVIDIA L4** (`24 GiB`, `sm_89`) | Linux | CUDA | `--features cuda` | `Qwen2.5-7B-Instruct` (`2,211.4 pp512 · 44.97 tg64`, `B=4` split-KV **`7.43×–7.47×` Attn / `2.30×–2.82×` layer**, `C=4` shared **`104.1`** (`+22.2%`) / `C=16` **`103.8`** (`+18.5%`) / `cold C=16` `80.6 tok/s`, `+62% C=1`, `+30–33% C=4` vs `vLLM`/`SGLang`, `2.7×–3.0×` less VRAM, `85.0%`/`80.0%` GSM8K, **`90.0%` HumanEval**), `27B MLP` compact `608.5 GB/s` (`2.70×`), `Qwen3-4B` (`3,202.2 pp512 · 62.42 tg64`, **`76.5%` Tier 3**), graphs `3.79×` |
| **Snapdragon X2 Elite** (`Adreno X2-90`) | Windows Arm64 | WGPU · Hexagon V81 | default | Muse Glimmer `20gb` (`29.1 pp · 6.29 tg32`, **`+15.7%`**), Gemma 4 `Q4_K_M` (`22.3 pp · 5.71 tg32`, `108.1 GB/s`, `−23.6%` launches), `Qwen3-4B` (`327.7 pp · 36.93 tg32`, `+17.7%`, `76.5%` Tier 3, `hybrid 76.7×`), `STREAM 64M` Read `2.31×` (`75.6 GB/s`), Hexagon V81 (`2.87 TF/s` Dual-HMX · `3.43 TF/s` concurrent `eta=0.90×`) |
| **Snapdragon 8 Elite** (`Adreno 830`) | Android 15 (`aarch64`) | WGPU / Vulkan | `--target aarch64-linux-android --features wgpu` | Cross-compiled NDK r28b PIE binary (`0` warnings); see [Android](engine/android.md) |
| **Cluster** (`2× Strix Halo`) | Linux / macOS / Windows | `usb4-rdma` / `usb4-ip` / TCP | `--features hip,usb4-rdma` | `mistral-5-flash-200gb` (`14.2 out_tok/s`, `1,541 ms` TTFT, `65.6–68.2°C` @ `85W`), `ling-3.3-flash-200gb` (`9.3 out_tok/s`, `2,282 ms` TTFT @ `85W`; Wave 0 `10.60 tok/s` ref), `deepseek-4-1-flash-200gb` (`12.3 out_tok/s`, `64–66°C` @ `85W`), `1.61 GB/s` link BW |

### Strix Halo Shared-PPT APU Tuning (`85W` / `85W`, `usb4-rdma` TP2)

On FEVM FAEX1 Strix Halo hosts (`BIOS V1.06`, no OS fan/PWM control), leaving CPU boost off with `powersave` and `dpm=auto` prevents CPU spin-wait from starving shared-PPT prefill:

| Model (`cold C=1`, `85W`/`85W`) | `boost=1, perf, dpm=high` | `boost=0, powersave, dpm=auto` | Delta |
| --- | ---: | ---: | --- |
| `mistral-5-flash-200gb` | `5.5 tok/s` · `8,725 ms` TTFT · `87.0°C` | **`14.2 tok/s`** · **`1,541 ms`** · **`68.2°C`** | **`+158%`, `5.66×` TTFT, `−18.8°C`** (`−29.7°C` vs `120W`) |
| `ling-3.3-flash-200gb` | `3.4 tok/s` · `14,148 ms` TTFT · `93.5°C` | **`9.3 tok/s`** · **`2,282 ms`** · **`68.2°C`** | **`+174%`, `6.20×` TTFT, `−25.3°C` (`−33W`)** |

Single-node `85W` GPU-bound large models show the same advantage (`gemma4-31b-20gb` `pp512 +2.8%/+3.4%`, `hw-npu` GPU `+9.8%`, `−2°C/−5W`). All 5/5 fleet backends (`gpu02` HIP, `mac01` Metal, L4 CUDA, `win01` Adreno, `win02` Intel Xe) match **`76.5%` (`26/34`)** on `Qwen3-4B-Q4_K_M` Tier 3 after preserving `<think>` tags.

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
