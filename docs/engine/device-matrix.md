# Hardware & Multi-Node Matrix

`dubu-stack` selects kernels, memory budgets, concurrency, and cluster splits from detected hardware capabilities, RAM tier, and saved calibration (`--save-calibration`). Forward-generation architectures (such as `gfx13xx+`, `sm_130+`, `M6+`, `Xe4+`) follow the same capability rules. Custom accelerators load via `DUBU_ACCEL_ABI_V1`.

## 1. Single-Node Hardware Matrix

| Device | Backend(s) | Subgroup / Shared | Dispatch Path | BW (est. / STREAM) | Defaults |
| --- | --- | --- | --- | --- | --- |
| **AMD Strix Halo** (`gfx1151`, 64–128 GiB) | `rocm-hip`, `wgpu` | Wave32 / `64 KiB` | `16×16×16` WMMA (`BK=64`), `Q8_0` vec4 GEMV, Wave32 FlashAttn | `256` (`238` STREAM) GB/s | `64G`: `≤8G` res, `ctx=12288`, `B=1024`; `128G`: `≤10G` res, `ctx=16384`, `B=1536` |
| **AMD Gorgon Halo** (`gfx1151–1153`, 64–192 GiB) | `rocm-hip`, `wgpu` | Wave32 / `64 KiB` | `16×16×16` WMMA + grouped MoE WMMA, split-KV FlashAttn | `307.2` GB/s | `64G`: `ctx=12288`, `B=1024`; `128G`: `ctx=16384`, `B=1536`; `192G`: `12G` res, `ctx=32768`, `B=2048` |
| **AMD Ryzen AI iGPU** (`890M`, `780M`, Krackan) | `rocm-hip`, `wgpu` | Wave32 / `32–64 KiB` | `16×16×16` WMMA (`BK=32/64`), `Q4_K` GEMV | `120` GB/s | `≤24G`: `ctx=4096`, `B=64`; `32–48G`: `ctx=8192`, `B=128` |
| **AMD RDNA 3/4 dGPU** (`RX 7900`, `RX 9070`/`R9700`) | `rocm-hip`, `wgpu` | Wave32 / `64 KiB` | `16×16×16` WMMA (`BK=64`), `128×128` `Q8_0` WMMA, `sdot4` | `480–960` GB/s | Discrete VRAM, `B=512` (`gfx1250+` safe WMMA guard) |
| **AMD CDNA** (`MI300X`/`MI325X`/`MI350X`) | `rocm-hip` | Wave64 / `64–160 KiB` | Wave64 MFMA (`F16`/`BF16`/`Q8_0` `64×64`) | `5300–8000` GB/s | HBM3/3E, `B=1024` |
| **Apple M1–M4** (`16–128 GiB`) | `metal-native`, `metal` | Wave32 / `32 KiB` | `8×8×8` CMMA (`BK=64`), `u4_f4` GEMV, fused RMSNorm | `100–546` (`M4`: `98.3`) GB/s | `24G`: `3.6G` res, `ctx=4096`; `64G`: `8G` res, `ctx=12288`; `128G`: `12G` res, `ctx=16384` |
| **Apple M3–M5 Ultra** (`192–512 GiB`) | `metal-native`, `metal` | Wave32 / `32 KiB` | `8×8×8` CMMA `64×64` + `cmma8` FlashAttn + `u4_f4` GEMV | `800–1200` GB/s | Capped `16G` macOS reserve, `ctx=32768`, `B=512`, `sync=8L` |
| **Apple M5** (`24–128+ GiB`) | `metal-native`, `metal` | Wave32 / `32 KiB` | Metal 4 `cooperative_tensor` + `8×8×8` CMMA | `153.6–614.4` GB/s | `B=128–256`, `sync=8L` |
| **Snapdragon X / 8 Elite** (`Adreno X1/X2/X3/830`) | `wgpu`, `dx12` | Wave64 / `32 KiB` | Wave64 `row4` GEMV + `OpSDot` DP4A prefill, `sync=16L` | `134–256` (`X2-90`: `154.8`) GB/s | `32–48G`: `4–4.8G` res, `ctx=8192`, `B=64`; WDDM fix via `dubu doctor --fix wddm` |
| **NVIDIA Unified** (`DGX Spark GB10`, `Jetson`) | `cuda`, `wgpu-vulkan` | Warp32 / `≥48 KiB` | `16×16×16` WMMA, `cp.async` (`sm_90+`), CUDA graphs, DP4A | `273` GB/s (`GB10`) | `GB10`: `≤10G` res, `ctx=16384`, `B=512`; Jetson: `B=256` |
| **NVIDIA RTX Blackwell / Ada** (`5090`, `4090`, `L4`, `T4`) | `cuda`, `wgpu-vulkan`, `dx12` | Warp32 / `≥48 KiB` | `BK=64` BF16/FP8 WMMA, `64×64` `Q4_K` WMMA, DP4A decode, CUDA graphs | `300–1792` (`L4`: `259`) GB/s | Discrete VRAM, `B=512` (`8.40×` `Q6_K` batch decode, `3.79×` L4 graphs) |
| **NVIDIA Data Center** (`A100`, `H100/200`, `B200/300`, `GH/GB`) | `cuda` | Warp32 / `≥48 KiB` | `cp.async` BF16/FP8/`Q8_0` WMMA, CUDA graphs, DP4A decode | `2039–8000` GB/s | HBM / coherent memory, `B=1024` |
| **Intel Arc dGPU** (`B580`, `B570`, `A770`) | `wgpu-vulkan`, `dx12` | Xe16 / `64 KiB` | XMX DPAS (`BK=64`), fused SwiGLU/FWHT, SIMD16 GEMV | `380–560` GB/s | Discrete VRAM, `B=256` |
| **Intel Core Ultra** (`Lunar`/`Panther`/`Arrow Lake`) | `wgpu-vulkan`, `dx12` | Xe16/32 / `32–48 KiB` | XMX (`BK=32/64`), fused SwiGLU/FWHT, `vec4` `Q6_K` GEMV | `136–153.6` GB/s | UMA `32–96G`, `B=128–256`, `sync=8L`, Intel NPU hybrid |
| **ARM Mali / Immortalis** (`G715–G925`) | `wgpu-vulkan` | Warp16 / `16–32 KiB` | `cube_dim=128` GEMV, tiled GEMM, FlashAttn | `68–85` GB/s | `≤24G`, `ctx=4096`, `B=64`, `sync=8L` |
| **CPU Fallback** (`x86_64` / `aarch64`) | `cpu` | Scalar/SIMD | Generic CubeCL CPU kernels | `~50` GB/s | `ctx=4096`, `B=32` |

### Live On-Die NPU Coverage (4/4 Vendors)

No mandatory compile-time SDK links are required. Run `dubu bench hardware npu --save-calibration` to calibrate. See [NPU offloading](npu.md).

| Hardware | NPU | Runtime | Zero-Copy Path | Verified Result |
| --- | --- | --- | --- | --- |
| **Apple M4** (24 GiB UMA) | ANE (`38 TOPS`) | CoreML (MILSpec v7) | `IOSurface` (64 B) | `3.64–3.71 TF/s` NPU · **`3.78–4.09 TF/s`** concurrent (`18/18` exact) |
| **AMD Strix / Gorgon Halo** | XDNA 2 (`58 TOPS`) | XRT (`bfp16ebs8`) | `dma-buf` / pinned stage | `19.66 TF/s` pre-packed · `9.70` (`120W`) / `9.25` (`85W`) zero-copy · **`10.06`** (`120W`) / `7.92 TF/s` (`85W`) concurrent |
| **Snapdragon X2 Elite** | Hexagon V81 (`80 TOPS`) | QNN HTP (Dual-HMX) | FastRPC shared mem | `2.87 TF/s` Dual-HMX · **`3.43 TF/s`** concurrent (`eta=0.90×`, `24/24` exact) |
| **Intel Core Ultra 7 356H** | NPU 5000 (`50 TOPS`) | OpenVINO C runtime | Level Zero USM / `dma-buf` | **`1.03 TF/s`** (`256×4096²`) · **`0.97 TF/s`** (`256×5376²`, **`3.17×`** w/ `5376` direct, zero `DEVICE_LOST`) |

*Note:* `DUBU_Q4K_COMPACT=1` (`148 B/blk` vs `160 B/blk`) speeds up large MLP/prefill across L4 (`2.70×` `27B MLP`), `gfx1151` (`2.78×` `Prefill B=64`, `10.01 eff TF/s`), Adreno X2-90 (`+26.9%`), Apple M4 (`103.5 GB/s`), and Intel Xe (`Qwen3-4B pp128` `108.66 tok/s`, `−7.50%` VRAM). On Strix Halo shared-PPT APUs (`85W`), `boost=0, powersave, dpm=auto` is recommended for TP2 and GPU-bound 30B+ serving (`docs/systems.md`). On Intel Xe `wgpu` (`cmma_f16=false`), dynamic `BM=16/32/64` M-tile sizing (`01b9cab5`) lifted `hw-synthetic` (`STREAM 128M` `287.0 / 363.1 GB/s`, `Q8_0 SoA 69.6 GB/s`) with exact `24/24` parity, while `Qwen3-4B L0 FFN` stayed flat at `10.7–11.7 ms` across `B=16..64` — showing small-M prefill is weight-dequant / non-DPAS limited rather than `BM`-padding-bound.

## 2. Multi-Node Cluster Support (`2`, `4`, and `8` Nodes)

Distributed TP and PP run across `usb4-rdma`, `tcp`, and `inproc` for any `world_size >= 2`.

- **Ping-pong RDMA receive slots:** 2-node runs split the receive buffer in half for zero-copy exchanges. Clusters with 3+ nodes partition each half into `world_size` disjoint slots so all peers write concurrently without collisions.
- **Fused BF16 AllReduce + RMSNorm:** Supported models (`Gemma4`, `Hy4Flash`, `MiniMaxM3`, `Ling3`, `DeepSeekV41`) exchange BF16 partials directly and fuse peer addition into RMSNorm, residual, FWHT, and `Q8_1` quantization kernels. On dual Strix Halo (`usb4-rdma`), fused TP2 raised link bandwidth to `1.61 GB/s` (`+23.8%`) and `ling-3-3-flash` decode to `10.60 tok/s` (`+23.8%`) with `−72.2%` kernel launches.
- **Catalog support:** `dubu serve --catalog` supports `world_size >= 2` for both TP and PP.

## 3. Persisted First-Run Calibration (Schema v3)

Run once on each new device or driver release:

```sh
dubu bench hardware autotune --save-calibration
dubu bench hardware synthetic --save-calibration
dubu bench hardware npu --save-calibration
dubu bench hardware rdma --save-calibration
```

Results save to `%LOCALAPPDATA%\dubu\hw\<fingerprint>.json` (Windows) or `~/.cache/dubu/hw/<fingerprint>.json` (Linux/macOS, respecting `$XDG_CACHE_HOME`). Set `DUBU_NO_HW_CACHE=1` to bypass cached values. Custom accelerators load automatically via `DUBU_ACCEL_ABI_V1` (`DUBU_ACCEL_PLUGINS` or `~/.local/share/dubu/plugins`).

## 4. Heterogeneous Multi-Node Computing

Mix OSes, backends, memory sizes, and interconnects (for example, Linux Strix Halo + macOS M5 Ultra + Windows Snapdragon/RTX/Arc) with automatic placement:

- **Discovery:** Each rank advertises OS, arch, allocatable RAM, bandwidth, FP16 TFLOPS, backend, and local `usb4-rdma` / `usb4-ip` addresses.
- **Auto mode & transport (`--dist-mode auto --transport auto`):** Picks tensor parallelism only when every node fits the model + KV, shares `usb4-rdma`, and stays within `1.35×` bandwidth/memory skew; otherwise selects pipeline parallelism. Uses `usb4-rdma` where paired, multi-stream `usb4-ip` (4 TCP stripes) across OSes over USB4 cables, and LAN TCP elsewhere. Override with `--transport usb4` (`usb4-ip`) or `--transport tcp`.
- **Layer placement (`--layer-split auto --hetero-policy <balanced|memory|bandwidth>`):** `balanced` (default) weights ~95% bandwidth / ~5% compute within each node's RAM budget while pinning embeddings, output head, and Gemma 4 KV-shared tails. `memory` splits by free RAM; `bandwidth` optimizes steady-state decode.
- **Mixed-OS example (3 nodes):**

```sh
# Rank 0 (Linux Strix Halo / ROCm coordinator)
DUBU_NODE_NAME=linux-halo dubu -s cluster.mode=auto -s cluster.transport=auto \
  -s cluster.layer_split=auto -s cluster.hetero_policy=balanced \
  -s cluster.world_size=3 -s cluster.rank=0 -s cluster.bootstrap=10.0.0.10:42100 \
  serve model.gguf

# Rank 1 (macOS M5 Ultra / Metal worker)
DUBU_NODE_NAME=mac-m5ultra dubu -s cluster.mode=auto -s cluster.transport=auto \
  -s cluster.layer_split=auto -s cluster.hetero_policy=balanced \
  -s cluster.world_size=3 -s cluster.rank=1 -s cluster.bootstrap=10.0.0.10:42100 \
  cluster worker model.gguf

# Rank 2 (Windows Snapdragon or RTX / WGPU-Vulkan worker)
DUBU_NODE_NAME=win-client dubu -s cluster.mode=auto -s cluster.transport=auto \
  -s cluster.layer_split=auto -s cluster.hetero_policy=balanced \
  -s cluster.world_size=3 -s cluster.rank=2 -s cluster.bootstrap=10.0.0.10:42100 \
  cluster worker model.gguf
```

## 5. Execution Recipes (Universal Default & Setting-Specific Matrix)

`engine.recipe` (`--recipe <name>`, `DUBU_ENGINE__RECIPE`, or `dubu.toml`) defaults to `auto`, matching hardware, backend, RAM tier, and model architecture to the best built-in recipe or `universal`. Inspect with `dubu config recipes` (or `--json`).

| Recipe | Target / Scope | `rq_wmma` | `gpu_graph` | Key Overrides & Notes |
| --- | --- | --- | --- | --- |
| `universal` | Portable default (all GPUs) | `hybrid` (Wave32) / `fp16-only` | Gated | Safe fusions, reusable scratch, dense SSD guard |
| `strix-halo-gemma4` | Strix Halo (`gfx1151`) Gemma 4 | `hybrid` | `on` | `B=512`, fused GeGLU, coalesced `DQ3X` |
| `strix-halo-moe` | Strix Halo (`gfx1151`) MoE | `hybrid` | `on` | `B=512`, supertile MoE WMMA |
| `strix-halo-muse` | Strix Halo (`gfx1151`) MuseGlimmer | `fp16-only` | `on` | `B=512`, FP16 WMMA prefill for `DQ4–DQ6` |
| `gorgon-halo-uma` | Gorgon Halo (`gfx1152/53`, 64–192G) | `hybrid` | `on` | `B=512/1024/1536`, supertile MoE |
| `amd-rdna4-discrete` | RX 9070 / R9700 (`gfx1200/01`) | `hybrid` | `on` | `B=512`, Wave32 `WmmaI8Ops` v2 |
| `amd-rdna3-discrete` | RX 7900 / PRO W7900 (`gfx1100/01`) | `hybrid` | `on` | `B=512`, Wave32 WMMA + `sdot4` |
| `amd-cdna-datacenter` | MI300X / MI325X / MI350X (`gfx942/950`) | `fp16-only` | `on` | `B=1024`, Wave64 MFMA safe path |
| `amd-ryzen-igpu` | Ryzen AI iGPU (`890M`/`780M`) | `hybrid` | `on` | `B=128–256`, bounded scratch |
| `nvidia-dgx-spark` | DGX / RTX Spark (`GB10`, 128G UMA) | `hybrid` | `on` | `B=512`, CUDA graphs, DP4A |
| `nvidia-rtx-blackwell` | RTX 50-series / PRO 6000 (`sm_120`) | `hybrid` | `on` | `B=512`, GDDR7 CUDA graphs |
| `nvidia-rtx-ada` | RTX 40-series / L4 / L40S / T4 | `hybrid` | `on` | `B=512`, 16B-aligned WMMA + graphs |
| `nvidia-datacenter` | A100 / H100–200 / B200–300 / GH/GB | `hybrid` | `on` | `B=1024`, HBM/Grace tensor prefill |
| `nvidia-jetson-uma` | Jetson Thor / AGX Orin | `hybrid` | `on` | `B=256`, compact UMA scratch |
| `apple-silicon-uma` | Apple M1–M4 | `fp16-only` | `off` | Model-tier cap, `sync=4L`, `8×8` CMMA |
| `apple-m-ultra` | Apple M3 / M4 Ultra (192–512G) | `fp16-only` | `off` | `B=512`, `sync=8L` |
| `apple-m5-metal4` | Apple M5 / M6 Metal 4 | `fp16-only` | `off` | RAM-tier cap, `sync=8L`, Neural Accelerators |
| `intel-arc-discrete` | Intel Arc B580 / B570 / A770 | `fp16-only` | `off` | `B=256`, Xe16 XMX `BK=64` + fused SwiGLU/FWHT |
| `intel-core-ultra` | Core Ultra (Lunar / Panther / Arrow) | `fp16-only` | `off` | `B=128–256`, `sync=8L`, WDDM-safe cap |
| `snapdragon-adreno` | Snapdragon X / X2 / X3 / 8 Elite | `fp16-only` | `off` | `B=64`, `sync=16L`, Vulkan `OpSDot` DP4A |
| `arm-mali` | ARM Mali / Immortalis (`G715–G925`) | `fp16-only` | `off` | `B=64`, `sync=8L`, Warp16 GEMV |
| `cpu-fallback` | CPU (`x86_64` / `aarch64`) | `fp16-only` | `off` | `B=32`, `kv=q8` |
| `max-throughput` | Overlay | `hybrid` | `on` | Forces HIPRTC GEMV and all safe fusions |
| `low-memory` | Overlay | Inherit | Inherit | `B=128`, `kv=q4` |
| `long-context` | Overlay | Inherit | Inherit | `B=256`, `kv=q4` |
| `exact-parity` | Overlay | `fp16-only` | `off` | Disables graphs, INT8 WMMA, and fusions |

Define custom recipes in `dubu.toml` with `extends`:

```toml
[engine]
recipe = "my-halo-long"

[recipes.my-halo-long]
extends = "auto"
kv_dtype_hint = "q4"
max_batch_override = 256
```
