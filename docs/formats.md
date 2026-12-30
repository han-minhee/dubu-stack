# Formats

Dubu runs GGUF directly and uses `.dubu` as its unified-memory container.

## Model formats

| Format | Input | Serve | Quantize input |
| --- | --- | :---: | :---: |
| **GGUF** | `.gguf` | Yes | Yes |
| **Dubu native** | `.dubu` | Yes | No |
| **Safetensors** | Dir with `model.safetensors.index.json` | No | Yes |

## Quantizations

### GGUF weights

- **Float & FP8:** `F32`, `F16`, `BF16`, `F8_E4M3`
- **Legacy GGML:** `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`
- **K-quants:** `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`
- **I-quants:** `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`
- **FP4:** `MXFP4`, `NVFP4`

### Dubu native (`.dubu`)

GPU-aligned Row-Quad formats — see [Quantization](quantization.md):

| Format | Role |
| --- | --- |
| `DQ2_64` / `DQ2` | Cold 2-bit experts |
| `DQ3` / `DQ3X` | 3-bit / heavy-tailed layers |
| `DQ4` / `DQ4R` | Default 4-bit / two-stage residual |
| `DQ5` / `DQ6` / `DQ8` | Sensitive to high-precision layers |

### KV cache (`--kv-dtype`)

| Flag | Notes |
| --- | --- |
| `f16` | Uncompressed baseline |
| `q8` | Default on all models |
| `q4` | Rotated 4-bit cache |
| `k4v3` / `k4v2` | 4-bit K with 3-bit or 2-bit V |

## `.dubu` directory layout

Pass a directory to `dubu serve <dir>`; files resolve by name:

- `model.dubu` or `<name>.dubu` — single-node weights
- `rank<r>-of-<w>.dubu` — multi-node rank shard
- `engram.dubu` — optional SSD-offloaded Engram table (auto-detected)

Each file holds a `DUBU` magic preamble + JSON manifest (shapes, dtypes, offsets, tiers), aligned resident weights, and page-aligned cold payloads for NVMe streaming.

## Sidecar files

| Extension | Created by | Purpose |
| --- | --- | --- |
| `.dubu::npu` | NPU runtime | Compiled NPU context cache |
| `.dubu-log` | `dubu bench snapshot --kind logits` | Logits snapshot |
| `.dubu-act` | `dubu bench snapshot --kind acts` | Activation snapshot |

[Serve models](serving.md) · [Quantization](quantization.md) · [Why dubu-stack](why-dubu.md) · [Multi-node USB4](usb4.md)
