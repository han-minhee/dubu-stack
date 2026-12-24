# Formats

Dubu runs standard GGUF models directly and uses `.dubu` as its native unified-memory container.

## Model formats

| Format | Input | Serve directly | Quantize input |
| --- | --- | :---: | :---: |
| **GGUF** | `.gguf` | Yes | Yes |
| **Dubu native** | `.dubu` | Yes | No |
| **Safetensors** | Dir with `model.safetensors.index.json` | No | Yes |

## Supported quantizations

### GGUF weights

| Family | Formats | Notes |
| --- | --- | --- |
| **Float & FP8** | `F32`, `F16`, `BF16`, `F8_E4M3` | Full, half, and 8-bit floating point |
| **Legacy GGML** | `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0` | Fixed-block integer quantization |
| **K-quants** | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` | Super-block mixed quantization |
| **I-quants** | `IQ3_XXS`, `IQ4_NL`, `IQ4_XS` | Low-bit importance quantization |
| **FP4** | `MXFP4`, `NVFP4` | Microscaled 4-bit floating point |

### Dubu native (`.dubu`)

Built around GPU-aligned Row-Quad formats — see [Quantization](quantization.md).

| Format | Precision | Role |
| --- | --- | --- |
| `DQ2_64` | 2-bit (64-block) | Compact cold experts |
| `DQ2` | 2-bit | Low-bit experts |
| `DQ3` | 3-bit | Mid-tier weights and experts |
| `DQ3X` | 3-bit + outliers | Heavy-tailed 3-bit layers |
| `DQ4` | 4-bit (progressive) | Default UMA 4-bit weights |
| `DQ4R` | 4-bit (residual) | Two-stage residual 4-bit |
| `DQ5` | 5-bit | Sensitive layers |
| `DQ6` | 6-bit | Near-lossless layers |
| `DQ8` | 8-bit | High-precision layers |

### KV cache (`--kv-dtype`)

| Flag | Precision | Notes |
| --- | --- | --- |
| `f16` | 16-bit float | Uncompressed baseline |
| `q8` | 8-bit | Default on all models |
| `q4` | 4-bit (rotated) | Compact long-context cache on supported models |
| `k4v3` | 4-bit K / 3-bit V (rotated) | Lower memory with balanced quality |
| `k4v2` | 4-bit K / 2-bit V (rotated) | Maximum context compression |

## `.dubu` file structure

Pass a `.dubu` directory to `dubu serve <dir>` and Dubu resolves files automatically by filename:

| Filename pattern | Role | When used |
| --- | --- | --- |
| `model.dubu` or `<name>.dubu` | Model weights | Single-node serving |
| `rank<r>-of-<w>.dubu` | Rank shard | Multi-node serving (rank `r` of `w`) |
| `engram.dubu` | Engram table | Optional offloaded table (auto-detected) |

```text
# Single-node
model-dir/
  model.dubu

# Multi-node with offloaded Engram table
model-dir/
  rank0-of-2.dubu
  rank1-of-2.dubu
  engram.dubu
```

Inside each `.dubu` file:

- **Header + manifest:** `DUBU` magic preamble followed by a JSON manifest with tensor shapes, dtypes, offsets, and storage tiers.
- **Resident tensors:** Aligned weight payloads laid out for direct GPU reads.
- **Cold tensors / tables:** Page-aligned payloads streamed from NVMe when SSD offload is enabled.

## Sidecar files

| Extension | Created by | Purpose |
| --- | --- | --- |
| `.dubu::npu` | NPU runtime | Compiled NPU context cache |
| `.dubu-log` | `dubu bench snapshot --kind logits` | Reference logits snapshot |
| `.dubu-act` | `dubu bench snapshot --kind acts` | Reference layer-activation snapshot |

[Serve models](serving.md) · [Quantization](quantization.md) · [Why dubu-stack](why-dubu.md) · [Multi-node USB4](usb4.md)
