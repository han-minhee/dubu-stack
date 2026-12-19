# Formats

Dubu runs standard GGUF models directly and uses `.dubu` as its native unified-memory container.

## Model formats

| Format | Usage |
| --- | --- |
| **`.gguf`** | Run directly with `dubu serve` / `dubu run`, or convert with `dubu quantize`. |
| **`.dubu`** | Native UMA-aligned container (`DUBU` magic; also reads legacy `.dubu-shard` / `DBUS`). |
| **Safetensors dir** | Input directory with `model.safetensors.index.json` for `dubu quantize`. |

## Supported quantizations

| Scope | Formats |
| --- | --- |
| **GGUF weights** | `F32`, `F16`, `BF16`, `F8_E4M3`, `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_XXS`, `IQ4_NL`, `MXFP4`, `NVFP4` |
| **Dubu native (`.dubu`)** | `DQ2_64`, `DQ2`, `DQ3`, `DQ3X`, `DQ4`, `DQ4R`, `DQ5`, `DQ6`, `DQ8` (mixed per tensor via `dubu quantize --size <SIZE> --recipe budget`) |
| **KV cache (`--kv-dtype`)** | `f16`, `q8` (default), plus rotated `q4`, `k4v3`, `k4v2` on supported models |

## `.dubu` file structure

Pass a `.dubu` directory to `dubu serve -m <dir>` and Dubu resolves files by role from their filename:

```text
# Single-node
model-dir/
  model.dubu             # or <name>.dubu

# Multi-node with offloaded Engram table
model-dir/
  rank0-of-2.dubu        # rank 0 weights (or <stem>.rank0-of-2.dubu)
  rank1-of-2.dubu        # rank 1 weights (or <stem>.rank1-of-2.dubu)
  engram.dubu            # optional Engram table, auto-detected beside weights
```

Inside each `.dubu` file:

- **Header + manifest:** `DUBU` magic preamble followed by a JSON manifest with tensor shapes, dtypes, offsets, and storage tiers.
- **Resident tensors:** Aligned weight payloads laid out for direct GPU reads.
- **Cold tensors / tables:** Page-aligned payloads streamed from NVMe when SSD offload is enabled.

## Sidecar files

| Extension | Purpose |
| --- | --- |
| `.dubu-soa` | Cached GPU-repacked sidecar to speed up repeated `.gguf` loads. |
| `.dubu-npu` | Compiled NPU context cache. |
| `.dubu-log` / `.dubu-act` | Reference logits and activation snapshots for `dubu eval`. |

[Serve models](serving.md) · [Why Dubu](why-dubu.md) · [Multi-node USB4](usb4.md)
