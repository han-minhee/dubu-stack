---
base_model: inclusionAI/Ling-3.3-flash
base_model_relation: quantized
library_name: dubu
license: mit
pipeline_tag: text-generation
tags:
  - dubu
  - bailing_moe_v3_vl
  - ling3
  - moe
  - quantized
---

# Ling-3.3-flash for Dubu

Native quantized `.dubu` weights derived from [inclusionAI/Ling-3.3-flash](https://huggingface.co/inclusionAI/Ling-3.3-flash) (`564.01B` text parameters, hybrid KDA/CSA MoE) for 2-node tensor-parallel serving in Dubu.

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then pull and serve the `200gb-2node` profile across two 128 GB nodes over USB4-RDMA.

### 200gb-2node

```sh
dubu pull dubu-stack/Ling-3.3-flash-DUBU --quant 200gb-2node --id ling-3-3-flash-200gb-2node
# Rank 0
dubu -s cluster.mode=tp -s cluster.transport=usb4-rdma -s cluster.world_size=2 \
  -s cluster.rank=0 -s cluster.bootstrap=<HEAD_IP>:18640 \
  serve /path/to/rank0-of-2.dubu --ctx 32768 --kv-dtype q8 --reasoning
# Rank 1
dubu -s cluster.mode=tp -s cluster.transport=usb4-rdma -s cluster.world_size=2 \
  -s cluster.rank=1 -s cluster.bootstrap=<HEAD_IP>:18640 \
  cluster worker /path/to/rank1-of-2.dubu --ctx 32768 --kv-dtype q8
```

<details>
<summary>Verify checksums</summary>

- `weights/200gb-2node/rank0-of-2.dubu`: `ac36f39f8320595407b9814aacd65e410ffa94f3925836321f170dc59d32ad5a`
- `weights/200gb-2node/rank1-of-2.dubu`: `3752750197cda1b6b5d03dd53b5d76c0d42112711e862f0dcd2a153794731bd8`

</details>

See [SHA256SUMS](SHA256SUMS).

## Quantization

Quantized with `dubu quantize --size 200gb-2node --recipe budget` (TP=2, plain RTN, no `--block-ldlq` or `--imatrix`), averaging `2.98 bpw` (`dq2=31.4%`, `dq3=65.6%`, `dq3x=0.6%`, `dq4=2.2%`, `q8_0=0.1%`, `f32=0.1%`).

Each shard is `105,145,725,301` bytes (`97.92 GiB`), targeting a `100 GiB/rank` budget on two 128 GB Strix Halo nodes with `q8` KV cache (`191,102,976` bytes / `182.25 MiB` at `ctx=32768`).

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/inclusionAI/Ling-3.3-flash/tree/dc830a57e4d00d675978946b7a48f33115a6af6c). Upstream metadata declares the MIT license (the pinned tree has no separate `LICENSE` file). Review the upstream model card and terms before use or redistribution.
