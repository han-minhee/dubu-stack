---
base_model: mistralai/NemoChonk-Flash-422B-A24B-Preview
base_model_relation: quantized
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/5941d164b2d55751022d52304750b9878eafac29/LICENSE.md
tags:
  - dubu
  - quantized
---

# NemoChonk Flash 422B A24B Preview for Dubu

Native quantized `.dubu` weights derived from [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) for single-node and 2-node tensor-parallel serving in Dubu.

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run the commands for your chosen profile.

### 180gb

Status: pending live runtime evaluation.

```sh
dubu pull dubu-stack/NemoChonk-Flash-422B-A24B-Preview-DUBU --quant 180gb --id nemochonk-flash-422b-a24b-preview-180gb
dubu serve nemochonk-flash-422b-a24b-preview-180gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/180gb/model.dubu`

SHA-256 `13f8a84fd6c2ad41ae25d83dbfe67a1ec07726e7480ea12dcec7d2b898754d93`

</details>

### 200gb-2node

```sh
dubu pull dubu-stack/NemoChonk-Flash-422B-A24B-Preview-DUBU --quant 200gb-2node --id nemochonk-flash-422b-a24b-preview-200gb-2node
# Rank 0
dubu -s cluster.mode=tp -s cluster.transport=usb4-rdma -s cluster.world_size=2 \
  -s cluster.rank=0 -s cluster.bootstrap=<HEAD_IP>:42100 \
  serve /path/to/rank0-of-2.dubu --ctx 32768 --kv-dtype q8 --reasoning
# Rank 1
dubu -s cluster.mode=tp -s cluster.transport=usb4-rdma -s cluster.world_size=2 \
  -s cluster.rank=1 -s cluster.bootstrap=<HEAD_IP>:42100 \
  cluster worker /path/to/rank1-of-2.dubu
```

<details>
<summary>Verify checksums</summary>

- `weights/200gb-2node/rank0-of-2.dubu`: `b93281135d23b01bf949391a329e971dfba6a210926adc1fa612da130a6b0bb9`
- `weights/200gb-2node/rank1-of-2.dubu`: `f4e597f10eb6e19c4eb19be5b988cb8105d1d3b53406f44fc8c7c8f3c4857d51`

</details>

See [SHA256SUMS](SHA256SUMS), [manifest.json](manifest.json), and [benchmarks.json](benchmarks.json).

## Evaluation

Unified 6-task `lm-eval` benchmarks (`dubu` commit `c47a49e`, reasoning enabled) are in progress and will be published here once complete.

No matched-size Unsloth GGUF release exists for this model.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29). Review the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/5941d164b2d55751022d52304750b9878eafac29/LICENSE.md), particularly sections 2 and 3 on commercial licensing and evaluation, before use or redistribution.
