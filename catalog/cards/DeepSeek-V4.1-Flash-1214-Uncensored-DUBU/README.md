---
base_model: OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored
base_model_relation: quantized
library_name: dubu
license: mit
tags:
  - dubu
  - quantized
  - uncensored
---

# DeepSeek V4.1 Flash 1214 Uncensored for Dubu

Native quantized `.dubu` weights derived from [OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored) for 2-node tensor-parallel serving in Dubu with SSD-offloaded FP8 Engram tables (`ssd.offload=on` by default, `dubu` commit `94a31e3`).

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run the commands for your chosen profile.

### 200gb-2node

```sh
dubu pull dubu-stack/DeepSeek-V4.1-Flash-1214-Uncensored-DUBU --quant 200gb-2node --id deepseek-4-1-flash-uncensored-200gb-2node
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

- `weights/200gb-2node/rank0-of-2.dubu`: `3bd4d07d599e3f573736129714f3f7490ed926b619ed93be3f0138258beea2b4`
- `weights/200gb-2node/rank1-of-2.dubu`: `ac1b3995a99b6f1cacc450814d80d9f4734a30d02d264f6489f5675c348b3a2c`
- `tables/engram/fp8/engram.dubu`: `83b51bf957aa95ceb1aefff43c412d280df93717488251c3d00b1413122ad00e`

</details>

See [SHA256SUMS](SHA256SUMS), [manifest.json](manifest.json), and [benchmarks.json](benchmarks.json).

## Evaluation

Unified 6-task `lm-eval` benchmarks (`dubu` commit `94a31e3`, reasoning enabled) are pending.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored/tree/2d1d634fd464e987ab41fbe4ce073468192d064b) (derived from [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)). Distributed under the [MIT License](LICENSE). Retain the upstream license notice when redistributing.
