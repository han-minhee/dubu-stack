---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
license: mit
tags:
  - dubu
  - quantized
---

# DeepSeek V4.1 Flash 1214 for Dubu

Native quantized `.dubu` weights derived from [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) for 2-node tensor-parallel serving in Dubu with SSD-offloaded FP8 Engram tables (`ssd.offload=on` by default).

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run the commands for your chosen profile.

### 200gb-2node

```sh
dubu pull dubu-stack/DeepSeek-V4.1-Flash-1214-DUBU --quant 200gb-2node --id deepseek-4-1-flash-200gb-2node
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

- `weights/200gb-2node/rank0-of-2.dubu`: `1ba5054049b80ccef31f4489be999d5bab946a17dc1a27021d5d003b6d28bd2a`
- `weights/200gb-2node/rank1-of-2.dubu`: `0115c1948daf385f0a6cb343ee0654b1a1bbc4faf8a1bec204392b4640671f97`
- `tables/engram/fp8/engram.dubu`: `d90b00aba29b9ffa2299801d75f446ea90b00dd50a440ac7b24e8b4cd5be294f`

</details>

See [SHA256SUMS](SHA256SUMS), [manifest.json](manifest.json), and [benchmarks.json](benchmarks.json).

## Evaluation

Unified 6-task `lm-eval` benchmarks (`dubu` commit `c47a49e`, reasoning enabled) are in progress and will be published here once complete.

No matched 2-node `llama.cpp` baseline is included because `llama.cpp` does not SSD-offload the separate FP8 Engram table.

## License

MIT — see [LICENSE](LICENSE).
