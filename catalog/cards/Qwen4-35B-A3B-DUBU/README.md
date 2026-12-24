---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
license: apache-2.0
tags:
  - dubu
  - quantized
---

# Qwen4 35B A3B for Dubu

Choose one of the native `.dubu` files below. The profile name describes a memory target. Check the download size separately. Memory use also depends on context length and backend.

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run both commands for your chosen profile.

Keep the model file on an SSD. SSD offloading for the embedding table is enabled by default (`ssd.offload=on`).

### 20gb · 40.66 GB download

```sh
dubu pull dubu-stack/Qwen4-35B-A3B-DUBU --hf-revision dbf32c0ec053edcfc7b2cace23cf2ccf8a662780 --quant 20gb --id qwen4-35b-a3b-20gb
dubu serve qwen4-35b-a3b-20gb --ctx 32768 --kv-dtype q8
```

<details>
<summary>Verify the download</summary>

File `weights/20gb/model.dubu`

SHA-256 `cab7052cd65059e624fa962aa1dc58b4e796544d6e1046c6f544f011a7ee236a`

</details>

### 42gb · 59.08 GB download

```sh
dubu pull dubu-stack/Qwen4-35B-A3B-DUBU --hf-revision dbf32c0ec053edcfc7b2cace23cf2ccf8a662780 --quant 42gb --id qwen4-35b-a3b-42gb
dubu serve qwen4-35b-a3b-42gb --ctx 32768 --kv-dtype q8
```

<details>
<summary>Verify the download</summary>

File `weights/42gb/model.dubu`

SHA-256 `bef3404b2e687dcdf75acea28c5c2ff8e6d4af9dd7febb92df39af8ced6429d6`

</details>

Weight provenance is recorded against Dubu revision `b6299df6`. See [SHA256SUMS](SHA256SUMS) for file checksums.

## Code completion

With raw `/v1/completions`, Qwen4 can add comments or headers before the function body. Check the beginning of the response before inserting it into a file.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8). The model is distributed under the [Apache License 2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE). Retain applicable attribution and modification notices when redistributing.
