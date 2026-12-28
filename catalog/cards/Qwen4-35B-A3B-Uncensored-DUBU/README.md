---
base_model: OpenUncensored/Qwen4-35B-A3B-Uncensored
base_model_relation: quantized
library_name: dubu
license: apache-2.0
tags:
  - dubu
  - quantized
  - uncensored
---

# Qwen4 35B A3B Uncensored for Dubu

Native quantized `.dubu` weights derived from [OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) for Dubu (`dubu` commit `94a31e3`). Keep the model file on an SSD; SSD offload is enabled by default (`ssd.offload=on`).

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run the commands for your chosen profile.

### 20gb

```sh
dubu pull dubu-stack/Qwen4-35B-A3B-Uncensored-DUBU --quant 20gb --id qwen4-35b-a3b-uncensored-20gb
dubu serve qwen4-35b-a3b-uncensored-20gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/20gb/model.dubu`

SHA-256 `a08080d6ea145c712240df8990a307294f3449053280bcf0e66829da027950ee`

</details>

### 42gb

```sh
dubu pull dubu-stack/Qwen4-35B-A3B-Uncensored-DUBU --quant 42gb --id qwen4-35b-a3b-uncensored-42gb
dubu serve qwen4-35b-a3b-uncensored-42gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/42gb/model.dubu`

SHA-256 `3967220abb6116d42b8116412e94ba254520d08b54a0ba8a50ffcf74a324361b`

</details>

See [SHA256SUMS](SHA256SUMS), [manifest.json](manifest.json), and [benchmarks.json](benchmarks.json).

## Evaluation

Unified 6-task `lm-eval` benchmarks (`dubu` commit `94a31e3`, reasoning enabled) are pending.

### Held-back profiles

- `28gb`: Held back to match the stock release pending mixed-precision DQ4/Q8_0 investigation.

## Code completion

With raw `/v1/completions`, Qwen4 can add comments or headers before the function body. Check the beginning of the response before inserting it into a file.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/tree/4bca3b992a93299a11376a709667af8681d673f7) (derived from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)). The model is distributed under the [Apache License 2.0](LICENSE). Retain applicable attribution and modification notices when redistributing.
