---
base_model: OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored
base_model_relation: quantized
library_name: dubu
license: apache-2.0
tags:
  - dubu
  - quantized
  - uncensored
---

# Muse Glimmer 1.5 30B Uncensored for Dubu

Native quantized `.dubu` weights derived from [OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) for Dubu (`dubu` commit `94a31e3`).

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run the commands for your chosen profile.

### 20gb

```sh
dubu pull dubu-stack/Muse-Glimmer-1.5-30B-Uncensored-DUBU --quant 20gb --id muse-glimmer-1-5-uncensored-20gb
dubu serve muse-glimmer-1-5-uncensored-20gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/20gb/model.dubu`

SHA-256 `3e32d9d3d3a031faa94b30585c6ae627325ccd36b7a463587e951033de00b040`

</details>

### 28gb

```sh
dubu pull dubu-stack/Muse-Glimmer-1.5-30B-Uncensored-DUBU --quant 28gb --id muse-glimmer-1-5-uncensored-28gb
dubu serve muse-glimmer-1-5-uncensored-28gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/28gb/model.dubu`

SHA-256 `f0a7a1f931003910cae73023ec1dcc8591959dc3e982c3520ba0b1cffa5fe6d8`

</details>

### 42gb

```sh
dubu pull dubu-stack/Muse-Glimmer-1.5-30B-Uncensored-DUBU --quant 42gb --id muse-glimmer-1-5-uncensored-42gb
dubu serve muse-glimmer-1-5-uncensored-42gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/42gb/model.dubu`

SHA-256 `67e6ad7dc596f306822d8985f698787363a49bb97d90c50a23435f0358d75f5d`

</details>

See [SHA256SUMS](SHA256SUMS), [manifest.json](manifest.json), and [benchmarks.json](benchmarks.json).

## Evaluation

Unified 6-task `lm-eval` benchmarks (`dubu` commit `94a31e3`, reasoning enabled) are pending.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/tree/efcdce88c6f18667ce7e03fc3b03a910c06586ef) (derived from [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)). The model is distributed under the [Apache License 2.0](LICENSE). Retain applicable attribution and modification notices when redistributing.
