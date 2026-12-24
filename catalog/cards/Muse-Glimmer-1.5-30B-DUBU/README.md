---
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
license: apache-2.0
tags:
  - dubu
  - quantized
---

# Muse Glimmer 1.5 30B for Dubu

Native quantized `.dubu` weights derived from [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) for Dubu.

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run the commands for your chosen profile.

### 20gb

```sh
dubu pull dubu-stack/Muse-Glimmer-1.5-30B-DUBU --quant 20gb --id muse-glimmer-1-5-20gb
dubu serve muse-glimmer-1-5-20gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/20gb/model.dubu`

SHA-256 `5db4a9140db63e07cf02ee9d49a86f5ab141ca026a7b69c075d76643e5c5e98d`

</details>

### 28gb

```sh
dubu pull dubu-stack/Muse-Glimmer-1.5-30B-DUBU --quant 28gb --id muse-glimmer-1-5-28gb
dubu serve muse-glimmer-1-5-28gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/28gb/model.dubu`

SHA-256 `04d26c21b1233fac53d5214dbd7857477df4f88602529a9a658919123f5e5228`

</details>

### 42gb

```sh
dubu pull dubu-stack/Muse-Glimmer-1.5-30B-DUBU --quant 42gb --id muse-glimmer-1-5-42gb
dubu serve muse-glimmer-1-5-42gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/42gb/model.dubu`

SHA-256 `1ed1db9d73eb12f3d8686fe0b98047f8859d945d19a51add7e06a258b7fd276a`

</details>

See [SHA256SUMS](SHA256SUMS), [manifest.json](manifest.json), and [benchmarks.json](benchmarks.json).

## Evaluation

Unified 6-task `lm-eval` benchmarks (`dubu` commit `c47a49e`, reasoning enabled) are in progress and will be published here once complete.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa). The model is distributed under the [Apache License 2.0](LICENSE). Retain applicable attribution and modification notices when redistributing.
