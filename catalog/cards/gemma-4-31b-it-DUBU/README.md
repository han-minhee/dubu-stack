---
base_model: google/gemma-4-31B-it
base_model_relation: quantized
license: apache-2.0
tags:
  - dubu
  - quantized
---

# Gemma 4 31B IT for Dubu

Native quantized `.dubu` weights derived from [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) for Dubu.

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run the commands for your chosen profile.

### 20gb

```sh
dubu pull dubu-stack/gemma-4-31b-it-DUBU --quant 20gb --id gemma-4-31b-20gb
dubu serve gemma-4-31b-20gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/20gb/model.dubu`

SHA-256 `0ca29cb8142f4c322188b4c0afebfe0983dac9ba252e01917445eea24431adc1`

</details>

### 28gb

```sh
dubu pull dubu-stack/gemma-4-31b-it-DUBU --quant 28gb --id gemma-4-31b-28gb
dubu serve gemma-4-31b-28gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/28gb/model.dubu`

SHA-256 `f0a52dd4a317b25b6330c7c44d2966822362b963d96479aecc61f9fec19ab877`

</details>

See [SHA256SUMS](SHA256SUMS), [manifest.json](manifest.json), and [benchmarks.json](benchmarks.json).

## Evaluation

Unified 6-task `lm-eval` benchmarks (`dubu` commit `c47a49e`, reasoning enabled) are in progress and will be published here once complete.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475). The model is distributed under the [Apache License 2.0](LICENSE). Retain applicable attribution and modification notices when redistributing.
