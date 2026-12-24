---
base_model: google/gemma-4-31B-it
base_model_relation: quantized
license: apache-2.0
tags:
  - dubu
  - quantized
---

# Gemma 4 31B IT for Dubu

Choose one of the native `.dubu` files below. The profile name describes a memory target. Check the download size separately. Memory use also depends on context length and backend.

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run both commands for your chosen profile.

### 20gb · 17.27 GB download

```sh
dubu pull dubu-stack/gemma-4-31b-it-DUBU --hf-revision a4446c175100695fe5e5e63cc935e2a39af02ad3 --quant 20gb --id gemma-4-31b-20gb
dubu serve gemma-4-31b-20gb --ctx 4096 --kv-dtype q8
```

<details>
<summary>Verify the download</summary>

File `weights/20gb/model.dubu`

SHA-256 `0ca29cb8142f4c322188b4c0afebfe0983dac9ba252e01917445eea24431adc1`

</details>

### 28gb · 25.85 GB download

```sh
dubu pull dubu-stack/gemma-4-31b-it-DUBU --hf-revision a4446c175100695fe5e5e63cc935e2a39af02ad3 --quant 28gb --id gemma-4-31b-28gb
dubu serve gemma-4-31b-28gb --ctx 8192 --kv-dtype q8
```

<details>
<summary>Verify the download</summary>

File `weights/28gb/model.dubu`

SHA-256 `f0a52dd4a317b25b6330c7c44d2966822362b963d96479aecc61f9fec19ab877`

</details>

Weight provenance is recorded against Dubu revision `b6299df6`. See [SHA256SUMS](SHA256SUMS) for file checksums.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475). The model is distributed under the [Apache License 2.0](LICENSE). Retain applicable attribution and modification notices when redistributing.
