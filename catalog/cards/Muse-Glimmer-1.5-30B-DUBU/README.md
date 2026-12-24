---
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
license: apache-2.0
tags:
  - dubu
  - quantized
---

# Muse Glimmer 1.5 30B for Dubu

Choose one of the native `.dubu` files below. The profile name describes a memory target. Check the download size separately. Memory use also depends on context length and backend.

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run both commands for your chosen profile.

### 20gb · 18.35 GB download

```sh
dubu pull dubu-stack/Muse-Glimmer-1.5-30B-DUBU --hf-revision a792e7343c8054b0c2a1459c7b5d3d48e65a6ab0 --quant 20gb --id muse-glimmer-1-5-20gb
dubu serve muse-glimmer-1-5-20gb --ctx 32768 --kv-dtype q8
```

<details>
<summary>Verify the download</summary>

File `weights/20gb/model.dubu`

SHA-256 `5db4a9140db63e07cf02ee9d49a86f5ab141ca026a7b69c075d76643e5c5e98d`

</details>

### 28gb · 26.92 GB download

```sh
dubu pull dubu-stack/Muse-Glimmer-1.5-30B-DUBU --hf-revision a792e7343c8054b0c2a1459c7b5d3d48e65a6ab0 --quant 28gb --id muse-glimmer-1-5-28gb
dubu serve muse-glimmer-1-5-28gb --ctx 32768 --kv-dtype q8
```

<details>
<summary>Verify the download</summary>

File `weights/28gb/model.dubu`

SHA-256 `04d26c21b1233fac53d5214dbd7857477df4f88602529a9a658919123f5e5228`

</details>

### 42gb · 29.61 GB download

```sh
dubu pull dubu-stack/Muse-Glimmer-1.5-30B-DUBU --hf-revision a792e7343c8054b0c2a1459c7b5d3d48e65a6ab0 --quant 42gb --id muse-glimmer-1-5-42gb
dubu serve muse-glimmer-1-5-42gb --ctx 32768 --kv-dtype q8
```

<details>
<summary>Verify the download</summary>

File `weights/42gb/model.dubu`

SHA-256 `1ed1db9d73eb12f3d8686fe0b98047f8859d945d19a51add7e06a258b7fd276a`

</details>

Weight provenance is recorded against Dubu revision `b6299df6`. See [SHA256SUMS](SHA256SUMS) for file checksums.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa). The model is distributed under the [Apache License 2.0](LICENSE). Retain applicable attribution and modification notices when redistributing.
