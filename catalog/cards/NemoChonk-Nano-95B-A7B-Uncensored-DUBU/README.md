---
base_model: OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored
base_model_relation: quantized
library_name: dubu
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
tags:
  - dubu
  - quantized
  - uncensored
---

# NemoChonk Nano 95B A7B Uncensored for Dubu

Native quantized `.dubu` weights derived from [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) for Dubu (`dubu` commit `94a31e3`).

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run the commands for your chosen profile.

### 42gb

```sh
dubu pull dubu-stack/NemoChonk-Nano-95B-A7B-Uncensored-DUBU --quant 42gb --id nemochonk-nano-95b-a7b-uncensored-42gb
dubu serve nemochonk-nano-95b-a7b-uncensored-42gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/42gb/model.dubu`

SHA-256 `386d399c691932d2b265bc09c3ffc92d80c1d40d5662bba1124b881397718bc9`

</details>

### 56gb

```sh
dubu pull dubu-stack/NemoChonk-Nano-95B-A7B-Uncensored-DUBU --quant 56gb --id nemochonk-nano-95b-a7b-uncensored-56gb
dubu serve nemochonk-nano-95b-a7b-uncensored-56gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/56gb/model.dubu`

SHA-256 `448117a94c681c9cce1eae8af85fcd787fe9fadb5e9785c935f18f9d63b26d40`

</details>

See [SHA256SUMS](SHA256SUMS), [manifest.json](manifest.json), and [benchmarks.json](benchmarks.json).

## Evaluation

Unified 6-task `lm-eval` benchmarks (`dubu` commit `94a31e3`, reasoning enabled) are pending.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/e8f8f8e19d6f05dd78541d4a5ab81e3bfd7517fb) (derived from [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)). Review the [Mistral 5 Ecosystem Open-Weight License](LICENSE.md), particularly sections 2 and 3 on commercial licensing and evaluation, before use or redistribution.
