---
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/LICENSE.md
tags:
  - dubu
  - quantized
---

# NemoChonk Nano 95B A7B Preview for Dubu

Choose one of the native `.dubu` files below. The profile name describes a memory target. Check the download size separately. Memory use also depends on context length and backend.

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run both commands for your chosen profile.

### 42gb · 42.71 GB download

```sh
dubu pull dubu-stack/NemoChonk-Nano-95B-A7B-Preview-DUBU --hf-revision c83dd5363584e6e2f1219da09b6a7cfa28ae0fff --quant 42gb --id nemochonk-nano-95b-a7b-preview-42gb
dubu serve nemochonk-nano-95b-a7b-preview-42gb --ctx 32768 --kv-dtype q8
```

<details>
<summary>Verify the download</summary>

File `weights/42gb/model.dubu`

SHA-256 `cfc04d522ad0e3798ea72623a3431922cf0e018428fe2b6f71fe8e1d8bd9e454`

</details>

### 56gb · 57.30 GB download

```sh
dubu pull dubu-stack/NemoChonk-Nano-95B-A7B-Preview-DUBU --hf-revision c83dd5363584e6e2f1219da09b6a7cfa28ae0fff --quant 56gb --id nemochonk-nano-95b-a7b-preview-56gb
dubu serve nemochonk-nano-95b-a7b-preview-56gb --ctx 32768 --kv-dtype q8
```

<details>
<summary>Verify the download</summary>

File `weights/56gb/model.dubu`

SHA-256 `1a8d1cfb7321aee0c9cf61f4661b090aa53db200a23d2501475dacb8db747114`

</details>

Weight provenance is recorded against Dubu revision `b6299df6`. See [SHA256SUMS](SHA256SUMS) for file checksums.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07). Review the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/LICENSE.md), particularly sections 2 and 3 on commercial licensing and evaluation, before use or redistribution.
