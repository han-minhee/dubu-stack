---
base_model: tencent/Hy4.1-flash-INT4
base_model_relation: quantized
license: other
license_name: tencent-hy-1.0
license_link: LICENSE
tags:
  - dubu
  - quantized
---

# Hy4.1 Flash for Dubu

Native quantized `.dubu` weights derived from the pinned upstream model [tencent/Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4) (`511b3709fccd1889fbc2f5abb8b957fbdbaf1872`) for single-node serving in Dubu with SSD-offloaded Q8_0 Engram tables (`ssd.offload=auto` by default, engine commit `999a81e`).

## Run locally

Run `dubu` once to complete setup. Then run the commands for your chosen profile.

### 84gb

```sh
dubu pull dubu-stack/Hy4.1-flash-DUBU --quant 84gb --id hy4-1-flash-84gb
dubu serve hy4-1-flash-84gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

- `weights/84gb/model.dubu`: `de24f62cf98bfdbd82c34915ae7f4e1b6c0d7841b54d0122716bc07a53e52e3d`
- `tables/engram/q8_0/engram.dubu`: `ee7e899dfa36413e687b30aa3d2ebddad69b529c717e4c7966ae68a18bbfcf2c`

</details>

See [SHA256SUMS](SHA256SUMS), [manifest.json](manifest.json), and [benchmarks.json](benchmarks.json).

## Evaluation

Unified 6-task `lm-eval` benchmarks (`dubu` commit `999a81e`, reasoning enabled) are in progress and will be published here once complete.

## License

Tencent Hy License, Version 1.0 — see [LICENSE](LICENSE). Retain the upstream license and review Section 10 commercial terms for large Model-as-a-Service deployments.
