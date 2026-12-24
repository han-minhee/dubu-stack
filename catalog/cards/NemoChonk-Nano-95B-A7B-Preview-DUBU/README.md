---
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/LICENSE.md
tags:
  - dubu
  - quantized
model-index:
  - name: NemoChonk-Nano-95B-A7B-Preview-DUBU-56gb
    results:
      - task:
          type: text-generation
        dataset:
          name: MMLU-Pro (n=28)
          type: TIGER-Lab/MMLU-Pro
        metrics:
          - name: exact_match
            type: exact_match
            value: 71.4
      - task:
          type: text-generation
        dataset:
          name: IFEval strict (n=25)
          type: google/IFEval
        metrics:
          - name: prompt_level_strict_acc
            type: prompt_level_strict_acc
            value: 92.0
      - task:
          type: text-generation
        dataset:
          name: Minerva MATH-500 (n=25)
          type: HuggingFaceH4/MATH-500
        metrics:
          - name: math_verify
            type: math_verify
            value: 100.0
      - task:
          type: text-generation
        dataset:
          name: GSM8K flex (n=25)
          type: openai/gsm8k
        metrics:
          - name: exact_match_flexible
            type: exact_match
            value: 76.0
      - task:
          type: text-generation
        dataset:
          name: HumanEval+ (n=25)
          type: evalplus/humanevalplus
        metrics:
          - name: pass@1
            type: pass@1
            value: 84.0
      - task:
          type: text-generation
        dataset:
          name: BBH CoT zero-shot (n=27)
          type: lukaemon/bbh
        metrics:
          - name: exact_match
            type: exact_match
            value: 70.4
---

# NemoChonk Nano 95B A7B Preview for Dubu

Native quantized `.dubu` weights derived from [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) for Dubu.

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run the commands for your chosen profile.

### 42gb

```sh
dubu pull dubu-stack/NemoChonk-Nano-95B-A7B-Preview-DUBU --quant 42gb --id nemochonk-nano-95b-a7b-preview-42gb
dubu serve nemochonk-nano-95b-a7b-preview-42gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/42gb/model.dubu`

SHA-256 `cfc04d522ad0e3798ea72623a3431922cf0e018428fe2b6f71fe8e1d8bd9e454`

</details>

### 56gb

```sh
dubu pull dubu-stack/NemoChonk-Nano-95B-A7B-Preview-DUBU --quant 56gb --id nemochonk-nano-95b-a7b-preview-56gb
dubu serve nemochonk-nano-95b-a7b-preview-56gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/56gb/model.dubu`

SHA-256 `1a8d1cfb7321aee0c9cf61f4661b090aa53db200a23d2501475dacb8db747114`

</details>

See [SHA256SUMS](SHA256SUMS), [manifest.json](manifest.json), and [benchmarks.json](benchmarks.json).

## Evaluation

Unified 6-task `lm-eval` sampled suite (`seed=42`, `temperature=0.0`, `q8` KV, reasoning enabled, `max_gen_toks=4096` chat / `512` HumanEval+). Dubu runs use commit `c47a49e` with `--reasoning`; comparison runs use `llama-server --jinja --reasoning on`.

| Engine / Profile | MMLU-Pro (`n=28`) | IFEval strict (`n=25`) | MATH-500 `math_verify` (`n=25`) | GSM8K flex (`n=25`) | HumanEval+ (`n=25`) | BBH CoT (`n=27`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dubu `42gb`** | 60.7% | 88.0% | 96.0% | 64.0% | 80.0% | 55.6% |
| **Dubu `56gb`** | 71.4% | 92.0% | 100.0% | 76.0% | 84.0% | 70.4% |

Additional matched-size GGUF comparison runs are in progress and will be added when complete.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07). Review the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/LICENSE.md), particularly sections 2 and 3 on commercial licensing and evaluation, before use or redistribution.
