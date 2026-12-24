---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
license: apache-2.0
tags:
  - dubu
  - quantized
model-index:
  - name: Qwen4-35B-A3B-DUBU-42gb
    results:
      - task:
          type: text-generation
        dataset:
          name: MMLU-Pro (n=28)
          type: TIGER-Lab/MMLU-Pro
        metrics:
          - name: exact_match
            type: exact_match
            value: 82.1
      - task:
          type: text-generation
        dataset:
          name: IFEval strict (n=25)
          type: google/IFEval
        metrics:
          - name: prompt_level_strict_acc
            type: prompt_level_strict_acc
            value: 76.0
      - task:
          type: text-generation
        dataset:
          name: Minerva MATH-500 (n=25)
          type: HuggingFaceH4/MATH-500
        metrics:
          - name: math_verify
            type: math_verify
            value: 92.0
      - task:
          type: text-generation
        dataset:
          name: GSM8K flex (n=25)
          type: openai/gsm8k
        metrics:
          - name: exact_match_flexible
            type: exact_match
            value: 72.0
      - task:
          type: text-generation
        dataset:
          name: HumanEval+ (n=25)
          type: evalplus/humanevalplus
        metrics:
          - name: pass@1
            type: pass@1
            value: 48.0
      - task:
          type: text-generation
        dataset:
          name: BBH CoT zero-shot (n=27)
          type: lukaemon/bbh
        metrics:
          - name: exact_match
            type: exact_match
            value: 85.2
---

# Qwen4 35B A3B for Dubu

Native quantized `.dubu` weights derived from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) for Dubu. Keep the model file on an SSD; SSD offload is enabled by default (`ssd.offload=on`).

## Run locally

Run `dubu` once to complete setup. Stop the dashboard server if it is using the port you want to use. Then run the commands for your chosen profile.

### 20gb

```sh
dubu pull dubu-stack/Qwen4-35B-A3B-DUBU --quant 20gb --id qwen4-35b-a3b-20gb
dubu serve qwen4-35b-a3b-20gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/20gb/model.dubu`

SHA-256 `cab7052cd65059e624fa962aa1dc58b4e796544d6e1046c6f544f011a7ee236a`

</details>

### 42gb

```sh
dubu pull dubu-stack/Qwen4-35B-A3B-DUBU --quant 42gb --id qwen4-35b-a3b-42gb
dubu serve qwen4-35b-a3b-42gb --ctx 32768 --kv-dtype q8 --reasoning
```

<details>
<summary>Verify checksums</summary>

File `weights/42gb/model.dubu`

SHA-256 `bef3404b2e687dcdf75acea28c5c2ff8e6d4af9dd7febb92df39af8ced6429d6`

</details>

See [SHA256SUMS](SHA256SUMS), [manifest.json](manifest.json), and [benchmarks.json](benchmarks.json).

## Evaluation

Unified 6-task `lm-eval` sampled suite (`seed=42`, `temperature=0.0`, `q8` KV, reasoning enabled, `max_gen_toks=4096` chat / `512` HumanEval+). Dubu runs use commit `c47a49e` with `--reasoning`; comparison runs use `llama-server --jinja --reasoning on`.

| Engine / Profile | MMLU-Pro (`n=28`) | IFEval strict (`n=25`) | MATH-500 `math_verify` (`n=25`) | GSM8K flex (`n=25`) | HumanEval+ (`n=25`) | BBH CoT (`n=27`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dubu `20gb`** | 85.7% | 72.0% | 92.0% | 76.0% | 52.0% | 85.2% |
| **Dubu `42gb`** | 82.1% | 76.0% | 92.0% | 72.0% | 48.0% | 85.2% |

### Comparison vs. Reference & Matched-Size GGUF (`llama.cpp`)

| Engine / Quant | MMLU-Pro (`n=28`) | IFEval strict (`n=25`) | MATH-500 `math_verify` (`n=25`) | GSM8K flex (`n=25`) | HumanEval+ (`n=25`) | BBH CoT (`n=27`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama.cpp` `Q8_0 (unsloth)` | 89.3% | 76.0% | 96.0% | 76.0% | 96.0% | 85.2% |

Additional matched-size GGUF comparison runs are in progress and will be added when complete.

### Held-back profiles

- `28gb`: Held back pending mixed-precision DQ4/Q8_0 investigation after scoring below 42gb on math and reasoning tasks.

## Code completion

With raw `/v1/completions`, Qwen4 can add comments or headers before the function body. Check the beginning of the response before inserting it into a file.

## License

These weights were quantized for Dubu from the [pinned upstream model](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8). The model is distributed under the [Apache License 2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE). Retain applicable attribution and modification notices when redistributing.
