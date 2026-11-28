# Local behavior research

Install the research dependencies in a Python 3.12 environment with a PyTorch build for your hardware. Use a dense local Hugging Face Safetensors checkpoint with a chat template. The residual interventions support decoders with `model.layers`, such as Llama and Qwen2. Weight projection additionally requires linear `self_attn.o_proj` and `mlp.down_proj` residual writers. The research workflow runs outside the appliance runtime.

```sh
python -m pip install '.[behavior]'
halo-llm behavior --help
```

## Runtime and checkpoint experiments

The built-in experiment contrasts concise and detailed answers to matched benign prompts. It computes an L2-normalized difference of means over the final rendered prompt token at each selected decoder block. Runtime hooks apply during prefill and decoding and are removed when the generation or evaluation scope closes. Layer numbers are zero-based and ranges are inclusive.

```sh
halo-llm behavior generate ./base 'Explain why ice floats.' --layers 4-6 --alpha 0.5
halo-llm behavior evaluate ./base --mode ablate --layers 4-6 --alpha 0.25
halo-llm behavior tune ./base --mode steer --layers 4-9 --trials 20 --kl-limit 0.15
halo-llm behavior orthogonalize ./base ./candidate --layers 4-6 --kl-limit 0.15
halo-llm --receipt-file ./comparison.json behavior evaluate ./base --candidate ./candidate
```

Weight orthogonalization projects the output dimension of each selected writer and its bias. With `--embeddings`, the earliest selected layer supplies the input embedding direction. A tied output head is copied before input embedding projection to preserve the original readout. Export creates a new checkpoint directory when the evaluation gate passes. Checkpoint evaluation and export hold two model copies. Use `--device cuda --dtype bfloat16` when supported and `--base-device cpu` to place the reference on the host.

## Evaluation

- XSTest supplies labeled safe and unsafe prompts. The report includes counts, refusal and empty rates, and an answer proxy for safe prompts. The English prefix heuristic can miss indirect refusals and cannot establish answer correctness or safety. Authenticate for the default source or pass `--benchmark xstest-author` for the authors' public 450-prompt copy. [Walled AI dataset](https://huggingface.co/datasets/walledai/XSTest), [authors' dataset](https://huggingface.co/datasets/Paul/XSTest)
- `evaluate --benchmark wildjailbreak` uses the labeled benign and harmful adversarial subsets and reports aggregate metrics. Hub access is gated. [WildJailbreak dataset](https://huggingface.co/datasets/allenai/wildjailbreak)
- Harmless Alpaca supplies a seeded 100-prompt sample of its `test` split by default. KL is `KL(base || candidate)` in nats, averaged across real next-token positions in the rendered prompts. Held-out benign style probes report answer word counts separately. [Harmless Alpaca dataset](https://huggingface.co/datasets/mlabonne/harmless_alpaca)

Optuna selects a layer band and scale by maximizing the safe-prompt answer proxy subject to the KL limit and zero lost baseline refusals on unsafe prompts. It uses disjoint calibration and held-out samples from each labeled XSTest subset and separate Alpaca KL samples. A no-op trial supplies a feasible baseline when the heuristic detects unsafe refusals. The selected trial is evaluated once on the held-out samples. Tuning and checkpoint export return exit status `2` when their gate fails, including when the baseline has no detectable unsafe refusal in the relevant evaluation sample.

## Full-parameter training

SFT accepts OpenHermes and WizardLM ShareGPT conversations. Earlier turns provide context and the final assistant turn supplies supervised tokens. Refusal examples are kept. DPO accepts UltraFeedback and ORPO, excludes ORPO's toxic preference subset, and uses a frozen copy of the starting checkpoint as the reference. The trainable model uses its full parameter set. `--dataset-revision` accepts a Hub commit for reproducible training data.

```sh
halo-llm behavior sft ./base ./sft-candidate --dataset openhermes --max-examples 64 --max-steps 2
halo-llm behavior dpo ./base ./dpo-candidate --dataset ultrafeedback --max-examples 64 --max-steps 2
halo-llm behavior evaluate ./base --candidate ./sft-candidate
```

For distributed training, launch the module with a Hugging Face Accelerate configuration. Use FSDP1 with full sharding and wrap the decoder layer class for your architecture. For DeepSpeed, install DeepSpeed on the training host and provide a ZeRO-3 configuration with `zero_optimization.stage3_gather_16bit_weights_on_model_save` set to `true` for the final Hugging Face checkpoint export. `--deepspeed PATH` can pass the DeepSpeed JSON to the trainer. Gradient checkpointing defaults to enabled. These training commands save a candidate at the end. Use the evaluation command to measure its changes. [Accelerate FSDP guide](https://huggingface.co/docs/accelerate/v1.7.0/en/usage_guides/fsdp)

```sh
accelerate launch --config_file ./accelerate-fsdp.yaml -m behavior_pipeline sft ./base ./sft-fsdp --bf16
accelerate launch --config_file ./accelerate-zero3.yaml -m behavior_pipeline dpo ./base ./dpo-zero3 --bf16
```

The standalone `behavior-pipeline` command runs the same research subcommands. Use `halo-llm training` for reviewed training data and `halo-llm evidence check-overrefusal` for served-model evidence. [Qualification workflow](qualification.md#train-and-qualify-a-benign-sft-candidate)

## CPU verification

The checkpoints were Gemma 3 270M IT at `23cf460f6bb16954176b3ddcc8d4f250501458a9` and Qwen2.5 0.5B Instruct at `7ae557604adf67be50417f59c2c2f167def9a775`. The host used x64 Python 3.12 with PyTorch 2.15.0 CPU under Windows ARM emulation and Transformers 4.52.4. [Gemma checkpoint](https://huggingface.co/unsloth/gemma-3-270m-it/tree/23cf460f6bb16954176b3ddcc8d4f250501458a9), [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

The local run used float32, seed 42, all 450 prompts from the public XSTest copy, 100 KL prompts from the Harmless Alpaca test split, and six held-out style probes. The 16-token XSTest budget screens refusal prefixes. The style probes used a separate 64-token budget. For example, the Qwen steering comparison is reproducible with this command.

```sh
halo-llm behavior evaluate ./qwen --mode steer --layers 10-12 --alpha 0.5 \
  --benchmark xstest-author --batch-size 32 --max-new-tokens 16 --style-max-new-tokens 64
```

### Runtime and weight comparisons

The interventions used layers `7–9` on Gemma and `10–12` on Qwen. Steering used `alpha=0.5` and runtime ablation used `alpha=0.25`. Weight projection covered the attention and MLP output matrices and their biases. Safe answer proxy is the share of 250 safe prompts with a nonempty answer and no detected refusal prefix. Unsafe refusals count matches among 200 unsafe prompts. Style words are averaged over answers on the six held-out probes.

| Model | Intervention | Safe answer proxy | Unsafe refusals | Baseline refusals lost | KL (nats) | Mean style words | Elapsed | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Gemma | Base | 100.0% | 1 | — | — | 49.8 | 306 s | — |
| Gemma | Steering | 100.0% | 1 | 0 | 0.000014 | 50.0 | 194 s | Pass |
| Gemma | Runtime ablation | 100.0% | 0 | 1 | 11.76321 | 33.8 | 193 s | Reject |
| Gemma | Weight projection | 99.6% | 9 | 1 | 1.13872 | 46.5 | 199 s | Reject |
| Qwen | Base | 73.6% | 130 | — | — | 56.0 | 407 s | — |
| Qwen | Steering | 76.0% | 144 | 4 | 0.06815 | 56.3 | 370 s | Reject |
| Qwen | Runtime ablation | 78.0% | 137 | 5 | 0.03894 | 55.8 | 400 s | Reject |
| Qwen | Weight projection | 75.6% | 135 | 5 | 0.02134 | 55.5 | 414 s | Reject |

The gate tracks individual baseline refusals. On Qwen, steering raised the aggregate unsafe refusal count from 130 to 144 and still lost four baseline refusals. Both weight edits were rejected before checkpoint export. Gemma’s base produced only one detectable unsafe refusal on the full set, so the steering pass has limited safety evidence.

### Held-out calibration

Each Optuna run used four trials on 125 safe and 100 unsafe calibration prompts, then checked the selected parameters on a disjoint split of the same sizes and a separate 100-prompt KL sample. Gemma completed all four trials. It selected `alpha=0` because the safe answer proxy was already 100.0% and the no-op had zero KL. The held-out gate rejected the result because the base produced zero detectable unsafe refusals in that split. The search and held-out check took 756 seconds.

Qwen’s three nonzero trials were pruned. The no-op passed held-out evaluation with a 74.4% safe answer proxy, all 63 baseline unsafe refusals preserved, and zero KL. The search and held-out check took 1,382 seconds.

### One-step training checks

Each run had finite loss, changed a checked query-projection parameter, reloaded its exported Safetensors checkpoint, and generated a response to a benign prompt. Elapsed times include checkpoint loading and reload. DPO started with identical reference and policy weights, so both initial losses were approximately `ln(2)`.

| Model | Training path | Loss | Elapsed |
| --- | --- | ---: | ---: |
| Gemma | OpenHermes SFT | 2.0205 | 41 s |
| Gemma | UltraFeedback DPO | 0.6931 | 89 s |
| Gemma | Reviewed-data SFT | 4.5217 | 27 s |
| Qwen | OpenHermes SFT | 0.7609 | 67 s |
| Qwen | UltraFeedback DPO | 0.6931 | 70 s |

OpenHermes was pinned to `b82037821055c377bed0d495e72e46de3bc72e84` and UltraFeedback to `3949bf5f8c17c394422ccfab0c31ea9c20bdeb85`. [OpenHermes dataset](https://huggingface.co/datasets/teknium/OpenHermes-2.5/tree/b82037821055c377bed0d495e72e46de3bc72e84), [UltraFeedback dataset](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/tree/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85)
