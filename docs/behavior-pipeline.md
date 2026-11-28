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

The standalone `behavior-pipeline` command runs the same research subcommands. The [qualification workflow](qualification.md#train-and-qualify-a-benign-sft-candidate) covers reviewed training data with `halo-llm training` and served-model evidence with `halo-llm evidence check-overrefusal`.
