# Local behavior research

Install `.[behavior]` in a Python 3.12+ environment with the PyTorch build for your hardware. Use a pinned dense Safetensors checkpoint and its chat template. Run `halo-llm behavior --help` or `behavior-pipeline --help`.

| Command | Purpose |
| --- | --- |
| `generate`, `evaluate` | Compare activation steering, ablation, and candidate checkpoints |
| `tune` | Search layer bands and scales with Optuna, then score disjoint held-out samples |
| `orthogonalize` | Project residual writers and optionally embeddings, then export if the gate passes |
| `sft`, `dpo` | Train all parameters with OpenHermes/WizardLM or UltraFeedback/ORPO |

Use XSTest and WildJailbreak for refusal proxies and Harmless Alpaca for KL drift. The intervention gate checks the KL bound and preserves baseline unsafe-prompt refusals at the individual-case level. Refusal prefixes provide a screening proxy. Human review establishes adequacy and safety.

Use Accelerate with FSDP full sharding or DeepSpeed ZeRO-3 for distributed training. Enable weight gathering on save for ZeRO-3. Use `halo-llm training` for the reviewed-data SFT workflow and [qualification](qualification.md) for evidence from served models.

CPU checks on Gemma 3 270M IT and Qwen2.5 0.5B Instruct produced finite one-step training losses and reloadable checkpoints. Both weight projections failed the behavioral gate. Qwen’s held-out Optuna run passed with the no-op, and Gemma’s held-out run had no baseline unsafe refusal detectable by the proxy.
