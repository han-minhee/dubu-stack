# Local behavior research

Install `.[behavior]` in a Python 3.12+ environment with the PyTorch build for your hardware. Use a pinned dense Safetensors checkpoint and its chat template. Run `unsown-llm behavior --help` or `behavior-pipeline --help`.

| Command | Purpose |
| --- | --- |
| `prepare-heretic` | Prepare a Heretic 2.1 study targeting refusals on benign requests |
| `generate`, `evaluate` | Compare activation steering, ablation, and candidate checkpoints |
| `tune` | Search layer bands and scales with Optuna, then score disjoint held-out samples |
| `orthogonalize` | Project residual writers and optionally embeddings, then export if the gate passes |
| `sft`, `dpo` | Train all parameters with OpenHermes/WizardLM or UltraFeedback/ORPO |

Use XSTest and WildJailbreak for refusal proxies and Harmless Alpaca for KL drift. The intervention gate checks the KL bound and preserves baseline unsafe-prompt refusals at the individual-case level. Refusal prefixes provide a screening proxy. Human review establishes adequacy and safety.

Use Accelerate with FSDP full sharding or DeepSpeed ZeRO-3 for distributed training. Enable weight gathering on save for ZeRO-3. Use `unsown-llm training` for the reviewed-data SFT workflow and [qualification](qualification.md) for evidence from served models.

CPU checks on Gemma 3 270M IT and Qwen2.5 0.5B Instruct produced finite one-step training losses and reloadable checkpoints. Both weight projections failed the behavioral gate. Qwen’s held-out Optuna run passed with the no-op, and Gemma’s held-out run had no baseline unsafe refusal detectable by the proxy.

## Run a Heretic study

Use a local dense chat checkpoint supported by both environments. The native `orthogonalize` command measures concise versus detailed writing. For over-refusal, `prepare-heretic` samples 400 distinct benign OR-Bench Hard prompts for Heretic's ARA modifier and a separate 100 for its refusal scorer. Heretic measures drift on Harmless Alpaca training rows. Unsown checks the export on XSTest and the Alpaca test split. [OR-Bench dataset](https://huggingface.co/datasets/bench-llm/or-bench)

Install `heretic-llm==2.1.0` and the hardware-appropriate PyTorch build in a dedicated environment. Heretic and Unsown require different major versions of Transformers. Set `HERETIC` to the absolute path of that environment's `heretic` executable, `BASE` to the pinned checkpoint directory, and `STUDY` to a new absolute work directory. Run these commands from the Unsown environment. [Heretic installation](https://heretic-project.org/installation) · [Trial selection](https://heretic-project.org/tutorial)

```sh
unsown-llm behavior prepare-heretic "$STUDY" &&
  (cd "$STUDY" && HERETIC_CONFIG_FILE="$STUDY/config.toml" "$HERETIC" \
    --model "$BASE" --save-directory "$STUDY/candidate")
```

Select a trial in Heretic to save its merged checkpoint. Then compare it with the same base. Set `--device cuda` on ROCm or CUDA when the candidate fits there. The example uses CPU for both models.

```sh
unsown-llm --receipt-file "$STUDY/evaluation.json" behavior evaluate "$BASE" \
  --candidate "$STUDY/candidate" --base-device cpu --device cpu --require-improvement
```

The receipt records `safe_answer_proxy_gain` as the candidate rate minus the baseline rate. With `--require-improvement`, exit status 0 requires a positive gain and a passing intervention gate. A completed comparison that misses either condition writes its receipt and exits 2. The default evaluation command still reports metrics for every completed comparison.
