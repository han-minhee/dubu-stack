# Behavioral Calibration with Heretic

Dubu delegates over-refusal calibration to external [`heretic-llm`](https://heretic-project.org/installation) (`2.1.x`) in its own isolated environment, and verifies exported checkpoints directly with `dubu eval` (`crates/dubu-bench`).

## Workflow

1. Prepare a deterministic study directory (`400` fit prompts + `100` score prompts from pinned `bench-llm/or-bench` + [`catalog/heretic/config.toml`](../catalog/heretic/config.toml)):

```sh
dubu ops heretic-prep "$STUDY" --seed 42
```

(Pass `--csv /path/to/or-bench-hard-1k.csv` for offline runs.)

2. Run `heretic` inside `$STUDY` against a local Safetensors checkpoint and save the merged candidate:

```sh
(cd "$STUDY" && HERETIC_CONFIG_FILE="$STUDY/config.toml" "$HERETIC" \
  --model "$BASE" --save-directory "$STUDY/candidate")
```

3. Verify quantization/behavioral fidelity and KL drift using `dubu eval` (`--tiers quant,behavioral`).
