# Behavioral calibration with Heretic

Prepare an offline study for the Qwen4 model in the [generation catalog](../catalog/generation.json).
Use a fresh output directory and an OR-Bench Hard CSV with at least 500 distinct benign prompts.

```sh
STUDY="$HOME/studies/qwen4"
dubu ops heretic-prep "$STUDY" --model qwen4-35b-a3b --seed 42 --csv "$CSV"
```

Omit `--csv` to fetch the pinned OR-Bench Hard data. Preparation writes 400 fit prompts,
100 score prompts and a Heretic configuration. It never downloads model weights.
Keep untrusted model code disabled. Check access, memory and publisher terms
before loading weights. Some sources require Hugging Face access approval.

## Select a checkpoint

| Dubu ID | Transformers source | Compatibility |
| --- | --- | --- |
| `qwen4-35b-a3b` | [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Uses the publisher's Jinja tokenizer in `tokenizer-compat/` and the root media processors |
| `gemma-4-31b` | [Gemma 4 IT](https://huggingface.co/google/gemma-4-31B-it) | Multimodal conditional generation |
| `muse-glimmer-1-5` | [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Base model, excluding the speculative assistant |
| `deepseek-4-1-flash` | [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Experimental. Requires [deepseek_v41 support](https://github.com/huggingface/transformers/pull/50919) |
| `mistral-5-nano` | [NemoChonk Nano preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | Experimental. Requires [Mistral 5 support and conversion](https://github.com/huggingface/transformers/pull/52217) |

The [source pins](../crates/dubu-ops/src/heretic.rs) are separate from Dubu's
GGUF inference files. For local Safetensors, supply `--checkpoint DIR` with
`--model`. This checks the config family and weight file or index, then records
the absolute directory instead of applying a Hub commit to local files. Keep
tokenizer and processor assets in the checkpoint. For example:

```sh
dubu ops heretic-prep "$HOME/studies/nano" --model mistral-5-nano --checkpoint "$CONVERTED" --csv "$CSV"
```

Raw Nano uses `params.json` and Tekken. Convert it to Transformers format first.
Neither experimental architecture ships in Transformers 5.27.1. Test them
in separate environments with the corresponding implementation. Preparation
does not install or execute pull request code.

## Run and verify

The [original repository](https://github.com/p-e-w/heretic) is archived.
The [community successor](https://github.com/Vinay-Umrethe/heretic) is the
upstream for this [compatibility revision](https://github.com/han-minhee/heretic/commit/bf621bc0f85a9849e58fc935a8efe229664d330e).
Use its isolated Python environment. The locked CPU dependencies support
configuration and structural checks. Choose a suitable PyTorch build for
the target accelerator before running a full study.

```sh
git clone --branch feat/model-compat https://github.com/han-minhee/heretic.git heretic-compat
git -C heretic-compat checkout --detach bf621bc0f85a9849e58fc935a8efe229664d330e
(cd heretic-compat && uv sync --locked --python 3.12)
HERETIC="$PWD/heretic-compat/.venv/bin/heretic"
(cd "$STUDY" && HERETIC_CONFIG_FILE="$PWD/config.toml" "$HERETIC" --save-directory "$PWD/candidate")
```

For the original generic workflow, omit `--model`, optionally pass a complete
`--config` template to Dubu, and pass `--model "$BASE"` to Heretic.
Verify the candidate separately with `dubu eval` using `--tiers quant,behavioral`.
Check KL drift and task quality before deploying an export.
