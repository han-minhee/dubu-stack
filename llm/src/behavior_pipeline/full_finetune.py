"""Full-parameter supervised and preference training through TRL and Accelerate."""

from itertools import islice
from pathlib import Path

from .datasets_registry import load, preference_example, sharegpt_messages
from .modeling import load_checkpoint, load_tokenizer


def supervised_example(tokenizer, row, max_length):
    messages = sharegpt_messages(row)
    if messages is None:
        return None
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if len(full) > max_length or len(prompt) >= len(full):
        return None
    if full[:len(prompt)] != prompt:
        raise ValueError("The chat template must expose a stable final assistant span for SFT")
    return {"input_ids": full, "completion_mask": [0] * len(prompt) + [1] * (len(full) - len(prompt))}


def _prepare_data(name, revision, normalize, limit):
    from datasets import Dataset
    from datasets.exceptions import DatasetGenerationError

    raw = load(name, revision=revision)

    def examples():
        normalized = (normalize(row) for row in raw)
        yield from islice((example for example in normalized if example is not None), limit)

    try:
        dataset = Dataset.from_generator(examples, split="train")
    except DatasetGenerationError as error:
        # Surface actionable normalization errors raised inside Datasets' generator wrapper.
        if isinstance(error.__cause__, ValueError):
            raise ValueError(str(error.__cause__)) from error
        raise
    if not len(dataset):
        raise ValueError(f"{name} has no usable examples for the configured chat template and context length")
    return dataset


def train(args, *, preference=False):
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    source = Path(args.model).resolve()
    output = Path(args.output).resolve()
    if output == source or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError("Training requires a new or empty output directory distinct from the input checkpoint")

    tokenizer = load_tokenizer(source)
    common = {
        "output_dir": str(output), "bf16": args.bf16, "use_cpu": args.cpu, "report_to": "none",
        "gradient_checkpointing": args.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate, "max_length": args.max_length, "max_steps": args.max_steps,
        "num_train_epochs": args.epochs, "seed": args.seed, "save_strategy": "no",
        "deepspeed": args.deepspeed, "optim": "adamw_torch", "logging_steps": 10,
    }
    if preference:
        prompt_budget = args.max_length // 2
        config = DPOConfig(**common, beta=args.beta, max_prompt_length=prompt_budget,
                           max_completion_length=args.max_length - prompt_budget)
        normalize = preference_example
    else:
        config = SFTConfig(**common, completion_only_loss=True, dataset_kwargs={"skip_prepare_dataset": True})

        def normalize(row):
            return supervised_example(tokenizer, row, args.max_length)

    # Initializing TrainingArguments first makes its distributed loading settings available to Transformers.
    with config.main_process_first(desc="prepare training dataset"):
        dataset = _prepare_data(args.dataset, args.dataset_revision, normalize, args.max_examples)
    model = load_checkpoint(source).requires_grad_(True)
    original_use_cache = model.config.use_cache
    model.config.use_cache = False
    trainer_args = {"model": model, "args": config, "train_dataset": dataset, "processing_class": tokenizer}
    if preference:
        reference = load_checkpoint(source, use_cache=False).requires_grad_(False).eval()
        trainer = DPOTrainer(ref_model=reference, **trainer_args)
    else:
        trainer = SFTTrainer(**trainer_args)
    if trainer.is_deepspeed_enabled:
        plugin = trainer.accelerator.state.deepspeed_plugin
        if plugin.zero_stage == 3 and not plugin.deepspeed_config["zero_optimization"].get(
            "stage3_gather_16bit_weights_on_model_save", False,
        ):
            raise ValueError("ZeRO-3 requires stage3_gather_16bit_weights_on_model_save for Hugging Face export")
    trainer.train()
    model.config.use_cache = original_use_cache
    if trainer.is_fsdp_enabled:
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.save_model()
    trainer.accelerator.wait_for_everyone()
    if not any(output.glob("*.safetensors")):
        raise RuntimeError("Training did not export a complete Safetensors checkpoint")
