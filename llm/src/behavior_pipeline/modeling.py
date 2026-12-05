"""Chat formatting and the supported decoder layout."""

import torch


def decoder_layers(model):
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not layers:
        raise ValueError("Expected a decoder exposing model.layers (e.g. Llama or Qwen2)")
    return layers


def layer_indices(model, indices=None):
    count = len(decoder_layers(model))
    selected = tuple(range(count)) if indices is None else tuple(indices)
    if not selected or len(set(selected)) != len(selected) or min(selected) < 0 or max(selected) >= count:
        raise ValueError(f"Select distinct layer indices between 0 and {count - 1}")
    return selected


def load_tokenizer(source):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False)
    if not tokenizer.chat_template:
        raise ValueError("The tokenizer must provide a chat template")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("The tokenizer must have a pad or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(source, device, dtype):
    return load_checkpoint(source, torch_dtype=getattr(torch, dtype)).to(device).eval()


def load_checkpoint(source, **kwargs):
    from pathlib import Path

    from transformers import AutoConfig, AutoModelForCausalLM

    source = Path(source)
    if not (source / "config.json").is_file() or (source / "adapter_config.json").exists():
        raise ValueError("Provide a local full-model Hugging Face checkpoint directory")
    config = AutoConfig.from_pretrained(source, trust_remote_code=False)
    if getattr(config, "quantization_config", None):
        raise ValueError("Provide a dense, unquantized checkpoint")
    return AutoModelForCausalLM.from_pretrained(source, use_safetensors=True, trust_remote_code=False, **kwargs)


def chat_batch(tokenizer, model, prompts, *, left_pad=False):
    encoded = tokenizer.apply_chat_template(
        [[{"role": "user", "content": prompt}] for prompt in prompts],
        add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        padding=True, tokenizer_kwargs={"padding_side": "left" if left_pad else "right"},
    )
    return {key: encoded[key].to(model.get_input_embeddings().weight.device)
            for key in ("input_ids", "attention_mask")}


def residual_tensor(output):
    hidden = output[0] if isinstance(output, tuple) else output
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
        raise TypeError("Expected a decoder block to return a [batch, sequence, width] residual tensor")
    return hidden
