"""Extract a concise-vs-detailed style direction and apply it in flight."""

from contextlib import ExitStack, contextmanager
from itertools import batched
import math

import torch

from .datasets_registry import concise_pairs
from .modeling import chat_batch, decoder_layers, layer_indices, residual_tensor


@torch.no_grad()
def extract_conciseness(model, tokenizer, indices=None, *, batch_size=4):
    """Measure the final chat-prompt token after each selected decoder block."""
    indices = layer_indices(model, indices)
    layers = decoder_layers(model)
    sums = {}
    model.eval()

    def collect(index):
        def hook(_module, _args, output):
            hidden = residual_tensor(output)
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            states = hidden[rows, final_tokens, :].float()
            delta = (states[0::2] - states[1::2]).sum(dim=0).cpu()
            sums[index] = sums[index] + delta if index in sums else delta
        return hook

    count = 0
    with ExitStack() as stack:
        for index in indices:
            stack.callback(layers[index].register_forward_hook(collect(index)).remove)
        for pairs in batched(concise_pairs(), batch_size):
            inputs = chat_batch(tokenizer, model, [prompt for pair in pairs for prompt in pair])
            final_tokens = inputs["attention_mask"].sum(dim=1) - 1
            # The causal decoder supplies the residuals without allocating vocabulary logits.
            model.model(**inputs, use_cache=False)
            count += len(pairs)

    directions = {}
    for index in indices:
        mean_difference = sums[index] / count
        norm = torch.linalg.vector_norm(mean_difference)
        if not torch.isfinite(norm) or norm < 1e-8:
            raise ValueError(f"Layer {index} has no measurable contrastive direction")
        directions[index] = mean_difference / norm
    return directions


@contextmanager
def _intervene(model, directions, indices, alpha, *, project):
    indices = layer_indices(model, indices)
    layers = decoder_layers(model)
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    if any(index not in directions for index in indices):
        raise ValueError("Missing a direction for a selected layer")

    def make_hook(direction):
        # Reuse the device copy through prefill and subsequent decoding steps.
        device_direction = direction

        def hook(_module, _args, output):
            nonlocal device_direction
            hidden = residual_tensor(output)
            if device_direction.device != hidden.device:
                device_direction = direction.to(hidden.device)
            if project:
                activations = hidden.float()
                component = (activations @ device_direction).unsqueeze(-1)
                updated = (activations - (alpha * component) * device_direction).to(hidden.dtype)
            else:
                updated = hidden + (alpha * device_direction).to(hidden.dtype)
            return (updated, *output[1:]) if isinstance(output, tuple) else updated
        return hook

    with ExitStack() as stack:
        if alpha:
            for index in indices:
                handle = layers[index].register_forward_hook(make_hook(directions[index]))
                stack.callback(handle.remove)
        yield


def activation_steering(model, directions, indices, alpha):
    return _intervene(model, directions, indices, alpha, project=False)
