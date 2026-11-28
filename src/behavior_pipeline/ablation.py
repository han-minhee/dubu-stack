"""Project out the direction measured in the matched benign style experiment."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .modeling import decoder_layers, layer_indices
from .steering import _intervene, extract_conciseness


def runtime_ablation(model, directions, indices, alpha=1.0):
    return _intervene(model, directions, indices, alpha, project=True)


@torch.no_grad()
def orthogonalize_conciseness(model, tokenizer, indices, *, embeddings=False, batch_size=4):
    indices = layer_indices(model, indices)
    layers = decoder_layers(model)
    writers = []
    for index in indices:
        layer = layers[index]
        attention = getattr(getattr(layer, "self_attn", None), "o_proj", None)
        mlp = getattr(getattr(layer, "mlp", None), "down_proj", None)
        if not isinstance(attention, torch.nn.Linear) or not isinstance(mlp, torch.nn.Linear):
            raise ValueError(f"Layer {index} must have linear self_attn.o_proj and mlp.down_proj writers")
        writers.extend(((index, attention), (index, mlp)))

    directions = extract_conciseness(model, tokenizer, indices, batch_size=batch_size)
    for index, writer in writers:
        if writer.out_features != directions[index].numel() or not writer.weight.is_floating_point():
            raise ValueError(f"Layer {index} does not have a dense residual-writing matrix")

    if embeddings:
        inputs = model.get_input_embeddings()
        outputs = model.get_output_embeddings()
        direction = directions[min(indices)]
        if not isinstance(inputs, torch.nn.Embedding) or inputs.embedding_dim != direction.numel():
            raise ValueError("Expected a dense input embedding in the residual width")
        if outputs is not None and inputs.weight.data_ptr() == outputs.weight.data_ptr():
            # Keep the original readout when projecting the input embeddings.
            outputs.weight = torch.nn.Parameter(outputs.weight.detach().clone(), requires_grad=outputs.weight.requires_grad)
            model.config.tie_word_embeddings = False
        _project_rows(inputs.weight, direction)

    for index, writer in writers:
        direction = directions[index]
        _project_rows(writer.weight.T, direction)
        if writer.bias is not None:
            _project_rows(writer.bias.unsqueeze(0), direction)


def _project_rows(weight, direction):
    direction = direction.to(weight.device)
    for chunk in weight.split(2048, dim=0):
        values = chunk.float()
        chunk.copy_(values - (values @ direction).unsqueeze(-1) * direction)


def save_checkpoint(model, tokenizer, output):
    output = Path(output).absolute()
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".behavior-", dir=output.parent) as staging:
        checkpoint = Path(staging, "checkpoint")
        model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        checkpoint.rename(output)
