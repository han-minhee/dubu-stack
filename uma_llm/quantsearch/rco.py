"""Budget-constrained mixed precision search using matched native logit probes."""

import hashlib
import math
from pathlib import Path
import struct

from ..common import identity, read_json, require, save_json
from . import allocator, taxonomy
from .search import load_groups


def logits(path, sample_rows, expected=None):
    """Sample the scored positions in a pinned llama-perplexity logit export."""
    import numpy as np

    with path.open("rb") as stream:
        require(stream.read(8) == b"_logits_", f"invalid native logits: {path}")
        context, vocab, windows = struct.unpack("<III", stream.read(12))
        count = (context - 1 - context // 2) * windows
        stride = (2 * ((vocab + 1) // 2) + 4) * 2
        start = 20 + context * windows * 4
        require(context >= 4 and count > 0 and vocab > 1 and
                path.stat().st_size == start + count * stride, f"incomplete native logits: {path}")
        token_hash = hashlib.file_digest(_TokenHeader(stream, start - 20), "sha256").hexdigest()
        fingerprint = (context, vocab, windows, token_hash)
        require(expected in (None, fingerprint), f"probe tokens or geometry differ: {path}")
        values = []
        samples = min(count, sample_rows)
        for index in range(samples):
            row = (2 * index + 1) * count // (2 * samples)
            stream.seek(start + row * stride)
            scale, minimum = struct.unpack("<ff", stream.read(8))
            values.append(np.frombuffer(stream.read(vocab * 2), dtype="<u2").astype(np.float32) * scale + minimum)
    return np.stack(values), fingerprint


class _TokenHeader:
    """Hash the token IDs without reading the logit payload."""

    def __init__(self, stream, remaining):
        self.stream = stream
        self.remaining = remaining

    def readable(self):
        return True

    def readinto(self, buffer):
        count = self.stream.readinto(memoryview(buffer)[:self.remaining])
        self.remaining -= count
        return count


def optimize(costs, sizes, budget, objective, *, steps, seed):
    import torch

    cuts = list(sizes)
    weights = torch.tensor(costs, dtype=torch.float64)
    repeats = torch.tensor(cuts)
    logits = torch.zeros_like(weights, requires_grad=True)

    def probabilities(value):
        return torch.cat([item.softmax(0) for item in value.split(cuts)])

    def normal_at(p):
        expected = [torch.sum(a * b) for a, b in zip(p.split(cuts), weights.split(cuts))]
        return p * (weights - torch.repeat_interleave(torch.stack(expected), repeats))

    @torch.no_grad()
    def retract():
        def error(shift):
            return (probabilities(logits + shift * weights) @ weights).item() - budget

        low, high = -1.0, 1.0
        while error(low) > 0 and low > -1e15:
            low *= 2
        while error(high) < 0 and high < 1e15:
            high *= 2
        require(error(low) <= 0 <= error(high), "cannot retract to the requested budget")
        for _ in range(60):
            center = (low + high) / 2
            if error(center) < 0:
                low = center
            else:
                high = center
        logits.add_(weights, alpha=(low + high) / 2)

    rng = torch.Generator().manual_seed(seed)
    retract()
    losses = []
    for step in range(steps):
        temperature = 0.25 ** (step / max(1, steps - 1))
        draws = torch.rand(logits.shape, generator=rng, dtype=logits.dtype).clamp_(1e-10, 1 - 1e-10)
        relaxed = probabilities((logits - (-draws.log()).log()) / temperature)
        hard = torch.cat([torch.zeros_like(row).scatter_(0, row.argmax().reshape(1), 1)
                          for row in relaxed.split(cuts)])
        loss = objective(relaxed + (hard - relaxed).detach())
        require(loss.isfinite().item(), "non-finite RCO objective")
        loss.backward()
        with torch.no_grad():
            normal = normal_at(probabilities(logits))
            grad = logits.grad
            grad = grad - normal * ((grad @ normal) / (normal @ normal).clamp_min(1e-30))
            logits.add_(grad, alpha=-0.05 / max(grad.norm().item(), 1e-10))
            logits.grad = None
        retract()
        losses.append(loss.item())
    return [(-row.detach().log_softmax(0)).tolist() for row in logits.split(cuts)], losses


def run(args):
    import torch
    from torch.nn import functional as fn

    groups, shapes, fixed = load_groups(args.store, None)
    source = read_json(args.probes)
    require(source.get("schema") == 1 and set(source["groups"]) == {group.id for group in groups},
            "probe groups must match the search store")
    require(not args.output.exists(), "RCO output already exists")
    device = torch.device(args.device)

    def array(path, expected=None):
        return logits(args.probes.parent / Path(path), args.rows, expected)

    target, fingerprint = array(source["teacher"])
    anchor, _ = array(source["anchor"], fingerprint)
    baseline = torch.as_tensor(anchor, device=device)
    teacher = torch.as_tensor(target, device=device).softmax(-1)
    options = [(group, kind) for group in groups for kind in group.types]
    require(len(options) * baseline.numel() * baseline.element_size() <= 4 * 1024**3,
            "RCO probe tensor exceeds 4 GiB; reduce --rows")
    probes = torch.empty((len(options), *baseline.shape), dtype=baseline.dtype, device=device)
    for index, (group, kind) in enumerate(options):
        entry = source["groups"][group.id]
        require(set(entry) == set(group.types) and sum(path is None for path in entry.values()) == 1,
                f"probe types or anchor differ for {group.id}")
        if entry[kind] is None:
            probes[index].zero_()
        else:
            values, _ = array(entry[kind], fingerprint)
            probes[index].copy_(torch.as_tensor(values - anchor, device=device))
    costs = [group.bytes_for(kind, shapes) for group, kind in options]
    widths = [len(group.types) for group in groups]
    minima, maxima = [], []
    start = 0
    for count in widths:
        current = costs[start:start + count]
        minima.append(min(current))
        maxima.append(max(current))
        start += count
    smallest, spread = sum(minima) + fixed, sum(maxima) - sum(minima)
    require(smallest < args.budget_bytes < smallest + spread, "RCO requires a budget inside the palette range")
    costs = [(group.bytes_for(kind, shapes) - minimum) / spread
             for group, minimum in zip(groups, minima) for kind in group.types]

    def objective(probabilities):
        logits = baseline + torch.einsum("k,knv->nv", probabilities.to(probes), probes)
        return fn.kl_div(logits.log_softmax(-1), teacher, reduction="batchmean")

    scores, losses = optimize(costs, widths, (args.budget_bytes - smallest) / spread, objective,
                              steps=args.steps, seed=args.seed)
    costs_by_group = {group.id: dict(zip(group.types, row)) for group, row in zip(groups, scores)}
    assignment = allocator.allocate(groups, shapes, costs_by_group, args.budget_bytes, fixed_bytes=fixed)
    size = taxonomy.assignment_bytes(groups, assignment, shapes, fixed)
    require(math.isfinite(min(losses)) and size <= args.budget_bytes, "invalid RCO outcome")
    result = {
        "schema": 1, "method": "rco-logit-probes", "probe_manifest": identity(args.probes),
        "budget_bytes": args.budget_bytes, "estimated_tensor_bytes": size,
        "seed": args.seed, "steps": args.steps, "rows": args.rows, "device": str(device),
        "objective_initial": losses[0], "objective_last": losses[-1], "objective_best": min(losses),
        "assignment": assignment, "types": taxonomy.types_lines(groups, assignment),
    }
    save_json(args.output, result)
    return result
