#!/usr/bin/env python3
"""Size a Qwen fused layout against the published split-tensor artifact."""

import argparse
from collections import Counter
from pathlib import Path
import re

from catalog.gguf import GGUF, aligned
from unsown_llm.common import require, save_json
from unsown_llm.quantsearch import allocator, ggml, taxonomy


FUSED = {
    "attn_qkv_gate": ("attn_qkv", "attn_gate"),
    "ssm_beta_alpha": ("ssm_beta", "ssm_alpha"),
}


def read_header(path):
    with path.open("rb") as stream:
        result = GGUF(stream, path.stat().st_size, include_shapes=True)
    require(result.fields.get("general.architecture") == "qwen35", "expected Qwen qwen35 GGUF")
    require(result.fields.get("split.count", 1) == 1, "expected a single GGUF artifact")
    return result


def plan(reference, control, ceiling):
    reference_shapes, control_shapes = reference.tensor_shapes, control.tensor_shapes
    require(reference.fields["qwen35.block_count"] == control.fields["qwen35.block_count"],
            "source and comparison layer counts differ")
    shared = reference_shapes.keys() & control_shapes.keys()
    require(all(reference_shapes[name][0] == control_shapes[name][0] for name in shared),
            "shared tensor shapes differ")
    assignment = {name: ggml.name_of(control_shapes[name][1]) for name in sorted(shared)}
    shapes = taxonomy.shapes_of(reference_shapes)
    alignment = reference.fields.get("general.alignment", 32)
    fixed = sum(aligned(ggml.tensor_bytes(shapes[name], name_type)[0], alignment)
                for name, name_type in assignment.items())
    used = set(shared)
    groups, costs = [], {}
    coordinates = {}

    for name in sorted(reference_shapes.keys() - shared):
        match = re.fullmatch(r"(blk\.\d+)\.(attn_qkv_gate|ssm_beta_alpha)\.weight", name)
        require(match is not None, f"unsupported fused reference tensor {name}")
        prefix, family = match.groups()
        parts = [f"{prefix}.{suffix}.weight" for suffix in FUSED[family]]
        require(all(part in control_shapes and part not in used for part in parts),
                f"incomplete or repeated comparison projections for {name}")
        columns, rows = shapes[name]
        segments = [control_shapes[part] for part in parts]
        require(all(len(segment_shape) == 2 and segment_shape[0] == columns for segment_shape, _ in segments)
                and sum(segment_shape[1] for segment_shape, _ in segments) == rows,
                f"comparison projections do not fill {name}")
        choices = tuple(sorted({ggml.name_of(kind) for _, kind in segments}))
        require(all(ggml.tensor_bytes(shapes[name], kind)[1] == kind and
                    ggml.tensor_bytes(shapes[name], kind)[0] % alignment == 0 for kind in choices),
                f"projected allocation needs a native fallback for {name}")
        used.update(parts)
        coordinates[name] = dict(zip(parts, (ggml.name_of(kind) for _, kind in segments), strict=True))
        if len(choices) == 1:
            assignment[name] = choices[0]
            fixed += ggml.tensor_bytes(shapes[name], choices[0])[0]
            continue
        groups.append(taxonomy.Group(name, family, tensors=[name], types=choices))
        costs[name] = {choice: sum(segment_shape[1] * (ggml.bits_per_weight(choice) -
                                                      ggml.bits_per_weight(ggml.name_of(kind))) ** 2
                                   for segment_shape, kind in segments)
                       for choice in choices}

    require(used == control_shapes.keys() and coordinates, "comparison ledger does not cover the fused reference")
    header_budget = max(reference.data_start, control.data_start) + 64 * 1024
    payload_budget = ceiling - header_budget
    if groups:
        assignment.update(allocator.allocate(groups, shapes, costs, payload_budget, fixed_bytes=fixed))
    projected = sum(aligned(ggml.tensor_bytes(shapes[name], name_type)[0], alignment)
                    for name, name_type in assignment.items())
    require(assignment.keys() == reference_shapes.keys() and projected <= payload_budget,
            "normalized allocation exceeded its GGUF budget")
    output = {name: (shapes[name], ggml.kind(name_type)) for name, name_type in assignment.items()}
    return taxonomy.exact_reference_lines(output, output), {
        "schema": 1,
        "ceiling_bytes": ceiling,
        "header_budget_bytes": header_budget,
        "projected_aligned_tensor_bytes": projected,
        "shared_tensors": len(shared),
        "fused_tensors": len(coordinates),
        "mixed_fused_tensors": len(groups),
        "types": dict(Counter(assignment.values())),
        "fused_choices": {name: {"control": parts, "candidate": assignment[name]} for name, parts in coordinates.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("rules", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    require(args.rules.absolute() != args.receipt.absolute(), "rules and receipt require separate output files")
    require(not args.rules.exists() and not args.receipt.exists(), "preserve the prior rules or receipt")
    reference, control = map(read_header, (args.reference, args.control))
    rules, receipt = plan(reference, control, args.control.stat().st_size)
    with args.rules.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(rules)
    save_json(args.receipt, receipt)


if __name__ == "__main__":
    main()
