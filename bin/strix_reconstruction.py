#!/usr/bin/env python3
"""Sample activation-weighted row reconstruction error for dense GGUF weights."""

import argparse
from collections import defaultdict
from pathlib import Path

from catalog.gguf import GGUF, row_size
from unsown_llm.common import require, save_json
from unsown_llm.quantsearch.taxonomy import role_of


def inventory(handle):
    return GGUF(handle, Path(handle.name).stat().st_size, include_shapes=True)


def reconstruct(reference, candidate, imatrix, sample_rows):
    import numpy as np
    from gguf import GGMLQuantizationType, dequantize

    def read_rows(handle, gguf, name, indices):
        shape, kind = gguf.tensor_shapes[name]
        require(len(shape) in (1, 2), f"expected a dense tensor: {name}")
        stride = row_size(shape[0], kind)
        base = gguf.data_start + gguf.tensor_offsets[name]
        raw = []
        for index in indices:
            handle.seek(base + stride * index)
            raw.append(handle.read(stride))
        data = np.frombuffer(b"".join(raw), dtype=np.uint8).reshape(len(indices), stride)
        return dequantize(data, GGMLQuantizationType(kind))

    with reference.open("rb") as source, candidate.open("rb") as target, imatrix.open("rb") as activation:
        source_gguf, target_gguf, activation_gguf = map(inventory, (source, target, activation))
        families = defaultdict(lambda: {"tensors": 0, "sample_rows": 0, "error": 0.0, "signal": 0.0})
        tensors = {}
        skipped = []
        for name, (shape, _) in source_gguf.tensor_shapes.items():
            if len(shape) != 2 or name not in target_gguf.tensor_shapes:
                continue
            activation_name = name + ".in_sum2"
            actual = activation_gguf.tensor_shapes.get(activation_name)
            if actual is None or actual[0] not in ([shape[0]], [shape[0], 1]) or actual[1] != 0:
                skipped.append(name)
                continue
            if activation_gguf.tensor_shapes.get(name + ".counts") not in (([1], 0), ([1, 1], 0)):
                skipped.append(name)
                continue
            require(target_gguf.tensor_shapes[name][0] == shape, f"candidate shape differs for {name}")
            importance = read_rows(activation, activation_gguf, activation_name, [0])[0].astype(np.float64)
            if not np.isfinite(importance).all() or importance.min() < 0 or importance.sum() <= 0:
                skipped.append(name)
                continue
            observations = read_rows(activation, activation_gguf, name + ".counts", [0])[0]
            if observations.size != 1 or observations[0] <= 0 or not np.isfinite(observations[0]):
                skipped.append(name)
                continue
            importance /= observations[0]
            count = min(shape[1], sample_rows)
            indices = [(2 * index + 1) * shape[1] // (2 * count) for index in range(count)]
            original = read_rows(source, source_gguf, name, indices).astype(np.float64)
            restored = read_rows(target, target_gguf, name, indices)
            error = float(np.sum(np.square(original - restored) * importance)) * shape[1] / count
            signal = float(np.sum(np.square(original) * importance)) * shape[1] / count
            tensors[name] = {"error": error, "signal": signal, "sample_rows": count}
            cell = families[role_of(name)[1]]
            cell["tensors"] += 1
            cell["sample_rows"] += count
            cell["error"] += error
            cell["signal"] += signal
    require(families, "importance matrix contains no matched dense tensors")
    for item in families.values():
        item["relative_error"] = item["error"] / item["signal"] if item["signal"] else None
    return {"schema": 1, "families": dict(families), "tensors": tensors, "skipped_tensors": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("imatrix", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--rows", type=int, default=16)
    args = parser.parse_args()
    require(args.rows > 0, "sample rows must be positive")
    save_json(args.receipt, reconstruct(args.reference, args.candidate, args.imatrix, args.rows))


if __name__ == "__main__":
    main()
