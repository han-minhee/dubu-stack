#!/usr/bin/env python3
"""Record a locked publisher conversion for the native optimizer."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys

from dubu_llm.catalog.gguf import GGUF, LAZY_TABLE, SHA256, SHARD, require  # noqa: E402
from dubu_llm.catalog.checkpoint import LOCK, publisher_source  # noqa: E402


GGUF_CHECKSUM = re.compile(r"([a-f0-9]{64})  ([A-Za-z0-9_.-]+\.gguf)")
GEOMETRY_CONVERTER = "171527522610996f5f0acf12334e185156ca8f44"
GEOMETRY_PUBLISHERS = {
    "minimax-m3-1-flash": ("MiniMaxAI/MiniMax-M3.1-Flash", "ce7f4df87d2e05262f5775f373dac4772f134041"),
    "qwen3-8-flash-next": ("Qwen/Qwen3.8-Flash-Next", "812d96e10a0dd82b69d749e68693698cf6c36daa"),
}
MINIMAX_EXPERT = re.compile(r"blk\.\d+\.ffn_(?:gate|down|up)_exps\.(?:weight|scale|input_scale)")
NATIVE_TENSOR = re.compile(
    r"^\[\s*(\d+)/(\d+)\]\s+(\S+)\s+- \[[^\n]+?\], type =\s*(\w+), size = [\d.]+ MiB"
    r"(?: -> [\d.]+ MiB \((\w+)\))?[ \t]*$", re.M,
)
F32, BF16, NVFP4 = 0, 30, 40


@dataclass(frozen=True)
class ConversionReceipt:
    path: Path
    sha256: str
    reference_hashes: tuple[str, ...]


def reference_shards(first):
    split = SHARD.fullmatch(first.name)
    if split is None:
        return [first]
    stem, index, total = split.groups()
    count = int(total)
    require(index == "00001" and 2 <= count <= 100, "use the first GGUF shard")
    return [first.with_name(f"{stem}-{part:05d}-of-{count:05d}.gguf") for part in range(1, count + 1)]


def inventory(first):
    paths = reference_shards(first)
    split = len(paths) > 1
    fields = None
    tensors = {}
    bytes_on_disk = 0
    for index, path in enumerate(paths):
        size = path.stat().st_size
        with path.open("rb") as stream:
            gguf = GGUF(stream, size, include_shapes=True)
        if fields is None:
            fields = gguf.fields
        if split:
            require(gguf.fields.get("split.no") == index and gguf.fields.get("split.count") == len(paths),
                    f"{path.name}: GGUF split metadata mismatch")
        else:
            require(gguf.fields.get("split.count", 1) == 1, "split GGUF requires canonical shard names")
        require(not tensors.keys() & gguf.tensor_shapes.keys(), f"{path.name}: duplicate tensor across shards")
        tensors.update(gguf.tensor_shapes)
        bytes_on_disk += size
    if split:
        require(fields.get("split.tensors.count") == len(tensors), "GGUF shard tensor count mismatch")
    return fields, tensors, bytes_on_disk


def verify_publisher(publisher, model, lock):
    source, files = publisher_source(model, lock)
    expected = {**source, "files": files, "bytes": sum(item["bytes"] for item in files)}
    require(publisher == expected, "conversion publisher receipt differs from the locked checkpoint")


def _validate_minimax_geometry(fields, tensors):
    expected = {
        f"blk.{layer}.ffn_{projection}_exps": dimensions
        for layer in range(3, 60)
        for projection, dimensions in (
            ("gate", [6144, 3072, 128]), ("down", [3072, 6144, 128]), ("up", [6144, 3072, 128]),
        )
    }
    weights = set()
    require(fields.get("general.architecture") == "minimax-m3", "publisher MiniMax reference must be minimax-m3")
    for name, (shape, kind) in tensors.items():
        if MINIMAX_EXPERT.fullmatch(name) is None:
            continue
        stem, suffix = name.rsplit(".", 1)
        require(stem in expected, f"unexpected MiniMax expert tensor {name}")
        if suffix == "weight":
            require((shape, kind) == (expected[stem], NVFP4), f"invalid MiniMax NVFP4 expert geometry for {name}")
            weights.add(stem)
        else:
            require((shape, kind) == ([128], F32), f"invalid MiniMax F32 expert scale geometry for {name}")
    require(weights == expected.keys(), f"missing MiniMax expert weights: {', '.join(sorted(expected.keys() - weights))}")
    # The pinned writer omits all-identity scale vectors. Header inspection
    # can validate their geometry when present, but cannot prove omission.
    return expected


def check_minimax_matrix(first, matrix):
    """Check header coverage for the shipped MiniMax IQ3_XXS recipe."""
    with matrix.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            return  # Legacy matrices retain the quantizer's existing checks.
        try:
            fields, tensors, _ = inventory(first)
            experts = _validate_minimax_geometry(fields, tensors)
        except ValueError:
            return  # A different reference or tensor layout retains native behavior.
        stream.seek(0)
        imatrix = GGUF(stream, matrix.stat().st_size, include_shapes=True)

    require(imatrix.fields.get("general.type") == "imatrix", "expected an importance matrix GGUF")
    invalid = []
    for stem, (width, _, count) in experts.items():
        name = f"{stem}.weight"
        if (imatrix.tensor_shapes.get(f"{name}.counts") != ([1, count], F32) or
                imatrix.tensor_shapes.get(f"{name}.in_sum2") != ([width, count], F32)):
            invalid.append(name)
    require(not invalid, f"MiniMax IQ3_XXS importance matrix is missing or malformed for {', '.join(invalid)}")


def check_flash_quantization(log, disk_gib):
    rows = NATIVE_TENSOR.findall(log)
    count = len(rows)
    require(count > 0 and all(int(index) == i and int(total) == count
                             for i, (index, total, _, _, _) in enumerate(rows, 1)),
            "Flash Next native sizing did not enumerate every tensor")
    destinations = {name: (before.lower(), after.lower()) for _, _, name, before, after in rows}
    missing = set(re.findall(r"^llama_model_quantize_impl:     (\S+)[ \t]*$", log, re.M))
    uncovered = sorted(name for name in missing if destinations.get(name, ("", ""))[1] == "iq3_xxs")
    require(not uncovered, f"Flash Next IQ3_XXS requires calibration for {', '.join(uncovered)}")
    for name in ("blk.48.ffn_gate_exps.weight", "blk.48.ffn_up_exps.weight"):
        require(name in destinations and "q4_k" == (destinations[name][1] or destinations[name][0]),
                f"Flash Next preflight expected {name} in Q4_K")
    sizes = re.findall(r"^llama_model_quantize_impl: quant size\s*=\s*(\d+\.\d+) MiB", log, re.M)
    require(len(sizes) == 1 and 0 < float(sizes[0]) < disk_gib * 1024,
            "Flash Next native payload exceeds the output budget or is missing")


def _validate_flash_geometry(fields, tensors):
    rows = 320_001_536
    width = 160
    require(fields.get("general.architecture") == "qwen4exp", "publisher Flash Next reference must be qwen4exp")
    require(tensors.get(LAZY_TABLE) == ([width, rows], BF16) and "per_layer_token_embd.scale" not in tensors,
            "invalid Flash Next BF16 lookup geometry")
    layer_ids = fields.get("qwen4exp.ple.layers")
    require(layer_ids == [1] and type(layer_ids[0]) is int, "invalid Flash Next PLE layers")
    for key, expected in (
        ("embedding_length_per_layer_input", width), ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 8), ("ple.conv_kernel", 4),
    ):
        value = fields.get(f"qwen4exp.{key}")
        require(type(value) is int and value == expected, f"invalid Flash Next PLE metadata {key}")
    arrays = {}
    for key, size in (("layer_multipliers", 3), ("head_offsets", 16), ("head_vocab_sizes", 16)):
        value = fields.get(f"qwen4exp.ple.{key}")
        require(isinstance(value, list) and len(value) == size and all(type(n) is int and n >= 0 for n in value),
                f"invalid Flash Next PLE metadata {key}")
        arrays[key] = value
    require(all(size > 0 and offset + size <= rows
                for offset, size in zip(arrays["head_offsets"], arrays["head_vocab_sizes"])),
            "Flash Next PLE bucket extends beyond the lookup table")


def validate_reference_geometry(model, lock, fields, tensors):
    """Check an inventoried publisher reference for the exact supported conversion pins."""
    if model not in GEOMETRY_PUBLISHERS or lock["converter_revision"] != GEOMETRY_CONVERTER:
        return
    source = lock["models"][model]
    if (source["repo"], source["revision"]) != GEOMETRY_PUBLISHERS[model]:
        return
    validator = _validate_minimax_geometry if model == "minimax-m3-1-flash" else _validate_flash_geometry
    validator(fields, tensors)


def make_receipt(publisher, checksums, lock):
    verify_publisher(publisher, publisher["model"], lock)
    rows = [GGUF_CHECKSUM.fullmatch(line) for line in checksums.read_text(encoding="ascii").splitlines()]
    require(rows and all(rows), "expected sha256sum output with local GGUF basenames")
    first = checksums.parent / rows[0][2]
    paths = reference_shards(first)
    require([path.name for path in paths] == [row[2] for row in rows],
            "reference checksums must list the complete canonical shard set")
    files = []
    for path, row in zip(paths, rows):
        size = path.stat().st_size
        require(path.is_file() and size > 0, f"missing or empty converted reference: {path.name}")
        files.append({"path": path.name, "bytes": size, "sha256": row[1]})
    return {"schema": 1, "publisher": publisher, "reference": files}


def load_receipt(path, first, model, lock):
    raw = path.read_bytes()
    record = json.loads(raw)
    require(isinstance(record, dict) and type(record.get("schema")) is int and record["schema"] == 1,
            "unknown conversion receipt schema")
    verify_publisher(record["publisher"], model, lock)
    files = record["reference"]
    paths = reference_shards(first)
    require(isinstance(files, list) and len(files) == len(paths),
            "conversion receipt does not cover every reference shard")
    for path_on_disk, entry in zip(paths, files):
        require(isinstance(entry, dict) and entry.get("path") == path_on_disk.name and
                type(entry.get("bytes")) is int and entry["bytes"] > 0 and
                isinstance(entry.get("sha256"), str) and SHA256.fullmatch(entry["sha256"]) and
                path_on_disk.stat().st_size == entry["bytes"],
                f"conversion receipt does not match reference shard {path_on_disk.name}")
    return ConversionReceipt(path, hashlib.sha256(raw).hexdigest(), tuple(file["sha256"] for file in files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-minimax-matrix", nargs=2, type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--check-flash-quantization", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--disk-gib", type=int, help=argparse.SUPPRESS)
    parser.add_argument("publisher_receipt", type=Path, nargs="?")
    parser.add_argument("reference_checksums", type=Path, nargs="?",
                        help="sha256sum basename output beside the converted shard set")
    args = parser.parse_args()
    try:
        if args.check_minimax_matrix is not None:
            if args.publisher_receipt is not None:
                parser.error("matrix checking uses only the reference and matrix paths")
            check_minimax_matrix(*args.check_minimax_matrix)
            return
        if args.check_flash_quantization is not None:
            require(args.disk_gib is not None and args.disk_gib > 0, "pass the Flash Next output budget")
            check_flash_quantization(args.check_flash_quantization.read_text(encoding="utf-8"), args.disk_gib)
            return
        if args.publisher_receipt is None or args.reference_checksums is None:
            parser.error("publisher_receipt and reference_checksums are required")
        publisher = json.loads(args.publisher_receipt.read_text(encoding="utf-8"))
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        print(json.dumps(make_receipt(publisher, args.reference_checksums, lock), indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"reference_receipt: {error}\n")


if __name__ == "__main__":
    main()
