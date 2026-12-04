#!/usr/bin/env python3
"""Compare BF16 Qwen fused GGUF rows with the official source shards."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct

from catalog.gguf import GGUF
from unsown_llm.common import read_json, require, save_json


def tiled_to_grouped(row, keys, values_per_key, width):
    head, offset = divmod(row, width)
    tile, key_head = divmod(head, keys)
    return (key_head * values_per_key + tile) * width + offset


def strings_digest(items):
    result = hashlib.sha256(struct.pack("<IIQ", 9, 8, len(items)))
    for text in items:
        data = text.encode()
        result.update(struct.pack("<Q", len(data)))
        result.update(data)
    return result.hexdigest()


def verify_tokenizer(source, gguf):
    raw = (source / "tokenizer.json").read_bytes()
    tokenizer = json.loads(raw)
    vocabulary = {index: text for text, index in tokenizer["model"]["vocab"].items()}
    vocabulary.update({entry["id"]: entry["content"] for entry in tokenizer["added_tokens"]})
    token_count = gguf.tensor_shapes["token_embd.weight"][0][1]
    tokens = [vocabulary.get(index, f"[PAD{index}]") for index in range(token_count)]
    merges = [entry if isinstance(entry, str) else " ".join(entry) for entry in tokenizer["model"]["merges"]]
    require(strings_digest(tokens) == gguf.tokenizer_sha256["tokenizer.ggml.tokens"], "GGUF token IDs differ")
    require(strings_digest(merges) == gguf.tokenizer_sha256["tokenizer.ggml.merges"], "GGUF BPE merges differ")
    return {"source_tokens": len(vocabulary), "gguf_tokens": token_count, "merges": len(merges),
            "source_sha256": hashlib.sha256(raw).hexdigest()}


def verify(source, reference):
    config = read_json(source / "config.json")["text_config"]
    weight_map = read_json(source / "model.safetensors.index.json")["weight_map"]
    key_heads = config["linear_num_key_heads"]
    value_heads = config["linear_num_value_heads"]
    values_per_key = value_heads // key_heads
    width = config["linear_value_head_dim"]
    qk_rows = 2 * key_heads * config["linear_key_head_dim"]
    value_rows = width * value_heads
    columns = config["hidden_size"]
    bytes_per_row = 2 * columns

    @lru_cache
    def shard_header(path):
        with path.open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            require(0 < size < 100 * 1024**2, "invalid Safetensors header length")
            return 8 + size, json.loads(stream.read(size))

    def read_source_row(name, row):
        path = source / weight_map[name]
        base, header = shard_header(path)
        item = header[name]
        require(item["dtype"] == "BF16" and item["shape"][1] == columns and
                0 <= row < item["shape"][0], f"unexpected source row layout for {name}")
        with path.open("rb") as stream:
            stream.seek(base + item["data_offsets"][0] + bytes_per_row * row)
            return stream.read(bytes_per_row)

    with reference.open("rb") as stream:
        gguf = GGUF(stream, reference.stat().st_size, include_shapes=True, fingerprint_tokenizer=True)
        require(gguf.fields["general.architecture"] == "qwen35", "expected a qwen35 GGUF")
        checked = {}
        for leaf in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
            suffix = f".linear_attn.{leaf}.weight"
            for name in sorted(weight_map):
                if not name.endswith(suffix):
                    continue
                layer = int(name.removesuffix(suffix).rsplit(".", 1)[1])
                attention = leaf in ("in_proj_qkv", "in_proj_z")
                family = "attn_qkv_gate" if attention else "ssm_beta_alpha"
                target = f"blk.{layer}.{family}.weight"
                shape, kind = gguf.tensor_shapes[target]
                expected = [columns, qk_rows + 2 * value_rows if attention else 2 * value_heads]
                require(kind == 30 and shape == expected, f"unexpected fused GGUF shape for {target}")
                reordered_rows = value_rows if attention else value_heads
                row_width = width if attention else 1
                offset = {"in_proj_qkv": 0, "in_proj_z": qk_rows + value_rows,
                          "in_proj_b": 0, "in_proj_a": value_heads}[leaf]
                plain = qk_rows if leaf == "in_proj_qkv" else 0
                rows = {0, plain + reordered_rows - 1, plain + row_width, plain + key_heads * row_width}
                if plain:
                    rows.update({plain - 1, plain})
                for row in sorted(row for row in rows if row < plain + reordered_rows):
                    origin = row if row < plain else plain + tiled_to_grouped(
                        row - plain, key_heads, values_per_key, row_width)
                    data = read_source_row(name, origin)
                    stream.seek(gguf.data_start + gguf.tensor_offsets[target] + bytes_per_row * (row + offset))
                    require(len(data) == bytes_per_row and data == stream.read(bytes_per_row),
                            f"fused row differs for {target} from {name} row {origin}")
                    checked[target] = checked.get(target, 0) + 1
    require(checked, "no source rows matched the fused Qwen projections")
    mtp = {key: value for key, value in gguf.fields.items() if "nextn" in key}
    return {"schema": 1, "sampled_bf16_rows": checked, "mtp_metadata": mtp, "tokenizer": verify_tokenizer(source, gguf),
            "source_template_sha256": hashlib.sha256((source / "chat_template.jinja").read_bytes()).hexdigest(),
            "gguf_template_sha256": hashlib.sha256(gguf.fields["tokenizer.chat_template"].encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    save_json(args.receipt, verify(args.source, args.reference))


if __name__ == "__main__":
    main()
