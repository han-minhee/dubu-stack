#!/usr/bin/env python3
"""Record a locked publisher conversion for the native optimizer."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "appliance"))
from catalog import SHA256, SHARD, require  # noqa: E402
from checkpoint import LOCK, publisher_source  # noqa: E402


GGUF_CHECKSUM = re.compile(r"([a-f0-9]{64})  ([A-Za-z0-9_.-]+\.gguf)")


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


def verify_publisher(publisher, model, lock):
    source, files = publisher_source(model, lock)
    expected = {**source, "files": files, "bytes": sum(item["bytes"] for item in files)}
    require(publisher == expected, "conversion publisher receipt differs from the locked checkpoint")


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
    parser.add_argument("publisher_receipt", type=Path)
    parser.add_argument("reference_checksums", type=Path, help="sha256sum basename output beside the converted shard set")
    args = parser.parse_args()
    try:
        publisher = json.loads(args.publisher_receipt.read_text(encoding="utf-8"))
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        print(json.dumps(make_receipt(publisher, args.reference_checksums, lock), indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"reference_receipt: {error}\n")


if __name__ == "__main__":
    main()
