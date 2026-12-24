"""Record CPU kernel identities from a fresh, serial CubeCL PLIRON dump."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def identities(root):
    # The first artifact records the start of compilation, before optimization.
    # Never infer ordering from directory names or from the last write.
    entries = []
    for path in root.iterdir():
        match = re.fullmatch(r"([A-Za-z_]\w*)_[0-9a-f]{8}", path.name, re.ASCII)
        if not match or not path.is_dir() or path.is_symlink():
            raise ValueError(f"unexpected dump entry {path}")
        ir = path / "llvm.opt.ll"
        data = ir.read_bytes()
        # The suffix encodes the build's KernelId. Ignore only this specific
        # symbol, retaining all types, settings, constants and instructions.
        symbol = rb"@" + re.escape(path.name.encode()) + rb"(?=\()"
        if len(re.findall(rb"^define [^\n]*?" + symbol, data, re.M)) != 1:
            raise ValueError(f"missing or ambiguous entry point in {ir}")
        base = match[1]
        normalized = re.sub(symbol, b"@" + base.encode(), data)
        digest = hashlib.sha256(normalized).hexdigest()
        start = min(p.stat().st_mtime_ns for p in path.iterdir() if p.is_file())
        entries.append((start, path.name, f"{base}@sha256:{digest}"))
    if not entries or len({row[0] for row in entries}) != len(entries):
        raise ValueError("empty trace or ambiguous compilation order")
    entries.sort()
    return {"raw": [row[1] for row in entries], "kernels": [row[2] for row in entries]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    args = parser.parse_args()
    print(json.dumps(identities(args.dump), indent=2))
