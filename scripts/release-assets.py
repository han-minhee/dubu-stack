"""Check a build, or bind release qualification records to exact archive bytes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import tomllib

from release_parity import parity_ok

matrix = {
    "x86_64-unknown-linux-gnu": ["wgpu", "hip", "cuda", "cpu"],
    "aarch64-unknown-linux-gnu": ["wgpu", "cpu"],
    "aarch64-apple-darwin": ["metal-native", "cpu"],
    "x86_64-pc-windows-msvc": ["wgpu", "cuda", "cpu"],
    "aarch64-pc-windows-msvc": ["wgpu"],
}
runners = {
    "x86_64-unknown-linux-gnu": ["self-hosted", "linux", "x64", "heavy"],
    "aarch64-unknown-linux-gnu": "ubuntu-24.04-arm",
    "aarch64-apple-darwin": ["self-hosted", "macos", "arm64", "release"],
    "x86_64-pc-windows-msvc": ["self-hosted", "windows", "x64", "release"],
    "aarch64-pc-windows-msvc": ["self-hosted", "windows", "arm64", "release"],
}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--matrix", choices=["all", *matrix])
parser.add_argument("--binary", type=Path)
parser.add_argument("--target")
parser.add_argument("--backend")
parser.add_argument("--check-only", action="store_true")
parser.add_argument("--dist", type=Path)
parser.add_argument("--tag")
parser.add_argument("--evidence", type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
version = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["version"]

if args.matrix:
    print(json.dumps({"include": [
        {"os": runners[target], "target": target, "backend": backend}
        for target, backends in matrix.items() if args.matrix in ("all", target)
        for backend in backends
    ]}))
elif args.binary:
    if args.backend not in matrix.get(args.target, []):
        parser.error("unsupported binary")
    if f"host: {args.target}" not in subprocess.check_output(["rustc", "-vV"], text=True).splitlines():
        parser.error("builder target mismatch")
    with tempfile.TemporaryDirectory() as home:
        (Path(home) / "dubu.toml").write_text("setup_version = 1\n", encoding="utf-8")
        env = dict(os.environ, DUBU_HOME=home)
        env.pop("DUBU_CONFIG_PATH", None)
        lines = subprocess.check_output([args.binary.resolve(), "--version"], env=env,
                                        text=True, timeout=30).splitlines()
    if lines != [f"dubu {version}", f"backends={args.backend}"]:
        parser.error(f"unexpected binary identity {lines}")
elif args.dist and args.tag == f"v{version}":
    expected = {}
    for target, backends in matrix.items():
        ext = "zip" if "windows" in target else "tar.gz"
        for backend in backends:
            expected[f"dubu-{args.tag}-{target}-{backend}.{ext}"] = backend
    actual = {p.name for p in args.dist.glob("dubu-*") if p.is_file()}
    if actual != set(expected):
        parser.error(f"release matrix mismatch {actual ^ set(expected)}")
    if args.evidence:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        models = {w["sha256"] for w in json.loads((root / "catalog/native-weights.json").read_bytes())}
        starter = json.loads((root / "catalog/models/qwen3-0.6b.json").read_bytes())
        models.add(starter["variants"][starter["default_variant"]]["files"][0]["sha256"])
    checksums = []
    for name in sorted(expected):
        with (args.dist / name).open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        checksums.append(f"{sha}  {name}\n")
        if args.evidence:
            record = json.loads((args.evidence / f"{name}.json").read_bytes())
            if (record.get("sha256") != sha or record.get("backend") != expected[name]
                    or record.get("chat_passed") is not True or not record.get("hardware")
                    or record.get("model_sha256") not in models or record.get("commit") != commit
                    or record.get("archive") != name or record.get("emulated") is not False
                    or not parity_ok(record)):
                parser.error(f"missing or stale runtime evidence for {name}")
    sums = args.dist / "SHA256SUMS.txt"
    content = "".join(checksums).encode()
    if args.check_only:
        if not sums.is_file() or sums.read_bytes() != content:
            parser.error("missing or modified checksum list")
    else:
        sums.write_bytes(content)
else:
    parser.error(f"pass --binary with target and backend, or --dist with --tag v{version}")
