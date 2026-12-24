"""Compare the locked Dubu fork with extracted packages or real crates.io."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tomllib

root = Path(__file__).resolve().parents[1]
url = "https://github.com/han-minhee/cubecl.git"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("destination", type=Path)
parser.add_argument("--archives", type=Path, help="CubeCL target/package before publication")
parser.add_argument("--fork", type=Path, help="local dubu branch before the first push")
args = parser.parse_args()
dst = args.destination.resolve()


def require(condition, message):
    if not condition:
        parser.error(message)


def packages(folder):
    return tomllib.loads((folder / "Cargo.lock").read_text(encoding="utf-8"))["package"]


def external(entries):
    return {(p["name"], p["version"], p.get("source"), p.get("checksum"))
            for p in entries if not p["name"].startswith("dubu-cubecl")}


manifest = (root / "Cargo.toml").read_text(encoding="utf-8")
workspace = tomllib.loads(manifest)
dep = workspace["workspace"]["dependencies"]["cubecl"]
require("patch" not in workspace and dep["package"] == "dubu-cubecl"
        and dep["git"] == url and dep["branch"] == "dubu", "unexpected CubeCL source")
locked = packages(root)
family = {p["name"]: p for p in locked if p["name"].startswith("dubu-cubecl")}
require(len(family) == 22, "review the package set")
source = family["dubu-cubecl"]["source"]
revision = source.split("#")[-1]
require(re.fullmatch("[a-f0-9]{40}", revision) and
        source == f"git+{url}?branch=dubu#{revision}", "unexpected lock origin")
for p in locked:
    name = p["name"]
    if name in family:
        require(p["source"] == source and "=" + p["version"] == dep["version"], name)
    else:
        require(not p.get("source", "").startswith("git+"), name)
        require(not name.startswith("cubecl") or name == "cubecl-hip-sys", name)

if args.fork:
    head = subprocess.check_output(["git", "-C", args.fork, "rev-parse", "refs/heads/dubu"],
                                   text=True).strip()
    require(head == revision, "local dubu branch differs from Cargo.lock")
    # Route only this invocation's fork fetch to the local Git repository.
    n = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
    os.environ.update({"CARGO_NET_GIT_FETCH_WITH_CLI": "true",
                       "GIT_CONFIG_COUNT": str(n + 1),
                       f"GIT_CONFIG_KEY_{n}": f"url.{args.fork.resolve().as_uri()}.insteadOf",
                       f"GIT_CONFIG_VALUE_{n}": url})

require(not dst.is_relative_to(root), "choose a fresh directory outside the repository")
dst.mkdir(parents=True, exist_ok=False)
for name in ["crates", "catalog", "xtask", "deploy/examples"]:
    shutil.copytree(root / name, dst / name, ignore=shutil.ignore_patterns("target", ".git"))
for name in ["README.md", "LICENSE-MIT", "LICENSE-APACHE", "NOTICE", "Cargo.lock", "rust-toolchain.toml"]:
    shutil.copyfile(root / name, dst / name)
for name in ("dubu", "dubu-server", "dubu-cli"):
    for lic in ("LICENSE-MIT", "LICENSE-APACHE", "NOTICE"):
        require((dst / "crates" / name / lic).read_bytes() == (dst / lic).read_bytes(), name)

# Cargo removes git and branch when normalizing a git + version dependency.
selector = f'git = "{url}", branch = "dubu", '
require(manifest.count(selector) == 1, "review the CubeCL selector")
manifest = manifest.replace(selector, "")
if args.archives:
    manifest += '\n[patch.crates-io]\n'
    for name, p in family.items():
        stem = f"{name}-{p['version']}"
        with tarfile.open(args.archives / (stem + ".crate")) as archive:
            info = json.load(archive.extractfile(stem + "/.cargo_vcs_info.json"))
            require(info["git"] == {"sha1": revision}, f"incorrect archive revision for {name}")
            archive.extractall(dst / "packages", filter="data")
        manifest += f'{name} = {{ path = "packages/{stem}" }}\n'
(dst / "Cargo.toml").write_text(manifest, encoding="utf-8")

release = workspace["profile"]["release"]
require(release["opt-level"] == 3 and release["lto"] == "thin" and
        release["codegen-units"] == 1, "release optimizations changed")
targets = {
    "x86_64-unknown-linux-gnu": ["wgpu", "hip", "cuda", "cpu", "vulkan"],
    "aarch64-unknown-linux-gnu": ["wgpu", "cpu"],
    "aarch64-apple-darwin": ["metal-native", "cpu", "metal"],
    "x86_64-pc-windows-msvc": ["wgpu", "cuda", "cpu"],
    "aarch64-pc-windows-msvc": ["wgpu"],
}


def tree(folder, target, backend, frozen):
    cmd = ["cargo", "tree", "-p", "dubu-cli", "--no-default-features",
           "--features", backend, "--target", target, "--edges", "normal,build",
           "--prefix", "none", "--format", "{p}|{f}"]
    if frozen:
        cmd.append("--locked")
    raw = subprocess.check_output(cmd, cwd=folder, text=True)
    entries = set()
    for line in raw.splitlines():
        if "|" in line:
            package, features = line.split("|", 1)
            entries.add(package.split(" (")[0] + "|" + features.removesuffix(" (*)"))
    require(any(line.startswith("dubu-cubecl v") for line in entries), backend)
    required = {"hip": {"hip", "hip-rocwmma"}, "metal-native": {"metal"},
                "metal": {"wgpu", "wgpu-msl"}, "vulkan": {"wgpu", "vulkan"}}
    features = next(line.split("|")[1] for line in entries if line.startswith("dubu-cubecl v"))
    require(required.get(backend, {backend}) <= set(features.split(",")),
            f"{backend}: missing optimized features in {features}")
    return sorted(entries)


report = {}
for target, backends in targets.items():
    for backend in backends:
        expected = tree(root, target, backend, True)
        actual = tree(dst, target, backend, bool(report))
        key = f"{target}/{backend}"
        require(expected == actual, f"{key}: {set(expected) ^ set(actual)}")
        report[key] = hashlib.sha256("\n".join(actual).encode()).hexdigest()
        print(key, "matched", flush=True)

staged = packages(dst)
require(external(staged) == external(locked), "external dependency drift")
selected = [p for p in staged if p["name"] in family]
require(len(selected) == len(family), "duplicate or missing CubeCL dependency")
for p in selected:
    require("=" + p["version"] == dep["version"], p["name"])
    if args.archives:
        require("source" not in p, "expected extracted archive")
    else:
        require(p.get("source") == "registry+https://github.com/rust-lang/crates.io-index"
                and p.get("checksum"), "expected crates.io package")

def sources(folder):
    raw = subprocess.check_output(["cargo", "metadata", "--format-version", "1",
                                   "--locked", "--all-features"], cwd=folder)
    return {p["name"]: Path(p["manifest_path"]).parent for p in json.loads(raw)["packages"]
            if p["name"] in family}


def files(folder):
    paths = [p for name in ("src", "build") for p in (folder / name).rglob("*") if p.is_file()]
    paths += list(folder.glob("build.rs"))
    return {p.relative_to(folder).as_posix():
            hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


originals = sources(root)
copies = sources(dst)
require(originals.keys() == copies.keys() == family.keys(), "incomplete all-feature graph")
fingerprints = {}
for name, original in originals.items():
    copy = copies[name]
    vcs = json.loads((copy / ".cargo_vcs_info.json").read_bytes())
    require(vcs["git"] == {"sha1": revision}, f"{name}: wrong package revision")
    require(tomllib.loads((original / "Cargo.toml").read_text(encoding="utf-8")) ==
            tomllib.loads((copy / "Cargo.toml.orig").read_text(encoding="utf-8")),
            f"{name}: changed source manifest")
    inputs = files(original)
    require(inputs == files(copy), f"{name}: source or build input mismatch")
    fingerprints[name] = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
print(f"Matched source and build inputs for {len(fingerprints)} CubeCL packages")

head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
manifests = {path.relative_to(root).as_posix():
             hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
             for path in [root / "Cargo.toml", root / "Cargo.lock", root / "rust-toolchain.toml",
                          root / "xtask/Cargo.toml", *sorted((root / "crates").glob("*/Cargo.toml"))]}
(dst / "parity.json").write_text(json.dumps({"commit": head, "manifests": manifests,
    "revision": revision, "features": report,
    "inputs": fingerprints, "source": "archives" if args.archives else "crates.io"}, indent=2) + "\n", encoding="utf-8")
