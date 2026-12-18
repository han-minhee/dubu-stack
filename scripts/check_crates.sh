#!/usr/bin/env bash
set -euo pipefail

allow_dirty=0
if (( $# == 1 )) && [[ $1 == "--allow-dirty" ]]; then
    allow_dirty=1
elif (( $# != 0 )); then
    echo "Usage: check_crates.sh [--allow-dirty]" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

if (( allow_dirty == 0 )) && [[ -n $(git status --porcelain) ]]; then
    echo "Run check_crates.sh from a clean checkout (or pass --allow-dirty)." >&2
    exit 1
fi

dirty_args=()
if (( allow_dirty )); then
    dirty_args+=(--allow-dirty)
fi

cargo publish --dry-run --workspace --locked --registry crates-io "${dirty_args[@]}"
cargo package --workspace --locked --no-verify "${dirty_args[@]}"

python3 - "$allow_dirty" <<'PY'
import json
from pathlib import Path
import subprocess
import sys
import tarfile

allow_dirty = sys.argv[1] == "1"
metadata = json.loads(subprocess.check_output([
    "cargo", "metadata", "--locked", "--no-deps", "--format-version", "1",
]))
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
package_dir = Path(metadata["target_directory"]) / "package"
workspace = set(metadata["workspace_members"])
norm = lambda data: data.replace(b"\r\n", b"\n")
readme = norm(Path("crates/README.md").read_bytes())

for package in metadata["packages"]:
    if package["id"] not in workspace or package["publish"] == []:
        continue
    name = package["name"]
    release = f"{name}-{package['version']}"
    archive_path = package_dir / f"{release}.crate"
    if not archive_path.is_file():
        raise SystemExit(f"Missing packaged archive: {archive_path}")
    with tarfile.open(archive_path) as archive:
        def read_file(path):
            member = archive.getmember(f"{release}/{path}")
            if not member.isfile():
                raise SystemExit(f"{archive_path}: {path} is not a regular file")
            return archive.extractfile(member).read()

        if norm(read_file("README.md")) != readme:
            raise SystemExit(f"{archive_path}: README.md differs from crates/README.md")
        if name == "dubu-ops":
            expected_assets = {
                "assets/heretic-config.toml": Path("catalog/heretic/config.toml"),
                "assets/qwen3-1-node.json": Path("deploy/examples/qwen3-1-node.json"),
            }
            for pkg_path, repo_path in expected_assets.items():
                if norm(read_file(pkg_path)) != norm(repo_path.read_bytes()):
                    raise SystemExit(f"{archive_path}: {pkg_path} differs from {repo_path}")
        if name in ("dubu-cli", "dubu-appliance") and not read_file("Cargo.lock"):
            raise SystemExit(f"{archive_path}: Cargo.lock is empty")
        if not allow_dirty:
            vcs = json.loads(read_file(".cargo_vcs_info.json"))["git"]
            if vcs["sha1"] != revision or vcs.get("dirty"):
                raise SystemExit(f"{archive_path}: source revision differs from clean HEAD")
    print(f"Verified {archive_path.name}")
PY
