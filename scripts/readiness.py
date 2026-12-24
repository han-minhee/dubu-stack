"""Read-only release checks. No uploads, device discovery or model downloads."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tomllib
import tempfile

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--local", action="store_true", help="source checks only")
mode.add_argument("--preflight", action="store_true", help="before repository cutover and publication")
parser.add_argument("--dist", type=Path)
parser.add_argument("--evidence", type=Path)
parser.add_argument("--registry", type=Path, help="registry rehearsal parity.json")
args = parser.parse_args()
failures = []


def check(label, ok):
    print("PASS" if ok else "BLOCKED", label, flush=True)
    if not ok:
        failures.append(label)


def git(*cmd):
    return subprocess.check_output(["git", *cmd], cwd=root, text=True).strip()


def run(*cmd):
    return subprocess.run(cmd, cwd=root).returncode == 0


head = git("rev-parse", "HEAD")
version = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["package"]["version"]
tag = "v" + version
packages = tomllib.loads((root / "Cargo.lock").read_text())["package"]
family = [p for p in packages if p["name"].startswith("dubu-cubecl")]
sources = {p["source"] for p in family}
check("one pinned CubeCL family", len(family) == 22 and len(sources) == 1 and
      family[0]["source"].startswith("git+https://github.com/han-minhee/cubecl.git?branch=dubu#"))
check("clean checkout", not git("status", "--porcelain"))
check("catalog, cards and license checksums", run(sys.executable, "scripts/prepare-hub.py"))
check("crate notices and licenses", all((root / "crates" / crate / name).read_bytes() ==
      (root / name).read_bytes() for name in ["NOTICE", "LICENSE-MIT", "LICENSE-APACHE"]
      for crate in ["dubu", "dubu-cli", "dubu-server"]))
check("release documentation", all((root / file).is_file() for file in [
    "SECURITY.md", "CONTRIBUTING.md", "docs/setup.md", "docs/release.md",
    "docs/model-licenses.md", "crates/README.md"]))
if args.local:
    print("Local checks only. Publication has not been qualified.")
else:
    report = json.loads(args.registry.read_bytes()) if args.registry else {}
    matched = False
    if report.get("source") == "crates.io" and report.get("commit") == head:
        # Recompute the exact package names, target/feature sets and input digests.
        with tempfile.TemporaryDirectory() as tmp:
            fresh = Path(tmp) / "registry"
            matched = run(sys.executable, "scripts/stage-registry.py", fresh) and (
                report == json.loads((fresh / "parity.json").read_bytes()))
    check("crates.io graph and package inputs", matched)
    evidence = args.evidence / "release.json" if args.evidence else None
    review = json.loads(evidence.read_bytes()) if evidence and evidence.is_file() else {}
    check("reviewed source", review.get("commit") == head and review.get("tag") == tag)
    for gate in ("docs_build", "model_terms", "anonymous_catalog", "optimization_parity"):
        check(gate, review.get(gate) is True)
    if args.preflight:
        check("staged_install", review.get("staged_install") is True)
        check("signing_ready", review.get("signing_ready") is True)
        print("Preflight only. Final checks require live installation, repository settings and signed tag.")
    else:
        for gate in ("crate_install", "repository_settings", "signed_tag"):
            check(gate, review.get(gate) is True)
    check("12 archives with matching runtime evidence", bool(args.dist and args.evidence) and
          run(sys.executable, "scripts/release-assets.py", "--dist", args.dist.resolve(),
              "--tag", tag, "--evidence", args.evidence.resolve(), "--check-only"))
if failures:
    raise SystemExit(f"{len(failures)} checks blocked")
