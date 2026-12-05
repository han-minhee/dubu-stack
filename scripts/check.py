#!/usr/bin/env python3
"""Run Dubu source checks and test the installed component wheels."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import venv


ROOT = Path(__file__).resolve().parents[1]
PYTHON_COMPONENTS = ("llm", "image")
VERSION_SOURCES = {
    "engine/Cargo.toml": ("workspace", "package"),
    "llm/appliance/Cargo.toml": ("package",),
    "llm/pyproject.toml": ("project",),
    "image/pyproject.toml": ("project",),
}


def run(*command, cwd=ROOT, env=None):
    subprocess.run(command, cwd=cwd, env=env, check=True)


def check_versions():
    versions = {}
    for filename, table in VERSION_SOURCES.items():
        with (ROOT / filename).open("rb") as source:
            data = tomllib.load(source)
        for field in table:
            data = data[field]
        versions[filename] = data["version"]
    if len(set(versions.values())) != 1:
        raise ValueError(f"Dubu package versions differ: {versions}")


def check_engine():
    component = ROOT / "engine"
    if not (component / "Cargo.toml").is_file():
        raise ValueError("Engine source is missing from the monorepo")
    run("cargo", "fmt", "--all", "--check", cwd=component)
    run("cargo", "check", "--workspace", "--locked", cwd=component)
    run("cargo", "test", "--locked", "-p", "dubu-core", "-p", "dubu-weights",
        "-p", "dubu-gguf", "-p", "dubu-tokenizer", "-p", "dubu-dist", cwd=component)


def check_python(component, *, contracts=False):
    with TemporaryDirectory(prefix=f"dubu-check-{component}-") as directory:
        scratch = Path(directory)
        environment = scratch / "venv"
        venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        env = {**os.environ, "PYTHONUTF8": "1"}
        run(python, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", str(scratch), str(ROOT / component),
            cwd=scratch, env=env)
        (wheel,) = scratch.glob(f"dubu_{component}-*.whl")
        run(python, "-m", "pip", "install", "--no-deps", "--no-index", str(wheel), cwd=scratch, env=env)
        module = "dubu_llm" if component == "llm" else "dubu_image.cli"
        run(python, "-I", "-m", module, "--help", cwd=scratch, env=env)
        if component == "llm":
            run(python, "-I", "-m", "behavior_pipeline", "--help", cwd=scratch, env=env)
        run(python, "-m", "unittest", "discover", "-s", "tests", "-v", cwd=ROOT / component, env=env)
        if contracts:
            run(python, "-I", "-m", "unittest", "discover", "-s", str(ROOT / "tests/contracts"), "-v",
                cwd=scratch, env=env)


def check_appliance():
    manifest = str(ROOT / "llm/appliance/Cargo.toml")
    run("cargo", "+1.100.0", "fmt", "--manifest-path", manifest, "--check")
    run("cargo", "+1.100.0", "clippy", "--locked", "--manifest-path", manifest, "--all-targets", "--", "-D", "warnings")
    run("cargo", "+1.100.0", "test", "--locked", "--manifest-path", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", nargs="?", default="all", choices=("all", "engine", *PYTHON_COMPONENTS))
    parser.add_argument("--native", action="store_true", help="also check the Linux Rust appliance")
    args = parser.parse_args()
    if args.native and (not sys.platform.startswith("linux") or args.component not in ("llm", "all")):
        parser.error("--native applies to llm or all on Linux")
    checks = []
    if args.component == "all":
        checks.append(("versions", check_versions))
    if args.component in ("all", "engine"):
        checks.append(("engine", check_engine))
    if args.component in ("all", "llm"):
        checks.append(("llm", lambda: check_python("llm")))
    if args.component in ("all", "image"):
        checks.append(("image and coordination contract", lambda: check_python("image", contracts=True)))
    if args.native:
        checks.append(("LLM appliance", check_appliance))
    failed = []
    for name, check in checks:
        print(f"Checking {name}", flush=True)
        try:
            check()
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"{name}: {error}", file=sys.stderr, flush=True)
            failed.append(name)
    if failed:
        print(f"Checks failed: {', '.join(failed)}", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
