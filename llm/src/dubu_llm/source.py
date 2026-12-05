"""Resolve source identity for builds and releases."""

from pathlib import Path
import subprocess

from .common import require


REPO = "han-minhee/dubu"
SOURCE_URL = f"https://github.com/{REPO}"
LLM_COMPONENT = "llm"
IMAGE_COMPONENT = "image"


def monorepo_root(checkout):
    checkout = Path(checkout).resolve(strict=True)
    root = Path(subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "--show-toplevel"], text=True,
    ).strip()).resolve()
    component = root / LLM_COMPONENT
    require(checkout in (root, component) and (component / "pyproject.toml").is_file()
            and (root / IMAGE_COMPONENT / "pyproject.toml").is_file(),
            "expected the Dubu checkout root or its llm directory")
    return root
