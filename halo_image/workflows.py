"""ComfyUI workflow builders and Flowy/Glancey provenance helpers."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from .models import DEFAULT_LOCK_PATH, load_lock

DEFAULT_WORKFLOWS_DIR = Path(__file__).resolve().parents[1] / "workflows"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_workflow_spec(name: str, workflows_dir: Path = DEFAULT_WORKFLOWS_DIR) -> dict[str, Any]:
    path = Path(workflows_dir) / name
    return json.loads(path.read_text(encoding="utf-8"))


def krea2_workflow_sha256(workflows_dir: Path = DEFAULT_WORKFLOWS_DIR) -> str:
    return sha256_bytes((Path(workflows_dir) / "krea2.json").read_bytes())


def build_krea2_workflow(
    prompt: str,
    *,
    width: int,
    height: int,
    seed: int,
    steps: int = 8,
    cfg: float = 1.0,
    lora_file: str | None = None,
    lora_strength: float = 1.0,
    filename_prefix: str = "halo/krea2",
    workflows_dir: Path = DEFAULT_WORKFLOWS_DIR,
) -> dict[str, Any]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Krea 2 prompt must be a non-empty string")
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive")
    spec = load_workflow_spec("krea2.json", workflows_dir=workflows_dir)
    graph = copy.deepcopy(spec["prompt"])
    graph["positive"]["inputs"]["text"] = prompt
    graph["latent"]["inputs"]["width"] = int(width)
    graph["latent"]["inputs"]["height"] = int(height)
    graph["sampler"]["inputs"]["seed"] = int(seed)
    graph["sampler"]["inputs"]["steps"] = int(steps)
    graph["sampler"]["inputs"]["cfg"] = float(cfg)
    graph["save"]["inputs"]["filename_prefix"] = filename_prefix
    if lora_file:
        graph["lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["unet", 0],
                "lora_name": lora_file,
                "strength_model": float(lora_strength),
            },
        }
        graph["sampler"]["inputs"]["model"] = ["lora", 0]
    return graph


def build_minimax_h3_workflow(
    prompt: str,
    *,
    kind: str = "cover",
    seed: int = 42,
    width: int | None = None,
    height: int | None = None,
    reference_image: str | None = None,
    filename_prefix: str | None = None,
    workflows_dir: Path = DEFAULT_WORKFLOWS_DIR,
) -> dict[str, Any]:
    if kind not in {"cover", "portrait"}:
        raise ValueError(f"Unsupported MiniMax H3 kind: {kind!r}")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("MiniMax H3 prompt must be a non-empty string")

    if kind == "cover":
        if reference_image is not None:
            raise ValueError("MiniMax H3 cover workflow does not accept a reference image")
        graph = load_workflow_spec("minimax_h3_cover.json", workflows_dir=workflows_dir)
        default_w, default_h = 1536, 1152
    else:
        if not reference_image or "<Picture 1>" not in prompt:
            raise ValueError(
                "MiniMax H3 portrait workflow requires a reference image and '<Picture 1>' in prompt"
            )
        graph = load_workflow_spec("minimax_h3_portrait.json", workflows_dir=workflows_dir)
        graph["9"]["inputs"]["image"] = reference_image
        default_w, default_h = 1152, 1536

    w = int(width if width is not None else default_w)
    h = int(height if height is not None else default_h)
    if w <= 0 or h <= 0:
        raise ValueError("Width and height must be positive")

    graph["4"]["inputs"]["prompt"] = prompt
    graph["4"]["inputs"]["width"] = w
    graph["4"]["inputs"]["height"] = h
    graph["6"]["inputs"]["seed"] = int(seed)
    graph["8"]["inputs"]["filename_prefix"] = filename_prefix or f"flowy/{kind}"
    return graph


def minimax_h3_sidecar(
    *,
    item_id: str,
    kind: str,
    variant: int,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    raw_png_bytes: bytes,
    prompt_id: str,
    reference: dict[str, Any] | None = None,
    lock_path: Path = DEFAULT_LOCK_PATH,
) -> dict[str, Any]:
    """Build a sidecar record compatible with Flowy's `import_generated_images.py`."""
    if kind not in {"covers", "portraits"}:
        raise ValueError(f"Sidecar kind must be 'covers' or 'portraits', got {kind!r}")
    lock = load_lock(lock_path)
    h3_files = lock["models"]["minimax-h3-image"]["files"]
    files_map: dict[str, str] = {}
    sha_map: dict[str, str] = {}
    for entry in h3_files:
        role = entry["role"]
        files_map[role] = Path(entry["target"]).name
        sha_map[role] = entry["sha256"]

    return {
        "id": item_id,
        "kind": kind,
        "variant": int(variant),
        "model": "minimax-h3-image",
        "files": files_map,
        "file_sha256s": sha_map,
        "prompt": prompt,
        "negative_prompt": "",
        "size": f"{int(width)}x{int(height)}",
        "seed": int(seed),
        "steps": 6,
        "cfg": 1,
        "sampler": "euler",
        "scheduler": "simple",
        "reference": reference,
        "sha256": sha256_bytes(raw_png_bytes),
        "prompt_id": prompt_id,
    }
