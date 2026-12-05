"""Pinned model lock verification, staging, and ComfyUI root assembly."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone
from typing import Any, Iterable

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "_assets"
if not ASSETS_DIR.is_dir():
    ASSETS_DIR = PACKAGE_DIR.parent
DEFAULT_LOCK_PATH = ASSETS_DIR / "models" / "lock.json"


@dataclass(frozen=True)
class LockedArtifact:
    model_id: str
    kind: str  # "base" | "lora"
    role: str
    repo: str
    revision: str
    path: str
    target: str
    size: int
    sha256: str
    lora_name: str | None = None
    style_id: str | None = None
    trigger: str | None = None
    scale: float | None = None


def load_lock(lock_path: Path = DEFAULT_LOCK_PATH) -> dict[str, Any]:
    data = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    if data.get("schema") != 1 or not isinstance(data.get("models"), dict):
        raise ValueError(f"Unsupported model lock schema in {lock_path}")
    return data


def iter_locked_artifacts(
    lock: dict[str, Any],
    models: Iterable[str] | None = None,
) -> list[LockedArtifact]:
    selected = set(models) if models else None
    items: list[LockedArtifact] = []
    for model_id, entry in lock["models"].items():
        if selected is not None and model_id not in selected:
            continue
        for file_spec in entry.get("files", []):
            items.append(
                LockedArtifact(
                    model_id=model_id,
                    kind="base",
                    role=str(file_spec["role"]),
                    repo=str(file_spec["repo"]),
                    revision=str(file_spec["revision"]),
                    path=str(file_spec["path"]),
                    target=str(file_spec["target"]),
                    size=int(file_spec["size"]),
                    sha256=str(file_spec["sha256"]),
                )
            )
        for lora_name, lora_spec in (entry.get("loras") or {}).items():
            items.append(
                LockedArtifact(
                    model_id=model_id,
                    kind="lora",
                    role="lora",
                    repo=str(lora_spec["repo"]),
                    revision=str(lora_spec["revision"]),
                    path=str(lora_spec["path"]),
                    target=str(lora_spec["target"]),
                    size=int(lora_spec["size"]),
                    sha256=str(lora_spec["sha256"]),
                    lora_name=str(lora_name),
                    style_id=str(lora_spec.get("style_id") or lora_name),
                    trigger=str(lora_spec.get("trigger") or ""),
                    scale=float(lora_spec.get("scale", 1.0)),
                )
            )
    if selected is not None:
        unknown = sorted(selected - set(lock["models"]))
        if unknown:
            raise ValueError(f"Unknown model IDs in lock: {', '.join(unknown)}")
    return items


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_file(path: Path, expected_size: int, expected_sha256: str) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        return False, f"size_mismatch:{actual_size}!={expected_size}"
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha256:
        return False, f"sha256_mismatch:{actual_sha}!={expected_sha256}"
    return True, "ok"


def verify_model_root(
    root: Path,
    lock: dict[str, Any] | None = None,
    *,
    models: Iterable[str] | None = None,
) -> dict[str, Any]:
    lock_data = lock or load_lock()
    artifacts = iter_locked_artifacts(lock_data, models=models)
    verified: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for item in artifacts:
        candidate = root / item.target
        ok, status = verify_file(candidate, item.size, item.sha256)
        record = {
            "model_id": item.model_id,
            "kind": item.kind,
            "target": item.target,
            "size": item.size,
            "sha256": item.sha256,
            "status": status,
        }
        if item.lora_name:
            record["lora_name"] = item.lora_name
        if ok:
            verified.append(record)
        else:
            failures.append(record)
    return {
        "root": str(root),
        "ok": len(failures) == 0,
        "verified_count": len(verified),
        "failure_count": len(failures),
        "verified": verified,
        "failures": failures,
    }


def stage_models(
    cache_dir: Path,
    lock: dict[str, Any] | None = None,
    *,
    models: Iterable[str] | None = None,
    rate_limit: str = "40M",
    reserve_gib: int = 80,
) -> dict[str, Any]:
    """Download and SHA-256 verify pinned model artifacts into `cache_dir`."""
    lock_data = lock or load_lock()
    artifacts = iter_locked_artifacts(lock_data, models=models)
    cache_dir.mkdir(parents=True, exist_ok=True)
    partial_dir = cache_dir / ".partial"
    partial_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for item in artifacts:
        final_path = cache_dir / item.target
        final_path.parent.mkdir(parents=True, exist_ok=True)
        ok, _ = verify_file(final_path, item.size, item.sha256)
        if ok:
            results.append({"target": item.target, "status": "already_verified"})
            continue

        part_path = partial_dir / item.target
        part_path.parent.mkdir(parents=True, exist_ok=True)
        part_ok, _ = verify_file(part_path, item.size, item.sha256)
        if not part_ok:
            present = part_path.stat().st_size if part_path.exists() else 0
            if present >= item.size:
                raise RuntimeError(f"Oversized or corrupt partial file: {part_path}")
            free_bytes = shutil.disk_usage(cache_dir).free
            needed = (item.size - present) + reserve_gib * (1024**3)
            if free_bytes < needed:
                raise RuntimeError(
                    f"Insufficient disk headroom for {item.target}: "
                    f"free={free_bytes} needed={needed}"
                )
            url = f"https://huggingface.co/{item.repo}/resolve/{item.revision}/{item.path}"
            cmd = [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "3",
                "--limit-rate",
                rate_limit,
                "--continue-at",
                "-",
                "--output",
                str(part_path),
                url,
            ]
            subprocess.run(cmd, check=True)
            part_ok, reason = verify_file(part_path, item.size, item.sha256)
            if not part_ok:
                raise RuntimeError(f"Downloaded file failed verification ({reason}): {item.target}")

        os.replace(part_path, final_path)
        results.append({"target": item.target, "status": "downloaded_and_verified"})
    return {"cache": str(cache_dir), "artifacts": results}


def _find_verified_source(
    sources: list[Path],
    item: LockedArtifact,
    *,
    verify_hash: bool = True,
) -> Path | None:
    rel_candidates = [item.target, item.path, Path(item.target).name]
    for src_root in sources:
        for rel in rel_candidates:
            candidate = src_root / rel
            if not candidate.is_file():
                continue
            if candidate.stat().st_size != item.size:
                continue
            if verify_hash and sha256_file(candidate) != item.sha256:
                continue
            return candidate
    return None


def assemble_comfy_root(
    sources: list[Path],
    dest: Path,
    lock: dict[str, Any] | None = None,
    *,
    models: Iterable[str] | None = None,
    mode: str = "hardlink",
    verify_hash: bool = True,
) -> dict[str, Any]:
    """Assemble a unified ComfyUI model root from verified source directories."""
    if mode not in {"hardlink", "symlink", "copy"}:
        raise ValueError(f"Unsupported assembly mode: {mode}")
    lock_data = lock or load_lock()
    artifacts = iter_locked_artifacts(lock_data, models=models)
    dest.mkdir(parents=True, exist_ok=True)
    for subdir in ("diffusion_models", "text_encoders", "vae", "loras"):
        (dest / subdir).mkdir(parents=True, exist_ok=True)

    manifest_files: list[dict[str, Any]] = []
    missing: list[str] = []
    for item in artifacts:
        target_path = dest / item.target
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.is_file() and target_path.stat().st_size == item.size:
            if not verify_hash or sha256_file(target_path) == item.sha256:
                manifest_files.append(
                    {
                        "model_id": item.model_id,
                        "target": item.target,
                        "size": item.size,
                        "sha256": item.sha256,
                        "link_mode": "existing",
                    }
                )
                continue

        src = _find_verified_source(sources, item, verify_hash=verify_hash)
        if src is None:
            missing.append(item.target)
            continue

        if target_path.exists() or target_path.is_symlink():
            target_path.unlink()

        used_mode = mode
        if mode == "hardlink":
            try:
                os.link(src, target_path)
            except OSError:
                os.symlink(src.resolve(), target_path)
                used_mode = "symlink_fallback"
        elif mode == "symlink":
            os.symlink(src.resolve(), target_path)
        else:
            shutil.copy2(src, target_path)

        manifest_files.append(
            {
                "model_id": item.model_id,
                "target": item.target,
                "size": item.size,
                "sha256": item.sha256,
                "source": str(src),
                "link_mode": used_mode,
            }
        )

    if missing:
        raise FileNotFoundError(
            f"Missing verified source artifacts for ComfyUI root: {', '.join(missing)}"
        )

    manifest = {
        "schema": 1,
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "root": str(dest),
        "artifacts": manifest_files,
    }
    manifest_path = dest / "verified-manifest.json"
    part = manifest_path.with_suffix(".json.part")
    part.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    part.replace(manifest_path)
    return manifest
