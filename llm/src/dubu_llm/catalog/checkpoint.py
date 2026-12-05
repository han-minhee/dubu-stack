#!/usr/bin/env python3
"""Stage and verify publisher checkpoints at their locked revisions."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote


LOCK = Path(__file__).resolve().parents[1] / "_assets/catalog/checkpoint-lock.json"
RECEIPT = ".dubu-source-receipt.json"
GIB = 1024 ** 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_receipt(path, receipt):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def stat_identity(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def verify_file(path, item, previous):
    before = path.stat()
    require(path.is_file() and before.st_size == item["bytes"], f"wrong size: {item['path']}")
    identity = stat_identity(before)
    record = {"sha256": item["sha256"], "stat": identity}
    if previous != record:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        require(digest == item["sha256"] and stat_identity(path.stat()) == identity,
                f"SHA-256 mismatch or file changed during verification: {item['path']}")
    return record


def checkpoint_files(model):
    require(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model["repo"]) and
            re.fullmatch(r"[a-f0-9]{40}", model["revision"]), "invalid checkpoint repository or revision")
    names = set()
    for item in model["files"]:
        name = item["path"]
        path = PurePosixPath(name)
        require(not path.is_absolute() and ".." not in path.parts and str(path) == name and name not in names and
                re.fullmatch(r"[A-Za-z0-9._/-]+", name) and type(item["bytes"]) is int and item["bytes"] > 0 and
                re.fullmatch(r"[a-f0-9]{64}", item["sha256"]), f"invalid file lock: {name}")
        names.add(name)
    require("config.json" in names and "model.safetensors.index.json" in names and
            any(name.endswith(".safetensors") for name in names), "incomplete publisher checkpoint lock")
    return model["files"]


def publish_verified(staged, target, item):
    verified = verify_file(staged, item, None)
    try:
        os.link(staged, target)
    except FileExistsError:
        verified = verify_file(target, item, None)
    error = f"published file changed: {item['path']}"
    require(stat_identity(target.stat())[:-1] == verified["stat"][:-1], error)
    staged.unlink()
    # Linking and dropping the staging name can update ctime.
    identity = stat_identity(target.stat())
    require(identity[:-1] == verified["stat"][:-1], error)
    return {"sha256": verified["sha256"], "stat": identity}


def copy_verified(partial, target, item):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".part",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            with partial.open("rb") as source:
                shutil.copyfileobj(source, stream, length=8 * 1024 * 1024)
            stream.flush()
            os.fsync(stream.fileno())
        verified = publish_verified(temporary, target, item)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    partial.unlink()
    return verified


def download_aria2(model, item, root, rate_limit, scratch=None):
    local_partial = root / ".dubu-downloads" / item["path"]
    partial = local_partial
    if scratch is not None and not (local_partial.exists() or local_partial.with_suffix(
            local_partial.suffix + ".aria2").exists()):
        namespace = f"{root.resolve()}\n{model['repo']}\n{model['revision']}"
        partial = scratch / hashlib.sha256(namespace.encode()).hexdigest() / item["path"]
    partial.parent.mkdir(parents=True, exist_ok=True)
    complete = (partial.is_file() and partial.stat().st_size == item["bytes"]
                and not partial.with_suffix(partial.suffix + ".aria2").exists())
    if not complete:
        if partial != local_partial and partial.parent.stat().st_dev != root.stat().st_dev:
            require(shutil.disk_usage(partial.parent).free >= item["bytes"] + 20 * GIB,
                    f"scratch staging requires room for {item['path']} plus 20 GiB")
        url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{quote(item['path'])}"
        command = ["aria2c", "--continue=true", "--file-allocation=none", "--auto-file-renaming=false",
                   "--allow-overwrite=false", "--max-tries=4", "--retry-wait=3", "--timeout=60",
                   "--max-connection-per-server=4", "--split=4", "--min-split-size=64M",
                   "--summary-interval=0", "--console-log-level=warn",
                   f"--dir={partial.parent}", f"--out={partial.name}", f"--max-download-limit={rate_limit}", url]
        # Keep worker progress out of stdout so the caller can redirect the final receipt there.
        subprocess.run(command, check=True, stdout=sys.stderr)
    target = root / item["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if partial.parent.stat().st_dev == target.parent.stat().st_dev:
        return publish_verified(partial, target, item)
    return copy_verified(partial, target, item)


def publisher_source(key, lock):
    require(lock.get("schema") == 1 and re.fullmatch(r"[a-f0-9]{40}", lock.get("converter_revision", "")),
            "unknown checkpoint lock schema or converter revision")
    model = lock["models"][key]
    revision = model.get("converter_revision", lock["converter_revision"])
    require(isinstance(revision, str) and re.fullmatch(r"[a-f0-9]{40}", revision),
            "invalid checkpoint converter revision")
    files = checkpoint_files(model)
    return {"model": key, "repo": model["repo"], "revision": model["revision"], "license": model["license"],
            "converter_revision": revision}, files


def run(action, key, lock, root, use_aria2=False, rate_limit="0", scratch=None):
    source, files = publisher_source(key, lock)
    model = lock["models"][key]
    receipt_path = root / RECEIPT
    checkpoint = {"source": source, "files": {}}
    if action == "stage" and receipt_path.exists():
        cached = json.loads(receipt_path.read_text(encoding="utf-8"))
        require(cached.get("source") == source, "workspace already belongs to another checkpoint revision")
        checkpoint["files"] = cached.get("files", {})
    if action == "stage":
        if not use_aria2:
            from huggingface_hub import hf_hub_download

        root.mkdir(parents=True, exist_ok=True)
    for item in files:
        name = item["path"]
        path = root / name
        verified = None
        if action == "stage" and not path.exists():
            require(shutil.disk_usage(root).free >= item["bytes"] + 20 * GIB,
                    f"source staging requires room for {name} plus 20 GiB")
            if use_aria2:
                verified = download_aria2(model, item, root, rate_limit, scratch)
            else:
                hf_hub_download(model["repo"], name, revision=model["revision"], local_dir=root)
        checkpoint["files"][name] = verified or verify_file(path, item, checkpoint["files"].get(name))
        if action == "stage":
            save_receipt(receipt_path, checkpoint)
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    referenced = set(index["weight_map"].values())
    locked = {item["path"] for item in files if item["path"].endswith(".safetensors")}
    actual = {path.name for path in root.glob("*.safetensors")}
    require(referenced and referenced <= locked and actual == locked, "checkpoint contains unlocked tensor files")
    return {**source, "files": files, "bytes": sum(item["bytes"] for item in files)}


def main():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "verify"),
                        help="resume an immutable download or rehash all checkpoint files")
    parser.add_argument("model", choices=lock["models"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--aria2", action="store_true", help="stage public sources with resumable aria2c transfers")
    parser.add_argument("--rate-limit", default="0", metavar="SPEED", help="aria2c download cap, e.g. 20M")
    parser.add_argument("--scratch", type=Path, help="stage one partial at a time on a separate fast volume")
    args = parser.parse_args()
    if (args.aria2 and args.action != "stage") or (args.rate_limit != "0" and not args.aria2):
        parser.error("--aria2 applies to stage and --rate-limit requires --aria2")
    if args.scratch is not None and not args.aria2:
        parser.error("--scratch requires --aria2")
    if not re.fullmatch(r"(?:0|[1-9][0-9]{0,8}[KM]?)", args.rate_limit):
        parser.error("--rate-limit must be 0 or an integer with optional K or M suffix")
    try:
        scratch = args.scratch.resolve() if args.scratch is not None else None
        result = run(args.action, args.model, lock, args.directory.resolve(), args.aria2, args.rate_limit, scratch)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"checkpoint: {exc}")


if __name__ == "__main__":
    main()
