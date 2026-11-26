#!/usr/bin/env python3
"""Validate a materialized catalog and optionally publish it in one HF commit."""
import argparse
import json
from pathlib import Path, PurePosixPath
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "appliance"))
from catalog import GIB, inspect_model, require, resident_model_bytes, validate  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--models", type=Path, required=True,
                        help="directory with verified filenames under a subdirectory per model ID")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", help="optional private Hugging Face model catalog")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--redistribution-approved", action="store_true",
                        help="explicitly confirm permission for any locally uploaded weights")
    options = parser.parse_args()

    output = {}
    weights = {}
    for nodes, budget in ((1, 110), (2, 220), (4, 440)):
        relative = f"configs/{nodes}-node.json"
        manifest = validate(json.loads((options.configs / f"{nodes}-node.json").read_text()), nodes, allow_candidate=True)
        default_embedding_bytes = 0
        generation_sizes = []
        for model in manifest["models"]:
            root = options.models / model["id"]
            calculated = inspect_model(model, root)
            require(model.get("kv_bytes") in (None, calculated), f"{model['id']}: locked KV size mismatch")
            model["kv_bytes"] = calculated
            allocated = calculated + resident_model_bytes(model)
            if model["kind"] == "generation":
                generation_sizes.append((model, allocated))
            elif not model.get("optional"):
                default_embedding_bytes += allocated
            for item in model["files"]:
                if "repo" in item:
                    continue
                filename = root / PurePosixPath(item["path"]).name
                old = weights.setdefault(item["path"], (filename, item["sha256"]))
                require(old[1] == item["sha256"], f"catalog path collision for {item['path']}")
        head_budget = budget // nodes
        head_reserve = manifest["reserve_gib"][0] * GIB
        require(default_embedding_bytes + head_reserve <= head_budget * GIB,
                f"default embeddings and head reserve exceed {head_budget} GiB")
        for model, allocated in generation_sizes:
            head_local = model.get("placement") == "head"
            limit = head_budget if head_local else budget
            reserve = head_reserve if head_local else sum(manifest["reserve_gib"]) * GIB
            require(allocated + default_embedding_bytes + reserve <= limit * GIB,
                    f"{model['id']}: model and node reserves exceed {limit} GiB")
        output[relative] = (json.dumps(manifest, indent=2) + "\n").encode()

    for relative, raw in output.items():
        target = options.output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    if not options.repo:
        return
    require(options.token_file is not None, "private catalog publishing requires --token-file")
    require(not weights or options.redistribution_approved,
            "confirm redistribution terms before uploading weights")
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    token = options.token_file.read_text().strip()
    api = HfApi(token=token)
    api.create_repo(options.repo, repo_type="model", private=True, exist_ok=True)
    before = api.model_info(options.repo)
    require(before.private, "Hugging Face catalog must be private")
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=raw)
                  for name, raw in output.items()]
    operations.extend(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(local))
                      for name, (local, _) in weights.items())
    result = api.create_commit(options.repo, operations=operations, parent_commit=before.sha,
                               commit_message="Publish verified Halo model tiers", repo_type="model")
    info = api.model_info(options.repo, revision=result.oid, files_metadata=True)
    require(info.private and info.sha == result.oid, "catalog privacy or revision readback failed")
    for name, raw in output.items():
        path = hf_hub_download(options.repo, name, revision=result.oid, token=token)
        require(Path(path).read_bytes() == raw, f"manifest readback mismatch for {name}")
    entries = {entry.rfilename: entry for entry in info.siblings}
    for name, (local, sha) in weights.items():
        entry = entries.get(name)
        require(entry and entry.size == local.stat().st_size and entry.lfs and entry.lfs.sha256 == sha,
                f"weight hash readback mismatch for {name}")
    print(result.oid)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        sys.exit(f"halo_publish: {exc}")
