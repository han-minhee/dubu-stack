#!/usr/bin/env python3
"""Validate a materialized catalog and optionally publish it in one HF commit."""
import argparse
import json
from pathlib import Path, PurePosixPath
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "appliance"), str(ROOT / "catalog")]
from catalog import GIB, MODEL_ID, inspect_model, require, resident_model_bytes, validate  # noqa: E402
from checkpoint import stat_identity, verify_file  # noqa: E402


TIER_GIB = {1: 110, 2: 220, 4: 440}


def load_variants(arguments):
    tiers = {size: {} for size in TIER_GIB}
    for argument in arguments:
        alias, separator, filename = argument.partition("=")
        require(separator and MODEL_ID.fullmatch(alias) and filename, "use --variant MODEL=MANIFEST")
        path = Path(filename).resolve(strict=True)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        nodes = manifest.get("nodes") if isinstance(manifest, dict) else None
        require(type(nodes) is int and nodes in TIER_GIB, "variant must use a 1-, 2-, or 4-node tier")
        validate(manifest, nodes, allow_candidate=True)
        generation = [model for model in manifest["models"] if model["kind"] == "generation"]
        require(len(generation) == 1 and generation[0]["id"] == f"{alias}-{nodes}node",
                f"variant must contain the single generated profile {alias}-{nodes}node")
        require(alias not in tiers[nodes], f"duplicate variant for {alias} in the {nodes}-node tier")
        tiers[nodes][alias] = ({**generation[0], "id": alias}, path.parent)
    return tiers


def assemble(manifest, variants):
    if not variants:
        return manifest
    models = {model["id"]: model for model in manifest["models"]}
    generations = [model["id"] for model in models.values() if model["kind"] == "generation"]
    default = manifest.get("default_generation", generations[0])
    for alias, (profile, _) in sorted(variants.items()):
        require(alias not in models or models[alias]["kind"] == "generation",
                f"variant {alias} would replace an embedding profile")
        models[alias] = profile
    return validate({**manifest, "status": "candidate", "default_generation": default,
                     "models": list(models.values())}, manifest["nodes"], allow_candidate=True)


def verify_snapshots(snapshots):
    for file, identity in snapshots.items():
        require(stat_identity(file.stat()) == identity, f"{file.name}: file changed during catalog validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--models", type=Path, required=True,
                        help="directory with verified filenames under a subdirectory per model ID")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", action="append", default=[], metavar="MODEL=MANIFEST",
                        help="add or replace a tier profile using a pipeline manifest beside its weights")
    parser.add_argument("--repo", help="optional private Hugging Face model catalog")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--redistribution-approved", action="store_true",
                        help="explicitly confirm permission for any locally uploaded weights")
    options = parser.parse_args()

    variants = load_variants(options.variant)
    output = {}
    weights = {}
    verified = {}
    snapshots = {}
    for nodes, budget in TIER_GIB.items():
        relative = f"configs/{nodes}-node.json"
        manifest = validate(json.loads((options.configs / f"{nodes}-node.json").read_text()), nodes, allow_candidate=True)
        manifest = assemble(manifest, variants[nodes])
        default_embedding_bytes = 0
        generation_sizes = []
        for model in manifest["models"]:
            variant = variants[nodes].get(model["id"])
            root = variant[1] if variant else options.models / model["id"]
            for item in model["files"]:
                filename = root / PurePosixPath(item["path"]).name
                identity = stat_identity(filename.stat())
                record = verify_file(filename, item, verified.get(tuple(identity)))
                verified[tuple(record["stat"])] = record
                previous = snapshots.setdefault(filename, record["stat"])
                require(previous == record["stat"], f"{filename.name}: file changed during catalog validation")
                if "repo" not in item:
                    pinned = weights.setdefault(item["path"], (filename, item["sha256"]))
                    require(pinned[1] == item["sha256"], f"catalog path collision for {item['path']}")
            calculated = inspect_model(model, root, verify_hash=False)
            require(model.get("kv_bytes") in (None, calculated), f"{model['id']}: locked KV size mismatch")
            model["kv_bytes"] = calculated
            allocated = calculated + resident_model_bytes(model)
            if model["kind"] == "generation":
                generation_sizes.append((model, allocated))
            elif not model.get("optional"):
                default_embedding_bytes += allocated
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

    verify_snapshots(snapshots)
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
    verify_snapshots(snapshots)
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
