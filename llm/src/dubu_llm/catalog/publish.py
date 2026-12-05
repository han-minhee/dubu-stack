#!/usr/bin/env python3
"""Validate model tiers and publish weights to dedicated Hugging Face repositories."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

from dubu_llm.catalog.gguf import (GIB, MODEL_ID, REVISION, SHARD, inspect_model, require, resident_model_bytes, validate,
                     verify_tier_roster)  # noqa: E402
from dubu_llm.catalog.checkpoint import stat_identity, verify_file
from dubu_llm.common import ASSETS


TIER_GIB = {1: 110, 2: 220, 4: 440}
MODEL_DOCUMENTS = ("LICENSE", "README.md", "NOTICE")
MAX_DOCUMENT_BYTES = 1024 * 1024
HUB_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
MODEL_MARKER = "dubu-model.json"
RETIRED_REPO = "han-minhee/uma-models"


def require_owned_weight_repo(repo, catalog_repo):
    owner = catalog_repo.partition("/")[0].casefold()
    require(repo.partition("/")[0].casefold() == owner
            and repo.casefold() not in {catalog_repo.casefold(), "han-minhee/dubu-catalog", RETIRED_REPO},
            f"{repo}: weights must use a dedicated repository owned by {owner}")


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
    result = {**manifest, "status": "candidate", "default_generation": default, "models": list(models.values())}
    if "minimum_nodes" in result:
        result["minimum_nodes"] = {name: tier for name, tier in result["minimum_nodes"].items() if name not in models}
    return validate(result, manifest["nodes"], allow_candidate=True)


def verify_snapshots(snapshots):
    for file, identity in snapshots.items():
        require(stat_identity(file.stat()) == identity, f"{file.name}: file changed during catalog validation")


def load_model_docs(arguments):
    documents = {}
    for argument in arguments:
        model, separator, directory = argument.partition("=")
        require(separator and MODEL_ID.fullmatch(model) and directory, "use --model-docs MODEL=DIRECTORY")
        require(model not in documents, f"duplicate model documents for {model}")
        root = Path(directory).resolve(strict=True)
        require(root.is_dir(), f"{model}: model documents need a directory")
        files = {}
        for name in MODEL_DOCUMENTS:
            path = root / name
            if name == "NOTICE" and not path.exists() and not path.is_symlink():
                continue
            require(path.is_file() and not path.is_symlink(), f"{model}: missing regular {name} file")
            with path.open("rb") as stream:
                raw = stream.read(MAX_DOCUMENT_BYTES + 1)
            require(len(raw) <= MAX_DOCUMENT_BYTES and raw.strip(), f"{model}: invalid {name} size")
            require("\x00" not in raw.decode("utf-8"), f"{model}: {name} must be UTF-8 text")
            files[name] = raw
        documents[model] = files
    return documents


def model_destinations(arguments, catalog_repo, local_models, documents):
    destinations = {}
    reserved = set()
    for argument in arguments:
        model, separator, repo = argument.partition("=")
        require(separator and MODEL_ID.fullmatch(model) and HUB_REPO.fullmatch(repo) and repo.endswith("-dubu")
                and "--" not in repo and ".." not in repo,
                "use --model-repo MODEL=OWNER/Model-Name-dubu")
        require_owned_weight_repo(repo, catalog_repo)
        require(model not in destinations and repo.casefold() not in reserved,
                "each model needs a distinct repository separate from the catalog")
        destinations[model] = repo
        reserved.add(repo.casefold())
    require(destinations.keys() == local_models,
            "supply --model-repo for each model with local weights")
    require(local_models <= documents.keys(), "supply --model-docs for each uploaded model")
    return destinations


def matches_weight(entry, file, sha):
    return entry is not None and entry.size == file.stat().st_size and entry.lfs and entry.lfs.sha256 == sha


def release_filename(repo, model, nodes, filename):
    title = repo.split("/", 1)[1]
    shard = SHARD.fullmatch(filename)
    stem = shard[1] if shard else filename.removesuffix(".gguf")
    prefixes = sorted({title, title.removesuffix("-dubu"), model}, key=len, reverse=True)
    for prefix in prefixes:
        lower = stem.casefold()
        if lower == prefix.casefold() or lower.startswith(prefix.casefold() + "-"):
            stem = stem[len(prefix):].lstrip("-")
            break
    tier = f"{nodes}node"
    if stem.casefold() == tier or stem.casefold().startswith(tier + "-"):
        stem = stem[len(tier):].lstrip("-")
    detail = f"-{stem}" if stem else ""
    index = f"-{shard[2]}-of-{shard[3]}" if shard else ""
    return f"{title}-{tier}{detail}{index}.gguf"


def commit_files(api, repo, before, documents, weights, snapshots, token, *, kind, target=None):
    from huggingface_hub import CommitOperationAdd, hf_hub_download

    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=raw)
                  for name, raw in documents.items()]
    operations.extend(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(file))
                      for name, (file, _) in weights.items())
    verify_snapshots(snapshots)
    result = api.create_commit(repo, operations=operations, parent_commit=before.sha,
                               commit_message=f"Publish verified UMA {kind}", repo_type="model", **(target or {}))
    try:
        require(REVISION.fullmatch(result.oid), f"{kind} commit is missing an immutable revision")
        info = api.model_info(repo, revision=result.oid, files_metadata=True)
        require(info.private and info.sha == result.oid, f"{kind} privacy or revision readback failed")
        for name, raw in documents.items():
            path = hf_hub_download(repo, name, revision=result.oid, token=token)
            label = "manifest" if kind == "catalog" else "model document"
            require(Path(path).read_bytes() == raw, f"{label} readback mismatch for {name}")
        entries = {entry.rfilename: entry for entry in info.siblings}
        for name, (file, sha) in weights.items():
            require(matches_weight(entries.get(name), file, sha), f"weight hash readback mismatch for {name}")
        verify_snapshots(snapshots)
    except Exception as exc:
        raise ValueError(f"Hub created {kind} commit {result.oid} in {repo} before readback failed: {exc}") from exc
    return result.oid


def model_parent(api, model, repo, token):
    from huggingface_hub import hf_hub_download

    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    before = api.model_info(repo, files_metadata=True)
    require(before.private and REVISION.fullmatch(before.sha), f"{repo}: expected a pinned private model repository")
    entries = {entry.rfilename: entry for entry in before.siblings}
    marker = (json.dumps({"schema": 1, "model": model}, indent=2) + "\n").encode()
    if MODEL_MARKER in entries:
        file = hf_hub_download(repo, MODEL_MARKER, revision=before.sha, token=token)
        require(Path(file).read_bytes() == marker, f"{repo}: repository belongs to a different model")
    else:
        require(entries.keys() <= {".gitattributes"},
                f"{repo}: use an empty model repository or reference its existing weights by commit")
    return before, entries, marker


def publish_model(api, repo, parent, documents, weights, snapshots, token):
    from huggingface_hub import hf_hub_download

    before, entries, marker = parent
    checksums = {}
    for name, entry in entries.items():
        if re.fullmatch(r"[A-Za-z0-9_.-]+\.gguf", name) and name not in weights:
            sha = getattr(entry.lfs, "sha256", "")
            require(isinstance(sha, str) and re.fullmatch(r"[a-f0-9]{64}", sha),
                    f"{repo}: existing GGUF needs a SHA-256 lock: {name}")
            checksums[name] = sha
    checksums.update({name: sha for name, (_, sha) in weights.items()})
    checksum_text = "".join(f"{sha}  {name}\n" for name, sha in sorted(checksums.items()))
    documents = {**documents, MODEL_MARKER: marker, "SHA256SUMS": checksum_text.encode()}
    if all(matches_weight(entries.get(name), file, sha) for name, (file, sha) in weights.items()) and all(
            name in entries and Path(hf_hub_download(repo, name, revision=before.sha, token=token)).read_bytes() == raw
            for name, raw in documents.items()):
        verify_snapshots(snapshots)
        return before.sha
    return commit_files(api, repo, before, documents, weights, snapshots, token, kind="model")


def verify_catalog_parent(repo, before, manifests, token):
    """A tier update must preserve the published model roster at its exact parent."""
    from huggingface_hub import hf_hub_download

    existing = {entry.rfilename for entry in before.siblings}
    for name, proposed in manifests.items():
        if name not in existing:
            continue
        path = hf_hub_download(repo, name, revision=before.sha, token=token)
        verify_tier_roster(Path(path), proposed, name)


def manifest_bytes(manifests):
    return {name: (json.dumps(manifest, indent=2) + "\n").encode() for name, manifest in manifests.items()}


def write_output(root, files):
    for relative, raw in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


def stage_offline_cache(root, blobs):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    for digest, (source, item, snapshot) in blobs.items():
        source = source.resolve(strict=True)
        # Creating a hard link updates ctime. The other fields identify the verified contents.
        expected = snapshot[:4]
        require(stat_identity(source.stat())[:4] == expected,
                f"{source.name}: file changed before cache staging")
        target = root / digest
        try:
            os.link(source, target)
        except FileExistsError:
            require(not target.is_symlink() and target.is_file(), f"invalid offline cache entry: {digest}")
            if stat_identity(target.stat())[:4] != expected:
                verify_file(target, item, None)
        else:
            require(stat_identity(target.stat())[:4] == expected,
                    f"{source.name}: file changed during cache staging")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    configs = Path("configs")
    parser.add_argument("--configs", type=Path, default=configs if configs.is_dir() else ASSETS / "configs")
    parser.add_argument("--models", type=Path, required=True,
                        help="directory with verified filenames under a subdirectory per model ID")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tier", type=int, choices=TIER_GIB, action="append",
                        help="validate a local subset of tiers (repeatable)")
    parser.add_argument("--offline-cache", type=Path, help="stage verified blobs in an appliance cache")
    parser.add_argument("--variant", action="append", default=[], metavar="MODEL=MANIFEST",
                        help="add or replace a tier profile using a pipeline manifest beside its weights")
    parser.add_argument("--model-docs", action="append", default=[], metavar="MODEL=DIRECTORY",
                        help="supply the model card, LICENSE, and optional NOTICE for a local model")
    parser.add_argument("--model-repo", action="append", default=[], metavar="MODEL=OWNER/NAME-dubu",
                        help="publish a local model's GGUF variants in its own private repository")
    parser.add_argument("--repo", help="private Hugging Face catalog repository for the tier manifests")
    parser.add_argument("--revision", help="existing branch to publish to, defaulting to the Hub default branch")
    parser.add_argument("--expected-parent", metavar="SHA", help="require this exact parent before uploading")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--redistribution-approved", action="store_true",
                        help="explicitly confirm permission for any locally uploaded weights")
    options = parser.parse_args()
    require(not options.repo or (options.tier is None and options.offline_cache is None),
            "publication requires all tiers and cannot stage an offline cache")

    require(options.repo or (options.revision is None and options.expected_parent is None and not options.model_repo),
            "--revision, --expected-parent, and --model-repo require --repo")
    require(options.expected_parent is None or REVISION.fullmatch(options.expected_parent),
            "--expected-parent requires a full commit SHA")
    require(not options.repo or options.repo.casefold() != RETIRED_REPO,
            "uma-models is retired; use a manifest-only catalog such as han-minhee/dubu-catalog")
    tiers = sorted(options.tier or TIER_GIB)
    require(len(tiers) == len(set(tiers)) and (not options.repo or tiers == sorted(TIER_GIB)),
            "repeated tier or incomplete publication tiers")
    variants = load_variants(options.variant)
    require(all(not profiles or nodes in tiers for nodes, profiles in variants.items()),
            "supplied a variant for a tier outside the selected catalog")
    documents = load_model_docs(options.model_docs)
    manifests = {}
    local_models = set()
    references = []
    verified = {}
    snapshots = {}
    blobs = {}
    for nodes in tiers:
        budget = TIER_GIB[nodes]
        relative = f"configs/{nodes}-node.json"
        manifest = validate(json.loads((options.configs / f"{nodes}-node.json").read_text()), nodes, allow_candidate=True)
        tier_variants = dict(variants[nodes])
        if nodes == 2:
            for alias, (profile, directory) in variants[1].items():
                if profile.get("placement") == "head":
                    tier_variants.setdefault(alias, (profile, directory))
        manifest = assemble(manifest, tier_variants)
        default_embedding_bytes = 0
        generation_sizes = []
        for model in manifest["models"]:
            variant = tier_variants.get(model["id"])
            root = variant[1] if variant else options.models / model["id"]
            for item in model["files"]:
                if options.repo and "repo" in item:
                    require_owned_weight_repo(item["repo"], options.repo)
                filename = root / PurePosixPath(item["path"]).name
                identity = stat_identity(filename.stat())
                record = verify_file(filename, item, verified.get(tuple(identity)))
                verified[tuple(record["stat"])] = record
                previous = snapshots.setdefault(filename, record["stat"])
                require(previous == record["stat"], f"{filename.name}: file changed during catalog validation")
                if options.offline_cache is not None:
                    blobs.setdefault(item["sha256"], (filename, item, record["stat"]))
                if "repo" not in item:
                    local_models.add(model["id"])
                    references.append((model["id"], nodes, model.get("placement"), item, filename))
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
        manifests[relative] = manifest

    minimum = {}
    for nodes in tiers:
        for model in manifests[f"configs/{nodes}-node.json"]["models"]:
            if model["kind"] == "generation":
                minimum.setdefault(model["id"], nodes)
    for nodes in tiers:
        manifest = manifests[f"configs/{nodes}-node.json"]
        present = {model["id"] for model in manifest["models"]}
        required = {**manifest.get("minimum_nodes", {}), **{name: tier for name, tier in minimum.items() if tier > nodes}}
        if required:
            manifest["minimum_nodes"] = {name: tier for name, tier in required.items() if name not in present}
        validate(manifest, nodes, allow_candidate=True)

    for model in documents:
        require(model in local_models, f"{model}: model documents require a local weight in the tiers")
    verify_snapshots(snapshots)
    if not options.repo:
        if options.offline_cache is not None:
            stage_offline_cache(options.offline_cache, blobs)
        local_documents = {f"notices/{model}/{name}": raw for model, files in documents.items()
                           for name, raw in files.items()}
        write_output(options.output, manifest_bytes(manifests) | local_documents)
        return
    require(options.token_file is not None, "private catalog publishing requires --token-file")
    require(not local_models or options.redistribution_approved,
            "confirm redistribution terms before uploading weights")
    destinations = model_destinations(options.model_repo, options.repo, local_models, documents)
    weights = {model: {} for model in destinations}
    shared_names = {}
    for model, nodes, placement, item, file in references:
        name = release_filename(destinations[model], model, nodes, file.name)
        if nodes in (1, 2) and placement == "head":
            name = shared_names.setdefault((model, item["sha256"], file.name), name)
        pinned = weights[model].setdefault(name.casefold(), (name, file, item["sha256"]))
        require(pinned[0] == name and pinned[2] == item["sha256"],
                f"{model}: colliding GGUF filenames in the release: {name}")
        item.update(path=name, repo=destinations[model], revision="0" * 40)
    for manifest in manifests.values():
        validate(manifest, manifest["nodes"], allow_candidate=True)
    from huggingface_hub import HfApi

    token = options.token_file.read_text().strip()
    require(token, "Hugging Face token file is empty")
    api = HfApi(token=token)
    target = {"revision": options.revision} if options.revision is not None else {}
    if not target and options.expected_parent is None:
        api.create_repo(options.repo, repo_type="model", private=True, exist_ok=True)
    before = api.model_info(options.repo, files_metadata=True, **target)
    require(before.private and REVISION.fullmatch(before.sha), "expected a pinned private Hugging Face catalog")
    require(options.expected_parent is None or before.sha == options.expected_parent,
            f"catalog parent changed to {before.sha}")
    verify_catalog_parent(options.repo, before, manifests, token)
    parents = {model: model_parent(api, model, repo, token) for model, repo in destinations.items()}
    revisions = {model: publish_model(api, repo, parents[model], documents[model],
                                     {name: (file, sha) for name, file, sha in weights[model].values()}, snapshots, token)
                 for model, repo in destinations.items()}
    for model, _, _, item, _ in references:
        item["revision"] = revisions[model]
    output = manifest_bytes(manifests)
    revision = commit_files(api, options.repo, before, output, {}, snapshots, token, kind="catalog", target=target)
    write_output(options.output, output)
    print(revision)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        sys.exit(f"dubu_publish: {exc}")
