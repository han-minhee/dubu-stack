"""Stage immutable model payloads and catalogs on Hugging Face."""

from copy import deepcopy
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile

from . import model
from .common import ASSETS, IN_WHEEL, identity, object_digest, read_json, require, save_json, run_script
from .images import COMMIT, version

if IN_WHEEL:
    from ._assets.catalog.gguf import validate, verify_tier_roster
else:
    from catalog.gguf import validate, verify_tier_roster

MODEL_REPO = re.compile(r"han-minhee/(?:unsown-[a-z0-9][a-z0-9-]*-gguf|[A-Za-z0-9][A-Za-z0-9_.-]*-unsown)")
CATALOG_REPO = "han-minhee/unsown-catalog"
TEMPLATE = "configs/{tier}-node.json"


def require_owned_weights(profiles):
    for profile in profiles:
        for item in profile["files"]:
            require(MODEL_REPO.fullmatch(item.get("repo", "")),
                    f"{profile['id']}: use a pinned weight in a dedicated han-minhee model repository")


def api_for(token_file):
    from huggingface_hub import HfApi

    token = token_file.read_text(encoding="utf-8").strip()
    require(re.fullmatch(r"hf_[A-Za-z0-9]+", token), "expected a Hugging Face write token in the token file")
    return HfApi(token=token)


def downloads(api, repo, revision, names):
    from huggingface_hub import hf_hub_download

    return {name: Path(hf_hub_download(repo, name, revision=revision, token=api.token)) for name in names}


def file_map(api, repo, revision, *, private):
    require(COMMIT.fullmatch(revision), "expected an immutable Hugging Face commit")
    result = api.model_info(repo, revision=revision, files_metadata=True)
    require(result.sha == revision and result.private is private, "Hugging Face revision or visibility readback failed")
    return {entry.rfilename: entry for entry in result.siblings}


def confirm(api, repo, revision, files, *, private):
    entries = file_map(api, repo, revision, private=private)
    small = []
    for name, expected in files.items():
        item = entries.get(name)
        require(item is not None and item.size == expected["bytes"], f"missing or changed Hub file: {name}")
        if name.endswith((".gguf", ".gguf_file")):
            if item.lfs is not None:
                require(item.lfs.sha256 == expected["sha256"], f"Hub GGUF checksum mismatch: {name}")
            else:
                # A tiny GGUF fixture or a Hub storage change can omit LFS metadata.
                small.append(name)
        else:
            small.append(name)
    for name, local in downloads(api, repo, revision, small).items():
        actual = {"bytes": local.stat().st_size, "sha256": identity(local.resolve())["sha256"]}
        require(actual == files[name], f"Hub file readback mismatch: {name}")


def resumable_upload(api, repo, stage, paths, release_version, *, expected_catalog_parent=None):
    if expected_catalog_parent is None:
        api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    else:
        require(repo == CATALOG_REPO and COMMIT.fullmatch(expected_catalog_parent) and
                set(paths) == {TEMPLATE.format(tier=tier) for tier in model.TIERS},
                "an expected catalog parent applies only to the three tier manifests")
    before = api.model_info(repo, files_metadata=True)
    payload = {name: identity(stage / name) for name in paths}
    tags = api.list_repo_refs(repo, repo_type="model").tags
    pinned = next((tag.target_commit for tag in tags if tag.name == release_version), None)
    if pinned is not None:
        confirm(api, repo, pinned, payload, private=before.private)
        return pinned
    require(before.private, "stage new Hub files in a private repository before the launch")
    entries = {entry.rfilename: entry for entry in before.siblings}
    existing = {name: facts for name, facts in payload.items() if name in entries}
    if expected_catalog_parent is not None:
        require(before.sha == expected_catalog_parent, f"catalog parent changed to {before.sha}")
        unchanged = {}
        for name, path in downloads(api, repo, before.sha, existing).items():
            verify_tier_roster(path, read_json(stage / name), name)
            if identity(path.resolve()) == existing[name]:
                unchanged[name] = existing[name]
        existing = unchanged
    elif existing:
        confirm(api, repo, before.sha, existing, private=before.private)
    if len(existing) == len(payload):
        revision = before.sha
    else:
        result = api.upload_folder(repo_id=repo, repo_type="model", folder_path=stage, allow_patterns=paths,
                                   parent_commit=before.sha, commit_message=f"Stage Unsown LLM {release_version}")
        revision = result.oid
    confirm(api, repo, revision, payload, private=True)
    api.create_tag(repo, repo_type="model", tag=release_version, revision=revision, exist_ok=True)
    require(api.model_info(repo, revision=release_version).sha == revision, "Hub release tag points to a different commit")
    return revision


def model_review(args, receipt):
    review = read_json(args.review)
    inputs = receipt["inputs"]
    require(review["schema"] == 1 and review["redistribution_approved"] is True and
            review["source"] == inputs["source"] and review["build_sha256"] == object_digest(receipt),
            "redistribution decision must approve this exact checkpoint and verified build")
    license_file = args.license_file.resolve(strict=True)
    require(review["license_sha256"] == identity(license_file)["sha256"],
            "supplied license text differs from the approval record")
    notices = [(Path(name), digest) for name, digest in review.get("notices", {}).items()]
    require(all(path.parent == Path(".") and re.fullmatch(r"NOTICE(?:[.-][A-Za-z0-9_.-]+)?", path.name)
                for path, _ in notices), "review notice filenames must be simple NOTICE names")
    for path, checksum in notices:
        require(identity(license_file.parent / path)["sha256"] == checksum, f"unapproved notice: {path}")
    return license_file, [license_file.parent / path for path, _ in notices]


def card(receipt, commit, release_version, results):
    inputs = receipt["inputs"]
    source = inputs["source"]
    recipe = inputs["recipe"]
    lines = ["---", "library_name: llama.cpp", "tags:", "- gguf", "- rocm",
             f"base_model: {source['repo']}", "base_model_relation: quantized",
             f"license: {source['license'].lower()}", "---", "",
             f"# {source['repo'].split('/')[-1]} (Unsown LLM)", "",
             f"Quantized GGUF weights for [Unsown LLM {release_version}](https://github.com/han-minhee/unsown-llm/releases/tag/{release_version}) on AMD ROCm (`gfx1151`), built from [{source['repo']}](https://huggingface.co/{source['repo']}/tree/{source['revision']}).",
             f"Serving profile: {recipe['context']} tokens/slot, {recipe['slots']} slots, {recipe['cache']} KV ([recipe](recipe.json), [source](https://github.com/han-minhee/unsown-llm/blob/{commit}/recipes/{recipe['model']}.json)).",
             "", "| Tier | Quantizer | GGUF bytes |", "| --- | --- | ---: |"]
    for tier, variant in sorted(receipt["variants"].items()):
        spec = recipe["variants"][tier]
        quant = spec.get("quant", "size solver")
        size = sum(item["bytes"] for item in variant["entry"]["files"])
        lines.append(f"| {tier} | {quant} | {size:,} |")
    lines += ["", "## Summary", "", results.strip(), "",
              "Verify files with `SHA256SUMS`. License and attribution files are included in this release."]
    return "\n".join(lines) + "\n"


def publish_model(args):
    require(MODEL_REPO.fullmatch(args.repo), "expected a dedicated han-minhee/unsown-*-gguf model repository")
    release_version = version(args.version)
    require(COMMIT.fullmatch(args.source_commit), "model card needs an immutable Unsown source commit")
    root = args.work_dir.resolve()
    receipt = model.verify(root)
    license_file, notices = model_review(args, receipt)
    api = api_for(args.token_file)
    results = args.measurements.read_text(encoding="utf-8")
    require(results.strip() and len(results) < 32000, "supply a reviewed Markdown measurement summary")
    with tempfile.TemporaryDirectory(dir=root, prefix=".unsown-hub-") as directory:
        stage = Path(directory)
        release = stage / release_version
        release.mkdir()
        (release / "README.md").write_text(card(receipt, args.source_commit, release_version, results),
                                         encoding="utf-8", newline="\n")
        root_card = (release / "README.md").read_text(encoding="utf-8").replace(
            "](recipe.json)", f"]({release_version}/recipe.json)")
        (stage / "README.md").write_text(root_card, encoding="utf-8", newline="\n")
        shutil.copyfile(license_file, release / "LICENSE")
        for notice in notices:
            shutil.copyfile(notice, release / notice.name)
        profiles = {}
        checksums = set()
        shared_files = {}
        for tier, variant in receipt["variants"].items():
            entry = deepcopy(variant["entry"])
            profiles[tier] = entry
            for item in entry["files"]:
                basename = PurePosixPath(item["path"]).name
                origin = root / "quantization" / tier / entry["id"] / basename
                target = release / "variants" / f"{tier}node" / basename
                if tier in ("1", "2") and entry.get("placement") == "head":
                    target = shared_files.setdefault((basename, item["bytes"], item["sha256"]), target)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    os.link(origin, target)
                require(identity(target) == {key: item[key] for key in ("bytes", "sha256")},
                        f"GGUF changed before upload: {basename}")
                item["path"] = target.relative_to(stage).as_posix()
                checksums.add(f"{item['sha256']}  {target.relative_to(release).as_posix()}")
        (release / "SHA256SUMS").write_text("\n".join(sorted(checksums)) + "\n", encoding="utf-8", newline="\n")
        save_json(release / "recipe.json", receipt["inputs"]["recipe"])
        save_json(release / "provenance.json", {"schema": 1, "source_commit": args.source_commit,
                                               "source": receipt["inputs"]["source"],
                                               "converter_revision": receipt["inputs"]["converter_revision"],
                                               "build_sha256": object_digest(receipt), "profiles": profiles})
        paths = [path.relative_to(stage).as_posix() for path in sorted(stage.rglob("*")) if path.is_file()]
        revision = resumable_upload(api, args.repo, stage, paths, release_version)
        for entry in profiles.values():
            for item in entry["files"]:
                item.update(repo=args.repo, revision=revision)
        return {"schema": 1, "version": release_version, "source_commit": args.source_commit, "repo": args.repo,
                "revision": revision, "build_sha256": object_digest(receipt), "profiles": profiles}


def deployment_profile(profiles, tier):
    selected = profiles.get(str(tier))
    single = profiles.get("1")
    if tier == 2 and single and single.get("placement") == "head" and (
            selected is None or selected.get("placement") == "head"):
        selected, source_tier = single, 1
    else:
        source_tier = tier
    if selected is None or tier == 4:
        return selected
    suffix = f"-{source_tier}node"
    require(selected["id"].endswith(suffix), "publication profile ID differs from its source tier")
    return {**selected, "id": selected["id"].removesuffix(suffix)}


def assemble(args):
    records = [read_json(path) for path in args.publication]
    output = args.output.resolve()
    require(records and len({record["repo"] for record in records}) == len(records),
            "supply each model publication once")
    require(len({(record["version"], record["source_commit"]) for record in records}) == 1,
            "model receipts must share the release version and source commit")
    embeddings_by_tier = {}
    for tier in model.TIERS:
        relative = TEMPLATE.format(tier=tier)
        source = validate(read_json(args.embedding_catalog / relative), tier, allow_candidate=True)
        embeddings = [profile for profile in source["models"] if profile["kind"] == "embedding"]
        require(embeddings, f"{tier}-node: embedding catalog contains no embedding profiles")
        require_owned_weights(embeddings)
        embeddings_by_tier[tier] = embeddings
    api = api_for(args.token_file)
    for record in records:
        require(record["schema"] == 1 and MODEL_REPO.fullmatch(record["repo"]) and
                COMMIT.fullmatch(record["revision"]) and set(record["profiles"]) <= {"1", "2", "4"},
                "invalid model publication receipt")
        revision, repo = record["revision"], record["repo"]
        private = api.model_info(repo, revision=revision).private
        provenance_name = f"{record['version']}/provenance.json"
        provenance = read_json(downloads(api, repo, revision, [provenance_name])[provenance_name])
        require(provenance["build_sha256"] == record["build_sha256"] and
                provenance["source_commit"] == record["source_commit"], "model publication provenance differs")
        for tier, profile in record["profiles"].items():
            expected = deepcopy(provenance["profiles"][tier])
            for item in expected["files"]:
                item.update(repo=repo, revision=revision)
            require(profile == expected, "publication profile differs from the uploaded provenance")
        files = {item["path"]: {key: item[key] for key in ("bytes", "sha256")}
                 for profile in record["profiles"].values() for item in profile["files"]}
        confirm(api, repo, revision, files, private=private)
    manifests = {}
    for tier in model.TIERS:
        relative = TEMPLATE.format(tier=tier)
        manifest = read_json(ASSETS / relative)
        profiles = [profile for record in records
                    if (profile := deployment_profile(record["profiles"], tier)) is not None]
        manifest.update(status="qualified", models=[*profiles, *embeddings_by_tier[tier]],
                        default_generation=f"{args.default}-{tier}node" if tier == 4 else args.default)
        manifests[relative] = validate(manifest, tier)
    for relative, manifest in manifests.items():
        target = output / relative
        if target.exists():
            require(read_json(target) == manifest, f"catalog output changed: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            save_json(target, manifest)
    return {"schema": 1, "catalog_dir": str(output), "tiers": list(model.TIERS)}


def materialize(args):
    from huggingface_hub import hf_hub_download

    api = api_for(args.token_file) if args.token_file else None
    models = args.models.resolve()
    cache = args.cache.resolve() if args.cache else models / ".downloads"
    files = {}
    for tier in model.TIERS:
        manifest = validate(read_json(args.catalog / TEMPLATE.format(tier=tier)), tier)
        for profile in manifest["models"]:
            for item in profile["files"]:
                require("repo" in item, "materialize requires an immutable remote reference for every file")
                target = models / profile["id"] / PurePosixPath(item["path"]).name
                require(files.setdefault(target, item) == item, "catalog locks conflict for one materialized filename")
    for target, item in files.items():
        expected = {key: item[key] for key in ("bytes", "sha256")}
        if target.exists():
            require(identity(target) == expected, f"materialized file differs from its lock: {target}")
            continue
        remote_path = item.get("source_path", item["path"])
        downloaded = Path(hf_hub_download(item["repo"], remote_path, revision=item["revision"],
                                          token=api.token if api else False, cache_dir=cache)).resolve()
        require(identity(downloaded) == expected, f"downloaded file differs from its lock: {item['path']}")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Keep cache and materialized models on one filesystem to share weight storage.
        os.link(downloaded, target)
    return {"schema": 1, "models": str(models), "verified_files": len(files)}


def validate_catalog(args):
    tiers = getattr(args, "tier", None) or model.TIERS
    flags = ["--configs", args.configs, "--models", args.models, "--output", args.output]
    for tier in getattr(args, "tier", None) or ():
        flags.extend(("--tier", str(tier)))
    for variant in getattr(args, "variant", None) or ():
        flags.extend(("--variant", variant))
    if getattr(args, "offline_cache", None) is not None:
        flags.extend(("--offline-cache", args.offline_cache))
    run_script("bin/unsown_publish.py", *flags)
    return {"schema": 1, "config_dir": str(args.output.resolve()), "tiers": sorted(set(tiers))}


def publish_catalog(args):
    release_version = version(args.version)
    expected_parent = getattr(args, "expected_parent", None)
    with tempfile.TemporaryDirectory(prefix="unsown-catalog-") as directory:
        stage = Path(directory)
        paths = []
        for tier in model.TIERS:
            relative = TEMPLATE.format(tier=tier)
            source = args.catalog / relative
            manifest = validate(read_json(source), tier)
            require_owned_weights(manifest["models"])
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            paths.append(relative)
        if expected_parent is None:
            (stage / "README.md").write_text("# Unsown LLM catalog\n\n"
                                            "Pinned model and embedding manifests for the Unsown LLM serving image.\n",
                                            encoding="utf-8", newline="\n")
            paths.append("README.md")
        api = api_for(args.token_file)
        revision = resumable_upload(api, CATALOG_REPO, stage, paths, release_version,
                                    expected_catalog_parent=expected_parent)
        return {"schema": 1, "version": release_version, "repo": CATALOG_REPO, "revision": revision,
                "files": {name: identity(stage / name) for name in paths}}
