"""Validate the packaged catalog and create a local metadata overlay."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

root = Path(__file__).resolve().parents[1]
catalog = root / "catalog"
package = root / "crates/dubu-catalog/catalog"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sync", action="store_true", help="refresh packaged JSON")
parser.add_argument("--bundle", type=Path, help="output of dubu models build")
parser.add_argument("--out", type=Path, help="new directory outside the checkout")
args = parser.parse_args()


def require(condition, message):
    if not condition:
        parser.error(message)


def files(base):
    return {p.relative_to(base) for folder in ("models", "profiles")
            for p in (base / folder).glob("*.json")} | {Path("native-weights.json")}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


require(bool(args.bundle) == bool(args.out), "use --bundle and --out together")
for rel in sorted(files(catalog)):
    read(catalog / rel)
    dest = package / rel
    if args.sync:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(catalog / rel, dest)
    require(dest.exists() and dest.read_text(encoding="utf-8") ==
            (catalog / rel).read_text(encoding="utf-8"), f"run --sync for {rel}")
require(files(package) == files(catalog), "review stale packaged JSON files")

# Pack defaults for installations that have no source checkout.
media = catalog / "media"
assets = {"models.json": read(media / "models.json")}
for path in sorted((media / "workflows").glob("*.json")):
    assets["workflows/" + path.name] = path.read_text(encoding="utf-8")
packed = root / "crates/dubu-server/media-defaults.json"
if args.sync:
    packed.write_bytes((json.dumps(assets, indent=2) + "\n").encode())
require(read(packed) == assets, "run --sync for packaged media workflows")

MULTI_FILE_NATIVE = [
    ("nemochonk-flash-422b-a24b-preview", "200gb-2node"),
    ("deepseek-4-1-flash", "200gb-2node"),
    ("deepseek-4-1-flash-uncensored", "200gb-2node"),
    ("hy4-1-flash", "84gb"),
    ("ling-3-3-flash", "200gb-2node"),
]

weights = read(catalog / "native-weights.json")
require(len(weights) == len({w["sha256"] for w in weights}) == 17,
        "expected seventeen distinct native weights")
catalog_card = (root / "crates/dubu-catalog/assets/catalog-card.md").read_text(encoding="utf-8")
cards = {}
allowed_links = {"README.md", "SHA256SUMS", "LICENSE", "LICENSE.md", "manifest.json", "benchmarks.json"}


def check_card(alias, repo, card):
    body = (card / "README.md").read_text(encoding="utf-8")
    sums = (card / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    require(f"{digest(card / 'README.md')}  README.md" in sums,
            f"checksum mismatch for {repo}/README.md")
    if alias in ("gemma-4-31b", "muse-glimmer-1-5", "muse-glimmer-1-5-uncensored"):
        license_file = card / "LICENSE"
        require(f"{digest(license_file)}  LICENSE" in sums, f"license mismatch in {repo}")
        require("Alibaba Cloud" not in license_file.read_text(), f"incorrect attribution in {repo}")
    for href in re.findall(r"\]\(([^)# ]+)", body):
        if not href.startswith("https://"):
            require(href in allowed_links, f"unexpected relative link {href} in {repo}")
            if href in {"README.md", "SHA256SUMS"} or (href == "LICENSE" and alias in ("gemma-4-31b", "muse-glimmer-1-5", "muse-glimmer-1-5-uncensored")):
                require((card / href).is_file(), f"missing staged link {href} in {repo}")
    require("https://huggingface.co/" in body, f"missing upstream link in {repo}")
    if alias == "deepseek-4-1-flash":
        require("deepseek-ai/DeepSeek-V4.1-Flash-1214" in body, f"missing provenance in {repo}")
    else:
        require("pinned upstream model" in body, f"missing provenance in {repo}")
    require("--hf-revision" not in body, f"unexpected --hf-revision flag in {repo}")
    return body, sums


for w in weights:
    alias, tier, repo = w["alias"], w["tier"], w["repo"]
    require(re.fullmatch(r"[a-z0-9-]+", alias) and re.fullmatch(r"[0-9]+gb", tier), alias)
    require(re.fullmatch(r"dubu-stack/[A-Za-z0-9.-]+-DUBU", repo), repo)
    require(re.fullmatch(r"[a-f0-9]{40}", w["revision"]), repo)
    require(re.fullmatch(r"[a-f0-9]{64}", w["sha256"]), repo)
    variant = read(catalog / "models" / f"{alias}.json")["variants"]["dubu-" + tier]
    file, = variant["files"]
    require(all(file[k] == w[k] for k in ("repo", "revision", "bytes", "sha256"))
            and file["source_path"] == w["path"], f"source mismatch for {alias}/{tier}")
    card = cards.setdefault(repo, catalog / "cards" / repo.split("/")[1])
    body, sums = check_card(alias, repo, card)
    require(sums.count(f"{w['sha256']}  {w['path']}") == 1, f"checksum mismatch for {repo}/{w['path']}")
    model = f"{alias}-{tier}"
    for line in [f"dubu pull {repo} --quant {tier} --id {model}",
                 f"dubu serve {model} --ctx {w['context']} --kv-dtype q8 --reasoning"]:
        require(line in body.splitlines(), f"missing {line}")
    require(f"https://huggingface.co/{repo})" in catalog_card and f"`{tier}`" in catalog_card,
            f"missing model link or tier in catalog card for {model}")
    require(w["sha256"] in body and w["engine_commit"][:7] in body, repo)

multi_entries = []
for alias, tier in MULTI_FILE_NATIVE:
    model_doc = read(catalog / "models" / f"{alias}.json")
    variant = model_doc["variants"]["dubu-" + tier]
    repos = {f["repo"] for f in variant["files"]}
    require(len(repos) == 1, f"expected single repo for {alias}/{tier}")
    repo = next(iter(repos))
    require(re.fullmatch(r"dubu-stack/[A-Za-z0-9.-]+-DUBU", repo), repo)
    card = cards.setdefault(repo, catalog / "cards" / repo.split("/")[1])
    body, sums = check_card(alias, repo, card)
    for f in variant["files"]:
        require(re.fullmatch(r"[a-f0-9]{40}", f["revision"]), repo)
        require(re.fullmatch(r"[a-f0-9]{64}", f["sha256"]), repo)
        src = f["source_path"]
        require(sums.count(f"{f['sha256']}  {src}") == 1, f"checksum mismatch for {repo}/{src}")
        require(f["sha256"] in body, f"missing sha256 for {repo}/{src}")
    require(f"dubu pull {repo} --quant {tier} --id {alias}-{tier}" in body.splitlines(),
            f"missing pull command for {alias}/{tier}")
    require(f"https://huggingface.co/{repo})" in catalog_card and f"`{tier}`" in catalog_card,
            f"missing model link or tier in catalog card for {alias}/{tier}")
    multi_entries.append((alias, tier, variant["files"]))

require(len(cards) == 12, "expected twelve model repositories")


def available_registry(registry):
    """Build the public download index from all reviewed native releases."""
    out = dict(schema=2, artifacts={}, models={}, pipelines={}, tasks={"text-generation": []},
               recipes={}, profiles={}, workflows={}, media_lock={})
    for w in weights:
        alias = w["alias"]
        name = alias + "/" + w["tier"]
        pipeline = registry["pipelines"][name]
        require(pipeline["model"] == alias and pipeline["runtime"] == "native"
                and not pipeline["adapters"] and not pipeline["workflow"]
                and list(pipeline["slots"]) == ["weights.0000"], name)
        slot = pipeline["slots"]["weights.0000"]
        require(all(slot[k] == w[k] for k in ("repo", "revision", "path", "sha256"))
                and registry["artifacts"][w["sha256"]] == w["bytes"], name)
        settings = {"context": w["context"]}
        if w["ssd_offload"]:
            settings["lazy_table_bytes"] = pipeline["settings"]["lazy_table_bytes"]
            require(0 < settings["lazy_table_bytes"] < w["bytes"], name)
        out["pipelines"][name] = dict(pipeline, settings=settings)
        out["artifacts"][w["sha256"]] = w["bytes"]
        model = out["models"].setdefault(alias, dict(pipelines=[], tasks=["text-generation"],
                                                     releases=[], build_recipes=[]))
        model["pipelines"].append(name)
        release = w["repo"] + "@" + w["revision"]
        if release not in model["releases"]:
            model["releases"].append(release)
        out["tasks"]["text-generation"].append(name)
    for alias, tier, file_list in multi_entries:
        name = alias + "/" + tier
        pipeline = registry["pipelines"][name]
        require(pipeline["model"] == alias and pipeline["runtime"] == "native"
                and not pipeline["adapters"] and not pipeline["workflow"]
                and len(pipeline["slots"]) == len(file_list), name)
        expected_by_path = {f["source_path"]: f for f in file_list}
        for slot in pipeline["slots"].values():
            f = expected_by_path[slot["path"]]
            require(all(slot[k] == f[k] for k in ("repo", "revision", "sha256"))
                    and registry["artifacts"][f["sha256"]] == f["bytes"], name)
            out["artifacts"][f["sha256"]] = f["bytes"]
        settings = {"context": pipeline["settings"]["context"]}
        if "lazy_table_bytes" in pipeline["settings"]:
            settings["lazy_table_bytes"] = pipeline["settings"]["lazy_table_bytes"]
        out["pipelines"][name] = dict(pipeline, settings=settings)
        model = out["models"].setdefault(alias, dict(pipelines=[], tasks=["text-generation"],
                                                     releases=[], build_recipes=[]))
        model["pipelines"].append(name)
        for f in file_list:
            release = f["repo"] + "@" + f["revision"]
            if release not in model["releases"]:
                model["releases"].append(release)
        out["tasks"]["text-generation"].append(name)
    require(len(out["pipelines"]) == len(weights) + len(multi_entries) == 22, "pipeline count mismatch")
    require(len(out["models"]) == 12, "model count mismatch")
    require(len(out["artifacts"]) == 29, "artifact count mismatch")
    return out


if args.bundle:
    bundle = args.bundle
    require(not args.out.resolve().is_relative_to(root), "choose an external directory")
    require(digest(bundle / "registry.json") ==
            (bundle / "registry.json.sha256").read_text().strip(), "registry checksum")
    require(read(bundle / "native-weights.json") == weights, "rebuild the CLI and bundle")
    require(digest(bundle / "README.md") == digest(root / "crates/dubu-catalog/assets/catalog-card.md"),
            "stale catalog card")
    registry = available_registry(read(bundle / "registry.json"))
    args.out.mkdir(parents=True, exist_ok=False)
    for repo, source in {**cards, "dubu-stack/catalog": bundle}.items():
        dst = args.out / repo
        dst.mkdir(parents=True)
        names = ["README.md", "SHA256SUMS"] if repo in cards else [
            "README.md", "native-weights.json"]
        if repo == "dubu-stack/catalog":
            data = (json.dumps(registry, indent=2) + "\n").encode()
            (dst / "registry.json").write_bytes(data)
            (dst / "registry.json.sha256").write_bytes((hashlib.sha256(data).hexdigest() + "\n").encode())
        if repo in cards and (source / "LICENSE").is_file():
            names.append("LICENSE")
        for name in names:
            shutil.copyfile(source / name, dst / name)
print(f"{len(cards)} cards, {len(weights)} weights, {sum(w['bytes'] for w in weights)} bytes")
