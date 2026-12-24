"""Validate the packaged catalog and create a local metadata overlay."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

root = Path(__file__).resolve().parents[1]
catalog = root / "catalog"
package = root / "crates/dubu/catalog"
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

weights = read(catalog / "native-weights.json")
require(len(weights) == len({w["sha256"] for w in weights}) == 9,
        "expected nine distinct original weights")
cards = {}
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
    sums = (card / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for name, sha in [("README.md", digest(card / "README.md")), (w["path"], w["sha256"])]:
        require(sums.count(f"{sha}  {name}") == 1, f"checksum mismatch for {repo}/{name}")
    body = (card / "README.md").read_text(encoding="utf-8")
    if alias in ("gemma-4-31b", "muse-glimmer-1-5"):
        license_file = card / "LICENSE"
        require(f"{digest(license_file)}  LICENSE" in sums, f"license mismatch in {repo}")
        require("Alibaba Cloud" not in license_file.read_text(), f"incorrect attribution in {repo}")
    for href in re.findall(r"\]\(([^)# ]+)", body):
        if not href.startswith("https://"):
            require(href in {"README.md", "LICENSE", "SHA256SUMS"} and (card / href).is_file(),
                    f"missing staged link {href} in {repo}")
    require("pinned upstream model" in body, f"missing provenance in {repo}")
    model = f"{alias}-{tier}"
    for line in [f"dubu pull {repo} --hf-revision {w['revision']} --quant {tier} --id {model}",
                 f"dubu serve {model} --ctx {w['context']} --kv-dtype q8"]:
        require(line in body.splitlines(), f"missing {line}")
    require(f"https://huggingface.co/{repo}/blob/{w['revision']}/{w['path']})" in (root / "crates/dubu/assets/catalog-card.md").read_text(encoding="utf-8"),
            f"missing model link in catalog card for {model}")
    require(w["sha256"] in body and w["engine_commit"][:8] in body, repo)
require(len(cards) == 4, "expected four model repositories")

def available_registry(registry):
    """Build the public download index from the reviewed native files only."""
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
    require(len(out["pipelines"]) == len(weights), "duplicate pipeline")
    return out


if args.bundle:
    bundle = args.bundle
    require(not args.out.resolve().is_relative_to(root), "choose an external directory")
    require(digest(bundle / "registry.json") ==
            (bundle / "registry.json.sha256").read_text().strip(), "registry checksum")
    require(read(bundle / "native-weights.json") == weights, "rebuild the CLI and bundle")
    require(digest(bundle / "README.md") == digest(root / "crates/dubu/assets/catalog-card.md"),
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
