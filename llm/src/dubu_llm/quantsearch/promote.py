"""Fetch reference GGUFs and promote a winning trial into the shipped recipe format."""

import json
from hashlib import sha256
from pathlib import Path
import re
import shutil

from ..common import identity, read_json, require
from . import pareto, spec as specs
from .queue import Queue
from .search import RECIPE_FTYPE, GIB, points
from .worker import state as load_state

from ..catalog import checkpoint

RECIPE_QUANTS = set(RECIPE_FTYPE.values())


def fetch_refs(args):
    """Download every reference GGUF in a spec at its locked revision and verify it."""
    spec = specs.load(args.spec)
    root = args.output.resolve()
    selected = set(args.only or [])
    fetched = {}
    for item in spec["references"]:
        if selected and item["id"] not in selected:
            continue
        target = root / item["id"]
        target.mkdir(parents=True, exist_ok=True)
        model = {"repo": item["repo"], "revision": item["revision"]}
        for entry in item["files"]:
            path = target / entry["path"]
            verified = None
            if not path.exists():
                if args.aria2:
                    verified = checkpoint.download_aria2(model, entry, target, args.rate_limit, args.scratch)
                else:
                    from huggingface_hub import hf_hub_download
                    hf_hub_download(item["repo"], entry["path"], revision=item["revision"], local_dir=target)
            checkpoint.verify_file(path, entry, verified)
        fetched[item["id"]] = str(target / item["files"][0]["path"])
    return {"references": fetched}


def fetch_corpora(args):
    """Download every pinned dataset a spec's calibration mixes and evaluation corpora name."""
    from . import corpora
    registry = corpora.registry()
    spec = specs.load(args.spec, registry)
    names = sorted({name for item in spec["calibration"] for name in item["corpora"]} |
                   {name for name in spec["eval"]["corpora"] + spec["eval"]["holdout_corpora"] if name in registry})
    return {"corpora": corpora.fetch(names, args.output.resolve(), aria2=args.aria2, rate_limit=args.rate_limit,
                                     scratch=args.scratch, reg=registry)}


def promote(args):
    """Pin the winning tensor rules and point the selected recipe tiers at them."""
    store = args.store.resolve(strict=True)
    queue = Queue(store)
    state = load_state(store)
    trial = queue.get(args.trial)
    receipt = queue.receipt(args.trial)
    require(trial is not None and receipt is not None and trial["kind"] == "candidate",
            "promote a completed candidate trial")
    require(receipt["fidelity"] == "full" or args.allow_screen, "promote a full-fidelity trial (or pass --allow-screen)")
    candidates, references = points(queue, state, receipt["fidelity"])
    require({ref.id for ref in references} == set(state["references"]) and references,
            "promotion requires measured receipts for every reference at the candidate fidelity")
    candidate = next((point for point in candidates if point.id == args.trial), None)
    require(candidate is not None and all(pareto.beats(candidate, ref, state["spec"].get("win"))[0] for ref in references),
            "promotion requires a measured win against every reference")
    if receipt["fidelity"] == "full" and state["spec"]["eval"].get("long_ctx"):
        require(all(point.long_kld is not None for point in (candidate, *references)),
                "promotion requires measured long-context KLD for the candidate and every reference")
    payload = trial["payload"]
    rules = payload["rules"]
    require(payload["base"] in RECIPE_QUANTS, f"base {payload['base']} is not a shipped recipe quantizer")
    model = state["spec"]["model"]
    digest = sha256(rules.encode("utf-8")).hexdigest()
    name = args.rules_name or f"{model}-search-{digest[:16]}.types"
    require(re.fullmatch(r"[A-Za-z0-9_-]+\.types", name), "invalid rules file name")
    checkout = Path(args.checkout)
    for component in (checkout / "llm", checkout):
        assets = component / "src/dubu_llm/_assets"
        if (assets / "recipes").is_dir():
            checkout = assets
            break
    catalog = checkout / "catalog"
    recipe_path = checkout / "recipes" / f"{state['spec']['recipe']}.json"
    recipe = read_json(recipe_path)
    tiers = [str(tier) for tier in (args.tier or map(int, recipe["variants"]))]
    require(len(tiers) == len(set(tiers)) and set(tiers) <= recipe["variants"].keys(),
            "select distinct tiers present in the recipe")
    rules_path = catalog / name
    if any(variant.get("rules") == name for tier, variant in recipe["variants"].items() if tier not in tiers):
        require(rules_path.is_file() and rules_path.read_text(encoding="utf-8") == rules,
                f"{name} is used by an unselected tier; use a different rules name")
    # Builds must reproduce what was measured: pin the exact imatrix and source checkpoint.
    from .worker import imatrix_path
    source = payload.get("source", specs.PRIMARY_SOURCE)
    corpus = state["calibration_corpora"][payload["calibration"]]
    matrix = imatrix_path(store, payload["calibration"], payload.get("source"))
    matrix_identity = identity(matrix)
    matrix_pin = {"calibration": payload["calibration"], "ctx": corpus["ctx"], "chunks": corpus["chunks"],
                  "sha256": matrix_identity["sha256"]}
    source_pin = None
    if source != specs.PRIMARY_SOURCE:
        item = state["sources"][source]
        source_pin = {"id": source, "repo": item["spec"]["repo"], "revision": item["spec"]["revision"],
                      "gguf_sha256": [entry["sha256"] for entry in item["identity"]]}
    output_dir = (getattr(args, "imatrix_output", None) or store / "promoted").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pinned_matrix = output_dir / f"{state['spec']['model']}-{matrix.stem}.imatrix"
    shutil.copyfile(matrix, pinned_matrix)
    require(identity(pinned_matrix)["sha256"] == matrix_identity["sha256"], "imatrix changed while copying")
    for tier in tiers:
        variant = recipe["variants"][tier]
        require(receipt["bytes"] <= variant["output_gib"] * GIB, f"tier {tier}: trial exceeds output_gib")
        variant.pop("target_gib", None)
        variant.pop("native_dry_run", None)
        variant.update(quant=payload["base"], rules=name, imatrix=matrix_pin)
        if source_pin is None:
            variant.pop("source", None)
        else:
            variant["source"] = source_pin
    # The rules format is one pattern=type per line, so provenance lives in the returned receipt.
    rules_path.write_text(rules, encoding="utf-8", newline="\n")
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {"rules": str(rules_path), "recipe": str(recipe_path), "tiers": tiers, "trial": args.trial,
            "calibration": payload["calibration"], "search_spec_sha256": state["spec_sha256"],
            "build_corpus": corpus["path"], "calibration_ctx": corpus.get("ctx"),
            "calibration_chunks": corpus.get("chunks"),
            "imatrix": str(pinned_matrix), "imatrix_sha256": matrix_identity["sha256"], "source": source,
            "source_gguf": None if source_pin is None else state["sources"][source]["path"],
            "bytes": receipt["bytes"], "kld": receipt["quality"]["kld"]}
