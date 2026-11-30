"""Build one recipe in a locked, resumable workspace."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .common import ASSETS, IN_WHEEL, identity, job_lock, read_json, require, run_script, save_json

if IN_WHEEL:
    from ._assets.catalog.gguf import GIB, SHARD, inspect_model, require_request_timeout, validate
else:
    from catalog.gguf import GIB, SHARD, inspect_model, require_request_timeout, validate

TIERS = (1, 2, 4)
LOCK_PATH = ASSETS / "catalog" / "checkpoint-lock.json"
CALIBRATION_PATH = ASSETS / "catalog" / "calibration-lock.json"
MODEL_ID = re.compile(r"[a-z0-9][a-z0-9-]{1,48}")
RECEIPT = "model-receipt.json"
TOOLS = ("llama-imatrix.bin", "llama-quantize.bin")


def serving_settings(recipe, variant):
    context = variant.get("context", recipe["context"])
    slots = variant.get("slots", recipe["slots"])
    cache = variant.get("cache", recipe["cache"])
    require(type(context) is int and context >= 256 and context % 256 == 0 and
            type(slots) is int and 1 <= slots <= 32 and cache in ("q8_0", "f16"),
            "invalid recipe serving settings")
    settings = {"context": context, "slots": slots, "cache": cache}
    if "placement" in variant:
        require(variant["placement"] in ("head", "pooled"), "invalid generation placement")
        settings["placement"] = variant["placement"]
    if "request_timeout_seconds" in variant:
        settings["request_timeout_seconds"] = require_request_timeout(variant["request_timeout_seconds"])
    return settings


def recipe_for(name):
    path = Path(name)
    if not path.is_file():
        require(MODEL_ID.fullmatch(name), "use a shipped recipe ID or a readable JSON file")
        path = ASSETS / "recipes" / f"{name}.json"
    recipe = read_json(path)
    require(recipe["schema"] == 1 and MODEL_ID.fullmatch(recipe["model"]), "invalid recipe version or model ID")
    require(recipe["redistribution"] in ("review-required", "upstream-or-local") and
            recipe["baseline"] in ("publisher-reference", "locked-control"), "invalid release metadata")
    serving_settings(recipe, {})
    require(type(recipe["reference_gib"]) is int and recipe["reference_gib"] > 0 and
            recipe["reasoning"] in ("on", "off", "auto"),
            "invalid recipe resource settings")
    require(recipe.get("split_max_size") in (None, "40G"), "unsupported conversion shard size")
    variants = recipe["variants"]
    require(isinstance(variants, dict) and variants and set(variants) <= set(map(str, TIERS)),
            "recipes must select one or more shipped tiers")
    for tier, variant in variants.items():
        serving_settings(recipe, variant)
        require(type(variant["output_gib"]) is int and 1 <= variant["output_gib"] <= 440 and
                ("quant" in variant) != ("target_gib" in variant), f"invalid variant for tier {tier}")
        if "quant" in variant:
            require(re.fullmatch(r"(?:Q8_0|Q6_K|Q5_K_M|Q4_K_M|Q4_K_S|IQ4_NL|Q3_K_M|Q2_K_S)",
                                 variant["quant"]), f"unsupported quantizer for tier {tier}")
        else:
            require(type(variant["target_gib"]) is int and 1 <= variant["target_gib"] <= variant["output_gib"],
                    f"invalid solver target for tier {tier}")
        require(variant.get("calibration", "partial") in ("partial", "pooled"), "invalid calibration policy")
        native_dry_run = variant.get("native_dry_run", False)
        require(type(native_dry_run) is bool and (not native_dry_run or "quant" in variant),
                f"native dry-run sizing requires a fixed quantizer for tier {tier}")
        if "rules" in variant:
            require(re.fullmatch(r"[A-Za-z0-9_-]+\.types", variant["rules"]) and rules_for(variant).is_file(),
                    f"invalid or missing rules for tier {tier}")
        if "imatrix" in variant:
            matrix = variant["imatrix"]
            require(isinstance(matrix, dict) and set(matrix) == {"calibration", "ctx", "chunks", "sha256"} and
                    MODEL_ID.fullmatch(str(matrix["calibration"])) and type(matrix["ctx"]) is int and
                    matrix["ctx"] >= 128 and type(matrix["chunks"]) is int and matrix["chunks"] >= 1 and
                    re.fullmatch(r"[0-9a-f]{64}", str(matrix["sha256"])), f"invalid pinned imatrix for tier {tier}")
        if "source" in variant:
            source_lock = variant["source"]
            require(isinstance(source_lock, dict) and set(source_lock) == {"id", "repo", "revision", "gguf_sha256"} and
                    re.fullmatch(r"[a-z0-9][a-z0-9-]{1,31}", str(source_lock["id"])) and
                    re.fullmatch(r"[0-9a-f]{40}", str(source_lock["revision"])) and
                    isinstance(source_lock["gguf_sha256"], list) and source_lock["gguf_sha256"] and
                    all(re.fullmatch(r"[0-9a-f]{64}", str(item)) for item in source_lock["gguf_sha256"]),
                    f"invalid source checkpoint lock for tier {tier}")
    lock = read_json(LOCK_PATH)
    require(lock["schema"] == 1, "unsupported checkpoint lock")
    source = lock["models"][recipe["model"]]
    return recipe, lock, source


def rules_for(variant):
    return ASSETS / "catalog" / variant["rules"]


def selected_tiers(recipe, tiers):
    tiers = list(map(int, recipe["variants"])) if not tiers else tiers
    require(len(tiers) == len(set(tiers)) and all(str(tier) in recipe["variants"] for tier in tiers),
            "selected tier has no recipe or was repeated")
    return sorted(tiers)


def estimate(recipe, source, tiers):
    source_bytes = sum(item["bytes"] for item in source["files"])
    reference_bytes = recipe["reference_gib"] * GIB
    output_bytes = sum(recipe["variants"][str(tier)]["output_gib"] for tier in tiers) * GIB
    return {"source_bytes": source_bytes, "reference_disk_budget_bytes": reference_bytes,
            "quantized_disk_budget_bytes": output_bytes,
            "fresh_job_free_bytes": source_bytes + reference_bytes + output_bytes + 20 * GIB}


def native_args(recipe, tier, layout, *, native_dry_run=False):
    variant = recipe["variants"][str(tier)]
    profile = serving_settings(recipe, variant)
    args = ["--model-id", recipe["model"], "--nodes", str(tier), "--context", str(profile["context"]),
            "--slots", str(profile["slots"]), "--cache", profile["cache"], "--reasoning", recipe["reasoning"],
            "--disk-gib", str(variant["output_gib"])]
    if "placement" in profile:
        args += ["--placement", profile["placement"]]
    if "request_timeout_seconds" in profile:
        args += ["--request-timeout-seconds", str(profile["request_timeout_seconds"])]
    args += ["--recipe", variant["quant"]] if "quant" in variant else ["--target-gib", str(variant["target_gib"])]
    if layout:
        args += ["--kv-layout", str(layout)]
    if "rules" in variant:
        args += ["--rules-file", str(rules_for(variant))]
    if native_dry_run:
        args.append("--native-dry-run")
    if variant.get("lazy_table"):
        args.append("--lazy-table")
    if variant.get("allow_requantize"):
        args.append("--allow-requantize")
    return args


def native_plan(recipe, tier, layout, reference, *, native_dry_run=False):
    result = run_script("catalog/pipeline.py", reference, ".",
                        *native_args(recipe, tier, layout, native_dry_run=native_dry_run), "--plan-only", capture=True)
    return read_output(result)


def read_output(result):
    return json.loads(result.stdout)


def kv_layouts(args, tiers):
    default = args.kv_layout.resolve(strict=True) if args.kv_layout else None
    overrides = {}
    for value in getattr(args, "tier_kv_layout", ()) or ():
        tier, separator, path = value.partition("=")
        require(separator and path and tier in map(str, tiers) and int(tier) not in overrides,
                "--tier-kv-layout needs one TIER=FILE entry per selected tier")
        overrides[int(tier)] = Path(path).resolve(strict=True)
    return default, overrides


def layout_identities(default, overrides):
    result = {"kv_layout": identity(default) if default else None}
    if overrides:
        result["tier_kv_layouts"] = {str(tier): identity(path) for tier, path in overrides.items()}
    return result


def plan(args):
    recipe, lock, source = recipe_for(args.recipe)
    tiers = selected_tiers(recipe, args.tier)
    default_layout, layouts = kv_layouts(args, tiers)
    native_dry_run = getattr(args, "native_dry_run", False)
    if native_dry_run:
        require(args.reference is not None and all("quant" in recipe["variants"][str(tier)] for tier in tiers),
                "--native-dry-run requires --reference and fixed quantizers for every selected tier")
    reference = args.reference.resolve(strict=True) if args.reference else None
    variants = {}
    for tier in tiers:
        variant = recipe["variants"][str(tier)]
        variants[str(tier)] = {**variant, **serving_settings(recipe, variant)}
    return {"schema": 1, "model": recipe["model"], "checkpoint": source["repo"],
            "checkpoint_revision": source["revision"], "converter_revision": lock["converter_revision"],
            "license": source["license"], "redistribution": recipe["redistribution"],
            "context": recipe["context"], "slots": recipe["slots"], "cache": recipe["cache"],
            "disk": estimate(recipe, source, tiers),
            "requires_kv_layout": bool(recipe.get("requires_kv_layout") and default_layout is None and
                                       len(layouts) < len(tiers)),
            "tiers": {str(tier): native_plan(recipe, tier, layouts.get(tier, default_layout), reference,
                                           native_dry_run=native_dry_run) if reference else variants[str(tier)]
                      for tier in tiers}}


def converter_identity(converter, revision):
    command = ["git", "-C", str(converter)]
    def check(*args):
        return subprocess.check_output([*command, *args], text=True).strip()

    require(check("rev-parse", "--show-prefix") == "" and check("rev-parse", "HEAD") == revision and
            not check("status", "--porcelain", "--untracked-files=normal"),
            f"converter must be a clean checkout of {revision}")
    return identity(converter / "convert_hf_to_gguf.py")


def controlled_env(args):
    env = dict(os.environ)
    for name in ("HALO_SOURCE_RECEIPT", "HALO_IMATRIX_SOURCE_JOB", "HALO_SHARED_IMATRIX_DIR",
                 "HALO_IMATRIX_FILE", "HALO_IMATRIX_SHA256",
                 "HALO_QUANT_BUFFER_MIB", "HALO_CALIBRATION_GPU_LAYERS", "HALO_CALIBRATION_LOAD_MODE",
                 "HALO_CALIBRATION_MODE", "HALO_RPC_TRANSPORT", "RPC_PEERS", "NODE_TENSOR_SPLIT"):
        env.pop(name, None)
    settings = {"HALO_CALIBRATION_MODE": args.calibration, "HALO_QUANT_BUFFER_MIB": str(args.buffer_mib)}
    if args.calibration in ("tcp", "usb4"):
        require(args.rpc_peers and args.tensor_split, "pooled calibration requires --rpc-peers and --tensor-split")
        peers = args.rpc_peers.split(",")
        split = args.tensor_split.split(",")
        require(all(re.fullmatch(r"[A-Za-z0-9.-]+:[0-9]{1,5}", peer) for peer in peers) and
                len(split) == len(peers) + 1 and
                all(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", part) and float(part) > 0 for part in split),
                "invalid calibration peer list or tensor split")
        settings.update(RPC_PEERS=args.rpc_peers, NODE_TENSOR_SPLIT=args.tensor_split)
    else:
        require(not args.rpc_peers and not args.tensor_split, "RPC arguments apply to pooled calibration")
        settings.update(HALO_CALIBRATION_GPU_LAYERS=str(args.gpu_layers), HALO_CALIBRATION_LOAD_MODE=args.load_mode)
    env.update(settings)
    return env, settings


def free_space(root, byte_count, stage):
    required = byte_count + 20 * GIB
    require(shutil.disk_usage(root).free >= required, f"{stage} requires {required / GIB:.1f} GiB free")


def validate_reference(directory):
    files = sorted(directory.glob("reference*.gguf"))
    require(files and all(path.is_file() for path in files), "converter did not produce a reference GGUF")
    if len(files) > 1 or files[0].name != "reference.gguf":
        first = SHARD.fullmatch(files[0].name)
        require(first is not None, "unexpected reference shard name")
        stem, index, total = first.groups()
        require(stem == "reference" and index == "00001" and 2 <= int(total) <= 100 and
                [path.name for path in files] ==
                [f"reference-{part:05d}-of-{total}.gguf" for part in range(1, int(total) + 1)],
                "incomplete converted GGUF shard set")
    return files


def convert(root, converter, recipe, inputs):
    directory = root / "reference"
    if directory.exists():
        files = validate_reference(directory)
        require(read_json(directory / "receipt.json") ==
                {"inputs": inputs, "files": {path.name: identity(path) for path in files}},
                "converted reference does not match its receipt")
        return files[0]

    pending = root / ".reference.partial"
    require(not pending.is_symlink(), "conversion staging directory must not be a symlink")
    if pending.exists():
        shutil.rmtree(pending)
    free_space(root, recipe["reference_gib"] * GIB, "conversion")
    pending.mkdir()
    command = [sys.executable, str(converter / "convert_hf_to_gguf.py"), str(root / "source"),
               "--outtype", "bf16", "--outfile", str(pending / "reference.gguf")]
    if recipe.get("split_max_size"):
        command += ["--split-max-size", recipe["split_max_size"]]
    subprocess.run(command, check=True, stdout=sys.stderr)
    files = validate_reference(pending)
    save_json(pending / "receipt.json", {"inputs": inputs, "files": {path.name: identity(path) for path in files}})
    pending.rename(directory)
    return directory / files[0].name


def inspect_candidate(root, tier, model):
    directory = root / "quantization" / str(tier) / model
    manifest_file = directory / "manifest.json"
    manifest = validate(read_json(manifest_file), tier, allow_candidate=True)
    entries = [item for item in manifest["models"] if item["kind"] == "generation"]
    require(manifest["status"] == "candidate" and len(entries) == 1 and entries[0]["id"] == model,
            "unexpected candidate manifest")
    entry = entries[0]
    require(inspect_model(entry, directory) == entry["kv_bytes"], "candidate KV allocation changed")
    require({file.name for file in directory.glob("*.gguf")} ==
            {Path(file["path"]).name for file in entry["files"]}, "unexpected GGUF artifacts in candidate directory")
    return {"manifest_sha256": identity(manifest_file)["sha256"], "entry": entry}


def verify(root, tiers=None):
    receipt = read_json(root / RECEIPT)
    inputs = read_json(root / "inputs.json")
    require(receipt["schema"] == 1 and receipt["inputs"] == inputs and
            set(receipt["variants"]) == set(map(str, inputs["tiers"])), "incomplete or changed build receipt")
    recipe = inputs["recipe"]
    selected = selected_tiers(recipe, tiers or inputs["tiers"])
    require(set(selected) <= set(inputs["tiers"]), "tier is absent from the build receipt")
    for tier in selected:
        expected = receipt["variants"][str(tier)]
        observed = inspect_candidate(root, tier, f"{recipe['model']}-{tier}node")
        require(expected == observed, f"tier {tier}: candidate differs from its build receipt")
    return receipt


def search_pins(args, recipe, tiers):
    """Resolve the imatrix and source GGUF that tiers promoted from the quantization search pin."""
    variants = {str(tier): recipe["variants"][str(tier)] for tier in tiers}
    matrices = {tier: variant["imatrix"] for tier, variant in variants.items() if "imatrix" in variant}
    sources = {tier: variant["source"] for tier, variant in variants.items() if "source" in variant}
    pins = {}
    if matrices:
        require(getattr(args, "imatrix", None) is not None,
                "selected tiers pin the search's importance matrix; pass --imatrix (printed by quant promote)")
        matrix = identity(args.imatrix.resolve(strict=True))
        require(all(item["sha256"] == matrix["sha256"] for item in matrices.values()),
                "--imatrix differs from the SHA-256 pinned in the recipe")
        pins["imatrix"] = {"path": str(args.imatrix.resolve()), **matrix, "tiers": sorted(matrices)}
    if sources:
        require(getattr(args, "source_gguf", None) is not None,
                "selected tiers quantize from an alternative source; pass --source-gguf with its converted GGUF")
        first = args.source_gguf.resolve(strict=True)
        match = SHARD.fullmatch(first.name)
        files = [first] if not match else [first.with_name(f"{match[1]}-{part:05d}-of-{match[3]}.gguf")
                                           for part in range(1, int(match[3]) + 1)]
        digests = [identity(path)["sha256"] for path in files]
        require(all(item["gguf_sha256"] == digests for item in sources.values()),
                "--source-gguf differs from the source checkpoint pinned in the recipe")
        pins["source_gguf"] = {"path": str(first), "sha256": digests, "tiers": sorted(sources)}
    return pins


def build(args):
    require(sys.platform == "linux", "model builds require Linux and the pinned ROCm tools")
    recipe, lock, source = recipe_for(args.recipe)
    tiers = selected_tiers(recipe, args.tier)
    root = args.work_dir.resolve()
    require(not any((path / ".git").exists() for path in (root, *root.parents)),
            "place the job directory outside Git")
    require(not (args.offline and args.aria2) and (args.aria2 or (args.rate_limit == "0" and not args.scratch)),
            "aria2, rate limit and scratch settings apply only to online checkpoint staging")
    converter = args.converter.resolve(strict=True)
    default_layout, layouts = kv_layouts(args, tiers)
    require(default_layout is not None or len(layouts) == len(tiers) or not recipe.get("requires_kv_layout"),
            "provide measured KV geometry for each selected tier")
    layout_inputs = layout_identities(default_layout, layouts)
    env, settings = controlled_env(args)
    require(args.calibration != "partial" or
            all(recipe["variants"][str(tier)].get("calibration") != "pooled" for tier in tiers),
            "selected recipe requires physical pooled reference calibration")
    tool_hashes = {}
    for tool in TOOLS:
        executable = shutil.which(tool)
        require(executable is not None, f"{tool} must be on PATH")
        tool_hashes[tool] = identity(Path(executable).resolve())
    rounds = read_json(CALIBRATION_PATH)["rounds"]
    inputs = {"recipe": recipe, "tiers": tiers, "source": {key: source[key] for key in ("repo", "revision", "license")},
              "checkpoint_lock": identity(LOCK_PATH), "calibration_lock": identity(CALIBRATION_PATH),
              "converter_revision": lock["converter_revision"],
              "converter": converter_identity(converter, lock["converter_revision"]),
              "tools": tool_hashes, "calibration": settings,
              **layout_inputs,
              "corpus": identity(args.corpus.resolve(strict=True)) if args.corpus else {"rounds": rounds},
              "scripts": {name: identity(ASSETS / name) for name in
                          ("bin/calibrate.sh", "catalog/pipeline.py", "catalog/generate_calibration.py",
                            "catalog/checkpoint.py", "catalog/reference_receipt.py", "catalog/gguf.py")},
              "tier_inputs": {str(tier): {"template": identity(ASSETS / "configs" / f"{tier}-node.json"),
                                         "rules": identity(rules_for(recipe["variants"][str(tier)]))
                                         if "rules" in recipe["variants"][str(tier)] else None} for tier in tiers}}
    pins = search_pins(args, recipe, tiers)
    if pins:
        inputs["search_pins"] = pins
    with job_lock(root):
        lock_file = root / "inputs.json"
        if lock_file.exists():
            require(read_json(lock_file) == inputs, "build inputs changed; use a new job directory")
        else:
            staged = sum(item["bytes"] for item in source["files"]
                         if (root / "source" / item["path"]).is_file() and
                         (root / "source" / item["path"]).stat().st_size == item["bytes"])
            free_space(root, estimate(recipe, source, tiers)["fresh_job_free_bytes"] - 20 * GIB - staged,
                       "fresh job")
            save_json(lock_file, inputs)
        if (root / RECEIPT).is_file():
            return verify(root, tiers)
        # Use an already staged snapshot if supplied in the job; the lock verifies every byte.
        source_receipt = root / "source-receipt.json"
        action = "verify" if args.offline else "stage"
        checkpoint_args = [action, recipe["model"], root / "source"]
        if args.aria2:
            checkpoint_args += ["--aria2", "--rate-limit", args.rate_limit]
            if args.scratch:
                checkpoint_args += ["--scratch", args.scratch]
        facts = read_output(run_script("catalog/checkpoint.py", *checkpoint_args, capture=True))
        save_json(source_receipt, facts)
        env["HALO_SOURCE_RECEIPT"] = str(source_receipt)
        reference = convert(root, converter, recipe, facts)
        corpus = args.corpus.resolve(strict=True) if args.corpus else root / "corpus.txt"
        if not args.corpus:
            temporary = root / ".corpus.partial"
            temporary.unlink(missing_ok=True)
            run_script("catalog/generate_calibration.py", temporary, "--rounds", rounds)
            if corpus.exists():
                require(identity(corpus) == identity(temporary), "generated calibration corpus changed")
                temporary.unlink()
            else:
                temporary.rename(corpus)
        if args.corpus:
            require(identity(corpus) == inputs["corpus"], "calibration corpus changed")
        candidates = {}
        for tier in tiers:
            layout = layouts.get(tier, default_layout)
            native_dry_run = recipe["variants"][str(tier)].get("native_dry_run", False)
            tier_env, tier_reference = dict(env), reference
            if str(tier) in pins.get("imatrix", {}).get("tiers", ()):
                tier_env.update(HALO_IMATRIX_FILE=pins["imatrix"]["path"], HALO_IMATRIX_SHA256=pins["imatrix"]["sha256"])
            if str(tier) in pins.get("source_gguf", {}).get("tiers", ()):
                tier_reference = Path(pins["source_gguf"]["path"])
            planned = native_plan(recipe, tier, layout, tier_reference, native_dry_run=native_dry_run)
            require(planned["status"] == "planned" and planned["variants"][0]["status"] == "planned",
                    planned.get("reason", f"recipe does not fit tier {tier}"))
            result = run_script("catalog/pipeline.py", tier_reference, root / "quantization" / str(tier),
                                *native_args(recipe, tier, layout, native_dry_run=native_dry_run), "--corpus", corpus,
                                "--shared-matrix-dir", root / "imatrix", env=tier_env, capture=True)
            model = f"{recipe['model']}-{tier}node"
            require(read_output(result)["status"] == "candidate", f"tier {tier}: quantization did not finish")
            candidates[str(tier)] = inspect_candidate(root, tier, model)
        require(converter_identity(converter, lock["converter_revision"]) == inputs["converter"] and
                layout_identities(default_layout, layouts) == layout_inputs,
                "conversion source or KV layout changed during the build")
        receipt = {"schema": 1, "inputs": inputs, "corpus": identity(corpus),
                   "reference": read_json(reference.parent / "receipt.json")["files"], "variants": candidates}
        save_json(root / RECEIPT, receipt)
        return receipt
