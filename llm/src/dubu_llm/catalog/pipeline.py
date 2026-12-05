#!/usr/bin/env python3
"""Plan and validate native GGUF quantization for UMA catalog tiers."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

from dubu_llm.common import ASSETS as ROOT
from dubu_llm.catalog.gguf import (  # noqa: E402
    BLOCKS, GGUF, GIB, KV_CACHE_TYPES, LAZY_ARCHITECTURES, LAZY_TABLE, MODEL_ID, SUB_Q3_TYPES,
    aligned, digest_file, generation_split_gib, inspect_model, kv_bytes, require, require_request_timeout,
    resident_model_bytes, row_size, validate,
)
from dubu_llm.catalog.generate_calibration import records  # noqa: E402
from dubu_llm.catalog.reference_receipt import LOCK, inventory, load_receipt, reference_shards, validate_reference_geometry  # noqa: E402


@dataclass(frozen=True)
class Recipe:
    name: str
    base_type: int


RECIPES = (
    Recipe("Q8_0", 8),
    Recipe("Q6_K", 14),
    Recipe("Q5_K_M", 13),
    Recipe("Q4_K_M", 12),
    Recipe("Q4_K_S", 12),
    Recipe("IQ4_NL", 20),
    Recipe("Q3_K_M", 11),
    Recipe("IQ3_XXS", 18),
    Recipe("Q2_K_S", 10),
)
TIER_GIB = {1: 110, 2: 220, 4: 440}
F8_E4M3 = 43
MINIMAX_DOWN_PROJECTION = re.compile(r"blk\.(\d+)\.ffn_down(?:_exps|_shexp)?\.weight")
NATIVE_QUANT_SIZE = re.compile(
    r"^llama_model_quantize_impl: quant size\s*=\s*(\d+\.\d{2}) MiB\s*\(\s*(\d+\.\d+) BPW\)", re.M,
)
NATIVE_LOOKUP_SIZE = re.compile(
    rf"^\[\s*\d+/\d+\]\s+{re.escape(LAZY_TABLE)}\s+- .*?, size = (\d+\.\d{{2}}) MiB"
    r"(?: -> (\d+\.\d{2}) MiB \([^)]+\))?[ \t]*$", re.M,
)


def profile_for(model_id, fields, context, slots, cache, layout):
    arch = fields["general.architecture"]
    maximum = fields[f"{arch}.context_length"]
    selected = maximum if context is None else context
    require(type(selected) is int and 256 <= selected <= maximum and selected % 256 == 0,
            "context must be a multiple of 256 within the model limit")
    require(1 <= slots <= 32, "slots must be between 1 and 32")
    profile = {"id": model_id, "kind": "generation", "context": selected, "slots": slots, "cache": cache}
    if layout is not None:
        if isinstance(layout, dict):
            require((selected, slots, cache) == (layout["context"], layout["slots"], layout["cache"]),
                    "KV receipt context, slots and cache must match this run")
            layout = layout["kv_layout"]
        profile["kv_layout"] = layout
    profile["kv_bytes"] = kv_bytes(profile, fields)
    return profile


def estimate(tensors, recipe, lazy, *, fields=None):
    total = elements = lazy_bytes = 0
    minimax_q3_layers = 0
    if fields and fields.get("general.architecture") == "minimax-m3" and recipe.name == "Q3_K_M":
        minimax_q3_layers = fields["minimax-m3.block_count"]
    for name, (shape, _) in tensors.items():
        columns, *outer = shape
        rows = 1
        for dimension in outer:
            rows *= dimension
        kind = recipe.base_type
        if len(shape) == 1 or name.endswith((".bias", ".ffn_gate_inp.weight")):
            kind = 0
        elif name in {"token_embd.weight", "output.weight"}:
            kind = 8
        elif minimax_q3_layers and (down := MINIMAX_DOWN_PROJECTION.fullmatch(name)):
            # The pinned native Q3_K_M selector gives FFN down projections
            # Q5_K in the first sixteenth of layers and Q4_K thereafter.
            kind = 13 if int(down[1]) < minimax_q3_layers // 16 else 12
        if columns % BLOCKS[kind][0]:
            kind = 8 if columns % 32 == 0 else 1
        size = row_size(columns, kind) * rows
        total += aligned(size, 32)
        elements += columns * rows
        if lazy and name == LAZY_TABLE:
            lazy_bytes = size
    return {"estimated_resident_bytes": total - lazy_bytes, "estimated_bpw": total * 8 / max(1, elements)}


def estimate_native(first, recipe, lazy, rules, allow_requantize, pure=False):
    command = ["llama-quantize.bin", "--dry-run"]
    if pure:
        command.append("--pure")
    if len(reference_shards(first)) > 1:
        command.append("--keep-split")
    if allow_requantize:
        command.append("--allow-requantize")
    if rules is not None:
        command += ["--tensor-type-file", str(rules)]
    result = subprocess.run([*command, str(first), recipe.name], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", timeout=120, check=True)
    sizes = NATIVE_QUANT_SIZE.findall(result.stdout)
    require(len(sizes) == 1, "native quantizer did not report one payload size")
    size, bpw = sizes[0]
    # The pinned tool prints two decimal places. Round the total up and the
    # lookup deduction down. Finalization still verifies the complete GGUFs.
    mib = 1024 ** 2
    precision = Decimal("0.01")
    total = int((Decimal(size) + precision) * mib) + 1
    lookup = 0
    if lazy:
        rows = NATIVE_LOOKUP_SIZE.findall(result.stdout)
        require(len(rows) == 1, "native quantizer did not report one lazy lookup size")
        original_size, output_size = rows[0]
        lookup = int(max(0, Decimal(output_size or original_size) - precision) * mib)
        require(0 < lookup < total, "invalid native lazy lookup size")
    return {"estimated_resident_bytes": total - lookup, "estimated_bpw": float(bpw),
            "size_source": "native-dry-run"}


def tier_settings(nodes, generation_only, node_gib_list=None):
    template = json.loads((ROOT / "configs" / f"{nodes}-node.json").read_text(encoding="utf-8"))
    reserves = template["reserve_gib"]
    embeddings = [m for m in template["models"] if m["kind"] == "embedding"]
    if generation_only:
        embeddings = []
    default_bytes = sum(resident_model_bytes(m) + m["kv_bytes"] for m in embeddings if not m.get("optional"))
    capacities = [TIER_GIB[nodes] // nodes] * nodes if node_gib_list is None else node_gib_list
    return reserves, embeddings, generation_split_gib(capacities, reserves, default_bytes)


def prepare(first, model_id, *, nodes, context, slots, cache, layout, generation_only, lazy,
            recipe_name=None, target_gib=None, conversion_lock=None, node_gib_list=None,
            native_dry_run=False, rules=None, allow_requantize=False, pure=False, placement=None,
            request_timeout_seconds=None, load_mode=None):
    require(MODEL_ID.fullmatch(f"{model_id}-2node"), "invalid model ID")
    require(not native_dry_run or recipe_name is not None, "native dry-run sizing requires a fixed recipe")
    require(node_gib_list is None or len(nodes) == 1, "a measured GTT list requires a single node tier")
    splits = {tier: tier_settings(tier, generation_only, node_gib_list)[2] for tier in nodes}
    if target_gib is not None:
        require(recipe_name is None and type(target_gib) is int and 1 <= target_gib <= max(TIER_GIB.values()),
                "invalid solver target or conflicting recipe")
    recipes = [recipe for recipe in RECIPES if recipe_name in (None, recipe.name)]
    require(recipes, "unknown quantization recipe")
    fields, tensors, input_bytes = inventory(first)
    arch = fields["general.architecture"]
    if arch == "minimax-m3":
        require(target_gib is None, "MiniMax size planning requires a Q3-or-higher recipe")
        recipes = [recipe for recipe in recipes if recipe.base_type not in SUB_Q3_TYPES]
        require(recipes, "MiniMax weights must use Q3 or higher")
    if conversion_lock is not None:
        validate_reference_geometry(model_id, conversion_lock, fields, tensors)
    require(not lazy or arch in LAZY_ARCHITECTURES and LAZY_TABLE in tensors,
            "lazy lookup requires a supported architecture and a lookup tensor")
    maximum = fields.get(f"{arch}.context_length")
    layers = fields.get(f"{arch}.block_count")
    output = {"model_id": model_id, "architecture": arch, "input_bytes": input_bytes,
              "native_max_context": maximum,
              # Some converters retain the source file type after expanding its weights.
              "requires_requantize": any(BLOCKS[kind][0] > 1 or kind == F8_E4M3
                                         for _, kind in tensors.values())}
    if type(maximum) is not int or maximum < 256 or type(layers) is not int or layers < 1:
        return {**output, "status": "incompatible-reference", "variants": [],
                "reason": "GGUF is missing the native context or layer count metadata"}, fields, None
    try:
        profile = profile_for(model_id, fields, context, slots, cache, layout)
    except ValueError as exc:
        if layout is not None or "require explicit KV geometry" not in str(exc):
            raise
        return {**output, "status": "requires-kv-layout", "reason": str(exc), "variants": []}, fields, None
    if placement is not None:
        require(placement in ("head", "pooled"), "invalid generation placement")
        profile["placement"] = placement
    if request_timeout_seconds is not None:
        profile["request_timeout_seconds"] = require_request_timeout(request_timeout_seconds)
    if load_mode is not None:
        require(load_mode in ("none", "dio"), "load_mode must be none or dio on a generation profile")
        profile["load_mode"] = load_mode
    estimates = []
    if native_dry_run:
        require(allow_requantize or not output["requires_requantize"],
                "native dry-run sizing of a quantized reference requires --allow-requantize")
        estimates = [{"recipe": recipes[0].name, **estimate_native(first, recipes[0], lazy, rules, allow_requantize, pure)}]
    elif target_gib is None:
        estimates = [{"recipe": recipe.name, **estimate(tensors, recipe, lazy, fields=fields)} for recipe in recipes]
    variants = []
    for tier, split in splits.items():
        budget = split[0] if placement == "head" else sum(split)
        limit = max(0, budget * GIB - profile["kv_bytes"])
        variant = {"id": f"{model_id}-{tier}node", "nodes": tier, "available_weight_bytes": limit}
        if node_gib_list is not None:
            variant.update(node_gib_list=list(node_gib_list), generation_split_gib=split)
        if target_gib is None:
            selection = next((item for item in estimates if item["estimated_resident_bytes"] <= limit), None)
        else:
            target_bytes = target_gib * GIB
            variant["target_artifact_bytes"] = target_bytes
            selection = {"recipe": "solver"} if target_bytes <= limit else None
        variants.append({**variant, "estimate": selection, "status": "planned" if selection else "infeasible"})
    settings = ("context", "slots", "cache", "kv_bytes", "placement", "request_timeout_seconds", "load_mode")
    return {**output, "status": "planned", "variants": variants,
            **{key: profile[key] for key in settings if key in profile}}, fields, profile


def quant_basename(directory, variant, recipe):
    name = f"{variant}-{recipe}"
    options = directory / "calibration-options.txt"
    if not options.exists():
        return name
    # calibrate.sh writes input, corpus, and the two tools before the basename.
    # It still verifies the complete option lock before reusing any output.
    locked = shlex.split(options.read_text(encoding="utf-8"))
    require(len(locked) >= 7 and locked[4] in (variant, name),
            "unexpected locked artifact name; use a fresh work directory")
    return locked[4]


def quantize(first, output_dir, name, recipe, limit, corpus, lazy, allow_requantize, *,
             target_gib=None, rules=None, shared_matrix_dir=None, conversion=None, disk_gib=None, pure=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    if not corpus.exists():
        with corpus.open("x", encoding="utf-8", newline="\n") as handle:
            for index in range(64):
                handle.write("\n".join(records(index)) + "\n")
    env = {**os.environ, "DUBU_QUANT_BASENAME": name, "DUBU_QUANT_TYPE": recipe,
           "DUBU_CALIBRATION_LAZY_TABLE": str(int(lazy)),
           "DUBU_QUANT_PURE": str(int(pure)),
           "DUBU_ALLOW_REQUANTIZE": str(int(allow_requantize))}
    env.pop("DUBU_QUANT_RULES_FILE", None)
    env.pop("DUBU_SHARED_IMATRIX_DIR", None)
    env.pop("DUBU_CALIBRATION_ONLY", None)
    env.pop("DUBU_CONVERSION_RECEIPT", None)
    env.pop("DUBU_CONVERSION_RECEIPT_SHA256", None)
    env.pop("DUBU_CONVERSION_SHARDS_SHA256", None)
    if rules is not None:
        env["DUBU_QUANT_RULES_FILE"] = str(rules)
    if shared_matrix_dir is not None:
        env["DUBU_SHARED_IMATRIX_DIR"] = str(shared_matrix_dir)
    if conversion is not None:
        env.update(DUBU_CONVERSION_RECEIPT=str(conversion.path), DUBU_CONVERSION_RECEIPT_SHA256=conversion.sha256,
                   DUBU_CONVERSION_SHARDS_SHA256=" ".join(conversion.reference_hashes))
    # Resident capacity can exclude the lazy tensor, so reserve at least the
    # full source size on disk for a lazy job.
    if target_gib is None:
        disk_bytes = max(limit, inventory(first)[2]) if lazy else limit
        budget_gib = max(1, aligned(disk_bytes, GIB) // GIB)
        if disk_gib is not None:
            budget_gib = disk_gib
    else:
        budget_gib = target_gib
    subprocess.run(["bash", str(ROOT / "bin" / "calibrate.sh"), str(first), str(corpus),
                    str(budget_gib), str(output_dir)], env=env, check=True, stdout=sys.stderr)
    shards = sorted(output_dir.glob(f"{name}-*-of-*.gguf"))
    files = shards or [output_dir / f"{name}.gguf"]
    inventory(files[0])
    return files


def finalize(variant, profile, files, *, generation_only, lazy):
    target = variant.get("target_artifact_bytes")
    if target is not None:
        require(sum(path.stat().st_size for path in files) <= target, "actual output exceeds the solver target")
    entry = dict(profile, id=variant["id"], files=[
        {"path": f"weights/{variant['id']}/{path.name}", "bytes": path.stat().st_size, "sha256": digest_file(path)}
        for path in files
    ])
    if lazy:
        for path in files:
            with path.open("rb") as stream:
                size = GGUF(stream, path.stat().st_size).tensor_sizes.get(LAZY_TABLE)
            if size is not None:
                entry.update(lazy_table=True, lazy_table_bytes=size)
                break
        require(entry.get("lazy_table"), "quantized output is missing the lazy lookup tensor")
    entry["kv_bytes"] = inspect_model(entry, files[0].parent, verify_hash=False)
    reserves, embeddings, split = tier_settings(variant["nodes"], generation_only, variant.get("node_gib_list"))
    budget = split[0] if entry.get("placement") == "head" else sum(split)
    require(entry["kv_bytes"] + resident_model_bytes(entry) <= budget * GIB,
            "actual output exceeds the tier memory budget")
    manifest = validate({
        "schema": 1, "nodes": variant["nodes"], "status": "candidate",
        "reserve_gib": reserves, "models": [entry, *embeddings],
    }, variant["nodes"], allow_candidate=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--nodes", default="1,2", help="comma-separated tier sizes from 1, 2, and 4")
    parser.add_argument("--node-gib-list", help="head-first measured GTT GiB for a single selected tier")
    parser.add_argument("--context", type=int)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--cache", choices=KV_CACHE_TYPES, default="q8_0")
    parser.add_argument("--placement", choices=("head", "pooled"), help="admit weights against the head or pool")
    parser.add_argument("--load-mode", choices=("none", "dio"), help="model loading mode for a generation candidate")
    parser.add_argument("--request-timeout-seconds", type=int, help="measured generation response idle budget")
    parser.add_argument("--kv-layout", type=Path, help="backend-verified KV layout or profile at the requested settings")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--conversion-receipt", type=Path, help="bind the reference shards to a locked publisher conversion")
    parser.add_argument("--generation-only", action="store_true")
    parser.add_argument("--reasoning", choices=("off", "on", "auto"))
    parser.add_argument("--disk-gib", type=int, help="disk admission target for fixed recipes")
    parser.add_argument("--shared-matrix-dir", type=Path, help="private verified importance matrix cache")
    parser.add_argument("--lazy-table", action="store_true", help="use only after native lazy placement is verified")
    parser.add_argument("--pure", action="store_true", help="disable automatic tensor-type mixing")
    parser.add_argument("--allow-requantize", action="store_true")
    quantization = parser.add_mutually_exclusive_group()
    quantization.add_argument("--recipe", choices=[recipe.name for recipe in RECIPES],
                              help="select a specific recipe for a matched comparison")
    quantization.add_argument("--target-gib", type=int, help="solve for a maximum total artifact size in GiB")
    parser.add_argument("--rules-file", type=Path, help="native tensor rules for an explicit recipe or solver target")
    parser.add_argument("--native-dry-run", action="store_true",
                        help="size a fixed recipe with the native quantizer, including its tensor rules")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    try:
        nodes = tuple(dict.fromkeys(int(value) for value in args.nodes.split(",")))
        require(nodes and all(node in TIER_GIB for node in nodes), "supported tier sizes are 1, 2, and 4")
        node_gib_list = (tuple(int(value) for value in args.node_gib_list.split(","))
                         if args.node_gib_list is not None else None)
        rules = args.rules_file.resolve(strict=True) if args.rules_file else None
        require(rules is None or args.recipe is not None or args.target_gib is not None,
                "tensor rules require an explicit recipe or solver target")
        rules_sha256 = digest_file(rules) if rules else None
        layout = json.loads(args.kv_layout.read_text(encoding="utf-8")) if args.kv_layout else None
        first, root = args.reference.resolve(), args.work_dir.resolve()
        conversion = lock = None
        if args.conversion_receipt is not None:
            lock = json.loads(LOCK.read_text(encoding="utf-8"))
            conversion = load_receipt(args.conversion_receipt.resolve(strict=True), first, args.model_id, lock)
        plan, _, profile = prepare(first, args.model_id, nodes=nodes, context=args.context, slots=args.slots,
                                   cache=args.cache, layout=layout, generation_only=args.generation_only,
                                   lazy=args.lazy_table, recipe_name=args.recipe, target_gib=args.target_gib,
                                   conversion_lock=lock, node_gib_list=node_gib_list,
                                   native_dry_run=args.native_dry_run, rules=rules,
                                   allow_requantize=args.allow_requantize, pure=args.pure, placement=args.placement,
                                   request_timeout_seconds=args.request_timeout_seconds, load_mode=args.load_mode)
        if args.pure:
            plan["pure"] = True
        if rules_sha256 is not None:
            require(digest_file(rules) == rules_sha256, "tensor rules changed during planning")
            plan["rules_sha256"] = rules_sha256
        if conversion is not None:
            plan["conversion_receipt_sha256"] = conversion.sha256
        if args.plan_only:
            print(json.dumps(plan, indent=2))
            return
        require(profile is not None, plan.get("reason", "KV layout unavailable"))
        require(args.disk_gib is None or 1 <= args.disk_gib <= 440, "invalid disk admission target")
        if args.reasoning is not None:
            profile["reasoning"] = args.reasoning
        require(args.allow_requantize or not plan["requires_requantize"],
                "use an F32, F16 or BF16 reference or explicitly permit requantization")
        root.mkdir(parents=True, exist_ok=True)
        corpus = args.corpus.resolve() if args.corpus else root / "corpus.txt"
        failed = False
        shared_matrix = tempfile.TemporaryDirectory(prefix=".imatrix-", dir=root) if len(nodes) > 1 else nullcontext()
        if args.shared_matrix_dir is not None:
            args.shared_matrix_dir.mkdir(parents=True, exist_ok=True)
            shared_matrix = nullcontext(str(args.shared_matrix_dir.resolve()))
        with shared_matrix as shared_matrix_dir:
            for variant in plan["variants"]:
                selection = variant["estimate"]
                if selection is None:
                    failed = True
                    continue
                directory = root / variant["id"]
                try:
                    basename = quant_basename(directory, variant["id"], selection["recipe"])
                    files = quantize(first, directory, basename, selection["recipe"],
                                     variant["available_weight_bytes"], corpus, args.lazy_table,
                                     args.allow_requantize, target_gib=args.target_gib, rules=rules,
                                     shared_matrix_dir=shared_matrix_dir, conversion=conversion,
                                     disk_gib=args.disk_gib, pure=args.pure)
                    require(rules is None or digest_file(rules) == rules_sha256, "tensor rules changed during quantization")
                    require(conversion is None or digest_file(conversion.path) == conversion.sha256,
                            "conversion receipt changed during quantization")
                    manifest = finalize(variant, profile, files, generation_only=args.generation_only, lazy=args.lazy_table)
                    path = directory / "manifest.json"
                    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                    variant.update(status="candidate", manifest=str(path))
                except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                    variant.update(status="failed", reason=str(exc))
                    failed = True
        receipt = json.dumps({**plan, "status": "failed" if failed else "candidate"}, indent=2) + "\n"
        (root / "pipeline-receipt.json").write_text(receipt, encoding="utf-8")
        print(receipt, end="")
        return int(failed)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"optimize-model: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
