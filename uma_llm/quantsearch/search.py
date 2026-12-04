"""Coordinate a multi-fidelity recipe search in a shared store.

Phases (each enqueues trials; workers on any node run them):

1. setup        KLD base logits per eval corpus, imatrices, reference evaluation
1b. screen      every (source checkpoint x calibration) pair quantizes the anchor and the
                reference replicas; the best pair becomes primary for the later phases
2. seed         uniform palette types, exact replicas of each reference's type mix,
                and the model's existing catalog rules
3. sensitivity  one group at a time raised or lowered from an all-anchor recipe
4. allocate     knapsack over the fitted sensitivity table at every size-grid point
5. refine       surrogate-guided generations: refit a group-additive KLD model on every
                receipt, split the most sensitive bands, then try knapsack plans on the
                refit costs, byte-neutral swaps around the front and a few mutations
6. calibration  the best recipes rebuilt with each alternate calibration corpus
6b. mid         optional middle-fidelity re-score of the best candidates
7. final        full-fidelity KLD and speed for the front, the replicas and all references

``advance`` is idempotent: run it repeatedly (or with ``--watch``) until it
reports ``complete``.
"""

import math
from pathlib import Path
import random
import re
import shutil
import time

from ..common import ASSETS, identity, object_digest, read_json, require, run_script, save_json
from . import allocator, corpora, evaluate, ggml, pareto, spec as specs, surrogate, taxonomy
from .queue import Queue, trial_id
from .worker import evaluation_corpora, state as load_state

GIB = 1024 ** 3
# Full-coverage rules make the ftype irrelevant for quantizable tensors; pick
# a recipe-compatible ftype so promotion maps onto the shipped recipe schema.
RECIPE_FTYPE = {"q8_0": "Q8_0", "q6_k": "Q6_K", "q5_k": "Q5_K_M", "q4_k": "Q4_K_M",
                "iq4_nl": "IQ4_NL", "q3_k": "Q3_K_M", "q2_k": "Q2_K_S"}
FRONT_SIZE = 6
GENERATION = 8
STALL_GENERATIONS = 2


def anchor_type(palette):
    if "q4_k" in palette:
        return "q4_k"
    return min(palette, key=lambda name: abs(ggml.bits_per_weight(name) - 4.5))


def base_ftype(anchor):
    return RECIPE_FTYPE.get(anchor, "Q4_K_M")


def nearest(types, wanted):
    if wanted in types:
        return wanted
    return min(types, key=lambda name: abs(ggml.bits_per_weight(name) - ggml.bits_per_weight(wanted)))


def parse_pairs(values, what):
    result = {}
    for value in values or []:
        key, sep, path = value.partition("=")
        require(sep and re.fullmatch(r"[a-z0-9-]+", key) and key not in result, f"invalid {what} {value!r}")
        result[key] = path
    return result


def load_groups(store, spec):
    data = read_json(Path(store) / "groups.json")
    groups = [taxonomy.Group(item["id"], item["role"], tuple(item["layers"]), item["tensors"],
                             tuple(item["types"]), item["elements"]) for item in data["groups"]]
    shapes = {name: shape for name, shape in data["shapes"].items()}
    return groups, shapes, data["fixed_bytes"]


def load_lineage(store):
    """Adaptive-split history: ``(parents {child: parent}, retired {parent: elements})``."""
    data = read_json(Path(store) / "groups.json")
    return data.get("parents", {}), data.get("retired", {})


def save_groups(store, groups, *, shapes, fixed_bytes, architecture, parents=None, retired=None, version=1,
                split_prior=None):
    save_json(Path(store) / "groups.json", {
        "architecture": architecture, "fixed_bytes": fixed_bytes, "shapes": shapes, "version": version,
        "parents": parents or {}, "retired": retired or {}, "split_prior": split_prior or {},
        "groups": [{"id": g.id, "role": g.role, "layers": list(g.layers), "tensors": g.tensors,
                    "types": list(g.types), "elements": g.elements} for g in groups]})


def prepare_corpora(args, spec, store, registry, template):
    """Materialize held-out evaluation and calibration text and prove they share no documents."""
    corpora_dir = store / "corpora"
    corpora_dir.mkdir(exist_ok=True)
    source_root = (getattr(args, "corpora", None) or store / "corpora-src")
    supplied = parse_pairs(args.corpus, "--corpus")
    eval_corpora, eval_names = {}, []
    tokens = spec["eval"]["tokens"]
    holdout_names = spec["eval"].get("holdout_corpora", [])
    for name in [*spec["eval"]["corpora"], *holdout_names]:
        source = supplied.get(name)
        output = corpora_dir / f"eval-{name}.txt"
        if source is not None and source.startswith("generated:"):
            variant = source.split(":", 1)[1]
            require(variant in registry and registry[variant]["kind"] == "generated", f"unknown generated corpus {variant}")
            eval_corpora[name] = corpora.materialize_eval(variant, registry[variant], source_root, output, tokens)
            eval_names.append(variant)
        elif source is not None:
            eval_corpora[name] = corpora.local_eval(source, corpora_dir / f"eval-{name}.keys")
            eval_names.append(name)
        else:
            require(name in registry, f"pass --corpus {name}=PATH (it is not in catalog/corpora-lock.json)")
            eval_corpora[name] = corpora.materialize_eval(name, registry[name], source_root, output, tokens, template)
            eval_names.append(name)
    corpora.require_unbiased(eval_names, [n for c in spec["calibration"] for n in c["corpora"]], registry)
    calibration_corpora = {}
    for calibration in spec["calibration"]:
        manifest = corpora.materialize_calibration(calibration, registry, source_root,
                                                   corpora_dir / f"calibration-{calibration['id']}.txt", template)
        calibration_corpora[calibration["id"]] = {**manifest, "ctx": calibration["ctx"], "chunks": calibration["chunks"]}
    corpora.require_disjoint(eval_corpora, calibration_corpora)
    holdout_corpora = {name: eval_corpora.pop(name) for name in holdout_names}
    corpora.require_disjoint(holdout_corpora, eval_corpora, other_role="search evaluation")
    return eval_corpora, holdout_corpora, calibration_corpora


def init(args):
    """Create a search store: probe the reference, build groups, enqueue setup and seeds."""
    spec = specs.load(args.spec)
    store = args.store.resolve()
    require(not (store / "state.json").exists(), "store already initialized; run quant advance")
    store.mkdir(parents=True, exist_ok=True)
    queue = Queue(store)
    reference = args.reference.resolve(strict=True)
    recipe = read_json(ASSETS / "recipes" / f"{spec['recipe']}.json")
    checkpoint = read_json(ASSETS / "catalog/checkpoint-lock.json")["models"].get(spec["recipe"], {})
    runner = evaluate.Runner()
    tools = evaluate.tool_identity()

    # 1. Corpora: held-out public text for scoring, pinned mixes for calibration, never overlapping.
    fields, tensors = taxonomy.read_inventory(reference)
    registry = corpora.registry()
    eval_corpora, holdout_corpora, calibration_corpora = prepare_corpora(
        args, spec, store, registry, fields.get("tokenizer.chat_template"))

    # 2. Alternative source checkpoints (for example QAT weights), converted to BF16 GGUF beforehand.
    sources = {specs.PRIMARY_SOURCE: {"path": str(reference)}}
    supplied_sources = parse_pairs(getattr(args, "source", None), "--source")
    wanted = {item["id"]: item for item in spec["sources"]}
    require(set(supplied_sources) == set(wanted),
            f"pass --source ID=GGUF for exactly the spec sources: {', '.join(sorted(wanted)) or 'none'}")
    for source_id, item in sorted(wanted.items()):
        path = Path(supplied_sources[source_id]).resolve(strict=True)
        sources[source_id] = {"path": str(path), "spec": item,
                              "identity": [identity(shard) for shard in taxonomy.shards(path)]}

    # 3. References must already be fetched (quant fetch-refs) and match their locks.
    refs = {}
    for item in spec["references"]:
        root = (args.references or store / "references") / item["id"]
        files = [root / entry["path"] for entry in item["files"]]
        for path, entry in zip(files, item["files"]):
            require(path.is_file(), f"{item['id']}: missing {entry['path']}")
            observed = identity(path.resolve(strict=True))
            require(observed == {key: entry[key] for key in ("bytes", "sha256")},
                    f"{item['id']}: {entry['path']} differs from its size or SHA-256 lock")
        if spec["model"] == "minimax-m3-1-flash":
            _, weights = taxonomy.read_inventory(files[0])
            require(all(kind not in ggml.SUB_Q3_TYPES for _, kind in weights.values()),
                    f"{item['id']}: MiniMax weights must use Q3 or higher")
        refs[item["id"]] = {"path": str(files[0]), "kind": item["kind"], "bytes": sum(e["bytes"] for e in item["files"])}
    scoring_reference = spec.get("scoring_reference")
    scoring = refs.pop(scoring_reference) if scoring_reference is not None else None
    if scoring is not None:
        expected = taxonomy.tokenizer_fingerprints(reference)
        observed = taxonomy.tokenizer_fingerprints(Path(scoring["path"]))
        require("tokenizer.ggml.tokens" in expected and all(expected.get(key) == observed.get(key) for key in (
            "tokenizer.ggml.tokens", "tokenizer.ggml.merges")), "scoring reference tokenizer differs from the quantization input")

    # 4. Probe the pinned quantizer for exactly which tensors it converts.
    probe = runner.dry_run(reference, "Q8_0", None, store / "probe" / "pure-dry-run.log", pure=True,
                           keep_split=len(taxonomy.shards(reference)) > 1,
                           allow_requantize=spec.get("allow_requantize", False))
    quantizable = taxonomy.quantizable_from_dry_run(probe)
    if spec.get("calibrate_on_scoring_reference"):
        _, scoring_tensors = taxonomy.read_inventory(Path(scoring["path"]))
        mismatched = sorted(name for name in quantizable if name not in scoring_tensors or
                            list(scoring_tensors[name][0]) != list(tensors[name][0]))
        require(not mismatched, f"scoring GGUF has incompatible calibration tensors: {mismatched[:3]}")
    for source_id, item in sources.items():
        if source_id != specs.PRIMARY_SOURCE:
            _, source_tensors = taxonomy.read_inventory(Path(item["path"]))
            mismatched = sorted(name for name in quantizable if name not in source_tensors or
                                list(source_tensors[name][0]) != list(tensors[name][0]))
            require(not mismatched, f"source {source_id} tensors differ from the BF16 reference: {mismatched[:3]}")
    # Architecture preset (spec "preset"): its groups apply only where they match a quantizable tensor.
    preset = specs.resolve_preset(spec, fields.get("general.architecture"), quantizable)
    if preset:
        own = {group["id"] for group in spec["groups"]}
        spec = specs.apply_preset(spec, preset)
        spec["groups"] = [group for group in spec["groups"] if group["id"] in own or
                          any(re.search(group["pattern"], name) for name in quantizable)]
    groups = taxonomy.classify(tensors, quantizable, spec)
    shapes = taxonomy.shapes_of(tensors)
    fixed_bytes = sum(ggml.tensor_bytes(shape, ggml.name_of(kind))[0] if ggml.name_of(kind) in ggml.TYPES else 0
                      for name, (shape, kind) in tensors.items() if name not in quantizable)
    save_groups(store, groups, shapes=shapes, fixed_bytes=fixed_bytes, architecture=fields.get("general.architecture"))

    # 5. Reference type mixes for replica seeds (only when tensor names line up).
    replicas = {}
    for ref_id, ref in refs.items():
        _, ref_tensors = taxonomy.read_inventory(Path(ref["path"]))
        if quantizable <= set(ref_tensors):
            try:
                replicas[ref_id] = taxonomy.exact_reference_lines(quantizable, ref_tensors)
            except ValueError as error:
                replicas[ref_id] = {"skipped": str(error)}
        else:
            replicas[ref_id] = {"skipped": "reference tensor names differ from the BF16 conversion"}

    imported = parse_pairs(args.imatrix, "--imatrix")
    # The digest (and the refinement seed) must not depend on where the spec file lives.
    state = {"schema": 1, "spec": spec, "spec_sha256": object_digest({k: v for k, v in spec.items() if k != "path"}),
             "reference": str(reference),
             "reference_identity": [identity(path) for path in taxonomy.shards(reference)] if args.hash_reference else None,
             "tools": tools, "cache": recipe["cache"], "quality_cache": recipe["cache"], "threads": args.threads,
             "eval_corpora": eval_corpora, "calibration_corpora": calibration_corpora,
             "references": refs, "replicas": replicas, "anchor": anchor_type(spec["type_palette"]),
             "sources": sources,
             "phases": {}, "created": time.time()}
    if "source_precision" in checkpoint:
        state["publisher_source_precision"] = checkpoint["source_precision"]
    if holdout_corpora:
        state["holdout_corpora"] = holdout_corpora
    if scoring is not None:
        state["scoring_reference"] = {"id": scoring_reference, **scoring}
    save_json(store / "state.json", state)

    nodes = spec["budget"]["nodes_per_trial"]
    bases = enqueue_bases(queue, state, "setup", "screen" if holdout_corpora else "full")
    matrices = {}
    for source_id, variant in pairs(state):
        key = pair_key(source_id, variant)
        target = store / "artifacts" / "imatrix" / f"{key}.imatrix"
        if variant in imported and source_id == specs.PRIMARY_SOURCE:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(imported[variant]).resolve(strict=True), target)
            matrices[key] = []
        else:
            payload = {"calibration": variant}
            if source_id != specs.PRIMARY_SOURCE:
                payload["source"] = source_id
            matrices[key] = [queue.add("imatrix", "setup", payload, nodes=nodes)]
    enqueue_references(queue, state, "setup", "screen", bases)
    if not holdout_corpora:
        enqueue_references(queue, state, "setup", "full", bases)
    state["setup"] = {"kld_base": bases, "imatrix": matrices}
    if len(pairs(state)) == 1:
        start_search(store, queue, state, groups, {"source": specs.PRIMARY_SOURCE,
                                                   "calibration": calibration_ids(state)[0]})
    else:
        enqueue_screen(store, queue, state, groups)
    save_json(store / "state.json", state)
    return {"store": str(store), "groups": len(groups), "quantizable": len(quantizable),
            "fixed_bytes": fixed_bytes, "queue": queue.summary()}


def calibration_ids(state):
    return [item["id"] for item in state["spec"]["calibration"]]


def primary_calibration(state):
    return state.get("primary", {}).get("calibration") or calibration_ids(state)[0]


def primary_source(state):
    return state.get("primary", {}).get("source") or specs.PRIMARY_SOURCE


def pairs(state):
    """Every (source, calibration) combination the search can quantize with."""
    sources = state.get("sources") or {specs.PRIMARY_SOURCE: {}}
    return [(source, calibration) for source in sources for calibration in calibration_ids(state)]


def pair_key(source, calibration):
    return calibration if source == specs.PRIMARY_SOURCE else f"{source}--{calibration}"


def enqueue_bases(queue, state, phase, fidelity):
    nodes = state["spec"]["budget"]["nodes_per_trial"]
    names = evaluation_corpora(state, fidelity)
    bases = [queue.add("kld-base", phase, {"corpus": corpus}, nodes=nodes) for corpus in names]
    long_ctx = state["spec"]["eval"]["long_ctx"]
    if fidelity == "full" and long_ctx:
        bases += [queue.add("kld-base", phase, {"corpus": corpus, "ctx": long_ctx["ctx"]}, nodes=nodes)
                  for corpus in names]
    return bases


def enqueue_references(queue, state, phase, fidelity, bases):
    nodes = state["spec"]["budget"]["nodes_per_trial"]
    for ref_id in state["references"]:
        queue.add("reference", phase, {"reference": ref_id, "fidelity": fidelity, "speed": True},
                  requires=bases, nodes=nodes)


def add_candidate(queue, state, groups, phase, assignment=None, *, rules=None, base=None, calibration=None,
                  source=None, fidelity="screen", speed=True, origin=None, keep=False):
    calibration = calibration or primary_calibration(state)
    source = source or primary_source(state)
    if assignment is not None:
        parents, _ = load_lineage(queue.root)
        # Assignments recorded before an adaptive split map onto the current groups.
        assignment = taxonomy.expand(assignment, parents) if parents else assignment
        rules = taxonomy.compact_lines(groups, assignment)
        base = base or base_ftype(state["anchor"])
    payload = {"rules": rules, "base": base, "assignment": assignment, "calibration": calibration,
               "fidelity": fidelity, "speed": speed, "keep": keep}
    if source != specs.PRIMARY_SOURCE:
        payload["source"] = source
    return enqueue_candidate(queue, state, phase, payload, {"origin": origin})


def enqueue_candidate(queue, state, phase, payload, meta, *, bases=None):
    calibration = payload["calibration"]
    source = payload.get("source", specs.PRIMARY_SOURCE)
    matrices = state["setup"]["imatrix"][pair_key(source, calibration)]
    requires = [*(state["setup"]["kld_base"] if bases is None else bases), *matrices]
    if state["spec"]["budget"].get("split_quantize"):
        # Each scorer owns one CPU artifact and can delete it after committing its receipt.
        recipe = {key: payload[key] for key in ("rules", "base", "calibration")}
        recipe["consumer"] = trial_id("candidate", payload)
        if "source" in payload:
            recipe["source"] = payload["source"]
        prepared = queue.add("quantize", phase, recipe, requires=matrices,
                             needs="cpu", meta={"origin": meta.get("origin")})
        requires, meta = [*requires, prepared], {**meta, "quantize": prepared, "split_quantize": True}
    return queue.add("candidate", phase, payload, requires=requires,
                     nodes=state["spec"]["budget"]["nodes_per_trial"], meta=meta)


def uniform(groups, kind):
    return {group.id: nearest(group.types, kind) for group in groups}


def enqueue_screen(store, queue, state, groups):
    """Probe every (source, calibration) pair with the anchor recipe and each reference replica."""
    anchor = uniform(groups, state["anchor"])
    for source, calibration in pairs(state):
        label = f"{source}/{calibration}"
        add_candidate(queue, state, groups, "screen", anchor, calibration=calibration, source=source, speed=False,
                      origin=f"screen:{label}:anchor")
        for ref_id, rules in state["replicas"].items():
            if isinstance(rules, str):
                add_candidate(queue, state, groups, "screen", rules=rules, base=base_ftype(state["anchor"]),
                              calibration=calibration, source=source, origin=f"replica:{ref_id}@{label}")


def screen_scores(queue):
    """Mean KLD ratio to the best pair, per probe recipe; lower is better."""
    table = {}
    for trial in queue.list("done"):
        if trial["kind"] != "candidate" or trial["phase"] != "screen":
            continue
        receipt = queue.receipt(trial["id"])
        origin = trial.get("meta", {}).get("origin") or ""
        if receipt is None:
            continue
        if origin.startswith("screen:"):
            label, probe = origin.split(":", 1)[1].rsplit(":", 1)
        else:
            probe, label = origin.split("@", 1)
        table.setdefault(probe, {})[label] = receipt["quality"]["kld"]
    scores = {}
    for probe, by_pair in table.items():
        best = min(by_pair.values())
        for label, kld in by_pair.items():
            scores.setdefault(label, []).append(kld / best if best > 0 else 1.0)
    return {label: sum(values) / len(values) for label, values in scores.items()}


def start_search(store, queue, state, groups, primary):
    state["primary"] = primary
    state["phases"]["primary"] = True
    enqueue_seeds(store, queue, state, groups)
    enqueue_sensitivity(store, queue, state, groups)


def enqueue_seeds(store, queue, state, groups):
    spec = state["spec"]
    for kind in spec["type_palette"]:
        add_candidate(queue, state, groups, "seed", uniform(groups, kind), origin=f"uniform:{kind}")
    for ref_id, rules in state["replicas"].items():
        if isinstance(rules, str):
            # Every calibration rebuilds each reference's exact mix: the gap-attribution baseline.
            for calibration in calibration_ids(state):
                suffix = "" if calibration == primary_calibration(state) else f"@{calibration}"
                add_candidate(queue, state, groups, "seed", rules=rules, base=base_ftype(state["anchor"]),
                              calibration=calibration, origin=f"replica:{ref_id}{suffix}")
    recipe = read_json(ASSETS / "recipes" / f"{spec['recipe']}.json")
    for tier, variant in recipe["variants"].items():
        if "rules" in variant and "quant" in variant:
            rules = (ASSETS / "catalog" / variant["rules"]).read_text(encoding="utf-8")
            add_candidate(queue, state, groups, "seed", rules=rules, base=variant["quant"],
                          origin=f"recipe:{spec['recipe']}:{tier}")


def enqueue_sensitivity(store, queue, state, groups):
    anchor = state["anchor"]
    base = uniform(groups, anchor)
    add_candidate(queue, state, groups, "sensitivity", base, speed=False, origin=f"anchor:{anchor}")
    for group in groups:
        for kind in state["spec"]["budget"]["sensitivity_types"]:
            if kind == base[group.id]:
                continue
            probe = {**base, group.id: kind}
            add_candidate(queue, state, groups, "sensitivity", probe, speed=False,
                          origin=f"sensitivity:{group.id}:{kind}")


def done_candidates(queue, fidelity=None, with_speed=None):
    result = []
    for trial in queue.list("done"):
        if trial["kind"] != "candidate":
            continue
        receipt = queue.receipt(trial["id"])
        if receipt is None or (fidelity and receipt["fidelity"] != fidelity):
            continue
        if with_speed is not None and ("speed" in receipt) != with_speed:
            continue
        result.append((trial, receipt))
    return result


def sensitivity_table(queue, state, groups):
    primary = (primary_source(state), primary_calibration(state))
    by_assignment = {}
    for trial, receipt in done_candidates(queue, "screen", with_speed=False):
        payload = trial["payload"]
        pair = (payload.get("source", specs.PRIMARY_SOURCE), payload["calibration"])
        if pair == primary and receipt.get("assignment"):
            by_assignment[object_digest(receipt["assignment"])] = receipt
    base = uniform(groups, state["anchor"])
    anchor = by_assignment.get(object_digest(base))
    require(anchor is not None, "the all-anchor sensitivity baseline has no receipt")
    measured = {}
    anchor_corpora = anchor.get("corpora", {})
    by_corpus = {name: {} for name in anchor_corpora}
    for group in groups:
        for kind in state["spec"]["budget"]["sensitivity_types"]:
            if kind == base[group.id]:
                continue
            receipt = by_assignment.get(object_digest({**base, group.id: kind}))
            if receipt is not None:
                measured.setdefault(group.id, {})[kind] = receipt["quality"]["kld"] - anchor["quality"]["kld"]
                for name, quality in receipt.get("corpora", {}).items():
                    if name in by_corpus:
                        by_corpus[name].setdefault(group.id, {})[kind] = quality["kld"] - anchor_corpora[name]["kld"]
    return anchor, measured, by_corpus


def efficiency_table(queue, state, groups):
    """Relative bytes-per-second per type from the uniform seeds: tps * bytes."""
    rates = {}
    for trial, receipt in done_candidates(queue, "screen", with_speed=True):
        origin = trial.get("meta", {}).get("origin") or ""
        if origin.startswith("uniform:"):
            tps, _ = evaluate.speed_of(receipt)
            rates[origin.split(":", 1)[1]] = tps * receipt["bytes"]
    anchor = rates.get(state["anchor"])
    if not anchor:
        return {}
    return {kind: rate / anchor for kind, rate in rates.items()}


def size_budgets(state):
    budgets = {int(size * GIB) for size in state["spec"]["size_grid_gib"]}
    for ref in state["references"].values():
        budgets.update({ref["bytes"], int(ref["bytes"] * 0.97)})
    return sorted(budgets)


def enqueue_allocation(store, queue, state, groups, shapes, fixed_bytes):
    anchor, measured, by_corpus = sensitivity_table(queue, state, groups)
    costs = allocator.fit_costs(groups, state["anchor"], measured)
    efficiency = efficiency_table(queue, state, groups)
    scale = max(anchor["quality"]["kld"], 1e-6)
    lambdas = [0.0, 0.05 * scale, 0.2 * scale]
    budgets = size_budgets(state)
    plans = allocator.frontier(groups, shapes, costs, budgets, fixed_bytes=fixed_bytes,
                               efficiency=efficiency, lambdas=lambdas)
    corpus_costs = {name: allocator.fit_costs(groups, state["anchor"], probes)
                    for name, probes in by_corpus.items() if probes}
    if len(corpus_costs) > 1:
        anchor_kld = {name: quality["kld"] for name, quality in anchor["corpora"].items()}
        targets = {"balanced-corpora": allocator.balanced_costs(corpus_costs, anchor_kld),
                   **{f"corpus={name}": table for name, table in corpus_costs.items()}}
        seen = {object_digest(plan["assignment"]) for plan in plans}
        for objective, table in targets.items():
            for plan in allocator.frontier(groups, shapes, table, budgets, fixed_bytes=fixed_bytes, lambdas=(0.0,)):
                digest = object_digest(plan["assignment"])
                if digest not in seen:
                    plans.append({**plan, "objective": objective})
                    seen.add(digest)
    save_json(Path(store) / "allocation.json", {"measured": measured, "costs": costs, "efficiency": efficiency,
                                                 "corpus_costs": corpus_costs,
                                                 "plans": plans})
    for plan in plans:
        objective = plan.get("objective") or format(plan["lambda"], ".3g")
        add_candidate(queue, state, groups, "allocate", plan["assignment"],
                      origin=f"allocate:{plan['budget_bytes']}:{objective}")
    return len(plans)


def points(queue, state, fidelity):
    candidates = [pareto.Point.from_receipt(trial["id"], receipt) for trial, receipt in
                  done_candidates(queue, fidelity, with_speed=True)]
    references = []
    for trial in queue.list("done"):
        if trial["kind"] == "reference" and trial["payload"]["fidelity"] == fidelity:
            receipt = queue.receipt(trial["id"])
            references.append(pareto.Point.from_receipt(trial["payload"]["reference"], receipt, kind="reference"))
    return candidates, references


def mutate(groups, assignment, rng, palette_order):
    child = dict(assignment)
    for group in rng.sample(groups, k=min(len(groups), rng.randint(1, 3))):
        order = [kind for kind in palette_order if kind in group.types]
        index = order.index(child[group.id]) if child[group.id] in order else 0
        step = rng.choice((-1, 1))
        child[group.id] = order[max(0, min(len(order) - 1, index + step))]
    return child


def surrogate_rows(queue, state, groups, parents):
    """(assignment over the current groups, KLD) for every primary-pair screen receipt."""
    primary = (primary_source(state), primary_calibration(state))
    ids = {group.id for group in groups}
    rows = []
    for trial, receipt in done_candidates(queue, "screen"):
        payload = trial["payload"]
        if not receipt.get("assignment") or \
                (payload.get("source", specs.PRIMARY_SOURCE), payload["calibration"]) != primary:
            continue
        expanded = taxonomy.expand(receipt["assignment"], parents)
        if set(expanded) == ids:
            rows.append((expanded, receipt["quality"]["kld"]))
    return rows


def fit_surrogate(store, queue, state, groups):
    allocation = read_json(Path(store) / "allocation.json")
    parents, retired = load_lineage(store)
    prior = surrogate.prior_sensitivity(groups, state["anchor"], allocation["measured"], parents, retired)
    # A split band starts from its share of the parent's fitted sensitivity.
    prior.update({gid: value for gid, value in read_json(Path(store) / "groups.json").get("split_prior", {}).items()
                  if gid in prior})
    rows = surrogate_rows(queue, state, groups, parents)
    strength = {gid: 1000.0 for gid in surrogate.unresolved(groups, rows, parents)}
    return surrogate.fit(groups, rows, state["anchor"], prior, strength=strength), parents


def split_groups(store, state, groups, shapes, fixed_bytes, model):
    """Halve the bands with the highest fitted KLD cost per byte (adaptive layer bands)."""
    adaptive = state["spec"]["layer_bands"].get("adaptive", {})
    room = min(adaptive.get("split_top", 0), adaptive.get("max_groups", 0) - len(groups))
    if room <= 0:
        return groups, []
    anchor = state["anchor"]

    def density(group):
        size = max(group.bytes_for(nearest(group.types, anchor), shapes), 1)
        return model.sensitivity[group.id] * model.effective[anchor] / size

    ranked = sorted((g for g in groups if len(g.layers) >= 2 and model.sensitivity[g.id] > 0),
                    key=lambda g: (-density(g), g.id))
    chosen = [g for g in ranked[:room] if taxonomy.split(g, shapes)]
    if not chosen:
        return groups, []
    data = read_json(Path(store) / "groups.json")
    parents, retired = data.get("parents", {}), data.get("retired", {})
    split_prior = data.get("split_prior", {})
    result = []
    for group in groups:
        if group in chosen:
            for child in taxonomy.split(group, shapes):
                parents[child.id] = group.id
                split_prior[child.id] = model.sensitivity[group.id] * child.elements / max(group.elements, 1)
                result.append(child)
            retired[group.id] = group.elements
        else:
            result.append(group)
    save_groups(store, result, shapes=shapes, fixed_bytes=fixed_bytes, architecture=data.get("architecture"),
                parents=parents, retired=retired, version=data.get("version", 1) + 1, split_prior=split_prior)
    return result, [g.id for g in chosen]


def best_per_budget(candidates, budgets):
    best = {}
    for budget in budgets:
        fitting = [p for p in candidates if p.bytes <= budget]
        if fitting:
            point = min(fitting, key=lambda p: p.kld)
            best[str(budget)] = [point.kld, point.kld_se]
    return best


def improved(previous, current, z):
    for budget, (kld, se) in current.items():
        if budget not in previous or kld < previous[budget][0] - z * math.hypot(se, previous[budget][1]):
            return True
    return False


def objective_leaders(points):
    """Return the quality, decode and prefill leaders for one feasible set."""
    if not points:
        return []
    quality = min(points, key=lambda p: (p.kld, p.bytes, p.id))
    decode = min(points, key=lambda p: (-p.tps, p.kld, p.bytes, p.id))
    prefill = min(points, key=lambda p: (-p.prefill, p.kld, p.bytes, p.id))
    return [quality, decode, prefill]


def enqueue_refinement(store, queue, state, groups):
    """One surrogate-guided generation; returns how many new trials it enqueued (0 ends refinement)."""
    spec = state["spec"]
    phases = state["phases"]
    enqueued = phases.setdefault("refine_enqueued", 0)
    if enqueued >= spec["budget"]["refine_trials"]:
        return 0
    candidates, _ = points(queue, state, "screen")
    current = best_per_budget(candidates, size_budgets(state))
    if "refine_best" in phases:
        phases["refine_stall"] = 0 if improved(phases["refine_best"], current, spec["win"]["z"]) else \
            phases.get("refine_stall", 0) + 1
    phases["refine_best"] = current
    if phases.get("refine_stall", 0) >= STALL_GENERATIONS:
        return 0
    _, shapes, fixed_bytes = load_groups(store, spec)
    model, parents = fit_surrogate(store, queue, state, groups)
    groups, split = split_groups(store, state, groups, shapes, fixed_bytes, model)
    if split:
        model, parents = fit_surrogate(store, queue, state, groups)
    generation = phases.get("refine_generation", 0) + 1
    phases["refine_generation"] = generation
    save_json(Path(store) / "surrogate.json", {**model.to_json(), "generation": generation, "split": split})

    allocation = read_json(Path(store) / "allocation.json")
    scale = max(model.k0, 1e-6)
    plans = allocator.frontier(groups, shapes, model.costs(), size_budgets(state), fixed_bytes=fixed_bytes,
                               efficiency=allocation["efficiency"], lambdas=[0.0, 0.05 * scale, 0.2 * scale])
    by_id = {trial["id"]: receipt for trial, receipt in done_candidates(queue, "screen", with_speed=True)}
    front = []
    for budget in size_budgets(state):
        fitting = sorted((p for p in candidates if p.bytes <= budget and by_id[p.id].get("assignment")),
                         key=lambda p: p.kld)
        for point in fitting[:2]:
            assignment = taxonomy.expand(by_id[point.id]["assignment"], parents)
            if assignment not in front:
                front.append(assignment)
    moves = []
    for parent in front[:FRONT_SIZE]:
        moves.extend(surrogate.swaps(model, groups, shapes, parent, limit=4))
    moves.sort(key=lambda move: move["score"])
    proposals = [("model", plan["assignment"]) for plan in plans] + [("swap", m["assignment"]) for m in moves]

    rng = random.Random(f"{state['spec_sha256']}:{enqueued}")
    palette_order = sorted(ggml.TYPES, key=ggml.bits_per_weight)
    explore = max(1, GENERATION // 4) if front else 0
    room = min(GENERATION, spec["budget"]["refine_trials"] - enqueued)
    added = 0
    for origin, assignment in proposals:
        if added >= room - explore:
            break
        tid = add_candidate(queue, state, groups, "refine", assignment, origin=f"refine:{origin}:g{generation}")
        if queue.state_of(tid) == "pending":
            added += 1
    for _ in range(GENERATION * 4):
        if added >= room or not front:
            break
        tid = add_candidate(queue, state, groups, "refine", mutate(groups, rng.choice(front), rng, palette_order),
                            origin=f"refine:mutate:g{generation}")
        if queue.state_of(tid) == "pending":
            added += 1
    phases["refine_enqueued"] = enqueued + added
    return added


def top_per_budget(queue, state, fidelity="screen"):
    """Keep the quality, throughput and per-corpus leaders within each size budget."""
    candidates, _ = points(queue, state, fidelity)
    size_objective = state["spec"]["win"].get("size_slack_pct", 0.0) is not None
    chosen = {p.id for p in pareto.front(candidates, size_objective=size_objective)[:FRONT_SIZE * 2]}
    for budget in size_budgets(state):
        fitting = [p for p in candidates if p.bytes <= budget]
        chosen.update(point.id for point in objective_leaders(fitting))
        corpora_leaders = {}
        for point in fitting:
            for corpus, kld, _ in point.corpora:
                rank = (kld, point.kld, point.bytes, point.id)
                if corpus not in corpora_leaders or rank < corpora_leaders[corpus]:
                    corpora_leaders[corpus] = rank
        chosen.update(rank[-1] for rank in corpora_leaders.values())
    return chosen


def enqueue_calibration(store, queue, state, groups):
    primary = (primary_source(state), primary_calibration(state))
    alternates = [pair for pair in pairs(state) if pair != primary]
    by_id = {trial["id"]: receipt for trial, receipt in done_candidates(queue, "screen", with_speed=True)}
    count = 0
    for tid in sorted(top_per_budget(queue, state)):
        trial = queue.get(tid)
        for source, calibration in alternates:
            add_candidate(queue, state, groups, "calibration", by_id[tid].get("assignment"),
                          rules=trial["payload"]["rules"], base=trial["payload"]["base"], calibration=calibration,
                          source=source, origin=f"calibration:{source}/{calibration}:{tid}")
            count += 1
    return count


def replica_ids(queue):
    return {trial["id"] for trial, _ in done_candidates(queue, "screen", with_speed=True)
            if (trial.get("meta", {}).get("origin") or "").startswith("replica:")}


def enqueue_mid(store, queue, state, groups):
    """Re-score the best screen candidates at middle fidelity before the expensive final pass."""
    by_id = {trial["id"]: trial for trial, _ in done_candidates(queue, "screen", with_speed=True)}
    count = 0
    for tid in sorted(top_per_budget(queue, state)):
        trial = by_id[tid]
        payload = trial["payload"]
        enqueue_candidate(queue, state, "mid", {**payload, "fidelity": "mid", "speed": True},
                          {"origin": f"mid:{tid}", "screen": tid})
        count += 1
    return count


def enqueue_final(store, queue, state, groups):
    mid = state["spec"]["eval"].get("mid_chunks", 0) > 0
    by_id = {trial["id"]: (trial, receipt) for trial, receipt in [*done_candidates(queue, "screen", with_speed=True),
                                                                   *done_candidates(queue, "mid", with_speed=True)]}
    chosen = top_per_budget(queue, state, "mid") if mid else top_per_budget(queue, state)
    bases = None
    if state.get("holdout_corpora"):
        bases = enqueue_bases(queue, state, "final", "full")
        enqueue_references(queue, state, "final", "full", bases)
    count = 0
    for tid in sorted(chosen | replica_ids(queue)):
        trial, receipt = by_id[tid]
        payload = trial["payload"]
        enqueue_candidate(queue, state, "final", {**payload, "fidelity": "full", "speed": True},
                          {"origin": f"final:{tid}", "screen": tid}, bases=bases)
        count += 1
    return count


def advance(args):
    store = args.store.resolve(strict=True)
    queue = Queue(store)
    while True:
        result = step(store, queue)
        if not getattr(args, "watch", False) or result["status"] != "running":
            return result
        time.sleep(args.interval)


def step(store, queue):
    state = load_state(store)
    groups, shapes, fixed_bytes = load_groups(store, state["spec"])
    requeued = queue.requeue_expired()
    phases = state["phases"]
    actions = {}
    failed = [trial["id"] for trial in queue.list("failed")]
    if failed:
        return {"status": "blocked", "actions": actions, "requeued": requeued,
                "failed": failed, "queue": queue.summary()}
    if not phases.get("primary") and queue.phase_done("setup") and queue.phase_done("screen"):
        scores = screen_scores(queue)
        require(scores, "no screen receipts to choose a source and calibration")
        label = min(scores, key=lambda key: (scores[key], key))
        source, calibration = label.split("/", 1)
        start_search(store, queue, state, groups, {"source": source, "calibration": calibration, "scores": scores})
        actions["primary"] = label
    early = phases.get("primary") and all(queue.phase_done(phase) for phase in ("setup", "seed", "sensitivity"))
    if early and not phases.get("allocate"):
        actions["allocate"] = enqueue_allocation(store, queue, state, groups, shapes, fixed_bytes)
        phases["allocate"] = True
    elif phases.get("allocate") and queue.phase_done("allocate") and queue.phase_done("refine") and \
            not phases.get("refine_complete"):
        added = enqueue_refinement(store, queue, state, groups)
        actions["refine"] = added
        if not added:
            phases["refine_complete"] = True
    elif phases.get("refine_complete") and not phases.get("calibration"):
        actions["calibration"] = enqueue_calibration(store, queue, state, groups)
        phases["calibration"] = True
    elif phases.get("calibration") and queue.phase_done("calibration") and not phases.get("mid"):
        if state["spec"]["eval"].get("mid_chunks", 0) > 0:
            actions["mid"] = enqueue_mid(store, queue, state, groups)
        phases["mid"] = True
    elif phases.get("mid") and queue.phase_done("mid") and not phases.get("final"):
        actions["final"] = enqueue_final(store, queue, state, groups)
        phases["final"] = True
    save_json(store / "state.json", state)
    complete = phases.get("final") and queue.phase_done("final")
    failed = [trial["id"] for trial in queue.list("failed")]
    status = "blocked" if failed else "complete" if complete else "running"
    result = {"status": status, "actions": actions, "requeued": requeued,
              "failed": failed, "queue": queue.summary()}
    if status == "complete":
        result["report"] = write_report(store, queue, state)
    return result


def attribution(queue, state, fidelity, candidates, references, rule):
    """Split each reference gap into a calibration/source part and an allocation part."""
    origin_of = {trial["id"]: trial.get("meta", {}).get("origin") or "" for trial, _ in done_candidates(queue)}
    rows = []
    for ref in references:
        replicas = [p for p in candidates if replica_origin(origin_of, queue, p.id) == ref.id]
        replica = min(replicas, key=lambda p: p.kld, default=None)
        fitting = [p for p in candidates if pareto.beats(p, ref, rule)[1]["size"] and
                   replica_origin(origin_of, queue, p.id) is None]
        best = min(fitting, key=lambda p: p.kld, default=None)
        rows.append({"reference": ref.id, "reference_kld": ref.kld,
                     "replica": None if replica is None else replica.id,
                     "replica_kld": None if replica is None else replica.kld,
                     "best": None if best is None else best.id, "best_kld": None if best is None else best.kld,
                     "calibration_delta": None if replica is None else replica.kld - ref.kld,
                     "allocation_delta": None if replica is None or best is None else best.kld - replica.kld})
    return rows


def replica_origin(origin_of, queue, tid):
    """The reference whose exact mix a trial reproduces (following final re-scores to their screen trial)."""
    origin = origin_of.get(tid, "")
    while origin.startswith(("final:", "mid:")):
        origin = origin_of.get(origin.split(":", 1)[1], "")
    if origin.startswith("replica:"):
        return origin.split(":", 1)[1].split("@")[0]
    return None


def write_report(store, queue, state, fidelity=None):
    fidelity = fidelity or ("full" if state["phases"].get("final") else "screen")
    candidates, references = points(queue, state, fidelity)
    require(references, f"no {fidelity}-fidelity reference receipts yet")
    rule = state["spec"].get("win")
    summary = pareto.report(candidates, references, rule)
    missing_references = sorted(set(state["references"]) - {ref.id for ref in references})
    if missing_references:
        summary.update(missing_references=missing_references, all_references_beaten=False)
    origins = {trial["id"]: trial.get("meta", {}).get("origin") for trial, _ in done_candidates(queue)}
    shown = {row["best"]["id"] for row in summary["references"] if row["best"]} | set(summary["front"])
    by_id = {p.id: p for p in [*candidates, *references]}
    summary.update(fidelity=fidelity, model=state["spec"]["model"], origins=origins,
                   attribution=attribution(queue, state, fidelity, candidates, references, rule),
                   corpora={pid: {name: kld for name, kld, _ in by_id[pid].corpora}
                            for pid in sorted(shown | {ref.id for ref in references}) if by_id[pid].corpora},
                   calibration_corpora={key: {k: v for k, v in item.items() if k != "keys"}
                                        for key, item in state["calibration_corpora"].items()},
                   eval_corpora={key: {k: v for k, v in item.items() if k != "keys"}
                                 for key, item in evaluation_corpora(state, fidelity).items()},
                   independent_holdout=fidelity == "full" and bool(state.get("holdout_corpora")),
                   primary=state.get("primary"), tools=state["tools"])
    if state.get("scoring_reference"):
        summary["scoring_reference"] = state["scoring_reference"]["id"]
    if state.get("publisher_source_precision"):
        summary["publisher_source_precision"] = state["publisher_source_precision"]
    save_json(store / "report.json", summary)
    report_text = pareto.markdown(summary, [*candidates, *references])
    if summary.get("scoring_reference"):
        report_text += f"\nKLD scoring reference is the locked GGUF `{summary['scoring_reference']}`.\n"
    (store / "report.md").write_text(report_text, encoding="utf-8")
    return {"json": str(store / "report.json"), "markdown": str(store / "report.md"),
            "all_references_beaten": summary["all_references_beaten"]}


def report(args):
    store = args.store.resolve(strict=True)
    return write_report(store, Queue(store), load_state(store), args.fidelity)


def status(args):
    store = args.store.resolve(strict=True)
    queue = Queue(store)
    if args.retry_failed:
        queue.retry_failed()
    return {"phases": load_state(store)["phases"], "queue": queue.summary(),
            "failed": {t["id"]: (queue.trial_dir(t["id"]) / "error.txt").read_text(encoding="utf-8").strip()
                       for t in queue.list("failed") if (queue.trial_dir(t["id"]) / "error.txt").is_file()}}
