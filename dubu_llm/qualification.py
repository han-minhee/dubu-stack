"""Verify physical evidence against the entire declared release matrix."""

from itertools import combinations_with_replacement
import json
import math
from pathlib import Path
import re
import statistics
from subprocess import CalledProcessError

from .common import ASSETS, IN_WHEEL, identity, read_json, require, run_script
from .images import COMMIT, SHA, inspect_archive, version

if IN_WHEEL:
    from ._assets.catalog.gguf import GIB, resident_model_bytes, validate
    from ._assets.bin.bench_matrix import manifest_summary
    from ._assets.bin.collect_qualification import native_placement, ping, usb4_links, vmstat
    from ._assets.bin.verify_release import verify_sdk
else:
    from catalog.gguf import GIB, resident_model_bytes, validate
    from bin.bench_matrix import manifest_summary
    from bin.collect_qualification import native_placement, ping, usb4_links, vmstat
    from bin.verify_release import verify_sdk


MODELS = ("gemma-4-31b", "inkling-2-mini", "qwen3-8-27b", "qwen3-8-flash-next", "minimax-m3-1-flash")
HY4 = "hy4-flash"
HY4_TIERS = (1, 2)
ERNIE = "ernie-5-5-flash-preview"
FAMILIES = ("gorgon", "strix")
COUNTS = {1: ("single",), 2: ("tcp", "direct_one", "bond"), 4: ("tcp", "direct_one")}
TIERS = (1, 2, 4)
DEFAULT = "qwen3-embedding-0.6b"
EMBEDDINGS = [DEFAULT, "qwen3-embedding-4b", "qwen3-embedding-8b"]
CASES = ("prose", "code", "structured", "korean", "context")


def cells(hy4_tiers=(), *, ernie_two_node=False):
    require(set(hy4_tiers) <= set(HY4_TIERS), "HY4 Flash supports Strix Halo tiers 1 and 2")
    result = {}
    for model in MODELS:
        for nodes, transports in COUNTS.items():
            for head in FAMILIES:
                for workers in combinations_with_replacement(FAMILIES, nodes - 1):
                    for transport in transports:
                        cell_id = "/".join((model, "-".join((head, *workers)), transport))
                        result[cell_id] = {"model": model, "hosts": [head, *workers], "transport": transport}
    optional = [(HY4, nodes) for nodes in sorted(set(hy4_tiers))]
    if ernie_two_node:
        optional.append((ERNIE, 2))
    for model, nodes in optional:
        hosts = ["strix"] * nodes
        for transport in COUNTS[nodes]:
            result[f"{model}/{'-'.join(hosts)}/{transport}"] = {"model": model, "hosts": hosts, "transport": transport}
    return result


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def file_at(root, path):
    require(isinstance(path, str) and path and not Path(path).is_absolute(), "evidence paths must be relative")
    file = (root / path).resolve(strict=True)
    require(file.is_relative_to(root), "evidence path escapes the release directory")
    return file


def host_capacity(hosts, cell):
    expected = dict(zip(("head", "worker1", "worker2", "worker3"), cell["hosts"]))
    require(set(hosts) == set(expected), "physical host evidence must cover the whole layout")
    require(all(hosts[role]["family"] == family and hosts[role]["architecture"] == "gfx1151" and
                type(hosts[role]["gtt_bytes"]) is int and hosts[role]["gtt_bytes"] > 0 and
                all(isinstance(hosts[role][field], str) and hosts[role][field].strip()
                    for field in ("kernel", "rocm", "hardware"))
                for role, family in expected.items()), "missing or invalid physical host identity")
    require(hosts["head"]["gtt_bytes"] >= max(item["gtt_bytes"] for item in hosts.values()),
            "head must have the largest measured GTT capacity")
    return expected


def successful(report, clients, minimum):
    completed = report["successful_requests"]
    require(report["concurrency"] == report["observed_concurrency"] == clients and
            type(completed) is int and completed >= minimum and report["failed_requests"] == 0 and
            len(report["samples"]) == completed and
            number(report["elapsed_seconds"]) and report["elapsed_seconds"] > 0,
            "benchmark is incomplete or has failed streams")
    for sample in report["samples"]:
        require(number(sample["ttft_seconds"]) and number(sample["elapsed_seconds"]) and
                0 < sample["ttft_seconds"] <= sample["elapsed_seconds"] <= report["elapsed_seconds"],
                "invalid streaming timing")


def benchmark(report, profile, pins, manifest, nodes):
    require(report["schema"] == 1 and report["status"] == "completed" and report["identities"] == pins and
            report["in_progress"] is None and len(report["models"]) == 1 and
            report["models"][0]["id"] == profile["id"], "benchmark does not identify the qualified model and release")
    deployed = report["manifest"]
    expected = manifest_summary({"nodes": nodes, "models": [profile]}, [profile["id"]], identity(manifest)["sha256"])
    require(deployed == expected, "benchmark manifest or weight locks differ")
    settings = report["settings"]
    require(settings["profile"] == "standard" and tuple(settings["cases"]) == CASES and
            settings["concurrency"] == [1, 2, 4] and settings["batches_per_cell"] == 3,
            "qualification requires the complete standard benchmark")
    record = report["models"][0]
    probe = record["activation_probe"]
    require("failure" not in probe and number(probe["ttft_seconds"]) and probe["ttft_seconds"] > 0,
            "activation probe failed")
    rows = record["cells"]
    require(len(rows) == 15 and {(row["case"], row["concurrency"]) for row in rows} ==
            {(case, clients) for case in CASES for clients in (1, 2, 4)}, "benchmark cells missing or duplicated")
    for row in rows:
        successful(row, row["concurrency"], 3 * row["concurrency"])
        require(number(row["median_decode_tokens_per_second"]) and row["median_decode_tokens_per_second"] > 0 and
                number(row["median_ttft_seconds"]) and row["median_ttft_seconds"] > 0, "missing warm metrics")
    return {"cold_ttft_seconds": probe["ttft_seconds"],
            "warm_ttft_seconds": statistics.median(row["median_ttft_seconds"] for row in rows),
            "decode_tokens_per_second": statistics.median(row["median_decode_tokens_per_second"] for row in rows)}


def zero_swap(pair, load):
    require(pair["before"] != pair["after"], "vmstat snapshots must be distinct")
    before, after = [vmstat(load(pair[key], raw=True)) for key in ("before", "after")]
    require(before == after, "host swap or OOM counters changed")


def verify_network(evidence, cell, roles, load, model, *, head_local=False):
    transport = cell["transport"]
    workers = set(roles) - {"head"}
    pings = evidence.get("ping", {})
    require(set(pings) == workers, "provide both ping directions for every worker")
    for paths in pings.values():
        require(len(paths) == len(set(paths)) == 2, "ping directions must use distinct files")
        for path in paths:
            report = ping(load(path, raw=True))
            require(report["sent"] > 0 and report["sent"] == report["received"] and
                    0 < report["mean_rtt_ms"] < 0.6, "loss or excessive mean Ethernet RTT")
    links = evidence.get("links", {})
    require(set(links) == (set(roles) if transport in ("direct_one", "bond") else set()),
            "USB4 snapshots must correspond to the physical direct transport")
    if links:
        require(all(pair["before"] != pair["after"] for pair in links.values()), "USB4 snapshots must be distinct")
        snapshots = {role: [load(links[role][key]) for key in ("before", "after")] for role in roles}
        expected_count = 2 if transport == "bond" else 1
        mapping = evidence["head_links"]
        require(set(mapping) == workers and all(len(indices) == expected_count for indices in mapping.values()),
                "USB4 link map must identify each worker cable")
        indices = [index for values in mapping.values() for index in values]
        require(sorted(indices) == list(range(len(indices))) and
                all(len(snapshot["links"]) == len(indices) for snapshot in snapshots["head"]),
                "USB4 head cable map must cover every active link exactly once")
        nodes = [pair[0]["node"] for pair in snapshots.values()]
        require(len(nodes) == len(set(nodes)), "USB4 snapshot identity reused across hosts")
        for worker, cable_indices in mapping.items():
            head = [{**snapshot, "links": [snapshot["links"][index] for index in cable_indices]}
                    for snapshot in snapshots["head"]]
            for cable in usb4_links({"head": head, "worker": snapshots[worker]}, expected_count):
                if head_local:
                    require(all(value == 0 for value in cable.values()), "head-local inference used USB4 payloads")
                    continue
                require(cable["head_tx"] == cable["worker_rx"] > 0 and cable["head_rx"] == cable["worker_tx"] > 0,
                        "USB4 payload counters do not match across a physical link")
    recovery = evidence.get("recovery", {})
    require(set(recovery) == (set() if head_local else workers), "each worker needs independent interruption and recovery evidence")
    for record in recovery.values():
        fault = load(record["fault"])
        restored = load(record["benchmark"])
        require(fault["killed_after_content"] is True and fault["normal_completion"] is False and fault["failure"] and
                number(fault["seconds_after_worker_kill"]) and 0 < fault["seconds_after_worker_kill"] < 45 and
                restored["model"] == model, "worker failure or recovery evidence did not pass")
        successful(restored, 1, 1)
    if transport == "bond":
        soak = evidence["soak"]
        report = load(soak["benchmark"])
        successful(report, 4, 4)
        require(report["model"] == model and report["elapsed_seconds"] >= 3600 and set(soak["vmstat"]) == set(roles),
                "bonded soak must cover all hosts for at least one hour at concurrency four")
        for pair in soak["vmstat"].values():
            zero_swap(pair, load)


def improvement(data, profile_bytes):
    candidate = data["candidate_peak_bytes"]
    baseline = data["baseline_peak_bytes"]
    require(type(candidate) is int and candidate >= profile_bytes and
            type(baseline) is int and baseline > 0, "missing measured peak memory for candidate and control")
    if candidate <= 0.95 * baseline:
        return {"type": "memory", "candidate_peak_bytes": candidate, "baseline_peak_bytes": baseline}
    pairs = data.get("performance_pairs", [])
    require(len(pairs) >= 10, "performance comparison requires at least ten matched pairs")
    primary = data["primary"]
    require(primary in ("ttft", "decode"), "unknown primary performance metric")
    ratios = []
    for item in pairs:
        values = [item[key] for key in ("control_ttft", "candidate_ttft", "control_decode", "candidate_decode")]
        require(all(number(value) and value > 0 for value in values), "malformed performance pair")
        old_ttft, new_ttft, old_decode, new_decode = values
        ratios.append((old_ttft / new_ttft, new_decode / old_decode))
    gains, secondary = zip(*ratios) if primary == "ttft" else zip(*[tuple(reversed(pair)) for pair in ratios])
    gain = statistics.mean(gains)
    # Paired log-ratio normal interval, using a conservative t critical value for >= 10 pairs.
    logs = [math.log(value) for value in gains]
    low = statistics.mean(logs) - 2.262 * statistics.stdev(logs) / math.sqrt(len(logs))
    require(gain >= 1.05 and low > 0 and statistics.mean(secondary) >= 1 / 1.05,
            "optimization needs a significant >=5% gain and <=5% secondary regression")
    return {"type": primary, "gain_ratio": gain, "paired_runs": len(pairs),
            "candidate_peak_bytes": candidate, "baseline_peak_bytes": baseline}


def qualify(descriptor, archives):
    descriptor = descriptor.resolve()
    root = descriptor.parent
    data = read_json(descriptor)
    pins = data["identities"]
    version(data["version"])
    require(data["schema"] == 1 and set(pins) == {"source_commit", "catalog_revision", "image_digest"} and
            COMMIT.fullmatch(pins["source_commit"]) and COMMIT.fullmatch(pins["catalog_revision"]) and
            SHA.fullmatch(pins["image_digest"]), "invalid release descriptor identities")
    require(set(cells()) <= set(data["rows"]) <= set(cells(HY4_TIERS, ernie_two_node=True)),
            "release evidence must name every matrix cell exactly once")
    catalog = {}
    hy4_tiers = []
    ernie_two_node = False
    for tier in TIERS:
        path = file_at(root, f"catalog/configs/{tier}-node.json")
        manifest = validate(read_json(path), tier)
        catalog[tier] = path, manifest
        for profile in manifest["models"]:
            if profile["kind"] != "generation":
                continue
            if re.fullmatch(r"hy4-flash(?:-[124]node)?", profile["id"]):
                require(tier in HY4_TIERS and profile["id"] == f"{HY4}-{tier}node",
                        "HY4 Flash needs a canonical one- or two-node profile")
                hy4_tiers.append(tier)
            if re.fullmatch(rf"{ERNIE}(?:-[124]node)?", profile["id"]):
                require(tier == 2 and profile["id"] == f"{ERNIE}-2node",
                        "ERNIE 5.5 Flash Preview needs a canonical two-node profile")
                require(profile["cache"] == "f16" and profile.get("placement") == "pooled",
                        "ERNIE 5.5 Flash Preview needs pooled placement with F16 KV")
                ernie_two_node = True
    matrix = cells(hy4_tiers, ernie_two_node=ernie_two_node)
    require(set(data["rows"]) == set(matrix), "release evidence must name every matrix cell advertised by its catalog")
    images = {target: inspect_archive(archive, pins["source_commit"], target) for target, archive in archives.items()}
    require(images["runtime"]["digest"] == pins["image_digest"] and
            images["runtime"]["compressed_bytes"] < images["tools"]["compressed_bytes"],
            "runtime archive identity or serving image size check failed")

    def load(path, *, raw=False):
        file = file_at(root, path)
        return file.read_text(encoding="utf-8") if raw else read_json(file)

    checks = load(data["linux_checks"])
    require(checks["schema"] == 1 and checks["source_commit"] == pins["source_commit"] and
            checks["runtime_digest"] == images["runtime"]["digest"] and checks["tools_digest"] == images["tools"]["digest"] and
            all(checks.get(key) is True for key in ("source_checks", "emulated_transport", "runtime_smoke", "tools_smoke")),
            "source, emulated transport, and exact-image Linux checks must all pass")
    records = [row["benchmark"] for row in data["rows"].values() if row.get("status") == "passed"]
    require(len(records) == len({identity(file_at(root, path))["sha256"] for path in records}),
            "physical benchmark evidence cannot be reused across cells")

    catalog_facts = {f"configs/{tier}-node.json": identity(path) for tier, (path, _) in catalog.items()}
    publication = load(data["catalog_receipt"])
    require(publication["schema"] == 1 and publication["version"] == data["version"] and
            publication["revision"] == pins["catalog_revision"] and publication["repo"] == "han-minhee/dubu-catalog" and
            {name: publication["files"].get(name) for name in catalog_facts} == catalog_facts,
            "qualification catalog differs from its staged Hub revision")

    checked = {}
    for cell_id, cell in matrix.items():
        try:
            checked[cell_id] = qualify_cell(root, data["rows"][cell_id], cell, pins, catalog, load)
        except (ValueError, OSError, KeyError, TypeError, AttributeError, CalledProcessError) as exc:
            raise ValueError(f"{cell_id}: {exc}") from exc
    require(all(any(row["status"] == "passed" and matrix[key]["model"] == model for key, row in checked.items())
                for model in MODELS), "each model requires a supported passing tier")
    require(all(checked[key]["status"] == "passed" for key, cell in matrix.items() if cell["model"] == HY4),
            "each advertised HY4 Flash tier needs passing Strix Halo evidence")
    require(all(checked[key]["status"] == "passed" for key, cell in matrix.items() if cell["model"] == ERNIE),
            "advertised ERNIE 5.5 Flash Preview needs passing Strix Halo evidence")
    for key, row in checked.items():
        if row["status"] == "insufficient-memory":
            cell = matrix[key]
            supported = {len(matrix[other]["hosts"]) for other, result in checked.items()
                         if result["status"] == "passed" and matrix[other]["model"] == cell["model"]
                         and matrix[other]["hosts"][0] == cell["hosts"][0]}
            require(supported and row["minimum_tier"] == min(supported),
                    f"{key}: minimum tier differs from the measured support matrix")
    return {"schema": 1, "version": data["version"], "identities": pins, "images": images,
            "catalog": catalog_facts,
            "linux_checks": checks, "rows": checked}


def qualify_cell(root, evidence, cell, pins, catalog, load):
    tier = len(cell["hosts"])
    profile_id = f"{cell['model']}-{tier}node"
    catalog_path, manifest = catalog[tier]
    if any(item["id"] == cell["model"] for item in manifest["models"]):
        profile_id = cell["model"]
    roles = host_capacity(evidence["hosts"], cell)
    if evidence["status"] == "insufficient-memory":
        proof = load(evidence["admission"])
        budgets = [host["gtt_bytes"] // GIB * GIB for host in evidence["hosts"].values()]
        reserve = sum(manifest["reserve_gib"]) * GIB
        available = sum(budgets) - reserve
        needed = proof["minimum_required_bytes"]
        require(proof["model"] == cell["model"] and proof["source_commit"] == pins["source_commit"] and
                proof["method"] in ("verified-gguf-inventory", "physical-load-admission") and
                type(needed) is int and needed > available and evidence["minimum_tier"] in TIERS and
                evidence["minimum_tier"] > tier, "unsupported capacity claim needs a measured over-budget lower bound")
        return {"status": evidence["status"], "minimum_tier": evidence["minimum_tier"],
                "minimum_required_bytes": needed, "available_bytes": available}
    if evidence["status"] == "unsupported-topology":
        proof = load(evidence["topology_limit"])
        require(tier == 4 and cell["transport"] == "direct_one" and
                proof["source_commit"] == pins["source_commit"] and
                proof["method"] in ("pinned-daemon-limit", "physical-topology-limit") and
                isinstance(proof["reason"], str) and len(proof["reason"].strip()) >= 20,
                "unsupported topology needs a documented four-node USB4 capability limit")
        return {"status": evidence["status"], "evidence_sha256": identity(file_at(root, evidence["topology_limit"]))["sha256"]}
    require(evidence["status"] == "passed", "matrix cell has no passing outcome")
    if cell["model"] == ERNIE:
        # ERNIE serves the converted publisher checkpoint with its packed expert weights.
        recipe = {"reasoning": "off", "baseline": "publisher-reference", "redistribution": "review-required"}
    else:
        recipe = read_json(ASSETS / "recipes" / f"{cell['model']}.json")
    public = next((item for item in manifest["models"] if item["id"] == profile_id), None)
    if public is None:
        require(recipe["redistribution"] == "upstream-or-local",
                "redistributable trained variant missing from the catalog")
        manifest_file = file_at(root, evidence["local_manifest"])
        local = validate(read_json(manifest_file), tier)
        require([model for model in local["models"] if model["kind"] == "embedding"] ==
                [model for model in manifest["models"] if model["kind"] == "embedding"] and
                local["reserve_gib"] == manifest["reserve_gib"], "local manifest changes the release budget or embeddings")
        profile = next((item for item in local["models"] if item["id"] == profile_id), None)
    else:
        profile, manifest_file = public, catalog_path
    require(profile is not None, "qualified manifest does not contain the tested model")
    require(profile.get("reasoning") == recipe["reasoning"], "qualified model reasoning differs from the recipe")
    metrics = benchmark(load(evidence["benchmark"]), profile, pins, manifest_file, tier)
    require("placement_log" in evidence, "native placement log is required")
    limit = 32 * 1024 * 1024
    with file_at(root, evidence["placement_log"]).open("rb") as log:
        raw_placement = log.read(limit + 1)
    require(len(raw_placement) <= limit, "native placement log exceeds 32 MiB")
    placement = native_placement(raw_placement, profile, tier)
    sdk = evidence["sdk"]
    verify_sdk(load(sdk["default"]), [DEFAULT], profile_id)
    if tier == 1 and manifest["default_generation"] == profile_id:
        verify_sdk(load(sdk["opt_in"]), EMBEDDINGS, profile_id)
    multiple = [model for model in manifest["models"] if model["kind"] == "generation"]
    if len(multiple) > 1 and public is not None:
        switch = load(sdk["switch"])
        require(len(switch["generation_models"]) >= 2 and
                set(switch["generation_models"]) <= {item["id"] for item in multiple},
                "missing model-switching evidence for admitted profiles")
        verify_sdk(switch, [DEFAULT], profile_id)
    require(set(evidence["vmstat"]) == set(roles), "benchmark vmstat evidence must cover the whole layout")
    for pair in evidence["vmstat"].values():
        zero_swap(pair, load)
    verify_network(evidence, cell, roles, load, profile_id, head_local=profile.get("placement") == "head")
    quality = evidence["quality"]
    comparison = load(evidence["comparison"])
    require(comparison["baseline"] == recipe["baseline"] and
            comparison["candidate_weight_sha256"] == [item["sha256"] for item in profile["files"]],
            "quality and performance comparison is not bound to the candidate and pinned control")
    quality_report = run_script("benchmarks/quality-gate.py",
                                "--baseline", file_at(root, quality["baseline"]),
                                "--candidate", file_at(root, quality["candidate"]),
                                "--require-context", str(profile["context"]), capture=True)
    require(json.loads(quality_report.stdout)["passed"] is True, "held-out quality gate did not pass")
    optimized = improvement(comparison, resident_model_bytes(profile) + profile["kv_bytes"])
    return {"status": "passed", "profile": profile_id, "manifest_sha256": identity(manifest_file)["sha256"],
            "weights": [item["sha256"] for item in profile["files"]], "metrics": metrics,
            "native_placement": placement, "optimization": optimized,
            "hosts": {role: {key: evidence["hosts"][role][key] for key in ("family", "gtt_bytes", "kernel", "rocm")}
                      for role in roles}}
