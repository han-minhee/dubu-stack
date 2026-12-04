#!/usr/bin/env python3
"""Collect a private release receipt from completed native-run evidence.

An optional catalog_manifest binds the relative tier JSON evidence, its raw
SHA-256 and the intended generation_models to the SDK model and stream checks.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys

if __package__:
    from . import bench_matrix
    from .check_sdk import DEFAULT_EMBEDDING
    from .compare_matrix import cell_values
    from .verify_release import IDENTITIES, native_devices, verify_catalog_manifest, verify_sdk
else:
    import bench_matrix
    from check_sdk import DEFAULT_EMBEDDING
    from compare_matrix import cell_values
    from verify_release import IDENTITIES, native_devices, verify_catalog_manifest, verify_sdk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "catalog"))


COUNTERS = ("pswpin", "pswpout", "oom_kill")
ROLES = ("head", "worker")
MODES = ("single", "tcp", "direct_one", "bond")
MODEL_LOAD = re.compile(r"\bsrv\s+load_model: loading model '([^'\r\n]+)'")
OFFLOAD = re.compile(r"\bload_tensors: offloaded (\d+)/(\d+) layers to GPU\b")
DEVICE = re.compile(r"\bllama_prepare_model_devices: using device (\w+) ")
WEIGHT_BUFFER = re.compile(
    r"\bload_tensors:\s+(ROCm\d+|RPC\d+)(?:\[[^\r\n]+?\])? model buffer size\s*=\s*([\d.]+) MiB"
)
CPU_FALLBACK = re.compile(r"assigned to device CPU\b|fall(?:ing)?[ -]?back to (?:the )?CPU\b", re.IGNORECASE)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def count(value):
    check(type(value) is int and value >= 0, "expected a nonnegative counter")
    return value


def seconds(value):
    check(type(value) in (int, float) and math.isfinite(value) and value > 0,
          "expected a positive finite duration")
    return value


def difference(before, after, key):
    start, end = count(before[key]), count(after[key])
    check(end >= start, f"{key} counter reset")
    return end - start


def vmstat(raw):
    matches = re.findall(r"^(pswpin|pswpout|oom_kill)[ \t]+(\d+)[ \t]*$", raw, re.MULTILINE)
    check(len(matches) == len(COUNTERS) and {name for name, _ in matches} == set(COUNTERS),
          "expected one pswpin, pswpout, and oom_kill reading per vmstat snapshot")
    return {name: int(value) for name, value in matches}


def ping(raw):
    packets = re.findall(r"^(\d+) packets transmitted,\s+(\d+)(?: packets)? received\b", raw, re.MULTILINE)
    check(len(packets) == 1, "expected one Linux ping packet summary")
    sent, received = map(int, packets[0])
    check(received <= sent, "ping received more packets than sent")
    timing = re.findall(r"^rtt min/avg/max/mdev = [\d.]+/([\d.]+)/[\d.]+/[\d.]+ ms\s*$", raw, re.MULTILINE)
    check(len(timing) == bool(received), "expected one Linux ping RTT summary for received packets")
    return {"sent": sent, "received": received, "mean_rtt_ms": seconds(float(timing[0])) if received else 0}


def usb4_links(snapshots, expected):
    head, worker = snapshots["head"], snapshots["worker"]
    all_snapshots = (*head, *worker)
    first = head[0]
    check(type(first["epoch"]) is int and re.fullmatch(r"[0-9a-f]{64}", first["config_digest"]),
          "invalid USB4 monitor session identity")
    check(all(s["fabric_ready"] is True and s["epoch"] == first["epoch"] and
              s["config_digest"] == first["config_digest"] for s in all_snapshots),
          "USB4 monitor snapshots must belong to one ready fabric session")
    head_before, head_after, worker_before, worker_after = (count(s["node"]) for s in all_snapshots)
    check(head_before == head_after and worker_before == worker_after and head_before != worker_before,
          "USB4 monitor snapshots must identify two distinct nodes consistently")
    check(all(isinstance(s["links"], list) and len(s["links"]) == expected for s in all_snapshots),
          f"expected {expected} link(s) in each USB4 monitor snapshot")
    return [
        {
            f"{role}_{direction}": difference(before["links"][index], after["links"][index], key)
            for role, (before, after) in snapshots.items()
            for direction, key in (("tx", "submitted_payload_bytes"), ("rx", "received_payload_bytes"))
        }
        for index in range(expected)
    ]


def catalog_matrix(raw, manifest, binding, release):
    evidence = json.loads(raw)
    models = binding["generation_models"]
    check(evidence["schema"] == 1 and evidence["status"] == "completed"
          and evidence["in_progress"] is None, "catalog_matrix must be complete")
    check(evidence["identities"] == {key: release[key] for key in IDENTITIES},
          "catalog_matrix identities must match the release")
    check(evidence["manifest"] == bench_matrix.manifest_summary(manifest, models, binding["sha256"]),
          "catalog_matrix profiles and weights must match the catalog manifest")

    preset = bench_matrix.PROFILES["standard"]
    cases, clients, batches = preset["cases"], preset["concurrency"], preset["batches"]
    settings = evidence["settings"]
    check(settings["profile"] == "standard" and settings["cases"] == list(cases)
          and settings["concurrency"] == list(clients) and settings["batches_per_cell"] == batches
          and settings["stream"] is True and settings["model_order"] == models,
          "catalog_matrix must cover the standard stream workload in the selected model order")
    check([row["id"] for row in evidence["models"]] == models,
          "catalog_matrix evidence must cover every selected model in order")
    dimensions = [(case, concurrency) for case in cases for concurrency in clients]
    probe = bench_matrix.sha256(bench_matrix.PROBE_PROMPT)
    result = {}
    for model in evidence["models"]:
        rows, activation = model["cells"], model["activation_probe"]
        check(activation and "failure" not in activation and activation["prompt_sha256"] == probe,
              f"{model['id']}: catalog_matrix activation is missing or incomplete")
        check([(cell["case"], cell["concurrency"]) for cell in rows] == dimensions,
              f"{model['id']}: catalog_matrix has missing or reordered cells")
        requests = 0
        for cell, (case, concurrency) in zip(rows, dimensions, strict=True):
            count = batches * concurrency
            prompts, _ = cell_values(cell, count)
            expected = [bench_matrix.sha256(bench_matrix.PROMPT_LABEL.format(
                        case=case, concurrency=concurrency, request_number=index + 1) + bench_matrix.PROMPTS[case])
                        for index in range(count)]
            check(prompts == expected, f"{model['id']}: catalog_matrix prompt hashes differ")
            requests += count
        result[model["id"]] = {"cells": len(rows), "requests": requests}
    return {"sha256": hashlib.sha256(raw).hexdigest(),
            "manifest_sha256": binding["sha256"], "models": result}


def native_placement(raw, profile, nodes, *, artifact_path=None):
    text = raw.decode(errors="replace")
    model = profile["id"]
    placement = profile.get("placement", "pooled")
    devices = native_devices(nodes, placement)
    basename = PurePosixPath(profile["files"][0]["path"]).name
    artifact = artifact_path or f"/run/unsown/models/chat/{model}/{basename}"
    paths_and_output = MODEL_LOAD.split(text)[1:]
    output = [body for path, body in zip(paths_and_output[::2], paths_and_output[1::2], strict=True)
              if path == artifact]
    check(output, f"{model}: native placement log must load the catalog artifact")
    reports = []
    for body in output:
        layers = OFFLOAD.findall(body)
        check(len(layers) == 1 and layers[0][0] == layers[0][1] and int(layers[0][0]) > 0,
              f"{model}: native placement must offload every eligible layer")
        check(not CPU_FALLBACK.search(body), f"{model}: native placement reports CPU fallback")
        check(DEVICE.findall(body) == devices,
              f"{model}: native placement must select {', '.join(devices)} in rank order")
        buffers = WEIGHT_BUFFER.findall(body)
        check(sorted(device for device, _ in buffers) == sorted(devices),
              f"{model}: native placement needs a weight buffer on every selected device")
        weight_mib = {device: float(size) for device, size in buffers}
        check(all(math.isfinite(size) and size > 0 for size in weight_mib.values()),
              f"{model}: native placement weight buffers must be positive")
        reports.append((int(layers[0][0]), weight_mib))
    layers, weights = reports[0]
    check(all(report == reports[0] for report in reports), f"{model}: native placement changed between loads")
    return {"sha256": hashlib.sha256(raw).hexdigest(), "placement": placement,
            "offloaded_layers": layers, "weight_mib": weights}


def collect(descriptor):
    root = descriptor.resolve().parent
    source = json.loads(descriptor.read_text())
    seen_benchmarks = set()
    model = None

    def evidence_path(path):
        if not isinstance(path, str) or not path or Path(path).is_absolute():
            raise ValueError("evidence paths must be relative to the descriptor")
        resolved = (root / path).resolve()
        check(resolved.is_relative_to(root), "evidence path is outside the descriptor directory")
        return resolved

    def load(path, *, text=False, benchmark=False):
        resolved = evidence_path(path)
        if benchmark:
            check(resolved not in seen_benchmarks, "benchmark evidence is reused")
            seen_benchmarks.add(resolved)
        raw = resolved.read_text()
        return raw if text else json.loads(raw)

    def benchmark(path, requested=None):
        nonlocal model
        evidence = load(path, benchmark=True)
        start_model = evidence["model"]
        check(isinstance(start_model, str) and start_model and model in (None, start_model),
              "benchmark evidence must use one serving model")
        model = start_model
        concurrency = count(evidence["concurrency"])
        observed = count(evidence["observed_concurrency"])
        check(1 <= observed <= concurrency and (requested is None or observed == concurrency == requested),
              "benchmark observation does not match the requested concurrency")
        elapsed = seconds(evidence["elapsed_seconds"])
        completed = count(evidence["successful_requests"])
        check(count(evidence.get("failed_requests", 0)) == 0, "qualification benchmark reports failed requests")
        samples = evidence["samples"]
        check(isinstance(samples, list) and len(samples) == completed and completed >= observed,
              "benchmark successful request count does not match its samples")
        for sample in samples:
            check(seconds(sample["ttft_seconds"]) <= seconds(sample["elapsed_seconds"]) <= elapsed,
                  "benchmark sample timing is inconsistent with its elapsed time")
        return {"seconds": elapsed, "concurrency": observed, "completed": completed, "failed": 0}

    def pair(files, *, text=False):
        check(files["before"] != files["after"], "before and after snapshots must be separate files")
        before = load(files["before"], text=text)
        after = load(files["after"], text=text)
        return before, after

    host_deltas = {role: dict.fromkeys(COUNTERS, 0) for role in ROLES}

    def accumulate(files, roles):
        check(set(files) == set(roles), "vmstat snapshots must cover each participating host")
        for role in roles:
            before, after = map(vmstat, pair(files[role], text=True))
            for key in COUNTERS:
                host_deltas[role][key] += difference(before, after, key)

    receipt = {}
    for key, pattern in (("image_digest", r"sha256:[0-9a-f]{64}"),
                         ("source_commit", r"[0-9a-f]{40}"),
                         ("catalog_revision", r"[0-9a-f]{40}")):
        value = source[key]
        check(isinstance(value, str) and re.fullmatch(pattern, value), f"invalid {key}")
        receipt[key] = value

    runs = {}
    cables = {}
    for mode in MODES:
        files = source["runs"][mode]
        roles = ("head",) if mode == "single" else ROLES
        runs[mode] = {f"c{clients}": benchmark(files[f"c{clients}"], clients)["completed"] for clients in (1, 4)}
        accumulate(files["vmstat"], roles)
        if mode in ("direct_one", "bond"):
            snapshots = {role: pair(files["links"][role]) for role in ROLES}
            cables[mode] = usb4_links(snapshots, 1 if mode == "direct_one" else 2)

    soak = benchmark(source["soak"]["benchmark"])
    accumulate(source["soak"]["vmstat"], ROLES)
    ethernet = {role: ping(load(source["ethernet"][role], text=True)) for role in ROLES}
    interruption = source["worker_interruption"]
    failure = load(interruption["failure"])
    recovered = benchmark(interruption["recovery"])["completed"] > 0
    stream_failed = (failure["killed_after_content"] is True and failure["normal_completion"] is False and
                     isinstance(failure["failure"], str) and bool(failure["failure"].strip()))
    elapsed = failure["seconds_after_worker_kill"]
    sdk_spec = source["sdk"]
    if isinstance(sdk_spec, str):
        sdk, profiles = load(sdk_spec), []
    else:
        sdk, profiles = load(sdk_spec["evidence"]), sdk_spec["embeddings"]
    generation_ids = None
    if "catalog_manifest" in source:
        from gguf import select_models, validate

        spec = source["catalog_manifest"]
        check(isinstance(spec, dict) and set(spec) == {"evidence", "sha256", "generation_models"},
              "catalog_manifest requires evidence, sha256 and generation_models")
        with evidence_path(spec["evidence"]).open("rb") as manifest_file:
            raw = manifest_file.read(1_048_577)
        check(len(raw) <= 1_048_576, "catalog_manifest exceeds 1 MiB")
        check(hashlib.sha256(raw).hexdigest() == spec["sha256"], "catalog_manifest SHA-256 mismatch")
        manifest = json.loads(raw)
        check(isinstance(manifest, dict), "catalog_manifest evidence must be a tier JSON object")
        binding = {"sha256": spec["sha256"], "nodes": manifest.get("nodes"),
                   "generation_models": spec["generation_models"]}
        generation_ids = verify_catalog_manifest(binding)
        validate(manifest, binding["nodes"], allow_candidate=True)
        receipt["catalog_manifest"] = binding

    if "catalog_matrix" in source:
        check(generation_ids is not None, "catalog_matrix requires a catalog_manifest binding")
        matrix = source["catalog_matrix"]
        check(isinstance(matrix, dict) and set(matrix) - {"placement_logs"} == {"evidence", "vmstat"},
              "catalog_matrix requires evidence and ordered vmstat snapshots, with optional placement_logs")
        with evidence_path(matrix["evidence"]).open("rb") as stream:
            raw = stream.read(8 * 1024 * 1024 + 1)
        check(len(raw) <= 8 * 1024 * 1024, "catalog_matrix exceeds 8 MiB")
        observed = catalog_matrix(raw, manifest, binding, receipt)
        snapshots = matrix["vmstat"]
        check(isinstance(snapshots, list) and len(snapshots) == binding["nodes"],
              "catalog_matrix vmstat snapshots must cover each deployed node")
        paths = {evidence_path(files[side]) for files in snapshots for side in ("before", "after")}
        check(len(paths) == 2 * len(snapshots), "catalog_matrix requires separate node snapshot files")
        observed["host_deltas"] = []
        for files in snapshots:
            before, after = map(vmstat, pair(files, text=True))
            observed["host_deltas"].append({key: difference(before, after, key) for key in COUNTERS})
        if "placement_logs" in matrix:
            logs = matrix["placement_logs"]
            check(isinstance(logs, dict) and set(logs) == set(generation_ids),
                  "placement_logs must cover every selected generation model")
            generation_profiles = {row["id"]: row for row in manifest["models"] if row["kind"] == "generation"}
            observed["native_placement"] = {}
            for model in generation_ids:
                with evidence_path(logs[model]).open("rb") as stream:
                    raw = stream.read(32 * 1024 * 1024 + 1)
                check(len(raw) <= 32 * 1024 * 1024, "native placement log exceeds 32 MiB")
                observed["native_placement"][model] = native_placement(raw, generation_profiles[model], binding["nodes"])
        receipt["catalog_matrix"] = observed

    verify_sdk(sdk, profiles, model, expected_generations=generation_ids)
    sdk_receipt = {key: sdk[key] for key in ("routes_checked", "embeddings_status", "sse")}
    if generation_ids is not None:
        selected = select_models(manifest, ",".join(profile for profile in profiles if profile != DEFAULT_EMBEDDING),
                                 generation_ids=",".join(generation_ids))
        check(set(generation_ids) | set(profiles) == {entry["id"] for entry in selected["models"]},
              "SDK generation and embedding selections must match the catalog_manifest")
        sdk_receipt.update(models=sdk["models"], legacy_completions_sse=sdk["legacy_completions_sse"])
    if profiles:
        sdk_receipt.update({key: sdk[key] for key in ("models", "embeddings", "rejected_embedding_ids")})
        sdk_receipt["expected_embeddings"] = sorted(profiles)
    if "generation_models" in sdk:
        sdk_receipt.update(models=sdk["models"], generation_models=sdk["generation_models"])
    receipt.update(runs=runs, host_deltas=host_deltas, ethernet=ethernet, soak=soak, cables=cables,
                   sdk=sdk_receipt,
                   worker_interruption={"stream_failed": stream_failed, "recovered": recovered,
                                        "seconds_to_failure": seconds(elapsed) if elapsed is not None else 0})
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("descriptor", type=Path)
    args = parser.parse_args()
    try:
        receipt = collect(args.descriptor)
    except (OSError, UnicodeError, json.JSONDecodeError):
        parser.exit(1, "collect_qualification: could not read an evidence or descriptor file\n")
    except (KeyError, TypeError, OverflowError):
        parser.exit(1, "collect_qualification: malformed descriptor or evidence\n")
    except ValueError as exc:
        parser.exit(1, f"collect_qualification: {exc}\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
