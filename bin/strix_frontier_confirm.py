#!/usr/bin/env python3
"""Combine physical and quality receipts for a frozen Strix comparison."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

from unsown_llm.common import identity, object_digest, read_json, require, save_json
from unsown_llm.quantsearch.confirmation import compare


def artifact(row):
    return {key: row[key] for key in ("bytes", "sha256")}


def bundle(label, protocol, receipts):
    locked = artifact(protocol["artifacts"][label])
    result = {"bytes": locked["bytes"], "fits": {}, "samples": {}}
    quality = receipts.get("quality", {}).get(label)
    if quality:
        quality = read_json(Path(quality))
        require(artifact(quality["artifact"]) == locked, f"{label}: quality artifact differs")
        result["samples"].update(quality["samples"])
    generation = receipts.get("generation", {}).get(label)
    if generation:
        captures = read_json(Path(generation["capture_manifest"]))
        scores = read_json(Path(generation["scores"]))
        deployment = read_json(Path(generation["deployment"]))
        require(artifact(deployment["artifact"]) == locked and captures["cases"] == scores["cases"] ==
                protocol["generation_cases"], f"{label}: generation artifact or cases differ")
        require(identity(Path(generation["deployment"])) == captures["deployment"],
                f"{label}: capture deployment differs")
        result["samples"].update({f"tasks/{name}": block for name, block in scores["samples"].items()})
    for name, path in receipts.get("fit", {}).get(label, {}).items():
        if path is None:
            continue
        profile = protocol["profiles"][name]
        fit = read_json(Path(path))
        require(artifact(fit["artifact"]) == locked and
                all(fit[key] == profile[key] for key in ("context", "slots", "decode", "reserve_bytes")),
                f"{label}/{name}: fit evidence differs from the profile")
        result["fits"][name] = fit["minimum_available_bytes"] >= profile["reserve_bytes"]
    return result


def timing(candidate, control, protocol, output):
    receipt = read_json(output / "samples.json")
    inputs = read_json(output / "input.json")
    pair = {candidate, control}
    require(inputs["identities"].keys() == pair and
            all(inputs["identities"][label] == artifact(protocol["artifacts"][label]) for label in pair),
            "paired timing artifact differs from the frozen protocol")
    plan = inputs["manifest"]
    require(plan["context_capacity"] == 32768 and plan["blocks"] == 16 and plan["max_attempts"] == 32,
            "paired timing run differs from the locked 32K protocol")
    if not receipt["complete"]:
        return {}, {}
    require(receipt["eligible_blocks"] == 16, "timing receipt lacks 16 eligible blocks")
    return receipt["samples"][candidate], receipt["samples"][control]


def adjudicate(protocol, receipts):
    profiles = protocol["required_profiles"]
    metrics = protocol["metrics"]
    controls, candidates = protocol["controls"], protocol["candidates"]
    require(controls and candidates and profiles and
            set(controls + candidates) <= protocol["artifacts"].keys(), "incomplete frozen artifact list")
    require(set(profiles) <= protocol["profiles"].keys(), "unknown required deployment profile")
    bundles = {label: bundle(label, protocol, receipts) for label in set(candidates + controls)}
    results = {}
    for candidate in candidates:
        results[candidate] = {}
        for control in controls:
            if candidate == control:
                continue
            a, b = bundles[candidate], bundles[control]
            path = receipts.get("timing", {}).get(candidate, {}).get(control)
            sa, sb = timing(candidate, control, protocol, Path(path)) if path else ({}, {})
            results[candidate][control] = compare({**a, "samples": {**a["samples"], **sa}},
                                                  {**b, "samples": {**b["samples"], **sb}},
                                                  metrics, required_profiles=profiles)
    return results


def interactive_measurements(report, model, tier, expected):
    manifest = report["manifest"]
    profile = manifest["profiles"][model]
    weights = [artifact(file) for file in profile["weights"]]
    locked = weights[0] if len(weights) == 1 else {
        "bytes": sum(item["bytes"] for item in weights), "sha256": object_digest(weights)}
    require(report["status"] == "completed" and report["settings"]["profile"] == "interactive" and
            manifest["nodes"] == tier and (profile["context"], profile["slots"]) == (32768, 1) and
            locked == expected and [row["id"] for row in report["models"]] == [model],
            "interactive benchmark does not match the frozen model and tier")
    cells = {cell["case"]: cell for cell in report["models"][0]["cells"]}
    require(len(cells) == len(report["models"][0]["cells"]) and
            set(cells) in ({"512", "30720"}, {"512", "2048", "8192", "30720"}),
            "interactive benchmark has missing or duplicate prompt lengths")
    result = {}
    for length, cell in cells.items():
        samples = cell["samples"]
        require(cell["concurrency"] == 1 and not cell["failed_requests"] and len(samples) >= 20 and all(
            row["prompt_tokens"] == int(length) and
            all(type(row[key]) in (float, int) and isfinite(row[key]) and row[key] > 0 for key in (
                "decode_tokens_per_second", "ttft_seconds")) for row in samples), f"incomplete interactive cell {length}")
        latency = sorted(row["ttft_seconds"] for row in samples)
        result[length] = {"ttft": median(latency), "p95": latency[(95 * len(latency) + 99) // 100 - 1],
                          "decode": median(row["decode_tokens_per_second"] for row in samples)}
    return result


def select_interactive(protocol, receipts, comparisons):
    settings = protocol["interactive"]
    model, tier, control = (settings[key] for key in ("model", "tier", "control"))
    flash_single = model == "qwen3-8-flash-next" and tier == 1
    control_tier = settings.get("control_tier", tier)
    benchmarks = receipts.get("interactive", {})
    require(tier in (1, 2) and (control_tier == tier or (flash_single and control_tier == 2)) and
            control in protocol["controls"] and control in benchmarks,
            "interactive selection needs a measured control")
    require(not flash_single or settings["fit_profile"] in protocol["required_profiles"],
            "one-node Flash Next requires its residency fit profile")
    control_report = read_json(Path(benchmarks[control]))
    baseline = interactive_measurements(control_report, model, control_tier, artifact(protocol["artifacts"][control]))
    rows, rejected = [], {}
    for label, verdicts in comparisons.items():
        if not verdicts or any(row["verdict"] not in ("win", "no-credible-gain") for row in verdicts.values()):
            rejected[label] = "confirmation did not establish fit and quality"
            continue
        if label not in benchmarks:
            rejected[label] = "interactive serving evidence is missing"
            continue
        expected = artifact(protocol["artifacts"][label])
        report = read_json(Path(benchmarks[label]))
        require(all(report["settings"][key] == control_report["settings"][key] for key in (
            "case_prompt_sha256", "max_tokens", "reasoning_budgets")), f"{label}: interactive workloads differ")
        metrics = interactive_measurements(report, model, tier, expected)
        if flash_single:
            fit_path = receipts.get("fit", {}).get(label, {}).get(settings["fit_profile"])
            fit = read_json(Path(fit_path)) if fit_path else {}
            if (fit.get("steady_storage_read_bytes") != 0 or fit.get("artifact") != expected or
                    metrics["512"]["decode"] < 15 or metrics["30720"]["decode"] < 10 or
                    metrics["512"]["p95"] > 5 or metrics["30720"]["p95"] > 180):
                rejected[label] = "one-node Flash Next did not pass the residency and serving floors"
                continue
        ratios = [value for length in ("512", "30720") for value in (
            metrics[length]["decode"] / baseline[length]["decode"], baseline[length]["ttft"] / metrics[length]["ttft"])]
        rows.append({"label": label, "bytes": expected["bytes"], "score": geometric_mean(ratios), "metrics": metrics})
    best = max((row["score"] for row in rows), default=0.0)
    winner = min((row for row in rows if row["score"] >= best * 0.98),
                 key=lambda row: (row["bytes"], -row["score"], row["label"]), default=None)
    return {"winner": winner, "qualified": rows, "rejected": rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protocol, receipts = read_json(args.protocol), read_json(args.receipts)
    comparisons = adjudicate(protocol, receipts)
    result = {"schema": 1, "comparisons": comparisons}
    if "interactive" in protocol:
        result["interactive"] = select_interactive(protocol, receipts, comparisons)
    save_json(args.output, result)


if __name__ == "__main__":
    main()
