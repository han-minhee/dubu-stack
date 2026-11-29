#!/usr/bin/env python3
"""Combine physical and quality receipts for a frozen Strix comparison."""

import argparse
from pathlib import Path

from halo_llm.common import identity, read_json, require, save_json
from halo_llm.quantsearch.confirmation import compare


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save_json(args.output, {"schema": 1, "comparisons": adjudicate(read_json(args.protocol), read_json(args.receipts))})


if __name__ == "__main__":
    main()
