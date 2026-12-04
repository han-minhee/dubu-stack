#!/usr/bin/env python3
"""Compare two complete Unsown benchmark matrices under matched serving conditions."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

SHA256 = re.compile(r"[a-f0-9]{64}")
METRICS = ("median_ttft_seconds", "p95_ttft_seconds", "median_decode_tokens_per_second",
           "wall_completion_tokens_per_second")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def cell_values(cell, count):
    samples = cell["samples"]
    require(cell["requests"] == cell["successful_requests"] == len(samples) == count
            and cell["failed_requests"] == 0 and not cell["failures"]
            and cell["observed_concurrency"] == cell["concurrency"],
            f"incomplete streams for {cell['case']} at concurrency {cell['concurrency']}")
    prompts = [sample["prompt_sha256"] for sample in samples]
    require([sample["request_id"] for sample in samples] == list(range(count))
            and all(SHA256.fullmatch(prompt) for prompt in prompts),
            "invalid request order or prompt hash")
    values = {key: cell[key] for key in METRICS}
    require(all(type(value) in (float, int) and math.isfinite(value) and value >= 0 for value in values.values()),
            "invalid latency or throughput")
    tokens = [sample["completion_tokens"] for sample in samples]
    require(all(type(value) is int and value > 0 for value in tokens), "invalid completion token counts")
    return prompts, values | {"completion_tokens": sum(tokens)}


def profile_weights(profile):
    files = profile["weights"]
    require(files and all(SHA256.fullmatch(weight["sha256"]) and type(weight["bytes"]) is int
                          and weight["bytes"] > 0 for weight in files), "weight file hashes and sizes are required")
    return files


def compare(baseline, candidate):
    receipts = (baseline, candidate)
    require(all(receipt["schema"] == 1 and receipt["status"] == "completed"
                and receipt["in_progress"] is None for receipt in receipts),
            "both matrix receipts must be complete")
    settings = baseline["settings"]
    require(settings == candidate["settings"], "benchmark settings differ")
    identities = [receipt["identities"] for receipt in receipts]
    require(all(identities[0][key] and identities[0][key] == identities[1][key]
                for key in ("image_digest", "source_commit")), "use the same pinned runtime image and source commit")
    manifests = [receipt["manifest"] for receipt in receipts]
    require(all(manifests) and manifests[0]["nodes"] == manifests[1]["nodes"],
            "use manifests with the same node count")
    models = settings["model_order"]
    dimensions = [(case, concurrency) for case in settings["cases"] for concurrency in settings["concurrency"]]
    batches = settings["batches_per_cell"]
    require(models and dimensions and batches > 0, "benchmark model order and cells are required")
    for receipt in receipts:
        require([row["id"] for row in receipt["models"]] == models, "benchmark model order differs")

    result = []
    for left, right in zip(baseline["models"], candidate["models"], strict=True):
        model = left["id"]
        left_profile, right_profile = [manifest["profiles"][model] for manifest in manifests]
        left_weights, right_weights = map(profile_weights, (left_profile, right_profile))
        require({k: v for k, v in left_profile.items() if k != "weights"} ==
                {k: v for k, v in right_profile.items() if k != "weights"},
                f"{model} profiles differ outside their weights")
        for row in (left, right):
            require(row["activation_probe"] and "failure" not in row["activation_probe"],
                    f"{model} has no successful activation")
            require([(cell["case"], cell["concurrency"]) for cell in row["cells"]] == dimensions,
                    f"{model} has missing or reordered cells")
        cells = []
        for one, two in zip(left["cells"], right["cells"], strict=True):
            count = batches * one["concurrency"]
            left_prompts, left_values = cell_values(one, count)
            right_prompts, right_values = cell_values(two, count)
            require(left_prompts == right_prompts, f"{model} prompt hashes differ")
            cells.append({"case": one["case"], "concurrency": one["concurrency"], "requests_per_arm": count,
                          "baseline": left_values, "candidate": right_values})
        result.append({"id": model, "baseline_weights": left_weights, "candidate_weights": right_weights,
                       "requests_per_arm": sum(cell["requests_per_arm"] for cell in cells), "cells": cells})

    return {"schema": 1, "profile": settings["profile"], "image_digest": identities[0]["image_digest"],
            "source_commit": identities[0]["source_commit"], "nodes": manifests[0]["nodes"],
            "models": result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        baseline, baseline_sha = read(args.baseline)
        candidate, candidate_sha = read(args.candidate)
        result = compare(baseline, candidate)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        parser.exit(1, f"compare-matrix: {error}\n")
    print(json.dumps(result | {"baseline_receipt_sha256": baseline_sha,
                               "candidate_receipt_sha256": candidate_sha}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
