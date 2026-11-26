#!/usr/bin/env python3
"""Check the native v0.1 acceptance receipt for one artifact and catalog."""

import argparse
import json
import math
from pathlib import Path
import re
import sys

from check_sdk import DEFAULT_EMBEDDING, EMBEDDING_DIMENSIONS, SSE_ROUTES, UNKNOWN_EMBEDDING


IDENTITIES = {
    "image_digest": r"sha256:[a-f0-9]{64}",
    "source_commit": r"[a-f0-9]{40}",
    "catalog_revision": r"[a-f0-9]{40}",
}


def number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def object_at(parent, key):
    value = parent.get(key)
    return value if isinstance(value, dict) else {}


def verify_sdk(sdk, profiles, generation=None):
    if not isinstance(sdk, dict):
        raise ValueError("SDK evidence must be a JSON object")
    if (not isinstance(profiles, list)
            or any(not isinstance(model, str) or model not in EMBEDDING_DIMENSIONS for model in profiles)
            or len(profiles) != len(set(profiles))
            or profiles and DEFAULT_EMBEDDING not in profiles):
        raise ValueError("SDK evidence requires 0.6B and each unique declared Qwen opt-in")

    routes, status = (6, 200) if profiles else (5, 404)
    if (type(sdk.get("routes_checked")) is not int or sdk["routes_checked"] != routes
            or type(sdk.get("embeddings_status")) is not int or sdk["embeddings_status"] != status
            or sdk.get("sse") != SSE_ROUTES):
        raise ValueError(f"SDK evidence must cover {routes} API routes, SSE, and embeddings HTTP {status}")

    generation_models = sdk.get("generation_models")
    if generation_models is not None and (
        not isinstance(generation_models, list) or len(generation_models) < 2
        or any(not isinstance(value, str) or not value for value in generation_models)
        or len(set(generation_models)) != len(generation_models)
        or set(generation_models) & set(profiles)
        or generation is not None and generation not in generation_models
    ):
        raise ValueError("SDK evidence needs distinct generation models including the benchmarked model")
    if generation is not None or profiles or generation_models is not None:
        models = sdk.get("models")
        if not isinstance(models, list) or any(not isinstance(value, str) or not value for value in models):
            raise ValueError("SDK evidence has no valid model list")
        expected = set(profiles)
        observed_generation = set(models) - expected
        expected_generation = set(generation_models) if generation_models is not None else {generation}
        if generation_models is None and generation is None and len(observed_generation) == 1:
            expected_generation = observed_generation
        if len(models) != len(set(models)) or set(models) != expected_generation | expected:
            raise ValueError("SDK evidence must list exactly the generation models and declared embeddings")

    evidence = sdk.get("embeddings", {})
    if not isinstance(evidence, dict) or set(evidence) != set(profiles):
        raise ValueError("SDK embedding evidence must cover exactly the declared profiles")
    for model in profiles:
        report = object_at(evidence, model)
        if (type(report.get("dimensions")) is not int or report["dimensions"] != EMBEDDING_DIMENSIONS[model]
                or report.get("unit_norm") is not True or report.get("batch_order") is not True):
            raise ValueError(f"SDK evidence for {model} requires native dimensions, unit norm, and batch order")
    if profiles:
        rejected = sorted((set(EMBEDDING_DIMENSIONS) - set(profiles)) | {UNKNOWN_EMBEDDING})
        if sdk.get("rejected_embedding_ids") != rejected:
            raise ValueError("SDK evidence must show that unselected embedding IDs were rejected")


def verify(receipt, expected):
    if not isinstance(receipt, dict):
        raise ValueError("expected a JSON object")
    issues = []

    def check(condition, message):
        if not condition:
            issues.append(message)

    for key, pattern in IDENTITIES.items():
        check(re.fullmatch(pattern, expected[key]) is not None, f"invalid expected {key}")
        check(receipt.get(key) == expected[key], f"receipt {key} does not match")

    for mode in ("single", "tcp", "direct_one", "bond"):
        run = object_at(object_at(receipt, "runs"), mode)
        for key, minimum in (("c1", 1), ("c4", 4)):
            count = run.get(key)
            check(type(count) is int and count >= minimum,
                  f"{mode} needs at least {minimum} completed {key} requests")

    for node in ("head", "worker"):
        deltas = object_at(object_at(receipt, "host_deltas"), node)
        for key in ("pswpin", "pswpout", "oom_kill"):
            value = deltas.get(key)
            check(type(value) is int and value == 0, f"{node} host-wide {key} delta must be zero")

        link = object_at(object_at(receipt, "ethernet"), node)
        sent, received = link.get("sent"), link.get("received")
        rtt = link.get("mean_rtt_ms")
        check(type(sent) is int and sent > 0 and type(received) is int and received == sent,
              f"{node} Ethernet probes must have zero packet loss")
        check(number(rtt) and 0 < rtt < 0.6, f"{node} Ethernet mean RTT must be below 0.6 ms")

    fault = object_at(receipt, "worker_interruption")
    delay = fault.get("seconds_to_failure")
    check(fault.get("stream_failed") is True and number(delay) and 0 < delay < 45,
          "worker interruption must fail an active stream within 45 seconds")
    check(fault.get("recovered") is True, "worker interruption must be followed by successful inference")

    sdk = object_at(receipt, "sdk")
    try:
        verify_sdk(sdk, sdk.get("expected_embeddings", []))
    except ValueError as exc:
        issues.append(str(exc))

    soak = object_at(receipt, "soak")
    seconds = soak.get("seconds")
    concurrency = soak.get("concurrency")
    completed, failed = soak.get("completed"), soak.get("failed")
    check(number(seconds) and seconds >= 3600 and type(concurrency) is int and concurrency == 4,
          "bonded soak must run at concurrency four for at least 3600 seconds")
    check(type(completed) is int and completed >= 4 and type(failed) is int and failed == 0,
          "bonded soak must complete requests without a failure")

    cables = object_at(receipt, "cables")
    for mode, count in (("direct_one", 1), ("bond", 2)):
        links = cables.get(mode)
        if not isinstance(links, list) or len(links) != count:
            issues.append(f"{mode} requires counters for {count} physical USB4 cable(s)")
            continue
        for index, row in enumerate(links):
            row = row if isinstance(row, dict) else {}
            pairs = [(row.get("head_tx"), row.get("worker_rx")),
                     (row.get("head_rx"), row.get("worker_tx"))]
            check(all(type(tx) is int and tx > 0 and type(rx) is int and tx == rx for tx, rx in pairs),
                  f"{mode} cable {index + 1} must carry positive peer-matched bytes in both directions")

    if issues:
        raise ValueError("\n".join(issues))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    for key in IDENTITIES:
        parser.add_argument("--" + key.replace("_", "-"), required=True)
    args = parser.parse_args()
    try:
        receipt = json.loads(args.receipt.read_bytes())
        verify(receipt, {key: getattr(args, key) for key in IDENTITIES})
    except (OSError, ValueError) as exc:
        print(f"verify_release: {exc}", file=sys.stderr)
        return 1
    print("Native release receipt passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
