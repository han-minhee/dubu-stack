#!/usr/bin/env python3
"""Check the native v0.1 acceptance receipt for one artifact and catalog."""

import argparse
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from .check_sdk import DEFAULT_EMBEDDING, EMBEDDING_DIMENSIONS, SSE_ROUTES, UNKNOWN_EMBEDDING
else:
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


def native_devices(nodes, placement):
    if placement not in ("head", "pooled"):
        raise ValueError("native placement must be head or pooled")
    peers = 0 if placement == "head" else nodes - 1
    return ["ROCm0", *(f"RPC{rank}" for rank in range(peers))]


def verify_catalog_manifest(binding):
    if not isinstance(binding, dict):
        raise ValueError("catalog_manifest must be a JSON object")
    digest, nodes, models = (binding.get(key) for key in ("sha256", "nodes", "generation_models"))
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("catalog_manifest requires an exact SHA-256")
    if type(nodes) is not int or nodes not in (1, 2, 3, 4):
        raise ValueError("catalog_manifest requires a supported node tier")
    if (not isinstance(models, list) or not 1 <= len(models) <= 32
            or any(not isinstance(model, str) or not model or "," in model or model in EMBEDDING_DIMENSIONS
                   for model in models)
            or len(models) != len(set(models))):
        raise ValueError("catalog_manifest requires unique selected generation IDs")
    return models


def verify_legacy_completions(sdk, models):
    proof = sdk.get("legacy_completions_sse")
    if not isinstance(proof, dict) or set(proof) != set(models):
        raise ValueError("legacy Completions SSE evidence must cover exactly the selected generation IDs")
    for model, result in proof.items():
        usage = object_at(result, "usage") if isinstance(result, dict) else {}
        tokens = [usage.get(name) for name in ("prompt_tokens", "completion_tokens")]
        if (not isinstance(result, dict) or result.get("done") is not True
                or result.get("finish_reason") not in ("stop", "length", "content_filter")
                or any(type(value) is not int or value <= 0 for value in tokens)):
            raise ValueError(f"{model}: legacy Completions SSE requires [DONE], a finish reason and positive usage")


def verify_sdk(sdk, profiles, generation=None, *, expected_generations=None):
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
    if generation is not None or profiles or generation_models is not None or expected_generations is not None:
        models = sdk.get("models")
        if not isinstance(models, list) or any(not isinstance(value, str) or not value for value in models):
            raise ValueError("SDK evidence has no valid model list")
        expected = set(profiles)
        if expected_generations is None:
            observed_generation = set(models) - expected
            expected_generation = set(generation_models) if generation_models is not None else {generation}
            if generation_models is None and generation is None and len(observed_generation) == 1:
                expected_generation = observed_generation
        else:
            expected_generation = set(expected_generations)
            if generation is not None and generation not in expected_generation:
                raise ValueError("the benchmarked model is outside the catalog_manifest generation selection")
            if ((generation_models is None and len(expected_generation) > 1)
                    or (generation_models is not None and set(generation_models) != expected_generation)):
                raise ValueError("SDK generation IDs must match the catalog_manifest selection")
        if len(models) != len(set(models)) or set(models) != expected_generation | expected:
            raise ValueError("SDK evidence must list exactly the generation models and declared embeddings")
    if expected_generations is not None:
        verify_legacy_completions(sdk, expected_generations)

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


def verify_catalog_matrix(matrix, binding, models, *, require_native_placement=False):
    if not isinstance(matrix, dict) or models is None:
        raise ValueError("catalog_matrix requires a catalog_manifest binding")
    digest = matrix.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("catalog_matrix requires an exact SHA-256")
    if matrix.get("manifest_sha256") != binding["sha256"]:
        raise ValueError("catalog_matrix must match the catalog_manifest SHA-256")
    results = object_at(matrix, "models")
    if set(results) != set(models) or any(object_at(results, model) != {"cells": 15, "requests": 105}
                                          for model in models):
        raise ValueError("catalog_matrix requires 15 standard cells and 105 streams for every selected model")
    deltas = matrix.get("host_deltas")
    if not isinstance(deltas, list) or len(deltas) != binding["nodes"]:
        raise ValueError("catalog_matrix host deltas must cover each deployed node")
    for node, row in enumerate(deltas, 1):
        if (not isinstance(row, dict) or set(row) != {"pswpin", "pswpout", "oom_kill"}
                or any(type(value) is not int or value != 0 for value in row.values())):
            raise ValueError(f"catalog_matrix node {node} host-wide swap and OOM deltas must be zero")

    if "native_placement" in matrix or require_native_placement:
        placement = object_at(matrix, "native_placement")
        if set(placement) != set(models):
            raise ValueError("catalog_matrix native placement evidence is required for every selected model")
        for model, row in placement.items():
            if not isinstance(row, dict):
                raise ValueError(f"{model}: invalid native placement evidence")
            digest = row.get("sha256")
            layers = row.get("offloaded_layers")
            weights = object_at(row, "weight_mib")
            devices = native_devices(binding["nodes"], row.get("placement"))
            if (not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
                    or type(layers) is not int or layers <= 0 or set(weights) != set(devices)
                    or any(not number(size) or size <= 0 for size in weights.values())):
                raise ValueError(f"{model}: invalid native placement evidence")


def verify(receipt, expected, *, require_catalog_matrix=False, require_native_placement=False):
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
        generation_ids = verify_catalog_manifest(receipt["catalog_manifest"]) if "catalog_manifest" in receipt else None
        verify_sdk(sdk, sdk.get("expected_embeddings", []), expected_generations=generation_ids)
        if "catalog_matrix" in receipt:
            verify_catalog_matrix(receipt["catalog_matrix"], receipt.get("catalog_manifest"), generation_ids,
                                  require_native_placement=require_native_placement)
        elif require_catalog_matrix or require_native_placement:
            raise ValueError("catalog_matrix evidence is required")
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
    parser.add_argument("--require-catalog-matrix", action="store_true",
                        help="require a clean standard benchmark for every selected generation model")
    parser.add_argument("--require-native-placement", action="store_true",
                        help="require native placement logs for every model in the standard matrix")
    for key in IDENTITIES:
        parser.add_argument("--" + key.replace("_", "-"), required=True)
    args = parser.parse_args()
    try:
        receipt = json.loads(args.receipt.read_bytes())
        verify(receipt, {key: getattr(args, key) for key in IDENTITIES},
               require_catalog_matrix=args.require_catalog_matrix,
               require_native_placement=args.require_native_placement)
    except (OSError, ValueError) as exc:
        print(f"verify_release: {exc}", file=sys.stderr)
        return 1
    print("Native release receipt passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
