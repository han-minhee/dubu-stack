#!/usr/bin/env python3
"""Collect a private release receipt from completed native-run evidence."""
import argparse
import json
import math
from pathlib import Path
import re

from verify_release import verify_sdk


COUNTERS = ("pswpin", "pswpout", "oom_kill")
ROLES = ("head", "worker")
MODES = ("single", "tcp", "direct_one", "bond")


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


def collect(descriptor):
    root = descriptor.resolve().parent
    source = json.loads(descriptor.read_text())
    seen_benchmarks = set()
    model = None

    def load(path, *, text=False, benchmark=False):
        if not isinstance(path, str) or not path or Path(path).is_absolute():
            raise ValueError("evidence paths must be relative to the descriptor")
        resolved = (root / path).resolve()
        check(resolved.is_relative_to(root), "evidence path is outside the descriptor directory")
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
    verify_sdk(sdk, profiles, model)
    sdk_receipt = {key: sdk[key] for key in ("routes_checked", "embeddings_status", "sse")}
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
