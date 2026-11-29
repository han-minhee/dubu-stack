#!/usr/bin/env python3
"""Run independent, counterbalanced Strix Halo timing blocks."""

import argparse
from pathlib import Path
import time

from halo_llm.common import identity, read_json, require, save_json
from strix_frontier import CACHE, MeasuredRunner, RUNTIME, host_counters, native_identity, trial_label


def orders(labels, blocks):
    labels = list(labels)
    for block in range(blocks):
        offset = (block // 2) % len(labels)
        rotated = labels[offset:] + labels[:offset]
        yield rotated if block % 2 == 0 else rotated[::-1]


def cool():
    deadline = time.monotonic() + 180
    while True:
        temperatures = {key: temperature for key, temperature in host_counters().items()
                        if key.endswith("_millicelsius")}
        require("amdgpu_millicelsius" in temperatures and len(temperatures) > 1,
                "GPU and package thermal telemetry required for timing")
        if max(temperatures.values()) <= 65000:
            return
        require(time.monotonic() < deadline, "device did not cool before the next timing arm")
        time.sleep(4)


def run(manifest, output):
    output.mkdir(parents=True, exist_ok=True)
    models = manifest["models"]
    require(len(models) >= 2 and manifest["blocks"] >= 8, "need at least two artifacts and eight blocks")
    for label in models:
        trial_label(label)
    lock = {
        "schema": 1,
        "manifest": manifest,
        "identities": {label: identity(Path(model)) for label, model in models.items()},
        "tools": native_identity(),
    }
    bound = output / "input.json"
    require(not bound.exists() or read_json(bound) == lock, "timing inputs changed after initialization")
    save_json(bound, lock)
    runner = MeasuredRunner(RUNTIME)
    speed = {**manifest["speed"], "repetitions": 1}
    samples = {label: {} for label in models}
    rejected = []
    for index, order in enumerate(orders(models, manifest["blocks"])):
        block = f"block-{index + 1:02d}"
        prefix = output / block
        prefix.mkdir(exist_ok=True)
        receipt = prefix / "receipt.json"
        if receipt.exists():
            result = read_json(receipt)
        else:
            result = {"arms": {}, "eligible": True, "order": order}
            for label in order:
                cool()
                path = prefix / f"{label}.log"
                result["arms"][label] = runner.bench(Path(models[label]), speed, CACHE, path)
                telemetry = read_json(path.with_suffix(".host.json"))
                for counter in ("pswpin", "pswpout"):
                    if counter not in telemetry["before"] or telemetry["before"][counter] != telemetry["after"].get(counter):
                        result["eligible"] = False
                temperatures = [value for key, value in telemetry["peak"].items() if key.endswith("_millicelsius")]
                if max(temperatures, default=90000) >= 90000:
                    result["eligible"] = False
            save_json(receipt, result)
        if not result["eligible"]:
            rejected.append(block)
            continue
        for label, arm in result["arms"].items():
            for cell, row in arm["cells"].items():
                samples[label].setdefault(cell, {})[block] = row["median_tps"]
    save_json(output / "samples.json", {"samples": samples, "rejected_blocks": rejected})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(read_json(args.manifest), args.output)


if __name__ == "__main__":
    main()
