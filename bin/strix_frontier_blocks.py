#!/usr/bin/env python3
"""Run independent, counterbalanced Strix Halo timing blocks."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import time

from unsown_llm.common import read_json, require, save_json
from unsown_llm.quantsearch.evaluate import artifact_identity
from strix_frontier import CACHE, MeasuredRunner, RUNTIME, host_counters, native_identity, trial_label
from strix_thermal import DEFAULT_WATTS, govern_process


STRIX_32K_SPEED = (
    {"prompts": [16, 512, 2048, 8192], "tokens": 128, "depths": [0, 2048, 16384]},
    {"prompts": [16384], "tokens": 0, "depths": [16384]},
    {"prompts": [32768], "tokens": 0, "depths": [0]},
    {"prompts": [0], "tokens": 128, "depths": [32640]},
)


def orders(labels, blocks):
    labels = list(labels)
    for block in range(blocks):
        offset = 0 if len(labels) == 2 else (block // 2) % len(labels)
        rotated = labels[offset:] + labels[:offset]
        yield rotated if block % 2 == 0 else rotated[::-1]


def cool():
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        temperatures = {key: temperature for key, temperature in host_counters().items()
                        if key.endswith("_millicelsius")}
        require("amdgpu_millicelsius" in temperatures and len(temperatures) > 1,
                "GPU and package thermal telemetry required for timing")
        if max(temperatures.values()) <= 65000:
            return
        time.sleep(4)


@contextmanager
def arm_environment(settings):
    previous = {name: os.environ.get(name) for name in settings}
    try:
        os.environ.update(settings)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class TimedRunner(MeasuredRunner):
    def __init__(self, runtime, watts=DEFAULT_WATTS):
        super().__init__(runtime)
        self.watts = watts

    def execute(self, command, log, *, separate_stderr=False):
        cool()
        command = list(map(str, command))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.with_suffix(".command").write_text(" ".join(command) + "\n", encoding="utf-8")
        stderr_path = log.with_suffix(".stderr.log") if separate_stderr else os.devnull
        with (log.open("wb") as stdout, open(stderr_path, "wb") as stderr,
              subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout,
                               stderr=stderr if separate_stderr else subprocess.STDOUT) as process):
            deadline = time.monotonic() + self.timeout
            try:
                with govern_process(process, log.with_suffix(".thermal.jsonl"), watts=self.watts) as thermal:
                    while process.poll() is None:
                        require(time.monotonic() < deadline, "native timing timed out")
                        time.sleep(0.25)
                save_json(log.with_suffix(".governor.json"), thermal)
                require(not thermal["emergency"], "native timing reached the 90°C emergency limit")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            require(process.returncode == 0, f"native timing failed, see {log}")
        return log.read_text(encoding="utf-8")


def bench_arm(model, manifest, arm, prefix):
    capacity = manifest.get("context_capacity")
    runner = TimedRunner(arm.get("runtime", RUNTIME), manifest.get("power_target_watts", DEFAULT_WATTS))
    options = (STRIX_32K_SPEED if capacity == 32768 and "speed" not in manifest
               else (manifest["speed"],))
    cells, failures, thermal = {}, [], {}
    for index, speed in enumerate(options):
        log = prefix.with_suffix(f".{index + 1}.log")
        row = runner.bench(model, {**speed, "repetitions": 1}, arm.get("cache", CACHE), log)
        require(not cells.keys() & row["cells"].keys(), "repeated timing cell")
        if capacity is not None:
            stderr = log.with_suffix(".stderr.log").read_text(encoding="utf-8", errors="replace")
            require(f"fixed context capacity = {capacity}" in stderr, "measurement bench lacks the context override")
        cells.update(row["cells"])
        thermal[log.name] = read_json(log.with_suffix(".governor.json"))
        telemetry = read_json(log.with_suffix(".host.json"))
        for counter in ("pswpin", "pswpout", "oom_kill"):
            if counter not in telemetry["before"] or telemetry["before"][counter] != telemetry["after"].get(counter):
                failures.append(f"{log.name}: missing or changed {counter}")
        if capacity is not None and not any(key.endswith("_mhz") for key in telemetry["peak"]):
            failures.append(f"{log.name}: missing clock telemetry")
    if capacity == 32768 and "speed" not in manifest:
        expected = {f"d{depth}-p{prompt}-g{generated}"
                    for speed in STRIX_32K_SPEED for depth in speed["depths"]
                    for prompt, generated in ([(p, 0) for p in speed["prompts"] if p] +
                                              ([(0, speed["tokens"])] if speed["tokens"] else []))}
        require(cells.keys() == expected, "native timing cells differ from the 32K protocol")
    return {"cells": cells, "failures": failures, "thermal": thermal}


def run(manifest, output):
    output.mkdir(parents=True, exist_ok=True)
    models = manifest["models"]
    require(len(models) >= 2 and manifest["blocks"] >= 8, "need at least two artifacts and eight blocks")
    for label in models:
        trial_label(label)
    arms = manifest.get("arms", {})
    require(set(arms) <= models.keys(), "settings for an unknown timing arm")
    capacity = manifest.get("context_capacity")
    shared_env = {"LLAMA_BENCH_CONTEXT_CAPACITY": str(capacity)} if capacity is not None else {}
    tools = {}
    for label in models:
        with arm_environment({**arms.get(label, {}).get("env", {}), **shared_env}):
            tools[label] = native_identity()
    lock = {
        "schema": 1,
        "manifest": manifest,
        "identities": {label: artifact_identity(Path(model)) for label, model in models.items()},
        "tools": tools,
    }
    bound = output / "input.json"
    require(not bound.exists() or read_json(bound) == lock, "timing inputs changed after initialization")
    save_json(bound, lock)
    samples = {label: {} for label in models}
    rejected = []
    eligible = 0
    max_attempts = manifest.get("max_attempts", manifest["blocks"])
    require(max_attempts >= manifest["blocks"], "attempt budget is smaller than block count")
    for index, order in enumerate(orders(models, max_attempts)):
        block = f"block-{index + 1:02d}"
        prefix = output / block
        prefix.mkdir(exist_ok=True)
        receipt = prefix / "receipt.json"
        if receipt.exists():
            result = read_json(receipt)
        else:
            result = {"arms": {}, "eligible": True, "order": order, "failures": []}
            for label in order:
                arm = arms.get(label, {})
                try:
                    with arm_environment({**arm.get("env", {}), **shared_env}):
                        result["arms"][label] = bench_arm(Path(models[label]), manifest, arm, prefix / label)
                    result["failures"].extend(result["arms"][label]["failures"])
                except (OSError, ValueError) as error:
                    result["failures"].append(f"{label}: {error}")
                    break
            result["eligible"] = not result["failures"]
            save_json(receipt, result)
        if not result["eligible"]:
            rejected.append(block)
            continue
        for label, arm in result["arms"].items():
            for cell, row in arm["cells"].items():
                samples[label].setdefault(cell, {})[block] = row["median_tps"]
        eligible += 1
        if eligible >= manifest["blocks"]:
            break
    save_json(output / "samples.json", {"samples": samples, "rejected_blocks": rejected,
                                       "eligible_blocks": eligible, "complete": eligible == manifest["blocks"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(read_json(args.manifest), args.output)


if __name__ == "__main__":
    main()
