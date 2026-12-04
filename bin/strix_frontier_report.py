#!/usr/bin/env python3
"""Summarize a matched screen under the quality and throughput objectives."""

import argparse
from pathlib import Path
import re

from unsown_llm.common import read_json, require, save_json
from unsown_llm.quantsearch.confirmation import bootstrap


WINDOW = re.compile(r"^\s*(\d+)\s+[\d.]+\s*±\s*[\d.]+\s+-?[\d.]+\s*±\s*[\d.]+"
                    r"\s+(-?[\d.]+)\s*±", re.M)


def window_means(path, chunks):
    cumulative = [(int(i), float(mean)) for i, mean in WINDOW.findall(path.read_text(encoding="utf-8"))]
    require([i for i, _ in cumulative] == list(range(1, chunks + 1)),
            "perplexity log has no complete sequence of cumulative KLD rows")
    previous = 0.0
    means = []
    for index, mean in cumulative:
        total = index * mean
        means.append([total - previous])
        previous = total
    return means


def objectives(row):
    measured = row["measurement"]
    result = {f"{name}/{metric}": values[metric]
              for name, values in measured["corpora"].items() for metric in ("kld", "kld_p99")}
    result.update({name: -values["median_tps"] for name, values in measured["speed"]["cells"].items()})
    return result


def report(directories, controls):
    trials = {}
    raw_logs = {}
    fingerprint = None
    for directory in directories:
        provenance = read_json(directory / "preflight.json")
        manifest = read_json(directory / "manifest.json")
        identity = ({key: provenance[key] for key in ("reference", "tools", "corpora")},
                    {key: manifest[key] for key in ("ctx", "chunks", "speed")})
        require(fingerprint is None or fingerprint == identity, "screen receipts have unmatched inputs or tools")
        fingerprint = identity
        for path in sorted(directory.glob("*/receipt.json")):
            row = read_json(path)
            label = row["measurement"]["label"]
            require(label not in trials, f"duplicate trial {label}")
            if "speed" in row["measurement"]:
                trials[label] = row
                raw_logs[label] = path.parent
    require(trials and set(controls) <= trials.keys(), "missing matched controls")
    measured = {label: objectives(row) for label, row in trials.items()}
    columns = next(iter(measured.values())).keys()
    require(all(columns == row.keys() for row in measured.values()), "incomplete matched objective cells")

    def dominates(left, right):
        return left != right and all(left[key] <= right[key] for key in columns)

    front = [label for label, row in measured.items()
             if not any(dominates(other, row) for other in measured.values())]
    comparisons = {}
    for control in controls:
        base = measured[control]
        comparisons[control] = {}
        for label, row in measured.items():
            if label in controls:
                continue
            gains = {key: 100 * (base[key] - row[key]) / abs(base[key]) for key in columns}
            corpora = trials[label]["measurement"]["corpora"]
            chunks = trials[label]["measurement"]["chunks"]
            intervals = {}
            if chunks >= 4:
                for name in corpora:
                    values = [window_means(raw_logs[trial] / f"kld-{name}.log", chunks)
                              for trial in (label, control)]
                    _, low, high = bootstrap(*values, "mean-kld", 0.05 / len(corpora), 20261130, 10000)
                    intervals[name] = {"lower_pct": low, "upper_pct": high, "paired_windows": chunks}
            comparisons[control][label] = {
                "bytes_delta": trials[label]["artifact"]["bytes"] - trials[control]["artifact"]["bytes"],
                "gain_pct": gains,
                "observed_regressions": sorted(key for key, value in gains.items() if value < -2),
                "mean_kld_window_intervals_from_rounded_logs": intervals,
            }
    return {"schema": 1, "stage": "screen", "front": front, "measurements": trials, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--control", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save_json(args.output, report(args.directories, args.control))


if __name__ == "__main__":
    main()
