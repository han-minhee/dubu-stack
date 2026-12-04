"""Pareto fronts over size, KLD, decode and prefill, plus the noise-aware win rule.

Exploration uses the exact measured front. The verdict
"candidate beats reference" uses the spec's ``win`` rule (``beats``): no larger
than the reference, mean KLD significantly lower, top-token agreement, tail KLD,
every corpus and long context no worse, and decode and prefill within a floor.
"""

from dataclasses import dataclass, field
import math
import statistics

SIZE_MARGIN = 0.005  # half a percent of bytes counts as a real size win in dominance
DEFAULT_RULE = {"size_slack_pct": 0.0, "z": 1.96, "top_p_no_worse": True, "kld_p99_tolerance_pct": 2.0,
                "worst_corpus_no_worse": True, "long_ctx_no_worse": True, "decode_floor_pct": -2.0,
                "prefill_floor_pct": -5.0, "all_speed_cells_no_worse": False}


@dataclass(frozen=True)
class Point:
    id: str
    bytes: int
    kld: float
    kld_se: float = 0.0
    tps: float = 0.0
    tps_samples: tuple = ()
    kind: str = "candidate"
    top_p: float = None
    top_p_se: float = 0.0
    kld_p99: float = None
    corpora: tuple = field(default=(), compare=False)   # ((name, kld, kld_se), ...)
    long_kld: float = None
    long_kld_se: float = 0.0
    prefill: float = 0.0
    prefill_samples: tuple = ()
    speed_cells: tuple = field(default=(), compare=False)

    @classmethod
    def from_receipt(cls, id, receipt, kind="candidate"):
        from .evaluate import prefill_of, speed_of
        quality = receipt["quality"]
        tps, samples = speed_of(receipt) if "speed" in receipt else (0.0, ())
        prefill, prefill_samples = prefill_of(receipt) if "speed" in receipt else (0.0, ())
        per_corpus = tuple(sorted((name, item["kld"], item.get("kld_se", 0.0))
                                  for name, item in receipt.get("corpora", {}).items() if "kld" in item))
        long = receipt.get("long", {}).get("quality", {})
        speed_cells = tuple(sorted((cell, data["median_tps"])
                                   for cell, data in receipt.get("speed", {}).get("cells", {}).items()))
        return cls(id, receipt["bytes"], quality["kld"], quality.get("kld_se", 0.0), tps, tuple(samples), kind,
                   quality.get("same_top_p"), quality.get("same_top_p_se", 0.0), quality.get("kld_p99"),
                   per_corpus, long.get("kld"), long.get("kld_se", 0.0), prefill, tuple(prefill_samples), speed_cells)


def _se(samples):
    if len(samples) < 2:
        return 0.0
    return statistics.stdev(samples) / math.sqrt(len(samples))


def compare(a, b, z=1.96):
    """Per-objective verdicts for a against b: 1 better, 0 tie (within noise), -1 worse."""
    size = 1 if a.bytes < b.bytes * (1 - SIZE_MARGIN) else -1 if a.bytes > b.bytes * (1 + SIZE_MARGIN) else 0
    band = z * math.hypot(a.kld_se, b.kld_se)
    kld = 1 if a.kld < b.kld - band else -1 if a.kld > b.kld + band else 0
    if a.tps and b.tps:
        noise = z * math.hypot(_se(a.tps_samples), _se(b.tps_samples))
        speed = 1 if a.tps > b.tps + noise else -1 if a.tps < b.tps - noise else 0
    else:
        speed = 0
    verdict = {"size": size, "kld": kld, "speed": speed}
    if a.prefill and b.prefill:
        noise = z * math.hypot(_se(a.prefill_samples), _se(b.prefill_samples))
        difference = a.prefill - b.prefill
        verdict["prefill"] = 1 if difference > noise else -1 if difference < -noise else 0
    return verdict


def dominates(a, b, z=1.96):
    verdict = compare(a, b, z)
    return min(verdict.values()) >= 0 and max(verdict.values()) == 1


def _within_floor(a_value, a_samples, b_value, b_samples, floor_pct, z):
    if floor_pct is None or not a_value or not b_value:
        return True
    noise = z * math.hypot(_se(a_samples), _se(b_samples))
    return a_value >= b_value * (1 + floor_pct / 100) - noise


def beats(a, b, rule=None):
    """Return ``(verdict, checks)`` for candidate ``a`` against reference ``b`` under the win rule."""
    rule = {**DEFAULT_RULE, **(rule or {})}
    z = rule["z"]
    slack = rule["size_slack_pct"]
    noise = z * math.hypot(a.kld_se, b.kld_se)
    checks = {
        "kld": a.kld <= b.kld * 1.02 + noise if slack is None else a.kld < b.kld - noise,
    }
    if slack is not None:
        checks["size"] = a.bytes <= b.bytes * (1 + slack / 100)
    else:
        objectives = compare(a, b, z)
        checks["improvement"] = any(gain == 1 for name, gain in objectives.items() if name != "size")
    if rule["top_p_no_worse"] and a.top_p is not None and b.top_p is not None:
        checks["top_p"] = a.top_p >= b.top_p - z * math.hypot(a.top_p_se, b.top_p_se)
    if rule["kld_p99_tolerance_pct"] is not None and a.kld_p99 is not None and b.kld_p99 is not None:
        checks["kld_p99"] = a.kld_p99 <= b.kld_p99 * (1 + rule["kld_p99_tolerance_pct"] / 100)
    if rule["worst_corpus_no_worse"] and a.corpora and b.corpora:
        theirs = {name: (kld, se) for name, kld, se in b.corpora}
        worse = [name for name, kld, se in a.corpora if name in theirs and
                 kld > theirs[name][0] + z * math.hypot(se, theirs[name][1])]
        checks["corpora"] = not worse
        if worse:
            checks["worse_corpora"] = worse
    if rule["long_ctx_no_worse"] and a.long_kld is not None and b.long_kld is not None:
        checks["long_ctx"] = a.long_kld <= b.long_kld + z * math.hypot(a.long_kld_se, b.long_kld_se)
    checks["decode"] = _within_floor(a.tps, a.tps_samples, b.tps, b.tps_samples, rule["decode_floor_pct"], z)
    checks["prefill"] = _within_floor(a.prefill, a.prefill_samples, b.prefill, b.prefill_samples,
                                      rule["prefill_floor_pct"], z)
    if rule["all_speed_cells_no_worse"]:
        observed, reference = dict(a.speed_cells), dict(b.speed_cells)
        checks["all_speed_cells"] = bool(reference) and observed.keys() == reference.keys() and all(
            observed[cell] >= speed for cell, speed in reference.items())
    verdict = all(value for key, value in checks.items() if key != "worse_corpora")
    return verdict, checks


def front(points, *, size_objective=True):
    """Exact (noise-free) non-dominated set."""
    points = list(points)
    use_prefill = all(point.prefill > 0 for point in points)

    def objectives(point):
        return (point.bytes if size_objective else 0, point.kld, -point.tps,
                -point.prefill if use_prefill else 0.0)

    measured = [(point, objectives(point)) for point in points]

    def better(a, b):
        return a != b and all(x <= y for x, y in zip(a, b))

    survivors = (point for point, values in measured if not any(better(other, values) for _, other in measured))
    if size_objective:
        return sorted(survivors, key=lambda point: (point.bytes, point.kld, point.id))
    return sorted(survivors, key=lambda point: (objectives(point), point.id))


def wins(candidates, references, rule=None):
    """For each reference, the candidates that beat it under the win rule."""
    return {ref.id: [c.id for c in candidates if beats(c, ref, rule)[0]] for ref in references}


def nearest_miss(candidates, ref, rule):
    """The lowest-KLD admitted candidate and the checks it failed."""
    fitting = [c for c in candidates if beats(c, ref, rule)[1].get("size", True)]
    if not fitting:
        return None
    best = min(fitting, key=lambda c: c.kld)
    _, checks = beats(best, ref, rule)
    return {"id": best.id, "bytes": best.bytes, "kld": best.kld,
            "failed": sorted(key for key, value in checks.items() if value is False)}


def report(candidates, references, rule=None):
    points = [*candidates, *references]
    pareto = front(points, size_objective={**DEFAULT_RULE, **(rule or {})}["size_slack_pct"] is not None)
    beaten = wins(candidates, references, rule)
    rows = []
    for ref in references:
        best = sorted((c for c in candidates if c.id in beaten[ref.id]), key=lambda c: (c.kld, c.bytes))
        rows.append({"reference": ref.id, "bytes": ref.bytes, "kld": ref.kld, "tps": ref.tps,
                     "dominated_by": [c.id for c in best],
                     "nearest_miss": None if best else nearest_miss(candidates, ref, rule),
                     "best": None if not best else {
                         "id": best[0].id, "bytes": best[0].bytes, "kld": best[0].kld, "tps": best[0].tps,
                         "kld_change_pct": 100 * (best[0].kld / ref.kld - 1) if ref.kld else None,
                         "size_change_pct": 100 * (best[0].bytes / ref.bytes - 1),
                         "tps_change_pct": 100 * (best[0].tps / ref.tps - 1) if ref.tps else None,
                         "checks": beats(best[0], ref, rule)[1]}})
    return {"front": [p.id for p in pareto], "references": rows, "rule": {**DEFAULT_RULE, **(rule or {})},
            "all_references_beaten": all(row["dominated_by"] for row in rows)}


def markdown(summary, points):
    by_id = {p.id: p for p in points}
    gib = 1024 ** 3
    lines = ["| Reference | GiB | KLD | tok/s | Best Unsown candidate | GiB | KLD | tok/s |",
             "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    for row in summary["references"]:
        best = row["best"]
        if best is None:
            miss = row.get("nearest_miss")
            tail = "not beaten | | | " if miss is None else (
                f"not beaten; closest `{miss['id']}` failed {', '.join(miss['failed'])} | "
                f"{miss['bytes'] / gib:.2f} | {miss['kld']:.4f} | ")
        else:
            tail = f"`{best['id']}` | {best['bytes'] / gib:.2f} | {best['kld']:.4f} | {best['tps']:.1f}"
        lines.append(f"| `{row['reference']}` | {row['bytes'] / gib:.2f} | {row['kld']:.4f} | {row['tps']:.1f} | {tail} |")
    attribution = summary.get("attribution")
    if attribution:
        lines += ["", "Gap attribution (KLD): calibration and source effect = replica − reference; "
                      "allocation effect = best − replica.", "",
                  "| Reference | Reference KLD | Best replica | Replica KLD | Best candidate KLD | Calibration Δ | Allocation Δ |",
                  "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
        for row in attribution:
            def fmt(value):
                return "" if value is None else f"{value:+.4f}"
            lines.append(f"| `{row['reference']}` | {row['reference_kld']:.4f} | "
                         f"{'' if row['replica'] is None else '`' + row['replica'] + '`'} | "
                         f"{'' if row['replica_kld'] is None else format(row['replica_kld'], '.4f')} | "
                         f"{'' if row['best_kld'] is None else format(row['best_kld'], '.4f')} | "
                         f"{fmt(row['calibration_delta'])} | {fmt(row['allocation_delta'])} |")
    corpora = summary.get("corpora")
    if corpora:
        names = sorted({name for item in corpora.values() for name in item})
        lines += ["", "Per-corpus KLD:", "", "| Point | " + " | ".join(names) + " |",
                  "| --- |" + " ---: |" * len(names)]
        for pid, item in corpora.items():
            lines.append(f"| `{pid}` | " + " | ".join(f"{item[n]:.4f}" if n in item else "" for n in names) + " |")
    lines += ["", "Pareto front by size, KLD and throughput", ""]
    lines += [f"- `{pid}` ({by_id[pid].kind}): {by_id[pid].bytes / gib:.2f} GiB, KLD {by_id[pid].kld:.4f}, "
              f"{by_id[pid].tps:.1f} decode tok/s"
              + (f", {by_id[pid].prefill:.1f} prefill tok/s" if by_id[pid].prefill else "")
              for pid in summary["front"]]
    return "\n".join(lines) + "\n"
