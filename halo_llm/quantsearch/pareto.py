"""Pareto fronts over size, KLD and decode speed, with noise-aware dominance.

Objectives: bytes (minimize, exact), mean KLD (minimize, standard error from
llama-perplexity) and decode tok/s (maximize, llama-bench samples).
"""

from dataclasses import dataclass
import math
import statistics

SIZE_MARGIN = 0.005  # half a percent of bytes counts as a real size win


@dataclass(frozen=True)
class Point:
    id: str
    bytes: int
    kld: float
    kld_se: float = 0.0
    tps: float = 0.0
    tps_samples: tuple = ()
    kind: str = "candidate"

    @classmethod
    def from_receipt(cls, id, receipt, kind="candidate"):
        from .evaluate import speed_of
        quality = receipt["quality"]
        tps, samples = speed_of(receipt) if "speed" in receipt else (0.0, ())
        return cls(id, receipt["bytes"], quality["kld"], quality.get("kld_se", 0.0), tps, tuple(samples), kind)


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
    return {"size": size, "kld": kld, "speed": speed}


def dominates(a, b, z=1.96):
    verdict = compare(a, b, z)
    return min(verdict.values()) >= 0 and max(verdict.values()) == 1


def front(points):
    """Exact (noise-free) non-dominated set, sorted by size."""
    def better(a, b):
        no_worse = a.bytes <= b.bytes and a.kld <= b.kld and a.tps >= b.tps
        return no_worse and (a.bytes < b.bytes or a.kld < b.kld or a.tps > b.tps)
    return sorted((p for p in points if not any(better(q, p) for q in points if q is not p)),
                  key=lambda p: (p.bytes, p.kld))


def wins(candidates, references, z=1.96):
    """For each reference, the candidates that dominate it under noise."""
    return {ref.id: [c.id for c in candidates if dominates(c, ref, z)] for ref in references}


def report(candidates, references, z=1.96):
    points = [*candidates, *references]
    pareto = front(points)
    beaten = wins(candidates, references, z)
    rows = []
    for ref in references:
        best = sorted((c for c in candidates if c.id in beaten[ref.id]), key=lambda c: (c.kld, c.bytes))
        rows.append({"reference": ref.id, "bytes": ref.bytes, "kld": ref.kld, "tps": ref.tps,
                     "dominated_by": [c.id for c in best],
                     "best": None if not best else {
                         "id": best[0].id, "bytes": best[0].bytes, "kld": best[0].kld, "tps": best[0].tps,
                         "kld_change_pct": 100 * (best[0].kld / ref.kld - 1) if ref.kld else None,
                         "size_change_pct": 100 * (best[0].bytes / ref.bytes - 1),
                         "tps_change_pct": 100 * (best[0].tps / ref.tps - 1) if ref.tps else None}})
    return {"front": [p.id for p in pareto], "references": rows,
            "all_references_beaten": all(row["dominated_by"] for row in rows)}


def markdown(summary, points):
    by_id = {p.id: p for p in points}
    gib = 1024 ** 3
    lines = ["| Reference | GiB | KLD | tok/s | Best Halo candidate | GiB | KLD | tok/s |",
             "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    for row in summary["references"]:
        best = row["best"]
        tail = "not beaten | | | " if best is None else (
            f"`{best['id']}` | {best['bytes'] / gib:.2f} | {best['kld']:.4f} | {best['tps']:.1f}")
        lines.append(f"| `{row['reference']}` | {row['bytes'] / gib:.2f} | {row['kld']:.4f} | {row['tps']:.1f} | {tail} |")
    lines += ["", "Pareto front (size, KLD, decode tok/s):", ""]
    lines += [f"- `{pid}` ({by_id[pid].kind}): {by_id[pid].bytes / gib:.2f} GiB, KLD {by_id[pid].kld:.4f}, "
              f"{by_id[pid].tps:.1f} tok/s" for pid in summary["front"]]
    return "\n".join(lines) + "\n"
