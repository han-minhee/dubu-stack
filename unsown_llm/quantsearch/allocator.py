"""Turn a group sensitivity table into per-group type assignments at a size budget.

Model: total KLD ~ base KLD + sum over groups of a per-group cost that scales
with quantization noise power, c_g * 2^(-2 * bpw). Measured points override the
fit. Decode time on bandwidth-bound gfx1151 ~ sum(bytes_t / efficiency_t).
A multiple-choice knapsack minimizes KLD + lambda * time under the byte budget.
"""

import math
from statistics import fmean

from ..common import require
from . import ggml


def noise(name):
    return 2.0 ** (-2.0 * ggml.bits_per_weight(name))


def slope(base, points):
    """Least-squares slope through the origin of KLD delta vs (noise(t) - noise(base))."""
    pairs = [(noise(t) - noise(base), d) for t, d in points.items() if noise(t) != noise(base)]
    denominator = sum(x * x for x, _ in pairs)
    return max(0.0, sum(x * d for x, d in pairs) / denominator) if denominator else 0.0


def slopes(groups, base, measured):
    return {group.id: slope(base, measured.get(group.id, {})) for group in groups}


def fit_costs(groups, base, measured):
    """Per-group predicted KLD delta (vs all-base) for every allowed type.

    ``measured[group_id][type] = observed KLD delta`` from the sensitivity sweep.
    """
    table = {}
    for group in groups:
        points = measured.get(group.id, {})
        fitted = slope(base, points)
        costs = {}
        for kind in group.types:
            costs[kind] = points.get(kind, fitted * (noise(kind) - noise(base)))
        costs[base] = 0.0 if base in group.types else costs.get(base, 0.0)
        table[group.id] = costs
    return table


def balanced_costs(corpus_costs, anchor_kld):
    """Give each corpus equal weight in relative KLD change from its anchor."""
    scales = {name: max(anchor_kld[name], 1e-6) for name in corpus_costs}
    template = next(iter(corpus_costs.values()))
    balanced = {}
    for group, row in template.items():
        balanced[group] = {kind: fmean(costs[group][kind] / scales[name] for name, costs in corpus_costs.items())
                           for kind in row}
    return balanced


def allocate(groups, shapes, costs, budget_bytes, *, fixed_bytes=0, efficiency=None, lam=0.0, buckets=2048):
    """Minimize predicted KLD + lam * relative decode time subject to total bytes <= budget."""
    efficiency = efficiency or {}
    available = budget_bytes - fixed_bytes
    require(available > 0, "budget is smaller than the unquantized tensors")
    unit = max(1, math.ceil(available / buckets))
    options = []
    total_time = 0.0
    for group in groups:
        row = []
        for kind in group.types:
            size = group.bytes_for(kind, shapes)
            time = size / efficiency.get(kind, 1.0)
            row.append((kind, size, time))
        options.append(row)
        total_time += min(t for _, _, t in row)
    scale = 1.0 / max(total_time, 1.0)
    # Bucketed weights round down, so check the exact byte total and shrink capacity until it fits.
    capacity = buckets + len(groups)
    while capacity >= 0:
        assignment = _knapsack(groups, options, costs, lam * scale, unit, capacity)
        used = sum(size for row, group in zip(options, groups) for kind, size, _ in row
                   if kind == assignment[group.id])
        if used <= available:
            return assignment
        capacity -= max(1, (used - available) // unit)
    raise ValueError("budget cannot fit the groups at their smallest types")


def _knapsack(groups, options, costs, speed_weight, unit, capacity):
    infinity = float("inf")
    dp = [0.0] * (capacity + 1)  # dp[b]: best score using at most b buckets
    choice = []
    for group, row in zip(groups, options):
        nxt = [infinity] * (capacity + 1)
        pick = [None] * (capacity + 1)
        for kind, size, time in row:
            weight = size // unit
            score = costs[group.id][kind] + speed_weight * time
            for b in range(weight, capacity + 1):
                value = dp[b - weight] + score
                if value < nxt[b]:
                    nxt[b], pick[b] = value, kind
        dp = nxt
        choice.append(pick)
        require(dp[capacity] < infinity, f"budget cannot fit group {group.id} at its smallest type")
    assignment = {}
    b = min(range(capacity + 1), key=lambda i: (dp[i], i))
    for index in range(len(groups) - 1, -1, -1):
        kind = choice[index][b]
        assignment[groups[index].id] = kind
        b -= next(size for k, size, _ in options[index] if k == kind) // unit
    return assignment


def predicted(groups, costs, assignment):
    return sum(costs[group.id][assignment[group.id]] for group in groups)


def frontier(groups, shapes, costs, budgets, *, fixed_bytes=0, efficiency=None, lambdas=(0.0, 0.05, 0.2)):
    """Unique assignments over a grid of byte budgets and speed weights."""
    seen, result = set(), []
    for budget in budgets:
        for lam in lambdas:
            try:
                assignment = allocate(groups, shapes, costs, budget, fixed_bytes=fixed_bytes,
                                      efficiency=efficiency, lam=lam)
            except ValueError:
                continue
            key = tuple(sorted(assignment.items()))
            if key not in seen:
                seen.add(key)
                result.append({"budget_bytes": budget, "lambda": lam, "assignment": assignment})
    return result
