"""Score locked controls with paired, simultaneous noninferiority bounds."""

from bisect import bisect_right
from math import exp, floor, isfinite, lgamma, log, log1p
from random import Random
from statistics import median
import struct

from ..common import require


def percentile(values, fraction):
    return _sorted_percentile(sorted(values), fraction)


def _sorted_percentile(ordered, fraction):
    position = fraction * (len(ordered) - 1)
    index = int(position)
    return ordered[index] + (ordered[min(index + 1, len(ordered) - 1)] - ordered[index]) * (position - index)


def load_kld_blocks(path, block_ids):
    """Read the native ordered f32 block export for a locked input manifest."""
    raw = path.read_bytes()
    require(len(raw) >= 8, "truncated KLD blocks")
    blocks, tokens = struct.unpack_from("<II", raw)
    require(blocks == len(block_ids) == len(set(block_ids)) and tokens > 0 and
            len(raw) == 8 + 4 * blocks * tokens, "KLD blocks differ from the input manifest")
    return {block_id: struct.unpack_from(f"<{tokens}f", raw, 8 + 4 * index * tokens)
            for index, block_id in enumerate(block_ids)}


def relative_gain(candidate, control, lower_is_better):
    require(control > 0, "relative metric needs a positive control")
    direction = -1 if lower_is_better else 1
    return direction * 100 * (candidate - control) / control


def tail_sampler(blocks):
    """Compute pooled p99 by looking up ranks in sorted blocks."""
    blocks = [sorted(block) for block in blocks]
    values = sorted({value for block in blocks for value in block})

    def summarize(indices):
        selected = [blocks[index] for index in indices]
        position = 0.99 * (sum(map(len, selected)) - 1)

        def rank(index):
            lo, hi = 0, len(values) - 1
            while lo < hi:
                pivot = (lo + hi) // 2
                count = sum(bisect_right(block, values[pivot]) for block in selected)
                if count > index:
                    hi = pivot
                else:
                    lo = pivot + 1
            return values[lo]

        lower = floor(position)
        a = rank(lower)
        return a + (rank(lower + 1) - a) * (position - lower) if position > lower else a

    return summarize


def resample(blocks, kind):
    if kind == "speed":
        return lambda indices: median(blocks[index] for index in indices)
    if kind == "mean-kld":
        totals = [sum(block) for block in blocks]
        sizes = [len(block) for block in blocks]
        return lambda indices: sum(totals[i] for i in indices) / sum(sizes[i] for i in indices)
    return tail_sampler(blocks)


def bootstrap(candidate, control, kind, alpha, seed, draws):
    """Pair by document or run block. KLD uses every token in each selected block."""
    count = len(control)
    if kind != "speed":
        require(all(len(a) == len(b) and a for a, b in zip(candidate, control)),
                "paired KLD blocks have different token counts")
    candidate_stat = resample(candidate, kind)
    control_stat = resample(control, kind)

    def gain(indices):
        return relative_gain(candidate_stat(indices), control_stat(indices), kind != "speed")

    rng = Random(seed)
    indices = range(count)
    observed = gain(indices)
    estimates = sorted(gain(rng.choices(indices, k=count)) for _ in range(draws))
    return observed, _sorted_percentile(estimates, alpha / 2), _sorted_percentile(estimates, 1 - alpha / 2)


def count_bounds(events, count, tail):
    """Clopper–Pearson bounds for a discordant outcome probability."""
    def bound(k, target):
        log_factorial = lgamma(count + 1)
        weights = [log_factorial - lgamma(i + 1) - lgamma(count - i + 1) for i in range(k + 1)]
        lo, hi = 0.0, 1.0
        for _ in range(36):
            p = (lo + hi) / 2
            log_p, log_q = log(p), log1p(-p)
            cdf = sum(exp(weight + i * log_p + (count - i) * log_q) for i, weight in enumerate(weights))
            if cdf > target:
                lo = p
            else:
                hi = p
        return (lo + hi) / 2

    return (bound(events - 1, 1 - tail) if events else 0.0,
            bound(events, tail) if events < count else 1.0)


def task_gain(candidate, control, alpha):
    require(all(value in (0, 1) for value in (*candidate, *control)), "tasks must be scored pass or fail")
    wins = sum(a > b for a, b in zip(candidate, control))
    losses = sum(a < b for a, b in zip(candidate, control))
    n = len(control)
    win_lo, win_hi = count_bounds(wins, n, alpha / 4)
    loss_lo, loss_hi = count_bounds(losses, n, alpha / 4)
    return 100 * (wins - losses) / n, 100 * (win_lo - loss_hi), 100 * (win_hi - loss_lo)


def compare(candidate, control, metrics, *, required_profiles=("1-node",),
            confidence=0.95, seed=20261130, draws=20000):
    """Receipts carry exact bytes and values indexed by an agreed block or task ID."""
    require(metrics and 0 < confidence < 1, "invalid confirmation protocol")
    result = {"bytes_delta": candidate["bytes"] - control["bytes"], "metrics": {}, "missing": []}
    fit = candidate.get("fits", {})
    result["fit"] = {profile: fit.get(profile) for profile in required_profiles}
    result["missing"].extend(f"fit/{profile}" for profile, value in result["fit"].items() if value is None)
    alpha = (1 - confidence) / len(metrics)
    require(draws * alpha / 2 >= 10, "too few bootstrap draws for the simultaneous interval")
    for name, kind in metrics.items():
        a = candidate["samples"].get(name)
        b = control["samples"].get(name)
        if not a or not b or set(a) != set(b) or len(a) < 2:
            result["missing"].append(name)
            continue
        keys = sorted(a)
        a, b = [a[key] for key in keys], [b[key] for key in keys]
        if kind == "task":
            observed, lower, upper = task_gain(a, b, alpha)
        else:
            require(kind in ("speed", "mean-kld", "p99-kld"), f"unknown metric type {kind}")
            observed, lower, upper = bootstrap(a, b, kind, alpha, seed, draws)
        require(all(isfinite(value) for value in (observed, lower, upper)), f"{name}: nonfinite estimate")
        result["metrics"][name] = {"gain": observed, "lower": lower, "upper": upper,
                                   "margin": 3.0 if kind == "task" else 2.0, "pairs": len(keys)}
    failed = [name for name, row in result["metrics"].items() if row["upper"] < -row["margin"]]
    uncertain = [name for name, row in result["metrics"].items() if row["lower"] < -row["margin"]]
    fit_failures = [f"fit/{profile}" for profile, value in result["fit"].items() if value is False]
    result["failed"] = fit_failures + failed
    result["uncertain"] = uncertain
    improves = any(row["lower"] > 0 for row in result["metrics"].values())
    if fit_failures:
        verdict = "does-not-fit"
    elif failed:
        verdict = "tradeoff"
    elif result["missing"] or uncertain:
        verdict = "inconclusive"
    else:
        verdict = "win" if improves else "no-credible-gain"
    result["verdict"] = verdict
    return result
