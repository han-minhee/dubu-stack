"""A group-additive KLD model refit on every screen receipt.

    KLD ~ k0 + sum_g a_g * (e[t_g] - e[anchor])

``a_g >= 0`` is a group's sensitivity and ``e[t]`` a type's effective noise,
non-increasing in bits per weight, with ``e[anchor]`` fixed at the anchor's
``2^(-2*bpw)``. Alternating non-negative least squares fits both, with a ridge
pull toward the sensitivity-sweep prior so sparse groups stay sensible. Each
(group, type) cell also carries an exploration bonus that shrinks with the
number of receipts observing it. Pure Python: the coordinator has no numpy.
"""

import math

from . import allocator, ggml

RIDGE = 1e-3


def _solve(matrix, vector):
    """Solve a small dense symmetric positive-definite system (Gaussian elimination, partial pivoting)."""
    size = len(vector)
    rows = [list(matrix[i]) + [vector[i]] for i in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(rows[r][column]))
        rows[column], rows[pivot] = rows[pivot], rows[column]
        lead = rows[column][column]
        if abs(lead) < 1e-300:
            continue
        for r in range(column + 1, size):
            factor = rows[r][column] / lead
            if factor:
                row, top = rows[r], rows[column]
                for k in range(column, size + 1):
                    row[k] -= factor * top[k]
    result = [0.0] * size
    for i in range(size - 1, -1, -1):
        lead = rows[i][i]
        total = rows[i][size] - sum(rows[i][k] * result[k] for k in range(i + 1, size))
        result[i] = total / lead if abs(lead) >= 1e-300 else 0.0
    return result


def _solve_nonnegative(gram, linear, free=(), rounds=50):
    """Minimize 0.5 x'Qx - c'x with x >= 0 except indices in ``free`` (Lawson-Hanson active set)."""
    size = len(linear)
    free = set(free)
    active = set(range(size))   # variables allowed to be non-zero
    x = [0.0] * size
    for _ in range(rounds):
        index = sorted(active)
        sub = _solve([[gram[i][j] for j in index] for i in index], [linear[i] for i in index]) if index else []
        z = [0.0] * size
        for position, i in enumerate(index):
            z[i] = sub[position]
        negative = [i for i in index if i not in free and z[i] <= 0]
        if not negative:
            x = z
            # Re-admit a clamped variable whose gradient says it should grow.
            gradient = [linear[i] - sum(gram[i][j] * x[j] for j in range(size)) for i in range(size)]
            grow = [i for i in range(size) if i not in active and gradient[i] > 1e-12 * (abs(linear[i]) + 1e-30)]
            if not grow:
                return x
            active.add(max(grow, key=lambda i: gradient[i]))
            continue
        # Step from x toward z until the first variable hits zero, then clamp it.
        step = min((x[i] / (x[i] - z[i]) for i in negative if x[i] - z[i] > 0), default=0.0)
        x = [x[i] + step * (z[i] - x[i]) for i in range(size)]
        for i in list(active):
            if i not in free and x[i] <= 1e-15:
                active.discard(i)
                x[i] = 0.0
    return [max(0.0, v) if i not in free else v for i, v in enumerate(x)]


def _isotonic_decreasing(values, weights):
    """Pool adjacent violators: the closest non-increasing sequence."""
    blocks = []
    for value, weight in zip(values, weights):
        blocks.append([value, max(weight, 1e-12), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            value_b, weight_b, count_b = blocks.pop()
            value_a, weight_a, count_a = blocks.pop()
            total = weight_a + weight_b
            blocks.append([(value_a * weight_a + value_b * weight_b) / total, total, count_a + count_b])
    result = []
    for value, _, count in blocks:
        result.extend([value] * count)
    return result


class Surrogate:
    def __init__(self, groups, anchor, k0, sensitivity, effective, counts, sigma, observations):
        self.groups = groups
        self.anchor = anchor
        self.k0 = k0
        self.sensitivity = sensitivity
        self.effective = effective
        self.counts = counts
        self.sigma = sigma
        self.observations = observations

    def cost(self, group_id, kind):
        return self.sensitivity[group_id] * (self.effective[kind] - self.effective[self.anchor])

    def costs(self):
        """Per-group predicted KLD delta against the all-anchor recipe, for the knapsack."""
        return {g.id: {kind: self.cost(g.id, kind) for kind in g.types} for g in self.groups}

    def predict(self, assignment):
        return self.k0 + sum(self.cost(g.id, assignment[g.id]) for g in self.groups)

    def bonus(self, group_id, kind):
        """Optimism for rarely observed cells: sigma / sqrt(1 + receipts at that cell)."""
        return self.sigma / math.sqrt(1 + self.counts.get(group_id, {}).get(kind, 0))

    def to_json(self):
        return {"k0": self.k0, "anchor": self.anchor, "sensitivity": self.sensitivity, "effective": self.effective,
                "sigma": self.sigma, "observations": self.observations}


def prior_sensitivity(groups, anchor, measured, parents=None, elements=None):
    """Prior a_g from the sensitivity sweep; a split group takes its element share of the nearest measured ancestor."""
    parents = parents or {}
    elements = {**(elements or {}), **{g.id: g.elements for g in groups}}
    result = {}
    for group in groups:
        node = group.id
        while node is not None and not measured.get(node):
            node = parents.get(node)
        if node is None:
            result[group.id] = 0.0
        else:
            share = group.elements / max(elements.get(node, group.elements), 1)
            result[group.id] = allocator.slope(anchor, measured[node]) * share
    return result


def fit(groups, rows, anchor, prior, *, iterations=3, ridge=RIDGE, strength=None):
    """Fit the model to ``rows = [(assignment, kld)]`` (assignments over the current groups).

    ``strength`` multiplies the ridge per group: split bands that no receipt has
    told apart stay tied to their prior share instead of drifting arbitrarily.
    """
    strength = strength or {}
    ids = [g.id for g in groups]
    # A sensitivity probe can use a type outside the deployable palette.
    kinds = sorted({anchor} | {kind for g in groups for kind in g.types} |
                   {kind for assignment, _ in rows for kind in assignment.values()},
                   key=lambda kind: (ggml.bits_per_weight(kind), kind))
    effective = {kind: allocator.noise(kind) for kind in kinds}
    effective.setdefault(anchor, allocator.noise(anchor))
    counts = {}
    for assignment, _ in rows:
        for gid in ids:
            counts.setdefault(gid, {}).setdefault(assignment[gid], 0)
            counts[gid][assignment[gid]] += 1
    targets = [kld for _, kld in rows]
    scale = max(max(targets, default=0.0), 1e-9)
    sensitivity = {gid: prior.get(gid, 0.0) for gid in ids}
    k0 = min(targets, default=0.0)
    for _ in range(iterations):
        # Sensitivities (and intercept) with types fixed.
        columns = [[effective[assignment[gid]] - effective[anchor] for gid in ids] + [1.0]
                   for assignment, _ in rows]
        size = len(ids) + 1
        gram = [[0.0] * size for _ in range(size)]
        linear = [0.0] * size
        for row, target in zip(columns, targets):
            nonzero = [index for index, value in enumerate(row) if value]
            for i in nonzero:
                linear[i] += row[i] * target
                for j in nonzero:
                    gram[i][j] += row[i] * row[j]
        diagonal = [gram[i][i] for i in range(len(ids)) if gram[i][i] > 0]
        # Scale-free ridge toward the prior: a fraction of the mean feature energy.
        penalty = ridge * (sum(diagonal) / len(diagonal) if diagonal else 1.0)
        for index, gid in enumerate(ids):
            weight = penalty * strength.get(gid, 1.0)
            gram[index][index] += weight
            linear[index] += weight * prior.get(gid, 0.0)
        solution = _solve_nonnegative(gram, linear, free={size - 1})
        sensitivity = dict(zip(ids, solution[:-1]))
        k0 = solution[-1]
        # Type effects with sensitivities fixed (anchor stays fixed).
        free_kinds = [k for k in kinds if k != anchor]
        if not free_kinds:
            break
        size = len(free_kinds)
        gram = [[0.0] * size for _ in range(size)]
        linear = [0.0] * size
        for (assignment, _), target in zip(rows, targets):
            coefficient = [0.0] * size
            offset = k0
            for gid in ids:
                kind = assignment[gid]
                if kind == anchor:
                    continue
                coefficient[free_kinds.index(kind)] += sensitivity[gid]
                offset -= sensitivity[gid] * effective[anchor]
            residual = target - offset
            for i in range(size):
                if coefficient[i]:
                    linear[i] += coefficient[i] * residual
                    for j in range(size):
                        gram[i][j] += coefficient[i] * coefficient[j]
        for i, kind in enumerate(free_kinds):
            penalty = ridge * (gram[i][i] or 1.0)
            gram[i][i] += penalty
            linear[i] += penalty * allocator.noise(kind)
        values = _solve_nonnegative(gram, linear)
        fitted = dict(zip(free_kinds, values))
        fitted[anchor] = effective[anchor]
        ordered = sorted(fitted, key=ggml.bits_per_weight)
        observed = {kind: sum(c.get(kind, 0) for c in counts.values()) for kind in ordered}
        monotone = _isotonic_decreasing([fitted[k] for k in ordered], [observed[k] + 1 for k in ordered])
        effective = dict(zip(ordered, monotone))
        effective[anchor] = allocator.noise(anchor)
    model = Surrogate(groups, anchor, k0, sensitivity, effective, counts, 0.0, len(rows))
    residuals = [kld - model.predict(assignment) for assignment, kld in rows]
    model.sigma = math.sqrt(sum(r * r for r in residuals) / max(len(residuals) - 1, 1)) if residuals else scale
    return model


def unresolved(groups, rows, parents):
    """Split bands whose type never differed from a sibling's in any receipt."""
    siblings = {}
    for child, parent in parents.items():
        siblings.setdefault(parent, []).append(child)
    ids = {g.id for g in groups}
    result = set()
    for children in siblings.values():
        present = [c for c in children if c in ids]
        for child in present:
            others = [c for c in present if c != child]
            if others and not any(a[child] != a[o] for a, _ in rows for o in others):
                result.add(child)
    return result


def swaps(model, groups, shapes, parent, *, limit=8, palette_order=None, explore=1.0):
    """Byte-neutral-ish moves: raise one group a step and lower another, ranked by predicted gain."""
    order = palette_order or sorted({k for g in groups for k in g.types}, key=ggml.bits_per_weight)
    steps = {}
    for group in groups:
        kinds = [k for k in order if k in group.types]
        current = parent[group.id]
        index = kinds.index(current) if current in kinds else 0
        steps[group.id] = (kinds[index + 1] if index + 1 < len(kinds) else None,
                           kinds[index - 1] if index > 0 else None)
    by_id = {g.id: g for g in groups}

    def delta(gid, kind):
        group = by_id[gid]
        return (group.bytes_for(kind, shapes) - group.bytes_for(parent[gid], shapes),
                model.cost(gid, kind) - model.cost(gid, parent[gid]))

    ups = [(gid, up, *delta(gid, up)) for gid, (up, _) in steps.items() if up]
    downs = [(gid, down, *delta(gid, down)) for gid, (_, down) in steps.items() if down]
    moves = []
    for up_id, up, up_bytes, up_gain in ups:
        for down_id, down, down_bytes, down_gain in downs:
            if up_id == down_id or up_bytes + down_bytes > 0:
                continue
            predicted = up_gain + down_gain
            score = predicted - explore * (model.bonus(up_id, up) + model.bonus(down_id, down))
            if score >= 0:
                continue   # neither predicted nor plausibly better
            moves.append((score, predicted, up_id, up, down_id, down))
    moves.sort()
    result, used = [], set()
    for score, predicted, up_id, up, down_id, down in moves:
        if len(result) >= limit:
            break
        if up_id in used or down_id in used:
            continue   # keep the generation diverse: each group moves once
        used.update((up_id, down_id))
        child = dict(parent)
        child[up_id], child[down_id] = up, down
        result.append({"assignment": child, "predicted_delta": predicted, "score": score})
    return result
