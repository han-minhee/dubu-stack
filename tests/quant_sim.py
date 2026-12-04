"""An offline benchmark for the search algorithm itself.

``SimWorker`` scores trials from a hidden ground truth that the search cannot
see: per-layer sensitivities (edge layers matter more), a pairwise interaction
between a layer's attention value and FFN down projections, a per-type quality
offset that bits per weight alone do not explain, and deterministic
measurement noise. ``legacy_refinement`` reproduces the v1 random ±1-step
refinement so both strategies can be compared at the same trial budget.
"""

import hashlib
import random

import test_quantsearch as base
from unsown_llm.quantsearch import allocator, ggml, pareto, search, taxonomy

# Effective noise relative to 2^(-2 bpw): K-quants and IQ types differ from their bit count.
TYPE_QUALITY = {"q3_k": 1.15, "q4_k": 1.0, "q5_k": 0.95, "q6_k": 1.0, "q8_0": 1.0, "iq4_xs": 0.9}


class SimWorker(base.FakeWorker):
    def __init__(self, store, weights, layers=8):
        super().__init__(store, weights)
        self.layers = layers
        self.claimed = 0

    def layer_weight(self, layer):
        edge = min(layer, self.layers - 1 - layer)
        return 6.0 if edge == 0 else 2.0 if edge == 1 else 1.0

    def kld_model(self, types):
        total = 0.0
        down_low = set()
        value_low = set()
        for name in self.names:
            kind = types[name]
            noise = allocator.noise(kind) * TYPE_QUALITY.get(kind, 1.0)
            if name.startswith("blk."):
                layer, role = int(name.split(".")[1]), name.split(".")[2]
                weight = self.weights.get(role, 1.0) * self.layer_weight(layer)
                if ggml.bits_per_weight(kind) < 4.0:
                    (down_low if role == "ffn_down" else value_low if role == "attn_v" else set()).add(layer)
            else:
                weight = 3.0
            total += weight * noise
        # Both projections of one layer at low precision compound.
        total += 0.02 * len(down_low & value_low)
        return total

    def factor(self, payload):
        digest = hashlib.sha256(payload["rules"].encode()).digest()
        return 1.0 + (digest[0] / 255 - 0.5) * 0.004

    def true_kld(self, rules):
        return self.score(rules)[1]


def legacy_refinement(store, queue, state, groups):
    """The v1 strategy: random ±1-step mutations of the screen front."""
    spec = state["spec"]
    enqueued = state["phases"].setdefault("refine_enqueued", 0)
    if enqueued >= spec["budget"]["refine_trials"]:
        return 0
    candidates, _ = search.points(queue, state, "screen")
    by_id = {trial["id"]: receipt for trial, receipt in search.done_candidates(queue, "screen", with_speed=True)}
    parents = [by_id[p.id]["assignment"] for p in pareto.front(candidates) if by_id[p.id].get("assignment")]
    if not parents:
        return 0
    palette_order = sorted(ggml.TYPES, key=ggml.bits_per_weight)
    rng = random.Random(f"{state['spec_sha256']}:{enqueued}")
    added = 0
    for _ in range(search.GENERATION * 4):
        if added >= search.GENERATION or enqueued + added >= spec["budget"]["refine_trials"]:
            break
        child = search.mutate(groups, rng.choice(parents), rng, palette_order)
        tid = search.add_candidate(queue, state, groups, "refine", child, origin="refine")
        if queue.state_of(tid) == "pending":
            added += 1
    state["phases"]["refine_enqueued"] = enqueued + added
    return added


def best_true_kld(worker, budget_bytes):
    """Lowest hidden-truth KLD among measured candidates no larger than the budget."""
    best = None
    for trial in worker.queue.list("done"):
        if trial["kind"] != "candidate":
            continue
        size, kld = worker.score(trial["payload"]["rules"])
        if size <= budget_bytes and (best is None or kld < best):
            best = kld
    return best


def reference_bytes(worker, state=None):
    if state is not None:
        return min(ref["bytes"] for ref in state["references"].values())
    return worker.score(taxonomy.types_lines(worker.groups, {g.id: "q4_k" for g in worker.groups}))[0]
