"""Group any GGUF architecture's tensors into searchable role and layer-band groups.

Roles come from tensor names (``blk.N.<role>.weight`` or a global stem), so a
new architecture needs no code. ``quantizable`` should come from a ``--pure``
native dry-run, which applies the pinned quantizer's own skip rules. The name
heuristic here is a fallback for planning before a reference exists.
"""

from dataclasses import dataclass, field
import re

from ..common import IN_WHEEL, require
from . import ggml

if IN_WHEEL:
    from .._assets.catalog.gguf import GGUF, SHARD
else:
    from catalog.gguf import GGUF, SHARD

LAYER = re.compile(r"blk\.(\d+)\.(.+)\.weight")
# Fallback only: the native skip list grows with llama.cpp. Prefer dry-run data.
NEVER = re.compile(r"(_norm|ffn_gate_inp|_conv1d|ssm_a$|ssm_d$|ssm_dt$|_conv$|_scale$|pos_embd|token_types|"
                   r"altup|laurel|router|attn_gate$|indexer\.(?:k|q)_proj)")
# Whole-model tensors where extra precision is cheap relative to its quality effect.
DEFAULT_GLOBAL_TYPES = {"output": ("q6_k", "q8_0", "bf16"), "token_embd": ("q6_k", "q8_0", "bf16")}
DRY_RUN_ROW = re.compile(r"^\[\s*\d+/\s*\d+\]\s+(\S+)\s+- \[[^\]]*\], type =\s*(\S+),\s+size = [\d.]+ MiB"
                         r"(?: -> [\d.]+ MiB \((\S+)\))?", re.M)


@dataclass
class Group:
    id: str
    role: str
    layers: tuple = ()
    tensors: list = field(default_factory=list)
    types: tuple = ()
    elements: int = 0

    def bytes_for(self, name, shapes):
        return sum(ggml.tensor_bytes(shapes[tensor], name)[0] for tensor in self.tensors)


def shards(first):
    match = SHARD.fullmatch(first.name)
    if not match:
        return [first]
    stem, index, total = match.groups()
    require(index == "00001", "pass the first GGUF shard")
    return [first.with_name(f"{stem}-{part:05d}-of-{total}.gguf") for part in range(1, int(total) + 1)]


def read_inventory(first):
    """Return (fields, {name: (shape, kind)}) across all shards."""
    fields, tensors = None, {}
    for path in shards(first):
        with path.open("rb") as stream:
            gguf = GGUF(stream, path.stat().st_size, include_shapes=True)
        fields = fields or gguf.fields
        require(not set(gguf.tensor_shapes) & set(tensors), f"{path.name}: duplicate tensor across shards")
        tensors.update(gguf.tensor_shapes)
    return fields, tensors


def tokenizer_fingerprints(first):
    with first.open("rb") as stream:
        return GGUF(stream, first.stat().st_size, fingerprint_tokenizer=True).tokenizer_sha256


def quantizable_from_dry_run(log):
    """Names the native quantizer converts in a ``--pure`` dry-run log."""
    names = {name for name, _, target in DRY_RUN_ROW.findall(log) if target}
    require(names, "dry-run log lists no converted tensors")
    return names


def heuristic_quantizable(tensors):
    return {name for name, (shape, _) in tensors.items()
            if name.endswith(".weight") and len(shape) >= 2 and shape[0] % 32 == 0 and
            not NEVER.search(name.removesuffix(".weight"))}


def role_of(name):
    match = LAYER.fullmatch(name)
    if match:
        return int(match[1]), match[2]
    return None, name.removesuffix(".weight")


def bands(layers, edge, split):
    """Map each layer to a band label: head edges, middle splits, tail edges."""
    count = len(layers)
    ordered = sorted(layers)
    edge = min(edge, count // 4)
    middle = ordered[edge:count - edge] if edge else ordered
    result = {layer: "head" for layer in ordered[:edge]}
    result.update({layer: "tail" for layer in (ordered[count - edge:] if edge else [])})
    parts = max(1, min(split, len(middle)))
    for index, layer in enumerate(middle):
        result[layer] = f"mid{index * parts // len(middle)}"
    return result


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


def classify(tensors, quantizable, spec):
    """Return ordered groups covering every quantizable tensor exactly once."""
    palette = tuple(spec["type_palette"])
    custom = [(group, re.compile(group["pattern"])) for group in spec["groups"]]
    layered = {}
    groups = {}
    for name in sorted(quantizable):
        require(name in tensors, f"dry-run tensor {name} is absent from the reference")
        shape, _ = tensors[name]
        layer, role = role_of(name)
        owner = next((group for group, pattern in custom if pattern.search(name)), None)
        if owner is not None and not owner.get("banded"):
            key = (owner["id"], None)
            types = tuple(owner.get("types", palette))
        else:
            role = owner["id"] if owner else role
            key = (slug(role), layer)
            types = tuple(owner.get("types", palette)) if owner else palette
            if owner is None and layer is None:
                extra = spec.get("global_types", DEFAULT_GLOBAL_TYPES).get(key[0], ())
                types = tuple(dict.fromkeys((*palette, *extra)))
        layered.setdefault(key[0], {"types": types, "layers": {}})["layers"].setdefault(key[1], []).append(name)
    edge, split = spec["layer_bands"].get("edge", 2), spec["layer_bands"].get("split", 4)
    for role, entry in layered.items():
        layers = [layer for layer in entry["layers"] if layer is not None]
        mapping = bands(layers, edge, split) if layers else {}
        for layer, names in entry["layers"].items():
            band = "all" if layer is None else mapping[layer]
            group_id = role if band == "all" else f"{role}.{band}"
            group = groups.setdefault(group_id, Group(group_id, role, types=entry["types"]))
            if layer is not None:
                group.layers = tuple(sorted({*group.layers, layer}))
            group.tensors.extend(names)
    for group in groups.values():
        group.tensors.sort()
        group.elements = sum(_elements(tensors[name][0]) for name in group.tensors)
    unmatched = [group["id"] for group, pattern in custom
                 if not any(pattern.search(name) for name in quantizable)]
    require(not unmatched, f"spec groups match no quantizable tensor: {', '.join(unmatched)}")
    return sorted(groups.values(), key=lambda group: -group.elements)


def _elements(shape):
    total = 1
    for dimension in shape:
        total *= dimension
    return total


def shapes_of(tensors):
    return {name: shape for name, (shape, _) in tensors.items()}


def types_lines(groups, assignment):
    """Exact-name regex rules for llama-quantize (first match wins, so order is irrelevant)."""
    lines = []
    for group in groups:
        chosen = assignment[group.id]
        require(chosen in ggml.TYPES, f"{group.id}: unknown type {chosen}")
        lines.extend(f"^{re.escape(name)}$={chosen}" for name in group.tensors)
    return "\n".join(lines) + "\n"


def compact_lines(groups, assignment):
    """Shorter equivalent rules: one regex per group when it covers a whole layer band."""
    lines = []
    for group in groups:
        chosen = assignment[group.id]
        suffixes = {LAYER.fullmatch(name)[2] if LAYER.fullmatch(name) else None for name in group.tensors}
        if group.layers and None not in suffixes and len(suffixes) == 1:
            suffix = suffixes.pop()
            expected = {f"blk.{layer}.{suffix}.weight" for layer in group.layers}
            if expected == set(group.tensors):
                layers = "|".join(map(str, group.layers))
                lines.append(f"^blk\\.({layers})\\.{re.escape(suffix)}\\.weight$={chosen}")
                continue
        lines.extend(f"^{re.escape(name)}$={chosen}" for name in group.tensors)
    return "\n".join(lines) + "\n"


def assignment_bytes(groups, assignment, shapes, fixed_bytes=0):
    return fixed_bytes + sum(group.bytes_for(assignment[group.id], shapes) for group in groups)


def reference_assignment(groups, reference_tensors):
    """Read a reference GGUF's per-group type mix (majority type per group)."""
    result, mixed = {}, {}
    for group in groups:
        counts = {}
        for name in group.tensors:
            require(name in reference_tensors, f"reference lacks tensor {name}")
            kind = ggml.name_of(reference_tensors[name][1])
            counts[kind] = counts.get(kind, 0) + _elements(reference_tensors[name][0])
        chosen = max(counts, key=counts.get)
        require(chosen in ggml.TYPES, f"{group.id}: reference uses unsupported type {chosen}")
        result[group.id] = chosen
        if len(counts) > 1:
            mixed[group.id] = counts
    return result, mixed


def exact_reference_lines(quantizable, reference_tensors):
    """Per-tensor rules reproducing a reference's exact allocation."""
    lines = []
    for name in sorted(quantizable):
        kind = ggml.name_of(reference_tensors[name][1])
        require(kind != "nvfp4", f"{name}: NVFP4 requires weight scales that llama-quantize does not compute")
        require(kind in ggml.TYPES, f"{name}: reference uses unsupported type {kind}")
        lines.append(f"^{re.escape(name)}$={kind}")
    return "\n".join(lines) + "\n"


def split(group, shapes):
    """Halve a banded group by layer; returns [] when it already covers one layer."""
    layers = sorted(group.layers)
    if len(layers) < 2 or any(not LAYER.fullmatch(name) for name in group.tensors):
        return []
    half = len(layers) // 2
    children = []
    for part in (layers[:half], layers[half:]):
        label = f"L{part[0]}" if len(part) == 1 else f"L{part[0]}-{part[-1]}"
        wanted = set(part)
        tensors = sorted(name for name in group.tensors if int(LAYER.fullmatch(name)[1]) in wanted)
        children.append(Group(f"{group.id}.{label}", group.role, tuple(part), tensors, group.types,
                              sum(_elements(shapes[name]) for name in tensors)))
    return children


def expand(assignment, parents):
    """Map an assignment made before adaptive splits onto the current groups (children inherit)."""
    result = dict(assignment)
    for child in parents:
        if child in result:
            continue
        ancestor = parents.get(child)
        while ancestor is not None and ancestor not in assignment:
            ancestor = parents.get(ancestor)
        if ancestor is not None:
            result[child] = assignment[ancestor]
    for parent in set(parents.values()):
        result.pop(parent, None)
    return result
