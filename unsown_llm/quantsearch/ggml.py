"""GGML tensor type names, IDs and storage cost."""

from ..common import IN_WHEEL, require

if IN_WHEEL:
    from .._assets.catalog.gguf import BLOCKS, SUB_Q3_TYPES
else:
    from catalog.gguf import BLOCKS, SUB_Q3_TYPES

# Names as llama-quantize accepts them in --tensor-type rules.
TYPES = {
    "f32": 0, "f16": 1, "q4_0": 2, "q4_1": 3, "q5_0": 6, "q5_1": 7, "q8_0": 8,
    "q2_k": 10, "q3_k": 11, "q4_k": 12, "q5_k": 13, "q6_k": 14,
    "iq2_xxs": 16, "iq2_xs": 17, "iq3_xxs": 18, "iq1_s": 19, "iq4_nl": 20,
    "iq3_s": 21, "iq2_s": 22, "iq4_xs": 23, "iq1_m": 29, "bf16": 30, "mxfp4": 39,
}
# NVFP4 is readable, but llama-quantize cannot generate its required weight scales.
NAMES = {**{kind: name for name, kind in TYPES.items()}, 40: "nvfp4"}
SUB_Q3 = {name for name, kind in TYPES.items() if kind in SUB_Q3_TYPES}
# Types whose low-bit quantization is unusable without an importance matrix.
NEEDS_IMATRIX = {"iq2_xxs", "iq2_xs", "iq2_s", "iq1_s", "iq1_m", "iq3_xxs"}
# Fast single-token and few-row kernels on gfx1151 (llama.cpp-unsown mmvq/mmq-few).
GFX1151_FAST = ("q3_k", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs", "q8_0")
# Keep in sync with fallback_type_for in the pinned llama.cpp quantizer.
UNALIGNED_TYPES = {
    "q2_k": "q4_0", "q3_k": "q4_0", "q4_k": "q5_0", "q5_k": "q5_1", "q6_k": "q8_0",
    "iq1_s": "iq4_nl", "iq1_m": "iq4_nl", "iq2_xxs": "iq4_nl", "iq2_xs": "iq4_nl", "iq2_s": "iq4_nl",
    "iq3_xxs": "iq4_nl", "iq3_s": "iq4_nl", "iq4_xs": "iq4_nl",
}


def kind(name):
    require(name in TYPES, f"unknown GGML type {name!r}")
    return TYPES[name]


def name_of(value):
    return NAMES.get(value, f"type{value}")


def block(name):
    return BLOCKS[kind(name)]


def bits_per_weight(name):
    elements, size = block(name)
    return size * 8 / elements


def tensor_bytes(shape, name):
    """Bytes for one tensor, with llama-quantize's fallback for unaligned rows."""
    columns, *outer = shape
    rows = 1
    for dimension in outer:
        rows *= dimension
    chosen = fallback(columns, name)
    elements, size = block(chosen)
    return columns // elements * size * rows, chosen


def fallback(columns, name):
    elements, _ = block(name)
    if columns % elements == 0:
        return name
    return UNALIGNED_TYPES.get(name, "f16") if columns % 32 == 0 else "f16"
