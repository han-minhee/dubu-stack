"""Search per-tensor GGUF quantization recipes against reference GGUFs.

The search emits the existing recipe inputs (a base type plus a ``.types``
rules file), so ``model build`` and qualification consume its result unchanged.
"""
