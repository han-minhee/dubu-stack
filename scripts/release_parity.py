"""Throughput qualification for matching ordered kernel traces."""
from fractions import Fraction
import math
import statistics


def parity_ok(record):
    kernels = record.get("source_kernels")
    if (not isinstance(kernels, list) or not kernels or
            not all(isinstance(k, str) and k.strip() for k in kernels) or
            kernels != record.get("registry_kernels")):
        return False
    source, registry = record.get("source_tokens_per_s"), record.get("registry_tokens_per_s")
    if not all(isinstance(runs, list) and len(runs) >= 3 and all(
            (type(n) is int or (type(n) is float and math.isfinite(n))) and n > 0 for n in runs)
            for runs in [source, registry]):
        return False
    if len(source) != len(registry):
        return False
    # Compare the reported decimal samples exactly, including even-sized medians.
    # A slowdown of exactly 1% is outside the noise allowance.
    def median(runs):
        return statistics.median(Fraction(str(rate)) for rate in runs)

    return 100 * median(registry) > 99 * median(source)
