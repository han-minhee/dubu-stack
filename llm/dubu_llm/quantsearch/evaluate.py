"""Measure GGUFs identically: KLD against reference logits, perplexity, size and gfx1151 speed.

Candidates and reference GGUFs go through the same commands, binaries, corpora
and KV settings, so their receipts are directly comparable.
"""

import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess

from ..common import identity, object_digest, require, save_json

NUMBER = r"(-?[\d.]+(?:e[-+]?\d+)?)"
KLD_FIELDS = {
    "ppl": rf"^Mean PPL\(Q\)\s*:\s*{NUMBER}\s*±\s*{NUMBER}",
    "ppl_base": rf"^Mean PPL\(base\)\s*:\s*{NUMBER}\s*±\s*{NUMBER}",
    "ln_ppl_ratio": rf"^Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*{NUMBER}\s*±\s*{NUMBER}",
    "kld": rf"^Mean\s+KLD:\s*{NUMBER}\s*±\s*{NUMBER}",
    "same_top_p": rf"^Same top p:\s*{NUMBER}\s*±\s*{NUMBER}\s*%",
    "rms_dp": rf"^RMS Δp\s*:\s*{NUMBER}\s*±\s*{NUMBER}\s*%",
}
KLD_SINGLE = {
    "kld_max": rf"^Maximum KLD:\s*{NUMBER}",
    "kld_p999": rf"^99\.9%\s+KLD:\s*{NUMBER}",
    "kld_p99": rf"^99\.0%\s+KLD:\s*{NUMBER}",
    "kld_median": rf"^Median\s+KLD:\s*{NUMBER}",
}
QUANT_SIZE = re.compile(r"^llama_model_quantize_impl: quant size\s*=\s*([\d.]+) MiB\s*\(\s*([\d.]+) BPW\)", re.M)
FULL_PLACEMENT = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
TOOLS = ("llama-perplexity.bin", "llama-bench.bin", "llama-quantize.bin", "llama-imatrix.bin")
BENCH_OPTIONS = {
    "-ngl": "--n-gpu-layers", "-fa": "--flash-attn", "-dev": "--device", "-rpc": "--rpc",
    "-sm": "--split-mode", "-ts": "--tensor-split", "-mg": "--main-gpu", "-ncmoe": "--n-cpu-moe",
    "-ub": "--ubatch-size", "-b": "--batch-size", "-t": "--threads", "-lzm": "--lazy-mode",
}


def parse_kld(text):
    """Parse the summary block of ``llama-perplexity --kl-divergence``."""
    result = {}
    for key, pattern in KLD_FIELDS.items():
        match = re.search(pattern, text, re.M)
        if match:
            result[key] = float(match[1])
            result[key + "_se"] = float(match[2])
    for key, pattern in KLD_SINGLE.items():
        match = re.search(pattern, text, re.M)
        if match:
            result[key] = float(match[1])
    require("kld" in result and "same_top_p" in result, "perplexity log has no KL divergence summary")
    require(all(math.isfinite(value) for value in result.values()), "non-finite KLD statistics")
    return result


def combine(corpora):
    """Average per-corpus statistics with equal weight; standard errors add in quadrature."""
    require(corpora, "no corpus results")
    n = len(corpora)
    keys = set.intersection(*(set(item) for item in corpora.values()))
    result = {}
    for key in sorted(keys):
        if key.endswith("_se"):
            result[key] = math.sqrt(sum(item[key] ** 2 for item in corpora.values())) / n
        else:
            result[key] = sum(item[key] for item in corpora.values()) / n
    return result


def parse_bench(text):
    """Parse ``llama-bench -o jsonl`` rows into per-cell throughput samples."""
    cells = {}
    builds = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cell = f"d{int(row['n_depth'])}-p{int(row['n_prompt'])}-g{int(row['n_gen'])}"
        samples = [float(value) for value in row.get("samples_ts") or [row["avg_ts"]]]
        require(cell not in cells and samples and all(math.isfinite(v) and v > 0 for v in samples),
                f"invalid or repeated bench cell {cell}")
        cells[cell] = {"median_tps": statistics.median(samples), "samples_tps": samples}
        builds.add((row.get("build_commit"), row.get("gpu_info")))
    require(cells and len(builds) == 1, "bench output is empty or mixes builds")
    commit, gpu = builds.pop()
    return {"cells": cells, "build_commit": commit, "gpu": gpu}


def parse_dry_run_size(text):
    sizes = QUANT_SIZE.findall(text)
    require(len(sizes) == 1, "native quantizer did not report one payload size")
    mib, bpw = sizes[0]
    return {"bytes": int(float(mib) * 1024 * 1024), "bpw": float(bpw)}


def require_full_offload(log):
    placement = FULL_PLACEMENT.findall(log)
    require(placement and all(a == b and int(a) > 0 for a, b in placement), "model was not fully offloaded")


def tool_identity(names=TOOLS):
    result = {}
    for name in names:
        executable = shutil.which(name)
        require(executable is not None, f"{name} must be on PATH")
        result[name] = identity(Path(executable).resolve())["sha256"]
    return result


class Runner:
    """Run native tools; tests replace ``execute``."""

    def __init__(self, gpu_args=("-ngl", "999", "-fa", "on", "-dev", "ROCm0"), timeout=6 * 3600):
        self.gpu_args = list(gpu_args)
        self.timeout = timeout

    def execute(self, command, log, *, separate_stderr=False):
        log.parent.mkdir(parents=True, exist_ok=True)
        (log.with_suffix(".command")).write_text(" ".join(map(str, command)) + "\n", encoding="utf-8")
        result = subprocess.run(list(map(str, command)), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE if separate_stderr else subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace",
                                timeout=self.timeout, check=False)
        log.write_text(result.stdout, encoding="utf-8")
        if separate_stderr:
            log.with_suffix(".stderr.log").write_text(result.stderr, encoding="utf-8")
        require(result.returncode == 0, f"{command[0]} failed; see {log}")
        return result.stdout

    def dry_run(self, reference, base, rules, log, pure=False, keep_split=False, allow_requantize=False):
        command = ["llama-quantize.bin", "--dry-run"]
        if pure:
            command.append("--pure")
        if keep_split:
            command.append("--keep-split")
        if allow_requantize:
            command.append("--allow-requantize")
        if rules is not None:
            command += ["--tensor-type-file", rules]
        return self.execute([*command, reference, base], log)

    def kld_base(self, reference, corpus, ctx, output, log, extra=(), chunks=0):
        command = ["llama-perplexity.bin", "-m", reference, "-f", corpus, "-c", str(ctx),
                   "--kl-divergence-base", output, *self.gpu_args, *extra, "--verbose"]
        if chunks:
            command += ["--chunks", str(chunks)]
        text = self.execute(command, log)
        require_full_offload(text)
        return text

    def kld(self, model, base_logits, chunks, log, extra=(), ctx=None):
        command = ["llama-perplexity.bin", "-m", model, "--kl-divergence-base", base_logits,
                   "--kl-divergence", *self.gpu_args, *extra, "--verbose"]
        if ctx:
            command += ["-c", str(ctx)]
        if chunks:
            command += ["--chunks", str(chunks)]
        text = self.execute(command, log)
        require_full_offload(text)
        return parse_kld(text)

    def bench(self, model, speed, cache, log, extra=()):
        options = {"--n-gpu-layers": "999", "--flash-attn": "on"}
        for key, value in zip(self.gpu_args, self.gpu_args[1:]):
            if key in BENCH_OPTIONS or key in BENCH_OPTIONS.values():
                options[BENCH_OPTIONS.get(key, key)] = value
        args = []
        if "--rpc" in options:
            args += ["--rpc", options.pop("--rpc")]
        for key, value in options.items():
            args += [key, value]
        command = ["llama-bench.bin", "-m", model, *args, "-ctk", cache, "-ctv", cache,
                   "-p", ",".join(map(str, speed["prompts"])), "-n", str(speed["tokens"]),
                   "-d", ",".join(map(str, speed["depths"])), "-r", str(speed["repetitions"]),
                   "-o", "jsonl", "-v", *extra]
        output = self.execute(command, log, separate_stderr=True)
        require_full_offload(log.with_suffix(".stderr.log").read_text(encoding="utf-8"))
        return parse_bench(output)


def model_bytes(first):
    from .taxonomy import shards
    return sum(path.stat().st_size for path in shards(first))


def artifact_identity(first):
    from .taxonomy import shards

    files = [identity(path) for path in shards(first)]
    if len(files) == 1:
        return files[0]
    return {"bytes": sum(item["bytes"] for item in files), "sha256": object_digest(files)}


def cache_options(cache):
    return ("-ctk", cache, "-ctv", cache) if cache else ()


def evaluate(runner, model, bases, *, chunks, speed, cache, directory, with_speed=True, label=None,
             ctx=None, long=None, quality_cache=None):
    """Write and return a receipt for one GGUF at one fidelity.

    ``long`` optionally adds a long-context pass: ``{"bases": {corpus: path}, "ctx": n, "chunks": n}``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    cache_args = cache_options(quality_cache)
    corpora = {}
    for corpus, base in sorted(bases.items()):
        corpora[corpus] = runner.kld(model, base, chunks, directory / f"kld-{corpus}.log", extra=cache_args, ctx=ctx)
    receipt = {"schema": 1, "label": label, "model": str(model), "bytes": model_bytes(model),
               "chunks": chunks, "corpora": corpora, "quality": combine(corpora)}
    if long:
        results = {corpus: runner.kld(model, base, long["chunks"], directory / f"kld-long-{corpus}.log",
                                      extra=cache_args, ctx=long["ctx"]) for corpus, base in sorted(long["bases"].items())}
        receipt["long"] = {"ctx": long["ctx"], "chunks": long["chunks"], "corpora": results,
                           "quality": combine(results)}
    if with_speed:
        receipt["speed"] = runner.bench(model, speed, cache, directory / "bench.log")
    receipt["receipt_sha256"] = object_digest(receipt)
    save_json(directory / "receipt.json", receipt)
    return receipt


def speed_of(receipt, cell=None):
    """Decode throughput used as the speed objective: depth-0 generation by default."""
    cells = receipt["speed"]["cells"]
    if cell is None:
        generation = sorted((key for key in cells if not key.endswith("-g0")), key=lambda key: int(key.split("-")[0][1:]))
        require(generation, "no decode cell in bench receipt")
        cell = generation[0]
    return cells[cell]["median_tps"], cells[cell]["samples_tps"]


def prefill_of(receipt):
    """Prompt-processing throughput at depth 0 and the largest prompt, or (0, ()) when not measured."""
    cells = receipt["speed"]["cells"]
    prompts = [key for key in cells if key.endswith("-g0") and key.startswith("d0-")]
    if not prompts:
        return 0.0, ()
    cell = max(prompts, key=lambda key: int(key.split("-")[1][1:]))
    return cells[cell]["median_tps"], cells[cell]["samples_tps"]
