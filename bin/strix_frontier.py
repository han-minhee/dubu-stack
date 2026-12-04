#!/usr/bin/env python3
"""Replay matched single-GPU quantization screens from a JSON manifest."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import sys
from threading import Event, Thread

from catalog.gguf import GGUF
from unsown_llm.common import identity, object_digest, read_json, require, save_json
from unsown_llm.quantsearch import evaluate, ggml, taxonomy


RUNTIME = ("-ngl", "999", "-fa", "on", "-dev", "ROCm0", "-b", "2048", "-ub", "256")
CACHE = "q8_0"
RESERVE = 20 * 1024**3
WEIGHT_TYPES = {"iq4_xs", "iq4_nl", "q4_k", "q5_k", "q6_k", "q8_0", "bf16", "f16", "f32"}


def host_counters():
    counters = {}
    vmstat = Path("/proc/vmstat")
    if vmstat.is_file():
        for line in vmstat.read_text().splitlines():
            key, value = line.split()
            if key in ("pswpin", "pswpout", "oom_kill"):
                counters[key] = int(value)
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                counters["mem_available_bytes"] = int(line.split()[1]) * 1024
                break
    for card in Path("/sys/class/drm").glob("card[0-9]*"):
        device = card / "device"
        for name in ("mem_info_vram_used", "mem_info_gtt_used"):
            attribute = device / name
            if attribute.is_file():
                counters[f"{card.name}/{name}"] = int(attribute.read_text())
        for name in ("pp_dpm_sclk", "pp_dpm_mclk"):
            try:
                active = re.search(r"(\d+)\s*[Mm][Hh][Zz]\s*\*", (device / name).read_text())
            except OSError:
                continue
            if active:
                counters[f"{card.name}/{name}_mhz"] = int(active[1])
    for sensor in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            name = (sensor / "name").read_text().strip()
            if name in ("amdgpu", "k10temp", "zenpower"):
                counters[f"{name}_millicelsius"] = int((sensor / "temp1_input").read_text())
        except OSError:
            continue
    return counters


@contextmanager
def host_monitor(path):
    before = host_counters()
    result = {"before": before, "peak": dict(before), "minimum": dict(before)}
    stop = Event()

    def sample():
        while not stop.wait(0.25):
            for key, value in host_counters().items():
                result["peak"][key] = max(result["peak"].get(key, value), value)
                result["minimum"][key] = min(result["minimum"].get(key, value), value)

    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    try:
        yield result
    finally:
        stop.set()
        monitor.join()
        result["after"] = host_counters()
        save_json(path, result)


class MeasuredRunner(evaluate.Runner):
    def bench(self, model, speed, cache, log, extra=()):
        with host_monitor(log.with_suffix(".host.json")):
            return super().bench(model, speed, cache, log, extra)


def check_space(root, payload):
    free = shutil.disk_usage(root).free
    require(free >= payload + RESERVE,
            f"{root}: need {payload} working bytes plus {RESERVE} reserve, have {free}")


def trial_label(label):
    require(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", label), f"unsafe trial label {label!r}")
    return label


def inspect_gguf(path):
    with path.open("rb") as stream:
        header = GGUF(stream, path.stat().st_size, include_shapes=True, fingerprint_tokenizer=True)
    for shard in taxonomy.shards(path)[1:]:
        with shard.open("rb") as stream:
            part = GGUF(stream, shard.stat().st_size, include_shapes=True)
        require(not header.tensor_shapes.keys() & part.tensor_shapes.keys(), f"duplicate tensor in {shard.name}")
        header.tensor_shapes.update(part.tensor_shapes)
    return header


def native_identity():
    identities = evaluate.tool_identity()
    impl = os.environ.get("STRIX_KLD_LIBRARY")
    if impl:
        identities["perplexity-implementation"] = identity(Path(impl))["sha256"]
        identities["parse-special"] = "LLAMA_KLD_PARSE_SPECIAL" in os.environ
        identities["stream-rows"] = "LLAMA_KLD_STREAM_ROWS" in os.environ
    impl = os.environ.get("STRIX_BENCH_LIBRARY")
    if impl:
        identities["bench-implementation"] = identity(Path(impl))["sha256"]
    return identities


def compare_layout(reference, model):
    source = reference.tensor_shapes
    target = model.tensor_shapes
    shared = source.keys() & target.keys()
    tokenizer = reference.tokenizer_sha256.keys() | model.tokenizer_sha256.keys()
    return {
        "architecture": model.fields["general.architecture"],
        "changed_tokenizer_metadata": sorted(key for key in tokenizer
                                             if reference.tokenizer_sha256.get(key) != model.tokenizer_sha256.get(key)),
        "missing_tensors": sorted(source.keys() - target.keys()),
        "additional_tensors": sorted(target.keys() - source.keys()),
        "changed_shapes": sorted(name for name in shared if source[name][0] != target[name][0]),
        "nextn_metadata": {key: value for key, value in model.fields.items() if "nextn" in key},
    }


def rule_file(directory, recipe):
    if not recipe.get("rules"):
        require(not recipe.get("substitutions"), "tensor substitutions require a seed rules file")
        return None
    original = Path(recipe["rules"])
    destination = directory / "rules.types"
    text = original.read_text(encoding="utf-8").splitlines()
    for substitution in recipe.get("substitutions", []):
        pattern = re.compile(substitution["pattern"])
        changed = []
        for index, line in enumerate(text):
            name, found, weight_type = line.partition("=")
            if found and weight_type.strip() == substitution["from"] and pattern.fullmatch(name):
                text[index] = f"{name}={substitution['to']}"
                changed.append(name)
        require(len(changed) == substitution["count"], "tensor substitution matched unexpected rules")
    if recipe.get("substitutions"):
        save_json(directory / "seed-rules-identity.json", identity(original))
    destination.write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    save_json(directory / "rules-identity.json", identity(destination))
    return destination


def quantize(runner, reference, scratch, directory, recipe):
    output = scratch / "trial.gguf"
    require(not output.exists(), "previous trial payload is still present")
    base = recipe["base"]
    args = ["llama-quantize.bin"]
    if recipe.get("pure"):
        args.append("--pure")
    if recipe.get("imatrix"):
        imatrix = Path(recipe["imatrix"])
        save_json(directory / "imatrix-identity.json", identity(imatrix))
        args.extend(["--imatrix", imatrix])
    rules = rule_file(directory, recipe)
    if rules:
        args.extend(["--tensor-type-file", rules])
    dry = runner.execute([*args, "--dry-run", reference, base], directory / "dry-run.log")
    estimate = evaluate.parse_dry_run_size(dry)["bytes"]
    if not recipe.get("stock_control"):
        targets = {target.lower() for _, _, target in taxonomy.DRY_RUN_ROW.findall(dry) if target}
        require(targets and targets <= WEIGHT_TYPES, f"candidate dry-run formats: {sorted(targets - WEIGHT_TYPES)}")
    check_space(scratch, estimate + 64 * 1024**2)
    runner.execute([*args, reference, output, base, str(recipe.get("threads", 16))],
                   directory / "quantize.log")
    _, tensors = taxonomy.read_inventory(output)
    weight_types = sorted({ggml.name_of(kind) for _, kind in tensors.values()})
    if not recipe.get("stock_control"):
        require(set(weight_types) <= WEIGHT_TYPES, f"unexpected output types: {weight_types}")
    if recipe.get("ceiling_bytes") is not None:
        require(output.stat().st_size <= recipe["ceiling_bytes"], "actual GGUF exceeds byte ceiling")
    layout = {name: ggml.name_of(kind) for name, (_, kind) in tensors.items()}
    save_json(directory / "tensor-types.json", layout)
    return output


def run(manifest, directory, scratch, runner=None):
    runner = runner if runner is not None else MeasuredRunner(RUNTIME)
    reference = Path(manifest["reference"])
    chunks = manifest["chunks"]
    context = manifest["ctx"]
    directory.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    require(directory.resolve() != scratch.resolve(), "use separate evidence and weight scratch")
    evidence = directory / "manifest.json"
    require(not evidence.exists() or read_json(evidence) == manifest, "existing campaign has a different manifest")
    save_json(evidence, manifest)

    seen = directory / "preflight.json"
    if not seen.exists():
        metadata, _ = taxonomy.read_inventory(reference)
        sources = {name: identity(Path(path)) for name, path in manifest["corpora"].items()}
        save_json(seen, {"schema": 1, "reference": identity(reference), "tools": native_identity(),
                         "reference_mtime_ns": reference.stat().st_mtime_ns, "corpora": sources,
                         "architecture": metadata["general.architecture"]})
    preflight = read_json(seen)
    require(reference.stat().st_size == preflight["reference"]["bytes"] and
            reference.stat().st_mtime_ns == preflight["reference_mtime_ns"], "BF16 reference changed")
    require(preflight["tools"] == native_identity(), "native tools changed after setup")
    reference_gguf = inspect_gguf(reference)
    args = evaluate.cache_options(CACHE)
    bases = {}
    for name, path in manifest["corpora"].items():
        trial_label(name)
        require(identity(Path(path)) == preflight["corpora"][name], f"{name}: corpus changed")
        provenance = {"reference": preflight["reference"], "corpus": preflight["corpora"][name],
                      "tool": preflight["tools"], "runtime": list(RUNTIME),
                      "cache": CACHE, "context": context, "chunks": chunks}
        base = scratch / f"{name}-{object_digest(provenance)[:16]}.kld"
        if not base.exists():
            vocabulary = reference_gguf.tensor_shapes["token_embd.weight"][0][1]
            stride = 2 * ((vocabulary + 1) // 2) + 4
            payload = chunks * ((context - 1 - context // 2) * stride * 2 + context * 4) + 20
            check_space(scratch, payload)
            partial = base.with_suffix(".partial")
            runner.kld_base(reference, path, context, partial, directory / f"base-{name}.log", args, chunks)
            require(partial.stat().st_size == payload, f"{name}: native logits have unexpected byte count")
            partial.replace(base)
        bases[name] = base

    results = {}
    for label, trial in manifest["trials"].items():
        trial_label(label)
        out = directory / label
        out.mkdir(exist_ok=True)
        receipt = out / "receipt.json"
        if receipt.exists():
            results[label] = read_json(receipt)
            continue
        recipe = trial.get("recipe")
        if recipe:
            require(not (scratch / "trial.gguf").exists(), "previous trial payload is still present")
        try:
            model = quantize(runner, reference, scratch, out, recipe) if recipe else Path(trial["model"])
            artifact = identity(model)
            if "sha256" in trial:
                require(artifact["sha256"] == trial["sha256"], f"{label}: control SHA-256 mismatch")
            comparison = compare_layout(reference_gguf, inspect_gguf(model))
            for key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges"):
                require(key not in comparison["changed_tokenizer_metadata"], f"{label}: incompatible {key}")
            save_json(out / "layout.json", comparison)
            measured = evaluate.evaluate(
                runner, model, bases, chunks=chunks, speed=manifest["speed"], cache=CACHE, directory=out,
                label=label, with_speed=trial.get("speed", True), ctx=context, quality_cache=CACHE,
            )
            results[label] = {"artifact": artifact, "measurement": measured}
            if trial.get("fit"):
                fit = trial["fit"]
                fit_args = [sys.executable, Path(__file__).with_name("strix_frontier_fit.py"),
                            model, out / "deployment", "--context", str(fit["context"]), "--slots", str(fit["slots"]),
                            "--reserve-bytes", str(fit["reserve_bytes"])]
                try:
                    runner.execute(fit_args, out / "deployment.log")
                except ValueError as error:
                    results[label]["fit_screen_error"] = str(error)
                else:
                    results[label]["fit_screen"] = read_json(out / "deployment" / "fit.json")
            save_json(receipt, results[label])
        finally:
            if recipe:
                (scratch / "trial.gguf").unlink(missing_ok=True)
    save_json(directory / "results.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    run(read_json(args.manifest), args.directory, args.scratch)


if __name__ == "__main__":
    main()
