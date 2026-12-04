#!/usr/bin/env python3
"""Plan and collect the two-node MiniMax weight, KV, and transport comparison."""

import argparse
from hashlib import sha256
from http.client import HTTPException
from itertools import product
import json
import math
from pathlib import Path, PurePosixPath
import re
from statistics import geometric_mean, median
import subprocess
import sys
import time
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

if __package__:
    from .bench_matrix import NoRedirect, endpoint, persist
    from .collect_qualification import COUNTERS, check, difference, native_placement, usb4_links
else:
    from bench_matrix import NoRedirect, endpoint, persist
    from collect_qualification import COUNTERS, check, difference, native_placement, usb4_links

from gguf import GGUF, inspect_model, validate


ROOT = Path(__file__).resolve().parents[1]
MODEL = "minimax-m3-1-flash"
CONTEXT = 32768
TRANSPORTS = ("tcp", "direct_one", "bond")
CACHES = ("q4_0", "q8_0")
PHASES = {"screen": {"prompts": [512, 2048, 8192, 30720], "repeats": 3},
          "confirm": {"prompts": [512, 30720], "repeats": 20}}
CONFIRM_BLOCKS = range(1, 11)
SETTINGS = {"context": CONTEXT, "slots": 1, "batch": 2048, "microbatch": 256,
            "tensor_split": "31,30", "decode_tokens": 64}
KV_BYTES = {"q4_0": 1401421824, "q8_0": 2647130112}
FILL = "The research team recorded each garden plot and checked its plant count. "
CANARY_PROMPTS = {
    "arithmetic": ("Calculate 17 + 29. Reply with just the integer.", "46"),
    "json": ("Return only a JSON object with the key count set to the integer 4.", {"count": 4}),
    "retrieval": ("The Orchid record has retrieval code ORCHID-7316.\n" + FILL * 512 +
                  "\nWhat is the Orchid record's retrieval code? Reply with only the code.", "ORCHID-7316"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(local=None, *, local_k3=None, microbatch=256, tensor_split=(31, 30)):
    check(microbatch in (128, 256, 512) and tuple(tensor_split) in ((31, 30), (30, 31)),
          "unsupported MiniMax microbatch or tensor split")
    split = tuple(tensor_split)
    tuning = {}
    suffix = ""
    if microbatch != SETTINGS["microbatch"]:
        tuning["microbatch"] = microbatch
        suffix += f"-ub{microbatch}"
    if split != (31, 30):
        tuning["tensor_split"] = list(split)
        suffix += f"-s{split[0]}-{split[1]}"

    def name(weights, cache, transport):
        return f"{weights}-{cache}-{transport}{suffix}"

    locked = read(ROOT / "searches" / f"{MODEL}.json")
    template = read(ROOT / "configs" / "2-node.json")
    weights = {}
    ids = {"unsloth-ud-iq3_s": "iq3-s", "unsloth-ud-q3_k_xl": "q3-k-xl"}
    for ref in locked["references"]:
        label = ids[ref["id"]]
        weights[label] = [{
            **file, "path": f"weights/controls/minimax/{PurePosixPath(file['path']).name}",
            "source_path": file["path"], "repo": ref["repo"], "revision": ref["revision"],
        } for file in ref["files"]]
    for label, supplied in (("unsown-q3", local), ("unsown-k3", local_k3)):
        if supplied is None:
            continue
        candidate = validate(supplied, 2, allow_candidate=True)
        variants = [m for m in candidate["models"] if m["kind"] == "generation"]
        check(len(variants) == 1 and variants[0]["id"] in (MODEL, f"{MODEL}-2node"),
              "local manifest must contain only the two-node MiniMax generation profile")
        variant = variants[0]
        check(not variant.get("lazy_table") and not variant.get("kv_layout"),
              "local weights need the standard MiniMax cache geometry")
        weights[label] = variant["files"]
    if local is not None and local_k3 is not None:
        check([file["sha256"] for file in weights["unsown-q3"]] != [file["sha256"] for file in weights["unsown-k3"]],
              "local MiniMax arms must use distinct weights")
    embeddings = [m for m in template["models"] if m["kind"] == "embedding" and not m.get("optional")]
    cells = {}
    for label, cache, transport in product(weights, CACHES, TRANSPORTS):
        profile = {"id": MODEL, "kind": "generation", "context": CONTEXT, "slots": 1,
                   "cache": cache, "placement": "pooled", "reasoning": "off", "prompt_cache_ram_mib": 0,
                   "kv_bytes": KV_BYTES[cache], "files": weights[label], **tuning}
        manifest = validate({**template, "models": [profile, *embeddings], "default_generation": MODEL},
                            2, allow_candidate=True)
        cells[name(label, cache, transport)] = {
            "weights": label, "cache": cache, "transport": transport, "manifest": manifest,
        }
    pairs = []
    for label, transport in product(weights, TRANSPORTS):
        pairs.append({"axis": "kv", "baseline": name(label, "q8_0", transport),
                      "candidate": name(label, "q4_0", transport)})
    for label, cache, transport in product(weights, CACHES, TRANSPORTS):
        candidate = name(label, cache, transport)
        if label != "q3-k-xl":
            pairs.append({"axis": "weights", "baseline": name("q3-k-xl", cache, transport), "candidate": candidate})
        if transport != "tcp":
            pairs.append({"axis": "transport", "baseline": name(label, cache, "tcp"), "candidate": candidate})
    if local is not None and local_k3 is not None:
        for cache, transport in product(CACHES, TRANSPORTS):
            pairs.append({"axis": "weights", "baseline": name("unsown-q3", cache, transport),
                          "candidate": name("unsown-k3", cache, transport)})
    settings = {**SETTINGS, "microbatch": microbatch, "tensor_split": f"{split[0]},{split[1]}"}
    return {"schema": 1, "model": MODEL, "settings": settings, "phases": PHASES,
            "confirmation_blocks": {"count": len(CONFIRM_BLOCKS), "repeats": 2},
            "canaries": list(CANARY_PROMPTS), "cells": cells, "quality_pairs": pairs}


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def weights_receipt(cell, root):
    model = cell["manifest"]["models"][0]
    first = model["files"][0]
    with (root / PurePosixPath(first["path"]).name).open("rb") as stream:
        check(GGUF(stream, first["bytes"]).fields.get("general.architecture") == "minimax-m3",
              "expected MiniMax M3 GGUF weights")
    check(inspect_model(model, root) == model["kv_bytes"], "GGUF does not have the expected MiniMax KV geometry")
    return weight_identity(cell)


def weight_identity(cell):
    model = cell["manifest"]["models"][0]
    return {"schema": 1, "weights_sha256": digest(model["files"]), "minimum_quantization": "Q3"}


def require_weights(cell, path):
    check(path is not None, "generate the Q3 weights receipt with verify-weights on the model host")
    proof = read(path)
    check(proof == weight_identity(cell), "Q3 weights receipt differs from the selected artifacts")
    return proof


def client(base, key):
    base = endpoint(base)
    check(urlsplit(base).hostname in ("127.0.0.1", "::1", "localhost"), "use a private loopback native server")
    check(re.fullmatch(r"[A-Za-z0-9_-]{32,256}", key), "invalid bearer key")
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(path, body=None, timeout=15):
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        data = None if body is None else json.dumps(body).encode()
        return opener.open(Request(base + path, headers=headers, data=data), timeout=timeout)

    return request


def completion(request, tokens, timeout):
    start = time.monotonic()
    first = None
    timing = None
    chunks = []
    with request("/completion", {"prompt": tokens, "n_predict": SETTINGS["decode_tokens"],
                                 "ignore_eos": True, "temperature": 0, "seed": 1,
                                 "cache_prompt": False, "stream": True}, timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            frame = json.loads(payload)
            check("error" not in frame, "backend reported an error in the stream")
            content = frame.get("content", "")
            if first is None and content.strip():
                first = time.monotonic() - start
            chunks.append(content)
            if "timings" in frame:
                timing = frame["timings"]
    check(first is not None and timing and timing["prompt_n"] == len(tokens) and timing.get("cache_n") == 0
          and timing["predicted_n"] == SETTINGS["decode_tokens"], "incomplete or cached MiniMax request")
    check(all(math.isfinite(timing[k]) and timing[k] > 0 for k in ("prompt_per_second", "predicted_per_second")),
          "missing finite positive timing")
    return {"prompt_tokens": len(tokens), "prompt_sha256": digest(tokens), "output_sha256": digest("".join(chunks)),
            "ttft_seconds": first, "prefill_tps": timing["prompt_per_second"], "decode_tps": timing["predicted_per_second"]}


def canaries(request, timeout):
    result = {}
    for name, (prompt, expected) in CANARY_PROMPTS.items():
        body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "cache_prompt": False,
                "reasoning_budget_tokens": 0, "max_tokens": 64}
        with request("/v1/chat/completions", body, timeout) as response:
            text = (json.load(response)["choices"][0]["message"].get("content") or "").strip()
        observed = text
        if isinstance(expected, dict):
            try:
                observed = json.loads(text)
            except ValueError:
                observed = None
        result[name] = {"passed": observed == expected, "output_sha256": digest(text)}
    return result


def phase_coverage(phase, block=None):
    if block is None:
        return PHASES[phase]
    check(phase == "confirm" and type(block) is int and block in CONFIRM_BLOCKS, "invalid confirmation block")
    prompts = PHASES["confirm"]["prompts"]
    return {"prompts": prompts if block % 2 else list(reversed(prompts)), "repeats": 2}


def phase_name(phase, block=None):
    return phase if block is None else f"{phase}-{block:02}"


def measure(cell_id, cell, phase, request, output, image, source, timeout, *, block=None, session_id=None,
            weights_proof=None):
    check(re.fullmatch(r"sha256:[a-f0-9]{64}", image) and re.fullmatch(r"[a-f0-9]{40}", source),
          "supply immutable image and source pins")
    profile = cell["manifest"]["models"][0]
    coverage = phase_coverage(phase, block)
    receipt = {"schema": 1, "cell": cell_id, "deployment_sha256": digest(cell), "phase": phase,
               "image_digest": image, "source_commit": source,
               "status": "running", "samples": [], "canaries": {}}
    if weights_proof is not None:
        check(weights_proof == weight_identity(cell), "Q3 weights receipt differs from the selected artifacts")
        receipt["weights_sha256"] = weights_proof["weights_sha256"]
    if block is not None:
        check(isinstance(session_id, str) and re.fullmatch(r"[a-zA-Z0-9_.:-]{8,200}", session_id),
              "confirmation blocks require a native process identity")
        receipt.update(block=block, session_id=session_id)
    persist(output, receipt, new=True)
    try:
        with request("/props") as response:
            props = json.load(response)
        model_path = props["model_path"]
        check(PurePosixPath(model_path).name == PurePosixPath(profile["files"][0]["path"]).name and
              props["total_slots"] == SETTINGS["slots"] and props["default_generation_settings"]["n_ctx"] == CONTEXT,
              "native model or context differs from the cell")
        receipt["native_model_path"] = model_path
        with request("/tokenize", {"content": FILL * 3000}, 60) as response:
            tokens = json.load(response)["tokens"]
        check(len(tokens) >= max(coverage["prompts"]), "prompt fixture did not yield enough tokens")
        completion(request, tokens[:64], timeout)
        for length in coverage["prompts"]:
            for _ in range(coverage["repeats"]):
                receipt["samples"].append(completion(request, tokens[:length], timeout))
                persist(output, receipt)
        receipt["canaries"] = canaries(request, timeout)
        receipt["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        receipt.update(status="failed", failure=type(error).__name__)
        raise
    finally:
        persist(output, receipt)
    return receipt


def native_log(directory, name):
    path = Path(name)
    check(not path.is_absolute(), "native log path must be relative to the evidence directory")
    path = (directory / path).resolve(strict=True)
    check(path.is_relative_to(directory.resolve()), "native log escapes the evidence directory")
    return path.read_bytes()


def physical(receipt, cell, index, directory):
    check(index["receipt_sha256"] == digest(receipt), "physical evidence belongs to a different run")
    check(receipt.get("weights_sha256") == weight_identity(cell)["weights_sha256"],
          "timing receipt lacks the verified Q3 weights identity")
    raw = native_log(directory, index["native_log"])
    check(index.get("native_log_sha256") == sha256(raw).hexdigest(), "native log changed after physical evidence was recorded")
    profile = cell["manifest"]["models"][0]
    placement = native_placement(raw, profile, 2,
                                 artifact_path=receipt["native_model_path"])
    check(placement["offloaded_layers"] == 61, "expected 60 transformer layers and output on the GPUs")
    caches = re.findall(rb"\bK \(([^)]+)\):[^\r\n]+ V \(([^)]+)\):", raw)
    expected = cell["cache"].encode()
    check(caches and all(k == v == expected for k, v in caches), "native log does not confirm the requested KV types")
    if "microbatch" in profile:
        batches = re.findall(rb"\bn_ubatch\s*=\s*(\d+)", raw)
        check(batches and all(int(batch) == profile["microbatch"] for batch in batches),
              "native log does not confirm the requested microbatch")
    if "tensor_split" in profile:
        check(index.get("tensor_split") == profile["tensor_split"], "physical evidence has the wrong tensor split")
    roles = ("head", "worker")
    for role in roles:
        before, after = index["vmstat"][role]
        check(all(difference(before, after, key) == 0 for key in COUNTERS), f"{role} paged or recorded an OOM kill")
        check(0 < index["peak_millidegrees"][role] < 90000, f"{role} temperature exceeds the guard")
    if cell["transport"] == "tcp":
        check(index["worker_tcp_rx_bytes"] > 0 and index["worker_tcp_tx_bytes"] > 0, "missing bidirectional TCP traffic")
    else:
        for link in usb4_links(index["links"], 2 if cell["transport"] == "bond" else 1):
            check(link["head_tx"] == link["worker_rx"] > 0 and link["head_rx"] == link["worker_tx"] > 0,
                  "USB4 payload bytes must match in both directions on every cable")
    return placement


def read_window(path, cell_id, cell, phase, block, identities, prompt_hashes):
    receipt = read(path)
    check(receipt["schema"] == 1 and receipt["cell"] == cell_id and receipt["phase"] == phase and
          receipt.get("block") == block and receipt["deployment_sha256"] == digest(cell),
          "receipt does not match the matrix cell")
    check(receipt["status"] == "completed", "run is incomplete")
    pins = (receipt["image_digest"], receipt["source_commit"])
    check(re.fullmatch(r"sha256:[a-f0-9]{64}", pins[0]) and re.fullmatch(r"[a-f0-9]{40}", pins[1]) and
          (identities is None or identities == pins), "backend or image differs across comparison cells")
    coverage = phase_coverage(phase, block)
    expected = [length for length in coverage["prompts"] for _ in range(coverage["repeats"])]
    samples = receipt["samples"]
    check([s["prompt_tokens"] for s in samples] == expected, "sample coverage differs from the matrix")
    for sample in samples:
        length = sample["prompt_tokens"]
        token_hash = sample["prompt_sha256"]
        check(re.fullmatch(r"[a-f0-9]{64}", token_hash) and prompt_hashes.setdefault(length, token_hash) == token_hash,
              "token IDs differ across comparison cells")
        check(all(math.isfinite(sample[k]) and sample[k] > 0
                  for k in ("ttft_seconds", "prefill_tps", "decode_tps")), "invalid timing sample")
    return receipt, pins


def record_physical(directory, cell_id, cell, phase, block, snapshot):
    timing = directory / f"{cell_id}.{phase_name(phase, block)}.json"
    proof = timing.with_suffix(".physical.json")
    check(not proof.exists(), "physical evidence already exists for this phase")
    receipt, _ = read_window(timing, cell_id, cell, phase, block, None, {})
    check(receipt.get("weights_sha256") == weight_identity(cell)["weights_sha256"],
          "timing receipt lacks the verified Q3 weights identity")
    raw = native_log(directory, snapshot["native_log"])
    index = {**snapshot, "receipt_sha256": digest(receipt), "native_log_sha256": sha256(raw).hexdigest()}
    # Keep rejected observations available for the diagnostic report.
    persist(proof, index, new=True)
    return physical(receipt, cell, index, directory)


def report(protocol, directory):
    rows = {}
    prompt_hashes = {}
    identities = None
    for cell_id, cell in protocol["cells"].items():
        for phase, coverage in PHASES.items():
            name = f"{cell_id}.{phase}"
            path = directory / f"{name}.json"
            windows = ([(directory / f"{cell_id}.{phase_name(phase, b)}.json", b) for b in CONFIRM_BLOCKS]
                       if phase == "confirm" else [])
            found = [(p, b) for p, b in windows if p.is_file()]
            if not path.is_file() and not found:
                rows[name] = {"status": "missing"}
                continue
            try:
                check(not found or not path.exists(), "legacy and block confirmation receipts overlap")
                samples, placements, canary_results = [], [], []
                physical_failures = {}
                sessions = set()
                observed_hashes = prompt_hashes.copy()
                pins = identities
                available = found or [(path, None)]
                for window, block in available:
                    receipt, pins = read_window(window, cell_id, cell, phase, block, pins, observed_hashes)
                    if block is not None:
                        session = receipt["session_id"]
                        check(re.fullmatch(r"[a-zA-Z0-9_.:-]{8,200}", session) and session not in sessions,
                              "confirmation blocks reuse a native process")
                        sessions.add(session)
                    samples.extend(receipt["samples"])
                    canary_results.append(receipt["canaries"])
                    proof = window.with_suffix(".physical.json")
                    if proof.is_file():
                        try:
                            placements.append(physical(receipt, cell, read(proof), directory))
                        except (ValueError, KeyError, TypeError, OSError) as error:
                            physical_failures[phase_name(phase, block)] = str(error)
                identities = pins
                prompt_hashes = observed_hashes
                if found and len(found) != len(windows):
                    rows[name] = {"status": "partial", "blocks": [block for _, block in found]}
                    if physical_failures:
                        rows[name]["physical_failures"] = physical_failures
                    continue
                timings = {}
                for length in coverage["prompts"]:
                    matched = [s for s in samples if s["prompt_tokens"] == length]
                    timings[str(length)] = {metric: median(s[metric] for s in matched)
                                             for metric in ("ttft_seconds", "prefill_tps", "decode_tps")}
                    latency = sorted(s["ttft_seconds"] for s in matched)
                    timings[str(length)]["p95_ttft_seconds"] = latency[math.ceil(.95 * len(latency)) - 1]
                row = {"status": "measured", "timings": timings,
                       "canaries": canary_results if found else canary_results[0]}
                rows[name] = row
                if found:
                    row["blocks"] = [block for _, block in found]
                if physical_failures:
                    row["physical_failures"] = physical_failures
                if len(placements) == len(available):
                    row["placement"] = placements if found else placements[0]
                    row["canaries_passed"] = all(isinstance(block_canaries, dict) and
                                                 set(block_canaries) == set(CANARY_PROMPTS) and
                                                 all(isinstance(v, dict) and v.get("passed") is True
                                                     for v in block_canaries.values())
                                                 for block_canaries in canary_results)
                    if row["canaries_passed"]:
                        row["status"] = "screened" if phase == "screen" else "confirmed"
            except (ValueError, KeyError, TypeError, OSError) as error:
                rows.setdefault(name, {}).update(status="failed", failure=str(error))
    comparisons = []
    for pair in protocol["quality_pairs"]:
        for phase in PHASES:
            baseline, candidate = (rows[f"{pair[role]}.{phase}"] for role in ("baseline", "candidate"))
            accepted = {"measured", "screened", "confirmed"}
            if baseline["status"] not in accepted or candidate["status"] not in accepted:
                continue
            changes = {}
            for length, timings in baseline["timings"].items():
                changes[length] = {metric: 100 * (candidate["timings"][length][metric] / value - 1)
                                   for metric, value in timings.items()}
            weight_bytes = {role: sum(f["bytes"] for f in protocol["cells"][pair[role]]["manifest"]["models"][0]["files"])
                            for role in ("baseline", "candidate")}
            comparisons.append({**pair, "phase": phase, "baseline_status": baseline["status"],
                                "candidate_status": candidate["status"], "weight_bytes": weight_bytes,
                                "candidate_change_percent": changes})
    return {"schema": 1, "complete": all(row["status"] in ("screened", "confirmed") for row in rows.values()),
            "rows": rows, "comparisons": comparisons}


def quality_pair(protocol, directory, baseline_id, candidate_id):
    baseline, candidate = directory / baseline_id, directory / candidate_id
    try:
        if not all((root / "binding.json").is_file() for root in (baseline, candidate)):
            return {"status": "missing"}
        for root in (baseline, candidate):
            check(read(root / "binding.json") == {"cell": root.name,
                  "deployment_sha256": digest(protocol["cells"][root.name])}, "quality binding differs from the cell")
        command = [sys.executable, str(ROOT / "benchmarks" / "quality-gate.py"),
                   "--baseline", str(baseline), "--candidate", str(candidate)]
        if protocol["cells"][baseline_id]["cache"] != protocol["cells"][candidate_id]["cache"]:
            command.append("--allow-kv-change")
        run = subprocess.run(command, capture_output=True, text=True)
        check(run.stdout.strip(), run.stderr.strip().splitlines()[-1] if run.stderr.strip()
              else "quality gate produced no result")
        result = json.loads(run.stdout)
        return {"status": "passed" if run.returncode == 0 and result["passed"] is True else "failed", "result": result}
    except (ValueError, KeyError, OSError) as error:
        return {"status": "failed", "failure": str(error)}


def quality(protocol, directory):
    rows = [{**pair, **quality_pair(protocol, directory, pair["baseline"], pair["candidate"])}
            for pair in protocol["quality_pairs"]]
    return {"schema": 1, "complete": all(row["status"] == "passed" for row in rows), "rows": rows}


def candidate_manifest(cell):
    manifest = cell["manifest"]
    generation, *embeddings = manifest["models"]
    return {**manifest, "models": [{"tensor_split": [31, 30], **generation}, *embeddings]}


def select(protocol, directory, quality_directory, control_id):
    report_rows = report(protocol, directory)["rows"]
    control = report_rows[f"{control_id}.confirm"]
    qualified, rejected = [], {}
    if control["status"] != "confirmed" or control.get("blocks") != list(CONFIRM_BLOCKS):
        return {"winner": None, "qualified": [], "rejected": {control_id: "control confirmation is incomplete"}}
    for cell_id, cell in protocol["cells"].items():
        screen, confirmation = (report_rows[f"{cell_id}.{phase}"] for phase in PHASES)
        if (screen["status"] != "screened" or confirmation["status"] != "confirmed" or
                confirmation.get("blocks") != list(CONFIRM_BLOCKS)):
            rejected[cell_id] = "screen or independent confirmation is incomplete"
            continue
        gate = quality_pair(protocol, quality_directory, control_id, cell_id)
        if gate["status"] != "passed":
            rejected[cell_id] = {"quality": gate}
            continue
        ratios = []
        for length, baseline in control["timings"].items():
            current = confirmation["timings"][length]
            ratios.extend((current["decode_tps"] / baseline["decode_tps"], baseline["ttft_seconds"] / current["ttft_seconds"]))
        weight_bytes = sum(f["bytes"] for f in cell["manifest"]["models"][0]["files"])
        qualified.append({"cell": cell_id, "score": geometric_mean(ratios), "weight_bytes": weight_bytes})
    best = max((row["score"] for row in qualified), default=0.0)
    winner = min((row for row in qualified if row["score"] >= best * 0.98),
                 key=lambda row: (row["weight_bytes"], -row["score"], row["cell"]), default=None)
    return {"winner": winner, "qualified": qualified, "rejected": rejected}


def batch(protocol, directory, driver, phases, cells, *, block=None, timeout=900):
    directory.mkdir(parents=True, exist_ok=True)
    for cell_id in cells:
        cell = protocol["cells"][cell_id]
        pending = [phase for phase in phases if not
                   (directory / f"{cell_id}.{phase_name(phase, block)}.json").exists()]
        if not pending:
            continue
        work = directory / cell_id
        work.mkdir(exist_ok=True)
        deployment = work / "deployment.json"
        if deployment.exists():
            check(read(deployment) == cell, f"{cell_id}: deployment changed in the existing directory")
        else:
            persist(deployment, cell, new=True)

        def drive(operation, phase=None):
            return subprocess.run([str(driver), operation, str(work), *([phase] if phase else [])], check=True)

        try:
            drive("start")
            session = read(work / "session.json")
            weights_proof = require_weights(cell, Path(session["weights_receipt"]) if "weights_receipt" in session else None)
            request = client(session["base_url"], Path(session["key_file"]).read_text().strip())
            for phase in pending:
                window = phase_name(phase, block)
                drive("before", window)
                output = directory / f"{cell_id}.{window}.json"
                try:
                    measure(cell_id, cell, phase, request, output, session["image_digest"],
                            session["source_commit"], timeout, block=block, session_id=session.get("session_id"),
                            weights_proof=weights_proof)
                finally:
                    drive("after", window)
                snapshot = work / f"{window}.physical-input.json"
                if snapshot.is_file():
                    record_physical(directory, cell_id, cell, phase, block, read(snapshot))
        except (ValueError, KeyError, OSError, HTTPException, subprocess.CalledProcessError) as error:
            print(f"{cell_id}: {type(error).__name__}", file=sys.stderr)
        finally:
            drive("stop")
    return report(protocol, directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "manifest", "verify-weights", "run", "record-physical", "report", "batch", "quality", "select"):
        action = sub.add_parser(name)
        action.add_argument("--local-manifest", type=Path)
        action.add_argument("--local-k3-manifest", type=Path)
        action.add_argument("--microbatch", type=int, choices=(128, 256, 512), default=256)
        action.add_argument("--tensor-split", choices=("31,30", "30,31"), default="31,30")
        if name in ("plan", "manifest", "verify-weights", "run"):
            action.add_argument("output", type=Path)
        if name in ("manifest", "verify-weights", "run", "record-physical"):
            action.add_argument("--cell", required=True)
        if name in ("report", "batch", "quality", "select", "record-physical"):
            action.add_argument("directory", type=Path)
        if name == "select":
            action.add_argument("--quality-dir", type=Path, required=True)
            action.add_argument("--control")
            action.add_argument("--manifest-out", type=Path)
        if name == "batch":
            action.add_argument("--driver", type=Path, required=True)
            action.add_argument("--cell", action="append")
            action.add_argument("--phase", choices=PHASES, action="append")
            action.add_argument("--confirm-block", type=int, choices=CONFIRM_BLOCKS)
        if name == "verify-weights":
            action.add_argument("--weights-root", type=Path, required=True)
        if name in ("batch", "run"):
            action.add_argument("--timeout", type=int, default=900)
        if name in ("run", "record-physical"):
            action.add_argument("--phase", choices=PHASES, required=True)
            action.add_argument("--confirm-block", type=int, choices=CONFIRM_BLOCKS)
        if name == "record-physical":
            action.add_argument("--snapshot", type=Path, required=True)
        if name == "run":
            action.add_argument("--base-url", required=True)
            action.add_argument("--key-file", type=Path, required=True)
            action.add_argument("--image-digest", required=True)
            action.add_argument("--source-commit", required=True)
            action.add_argument("--weights-receipt", type=Path, required=True)
            action.add_argument("--session-id")
    args = parser.parse_args(argv)
    try:
        protocol = plan(read(args.local_manifest) if args.local_manifest else None,
                        local_k3=read(args.local_k3_manifest) if args.local_k3_manifest else None,
                        microbatch=args.microbatch,
                        tensor_split=tuple(int(n) for n in args.tensor_split.split(",")))
        if args.command in ("batch", "run"):
            check(1 <= args.timeout <= 1800, "request timeout must be 1–1800 seconds")
        if args.command == "select":
            control = args.control or next(name for name in protocol["cells"] if name.startswith("iq3-s-q8_0-tcp"))
            check(control in protocol["cells"], "unknown control cell")
            result = select(protocol, args.directory, args.quality_dir, control)
            if result["winner"] and args.manifest_out:
                persist(args.manifest_out, candidate_manifest(protocol["cells"][result["winner"]["cell"]]), new=True)
            print(json.dumps(result, indent=2))
            return 0 if result["winner"] else 1
        if args.command in ("report", "batch", "quality"):
            if args.command == "batch":
                cells = args.cell or list(protocol["cells"])
                check(len(cells) == len(set(cells)) and set(cells) <= set(protocol["cells"]), "unknown or repeated cell")
                phases = list(dict.fromkeys(args.phase or (["confirm"] if args.confirm_block else PHASES)))
                check(args.confirm_block is None or phases == ["confirm"], "confirmation blocks only run the confirm phase")
                result = batch(protocol, args.directory.resolve(), args.driver.resolve(strict=True),
                               phases, cells, block=args.confirm_block, timeout=args.timeout)
            else:
                result = (report if args.command == "report" else quality)(protocol, args.directory)
            print(json.dumps(result, indent=2))
            return 0 if result["complete"] else 1
        if args.command == "plan":
            persist(args.output, protocol, new=True)
        else:
            cell = protocol["cells"][args.cell]
            if args.command == "manifest":
                persist(args.output, candidate_manifest(cell), new=True)
            elif args.command == "verify-weights":
                persist(args.output, weights_receipt(cell, args.weights_root), new=True)
            elif args.command == "record-physical":
                print(json.dumps(record_physical(args.directory, args.cell, cell, args.phase, args.confirm_block,
                                                 read(args.snapshot)), indent=2))
            else:
                weights_proof = require_weights(cell, args.weights_receipt)
                request = client(args.base_url, args.key_file.read_text().strip())
                measure(args.cell, cell, args.phase, request, args.output, args.image_digest, args.source_commit, args.timeout,
                        block=args.confirm_block, session_id=args.session_id, weights_proof=weights_proof)
    except (ValueError, KeyError, OSError, HTTPException, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
