#!/usr/bin/env python3
"""Run a bounded UMA API benchmark matrix and checkpoint the receipt after each cell."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from http.client import HTTPException
import ipaddress
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener, install_opener

if __package__:
    from . import bench_api
else:
    import bench_api

PROBE_PROMPT = "In one short sentence, explain what a thermometer measures."
PROMPTS = {
    "prose": "Explain how an urban community garden works. Give four practical steps, then summarize the benefits in one sentence.",
    "code": "Write a short Python function that counts case-insensitive words in a string and returns a dictionary. Include two examples.",
    "structured": "Return just a JSON object with keys count and total. Count the numbers in this list and report their sum: 3, 8, 12, 17.",
    "korean": "공공 도서관에서 처음 책을 빌리는 사람에게 필요한 절차를 한국어로 네 문장으로 설명하세요.",
    "context": "Read these independent garden observations. Then name the plot with exactly 17 seedlings and state when it was watered.\n"
               + "\n".join(f"Plot {index:03}: {index % 12 + 1} seedlings, watered at noon."
                           for index in range(1, 64))
               + "\nPlot 064: 17 seedlings, watered at dawn. Answer in one sentence.",
}
PROFILES = {
    "quick": {"cases": ("prose",), "concurrency": (1, 4), "batches": 1, "max_tokens": 128},
    "standard": {"cases": tuple(PROMPTS), "concurrency": (1, 2, 4), "batches": 3, "max_tokens": 256},
    "interactive": {"cases": ("512", "30720"), "concurrency": (1,), "batches": 20, "max_tokens": 256},
}
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
PROMPT_LABEL = "Exercise {case}-{concurrency}-{request_number}.\n"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def sha256(content):
    return hashlib.sha256(content.encode() if isinstance(content, str) else content).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def persist(path, receipt, *, new=False):
    if new:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        return
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".bench-matrix-",
                                delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(receipt, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def endpoint(value):
    parts = urlsplit(value)
    if not parts.hostname or parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise ValueError("base URL must contain a host and no credentials, query, or fragment")
    if parts.scheme != "https":
        try:
            loopback = ipaddress.ip_address(parts.hostname).is_loopback
        except ValueError:
            loopback = parts.hostname.lower() == "localhost"
        if parts.scheme != "http" or not loopback:
            raise ValueError("use an HTTPS API endpoint or loopback HTTP")
    if parts.port is not None and parts.port == 0:
        raise ValueError("API port must be nonzero")
    return value.rstrip("/")


def measure(base, key, model, request_id, prompt, max_tokens, activation_timeout, reasoning_budget=None, **request_options):
    result = {"request_id": request_id, "prompt_sha256": sha256(prompt)}
    started = time.monotonic()
    try:
        result.update(bench_api.measure(base, key, model, request_id, prompt, max_tokens, activation_timeout,
                                        reasoning_budget, **request_options))
    except HTTPError as error:
        error.close()
        result.update(failure=f"HTTP {error.code}", elapsed_seconds=time.monotonic() - started)
        retry = error.headers.get("Retry-After", "") if error.headers is not None else ""
        if retry.isdecimal() and len(retry) <= 6:
            result["retry_after_seconds"] = int(retry)
    except bench_api.IncompleteStream as error:
        result.update(failure=str(error), elapsed_seconds=time.monotonic() - started,
                      completion_tokens=error.completion_tokens, finish_reason=error.finish_reason)
    except (URLError, OSError, HTTPException, RuntimeError, ValueError, TypeError, AttributeError) as error:
        result.update(failure=type(error).__name__, elapsed_seconds=time.monotonic() - started)
    return result


def run_cell(base, key, model, case, concurrency, batches, max_tokens, reasoning_budget=None, *, interactive_prompt=None, timeout=240):
    active = peak = 0
    lock = Lock()

    def run(request_id):
        nonlocal active, peak
        prompt = (PROMPT_LABEL.format(case=case, concurrency=concurrency, request_number=request_id + 1) + PROMPTS[case]
                  if interactive_prompt is None else interactive_prompt)
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            options = {} if interactive_prompt is None else {"uncached": True, "timeout": timeout}
            measured = measure(base, key, model, request_id, prompt, max_tokens, 0, reasoning_budget, **options)
            if interactive_prompt is not None and "failure" not in measured and measured["prompt_tokens"] != int(case):
                measured["failure"] = "prompt token count differs from the interactive cell"
            return measured
        finally:
            with lock:
                active -= 1

    started = time.monotonic()
    results = []
    observed = concurrency
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for batch in range(batches):
            peak = 0
            first = batch * concurrency
            results.extend(pool.map(run, range(first, first + concurrency)))
            observed = min(observed, peak)
    elapsed = time.monotonic() - started
    samples = [entry for entry in results if "failure" not in entry]
    failures = [entry for entry in results if "failure" in entry]
    return {"case": case, "concurrency": concurrency, "observed_concurrency": observed,
            "requests": len(results), "elapsed_seconds": elapsed, "successful_requests": len(samples),
            "failed_requests": len(failures), **bench_api.summarize(samples, elapsed),
            "samples": samples, "failures": failures}


def load_manifest(path, models):
    if path is None:
        return None
    raw = path.read_bytes()
    return manifest_summary(json.loads(raw), models, sha256(raw))


def manifest_summary(manifest, models, digest):
    if not isinstance(manifest, dict) or not isinstance(manifest.get("models"), list):
        raise ValueError("expected a UMA manifest with a model list")
    profiles = {item["id"]: item for item in manifest["models"] if item.get("kind") == "generation"}
    if not all(model in profiles for model in models):
        raise ValueError("the supplied manifest must describe every selected generation model")
    return {"sha256": digest, "nodes": manifest["nodes"], "profiles": {
        model: {**{name: profiles[model].get(name) for name in ("context", "slots", "cache", "placement", "lazy_table")},
                **{name: profiles[model][name]
                   for name in ("microbatch", "tensor_split", "request_timeout_seconds", "load_mode")
                   if name in profiles[model]},
                "weights": [{name: item.get(name) for name in ("bytes", "sha256", "revision")}
                            for item in profiles[model]["files"]]}
        for model in models}}


def campaign(base, key, output, models, settings, identities, manifest, interactive_prompts=None):
    receipt = {"schema": 1, "started_at": utc_now(), "status": "running", "settings": settings,
               "identities": identities, "manifest": manifest, "models": [], "in_progress": None}
    persist(output, receipt, new=True)
    failed = False
    try:
        for model in models:
            budget = settings.get("reasoning_budgets", {}).get(model)
            model_receipt = {"id": model, "activation_probe": None, "cells": []}
            receipt["models"].append(model_receipt)
            receipt["in_progress"] = {"model": model, "phase": "activation_probe"}
            persist(output, receipt)
            activation = measure(base, key, model, 0, PROBE_PROMPT, settings["max_tokens"],
                                 settings["activation_timeout_seconds"], budget)
            activation["activation_observed"] = (
                bool(activation.get("activation_retries")) if "failure" not in activation else None)
            model_receipt["activation_probe"] = activation
            receipt["in_progress"] = None
            persist(output, receipt)
            if "failure" in activation:
                failed = True
                continue
            for case in settings["cases"]:
                for concurrency in settings["concurrency"]:
                    receipt["in_progress"] = {"model": model, "phase": "warm", "case": case,
                                              "concurrency": concurrency}
                    persist(output, receipt)
                    cell = run_cell(base, key, model, case, concurrency, settings["batches_per_cell"],
                                    settings["max_tokens"], budget,
                                    interactive_prompt=interactive_prompts[case] if interactive_prompts else None,
                                    timeout=settings.get("http_inactivity_timeout_seconds", 240))
                    model_receipt["cells"].append(cell)
                    failed |= bool(cell["failures"]) or cell["observed_concurrency"] < concurrency
                    receipt["in_progress"] = None
                    persist(output, receipt)
        receipt["status"] = "completed_with_failures" if failed else "completed"
        receipt["in_progress"] = None
    except KeyboardInterrupt:
        receipt["status"] = "interrupted"
    except Exception as error:
        receipt["status"] = "aborted"
        receipt["failure"] = type(error).__name__
        raise
    finally:
        receipt["updated_at"] = utc_now()
        persist(output, receipt)
    return {"completed": 0, "completed_with_failures": 1, "interrupted": 130}[receipt["status"]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="API root without /v1")
    parser.add_argument("key_file", type=Path)
    parser.add_argument("output", type=Path, help="new JSON receipt in an existing directory")
    parser.add_argument("--model", action="append", required=True, help="generation ID, repeated in execution order")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="quick")
    for length in (512, 2048, 8192, 30720):
        parser.add_argument(f"--prompt-{length}", type=Path, help=f"interactive prompt that renders to {length:,} tokens")
    parser.add_argument("--max-tokens", type=int, help="output cap override (16 to 1024)")
    parser.add_argument("--reasoning-budget", action="append", default=[], metavar="MODEL=TOKENS",
                        help="override the native reasoning budget for a selected model")
    parser.add_argument("--activation-timeout", type=int, default=1100,
                        help="503 retry budget in seconds for the first request only (default: 1100)")
    parser.add_argument("--manifest", type=Path, help="deployed tier manifest for recording profile settings")
    parser.add_argument("--image-digest")
    parser.add_argument("--source-commit")
    parser.add_argument("--catalog-revision")
    args = parser.parse_args(argv)
    preset = PROFILES[args.profile]
    max_tokens = preset["max_tokens"] if args.max_tokens is None else args.max_tokens
    models = args.model
    if len(models) > 12 or len(set(models)) != len(models) or not all(MODEL_ID.fullmatch(model) for model in models):
        parser.error("provide up to twelve unique generation IDs")
    if not 16 <= max_tokens <= 1024 or not 0 <= args.activation_timeout <= 1200:
        parser.error("max tokens must be 16 to 1024 and activation timeout 0 to 1200 seconds")
    budgets = {}
    for item in args.reasoning_budget:
        model, _, value = item.partition("=")
        if model not in models or model in budgets or not re.fullmatch(r"[0-9]{1,4}", value) or int(value) > max_tokens:
            parser.error("each reasoning budget needs a unique selected model and a token count within the output cap")
        budgets[model] = int(value)
    identities = {name: getattr(args, name) for name in ("image_digest", "source_commit", "catalog_revision")}
    for name, value in identities.items():
        pattern = r"sha256:[a-f0-9]{64}" if name == "image_digest" else r"[a-f0-9]{40}"
        if value is not None and not re.fullmatch(pattern, value):
            parser.error(f"invalid {name} pin")
    try:
        base = endpoint(args.base_url)
        key = args.key_file.read_text().strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", key):
            raise ValueError("key file must contain a Dubu bearer key")
        manifest = load_manifest(args.manifest, models)
        prompts = {}
        timeout = 120
        prompt_files = {str(n): path for n in (512, 2048, 8192, 30720)
                        if (path := getattr(args, f"prompt_{n}")) is not None}
        if args.profile == "interactive":
            if (len(models) != 1 or not manifest or not args.prompt_512 or not args.prompt_30720 or
                    not args.image_digest or not args.source_commit):
                raise ValueError("interactive requires one model, a manifest, both prompts, and image and source pins")
            profile = manifest["profiles"][models[0]]
            timeout = profile.get("request_timeout_seconds", 240)
            if type(timeout) is not int or not 115 <= timeout <= 21600:
                raise ValueError("interactive manifest has an invalid request timeout")
            if (profile["context"], profile["slots"]) != (32768, 1):
                raise ValueError("interactive requires one 32768-token slot")
            if ("2048" in prompt_files) != ("8192" in prompt_files):
                raise ValueError("supply both intermediate prompts for the four-depth interactive matrix")
            prompts = {length: path.read_text(encoding="utf-8") for length, path in prompt_files.items()}
            if not all(prompt.strip() for prompt in prompts.values()):
                raise ValueError("interactive prompts must contain text")
        elif prompt_files:
            raise ValueError("prompt files require the interactive profile")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    cases = tuple(prompts) if prompts else preset["cases"]
    settings = {"profile": args.profile, "model_order": models, "cases": cases,
                "concurrency": preset["concurrency"], "batches_per_cell": preset["batches"],
                "max_tokens": max_tokens, "temperature": 0, "stream": True,
                "reasoning_budgets": budgets,
                "activation_timeout_seconds": args.activation_timeout, "http_inactivity_timeout_seconds": timeout,
                "prompt_label_format": None if prompts else PROMPT_LABEL,
                "case_prompt_sha256": {case: sha256((prompts or PROMPTS)[case]) for case in cases},
                "probe_prompt_sha256": sha256(PROBE_PROMPT),
                "tool_sha256": {Path(path).name: sha256(Path(path).read_bytes())
                                for path in (__file__, bench_api.__file__)}}
    install_opener(build_opener(ProxyHandler({}), NoRedirect()))
    try:
        return campaign(base, key, args.output, models, settings, identities, manifest, interactive_prompts=prompts or None)
    except OSError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
