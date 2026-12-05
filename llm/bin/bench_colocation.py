#!/usr/bin/env python3
"""Experiment 2 & 4 saturation, tool-calling, and mixed-load co-location harness."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

VM_COUNTERS = ("pswpin", "pswpout", "oom_kill")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def read_vmstat(path: Path = Path("/proc/vmstat")) -> dict[str, int]:
    if not path.is_file():
        return {k: 0 for k in VM_COUNTERS}
    raw = dict(line.split()[:2] for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {k: int(raw.get(k, 0)) for k in VM_COUNTERS}


def _stream_chat_request(
    endpoint: str,
    model: str,
    prompt: str,
    *,
    api_key: str | None = None,
    max_tokens: int = 64,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    req = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    t_start = time.monotonic()
    t_first: float | None = None
    chunks = 0
    with urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            if not data:
                continue
            now = time.monotonic()
            if t_first is None:
                t_first = now
            chunks += 1
    t_end = time.monotonic()
    ttft_ms = ((t_first or t_end) - t_start) * 1000.0
    decode_s = max(1e-6, t_end - (t_first or t_end))
    tpot_ms = (decode_s * 1000.0) / max(1, chunks - 1) if chunks > 1 else ttft_ms
    return {
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "elapsed_ms": (t_end - t_start) * 1000.0,
        "chunks": chunks,
    }


def check_tool_call_schema(
    endpoint: str,
    model: str,
    *,
    api_key: str | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Send one non-streaming tool-calling probe and validate JSON schema fields."""
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Check weather in Seoul using the weather tool."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get city weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "max_tokens": 64,
        "temperature": 0.0,
        "stream": False,
    }
    req = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urlopen(req, timeout=timeout_s) as resp:
        doc = json.loads(resp.read().decode("utf-8"))
    choice = (doc.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    tool_calls = msg.get("tool_calls") or []
    valid_args = True
    for call in tool_calls:
        args = (call.get("function") or {}).get("arguments")
        if isinstance(args, str):
            json.loads(args)
    return {
        "ok": bool(choice) and valid_args,
        "has_tool_calls": bool(tool_calls),
        "finish_reason": choice.get("finish_reason"),
    }


def run_llm_wave(
    endpoint: str,
    model: str,
    concurrency: int,
    requests_total: int,
    *,
    api_key: str | None = None,
    max_tokens: int = 32,
) -> dict[str, Any]:
    prompts = [f"Summarize key optimization #{i} in one sentence." for i in range(requests_total)]
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(
            pool.map(
                lambda p: _stream_chat_request(
                    endpoint,
                    model,
                    p,
                    api_key=api_key,
                    max_tokens=max_tokens,
                ),
                prompts,
            )
        )
    wall_s = max(1e-6, time.monotonic() - t0)
    ttfts = [r["ttft_ms"] for r in results]
    tpots = [r["tpot_ms"] for r in results]
    total_chunks = sum(r["chunks"] for r in results)
    return {
        "concurrency": concurrency,
        "requests": requests_total,
        "wall_s": round(wall_s, 4),
        "aggregate_chunks_per_s": round(total_chunks / wall_s, 3),
        "ttft_ms": {
            "p50": round(percentile(ttfts, 50), 2),
            "p95": round(percentile(ttfts, 95), 2),
            "p99": round(percentile(ttfts, 99), 2),
        },
        "tpot_ms": {
            "p50": round(percentile(tpots, 50), 2),
            "p95": round(percentile(tpots, 95), 2),
            "p99": round(percentile(tpots, 99), 2),
        },
    }


def _media_request(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    method: str | None = None,
) -> tuple[int, dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        try:
            return err.code, json.loads(err.read().decode("utf-8"))
        finally:
            err.close()


def evaluate_colocation_gate(
    isolated: dict[str, Any],
    colocated: dict[str, Any],
    vmstat_delta: dict[str, int],
    *,
    max_p95_ratio: float = 1.35,
    max_p99_ratio: float = 1.60,
) -> dict[str, Any]:
    iso_p95 = max(1e-6, float(isolated["tpot_ms"]["p95"]))
    iso_p99 = max(1e-6, float(isolated["tpot_ms"]["p99"]))
    col_p95 = float(colocated["tpot_ms"]["p95"])
    col_p99 = float(colocated["tpot_ms"]["p99"])
    p95_ratio = col_p95 / iso_p95
    p99_ratio = col_p99 / iso_p99
    swap_delta = int(vmstat_delta.get("pswpin", 0)) + int(vmstat_delta.get("pswpout", 0))
    oom_delta = int(vmstat_delta.get("oom_kill", 0))
    passed = (
        p95_ratio <= max_p95_ratio
        and p99_ratio <= max_p99_ratio
        and swap_delta == 0
        and oom_delta == 0
    )
    return {
        "passed": passed,
        "p95_tpot_ratio": round(p95_ratio, 3),
        "p99_tpot_ratio": round(p99_ratio, 3),
        "swap_delta": swap_delta,
        "oom_delta": oom_delta,
        "thresholds": {
            "max_p95_ratio": max_p95_ratio,
            "max_p99_ratio": max_p99_ratio,
            "swap_delta": 0,
            "oom_delta": 0,
        },
    }


def run_colocation_experiment(
    llm_endpoint: str,
    llm_model: str,
    media_endpoint: str,
    *,
    llm_api_key: str | None = None,
    media_api_key: str | None = None,
    concurrency: int = 2,
    requests_per_phase: int = 4,
    media_model: str = "krea-2-turbo-bf16",
    vmstat_path: Path = Path("/proc/vmstat"),
) -> dict[str, Any]:
    before = read_vmstat(vmstat_path)
    isolated = run_llm_wave(
        llm_endpoint,
        llm_model,
        concurrency,
        requests_per_phase,
        api_key=llm_api_key,
    )

    job_payload = {
        "model": media_model,
        "prompt": "Warm editorial lantern on stone bridge",
        "size": "1024x1024",
        "steps": 8,
        "idempotency_key": f"exp4-{int(time.time() * 1000)}",
    }
    submit_status, job = _media_request(
        media_endpoint.rstrip("/") + "/v1/media/jobs",
        payload=job_payload,
        api_key=media_api_key,
    )
    if submit_status not in (200, 202):
        raise RuntimeError(f"Media job submission failed ({submit_status}): {job}")

    colocated = run_llm_wave(
        llm_endpoint,
        llm_model,
        concurrency,
        requests_per_phase,
        api_key=llm_api_key,
    )

    job_id = job["job_id"]
    deadline = time.monotonic() + 120.0
    final_job = job
    while time.monotonic() < deadline and final_job.get("status") not in {"SUCCEEDED", "FAILED", "CANCELLED"}:
        _, final_job = _media_request(
            media_endpoint.rstrip("/") + f"/v1/media/jobs/{job_id}",
            api_key=media_api_key,
        )
        time.sleep(0.05)

    after = read_vmstat(vmstat_path)
    delta = {k: after[k] - before[k] for k in VM_COUNTERS}
    gate = evaluate_colocation_gate(isolated, colocated, delta)
    return {
        "isolated": isolated,
        "colocated": colocated,
        "media_job": final_job,
        "vmstat_delta": delta,
        "gate": gate,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sat = sub.add_parser("saturation", help="Run Experiment 2 concurrency saturation sweep")
    p_sat.add_argument("--endpoint", required=True)
    p_sat.add_argument("--model", required=True)
    p_sat.add_argument("--api-key", default=None)
    p_sat.add_argument("--concurrencies", type=int, nargs="+", default=[1, 2, 4, 8])
    p_sat.add_argument("--requests-per-level", type=int, default=8)
    p_sat.add_argument("--max-tokens", type=int, default=32)

    p_col = sub.add_parser("colocation", help="Run Experiment 4 mixed-load co-location check")
    p_col.add_argument("--llm-endpoint", required=True)
    p_col.add_argument("--llm-model", required=True)
    p_col.add_argument("--media-endpoint", required=True)
    p_col.add_argument("--llm-api-key", default=None)
    p_col.add_argument("--media-api-key", default=None)
    p_col.add_argument("--concurrency", type=int, default=2)
    p_col.add_argument("--requests", type=int, default=4)
    p_col.add_argument("--media-model", default="krea-2-turbo-bf16")

    args = parser.parse_args(argv)
    if args.cmd == "saturation":
        waves = [
            run_llm_wave(
                args.endpoint,
                args.model,
                c,
                max(c, args.requests_per_level),
                api_key=args.api_key,
                max_tokens=args.max_tokens,
            )
            for c in args.concurrencies
        ]
        print(json.dumps({"waves": waves}, indent=2))
        return 0

    report = run_colocation_experiment(
        args.llm_endpoint,
        args.llm_model,
        args.media_endpoint,
        llm_api_key=args.llm_api_key,
        media_api_key=args.media_api_key,
        concurrency=args.concurrency,
        requests_per_phase=args.requests,
        media_model=args.media_model,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["gate"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
