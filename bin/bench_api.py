#!/usr/bin/env python3
"""Measure time to visible output and completion against a task-owned head."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import statistics
from threading import Lock
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class IncompleteStream(RuntimeError):
    def __init__(self, message, usage, finish_reason):
        super().__init__(message)
        self.completion_tokens = usage.get("completion_tokens")
        self.finish_reason = finish_reason


def measure(base, key, model, request_id, prompt=None, max_tokens=128, activation_timeout=0,
            reasoning_budget=None, *, uncached=False, request_timeout=None, timeout=120):
    if prompt is None:
        prompt = (f"Write a short factual description of landmark number {request_id % 17 + 1} "
                  "from a numbered list of notable bridges. Include a title and the city.")
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True},
            "temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
    if reasoning_budget is not None:
        body["reasoning_budget_tokens"] = reasoning_budget
    if uncached:
        body["cache_prompt"] = False
    request = Request(base + "/v1/chat/completions", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
    }, data=json.dumps(body).encode())
    socket_timeout = timeout if request_timeout is None else request_timeout
    start = time.monotonic()
    attempts = 0
    while True:
        try:
            response = urlopen(request, timeout=socket_timeout)
            break
        except HTTPError as error:
            with error:
                retry = error.headers.get("Retry-After", "")
                remaining = start + activation_timeout - time.monotonic()
                if error.code != 503 or not retry.isdecimal() or len(retry) > 6 or remaining <= 0:
                    raise
            attempts += 1
            time.sleep(min(remaining, max(1, int(retry))))
            if time.monotonic() >= start + activation_timeout:
                raise TimeoutError("model activation did not finish before the deadline")

    first_content = first_generated = last_generated = None
    complete = False
    usage = {}
    timings = {}
    finish_reason = None
    with response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                complete = True
                break
            event = json.loads(payload)
            if event.get("error") is not None:
                raise RuntimeError("stream reported an error")
            choices = event.get("choices", [])
            deltas = [choice.get("delta", {}) for choice in choices]
            for choice in choices:
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
            content = [text for delta in deltas if isinstance(text := delta.get("content"), str)]
            visible = any(text.strip() for text in content)
            reasoning = any(delta.get("reasoning_content") or delta.get("reasoning") for delta in deltas)
            if any(content) or reasoning:
                last_generated = time.monotonic() - start
                if first_generated is None:
                    first_generated = last_generated
                if visible and first_content is None:
                    first_content = last_generated
            if isinstance(event.get("timings"), dict):
                timings.update(event["timings"])
            event_usage = event.get("usage")
            if isinstance(event_usage, dict) and event_usage:
                usage = event_usage
    if not complete:
        raise IncompleteStream("stream ended without [DONE]", usage, finish_reason)
    if first_content is None:
        raise IncompleteStream("completed stream had no visible output", usage, finish_reason)
    if not isinstance(finish_reason, str) or not finish_reason.strip():
        raise IncompleteStream("completed stream had no finish reason", usage, finish_reason)
    prompt_tokens = usage.get("prompt_tokens")
    tokens = usage.get("completion_tokens")
    if type(prompt_tokens) is not int or prompt_tokens <= 0 or type(tokens) is not int or tokens <= 0:
        raise IncompleteStream("completed stream had no positive token usage", usage, finish_reason)
    if uncached and (timings.get("cache_n", 0) or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)):
        raise IncompleteStream("uncached request reused prompt tokens", usage, finish_reason)
    def backend_rate(name):
        rate = timings.get(name)
        return rate if type(rate) in (float, int) and math.isfinite(rate) and rate > 0 else None

    decode = last_generated - first_generated
    return {"ttft_seconds": first_content, "elapsed_seconds": time.monotonic() - start,
            "first_generated_token_seconds": first_generated,
            "prompt_tokens": prompt_tokens, "completion_tokens": tokens, "finish_reason": finish_reason,
            "decode_tokens_per_second": (tokens - 1) / decode if tokens > 1 and decode else None,
            "prefill_tokens_per_second": backend_rate("prompt_per_second"),
            "backend_decode_tokens_per_second": backend_rate("predicted_per_second"), "activation_retries": attempts}


def summarize(samples, elapsed):
    ttft = sorted(sample["ttft_seconds"] for sample in samples)
    decode = [sample["decode_tokens_per_second"] for sample in samples
              if sample.get("decode_tokens_per_second") is not None]
    prefill = [row["prefill_tokens_per_second"] for row in samples if row.get("prefill_tokens_per_second") is not None]
    tokens = [sample["completion_tokens"] for sample in samples]
    return {
        "median_prefill_tokens_per_second": statistics.median(prefill) if prefill else None,
        "median_ttft_seconds": statistics.median(ttft) if ttft else None,
        "p95_ttft_seconds": ttft[math.ceil(len(ttft) * 0.95) - 1] if ttft else None,
        "median_decode_tokens_per_second": statistics.median(decode) if decode else None,
        "wall_completion_tokens_per_second": sum(tokens) / elapsed if tokens and None not in tokens else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("key_file", type=Path)
    parser.add_argument("--model", default="gemma-4-31b")
    parser.add_argument("--concurrency", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--soak-minutes", type=int, default=0)
    parser.add_argument("--prompt-file", type=Path, help="UTF-8 prompt shared by the requests")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--request-timeout", type=int, default=120, help="socket idle timeout in seconds")
    parser.add_argument("--warmup", type=int, default=0, help="discard this many serial warmup requests")
    parser.add_argument("--activation-timeout", type=int, default=0,
                        help="include up to this many seconds of 503 activation retries in first-token latency")
    args = parser.parse_args()
    if min(args.requests, args.max_tokens, args.request_timeout) < 1 or min(args.soak_minutes, args.warmup, args.activation_timeout) < 0:
        parser.error("requests and output tokens must be positive, and durations and warmup must be non-negative")
    prompt = args.prompt_file.read_bytes() if args.prompt_file else None
    if prompt is not None and not prompt.strip():
        parser.error("prompt file must contain a nonempty UTF-8 prompt")
    key = args.key_file.read_text().strip()
    base = args.base_url.rstrip("/")
    lock = Lock()
    active = batch_peak = 0
    options = (prompt.decode("utf-8") if prompt else None, args.max_tokens, args.activation_timeout)

    for index in range(args.warmup):
        measure(base, key, args.model, index, *options, request_timeout=args.request_timeout)

    def run(request_id):
        nonlocal active, batch_peak
        with lock:
            active += 1
            batch_peak = max(batch_peak, active)
        try:
            return measure(base, key, args.model, request_id, *options, request_timeout=args.request_timeout)
        except HTTPError as error:
            return {"request_id": request_id, "failure": f"HTTP {error.code}"}
        except IncompleteStream as error:
            return {"request_id": request_id, "failure": str(error),
                    "completion_tokens": error.completion_tokens, "finish_reason": error.finish_reason}
        except (URLError, OSError, RuntimeError, ValueError) as error:
            return {"request_id": request_id, "failure": type(error).__name__}
        finally:
            with lock:
                active -= 1

    start = time.monotonic()
    deadline = start + args.soak_minutes * 60
    results = []
    observed_concurrency = args.concurrency
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        while not results or time.monotonic() < deadline:
            batch_peak = 0
            count = len(results)
            results.extend(pool.map(run, range(count, count + args.requests)))
            observed_concurrency = min(observed_concurrency, batch_peak)
            if any("failure" in result for result in results[count:]):
                break
    elapsed = time.monotonic() - start
    failures = [item for item in results if "failure" in item]
    samples = [item for item in results if "failure" not in item]
    print(json.dumps({"model": args.model, "concurrency": args.concurrency,
                      "observed_concurrency": observed_concurrency,
                      "elapsed_seconds": elapsed, "max_tokens": args.max_tokens, "warmup_requests": args.warmup,
                      "request_timeout_seconds": args.request_timeout,
                      "prompt_sha256": hashlib.sha256(prompt).hexdigest() if prompt else None,
                      "successful_requests": len(samples), "failed_requests": len(failures),
                      **summarize(samples, elapsed), "samples": samples, "failures": failures}, indent=2))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
