#!/usr/bin/env python3
"""OpenAI-compatible streaming serving benchmark for dubu-server, vLLM, and SGLang.

Measures TTFT, ITL, TPOT, and E2E latency (P50/P95/P99), aggregate output and total
throughput (tok/s), request rate (req/s), error/429 counts, and prompt prefix-cache
hit rate (`usage.prompt_tokens_details.cached_tokens`) across concurrency sweeps
under both cold (unique-prompt) and shared-prefix workloads.

Uses Python 3 standard library only (zero external packages required).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import ssl
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any


VOCAB_WORDS = [
    "architecture", "bandwidth", "batcher", "cache", "cluster", "compaction",
    "concurrency", "context", "decode", "dispatch", "distributed", "endpoint",
    "engine", "gateway", "hardware", "inference", "kernel", "latency", "layer",
    "memory", "metric", "model", "network", "node", "offload", "paged",
    "pipeline", "prefill", "prefix", "protocol", "quantized", "queue", "radix",
    "replica", "request", "router", "runtime", "schedule", "server", "slot",
    "stream", "system", "telemetry", "tensor", "throughput", "tile", "token",
    "unified", "vector", "weight", "window", "worker",
]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    rank = (pct / 100.0) * (len(xs) - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(xs) - 1)
    frac = rank - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def make_word_block(n_words: int, seed: int) -> str:
    n = len(VOCAB_WORDS)
    out = []
    x = (seed * 2654435761 + 1013904223) & 0xFFFFFFFF
    for i in range(n_words):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        w = VOCAB_WORDS[(x >> 16) % n]
        if i % 16 == 15:
            out.append(w + ".")
        else:
            out.append(w)
    return " ".join(out)


def build_prompt_payload(
    *,
    endpoint: str,
    model: str,
    prompt_words: int,
    max_tokens: int,
    temperature: float,
    mode: str,
    shared_prefix_ratio: float,
    req_idx: int,
    shared_doc: str,
    prompt_cache_key: str | None = None,
) -> dict[str, Any]:
    if mode == "shared-prefix":
        suffix_words = max(16, int(round(prompt_words * (1.0 - shared_prefix_ratio))))
        user_msg = (
            f"Request #{req_idx}: summarize the key technical theme in one short paragraph. "
            f"Context tag {req_idx}: {make_word_block(suffix_words, seed=10000 + req_idx)}"
        )
        messages = [
            {"role": "system", "content": shared_doc},
            {"role": "user", "content": user_msg},
        ]
        flat_prompt = f"{shared_doc}\n\n{user_msg}"
    else:
        body = make_word_block(prompt_words, seed=500000 + req_idx * 97)
        user_msg = f"Cold prompt #{req_idx}: analyze these notes briefly. {body}"
        messages = [{"role": "user", "content": user_msg}]
        flat_prompt = user_msg

    if endpoint == "/v1/completions":
        payload: dict[str, Any] = {
            "model": model,
            "prompt": flat_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    elif endpoint == "/v1/responses":
        payload = {
            "model": model,
            "input": flat_prompt,
            "max_output_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
    else:
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    if prompt_cache_key and mode == "shared-prefix":
        payload["prompt_cache_key"] = prompt_cache_key
    return payload


@dataclass
class RequestResult:
    ok: bool
    status: int
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    tpot_ms: float = 0.0
    itl_ms: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    error: str = ""


async def _read_chunked_lines(reader: asyncio.StreamReader):
    """Yield raw lines from an HTTP/1.1 Transfer-Encoding: chunked body."""
    buf = b""
    while True:
        size_line = await reader.readline()
        if not size_line:
            break
        size_str = size_line.split(b";", 1)[0].strip()
        if not size_str:
            continue
        chunk_len = int(size_str, 16)
        if chunk_len == 0:
            # Consume trailing CRLF / trailers
            while True:
                trailer = await reader.readline()
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            break
        chunk = await reader.readexactly(chunk_len)
        # Consume trailing CRLF after chunk payload
        await reader.readline()
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield line + b"\n"
    if buf:
        yield buf


async def _read_body_lines(
    reader: asyncio.StreamReader, is_chunked: bool, content_length: int | None
):
    if is_chunked:
        async for line in _read_chunked_lines(reader):
            yield line
        return
    if content_length is not None:
        data = await reader.readexactly(content_length)
        for line in data.splitlines(keepends=True):
            yield line
        return
    while True:
        line = await reader.readline()
        if not line:
            break
        yield line


def _extract_usage_fields(obj: dict[str, Any]) -> tuple[int, int, int]:
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        resp_obj = obj.get("response")
        if isinstance(resp_obj, dict):
            usage = resp_obj.get("usage")
    if not isinstance(usage, dict):
        return (0, 0, 0)
    prompt_toks = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    cached = 0
    for key in ("prompt_tokens_details", "input_tokens_details"):
        details = usage.get(key)
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            cached = int(details["cached_tokens"])
            break
    return (prompt_toks, cached, comp_toks)


def _has_token_delta(obj: dict[str, Any], endpoint: str) -> bool:
    if endpoint == "/v1/responses":
        ev_type = obj.get("type", "")
        if ev_type in ("response.output_text.delta", "response.reasoning_summary_text.delta"):
            return bool(obj.get("delta"))
        return False
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    c0 = choices[0]
    if not isinstance(c0, dict):
        return False
    if endpoint == "/v1/completions":
        return bool(c0.get("text"))
    delta = c0.get("delta")
    if isinstance(delta, dict):
        return bool(delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"))
    return False


async def send_streaming_request(
    *,
    scheme: str,
    host: str,
    port: int,
    endpoint: str,
    api_key: str | None,
    payload: dict[str, Any],
    timeout_s: float,
) -> RequestResult:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = [
        f"POST {endpoint} HTTP/1.1",
        f"Host: {host}:{port}",
        "Content-Type: application/json",
        "Accept: text/event-stream",
        f"Content-Length: {len(body)}",
        "Connection: close",
    ]
    if api_key:
        headers.append(f"Authorization: Bearer {api_key}")
    raw_req = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + body

    ssl_ctx = ssl.create_default_context() if scheme == "https" else None
    t_start = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    itl_ms: list[float] = []
    streamed_chunks = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    writer: asyncio.StreamWriter | None = None

    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx), timeout=timeout_s
        )
        writer.write(raw_req)
        await asyncio.wait_for(writer.drain(), timeout=timeout_s)

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not status_line:
            return RequestResult(ok=False, status=0, error="empty response")
        parts = status_line.decode("latin-1", errors="replace").split()
        status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0

        is_chunked = False
        content_length: int | None = None
        while True:
            hline = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if not hline or hline in (b"\r\n", b"\n"):
                break
            k, _, v = hline.decode("latin-1", errors="replace").partition(":")
            kl = k.strip().lower()
            vl = v.strip().lower()
            if kl == "transfer-encoding" and "chunked" in vl:
                is_chunked = True
            elif kl == "content-length" and vl.isdigit():
                content_length = int(vl)

        if status != 200:
            err_chunks = []
            async for line in _read_body_lines(reader, is_chunked, content_length):
                err_chunks.append(line.decode("utf-8", errors="replace").strip())
                if len(err_chunks) >= 4:
                    break
            return RequestResult(
                ok=False,
                status=status,
                e2e_ms=(time.perf_counter() - t_start) * 1000.0,
                error=" ".join(err_chunks)[:200],
            )

        deadline = t_start + timeout_s
        async for raw_line in _read_body_lines(reader, is_chunked, content_length):
            now = time.perf_counter()
            if now > deadline:
                return RequestResult(ok=False, status=408, e2e_ms=(now - t_start) * 1000.0, error="timeout")
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if "error" in obj and obj.get("type") != "response.completed":
                return RequestResult(
                    ok=False,
                    status=500,
                    e2e_ms=(now - t_start) * 1000.0,
                    error=str(obj["error"])[:200],
                )
            p_t, c_t, o_t = _extract_usage_fields(obj)
            if p_t > 0:
                prompt_tokens = p_t
            if c_t > 0:
                cached_tokens = c_t
            if o_t > 0:
                completion_tokens = o_t
            if _has_token_delta(obj, endpoint):
                if first_tok_t is None:
                    first_tok_t = now
                elif last_tok_t is not None:
                    itl_ms.append((now - last_tok_t) * 1000.0)
                last_tok_t = now
                streamed_chunks += 1

        t_end = time.perf_counter()
        if completion_tokens == 0:
            completion_tokens = streamed_chunks
        ttft_ms = ((first_tok_t - t_start) * 1000.0) if first_tok_t is not None else ((t_end - t_start) * 1000.0)
        e2e_ms = (t_end - t_start) * 1000.0
        if completion_tokens > 1 and first_tok_t is not None and last_tok_t is not None and last_tok_t > first_tok_t:
            tpot_ms = ((last_tok_t - first_tok_t) * 1000.0) / (completion_tokens - 1)
        elif itl_ms:
            tpot_ms = sum(itl_ms) / len(itl_ms)
        else:
            tpot_ms = 0.0
        return RequestResult(
            ok=True,
            status=200,
            ttft_ms=ttft_ms,
            e2e_ms=e2e_ms,
            tpot_ms=tpot_ms,
            itl_ms=itl_ms,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )
    except Exception as exc:
        return RequestResult(
            ok=False,
            status=0,
            e2e_ms=(time.perf_counter() - t_start) * 1000.0,
            error=f"{type(exc).__name__}: {exc}"[:200],
        )
    finally:
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


async def scrape_prometheus_metrics(
    scheme: str, host: str, port: int, api_key: str | None
) -> dict[str, float]:
    ssl_ctx = ssl.create_default_context() if scheme == "https" else None
    headers = [f"GET /metrics HTTP/1.1", f"Host: {host}:{port}", "Connection: close"]
    if api_key:
        headers.append(f"Authorization: Bearer {api_key}")
    raw_req = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8")
    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx), timeout=3.0
        )
        writer.write(raw_req)
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout=3.0)
        text = raw.decode("utf-8", errors="replace")
        _, _, body = text.partition("\r\n\r\n")
        out: dict[str, float] = {}
        pat = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+([0-9eE.+\-]+)$")
        for line in body.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = pat.match(line)
            if not m:
                continue
            key = m.group(1).split("{", 1)[0]
            if any(
                k in key
                for k in (
                    "prefix_cache_hit_ratio",
                    "kv_cache_usage_ratio",
                    "num_preemptions_total",
                    "num_requests_running",
                    "num_requests_waiting",
                    "prefix_cache_tokens_hit_total",
                    "prefix_cache_tokens_queried_total",
                )
            ):
                out[key] = float(m.group(2))
        return out
    except Exception:
        return {}
    finally:
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


def sample_pid_rss_mib(pid: int | None) -> tuple[float, float]:
    """Return (VmRSS MiB, VmHWM MiB) for a local Linux PID, or (0.0, 0.0)."""
    if not pid:
        return (0.0, 0.0)
    try:
        rss = hwm = 0.0
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = float(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    hwm = float(line.split()[1]) / 1024.0
        return (rss, hwm)
    except OSError:
        return (0.0, 0.0)


async def run_sweep_cell(
    *,
    scheme: str,
    host: str,
    port: int,
    endpoint: str,
    model: str,
    api_key: str | None,
    concurrency: int,
    num_requests: int,
    prompt_words: int,
    max_tokens: int,
    temperature: float,
    mode: str,
    shared_prefix_ratio: float,
    shared_doc: str,
    timeout_s: float,
    server_pid: int | None,
    req_idx_offset: int,
    prompt_cache_key: str | None = None,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    results: list[RequestResult] = []

    async def worker(i: int):
        payload = build_prompt_payload(
            endpoint=endpoint,
            model=model,
            prompt_words=prompt_words,
            max_tokens=max_tokens,
            temperature=temperature,
            mode=mode,
            shared_prefix_ratio=shared_prefix_ratio,
            req_idx=req_idx_offset + i,
            shared_doc=shared_doc,
            prompt_cache_key=prompt_cache_key,
        )
        async with sem:
            res = await send_streaming_request(
                scheme=scheme,
                host=host,
                port=port,
                endpoint=endpoint,
                api_key=api_key,
                payload=payload,
                timeout_s=timeout_s,
            )
            results.append(res)

    t0 = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(num_requests)))
    wall_s = max(time.perf_counter() - t0, 1e-6)

    ok_res = [r for r in results if r.ok]
    err_res = [r for r in results if not r.ok]
    n_429 = sum(1 for r in err_res if r.status == 429)

    ttfts = [r.ttft_ms for r in ok_res]
    tpots = [r.tpot_ms for r in ok_res if r.tpot_ms > 0.0]
    e2es = [r.e2e_ms for r in ok_res]
    itls = [x for r in ok_res for x in r.itl_ms]

    total_prompt = sum(r.prompt_tokens for r in ok_res)
    total_cached = sum(r.cached_tokens for r in ok_res)
    total_out = sum(r.completion_tokens for r in ok_res)
    cache_hit_pct = (100.0 * total_cached / total_prompt) if total_prompt > 0 else 0.0

    prom = await scrape_prometheus_metrics(scheme, host, port, api_key)
    rss_mib, hwm_mib = sample_pid_rss_mib(server_pid)

    return {
        "mode": mode,
        "concurrency": concurrency,
        "requests": num_requests,
        "ok": len(ok_res),
        "errors": len(err_res),
        "http_429": n_429,
        "wall_s": round(wall_s, 3),
        "req_s": round(len(ok_res) / wall_s, 3),
        "out_tok_s": round(total_out / wall_s, 2),
        "total_tok_s": round((total_prompt + total_out) / wall_s, 2),
        "ttft_p50_ms": round(percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(percentile(ttfts, 95), 2),
        "ttft_p99_ms": round(percentile(ttfts, 99), 2),
        "tpot_p50_ms": round(percentile(tpots, 50), 2),
        "tpot_p99_ms": round(percentile(tpots, 99), 2),
        "itl_p50_ms": round(percentile(itls, 50), 2),
        "itl_p95_ms": round(percentile(itls, 95), 2),
        "itl_p99_ms": round(percentile(itls, 99), 2),
        "e2e_p50_ms": round(percentile(e2es, 50), 2),
        "e2e_p99_ms": round(percentile(e2es, 99), 2),
        "prompt_tokens": total_prompt,
        "cached_tokens": total_cached,
        "cache_hit_pct": round(cache_hit_pct, 1),
        "completion_tokens": total_out,
        "rss_mib": round(rss_mib, 1),
        "hwm_mib": round(hwm_mib, 1),
        "server_metrics": prom,
        "sample_errors": [r.error for r in err_res[:3]],
    }


def format_markdown_table(cells: list[dict[str, Any]]) -> str:
    lines = [
        "| Mode | C | Ok/Req | Wall (s) | Req/s | Out tok/s | TTFT P50/P99 (ms) | ITL P50/P99 (ms) | TPOT P50 (ms) | E2E P50/P99 (ms) | Cache Hit % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in cells:
        lines.append(
            f"| {c['mode']} | {c['concurrency']} | {c['ok']}/{c['requests']} | {c['wall_s']:.2f} "
            f"| {c['req_s']:.2f} | **{c['out_tok_s']:.1f}** "
            f"| {c['ttft_p50_ms']:.1f} / {c['ttft_p99_ms']:.1f} "
            f"| {c['itl_p50_ms']:.1f} / {c['itl_p99_ms']:.1f} "
            f"| {c['tpot_p50_ms']:.1f} "
            f"| {c['e2e_p50_ms']:.1f} / {c['e2e_p99_ms']:.1f} "
            f"| {c['cache_hit_pct']:.1f}% |"
        )
    return "\n".join(lines)


async def run_self_test() -> int:
    """Spin up a tiny local mock OpenAI SSE server and verify all benchmark logic."""
    seen_prefixes: set[str] = set()

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            req_line = await reader.readline()
            parts = req_line.decode("latin-1").split()
            path = parts[1] if len(parts) >= 2 else "/"
            clen = 0
            while True:
                hl = await reader.readline()
                if not hl or hl in (b"\r\n", b"\n"):
                    break
                if hl.lower().startswith(b"content-length:"):
                    clen = int(hl.split(b":", 1)[1].strip())
            raw_body = await reader.readexactly(clen) if clen else b""
            if path == "/metrics":
                body = b"dubu:prefix_cache_hit_ratio{model=\"mock\"} 0.75\ndubu:kv_cache_usage_ratio{model=\"mock\"} 0.12\n"
                writer.write(
                    f"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
                return
            payload = json.loads(raw_body.decode("utf-8"))
            msgs = payload.get("messages", [])
            sys_txt = msgs[0]["content"] if msgs and msgs[0].get("role") == "system" else ""
            cached = 0
            if sys_txt:
                if sys_txt in seen_prefixes:
                    cached = len(sys_txt.split())
                else:
                    seen_prefixes.add(sys_txt)
            prompt_toks = sum(len(m.get("content", "").split()) for m in msgs) or 64
            max_toks = int(payload.get("max_tokens", 8))
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            )
            await writer.drain()
            for t in range(max_toks):
                await asyncio.sleep(0.002)
                chunk = {
                    "id": "mock-1",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": f"tok{t} "}, "finish_reason": None}],
                }
                writer.write(f"data: {json.dumps(chunk)}\n\n".encode())
                await writer.drain()
            usage = {
                "id": "mock-1",
                "object": "chat.completion.chunk",
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": max_toks,
                    "total_tokens": prompt_toks + max_toks,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }
            writer.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
            await writer.drain()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server:
        shared_doc = make_word_block(80, seed=42)
        c_cold = await run_sweep_cell(
            scheme="http", host="127.0.0.1", port=port,
            endpoint="/v1/chat/completions", model="mock", api_key=None,
            concurrency=4, num_requests=8, prompt_words=100, max_tokens=6,
            temperature=0.0, mode="cold", shared_prefix_ratio=0.8,
            shared_doc=shared_doc, timeout_s=10.0, server_pid=os.getpid(),
            req_idx_offset=0,
        )
        c_shared = await run_sweep_cell(
            scheme="http", host="127.0.0.1", port=port,
            endpoint="/v1/chat/completions", model="mock", api_key=None,
            concurrency=4, num_requests=8, prompt_words=100, max_tokens=6,
            temperature=0.0, mode="shared-prefix", shared_prefix_ratio=0.8,
            shared_doc=shared_doc, timeout_s=10.0, server_pid=os.getpid(),
            req_idx_offset=100,
        )
    assert c_cold["ok"] == 8 and c_cold["errors"] == 0, c_cold
    assert c_shared["ok"] == 8 and c_shared["cache_hit_pct"] > 50.0, c_shared
    assert c_shared["ttft_p50_ms"] > 0.0 and c_shared["itl_p50_ms"] > 0.0, c_shared
    assert c_shared["server_metrics"].get("dubu:prefix_cache_hit_ratio") == 0.75, c_shared
    print(format_markdown_table([c_cold, c_shared]))
    print("SELF_TEST_PASS")
    return 0


async def main_async(args: argparse.Namespace) -> int:
    if args.self_test:
        return await run_self_test()

    parsed = urllib.parse.urlparse(args.base_url)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)

    concurrencies = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    modes = ["cold", "shared-prefix"] if args.mode == "both" else [args.mode]
    shared_prefix_words = max(32, int(round(args.prompt_words * args.shared_prefix_ratio)))
    shared_doc = (
        "Shared enterprise reference document for prefix-cache evaluation:\n"
        + make_word_block(shared_prefix_words, seed=77777)
    )

    # Warmup
    if args.warmup > 0:
        for w in range(args.warmup):
            payload = build_prompt_payload(
                endpoint=args.endpoint,
                model=args.model,
                prompt_words=min(args.prompt_words, 128),
                max_tokens=min(args.max_tokens, 16),
                temperature=args.temperature,
                mode="cold",
                shared_prefix_ratio=args.shared_prefix_ratio,
                req_idx=w,
                shared_doc=shared_doc,
            )
            await send_streaming_request(
                scheme=scheme, host=host, port=port, endpoint=args.endpoint,
                api_key=args.api_key, payload=payload, timeout_s=args.timeout,
            )

    cells: list[dict[str, Any]] = []
    req_cursor = 1000
    for mode in modes:
        # For shared-prefix mode, send 1 primer request so the prefix radix cache is warm
        # before timing the steady-state sweep.
        if mode == "shared-prefix":
            primer = build_prompt_payload(
                endpoint=args.endpoint,
                model=args.model,
                prompt_words=args.prompt_words,
                max_tokens=4,
                temperature=args.temperature,
                mode="shared-prefix",
                shared_prefix_ratio=args.shared_prefix_ratio,
                req_idx=req_cursor,
                shared_doc=shared_doc,
                prompt_cache_key=args.prompt_cache_key,
            )
            req_cursor += 1
            await send_streaming_request(
                scheme=scheme, host=host, port=port, endpoint=args.endpoint,
                api_key=args.api_key, payload=primer, timeout_s=args.timeout,
            )

        for conc in concurrencies:
            n_req = args.requests if args.requests > 0 else max(conc, args.min_requests)
            cell = await run_sweep_cell(
                scheme=scheme,
                host=host,
                port=port,
                endpoint=args.endpoint,
                model=args.model,
                api_key=args.api_key,
                concurrency=conc,
                num_requests=n_req,
                prompt_words=args.prompt_words,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                mode=mode,
                shared_prefix_ratio=args.shared_prefix_ratio,
                shared_doc=shared_doc,
                timeout_s=args.timeout,
                server_pid=args.server_pid,
                req_idx_offset=req_cursor,
                prompt_cache_key=args.prompt_cache_key,
            )
            req_cursor += n_req + 1
            cells.append(cell)
            print(
                f"[{mode:13s} C={conc:2d}] ok={cell['ok']}/{cell['requests']} "
                f"req/s={cell['req_s']:.2f} out_tok/s={cell['out_tok_s']:.1f} "
                f"ttft_p50/p99={cell['ttft_p50_ms']:.1f}/{cell['ttft_p99_ms']:.1f}ms "
                f"itl_p50/p99={cell['itl_p50_ms']:.1f}/{cell['itl_p99_ms']:.1f}ms "
                f"cache_hit={cell['cache_hit_pct']:.1f}%",
                file=sys.stderr,
            )

    print("\n" + format_markdown_table(cells))

    if args.json_out:
        report = {
            "base_url": args.base_url,
            "endpoint": args.endpoint,
            "model": args.model,
            "prompt_words": args.prompt_words,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "shared_prefix_ratio": args.shared_prefix_ratio,
            "cells": cells,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OpenAI-compatible serving load benchmark")
    p.add_argument("--base-url", default="http://127.0.0.1:13828", help="Server base URL")
    p.add_argument("--endpoint", default="/v1/chat/completions", choices=["/v1/chat/completions", "/v1/completions", "/v1/responses"])
    p.add_argument("--model", default="default", help="Model ID to send in requests")
    p.add_argument("--api-key", default=None, help="Optional Bearer API key")
    p.add_argument("--concurrency", default="1,4,8,16,32,64", help="Comma-separated concurrency levels")
    p.add_argument("--requests", type=int, default=0, help="Fixed requests per concurrency level (0 = max(C, --min-requests))")
    p.add_argument("--min-requests", type=int, default=8, help="Minimum requests per concurrency level when --requests=0")
    p.add_argument("--prompt-words", type=int, default=380, help="Approximate prompt words (~512 tokens at ~1.35 tok/word)")
    p.add_argument("--max-tokens", type=int, default=64, help="Max output tokens per request")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p.add_argument("--mode", default="both", choices=["cold", "shared-prefix", "both"])
    p.add_argument("--shared-prefix-ratio", type=float, default=0.80, help="Shared prefix fraction in shared-prefix mode")
    p.add_argument("--prompt-cache-key", default=None, help="Optional OpenAI prompt_cache_key sent in shared-prefix mode")
    p.add_argument("--warmup", type=int, default=2, help="Warmup requests before timing")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-request timeout in seconds")
    p.add_argument("--server-pid", type=int, default=None, help="Optional local server PID for /proc RSS/VmHWM sampling")
    p.add_argument("--json-out", default=None, help="Optional JSON report path")
    p.add_argument("--self-test", action="store_true", help="Run built-in mock SSE self-test and exit")
    return p.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
