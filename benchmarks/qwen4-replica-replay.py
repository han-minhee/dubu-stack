"""Exercise full-context chat and concurrent traffic through the replica ingress."""
import argparse
import concurrent.futures
import json
import math
import ssl
import time
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--ca", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--filler-tokens", type=int, default=1_048_240)
    parser.add_argument("--clients", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--short-requests", type=int, default=32)
    args = parser.parse_args()
    tls = ssl.create_default_context(cafile=str(args.ca))
    headers = {"Authorization": "Bearer " + args.token_file.read_text().strip(),
               "Content-Type": "application/json"}

    def chat(content, output):
        body = json.dumps({"model": "qwen4-35b-a3b", "temperature": 0,
                           "messages": [{"role": "user", "content": content}],
                           "max_tokens": output}).encode()
        request = urllib.request.Request(args.url.rstrip("/") + "/v1/chat/completions",
                                         data=body, headers=headers)
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=21600, context=tls) as response:
            result = json.load(response)
        end = time.monotonic()
        return result, start, end

    # Each leading-space word in the repeating sequence is a single stock Qwen token.
    words = " stone rain cloud lake"
    def fill(n):
        return words * (n // 4) + "".join(" " + w for w in words.split()[:n % 4])

    left = args.filler_tokens // 2
    prompt = ("Record A maps orchard to PEBBLE. " + fill(left) +
              " Record B maps PEBBLE to HARBOR. " + fill(args.filler_tokens - left) +
              " Record C maps HARBOR to WILLOW. Starting at orchard, return the three "
              "successive values in order, on one final line separated by commas.")
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.clients + 1) as pool:
        long_job = pool.submit(chat, prompt, 192)
        time.sleep(2)
        jobs = [pool.submit(chat, f"Request {i}. " + ("Useful background. " * (8 if i % 2 else 256)) +
                            "Describe the water cycle in detail.", 48) for i in range(args.short_requests)]
        short = [job.result() for job in jobs]
        long_result, long_start, long_end = long_job.result()
    elapsed = time.monotonic() - start
    contents = long_result["choices"][0]["message"]["content"]
    usage = long_result["usage"]
    folded = contents.strip().splitlines()[-1].upper()
    positions = [folded.find(value) for value in ("PEBBLE", "HARBOR", "WILLOW")]
    retrieved = all(p >= 0 for p in positions) and positions == sorted(positions)
    output_tokens = usage["completion_tokens"] + sum(r["usage"]["completion_tokens"] for r, _, _ in short)
    overlap = sum(long_start < s and e < long_end for _, s, e in short)
    def p95(values):
        return sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None
    print(json.dumps({"prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
                      "answer": contents, "retrieval_pass": retrieved, "elapsed_s": elapsed,
                      "short_completed_during_long": overlap, "short_requests": len(short),
                      "output_tokens_per_second": output_tokens / elapsed,
                      "requests_per_second": (len(short) + 1) / elapsed,
                      "short_ttft_p95_ms": p95([r["dubu_stats"]["ttft_ms"] for r, _, _ in short]),
                      "short_itl_p95_ms": p95([v for r, _, _ in short for v in r["dubu_stats"]["itl_ms"]]),
                      "long_ttft_ms": long_result["dubu_stats"]["ttft_ms"]}), flush=True)
    if not retrieved or usage["prompt_tokens"] < args.filler_tokens or (short and not overlap):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
