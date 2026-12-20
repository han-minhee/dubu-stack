"""Replay fixed synthetic inputs against one already-loaded local server."""
import argparse
import json
import time
import urllib.request


def post(url, body):
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(request, timeout=300)


def completion(url, trial):
    # Match the first custom case in dubu-cli/src/bench_cmd.rs.
    step, start = (7, 1) if trial else (5, 3)
    body = dict(prompt=[i * step + start for i in range(512)], n_predict=32,
                temperature=0, cache_prompt=False, seed=1)
    with post(url + "/completion", body) as response:
        timings = json.load(response)["timings"]
    counts = tuple(timings[k] for k in ("cache_n", "prompt_n", "predicted_n"))
    if counts != (0, 512, 32):
        raise ValueError(f"unexpected cache, prompt and output counts {counts}")
    return timings


def chat(url, trial):
    message = f"{trial} Write a numbered list of sixty distinct trees, starting with oak."
    body = dict(model="matched", messages=[dict(role="user", content=message)],
                temperature=0, max_tokens=32, stream=True, stream_options=dict(include_usage=True))
    first = usage = None
    start = time.perf_counter()
    with post(url + "/v1/chat/completions", body) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if first is None and any(delta.get(k) for k in ("content", "reasoning_content", "reasoning")):
                    first = time.perf_counter()
    if first is None or not usage or usage.get("completion_tokens") != 32:
        raise ValueError(f"missing text or unexpected chat usage {usage}")
    return dict(first_text_s=first - start, total_s=time.perf_counter() - start, usage=usage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["completion", "chat"])
    parser.add_argument("--port", type=int, default=18912)
    args = parser.parse_args()
    run = completion if args.mode == "completion" else chat
    for index in range(4):
        result = run(f"http://127.0.0.1:{args.port}", index)
        print(json.dumps(dict(trial=index, warmup=index == 0, mode=args.mode, result=result)), flush=True)
