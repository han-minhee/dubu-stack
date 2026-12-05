#!/usr/bin/env python3
"""Stop a task-owned worker after a stream produces content and record its failure."""
import argparse
import http.client
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemma-4-31b")
    parser.add_argument("base_url")
    parser.add_argument("key_file", type=Path)
    parser.add_argument("stop_command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.stop_command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("provide an explicit command that stops only the task-owned worker")
    key = args.key_file.read_text().strip()
    request = Request(args.base_url.rstrip("/") + "/v1/chat/completions", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
    }, data=json.dumps({
        "model": args.model, "stream": True, "max_tokens": 512, "temperature": 0,
        "messages": [{"role": "user", "content":
                      "Print all integers from 1 to 512, separated by spaces. Do not summarize."}],
    }).encode())

    stopped_at = None
    normal_completion = False
    failure = None
    try:
        with urlopen(request, timeout=45) as stream:
            for line in stream:
                if stopped_at is not None and time.monotonic() - stopped_at >= 45:
                    break
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    normal_completion = True
                    break
                event = json.loads(payload)
                if event.get("error") is not None:
                    failure = "SSE error"
                    break
                if stopped_at is None and any(
                    choice.get("delta", {}).get("content") for choice in event.get("choices", [])
                ):
                    subprocess.run(command, check=True, timeout=15, stdout=subprocess.DEVNULL)
                    stopped_at = time.monotonic()
    except (ConnectionError, http.client.HTTPException, TimeoutError) as exc:
        failure = type(exc).__name__

    elapsed = time.monotonic() - stopped_at if stopped_at is not None else None
    print(json.dumps({
        "killed_after_content": stopped_at is not None, "normal_completion": normal_completion,
        "failure": failure or (None if normal_completion else "early EOF"),
        "seconds_after_worker_kill": elapsed,
    }))
    return 0 if elapsed is not None and 0 < elapsed < 45 and not normal_completion else 1


if __name__ == "__main__":
    sys.exit(main())
