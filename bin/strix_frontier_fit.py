#!/usr/bin/env python3
"""Exercise a model's single-node context and slot geometry on loopback."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from random import Random
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from halo_llm.common import require, save_json
from halo_llm.quantsearch.evaluate import require_full_offload
from strix_frontier import CACHE, RUNTIME, host_monitor


def request(url, route, body=None, timeout=240):
    content = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    with urlopen(Request(url + route, data=content, headers=headers), timeout=timeout) as response:
        return json.load(response)


def run(model, context, slots, port, output, reserve_bytes):
    output.mkdir(parents=True, exist_ok=True)
    require(context >= 128 and slots >= 1 and 1024 <= port <= 65535, "invalid fit geometry")
    command = ["llama-server.bin", "-m", str(model), *RUNTIME, "-ctk", CACHE, "-ctv", CACHE,
               "-c", str(context * slots), "-np", str(slots), "--host", "127.0.0.1", "--port", str(port),
               "--no-webui", "--no-context-shift", "--no-kv-unified", "--fit", "off", "--load-mode", "none",
               "--spec-type", "none", "--verbosity", "5"]
    save_json(output / "command.json", command)
    base = f"http://127.0.0.1:{port}"
    log = output / "server.log"
    with host_monitor(output / "host.json") as telemetry:
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 180
                while True:
                    require(time.monotonic() < deadline and process.poll() is None, "model failed to become ready")
                    try:
                        if request(base, "/health", timeout=3).get("status") == "ok":
                            break
                    except (URLError, TimeoutError):
                        pass
                    time.sleep(0.5)
                rng = Random(20261130)
                prompts = [[rng.randrange(2000, 7000) for _ in range(context - 64)] for _ in range(slots)]
                with ThreadPoolExecutor(max_workers=slots) as pool:
                    rows = list(pool.map(lambda prompt: request(
                        base, "/completion", {"prompt": prompt, "n_predict": 1,
                                              "temperature": 0, "ignore_eos": True, "cache_prompt": False}), prompts))
                samples = [{key: row[key] for key in ("tokens_evaluated", "tokens_predicted", "timings")}
                           for row in rows]
                require(all(row["tokens_evaluated"] >= context - 64 and row["tokens_predicted"] == 1
                            for row in samples), "model failed the concurrent slot workload")
                save_json(output / "slots.json", samples)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    require_full_offload(log.read_text(encoding="utf-8", errors="replace"))
    before, after = telemetry["before"], telemetry["after"]
    require(all(key in before and key in after and after[key] == before[key] for key in ("pswpin", "pswpout")),
            "paging occurred during the slot workload")
    available = telemetry["minimum"].get("mem_available_bytes", 0)
    require(available >= reserve_bytes, "runtime and embedding reserve was not maintained")
    save_json(output / "fit.json", {"schema": 1, "context": context, "slots": slots,
                                   "minimum_available_bytes": available, "reserve_bytes": reserve_bytes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--port", type=int, default=41843)
    parser.add_argument("--reserve-bytes", type=int, required=True)
    args = parser.parse_args()
    run(args.model, args.context, args.slots, args.port, args.output, args.reserve_bytes)


if __name__ == "__main__":
    main()
