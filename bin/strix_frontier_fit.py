#!/usr/bin/env python3
"""Exercise a model's single-node context and slot geometry on loopback."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from random import Random
import socket
import subprocess
from threading import Event, Thread
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from halo_llm.common import require, save_json
from halo_llm.quantsearch.evaluate import artifact_identity, require_full_offload
from strix_frontier import CACHE, RUNTIME, host_counters, host_monitor
from strix_frontier_blocks import cool


def request(url, route, body=None, timeout=240):
    content = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    with urlopen(Request(url + route, data=content, headers=headers), timeout=timeout) as response:
        return json.load(response)


def run(model, context, slots, port, output, reserve_bytes, decode=1, *, lazy=False, verify_resident=False):
    output.mkdir(parents=True, exist_ok=True)
    require(context >= 128 and slots >= 1 and 1024 <= port <= 65535 and 1 <= decode <= 64,
            "invalid fit geometry")
    artifact = artifact_identity(Path(model)) if context >= 32768 else None
    if context >= 32768:
        cool()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    command = ["llama-server.bin", "-m", str(model), *RUNTIME, "-ctk", CACHE, "-ctv", CACHE,
               "-c", str(context * slots), "-np", str(slots), "--host", "127.0.0.1", "--port", str(port),
               "--no-webui", "--no-context-shift", "--no-kv-unified", "--fit", "off", "--load-mode", "none",
               "--spec-type", "none", "--verbosity", "5"]
    if lazy:
        command.extend(("--lazy-mode", "on"))
    save_json(output / "command.json", command)
    base = f"http://127.0.0.1:{port}"
    log = output / "server.log"
    steady_storage_read_bytes = None
    with host_monitor(output / "host.json") as telemetry:
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            finished = Event()
            aborted = Event()

            def guard():
                while not finished.wait(0.25):
                    observed = [value for name, value in host_counters().items()
                                if name.endswith("_millicelsius")]
                    if len(observed) < 2 or max(observed) >= 90000:
                        aborted.set()
                        if process.poll() is None:
                            process.terminate()
                        return

            monitor = None
            if context >= 32768:
                monitor = Thread(target=guard, daemon=True)
                monitor.start()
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
                prompt_tokens = context - (128 if context >= 32768 else 64)
                def exercise_slots():
                    prompts = [[rng.randrange(2000, 7000) for _ in range(prompt_tokens)] for _ in range(slots)]
                    with ThreadPoolExecutor(max_workers=slots) as pool:
                        return list(pool.map(lambda prompt: request(
                            base, "/completion", {"prompt": prompt, "n_predict": decode,
                                                  "temperature": 0, "ignore_eos": True, "cache_prompt": False},
                            timeout=1200 if context >= 32768 else 240), prompts))

                if verify_resident:
                    exercise_slots()
                    io = Path(f"/proc/{process.pid}/io")
                    before = int(dict(line.split(": ") for line in io.read_text().splitlines())["read_bytes"])
                rows = exercise_slots()
                if verify_resident:
                    after = int(dict(line.split(": ") for line in io.read_text().splitlines())["read_bytes"])
                    steady_storage_read_bytes = after - before
                samples = [{key: row[key] for key in ("tokens_evaluated", "tokens_predicted", "timings")}
                           for row in rows]
                save_json(output / "slots.json", samples)
                require(all(row["tokens_evaluated"] >= prompt_tokens and row["tokens_predicted"] == decode
                            for row in samples), "model failed the concurrent slot workload")
            finally:
                finished.set()
                if monitor is not None:
                    monitor.join()
                if aborted.is_set():
                    save_json(output / "thermal-abort.json", {"threshold_millicelsius": 90000})
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            require(not aborted.is_set(), "thermal guard tripped during the slot workload")
    require_full_offload(log.read_text(encoding="utf-8", errors="replace"))
    before, after = telemetry["before"], telemetry["after"]
    require(all(key in before and key in after and after[key] == before[key] for key in ("pswpin", "pswpout")),
            "paging occurred during the slot workload")
    if context >= 32768:
        require("oom_kill" in before and before["oom_kill"] == after.get("oom_kill"),
                "missing or increased OOM count during the slot workload")
        temperatures = [value for name, value in telemetry["peak"].items() if name.endswith("_millicelsius")]
        require(temperatures and max(temperatures) < 90000, "thermal limit reached during the slot workload")
    available = telemetry["minimum"].get("mem_available_bytes", 0)
    require(available >= reserve_bytes, "runtime and embedding reserve was not maintained")
    result = {"schema": 1, "context": context, "slots": slots, "decode": decode,
              "minimum_available_bytes": available, "reserve_bytes": reserve_bytes}
    if artifact is not None:
        result["artifact"] = artifact
    if steady_storage_read_bytes is not None:
        result["steady_storage_read_bytes"] = steady_storage_read_bytes
    save_json(output / "fit.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--decode", type=int, default=1)
    parser.add_argument("--port", type=int, default=41843)
    parser.add_argument("--reserve-bytes", type=int, required=True)
    parser.add_argument("--lazy", action="store_true", help="enable the model's lazy lookup table")
    parser.add_argument("--verify-resident", action="store_true", help="measure storage reads after a full warmup")
    args = parser.parse_args()
    run(args.model, args.context, args.slots, args.port, args.output, args.reserve_bytes, args.decode,
        lazy=args.lazy, verify_resident=args.verify_resident)


if __name__ == "__main__":
    main()
