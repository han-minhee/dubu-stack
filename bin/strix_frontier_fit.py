#!/usr/bin/env python3
"""Exercise a model's single-node context and slot geometry on loopback."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
from random import Random
import signal
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from unsown_llm.common import require, save_json
from unsown_llm.quantsearch.evaluate import artifact_identity, require_full_offload
from strix_frontier import CACHE, RUNTIME, host_monitor
from strix_frontier_blocks import cool
from strix_thermal import DEFAULT_WATTS, EMERGENCY_MILLIDEGREES, govern_process, package_limits


def request(url, route, body=None, timeout=240):
    content = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    with urlopen(Request(url + route, data=content, headers=headers), timeout=timeout) as response:
        return json.load(response)


def run(model, context, slots, port, output, reserve_bytes, decode=1, *, lazy=False, verify_resident=False,
        watts=DEFAULT_WATTS, ryzenadj=None, package_temperature=None):
    output.mkdir(parents=True, exist_ok=True)
    require(context >= 128 and slots >= 1 and 1024 <= port <= 65535 and 1 <= decode <= 64,
            "invalid fit geometry")
    require(ryzenadj is not None or package_temperature is None, "package temperature requires the firmware tool")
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
    limits = (package_limits(ryzenadj, watts=watts, tctl=package_temperature)
              if ryzenadj is not None else nullcontext())
    with limits as package, host_monitor(output / "host.json") as telemetry:
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            thermal = None
            try:
                with govern_process(process, output / "thermal.jsonl", watts=watts) as thermal:
                    deadline = time.monotonic() + 900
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
                                timeout=3600 if context >= 32768 else 900), prompts))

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
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if thermal is not None:
                    save_json(output / "governor.json", thermal)
                    require(not thermal["emergency"], "slot workload reached the 90°C emergency limit")
    require_full_offload(log.read_text(encoding="utf-8", errors="replace"))
    before, after = telemetry["before"], telemetry["after"]
    require(all(key in before and key in after and after[key] == before[key] for key in ("pswpin", "pswpout")),
            "paging occurred during the slot workload")
    if context >= 32768:
        require("oom_kill" in before and before["oom_kill"] == after.get("oom_kill"),
                "missing or increased OOM count during the slot workload")
        temperatures = [value for name, value in telemetry["peak"].items() if name.endswith("_millicelsius")]
        require(temperatures and max(temperatures) < EMERGENCY_MILLIDEGREES,
                "slot workload reached the 90°C emergency limit")
    available = telemetry["minimum"].get("mem_available_bytes", 0)
    require(available >= reserve_bytes, "runtime and embedding reserve was not maintained")
    result = {"schema": 1, "context": context, "slots": slots, "decode": decode,
              "minimum_available_bytes": available, "reserve_bytes": reserve_bytes}
    if artifact is not None:
        result["artifact"] = artifact
    if steady_storage_read_bytes is not None:
        result["steady_storage_read_bytes"] = steady_storage_read_bytes
    if package is not None:
        result["package_limits"] = package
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
    parser.add_argument("--power-target-watts", type=int, default=DEFAULT_WATTS)
    parser.add_argument("--ryzenadj", type=Path, help="use the node's RyzenAdj executable to cap package power")
    parser.add_argument("--package-temperature", type=int, help="optional firmware Tctl cap in degrees Celsius")
    args = parser.parse_args()
    if args.ryzenadj is not None:
        def interrupted(signum, _frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, interrupted)
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, interrupted)
    run(args.model, args.context, args.slots, args.port, args.output, args.reserve_bytes, args.decode,
        lazy=args.lazy, verify_resident=args.verify_resident, watts=args.power_target_watts,
        ryzenadj=args.ryzenadj, package_temperature=args.package_temperature)


if __name__ == "__main__":
    main()
