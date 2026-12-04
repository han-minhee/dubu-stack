#!/usr/bin/env python3
"""Capture and summarize ROCprof dispatches on the leased gfx1151."""

import argparse
from collections import Counter
from pathlib import Path
import re

from unsown_llm.common import identity, read_json, require, save_json
from unsown_llm.quantsearch.evaluate import artifact_identity
from strix_calibration import Collector, native_lease
from strix_frontier import check_space


def summarize(path):
    counts, elapsed = Counter(), Counter()
    for trace in read_json(path)["rocprofiler-sdk-tool"]:
        names = {row["kernel_id"]: row["demangled_kernel_name"] for row in trace["kernel_symbols"]}
        for row in trace["buffer_records"]["kernel_dispatch"]:
            name = names[row["dispatch_info"]["kernel_id"]]
            counts[name] += 1
            elapsed[name] += row["end_timestamp"] - row["start_timestamp"]
    require(counts, f"{path}: empty kernel trace")
    tiles = Counter()
    for name, count in counts.items():
        match = re.search(r"mul_mat_q<\(ggml_type\)\d+, (\d+)", name)
        if match:
            tiles[match[1]] += count
    return {"dispatches": counts.total(), "tiled_quantized_matmul_widths": dict(tiles),
            "kernels": [{"name": name, "dispatches": count, "elapsed_ns": elapsed[name]}
                        for name, count in counts.most_common()]}


def profile(config, model, pack, output):
    output.mkdir(parents=True, exist_ok=True)
    recorder = Collector(config, output)
    tools = {"bench": identity(pack / "unsown/bin/llama-bench.bin"),
             "hip": identity((pack / "unsown/lib/libggml-hip.so").resolve())}
    manifest = {"model": artifact_identity(model), "tools": tools, "image": config["profile_image"]}
    lock = output / "input.json"
    require(not lock.exists() or read_json(lock) == manifest, "profiling inputs changed")
    save_json(lock, manifest)
    with native_lease(Path(config["lease"])):
        for label, prompt, decode, depth in (("decode", 0, 16, 0), ("pp16", 16, 0, 0),
                                             ("pp512", 512, 0, 0), ("pp8192", 8192, 0, 0)):
            directory = output / label
            proof = directory / "summary.json"
            if proof.exists():
                continue
            directory.mkdir(exist_ok=True)
            check_space(directory, 512 * 1024**2)
            require(not (directory / "raw").exists(), f"{label}: preserve the prior failed trace before retrying")
            args = ["--kernel-trace", "--output-format", "json", "-d", "/output/raw", "--",
                    "/pack/unsown/bin/llama-bench.bin", "-m", "/model.gguf", "-dev", "ROCm0", "-ngl", "999",
                    "-fa", "on", "-b", "2048", "-ub", "256", "-ctk", "q8_0", "-ctv", "q8_0",
                    "-p", str(prompt), "-n", str(decode), "-d", str(depth), "-r", "1", "--no-warmup", "-o", "jsonl", "-v"]
            limits = ["-v", f"{pack}:/pack:ro", "-v", f"{model}:/model.gguf:ro", "-w", "/output",
                      "-e", "HOME=/output", "-e", "LD_LIBRARY_PATH=/pack/unsown/lib:/opt/rocm/lib"]
            result = recorder.run(directory / "thermal", args, gpu=True, container_options=limits,
                                  entrypoint=config.get("rocprof_entrypoint", "/opt/rocm/bin/rocprofv3"), image=config["profile_image"])
            require(result["returncode"] == 0 and not result["thermal_abort"], f"{label}: ROCprof did not complete")
            traces = sorted((directory / "raw").rglob("*_results.json"))
            require(len(traces) == 1, f"{label}: expected one kernel trace")
            save_json(proof, {"raw": identity(traces[0]), **summarize(traces[0])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profile(read_json(args.config), args.model.resolve(), args.pack.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
