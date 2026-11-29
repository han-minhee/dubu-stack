#!/usr/bin/env python3
"""Compare paired llama-bench runs on a Linux gfx1151 host."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
from statistics import median
import subprocess
import time

if __package__:
    from .bench_matrix import persist, utc_now
else:
    from bench_matrix import persist, utc_now


VM_COUNTERS = ("pswpin", "pswpout", "oom_kill")
TUNING = {
    "GGML_CUDA_DISABLE_GRAPHS": {"1"},
    "GGML_HIP_HALO_Q4_K_KSPLIT": {"2", "4"},
    "GGML_HIP_HALO_MMVQ_ROW_WAVES": {"1", "2", "4"},
    "GGML_HIP_HALO_MMQ_DIRECT_MOE_IDS": {"1"},
    "GGML_HIP_HALO_DENSE_MMVQ_MAX": {"8", "9", "10", "11", "12"},
    "GGML_HIP_HALO_Q8_FA_TILE": {"1"},
    "LLAMA_KV_ROW_PAD": {"128"},
    "GGML_HIP_HALO_MMQ_FEW_MIN": {"off", "2", "4", "8", "16"},
    "GGML_HIP_HALO_GDN_MIN_TOKENS": {"256", "512", "1024", "2048"},
    "ROCBLAS_USE_HIPBLASLT": {"0", "1"},
}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weights(model, hashes):
    split = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", model.name)
    paths = [model]
    if split:
        prefix, first, count = split.groups()
        if int(first) != 1:
            raise ValueError("use the first GGUF shard as --model")
        paths = [model.with_name(f"{prefix}-{i:05d}-of-{count}.gguf") for i in range(1, int(count) + 1)]
    if not paths or len(paths) != len(hashes):
        raise ValueError("provide one --weight-sha256 per GGUF file in shard order")
    files = []
    for path, expected in zip(paths, hashes, strict=True):
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("weight hashes must be lowercase SHA-256")
        actual = file_hash(path)
        if actual != expected:
            raise ValueError(f"weight checksum mismatch for {path.name}")
        size = path.stat().st_size
        if size <= 0:
            raise ValueError(f"empty GGUF shard {path.name}")
        files.append({"file": path.name, "bytes": size, "sha256": actual})
    return files


def tuning_env(settings):
    result = {}
    for setting in settings:
        key, _, value = setting.partition("=")
        if key in result or value not in TUNING.get(key, ()):
            raise ValueError(f"invalid or repeated tuning variable {key}")
        result[key] = value
    return result


def rocm_version():
    version_file = Path("/opt/rocm/.info/version")
    if version_file.is_file():
        return version_file.read_text().strip()
    if shutil.which("dpkg-query"):
        version = subprocess.run(
            ["dpkg-query", "-W", "-f=${Version}", "amdrocm10.1-gfx1151"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5, check=False,
        )
        if version.returncode == 0:
            return version.stdout.strip()
    return None


def vmstat():
    counters = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    return {key: int(counters[key]) for key in VM_COUNTERS}


def rss_kib(pid):
    try:
        with Path(f"/proc/{pid}/status").open() as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except FileNotFoundError:
        pass
    return 0


def gtt_used(paths):
    return sum(int(path.read_text()) for path in paths) if paths else None


def local_memory_budget(gtt_paths, meminfo=Path("/proc/meminfo")):
    if len(gtt_paths) != 1:
        return None
    (used_path,) = gtt_paths
    try:
        total = int(used_path.with_name("mem_info_gtt_total").read_text())
        used = int(used_path.read_text())
        available_kib = next(
            int(line.split()[1]) for line in meminfo.read_text().splitlines() if line.startswith("MemAvailable:")
        )
    except (OSError, ValueError, StopIteration, IndexError):
        return None
    if total <= 0 or used < 0 or available_kib < 0:
        return None

    reserve = (total + 9) // 10
    return {"gtt_total_bytes": total, "gtt_used_bytes": used, "host_available_bytes": available_kib * 1024,
            "reserve_bytes": reserve, "admissible_bytes": max(0, min(total - used, available_kib * 1024) - reserve)}


def run_once(command, env, log, timeout, gtt_paths):
    before = vmstat()
    initial_gtt = gtt_peak = gtt_used(gtt_paths)
    peak_rss = 0
    start = time.monotonic()
    with log.with_suffix(".jsonl").open("wb") as stdout, log.with_suffix(".log").open("wb") as stderr:
        with subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr) as process:
            try:
                while process.poll() is None:
                    peak_rss = max(peak_rss, rss_kib(process.pid))
                    if gtt_peak is not None:
                        gtt_peak = max(gtt_peak, gtt_used(gtt_paths))
                    if time.monotonic() - start > timeout:
                        raise TimeoutError(f"llama-bench exceeded {timeout} seconds")
                    time.sleep(0.1)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    after = vmstat()
    vm_delta = {key: after[key] - before[key] for key in VM_COUNTERS}
    result = {"log": log.name, "returncode": process.returncode, "peak_rss_kib": peak_rss,
              "gtt_initial_bytes": initial_gtt, "gtt_peak_sampled_bytes": gtt_peak, "vmstat_delta": vm_delta}
    return result


def read_cells(log, expected):
    rows = [json.loads(line) for line in log.with_suffix(".jsonl").read_text().splitlines() if line]
    placement = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log.with_suffix(".log").read_text(errors="replace"))
    if not placement or any(a != b or int(a) == 0 for a, b in placement):
        raise ValueError(f"{log.name} lacks full layer placement")
    cells = {}
    for row in rows:
        cell = (int(row["n_depth"]), int(row["n_prompt"]), int(row["n_gen"]))
        throughput = float(row["avg_ts"])
        if cell in cells or not math.isfinite(throughput) or throughput <= 0:
            raise ValueError(f"{log.name} contains an invalid or repeated cell {cell}")
        cells[cell] = throughput
    if cells.keys() != expected:
        raise ValueError(f"{log.name} did not measure the requested cells")
    builds = {(row["build_commit"], row["build_number"], row["gpu_info"]) for row in rows}
    if len(builds) != 1:
        raise ValueError(f"{log.name} contains inconsistent build or GPU identities")
    commit, version, gpu = builds.pop()
    return cells, {"commit": commit, "build_number": version, "gpu": gpu}


def compare(pairs):
    rng = random.Random(1151)
    result = []
    for depth, prompt, tokens in sorted(pairs[0][0]):
        cell = (depth, prompt, tokens)
        changes = [100 * (candidate[cell] / baseline[cell] - 1) for baseline, candidate in pairs]
        bootstrap = sorted(median(rng.choices(changes, k=len(changes))) for _ in range(10_000))
        result.append({"depth": depth, "prompt": prompt, "generated": tokens,
                       "baseline_median_tps": median(baseline[cell] for baseline, _ in pairs),
                       "candidate_median_tps": median(candidate[cell] for _, candidate in pairs),
                       "median_change_pct": median(changes), "paired_95pct_ci": [bootstrap[250], bootstrap[9749]]})
    return result


def run(args):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("physical benchmark requires Linux x86_64")
    if args.admitted_depth < max(args.depths):
        raise ValueError("requested depth exceeds the supplied admission limit")
    if bool(args.rpc) != bool(args.tensor_split) or bool(args.rpc) != (args.transport != "local"):
        raise ValueError("pooled runs require --rpc, --tensor-split, and a pooled --transport")
    if args.rpc and args.estimated_local_mib is not None:
        raise ValueError("--estimated-local-mib is for single-GPU runs")
    if args.rpc and len(args.tensor_split.split("/")) != len(args.rpc.split(",")) + 1:
        raise ValueError("supply one tensor-split weight per head and worker")
    if bool(args.candidate_model) != bool(args.candidate_weight_sha256):
        raise ValueError("provide --candidate-model and --candidate-weight-sha256 together")

    base_env = {key: value for key, value in os.environ.items()
                if key not in TUNING and not key.startswith("HSA_OVERRIDE_GFX_VERSION")}
    base_env["HALO_RPC_TRANSPORT"] = args.transport
    binaries = [args.baseline.resolve(strict=True), args.candidate.resolve(strict=True)]
    environments = [base_env | tuning_env(args.baseline_env), base_env | tuning_env(args.candidate_env)]
    ubatches = [args.ubatch, args.candidate_ubatch or args.ubatch]
    model = args.model.absolute()
    candidate_model = args.candidate_model.absolute() if args.candidate_model else model
    args.output.mkdir()
    out = args.output / "receipt.json"
    receipt = {"schema": 1, "status": "running", "created_at": utc_now(), "arms": [], "runs": [],
               "model": args.model_id, "transport": args.transport, "kernel": platform.release(),
               "depths": args.depths, "prompt_tokens": args.prompts}
    persist(out, receipt, new=True)
    try:
        receipt["weights"] = weights(model, args.weight_sha256)
        if args.candidate_model:
            receipt["candidate_weights"] = weights(candidate_model, args.candidate_weight_sha256)
            baseline_bytes = sum(file["bytes"] for file in receipt["weights"])
            candidate_bytes = sum(file["bytes"] for file in receipt["candidate_weights"])
            receipt["weight_bytes_change_pct"] = 100 * (candidate_bytes / baseline_bytes - 1)
        receipt["rocm_version"] = rocm_version()
        depths = ",".join(map(str, args.depths))
        prompts = ",".join(map(str, args.prompts))
        devices = "ROCm0"
        topology = []
        if args.rpc:
            devices += "".join(f"/RPC{i}" for i, _ in enumerate(args.rpc.split(",")))
            topology = ["--rpc", args.rpc, "-sm", "layer", "-ts", args.tensor_split]
        tokens = 0 if args.embeddings else args.tokens
        shared = ["-ngl", "999", "-lm", "none", "-fa", "on", "-dev", devices,
                  "-ctk", args.cache, "-ctv", args.cache, "-lzm", args.lazy, "-b", str(args.batch),
                  "-p", prompts, "-n", str(tokens), "-d", depths, "-r", "1", "--no-warmup", "-o", "jsonl", "-v"]
        if args.embeddings:
            shared += ["-embd", "1"]
        commands = []
        for label, binary, env, ubatch, artifact in zip(("baseline", "candidate"), binaries, environments,
                                                        ubatches, (model, candidate_model), strict=True):
            search_path = env.get("LD_LIBRARY_PATH")
            env["LD_LIBRARY_PATH"] = str(binary.parent) + (os.pathsep + search_path if search_path else "")
            linkage = subprocess.run(["ldd", "-r", str(binary)], env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, errors="replace", timeout=30, check=False)
            (args.output / f"{label}-linkage.log").write_text(linkage.stdout)
            hip = re.search(r"libggml-hip\.so(?:\.[\d.]+)?\s+=>\s+([^\s]+)", linkage.stdout)
            if linkage.returncode or re.search(r"undefined symbol|not found", linkage.stdout) or not hip:
                raise ValueError(f"{label} did not link to a working ROCm library")
            probe = subprocess.run([str(binary), "--list-devices"], env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace", timeout=30, check=False)
            (args.output / f"{label}-devices.log").write_text(probe.stdout)
            if probe.returncode or "ROCm0" not in probe.stdout or "gfx1151" not in probe.stdout:
                raise ValueError(f"{label} did not enumerate a gfx1151 ROCm0 device")
            hip_memory = re.search(r"^\s*ROCm0: .*\((\d+) MiB, (\d+) MiB free\)$", probe.stdout, re.MULTILINE)
            command = [str(binary), "-m", str(artifact), *shared, "-ub", str(ubatch), *topology]
            commands.append(command)
            receipt["arms"].append({"name": label, "sha256": file_hash(binary), "command": command,
                                    "hip_sha256": file_hash(Path(hip[1])),
                                    "hip_total_mib": int(hip_memory[1]) if hip_memory else None,
                                    "hip_free_mib": int(hip_memory[2]) if hip_memory else None,
                                    "tuning": {key: env[key] for key in TUNING if key in env}})

        gtt_paths = {path.resolve() for path in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used")}
        budget = None if args.rpc else local_memory_budget(gtt_paths)
        receipt["local_memory_budget"] = budget
        if args.estimated_local_mib is not None:
            estimate = args.estimated_local_mib * 1024 * 1024
            receipt["estimated_local_bytes"] = estimate
            if budget is None:
                raise ValueError("memory admission needs one readable local GPU GTT counter and MemAvailable")
            if estimate > budget["admissible_bytes"]:
                raise ValueError("estimated local footprint exceeds GTT or host memory after the 10% reserve")
        expected = {(depth, prompt, 0) for depth in args.depths for prompt in args.prompts}
        if tokens:
            expected.update((depth, 0, tokens) for depth in args.depths)
        pairs = []
        for trial in range(8):
            values = [{}, {}]
            order = (0, 1) if trial % 2 == 0 else (1, 0)
            for arm in order:
                log = args.output / f"{trial:02d}-{receipt['arms'][arm]['name']}"
                sample = run_once(commands[arm], environments[arm], log, args.timeout, gtt_paths)
                sample.update(arm=arm, trial=trial, warmup=trial == 0)
                receipt["runs"].append(sample)
                if sample["returncode"] or any(sample["vmstat_delta"].values()):
                    raise ValueError(f"{log.name} failed or changed swap/OOM counters")
                values[arm], identity = read_cells(log, expected)
                record = receipt["arms"][arm]
                if record.setdefault("build", identity) != identity:
                    raise ValueError(f"{log.name} changed build or GPU identity during the run")
                persist(out, receipt)
            if trial:
                pairs.append(values)
        result = compare(pairs)
        receipt["cells"] = result
        receipt["screen_passed"] = (
            any(cell["median_change_pct"] >= 5 and cell["paired_95pct_ci"][0] > 0 for cell in result)
            and all(cell["median_change_pct"] >= -3 for cell in result)
        )
        receipt["status"] = "completed"
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, KeyboardInterrupt) as error:
        receipt["status"] = "failed"
        receipt["error"] = str(error)
        raise
    finally:
        persist(out, receipt)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive value")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "model", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--weight-sha256", action="append", required=True)
    parser.add_argument("--candidate-model", type=Path, help="first GGUF shard of a different quantization")
    parser.add_argument("--candidate-weight-sha256", action="append", help="candidate artifact digests in shard order")
    parser.add_argument("--admitted-depth", type=int, required=True, help="largest prefix depth cleared for this topology")
    parser.add_argument("--estimated-local-mib", type=positive,
                        help="peak local model, KV and scratch estimate across both arms, including measured tokens")
    parser.add_argument("--depths", type=int, nargs="+", default=[0])
    parser.add_argument("--prompts", type=positive, nargs="+", default=[512, 2048])
    parser.add_argument("--tokens", type=positive, default=128)
    parser.add_argument("--embeddings", action="store_true", help="measure prompt-only embedding throughput")
    parser.add_argument("--batch", type=positive, default=2048)
    parser.add_argument("--ubatch", type=positive, default=256)
    parser.add_argument("--candidate-ubatch", type=positive)
    parser.add_argument("--timeout", type=positive, default=1800)
    parser.add_argument("--cache", default="q8_0", choices=("q4_0", "q8_0", "f16", "bf16"))
    parser.add_argument("--lazy", default="auto", choices=("auto", "on", "off"))
    parser.add_argument("--transport", default="local", choices=("local", "tcp", "usb4"))
    parser.add_argument("--rpc")
    parser.add_argument("--tensor-split")
    parser.add_argument("--baseline-env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--candidate-env", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    if (min(args.depths) < 0 or len(set(args.depths)) != len(args.depths)
            or len(set(args.prompts)) != len(args.prompts)
            or max(args.ubatch, args.candidate_ubatch or 0) > args.batch):
        parser.error("depths and prompts must be unique, depths must be nonnegative, and ubatch must not exceed batch")
    try:
        run(args)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"bench-gfx1151: {error}\n")


if __name__ == "__main__":
    main()
