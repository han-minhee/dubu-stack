"""Sweep Linux CPU placement, then compare both Q8_0 paths at the fastest setting."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import statistics
import subprocess

PROMPT = "List the first twenty prime numbers in order."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=[8])
    parser.add_argument("--numa", action="store_true", help="also test each socket and interleaving")
    args = parser.parse_args()
    if not args.model.is_file() or min(args.workers) < 1:
        parser.error("supply a local GGUF and positive worker counts")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    binary = Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "release/dubu"
    policies = {"default": []}
    if args.numa:
        for node in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
            index = node.name[4:]
            policies[node.name] = ["numactl", "--cpunodebind=" + index, "--membind=" + index]
        policies["interleave"] = ["numactl", "--interleave=all"]

    reference = None

    def run(policy, workers, native, trial):
        nonlocal reference
        prefix = f"{policy}-{workers}-{native}-{trial}"
        env = dict(os.environ, RAYON_NUM_THREADS=str(workers), DUBU_CPU_Q8=str(native),
                   HOME=str(root), XDG_CACHE_HOME=str(root / "cache"))
        command = policies[policy] + [
            binary, "--backend", "cpu", "run", "-m", args.model.resolve(),
            "-p", PROMPT, "-n", "32", "-t", "0", "--ctx", "512",
        ]
        result = subprocess.run(command, env=env, capture_output=True, timeout=300)
        (root / (prefix + ".out")).write_bytes(result.stdout)
        (root / (prefix + ".log")).write_bytes(result.stderr)
        result.check_returncode()
        log = result.stderr.decode(errors="replace")
        prompt = re.search(r"prompt: (\d+) tok .*?prefill: ([\d.]+) tok/s \(TTFT ([\d.]+) ms", log)
        decode = re.search(r"decode: (\d+) tok, ([\d.]+) tok/s", log)
        if not prompt or not decode or not result.stdout or decode[1] != "32":
            raise RuntimeError(f"invalid timing or incomplete generation in {prefix}")
        signature = (prompt[1], hashlib.sha256(result.stdout).hexdigest())
        if reference is None:
            reference = signature
            print(f"prompt tokens {prompt[1]}, output SHA256 {signature[1]}", flush=True)
        if signature != reference:
            raise RuntimeError(f"output or prompt count changed in {prefix}")
        return float(decode[2]), float(prompt[2]), float(prompt[3])

    def report(label, samples):
        decode, prefill, ttft = map(statistics.median, zip(*samples))
        print(f"{label} median decode {decode:.2f} tok/s, prefill {prefill:.2f} tok/s, "
              f"TTFT {ttft:.1f} ms", flush=True)
        return decode

    scores = {}
    for policy, pin in policies.items():
        for workers in args.workers:
            label = f"{policy} {workers}"
            command = pin + ["cargo", "test", "--locked", "--release", "-p", "dubu",
                             "--lib", "--no-default-features", "--features", "cpu",
                             "cpu_q8_bandwidth", "--", "--ignored", "--nocapture"]
            test = subprocess.run(command, env=dict(os.environ, RAYON_NUM_THREADS=str(workers)),
                                  stdout=subprocess.PIPE, text=True, check=True)
            line = next(line for line in test.stdout.splitlines() if "median streaming" in line)
            print(policy, line, flush=True)
            samples = [run(policy, workers, 1, i) for i in range(4)]
            scores[policy, workers] = report(label, samples[1:])

    policy, workers = max(scores, key=scores.get)
    print(f"paired comparison at {policy} {workers}", flush=True)
    samples = [[], []]
    for trial in range(4):
        for native in (trial % 2, 1 - trial % 2):
            sample = run(policy, workers, native, f"paired-{trial}")
            if trial:
                samples[native].append(sample)
    baseline = report("fallback", samples[0])
    optimized = report("native", samples[1])
    print(f"decode speedup {optimized / baseline:.2f}x")


if __name__ == "__main__":
    main()
