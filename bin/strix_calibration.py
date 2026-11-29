#!/usr/bin/env python3
"""Collect and verify restartable dense imatrix segments under a native GPU lease."""

import argparse
from array import array
from contextlib import contextmanager, nullcontext
import json
from math import isclose, isfinite
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from uuid import uuid4

from catalog.gguf import GGUF
from halo_llm.common import identity, read_json, require, save_json
from strix_frontier import check_space, host_monitor
from strix_frontier_blocks import cool
from strix_thermal import Governor


def matrix(path, ctx, chunks, stats=False):
    with path.open("rb") as stream:
        gguf = GGUF(stream, path.stat().st_size, include_shapes=True)
        require(gguf.fields.get("general.type") == "imatrix" and
                gguf.fields.get("imatrix.chunk_size") == ctx and
                gguf.fields.get("imatrix.chunk_count") == chunks,
                f"{path}: matrix metadata does not match its chunk range")
        weights = {}
        for name, (shape, kind) in gguf.tensor_shapes.items():
            weight, field = name.rsplit(".", 1)
            if field not in ("counts", "in_sum", "in_sum2"):
                continue
            require(kind == 0 and len(shape) <= 2, f"{path}: invalid dense matrix field {name}")
            if field == "counts" or stats:
                stream.seek(gguf.data_start + gguf.tensor_offsets[name])
                data = array("f")
                data.fromfile(stream, gguf.tensor_sizes[name] // 4)
                if sys.byteorder != "little":
                    data.byteswap()
                if field == "counts":
                    require(list(data) == [ctx * chunks], f"{path}: incomplete or non-dense counts for {weight}")
                else:
                    require(all(isfinite(value) for value in data), f"{path}: nonfinite values for {name}")
                weights.setdefault(weight, {})[field] = data
        require(weights and all(field in gguf.tensor_shapes for name in weights
                                for field in (name + ".in_sum", name + ".in_sum2")),
                f"{path}: incomplete activation coverage")
        return weights


def verify_merge(whole, merged, ctx, chunks):
    left = matrix(whole, ctx, chunks, stats=True)
    right = matrix(merged, ctx, chunks, stats=True)
    require(left.keys() == right.keys(), "pilot merge changed tensor coverage")
    for name, fields in left.items():
        for field in ("in_sum", "in_sum2"):
            a, b = fields[field], right[name][field]
            require(len(a) == len(b), f"pilot merge changed shape for {name}.{field}")
            if field == "in_sum":
                # Signed sums can cancel, so scale the absolute tolerance by the
                # largest possible magnitude of their sum for these observations.
                abs_tol = lambda i: 2e-5 * (chunks * ctx * left[name]["in_sum2"][i]) ** 0.5
            else:
                abs_tol = lambda i: 1e-9
            require(all(isclose(x, y, rel_tol=2e-5, abs_tol=abs_tol(i))
                        for i, (x, y) in enumerate(zip(a, b))), f"pilot merge differs for {name}.{field}")


@contextmanager
def native_lease(path):
    import fcntl

    with path.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def temperatures():
    sensors = {}
    for directory in Path("/sys/class/hwmon").glob("hwmon*"):
        name = (directory / "name").read_text().strip()
        if name in ("amdgpu", "k10temp", "zenpower"):
            sensors[name] = int((directory / "temp1_input").read_text())
    require("amdgpu" in sensors and {"k10temp", "zenpower"} & sensors.keys(), "missing thermal sensors")
    return sensors


class Collector:
    def __init__(self, config, output):
        self.config = config
        self.output = output
        self.podman = config["podman"]

    def device_idle(self):
        samples = list(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"))
        require(samples and all(int(path.read_text()) == 0 for path in samples), "GPU still busy under lease")
        fuser = subprocess.run(["fuser", *self.config["devices"]], capture_output=True, text=True)
        require(fuser.returncode == 1 and not fuser.stdout.strip() and not fuser.stderr.strip(),
                f"GPU device has an active owner or could not be inspected: {fuser.stdout} {fuser.stderr}")

    def clean(self, name, process, log):
        with log.open("a", encoding="utf-8") as stream:
            while True:
                try:
                    state = subprocess.run([*self.podman, "container", "exists", name], timeout=15,
                                           stdout=stream, stderr=stream)
                    if state.returncode == 0:
                        subprocess.run([*self.podman, "rm", "--force", "--time", "10", name],
                                       timeout=30, stdout=stream, stderr=stream)
                    elif state.returncode == 1:
                        if process.poll() is None:
                            process.kill()
                            process.wait(timeout=10)
                        # Recheck after the launcher is reaped so it cannot race
                        # the first existence check by creating a late container.
                        state = subprocess.run([*self.podman, "container", "exists", name],
                                               timeout=15, stdout=stream, stderr=stream)
                        if state.returncode == 1:
                            self.device_idle()
                            return
                except (OSError, subprocess.TimeoutExpired, ValueError) as error:
                    print(error, file=stream, flush=True)
                print(f"Waiting to verify cleanup of {name} under the lease", file=stream, flush=True)
                time.sleep(3)

    def run(self, prefix, args, *, gpu, corpora=None, container_options=(),
            entrypoint="/opt/halo/bin/llama-imatrix.bin", image=None):
        output = prefix.parent
        output.mkdir(parents=True, exist_ok=True)
        check_space(output, 128 * 1024**2)
        name = f"halo-strix-cal-{uuid4().hex[:12]}"
        config = self.config
        pod_args = ["run", "--rm", "--name", name, "--read-only", "--pull", "never", "--network", "none",
                    "--userns", "keep-id", "--user", f"{os.getuid()}:{os.getgid()}",
                    "--group-add", "keep-groups", "--security-opt", "label=disable",
                    "-e", "LD_LIBRARY_PATH=/opt/halo/lib:/opt/rocm/lib", "-v", f"{output}:/output"]
        if entrypoint == "/opt/halo/bin/llama-imatrix.bin":
            pod_args += ["-v", f'{config["reference"]}:/bf/reference.gguf:ro']
        if gpu:
            for device in config["devices"]:
                pod_args += ["--device", device]
            if corpora is not None:
                pod_args += ["-v", f"{corpora}:/data:ro"]
            cool()
            self.device_idle()
        command = [*self.podman, *pod_args, *container_options, "--entrypoint", entrypoint,
                   image or config["image"], *args]
        save_json(prefix.with_suffix(".command.json"), {"argv": command, "container": name})
        thermal_abort = False
        started = time.monotonic()
        thermal = nullcontext()
        if gpu and "power_target_watts" in config:
            render, = [Path(device).name for device in config["devices"] if Path(device).name.startswith("renderD")]
            thermal = Governor(Path("/sys/class/drm") / render / "device", watts=config["power_target_watts"])
        with (host_monitor(prefix.with_suffix(".host.json")), prefix.with_suffix(".log").open("wb") as log,
              thermal as governor):
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while process.poll() is None:
                    sample = governor.sample() if governor else None
                    if sample:
                        with prefix.with_suffix(".thermal.jsonl").open("a", encoding="utf-8") as out:
                            print(json.dumps({"timestamp": time.time(), **sample}), file=out)
                    if gpu and (sample["emergency"] if sample else max(temperatures().values()) >= 90000):
                        thermal_abort = True
                        break
                    time.sleep(0.25)
            finally:
                self.clean(name, process, prefix.with_suffix(".cleanup.log"))
        result = {"returncode": process.returncode, "thermal_abort": thermal_abort,
                  "wall_s": time.monotonic() - started}
        save_json(prefix.with_suffix(".run.json"), result)
        print(prefix.name, result, flush=True)
        return result

    def segment(self, stem, corpus, ctx, start, chunks):
        corpus = Path(corpus)
        path = self.output / f"{stem}.gguf"
        receipt = self.output / f"{stem}.accepted.json"
        if receipt.exists():
            data = read_json(receipt)
            require(data["matrix"] == identity(path) and (data["start"], data["chunks"]) == (start, chunks),
                    f"{stem}: accepted segment changed")
            return path
        attempt = self.output / f"{stem}-{uuid4().hex[:8]}"
        artifact = attempt.with_suffix(".gguf")
        args = ["-m", "/bf/reference.gguf", "-f", f"/data/{corpus.name}", "-o", f"/output/{artifact.name}",
                "-c", str(ctx), "-b", "512", "-ub", "256", "--chunk", str(start), "--chunks", str(chunks),
                "--parse-special", "--no-ppl", "-lm", "none", "--output-format", "gguf",
                "-ngl", "999", "-dev", "ROCm0", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--fit", "off"]
        result = self.run(attempt, args, gpu=True, corpora=corpus.parent)
        if result["thermal_abort"]:
            return None
        require(result["returncode"] == 0, f"{stem}: native calibration failed")
        log = attempt.with_suffix(".log").read_text()
        require(f"computing over {chunks} chunks, n_ctx={ctx}, batch_size=512, n_seq=1" in log and
                (start == 0 or f"removing initial {start} chunks ({start * ctx} tokens)" in log),
                f"{stem}: native chunk receipt differs from the requested range")
        weights = matrix(artifact, ctx, chunks)
        artifact.replace(path)
        save_json(receipt, {"start": start, "chunks": chunks, "matrix": identity(path), "tensors": sorted(weights)})
        return path

    def merge(self, stem, parts, ctx, chunks):
        output = self.output / f"{stem}.gguf"
        receipt = self.output / f"{stem}.merged.json"
        inputs = [{"file": path.name, **identity(path)} for path in parts]
        if receipt.exists():
            data = read_json(receipt)
            require(data["inputs"] == inputs and data["output"] == identity(output), f"{stem}: merged matrix changed")
            return output
        attempt = self.output / f"{stem}-merge-{uuid4().hex[:8]}"
        merged = attempt.with_suffix(".gguf")
        args = ["-m", "/bf/reference.gguf", "-c", str(ctx), "-b", "512",
                "--in-file", ",".join(f"/output/{part.name}" for part in parts)]
        result = self.run(attempt, [*args, "-o", f"/output/{merged.name}", "--output-format", "gguf"], gpu=False)
        require(result["returncode"] == 0, f"{stem}: native merge failed")
        expected = read_json(parts[0].with_suffix(".accepted.json"))["tensors"]
        require(all(read_json(path.with_suffix(".accepted.json"))["tensors"] == expected for path in parts) and
                sorted(matrix(merged, ctx, chunks)) == expected, f"{stem}: segment coverage differs")
        merged.replace(output)
        save_json(receipt, {"inputs": inputs, "output": identity(output), "chunks": chunks, "context": ctx})
        return output


def collect(config, output, legs, pilot_only):
    output.mkdir(parents=True, exist_ok=True)
    pilot = output / "pilot"
    pilot.mkdir(exist_ok=True)
    lock = output / "inputs.json"
    provenance = {"config": config, "corpora": {name: identity(Path(path)) for name, path in config["corpora"].items()}}
    require(not lock.exists() or read_json(lock) == provenance, "calibration inputs changed")
    save_json(lock, provenance)
    with native_lease(Path(config["lease"])):
        public = config["corpora"]["public"]
        runner = Collector(config, pilot)
        whole = runner.segment("whole", public, 512, 0, 4)
        a = runner.segment("first", public, 512, 0, 2)
        b = runner.segment("second", public, 512, 2, 2)
        require(all((whole, a, b)), "thermal guard interrupted the native merge pilot")
        merged = runner.merge("pilot", [a, b], 512, 4)
        if not (pilot / "proof.json").exists():
            verify_merge(whole, merged, 512, 4)
            save_json(pilot / "proof.json", {"whole": identity(whole), "merged": identity(merged)})
        if pilot_only:
            return
        for name, corpus, ctx in (("public-c512", "public", 512), ("public-c2048", "public", 2048),
                                  ("prose-c512", "prose", 512)):
            if name not in legs:
                continue
            runner = Collector(config, output / name)
            offset, target, segment = 0, config["tokens"] // ctx, config["segment_tokens"] // ctx
            parts = []
            while offset < target:
                chunks = min(segment, target - offset)
                part = runner.segment(f"offset-{offset:04d}-chunks-{chunks:03d}", config["corpora"][corpus],
                                      ctx, offset, chunks)
                if part is None:
                    require(segment > 1, f"{name}: thermal guard tripped on one chunk")
                    segment //= 2
                    continue
                parts.append(part)
                offset += chunks
            runner.merge(name, parts, ctx, target)


def interrupted(_signal, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--leg", action="append", choices=("public-c512", "public-c2048", "prose-c512"))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    config = read_json(args.config)
    require(config["tokens"] % 2048 == 0 and config["segment_tokens"] % 2048 == 0 and
            config["tokens"] >= config["segment_tokens"] >= 2048, "invalid common calibration token budget")
    collect(config, args.output, args.leg or ("public-c512", "public-c2048", "prose-c512"), args.pilot_only)


if __name__ == "__main__":
    main()
