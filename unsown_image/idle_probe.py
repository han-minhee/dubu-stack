"""Read-only idle probe for GPU compute nodes before staging or smoke runs."""

from __future__ import annotations

import json
import subprocess
from typing import Any

BUSY_PATTERNS = (
    "llama-server",
    "llama-bench",
    "llama-perplexity",
    "llama-quantize",
    "llama-imatrix",
    "ggml-rpc-server",
    "comfy",
    "seal-full",
    "stage.py",
    "unsown-qual",
    "vllm",
    "sglang",
    "flash-mtp",
)


def parse_meminfo_available_gib(meminfo_text: str) -> float | None:
    for line in meminfo_text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return round(int(parts[1]) / (1024 * 1024), 2)
    return None


def evaluate_node_snapshot(
    host: str,
    *,
    processes: list[str],
    containers: list[str],
    mem_available_gib: float | None,
    free_disk_gib: float | None,
    gpu_busy_percent: int | None = None,
    min_mem_gib: float = 20.0,
    min_disk_gib: float = 80.0,
) -> dict[str, Any]:
    reasons: list[str] = []
    matched_procs = [
        proc
        for proc in processes
        if any(pat in proc.lower() for pat in BUSY_PATTERNS)
    ]
    if matched_procs:
        reasons.append(f"active_processes:{len(matched_procs)}")
    active_containers = [c.strip() for c in containers if c.strip()]
    if active_containers:
        reasons.append(f"active_containers:{len(active_containers)}")
    if gpu_busy_percent is not None and gpu_busy_percent > 5:
        reasons.append(f"gpu_busy_percent:{gpu_busy_percent}")
    if mem_available_gib is not None and mem_available_gib < min_mem_gib:
        reasons.append(f"low_mem_available_gib:{mem_available_gib}")
    if free_disk_gib is not None and free_disk_gib < min_disk_gib:
        reasons.append(f"low_free_disk_gib:{free_disk_gib}")

    return {
        "host": host,
        "idle": len(reasons) == 0,
        "reasons": reasons,
        "matched_processes": matched_procs[:20],
        "active_containers": active_containers[:20],
        "mem_available_gib": mem_available_gib,
        "free_disk_gib": free_disk_gib,
        "gpu_busy_percent": gpu_busy_percent,
    }


def probe_remote_host(host: str, *, min_mem_gib: float = 20.0, min_disk_gib: float = 80.0) -> dict[str, Any]:
    remote_py = (
        "import json, os, shutil, subprocess\n"
        "from pathlib import Path\n"
        "ps = subprocess.run(['ps', '-eo', 'pid,pcpu,args'], capture_output=True, text=True).stdout.splitlines()[1:]\n"
        "docker = subprocess.run(['sudo', '-n', 'docker', 'ps', '--format', '{{.Names}} ({{.Image}})'], capture_output=True, text=True)\n"
        "containers = docker.stdout.splitlines() if docker.returncode == 0 else []\n"
        "meminfo = Path('/proc/meminfo').read_text()\n"
        "free_gib = round(shutil.disk_usage('/').free / (1024**3), 2)\n"
        "busy = None\n"
        "for p in Path('/sys/class/drm').glob('card*/device/gpu_busy_percent'):\n"
        "    try:\n"
        "        busy = int(p.read_text().strip())\n"
        "        break\n"
        "    except Exception:\n"
        "        pass\n"
        "print(json.dumps({'ps': ps, 'containers': containers, 'meminfo': meminfo, 'free_disk_gib': free_gib, 'gpu_busy_percent': busy}))\n"
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, "python3", "-"],
        input=remote_py,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode != 0:
        return {
            "host": host,
            "idle": False,
            "reasons": ["ssh_probe_failed"],
            "error": (proc.stderr or proc.stdout).strip(),
        }
    snap = json.loads(proc.stdout)
    mem_gib = parse_meminfo_available_gib(snap["meminfo"])
    return evaluate_node_snapshot(
        host,
        processes=snap["ps"],
        containers=snap["containers"],
        mem_available_gib=mem_gib,
        free_disk_gib=snap["free_disk_gib"],
        gpu_busy_percent=snap.get("gpu_busy_percent"),
        min_mem_gib=min_mem_gib,
        min_disk_gib=min_disk_gib,
    )
