#!/usr/bin/env python3
"""Matched, deterministic benchmark harness for DUBU image and video engines.

Supports:
  - ComfyUI HTTP/WS API (using workflows from catalog/media/workflows/)
  - stable-diffusion.cpp CLI (stdout stage timing parser)
  - PNG quality parity check (PSNR, mean abs error, luminance variance)

Examples:
  python benchmarks/external/probes/media-bench.py comfy \
    --url http://127.0.0.1:18188 \
    --workflow catalog/media/workflows/flux3_klein.json \
    --prompt "A quiet ceramic studio bathed in morning light, 35mm film" \
    --width 1024 --height 1024 --steps 15 --seed 42 --runs 3

  python benchmarks/external/probes/media-bench.py sd-cpp \
    --bin ./sd-cli \
    --diffusion-model flux-3-image-klein-Q8_0.gguf \
    --llm qwen3vl_4b_bf16.safetensors \
    --vae flux2-vae.safetensors \
    --prompt "A quiet ceramic studio bathed in morning light, 35mm film" \
    --width 1024 --height 1024 --steps 15 --seed 42 --runs 3

  python benchmarks/external/probes/media-bench.py parity --ref a.png --cand b.png
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib
import struct
from pathlib import Path
from typing import Any


DEFAULT_PROMPT = (
    "A ceramic tea bowl on a warm hinoki wooden table beside a sunlit paper screen, "
    "soft morning shadows, subtle steam, architectural photography"
)


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_bytes(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read()


def _patch_workflow(
    workflow: dict[str, Any],
    prompt_text: str,
    negative_text: str,
    width: int,
    height: int,
    steps: int,
    seed: int,
    length: int | None,
    cfg: float | None,
) -> dict[str, Any]:
    wf = copy.deepcopy(workflow["prompt"] if "prompt" in workflow else workflow)
    if "positive" in wf and "inputs" in wf["positive"] and "text" in wf["positive"]["inputs"]:
        wf["positive"]["inputs"]["text"] = prompt_text
    if "negative" in wf and "inputs" in wf["negative"] and "text" in wf["negative"]["inputs"]:
        wf["negative"]["inputs"]["text"] = negative_text
    for key in ("latent", "video_latent"):
        if key in wf and "inputs" in wf[key]:
            inp = wf[key]["inputs"]
            if "width" in inp:
                inp["width"] = width
            if "height" in inp:
                inp["height"] = height
            if length is not None and "length" in inp:
                inp["length"] = length
    if length is not None and "audio_latent" in wf and "inputs" in wf["audio_latent"]:
        if "frames_number" in wf["audio_latent"]["inputs"]:
            wf["audio_latent"]["inputs"]["frames_number"] = length
    if "sampler" in wf and "inputs" in wf["sampler"]:
        inp = wf["sampler"]["inputs"]
        if "seed" in inp:
            inp["seed"] = seed
        if "steps" in inp:
            inp["steps"] = steps
        if cfg is not None and "cfg" in inp:
            inp["cfg"] = cfg
    if "noise" in wf and "inputs" in wf["noise"] and "noise_seed" in wf["noise"]["inputs"]:
        wf["noise"]["inputs"]["noise_seed"] = seed
    if "guider" in wf and "inputs" in wf["guider"] and cfg is not None:
        if "video_cfg" in wf["guider"]["inputs"]:
            wf["guider"]["inputs"]["video_cfg"] = cfg
        if "audio_cfg" in wf["guider"]["inputs"]:
            wf["guider"]["inputs"]["audio_cfg"] = cfg
    return wf


def _extract_comfy_timings(entry: dict[str, Any]) -> dict[str, Any]:
    status = entry.get("status", {})
    messages = status.get("messages", [])
    ts: dict[str, float] = {}
    for msg in messages:
        if isinstance(msg, list) and len(msg) == 2 and isinstance(msg[1], dict):
            name = msg[0]
            t_ms = msg[1].get("timestamp")
            if isinstance(t_ms, (int, float)):
                ts[name] = float(t_ms) / 1000.0
    out: dict[str, Any] = {}
    if "execution_start" in ts and "execution_success" in ts:
        out["comfy_exec_s"] = round(ts["execution_success"] - ts["execution_start"], 4)
    return out


def _extract_first_media(entry: dict[str, Any]) -> dict[str, str] | None:
    outputs = entry.get("outputs", {})
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for key in ("images", "videos", "gifs", "audio"):
            arr = node_out.get(key)
            if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                return arr[0]
    return None


def _read_comfy_stats(base_url: str) -> dict[str, Any]:
    try:
        return _http_json(f"{base_url}/system_stats", timeout=5)
    except Exception as exc:
        return {"error": str(exc)}


def cmd_comfy(args: argparse.Namespace) -> int:
    base = args.url.rstrip("/")
    workflow_raw = json.loads(Path(args.workflow).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    sys_before = _read_comfy_stats(base)
    total_trials = args.warmup + args.runs
    trials: list[dict[str, Any]] = []

    for i in range(total_trials):
        is_warmup = i < args.warmup
        # Advance seed on measured trials unless --fixed-seed is set so ComfyUI
        # node caching does not skip the DiT sampler and VAE decode.
        seed = args.seed if (args.fixed_seed or is_warmup) else args.seed + (i - args.warmup + 1)
        wf = _patch_workflow(
            workflow_raw,
            prompt_text=args.prompt,
            negative_text=args.negative,
            width=args.width,
            height=args.height,
            steps=args.steps,
            seed=seed,
            length=args.length,
            cfg=args.cfg,
        )
        client_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        resp = _http_json(f"{base}/prompt", {"prompt": wf, "client_id": client_id}, timeout=60)
        prompt_id = resp["prompt_id"]

        entry: dict[str, Any] | None = None
        poll_s = 0.05
        deadline = t0 + args.timeout
        while time.perf_counter() < deadline:
            hist = _http_json(f"{base}/history/{prompt_id}", timeout=30)
            if prompt_id in hist and isinstance(hist[prompt_id], dict):
                entry = hist[prompt_id]
                break
            time.sleep(poll_s)
            elapsed = time.perf_counter() - t0
            poll_s = 0.1 if elapsed < 5.0 else (0.25 if elapsed < 30.0 else 0.5)

        if entry is None:
            raise TimeoutError(f"ComfyUI timed out waiting for {prompt_id}")

        status_str = entry.get("status", {}).get("status_str", "unknown")
        if status_str != "success":
            raise RuntimeError(f"ComfyUI failed status={status_str}: {json.dumps(entry.get('status'))}")

        t_done = time.perf_counter()
        media_info = _extract_first_media(entry)
        artifact_bytes = 0
        saved_path = None
        if media_info:
            q = urllib.parse.urlencode({
                "filename": media_info.get("filename", ""),
                "subfolder": media_info.get("subfolder", ""),
                "type": media_info.get("type", "output"),
            })
            data = _http_bytes(f"{base}/view?{q}", timeout=120)
            artifact_bytes = len(data)
            if out_dir:
                tag = f"warmup{i}" if is_warmup else f"run{i - args.warmup}"
                ext = Path(media_info.get("filename", "out.bin")).suffix or ".bin"
                saved_path = str(out_dir / f"{tag}{ext}")
                Path(saved_path).write_bytes(data)

        t_fetch = time.perf_counter()
        rec: dict[str, Any] = {
            "trial": i,
            "warmup": is_warmup,
            "prompt_id": prompt_id,
            "wall_s": round(t_done - t0, 4),
            "wall_with_fetch_s": round(t_fetch - t0, 4),
            "artifact_bytes": artifact_bytes,
            "saved_path": saved_path,
        }
        if args.steps > 0:
            rec["s_per_step_est"] = round((t_done - t0) / args.steps, 4)
        rec.update(_extract_comfy_timings(entry))
        trials.append(rec)
        print(json.dumps(rec), flush=True)

    sys_after = _read_comfy_stats(base)
    measured = [t for t in trials if not t["warmup"]]
    summary: dict[str, Any] = {
        "engine": "comfyui",
        "workflow": args.workflow,
        "width": args.width,
        "height": args.height,
        "length": args.length,
        "steps": args.steps,
        "seed": args.seed,
        "warmup_wall_s": [t["wall_s"] for t in trials if t["warmup"]],
        "measured_runs": len(measured),
        "median_wall_s": round(statistics.median(t["wall_s"] for t in measured), 4) if measured else None,
        "min_wall_s": round(min(t["wall_s"] for t in measured), 4) if measured else None,
        "max_wall_s": round(max(t["wall_s"] for t in measured), 4) if measured else None,
        "system_stats_before": sys_before,
        "system_stats_after": sys_after,
        "trials": trials,
    }
    exec_vals = [t["comfy_exec_s"] for t in measured if "comfy_exec_s" in t]
    if exec_vals:
        summary["median_comfy_exec_s"] = round(statistics.median(exec_vals), 4)
        if args.steps > 0:
            summary["median_s_per_step_est"] = round(summary["median_comfy_exec_s"] / args.steps, 4)
    print(json.dumps({"summary": summary}), flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


_SD_STAGE_PATTERNS = {
    "load_s": re.compile(r"load(?:ing)? .*?(?:completed|done|took)\s*(?:in)?\s*([\d.]+)\s*(s|ms)", re.I),
    "encode_s": re.compile(r"get_learned_condition completed,\s*taking\s*([\d.]+)\s*(s|ms)", re.I),
    "sample_s": re.compile(r"sampling completed,\s*taking\s*([\d.]+)\s*(s|ms)", re.I),
    "decode_s": re.compile(r"decode_first_stage completed,\s*taking\s*([\d.]+)\s*(s|ms)", re.I),
    "generate_s": re.compile(r"generate_image completed in\s*([\d.]+)\s*(s|ms)", re.I),
    "total_s": re.compile(r"total time:\s*([\d.]+)\s*(s|ms)", re.I),
}


def _to_sec(val: str, unit: str) -> float:
    x = float(val)
    return x / 1000.0 if unit.lower() == "ms" else x


def _parse_sd_cpp_log(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, pat in _SD_STAGE_PATTERNS.items():
        matches = pat.findall(text)
        if matches:
            out[key] = round(_to_sec(matches[-1][0], matches[-1][1]), 4)
    return out


def cmd_sd_cpp(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="dubu-sd-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    trials: list[dict[str, Any]] = []
    total_trials = args.warmup + args.runs
    for i in range(total_trials):
        is_warmup = i < args.warmup
        tag = f"warmup{i}" if is_warmup else f"run{i - args.warmup}"
        out_path = out_dir / f"{tag}.png"
        cmd = [
            args.bin,
            "-p", args.prompt,
            "-n", args.negative,
            "-W", str(args.width),
            "-H", str(args.height),
            "--steps", str(args.steps),
            "--seed", str(args.seed),
            "--cfg-scale", str(args.cfg),
            "-o", str(out_path),
        ]
        if args.diffusion_model:
            cmd.extend(["--diffusion-model", args.diffusion_model])
        if args.model:
            cmd.extend(["-m", args.model])
        if args.llm:
            cmd.extend(["--llm", args.llm])
        if args.vae:
            cmd.extend(["--vae", args.vae])
        if args.sampling_method:
            cmd.extend(["--sampling-method", args.sampling_method])
        if args.scheduler:
            cmd.extend(["--scheduler", args.scheduler])
        if args.extra_arg:
            cmd.extend(args.extra_arg)

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
        wall_s = round(time.perf_counter() - t0, 4)
        combined = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0:
            raise RuntimeError(f"sd-cpp exited {proc.returncode}:\n{combined[-2000:]}")
        rec: dict[str, Any] = {
            "trial": i,
            "warmup": is_warmup,
            "wall_s": wall_s,
            "artifact_bytes": out_path.stat().st_size if out_path.exists() else 0,
            "saved_path": str(out_path),
        }
        rec.update(_parse_sd_cpp_log(combined))
        if "sample_s" in rec and args.steps > 0:
            rec["s_per_step"] = round(rec["sample_s"] / args.steps, 4)
        trials.append(rec)
        print(json.dumps(rec), flush=True)

    measured = [t for t in trials if not t["warmup"]]
    summary: dict[str, Any] = {
        "engine": "stable-diffusion.cpp",
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "seed": args.seed,
        "measured_runs": len(measured),
        "median_wall_s": round(statistics.median(t["wall_s"] for t in measured), 4) if measured else None,
        "trials": trials,
    }
    for k in ("encode_s", "sample_s", "decode_s", "s_per_step"):
        vals = [t[k] for t in measured if k in t]
        if vals:
            summary[f"median_{k}"] = round(statistics.median(vals), 4)
    print(json.dumps({"summary": summary}), flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def _decode_png_rgb8(path: Path) -> tuple[int, int, bytes]:
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG file")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos:pos + 4])[0]
        ctype = raw[pos + 4:pos + 8]
        chunk = raw[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", chunk)
            if bit_depth != 8 or interlace != 0 or comp != 0 or filt != 0:
                raise ValueError(f"Unsupported PNG format in {path}: depth={bit_depth} color={color_type}")
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    bpp = {2: 3, 6: 4}.get(color_type)
    if bpp is None:
        raise ValueError(f"Unsupported PNG color_type={color_type} in {path}")
    data = zlib.decompress(bytes(idat))
    stride = width * bpp
    recon = bytearray(height * stride)
    src = 0
    for y in range(height):
        ftype = data[src]
        src += 1
        row_off = y * stride
        prev_off = (y - 1) * stride
        for x in range(stride):
            val = data[src + x]
            a = recon[row_off + x - bpp] if x >= bpp else 0
            b = recon[prev_off + x] if y > 0 else 0
            c = recon[prev_off + x - bpp] if (y > 0 and x >= bpp) else 0
            if ftype == 0:
                recon[row_off + x] = val
            elif ftype == 1:
                recon[row_off + x] = (val + a) & 0xFF
            elif ftype == 2:
                recon[row_off + x] = (val + b) & 0xFF
            elif ftype == 3:
                recon[row_off + x] = (val + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon[row_off + x] = (val + pr) & 0xFF
            else:
                raise ValueError(f"Unknown PNG filter {ftype}")
        src += stride
    if bpp == 3:
        return width, height, bytes(recon)
    rgb = bytearray(width * height * 3)
    for i in range(width * height):
        rgb[i * 3:i * 3 + 3] = recon[i * 4:i * 4 + 3]
    return width, height, bytes(rgb)


def cmd_parity(args: argparse.Namespace) -> int:
    w1, h1, a = _decode_png_rgb8(Path(args.ref))
    w2, h2, b = _decode_png_rgb8(Path(args.cand))
    if (w1, h1) != (w2, h2):
        raise ValueError(f"Dimension mismatch: {(w1, h1)} vs {(w2, h2)}")
    n = len(a)
    mse = 0.0
    mae = 0.0
    sum_b = 0.0
    sum_b2 = 0.0
    for i in range(n):
        d = a[i] - b[i]
        mse += d * d
        mae += abs(d)
        sum_b += b[i]
        sum_b2 += b[i] * b[i]
    mse /= n
    mae /= n
    mean_b = sum_b / n
    var_b = max(0.0, sum_b2 / n - mean_b * mean_b)
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)
    report = {
        "ref": args.ref,
        "cand": args.cand,
        "width": w1,
        "height": h1,
        "psnr_db": round(psnr, 3) if math.isfinite(psnr) else "inf",
        "mae_u8": round(mae, 4),
        "mse_u8": round(mse, 4),
        "cand_std_u8": round(math.sqrt(var_b), 4),
    }
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="DUBU matched media benchmark harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("comfy", help="Benchmark ComfyUI API workflow")
    pc.add_argument("--url", default="http://127.0.0.1:18188")
    pc.add_argument("--workflow", required=True)
    pc.add_argument("--prompt", default=DEFAULT_PROMPT)
    pc.add_argument("--negative", default="")
    pc.add_argument("--width", type=int, default=1024)
    pc.add_argument("--height", type=int, default=1024)
    pc.add_argument("--length", type=int, default=None)
    pc.add_argument("--steps", type=int, default=15)
    pc.add_argument("--cfg", type=float, default=None)
    pc.add_argument("--seed", type=int, default=42)
    pc.add_argument("--fixed-seed", action="store_true", help="Reuse identical seed on every trial (measures node cache hits)")
    pc.add_argument("--warmup", type=int, default=1)
    pc.add_argument("--runs", type=int, default=3)
    pc.add_argument("--timeout", type=int, default=900)
    pc.add_argument("--out-dir", default=None)
    pc.add_argument("--json-out", default=None)
    pc.set_defaults(func=cmd_comfy)

    ps = sub.add_parser("sd-cpp", help="Benchmark stable-diffusion.cpp CLI")
    ps.add_argument("--bin", required=True)
    ps.add_argument("--model", default=None)
    ps.add_argument("--diffusion-model", default=None)
    ps.add_argument("--llm", default=None)
    ps.add_argument("--vae", default=None)
    ps.add_argument("--prompt", default=DEFAULT_PROMPT)
    ps.add_argument("--negative", default="")
    ps.add_argument("--width", type=int, default=1024)
    ps.add_argument("--height", type=int, default=1024)
    ps.add_argument("--steps", type=int, default=15)
    ps.add_argument("--cfg", type=float, default=1.0)
    ps.add_argument("--seed", type=int, default=42)
    ps.add_argument("--sampling-method", default="euler")
    ps.add_argument("--scheduler", default="simple")
    ps.add_argument("--extra-arg", action="append", default=[])
    ps.add_argument("--warmup", type=int, default=1)
    ps.add_argument("--runs", type=int, default=3)
    ps.add_argument("--timeout", type=int, default=900)
    ps.add_argument("--out-dir", default=None)
    ps.add_argument("--json-out", default=None)
    ps.set_defaults(func=cmd_sd_cpp)

    pp = sub.add_parser("parity", help="Compare two PNG renders (PSNR/MAE/variance)")
    pp.add_argument("--ref", required=True)
    pp.add_argument("--cand", required=True)
    pp.set_defaults(func=cmd_parity)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
