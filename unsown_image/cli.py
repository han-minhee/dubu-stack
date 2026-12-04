"""CLI entrypoint for unsown-image model verification, gateway serving, and probes."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from typing import Any
from urllib.request import Request, urlopen

from .admission import AdmissionPolicy
from .gateway import GatewayConfig, ImageGatewayEngine, create_http_server
from .idle_probe import probe_remote_host
from .models import (
    DEFAULT_LOCK_PATH,
    assemble_comfy_root,
    load_lock,
    stage_models,
    verify_model_root,
)
from .qualify import compute_image_parity, qualify_vcn_transcode
from .workflows import DEFAULT_WORKFLOWS_DIR, minimax_h3_sidecar


def _read_token(token_file: Path | None) -> str | None:
    if token_file is not None:
        if os.name != "nt" and (token_file.stat().st_mode & 0o077):
            raise SystemExit(f"Token file must be owner-only (0600): {token_file}")
        return token_file.read_text(encoding="utf-8").strip()
    env_tok = os.environ.get("UNSOWN_IMAGE_API_KEY", "").strip()
    return env_tok or None


def _cmd_models_verify(args: argparse.Namespace) -> int:
    lock = load_lock(args.lock)
    report = verify_model_root(args.root, lock, models=args.models)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def _cmd_models_stage(args: argparse.Namespace) -> int:
    lock = load_lock(args.lock)
    report = stage_models(
        args.cache,
        lock,
        models=args.models,
        rate_limit=args.rate_limit,
        reserve_gib=args.reserve_gib,
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_models_assemble(args: argparse.Namespace) -> int:
    lock = load_lock(args.lock)
    manifest = assemble_comfy_root(
        args.source,
        args.dest,
        lock,
        models=args.models,
        mode=args.mode,
        verify_hash=not args.skip_hash,
    )
    print(json.dumps(manifest, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    token = _read_token(args.token_file)
    env_disabled = [
        item.strip()
        for item in os.environ.get("UNSOWN_IMAGE_DISABLED_MODELS", "").split(",")
        if item.strip()
    ]
    disabled = tuple(dict.fromkeys([*env_disabled, *(args.disable_model or [])]))
    coord_env = os.environ.get("UNSOWN_IMAGE_LLM_COORD_FILE", "").strip()
    coord_file = args.llm_coord_file or (Path(coord_env) if coord_env else None)
    policy = AdmissionPolicy(
        reserve_gib=float(args.reserve_gib),
        max_junction_c=float(args.max_junction_c),
        llm_coord_file=coord_file,
    )
    cfg = GatewayConfig(
        comfy_url=args.comfy_url,
        state_dir=args.state_dir,
        model_root=args.model_root,
        lock_path=args.lock,
        workflows_dir=args.workflows_dir,
        bearer_token=token,
        allow_unauthenticated_loopback=args.allow_unauthenticated_loopback,
        poll_interval_s=args.poll_interval,
        render_timeout_s=args.timeout,
        disabled_models=disabled,
        admission_policy=policy,
        render_device=args.render_device,
        backend=args.backend,
    )
    engine = ImageGatewayEngine(cfg)
    server = create_http_server(
        args.host,
        args.port,
        engine,
        tls_cert=args.tls_cert,
        tls_key=args.tls_key,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.shutdown()
    return 0


def _cmd_render_flowy(args: argparse.Namespace) -> int:
    token = _read_token(args.token_file)
    kind_plural = args.kind + "s"
    prompt_file = args.work / f"{args.kind}_prompts.json"
    brief = json.loads(prompt_file.read_text(encoding="utf-8"))[args.item_id]

    out_dir = args.work / "raw-minimax-h3" / kind_plural
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{args.item_id}__{args.variant}.png"
    out_json = out_png.with_suffix(".json")
    if out_png.exists() or out_json.exists():
        raise SystemExit(f"Candidate variant already exists: {out_png}")

    width, height = map(int, (args.size or ("1536x1152" if args.kind == "cover" else "1152x1536")).split("x"))
    payload: dict[str, Any] = {
        "model": "minimax-h3-image",
        "kind": args.kind,
        "prompt": brief["prompt"],
        "size": f"{width}x{height}",
        "seed": args.seed,
        "n": 1,
        "response_format": "b64_json",
    }
    ref_meta: dict[str, str] | None = None
    if args.kind == "portrait":
        if not args.reference or brief.get("mode") != "edit" or "<Picture 1>" not in brief["prompt"]:
            raise SystemExit("Portraits require --reference, mode='edit', and '<Picture 1>' in prompt")
        ref_path = args.work / "references" / args.reference
        ref_bytes = ref_path.read_bytes()
        payload["reference_b64"] = base64.b64encode(ref_bytes).decode("ascii")
        payload["reference_filename"] = ref_path.name
        ref_meta = {
            "file": ref_path.name,
            "sha256": hashlib.sha256(ref_bytes).hexdigest(),
        }

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = Request(
        args.endpoint.rstrip("/") + "/images/generations",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    with urlopen(req, timeout=args.timeout) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    item = res["data"][0]
    raw_png = base64.b64decode(item["b64_json"], validate=True)
    if not raw_png.startswith(b"\x89PNG\r\n\x1a\n") or raw_png[16:24] != struct.pack(">II", width, height):
        raise SystemExit("Rendered image failed PNG header or dimension check")

    sidecar = minimax_h3_sidecar(
        item_id=args.item_id,
        kind=kind_plural,
        variant=args.variant,
        prompt=brief["prompt"],
        width=width,
        height=height,
        seed=args.seed,
        raw_png_bytes=raw_png,
        prompt_id=item.get("prompt_id", ""),
        reference=ref_meta,
        lock_path=args.lock,
    )
    out_png.write_bytes(raw_png)
    out_json.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    print(out_png)
    return 0


def _cmd_probe_idle(args: argparse.Namespace) -> int:
    reports = [
        probe_remote_host(host, min_mem_gib=args.min_mem_gib, min_disk_gib=args.min_disk_gib)
        for host in args.hosts
    ]
    print(json.dumps(reports, indent=2))
    return 0 if any(r["idle"] for r in reports) else 2


def _cmd_qualify_vcn(args: argparse.Namespace) -> int:
    receipt = qualify_vcn_transcode(
        args.render_device,
        args.work_dir,
        width=args.width,
        height=args.height,
        frames=args.frames,
        fps=args.fps,
    )
    print(json.dumps(receipt, indent=2))
    return 0 if (receipt["ok"] and (not args.require_vaapi or receipt["hardware_vaapi"])) else 1


def _cmd_qualify_parity(args: argparse.Namespace) -> int:
    receipt = compute_image_parity(
        args.reference.read_bytes(),
        args.candidate.read_bytes(),
        min_psnr_db=args.min_psnr_db,
    )
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="unsown-image", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_models = sub.add_parser("models", help="Verify, stage, or assemble pinned image weights")
    msub = p_models.add_subparsers(dest="models_cmd", required=True)

    p_ver = msub.add_parser("verify", help="Verify size and SHA-256 of pinned weights")
    p_ver.add_argument("--root", type=Path, required=True)
    p_ver.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    p_ver.add_argument("--models", nargs="*", default=None)

    p_stg = msub.add_parser("stage", help="Download and verify pinned weights into a cache")
    p_stg.add_argument("--cache", type=Path, required=True)
    p_stg.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    p_stg.add_argument("--models", nargs="*", default=None)
    p_stg.add_argument("--rate-limit", default="40M")
    p_stg.add_argument("--reserve-gib", type=int, default=80)

    p_asm = msub.add_parser("assemble", help="Assemble a unified ComfyUI models directory")
    p_asm.add_argument("--source", type=Path, action="append", required=True)
    p_asm.add_argument("--dest", type=Path, required=True)
    p_asm.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    p_asm.add_argument("--models", nargs="*", default=None)
    p_asm.add_argument("--mode", choices=["hardlink", "symlink", "copy"], default="hardlink")
    p_asm.add_argument("--skip-hash", action="store_true")

    p_srv = sub.add_parser("serve", help="Run the bounded authenticated gateway over ComfyUI")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8100)
    p_srv.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    p_srv.add_argument("--state-dir", type=Path, default=Path("./state"))
    p_srv.add_argument("--model-root", type=Path, default=None)
    p_srv.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    p_srv.add_argument("--workflows-dir", type=Path, default=DEFAULT_WORKFLOWS_DIR)
    p_srv.add_argument("--token-file", type=Path, default=None)
    p_srv.add_argument("--allow-unauthenticated-loopback", action="store_true")
    p_srv.add_argument("--tls-cert", type=Path, default=None)
    p_srv.add_argument("--tls-key", type=Path, default=None)
    p_srv.add_argument("--poll-interval", type=float, default=1.0)
    p_srv.add_argument("--timeout", type=float, default=900.0)
    p_srv.add_argument(
        "--reserve-gib",
        type=float,
        default=float(os.environ.get("UNSOWN_IMAGE_RESERVE_GIB", "16")),
    )
    p_srv.add_argument(
        "--max-junction-c",
        type=float,
        default=float(os.environ.get("UNSOWN_IMAGE_MAX_JUNCTION_C", "95")),
    )
    p_srv.add_argument("--llm-coord-file", type=Path, default=None)
    p_srv.add_argument("--disable-model", action="append", default=[])
    p_srv.add_argument(
        "--render-device",
        default=os.environ.get("UNSOWN_IMAGE_RENDER_DEVICE", "/dev/dri/renderD128"),
    )
    p_srv.add_argument(
        "--backend",
        choices=["comfyui", "diffusers"],
        default=os.environ.get("UNSOWN_IMAGE_BACKEND", "comfyui"),
    )

    p_rf = sub.add_parser("render-flowy", help="Render a Flowy MiniMax H3 cover or portrait candidate")
    p_rf.add_argument("work", type=Path)
    p_rf.add_argument("kind", choices=["cover", "portrait"])
    p_rf.add_argument("item_id")
    p_rf.add_argument("--endpoint", default="http://127.0.0.1:8100/v1")
    p_rf.add_argument("--token-file", type=Path, default=None)
    p_rf.add_argument("--variant", type=int, default=1)
    p_rf.add_argument("--seed", type=int, default=42)
    p_rf.add_argument("--size", default=None)
    p_rf.add_argument("--reference", default=None)
    p_rf.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    p_rf.add_argument("--timeout", type=int, default=1800)

    p_pr = sub.add_parser("probe-idle", help="Check whether GPU nodes are idle over SSH")
    p_pr.add_argument("hosts", nargs="+")
    p_pr.add_argument("--min-mem-gib", type=float, default=20.0)
    p_pr.add_argument("--min-disk-gib", type=float, default=80.0)

    p_qual = sub.add_parser("qualify", help="Run Experiment 3 VCN and image parity checks")
    qsub = p_qual.add_subparsers(dest="qualify_cmd", required=True)

    p_vcn = qsub.add_parser("vcn", help="Qualify hardware VA-API VCN MP4 transcoding")
    p_vcn.add_argument("--render-device", default="/dev/dri/renderD128")
    p_vcn.add_argument("--work-dir", type=Path, default=Path("/tmp/unsown-vcn-qualify"))
    p_vcn.add_argument("--width", type=int, default=1280)
    p_vcn.add_argument("--height", type=int, default=704)
    p_vcn.add_argument("--frames", type=int, default=24)
    p_vcn.add_argument("--fps", type=int, default=24)
    p_vcn.add_argument("--require-vaapi", action="store_true")

    p_par = qsub.add_parser("parity", help="Compute image PSNR/MAE parity between two PNGs")
    p_par.add_argument("reference", type=Path)
    p_par.add_argument("candidate", type=Path)
    p_par.add_argument("--min-psnr-db", type=float, default=30.0)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "models":
        if args.models_cmd == "verify":
            return _cmd_models_verify(args)
        if args.models_cmd == "stage":
            return _cmd_models_stage(args)
        return _cmd_models_assemble(args)
    if args.cmd == "serve":
        return _cmd_serve(args)
    if args.cmd == "render-flowy":
        return _cmd_render_flowy(args)
    if args.cmd == "probe-idle":
        return _cmd_probe_idle(args)
    if args.cmd == "qualify":
        if args.qualify_cmd == "vcn":
            return _cmd_qualify_vcn(args)
        return _cmd_qualify_parity(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
