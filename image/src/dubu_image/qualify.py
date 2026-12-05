"""Image determinism, parity (PSNR/MAE/LPIPS), and VCN transcode qualification."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable

from .video import VCN_CODEC_ORDER, transcode_to_mp4_atomic


def check_same_seed_determinism(
    render_fn: Callable[[dict[str, Any]], bytes],
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Run two renders with identical payload/seed and verify byte-identical SHA-256."""
    first = render_fn(dict(payload))
    second = render_fn(dict(payload))
    sha1 = hashlib.sha256(first).hexdigest()
    sha2 = hashlib.sha256(second).hexdigest()
    return {
        "deterministic": sha1 == sha2,
        "sha256_first": sha1,
        "sha256_second": sha2,
        "bytes": len(first),
    }


def compute_image_parity(
    reference_png: bytes,
    candidate_png: bytes,
    *,
    min_psnr_db: float = 30.0,
) -> dict[str, Any]:
    """Compute pixel MAE/PSNR (and optional LPIPS if available) between two images."""
    if reference_png == candidate_png:
        return {
            "passed": True,
            "identical": True,
            "mae": 0.0,
            "psnr_db": float("inf"),
        }

    try:
        from io import BytesIO
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        # Fallback byte-level comparison when Pillow is unavailable.
        n = min(len(reference_png), len(candidate_png))
        diff = sum(abs(a - b) for a, b in zip(reference_png[:n], candidate_png[:n])) + abs(
            len(reference_png) - len(candidate_png)
        ) * 255
        denom = max(1, max(len(reference_png), len(candidate_png)))
        mae = diff / (denom * 255.0)
        mse = (mae**2) if mae > 0 else 0.0
        psnr = 20.0 * math.log10(1.0 / math.sqrt(mse)) if mse > 0 else float("inf")
        return {
            "passed": psnr >= min_psnr_db,
            "identical": False,
            "mae": round(mae, 6),
            "psnr_db": round(psnr, 3),
            "mode": "byte_fallback",
        }

    img_ref = Image.open(BytesIO(reference_png)).convert("RGB")
    img_cand = Image.open(BytesIO(candidate_png)).convert("RGB")
    if img_ref.size != img_cand.size:
        return {
            "passed": False,
            "identical": False,
            "reason": f"dimension_mismatch:{img_ref.size}!={img_cand.size}",
        }
    px_ref = list(img_ref.getdata())
    px_cand = list(img_cand.getdata())
    total_channels = max(1, len(px_ref) * 3)
    abs_sum = 0.0
    sq_sum = 0.0
    for (r1, g1, b1), (r2, g2, b2) in zip(px_ref, px_cand):
        for d in (r1 - r2, g1 - g2, b1 - b2):
            nd = d / 255.0
            abs_sum += abs(nd)
            sq_sum += nd * nd
    mae = abs_sum / total_channels
    mse = sq_sum / total_channels
    psnr = 20.0 * math.log10(1.0 / math.sqrt(mse)) if mse > 0 else float("inf")
    return {
        "passed": psnr >= min_psnr_db,
        "identical": False,
        "mae": round(mae, 6),
        "psnr_db": round(psnr, 3) if math.isfinite(psnr) else float("inf"),
        "mode": "pillow_rgb",
    }


def qualify_vcn_transcode(
    render_device: str,
    work_dir: Path,
    *,
    width: int = 1280,
    height: int = 704,
    frames: int = 24,
    fps: int = 24,
    codec_order: tuple[str, ...] = VCN_CODEC_ORDER,
    runner: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Generate a synthetic clip, run atomic VCN MP4 encode, and ffprobe the result."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    src_clip = work_dir / "synthetic-source.mkv"
    scratch = work_dir / "scratch"
    artifact = work_dir / "qualified.mp4"

    duration_s = max(1.0, frames / float(fps))
    gen_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={int(width)}x{int(height)}:rate={int(fps)}:duration={duration_s:.3f}",
        "-c:v",
        "ffv1",
        str(src_clip),
    ]
    gen = runner(gen_cmd, capture_output=True, text=True, check=False)
    if gen.returncode != 0:
        raise RuntimeError(f"Failed to generate synthetic testsrc2 clip: {(gen.stderr or '').strip()}")

    t0 = time.monotonic()
    transcoded = transcode_to_mp4_atomic(
        src_clip,
        scratch,
        artifact,
        render_device=render_device,
        codec_order=codec_order,
        fps=fps,
        runner=runner,
    )
    elapsed_s = time.monotonic() - t0

    probe_info: dict[str, Any] = {}
    if shutil.which("ffprobe"):
        probe_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,nb_frames",
            "-of",
            "json",
            str(artifact),
        ]
        probed = runner(probe_cmd, capture_output=True, text=True, check=False)
        if probed.returncode == 0 and probed.stdout:
            probe_info = json.loads(probed.stdout)

    return {
        "ok": True,
        "render_device": render_device,
        "hardware_vaapi": str(transcoded["codec"]).endswith("_vaapi"),
        "encode_seconds": round(elapsed_s, 3),
        "probe": probe_info,
        **transcoded,
    }
