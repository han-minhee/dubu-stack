"""FFmpeg VCN VA-API hardware transcoding and atomic MP4 artifact delivery."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
from typing import Any, Callable, Sequence

VCN_CODEC_ORDER: tuple[str, ...] = (
    "hevc_vaapi",
    "av1_vaapi",
    "h264_vaapi",
    "libx265",
)


def build_ffmpeg_command(
    input_path: Path,
    output_tmp_path: Path,
    *,
    codec: str = "hevc_vaapi",
    render_device: str = "/dev/dri/renderD128",
    fps: int = 24,
    qp: int = 22,
) -> list[str]:
    """Build an FFmpeg command targeting AMD VCN VA-API or CPU libx265 fallback."""
    if codec not in VCN_CODEC_ORDER:
        raise ValueError(f"Unsupported video codec: {codec!r}")

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if codec.endswith("_vaapi"):
        cmd.extend(
            [
                "-vaapi_device",
                render_device,
                "-i",
                str(input_path),
                "-r",
                str(int(fps)),
                "-vf",
                "format=nv12,hwupload",
                "-c:v",
                codec,
                "-qp",
                str(int(qp)),
            ]
        )
    else:
        cmd.extend(
            [
                "-i",
                str(input_path),
                "-r",
                str(int(fps)),
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                codec,
                "-crf",
                str(int(qp)),
            ]
        )
    cmd.extend(["-movflags", "+faststart", "-f", "mp4", str(output_tmp_path)])
    return cmd


def transcode_to_mp4_atomic(
    input_path: Path,
    scratch_dir: Path,
    artifact_path: Path,
    *,
    render_device: str = "/dev/dri/renderD128",
    codec_order: Sequence[str] = VCN_CODEC_ORDER,
    fps: int = 24,
    qp: int = 22,
    runner: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Transcode staged frames/clip to MP4 via VCN VA-API (with fallback) and atomic rename."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = scratch_dir / f"{artifact_path.stem}.tmp.mp4"

    last_error = "no video codecs configured"
    for codec in codec_order:
        if tmp_mp4.exists():
            tmp_mp4.unlink()
        cmd = build_ffmpeg_command(
            input_path,
            tmp_mp4,
            codec=codec,
            render_device=render_device,
            fps=fps,
            qp=qp,
        )
        proc = runner(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
            hasher = hashlib.sha256()
            with tmp_mp4.open("r+b") as handle:
                while chunk := handle.read(1024 * 1024):
                    hasher.update(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            size = tmp_mp4.stat().st_size
            os.replace(tmp_mp4, artifact_path)
            return {
                "codec": codec,
                "sha256": hasher.hexdigest(),
                "bytes": size,
                "path": str(artifact_path),
            }
        stderr = (getattr(proc, "stderr", None) or "").strip()
        last_error = f"{codec} failed (rc={proc.returncode}): {stderr}"

    if tmp_mp4.exists():
        tmp_mp4.unlink()
    raise RuntimeError(f"Video transcoding failed across all codecs: {last_error}")
