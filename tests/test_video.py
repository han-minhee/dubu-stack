from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest

from unsown_image.video import build_ffmpeg_command, transcode_to_mp4_atomic


class VideoTranscodeTest(unittest.TestCase):
    def test_build_ffmpeg_command_vaapi_and_cpu(self) -> None:
        vaapi_cmd = build_ffmpeg_command(
            Path("/tmp/in.webp"),
            Path("/tmp/out.tmp.mp4"),
            codec="hevc_vaapi",
            render_device="/dev/dri/renderD128",
            fps=24,
        )
        self.assertIn("-vaapi_device", vaapi_cmd)
        self.assertIn("hevc_vaapi", vaapi_cmd)
        self.assertIn("format=nv12,hwupload", vaapi_cmd)

        cpu_cmd = build_ffmpeg_command(
            Path("/tmp/in.webp"),
            Path("/tmp/out.tmp.mp4"),
            codec="libx265",
            fps=24,
        )
        self.assertNotIn("-vaapi_device", cpu_cmd)
        self.assertIn("libx265", cpu_cmd)

        with self.assertRaises(ValueError):
            build_ffmpeg_command(Path("/tmp/in.webp"), Path("/tmp/out.tmp.mp4"), codec="bad_codec")

    def test_transcode_falls_back_and_commits_atomically(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "clip.webp"
            inp.write_bytes(b"webp-frames")
            scratch = root / "scratch"
            artifact = root / "artifacts/job1.mp4"
            payload = b"mp4-video-bytes"
            calls: list[list[str]] = []

            def fake_runner(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
                calls.append(cmd)
                if "hevc_vaapi" in cmd:
                    return SimpleNamespace(returncode=1, stderr="vaapi init failed")
                out_path = Path(cmd[-1])
                out_path.write_bytes(payload)
                return SimpleNamespace(returncode=0, stderr="")

            result = transcode_to_mp4_atomic(
                inp,
                scratch,
                artifact,
                codec_order=("hevc_vaapi", "libx265"),
                runner=fake_runner,
            )
            self.assertEqual(len(calls), 2)
            self.assertEqual(result["codec"], "libx265")
            self.assertEqual(result["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(artifact.read_bytes(), payload)
            self.assertFalse((scratch / "job1.tmp.mp4").exists())


if __name__ == "__main__":
    unittest.main()
