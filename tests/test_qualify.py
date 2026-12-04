from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from unsown_image.qualify import (
    check_same_seed_determinism,
    compute_image_parity,
    qualify_vcn_transcode,
)


class QualifyTest(unittest.TestCase):
    def test_determinism_and_parity_checks(self) -> None:
        det_ok = check_same_seed_determinism(lambda p: f"img:{p['seed']}".encode(), {"seed": 7})
        self.assertTrue(det_ok["deterministic"])

        counter = [0]

        def flaky(_p: dict) -> bytes:
            counter[0] += 1
            return f"img:{counter[0]}".encode()

        det_bad = check_same_seed_determinism(flaky, {"seed": 7})
        self.assertFalse(det_bad["deterministic"])

        parity_same = compute_image_parity(b"same-png", b"same-png")
        self.assertTrue(parity_same["passed"])
        self.assertTrue(parity_same["identical"])

        parity_diff = compute_image_parity(b"\x00" * 64, b"\xff" * 64, min_psnr_db=30.0)
        self.assertFalse(parity_diff["passed"])

    def test_qualify_vcn_transcode_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)

            def fake_runner(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
                if cmd[0] == "ffmpeg":
                    Path(cmd[-1]).write_bytes(b"mp4-or-src-bytes")
                    return SimpleNamespace(returncode=0, stderr="", stdout="")
                if cmd[0] == "ffprobe":
                    return SimpleNamespace(
                        returncode=0,
                        stderr="",
                        stdout='{"streams":[{"codec_name":"hevc","width":1280,"height":704}]}',
                    )
                return SimpleNamespace(returncode=1, stderr="unexpected", stdout="")

            receipt = qualify_vcn_transcode("/dev/dri/renderD128", work, runner=fake_runner)
            self.assertTrue(receipt["ok"])
            self.assertEqual(receipt["codec"], "hevc_vaapi")
            self.assertTrue(receipt["hardware_vaapi"])
            self.assertTrue((work / "qualified.mp4").is_file())


if __name__ == "__main__":
    unittest.main()
