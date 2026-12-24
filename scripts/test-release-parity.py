"""Exercise the same parity rule as the release archive checker."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest

from release_parity import parity_ok


def passes(source, registry, kernels=None):
    return parity_ok(dict(source_kernels=["prefill", "decode"],
                          registry_kernels=["prefill", "decode"] if kernels is None else kernels,
                          source_tokens_per_s=source, registry_tokens_per_s=registry))


class ParityTests(unittest.TestCase):
    def test_strict_boundary(self):
        for rate, ok in [(98.999, False), (99, False), (99.00001, True),
                         (100, True), (125, True)]:
            with self.subTest(rate=rate):
                self.assertEqual(passes([100] * 3, [rate] * 3), ok)

    def test_decimal_even_medians(self):
        self.assertFalse(passes([10.1, 11, 1, 9.9], [10, 15, 9.8, 1]))
        self.assertTrue(passes([10.1, 11, 1, 9.9], [10, 15, 9.80001, 1]))

    def test_median_not_mean(self):
        self.assertFalse(passes([10] * 3, [9, 9, 200]))
        self.assertTrue(passes([10] * 3, [1, 10, 10]))

    def test_kernel_mismatch_always_fails(self):
        for kernels in ([], ["decode"], ["decode", "prefill"], ["prefill", "other"]):
            self.assertFalse(passes([1] * 3, [2] * 3, kernels))

    def test_malformed_measurements(self):
        for invalid in ([], [1, 1], [1] * 4, [1, 1, 0], [1, 1, -1],
                        [1, 1, True], [1, 1, float("nan")], [1, 1, float("inf")]):
            self.assertFalse(passes([1] * 3, invalid))
            self.assertFalse(passes(invalid, [1] * 3))


class ArchiveTests(unittest.TestCase):
    def test_native_targets_and_evidence(self):
        root = Path(__file__).resolve().parents[1]
        cmd = [sys.executable, str(root / "scripts/release-assets.py")]
        matrix = json.loads(subprocess.check_output([*cmd, "--matrix", "all"]))["include"]
        self.assertEqual(len(matrix), 12)
        targets = {job["target"] for job in matrix}
        self.assertEqual(len(targets), 5)
        for target in targets:
            output = subprocess.check_output([*cmd, "--matrix", target])
            self.assertEqual(json.loads(output)["include"],
                             [job for job in matrix if job["target"] == target])
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        version = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["package"]["version"]
        model = json.loads((root / "catalog/native-weights.json").read_bytes())[0]["sha256"]
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp) / "dist"
            dist.mkdir()
            for job in matrix:
                target, backend = job["target"], job["backend"]
                ext = "zip" if "windows" in target else "tar.gz"
                name = f"dubu-v{version}-{target}-{backend}.{ext}"
                (dist / name).write_bytes(b"fixture")
                record = dict(archive=name, hardware="fixture", emulated=False,
                              backend=backend, model_sha256=model, commit=commit,
                              sha256=hashlib.sha256(b"fixture").hexdigest(), chat_passed=True,
                              source_kernels=["k"], registry_kernels=["k"],
                              source_tokens_per_s=[100] * 3, registry_tokens_per_s=[99.1] * 3)
                path = Path(tmp) / (name + ".json")
                path.write_text(json.dumps(record))
            verify = [*cmd, "--dist", str(dist), "--tag", "v" + version, "--evidence", tmp]
            subprocess.run(verify, check=True)
            subprocess.run([*verify, "--check-only"], check=True)
            for change in [dict(emulated=True), dict(commit="stale"), dict(registry_kernels=["x"]),
                           dict(registry_tokens_per_s=[99] * 3)]:
                path.write_text(json.dumps(record | change))
                result = subprocess.run([*verify, "--check-only"], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("missing or stale runtime evidence", result.stderr)


if __name__ == "__main__":
    unittest.main()
