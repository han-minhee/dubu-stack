from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from dubu_llm.evidence import compare_matrix


def receipt():
    model = "qwen3-8-27b"
    return {
        "schema": 1, "status": "completed", "in_progress": None,
        "settings": {"model_order": [model], "cases": ["prose"], "concurrency": [1],
                     "batches_per_cell": 1, "profile": "quick"},
        "identities": {"image_digest": "sha256:" + "a" * 64, "source_commit": "b" * 40,
                       "catalog_revision": "c" * 40},
        "manifest": {"nodes": 1, "profiles": {model: {"slots": 4, "cache": "q8_0",
                     "weights": [{"sha256": "d" * 64, "bytes": 123}]}}},
        "models": [{"id": model, "activation_probe": {"prompt_sha256": "e" * 64}, "cells": [{
            "case": "prose", "concurrency": 1, "observed_concurrency": 1, "requests": 1,
            "successful_requests": 1, "failed_requests": 0, "failures": [],
            "median_ttft_seconds": 0.6, "p95_ttft_seconds": 0.6,
            "median_decode_tokens_per_second": 12, "wall_completion_tokens_per_second": 10,
            "samples": [{"request_id": 0, "prompt_sha256": "f" * 64, "completion_tokens": 11}],
        }]}],
    }


class CompareMatrixTest(unittest.TestCase):
    def test_cli_compares_weights_and_locks_both_receipts(self):
        baseline, candidate = receipt(), receipt()
        candidate["identities"]["catalog_revision"] = "e" * 40
        candidate["manifest"]["profiles"]["qwen3-8-27b"]["weights"][0]["sha256"] = "f" * 64
        candidate["models"][0]["cells"][0]["median_ttft_seconds"] = 0.45
        with tempfile.TemporaryDirectory() as temp:
            left, right = Path(temp) / "base.json", Path(temp) / "candidate.json"
            left.write_text(json.dumps(baseline), encoding="utf-8")
            right.write_text(json.dumps(candidate), encoding="utf-8")
            with redirect_stdout(StringIO()) as stdout:
                self.assertEqual(compare_matrix.main([str(left), str(right)]), 0)
            output = json.loads(stdout.getvalue())
            self.assertEqual(output["baseline_receipt_sha256"], compare_matrix.read(left)[1])
            self.assertEqual(output["candidate_receipt_sha256"], compare_matrix.read(right)[1])
        model, = output["models"]
        self.assertEqual(model["requests_per_arm"], 1)
        self.assertEqual(model["candidate_weights"][0]["sha256"], "f" * 64)
        cell, = model["cells"]
        self.assertEqual(cell["baseline"]["median_ttft_seconds"], 0.6)
        self.assertEqual(cell["candidate"]["median_ttft_seconds"], 0.45)
        self.assertEqual(cell["candidate"]["completion_tokens"], 11)

    def test_rejects_different_prompt_or_request_identity(self):
        baseline = receipt()
        candidate = deepcopy(baseline)
        sample = candidate["models"][0]["cells"][0]["samples"][0]
        sample["prompt_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "prompt hashes differ"):
            compare_matrix.compare(baseline, candidate)
        sample["request_id"] = 1
        with self.assertRaisesRegex(ValueError, "invalid request order"):
            compare_matrix.compare(baseline, candidate)

    def test_rejects_missing_cells_and_different_runtime_or_placement(self):
        baseline = receipt()
        candidate = deepcopy(baseline)
        candidate["models"][0]["cells"].clear()
        with self.assertRaisesRegex(ValueError, "missing or reordered cells"):
            compare_matrix.compare(baseline, candidate)
        candidate = deepcopy(baseline)
        candidate["identities"]["image_digest"] = "sha256:" + "0" * 64
        with self.assertRaisesRegex(ValueError, "pinned runtime"):
            compare_matrix.compare(baseline, candidate)
        candidate = deepcopy(baseline)
        candidate["manifest"]["profiles"]["qwen3-8-27b"]["cache"] = "f16"
        with self.assertRaisesRegex(ValueError, "profiles differ"):
            compare_matrix.compare(baseline, candidate)


if __name__ == "__main__":
    unittest.main()
