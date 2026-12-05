from http.client import IncompleteRead
import json
from pathlib import Path
import sys
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from dubu_llm.evidence import bench_matrix


def sample(activation_retries=0):
    return {"ttft_seconds": 0.5, "elapsed_seconds": 1.5, "first_generated_token_seconds": 0.2,
            "prompt_tokens": 22, "completion_tokens": 21, "decode_tokens_per_second": 20,
            "activation_retries": activation_retries}


class MatrixTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.receipt = self.root / "results.json"

    def test_warm_cell_runs_full_batches_without_activation_retries(self):
        barrier = Barrier(4, timeout=3)

        def measure(_base, _key, _model, _request_id, _prompt, max_tokens, activation_timeout, _budget):
            self.assertEqual((max_tokens, activation_timeout), (128, 0))
            barrier.wait()
            return sample()

        with patch.object(bench_matrix.bench_api, "measure", side_effect=measure):
            cell = bench_matrix.run_cell("http://localhost:8000", "key", "model", "prose", 4, 2, 128)
        self.assertEqual(cell["observed_concurrency"], 4)
        self.assertEqual(cell["successful_requests"], 8)
        self.assertEqual(cell["failed_requests"], 0)
        self.assertEqual(cell["median_ttft_seconds"], 0.5)
        self.assertEqual(cell["median_decode_tokens_per_second"], 20)
        self.assertEqual(len({entry["prompt_sha256"] for entry in cell["samples"]}), 8)

    def test_campaign_keeps_a_failed_cell_and_continues_in_model_order(self):
        seen = []
        settings = {"cases": ["prose"], "concurrency": [1], "batches_per_cell": 1,
                    "max_tokens": 128, "activation_timeout_seconds": 18}

        def measure(_base, _key, model, _request_id, _prompt, _max_tokens, activation_timeout, _budget):
            checkpoint = json.loads(self.receipt.read_text())
            self.assertEqual(checkpoint["in_progress"]["model"], model)
            phase = checkpoint["in_progress"]["phase"]
            seen.append((model, phase, activation_timeout))
            if phase == "warm" and model == "first":
                raise IncompleteRead(b"partial stream")
            return sample(1 if phase == "activation_probe" and model == "next" else 0)

        with patch.object(bench_matrix.bench_api, "measure", side_effect=measure):
            status = bench_matrix.campaign("http://localhost:8000", "private-key", self.receipt,
                                           ["first", "next"], settings, {}, None)
        self.assertEqual(status, 1)
        self.assertEqual(seen, [("first", "activation_probe", 18), ("first", "warm", 0),
                                ("next", "activation_probe", 18), ("next", "warm", 0)])
        raw = self.receipt.read_text()
        result = json.loads(raw)
        self.assertNotIn("private-key", raw)
        self.assertNotIn("localhost", raw)
        self.assertEqual(result["status"], "completed_with_failures")
        self.assertIsNone(result["in_progress"])
        first, next_model = result["models"]
        self.assertFalse(first["activation_probe"]["activation_observed"])
        self.assertEqual(first["cells"][0]["failures"][0]["failure"], "IncompleteRead")
        self.assertTrue(next_model["activation_probe"]["activation_observed"])
        self.assertEqual(next_model["cells"][0]["successful_requests"], 1)

    def test_interactive_cell_disables_cache_and_requires_the_reported_token_count(self):
        with patch.object(bench_matrix.bench_api, "measure", side_effect=(
                {**sample(), "prompt_tokens": 512}, {**sample(), "prompt_tokens": 511})) as measure:
            cell = bench_matrix.run_cell("http://localhost:8000", "key", "model", "512", 1, 2, 128,
                                         interactive_prompt="frozen prompt")
        self.assertEqual(cell["successful_requests"], 1)
        self.assertEqual(cell["failed_requests"], 1)
        for call in measure.call_args_list:
            self.assertEqual(call.args[4], "frozen prompt")
            self.assertEqual(call.kwargs, {"uncached": True, "timeout": 240})

    def test_campaign_never_replaces_an_existing_receipt(self):
        self.receipt.write_bytes(b"prior receipt")
        with self.assertRaises(FileExistsError), patch.object(bench_matrix.bench_api, "measure") as measure:
            bench_matrix.campaign("http://localhost:8000", "key", self.receipt, ["model"], {}, {}, None)
        measure.assert_not_called()
        self.assertEqual(self.receipt.read_bytes(), b"prior receipt")

    def test_four_depth_cli_pins_all_prompts_and_observes_the_deployed_timeout(self):
        key = self.root / "key"
        key.write_text("k" * 48)
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"nodes": 2, "models": [{"id": "model", "kind": "generation",
            "context": 32768, "slots": 1, "files": [], "request_timeout_seconds": 1800}]}))
        args = ["http://localhost", str(key), str(self.receipt), "--profile", "interactive", "--model", "model",
                "--manifest", str(manifest), "--image-digest", "sha256:" + "a" * 64, "--source-commit", "b" * 40]
        cases = ("512", "2048", "8192", "30720")
        for case in cases:
            path = self.root / case
            path.write_text("prompt " + case)
            args.extend(["--prompt-" + case, str(path)])
        with patch.object(bench_matrix, "install_opener"), patch.object(bench_matrix, "campaign", return_value=0) as run:
            self.assertEqual(bench_matrix.main(args), 0)
        settings = run.call_args.args[4]
        self.assertEqual(settings["cases"], cases)
        self.assertEqual(settings["http_inactivity_timeout_seconds"], 1800)
        self.assertEqual(settings["case_prompt_sha256"], {case: bench_matrix.sha256("prompt " + case) for case in cases})
        i = args.index("--prompt-8192")
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            bench_matrix.main(args[:i] + args[i + 2:])

    def test_quick_cli_records_locked_settings_and_uses_a_single_case(self):
        key = self.root / "key"
        key.write_text("K" * 48)
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"nodes": 1, "models": [{"id": "gemma-4-31b", "kind": "generation",
            "context": 4096, "slots": 4, "cache": "q8_0", "files": [{"bytes": 123456, "sha256": "a" * 64}]}]}))
        with patch.object(bench_matrix, "install_opener"), patch.object(bench_matrix, "campaign", return_value=0) as run:
            result = bench_matrix.main(["http://127.0.0.1:8000", str(key), str(self.receipt),
                                        "--model", "gemma-4-31b", "--manifest", str(manifest),
                                        "--catalog-revision", "b" * 40])
        self.assertEqual(result, 0)
        _, _, _, models, settings, identities, locked = run.call_args.args
        self.assertEqual(models, ["gemma-4-31b"])
        self.assertEqual((settings["profile"], settings["cases"], settings["concurrency"]), ("quick", ("prose",), (1, 4)))
        self.assertEqual(identities["catalog_revision"], "b" * 40)
        self.assertEqual(locked["profiles"]["gemma-4-31b"]["slots"], 4)
        self.assertEqual(locked["sha256"], bench_matrix.sha256(manifest.read_bytes()))

    def test_plain_http_is_limited_to_loopback(self):
        self.assertEqual(bench_matrix.endpoint("https://uma.example:8000/"), "https://uma.example:8000")
        self.assertEqual(bench_matrix.endpoint("http://[::1]:8000/"), "http://[::1]:8000")
        for url in ("http://192.0.2.2:8000", "https://user@uma.example", "https://uma.example?token=secret"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                bench_matrix.endpoint(url)


if __name__ == "__main__":
    unittest.main()
