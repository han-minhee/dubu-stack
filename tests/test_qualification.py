import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
import bench_api
from check_sdk import DEFAULT_EMBEDDING, EMBEDDING_DIMENSIONS, UNKNOWN_EMBEDDING, check_embedding
from collect_qualification import collect
from verify_release import IDENTITIES, verify


class QualificationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.descriptor = self.root / "input.json"
        self.files = 0

        def snapshot(value, file_type):
            self.files += 1
            path = f"{self.files}.{file_type}"
            (self.root / path).write_text(value if file_type == "txt" else json.dumps(value))
            return path

        def benchmark(clients, elapsed=5):
            return snapshot({"model": "gemma-4-31b", "concurrency": clients, "observed_concurrency": clients,
                             "elapsed_seconds": elapsed, "successful_requests": clients,
                             "samples": [{"ttft_seconds": 0.25, "elapsed_seconds": 3}] * clients}, "json")

        def vmstat(roles):
            return {role: {"before": snapshot("pswpin 100\npswpout 7\noom_kill 1\n", "txt"),
                           "after": snapshot("pswpin 101\npswpout 7\noom_kill 1\n", "txt")}
                    for role in roles}

        def monitor(node, size, submitted, received):
            return snapshot({"node": node, "epoch": size, "config_digest": "a" * 64, "fabric_ready": True,
                             "links": [{"submitted_payload_bytes": submitted, "received_payload_bytes": received}]
                             * size}, "json")

        roles = ("head", "worker")
        runs = {mode: {"c1": benchmark(1), "c4": benchmark(4),
                       "vmstat": vmstat(("head",) if mode == "single" else roles)}
                for mode in ("single", "tcp", "direct_one", "bond")}
        for mode, size in (("direct_one", 1), ("bond", 2)):
            runs[mode]["links"] = {"head": {"before": monitor(0, size, 300, 400),
                                           "after": monitor(0, size, 370, 490)},
                                   "worker": {"before": monitor(1, size, 400, 300),
                                              "after": monitor(1, size, 490, 370)}}
        ping = ("--- private.example ping statistics ---\n10 packets transmitted, 10 received, 0% packet loss\n"
                "rtt min/avg/max/mdev = 0.101/0.302/0.400/0.035 ms\n")
        self.data = {"image_digest": "sha256:" + "1" * 64, "source_commit": "2" * 40, "catalog_revision": "3" * 40,
                     "runs": runs, "soak": {"benchmark": benchmark(4, 3601), "vmstat": vmstat(roles)},
                     "ethernet": {role: snapshot(ping, "txt") for role in roles},
                     "sdk": snapshot({"models": ["gemma-4-31b"], "routes_checked": 5,
                                      "embeddings_status": 404,
                                      "sse": ["chat/completions", "responses", "messages"]}, "json"),
                     "worker_interruption": {
                         "failure": snapshot({"killed_after_content": True, "normal_completion": False,
                                              "failure": "SSE error", "seconds_after_worker_kill": 2.25}, "json"),
                         "recovery": benchmark(1)}}

    def collect(self):
        self.descriptor.write_text(json.dumps(self.data))
        return collect(self.descriptor)

    def test_collects_raw_snapshots_and_completed_benchmarks(self):
        receipt = self.collect()
        self.assertEqual(receipt["host_deltas"]["head"], {"pswpin": 5, "pswpout": 0, "oom_kill": 0})
        self.assertEqual(receipt["host_deltas"]["worker"]["pswpin"], 4)
        self.assertEqual(receipt["runs"]["bond"], {"c1": 1, "c4": 4})
        self.assertEqual(receipt["cables"]["bond"],
                         [{"head_tx": 70, "head_rx": 90, "worker_tx": 90, "worker_rx": 70}] * 2)
        self.assertEqual(receipt["ethernet"]["head"], {"sent": 10, "received": 10, "mean_rtt_ms": 0.302})
        self.assertEqual(receipt["soak"], {"seconds": 3601, "concurrency": 4, "completed": 4, "failed": 0})
        self.assertEqual(receipt["worker_interruption"],
                         {"stream_failed": True, "recovered": True, "seconds_to_failure": 2.25})
        self.assertNotIn("private.example", json.dumps(receipt))

    def test_requires_four_in_flight_requests(self):
        path = self.root / self.data["runs"]["bond"]["c4"]
        record = json.loads(path.read_text())
        record["observed_concurrency"] = 3
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "requested concurrency"):
            self.collect()

    def test_failed_benchmark_is_never_qualified(self):
        path = self.root / self.data["runs"]["single"]["c1"]
        record = json.loads(path.read_text())
        record["failed_requests"] = 1
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "failed requests"):
            self.collect()

    def test_preserves_exact_multi_model_sdk_evidence(self):
        path = self.root / self.data["sdk"]
        record = json.loads(path.read_text())
        record["generation_models"] = ["gemma-4-31b", "inkling-2-mini"]
        record["models"] = record["generation_models"][:]
        path.write_text(json.dumps(record))
        receipt = self.collect()
        self.assertEqual(receipt["sdk"]["generation_models"], record["generation_models"])
        record["models"].append("unchecked-model")
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "declared embeddings"):
            self.collect()

    def test_requires_a_separate_recovery_benchmark(self):
        self.data["worker_interruption"]["recovery"] = self.data["runs"]["bond"]["c1"]
        with self.assertRaisesRegex(ValueError, "evidence is reused"):
            self.collect()

    def test_rejects_monitor_epoch_change(self):
        path = self.root / self.data["runs"]["bond"]["links"]["worker"]["after"]
        record = json.loads(path.read_text())
        record["epoch"] += 1
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "fabric session"):
            self.collect()

    def test_rejects_parent_traversal(self):
        self.data["ethernet"]["worker"] = "../ping.log"
        with self.assertRaisesRegex(ValueError, "outside"):
            self.collect()

    def test_collected_evidence_flows_through_release_gate(self):
        expected = {key: self.data[key] for key in IDENTITIES}
        with self.assertRaisesRegex(ValueError, "head host-wide pswpin delta"):
            verify(self.collect(), expected)
        for run in [*self.data["runs"].values(), self.data["soak"]]:
            for snapshots in run["vmstat"].values():
                (self.root / snapshots["after"]).write_bytes((self.root / snapshots["before"]).read_bytes())
        verify(self.collect(), expected)


    def test_collects_only_declared_embedding_evidence(self):
        path = self.data["sdk"]
        record = json.loads((self.root / path).read_text())
        record.update(
            models=["gemma-4-31b", DEFAULT_EMBEDDING],
            routes_checked=6,
            embeddings_status=200,
            embeddings={DEFAULT_EMBEDDING: {"dimensions": 1024, "unit_norm": True, "batch_order": True}},
            rejected_embedding_ids=sorted((set(EMBEDDING_DIMENSIONS) - {DEFAULT_EMBEDDING}) | {UNKNOWN_EMBEDDING}),
        )
        (self.root / path).write_text(json.dumps(record))
        self.data["sdk"] = {"evidence": path, "embeddings": [DEFAULT_EMBEDDING]}
        receipt = self.collect()
        self.assertEqual(receipt["sdk"]["expected_embeddings"], [DEFAULT_EMBEDDING])
        self.assertEqual(receipt["sdk"]["embeddings"], record["embeddings"])
        self.data["sdk"]["embeddings"].append("qwen3-embedding-8b")
        with self.assertRaisesRegex(ValueError, "declared embeddings"):
            self.collect()


class EmbeddingProbeTest(unittest.TestCase):
    def check(self, alter=None):
        calls = []

        def create(*, model, input, encoding_format):
            calls.append(input)
            self.assertEqual(model, DEFAULT_EMBEDDING)
            self.assertEqual(encoding_format, "float")
            inputs = [input] if isinstance(input, str) else input
            rows = []
            for index, text in enumerate(inputs):
                vector = [0.0] * 1024
                vector[0 if "penguin" in text else 1] = 1.0
                rows.append(SimpleNamespace(index=index, embedding=vector))
            if alter is not None:
                alter(rows)
            return SimpleNamespace(data=rows)

        client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
        result = check_embedding(client, DEFAULT_EMBEDDING)
        self.assertEqual(calls[2], [calls[1], calls[0]])
        return result

    def test_checks_full_dimensions_norm_and_batch_order(self):
        self.assertEqual(self.check(), {"dimensions": 1024, "unit_norm": True, "batch_order": True})

    def test_rejects_a_short_nonfinite_or_unnormalized_vector(self):
        for change, message in (
            (lambda rows: rows[0].embedding.pop(), "finite components"),
            (lambda rows: rows[0].embedding.__setitem__(0, float("nan")), "finite components"),
            (lambda rows: rows[0].embedding.__setitem__(0, 2.0), "L2-normalized"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(AssertionError, message):
                self.check(change)

    def test_rejects_wrong_batch_order_even_with_sequential_indices(self):
        def swap(rows):
            if len(rows) == 2:
                rows[0].embedding, rows[1].embedding = rows[1].embedding, rows[0].embedding

        with self.assertRaisesRegex(AssertionError, "reversed batch"):
            self.check(swap)


class BenchmarkTest(unittest.TestCase):
    def test_reports_measured_wall_elapsed_and_concurrency(self):
        barrier = Barrier(4, timeout=2)

        def measure(*_):
            barrier.wait()
            return {"ttft_seconds": 0.001, "elapsed_seconds": 0.001, "completion_tokens": 1}

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as stdout:
            key = Path(directory) / "key"
            key.write_text("fixture")
            args = ["bench_api", "https://example.invalid", str(key), "--concurrency", "4", "--requests", "4"]
            with patch.object(sys, "argv", args), patch.object(bench_api, "measure", measure):
                bench_api.main()
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["successful_requests"], 4)
        self.assertEqual(report["observed_concurrency"], 4)
        self.assertGreater(report["elapsed_seconds"], 0)

    def test_stream_error_rejects_a_later_done_frame(self):
        stream = io.BytesIO(b'data: {"choices":[{"delta":{"content":"visible"}}]}\n'
                            b'data: {"error":"worker lost"}\n'
                            b'data: [DONE]\n')
        with patch.object(bench_api, "urlopen", return_value=stream):
            with self.assertRaisesRegex(RuntimeError, "stream reported an error"):
                bench_api.measure("https://example.invalid", "fixture", "gemma-4-31b", 0)

    def test_visible_ttft_excludes_reasoning_and_decode_includes_it(self):
        stream = io.BytesIO(b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n'
                            b'data: {"choices":[{"delta":{"content":"visible"}}]}\n'
                            b'data: {"usage":{"completion_tokens":3}}\n'
                            b'data: [DONE]\n')
        with patch.object(bench_api, "urlopen", return_value=stream):
            with patch.object(bench_api.time, "monotonic", side_effect=(0, 1, 3, 4)):
                sample = bench_api.measure("https://example.invalid", "fixture", "inkling-2-mini", 0)
        self.assertEqual(sample["first_generated_token_seconds"], 1)
        self.assertEqual(sample["ttft_seconds"], 3)
        self.assertEqual(sample["decode_tokens_per_second"], 1)


if __name__ == "__main__":
    unittest.main()
