import contextlib
import hashlib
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
from dubu_llm.evidence import bench_api
from dubu_llm.evidence import bench_matrix
from dubu_llm.evidence.check_sdk import DEFAULT_EMBEDDING, EMBEDDING_DIMENSIONS, UNKNOWN_EMBEDDING, check_embedding
from dubu_llm.evidence.collect_qualification import collect
from dubu_llm.evidence.verify_release import IDENTITIES, verify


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

    def bind_catalog(self, chosen=("inkling-2-mini", "gemma-4-31b"), *, embedding=False):
        models = [
            {"id": name, "kind": "generation", "context": 4096, "slots": 1, "cache": "q8_0",
             "files": [{"path": f"weights/{name}.gguf", "bytes": 123, "sha256": "a" * 64}]}
            for name in ("gemma-4-31b", "inkling-2-mini", "optional-generation")
        ]
        if embedding:
            models.append({"id": DEFAULT_EMBEDDING, "kind": "embedding", "context": 4096, "slots": 1,
                           "cache": "q8_0", "dimensions": 1024, "files": [
                               {"path": "weights/embedding.gguf", "bytes": 123, "sha256": "a" * 64},
                           ]})
        manifest = {"schema": 1, "status": "candidate", "nodes": 2, "reserve_gib": [12, 8],
                    "default_generation": "gemma-4-31b", "models": models}
        path = self.root / "tier.json"
        raw = json.dumps(manifest).encode() + b"\r\n"
        path.write_bytes(raw)
        self.data["catalog_manifest"] = {
            "evidence": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "generation_models": list(chosen),
        }
        sdk_file = self.root / self.data["sdk"]
        sdk = json.loads(sdk_file.read_text())
        sdk["models"] = sorted(chosen)
        if len(chosen) > 1:
            sdk["generation_models"] = sorted(chosen)
        sdk["legacy_completions_sse"] = {
            name: {"done": True, "finish_reason": "stop", "usage": {"prompt_tokens": 6, "completion_tokens": 4}}
            for name in chosen
        }
        sdk_file.write_text(json.dumps(sdk))
        return sdk_file, sdk

    def bind_matrix(self):
        self.bind_catalog()
        binding = self.data["catalog_manifest"]
        models = binding["generation_models"]
        expected = {key: self.data[key] for key in IDENTITIES}
        preset = bench_matrix.PROFILES["standard"]
        fields = {"profile": "standard", "cases": preset["cases"], "concurrency": preset["concurrency"],
                  "batches_per_cell": preset["batches"], "model_order": models, "stream": True}
        matrix = {"schema": 1, "status": "completed", "in_progress": None, "settings": fields,
                  "identities": expected,
                  "manifest": bench_matrix.load_manifest(self.root / binding["evidence"], models), "models": []}
        for model in models:
            cells = []
            for case in preset["cases"]:
                for clients in preset["concurrency"]:
                    count = preset["batches"] * clients
                    prompts = [
                        {"request_id": n, "completion_tokens": 8,
                         "prompt_sha256": bench_matrix.sha256(bench_matrix.PROMPT_LABEL.format(
                             case=case, concurrency=clients, request_number=n + 1) + bench_matrix.PROMPTS[case])}
                        for n in range(count)
                    ]
                    cells.append({"case": case, "concurrency": clients, "observed_concurrency": clients,
                                  "requests": count, "successful_requests": count, "failed_requests": 0,
                                  "failures": [], "samples": prompts, "median_ttft_seconds": 0.4,
                                  "p95_ttft_seconds": 0.6, "median_decode_tokens_per_second": 12.0,
                                  "wall_completion_tokens_per_second": 24.0})
            matrix["models"].append({"id": model, "cells": cells, "activation_probe":
                                     {"prompt_sha256": bench_matrix.sha256(bench_matrix.PROBE_PROMPT)}})
        path = self.root / "matrix.json"
        path.write_text(json.dumps(matrix))
        self.data["catalog_matrix"] = {"evidence": path.name, "vmstat": [
            self.data["runs"]["tcp"]["vmstat"][role] for role in ("head", "worker")]}

        for run in [*self.data["runs"].values(), self.data["soak"]]:
            for snapshots in run["vmstat"].values():
                (self.root / snapshots["after"]).write_bytes((self.root / snapshots["before"]).read_bytes())
        return path, matrix, expected

    def test_complete_catalog_matrix_is_bound_to_release(self):
        path, matrix, expected = self.bind_matrix()
        receipt = self.collect()
        self.assertEqual(receipt["catalog_matrix"]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(receipt["catalog_matrix"]["models"], {
            model: {"cells": 15, "requests": 105} for model in matrix["settings"]["model_order"]})
        verify(receipt, expected, require_catalog_matrix=True)
        receipt["catalog_matrix"]["manifest_sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "must match the catalog_manifest SHA-256"):
            verify(receipt, expected, require_catalog_matrix=True)
        del receipt["catalog_matrix"]
        with self.assertRaisesRegex(ValueError, "catalog_matrix evidence is required"):
            verify(receipt, expected, require_catalog_matrix=True)

    def test_catalog_matrix_rejects_missing_models_and_different_prompt(self):
        path, evidence, _ = self.bind_matrix()
        removed = evidence["models"].pop()
        path.write_text(json.dumps(evidence))
        with self.assertRaisesRegex(ValueError, "cover every selected model"):
            self.collect()
        evidence["models"].append(removed)
        removed["cells"][0]["samples"][0]["prompt_sha256"] = "f" * 64
        path.write_text(json.dumps(evidence))
        with self.assertRaisesRegex(ValueError, "prompt hashes differ"):
            self.collect()

    def test_catalog_matrix_rejects_wrong_weights_and_requires_clean_hosts(self):
        path, evidence, expected = self.bind_matrix()
        profile = evidence["manifest"]["profiles"]["gemma-4-31b"]
        profile["weights"][0]["sha256"] = "d" * 64
        path.write_text(json.dumps(evidence))
        with self.assertRaisesRegex(ValueError, "profiles and weights"):
            self.collect()
        profile["weights"][0]["sha256"] = "a" * 64
        path.write_text(json.dumps(evidence))
        receipt = self.collect()
        receipt["catalog_matrix"]["host_deltas"][1]["pswpin"] = 1
        with self.assertRaisesRegex(ValueError, "catalog_matrix node 2"):
            verify(receipt, expected)
        proof = self.data["catalog_matrix"]["vmstat"]
        proof[1]["after"] = "./" + proof[0]["before"]
        with self.assertRaisesRegex(ValueError, "separate node snapshot"):
            self.collect()

    def add_placement_logs(self):
        scoped = self.data["catalog_manifest"]["generation_models"]
        logs = {}
        for model in scoped:
            artifact = f"/run/dubu/models/chat/{model}/{model}.gguf"
            path = self.root / f"{model}.log"
            path.write_text(
                f"[Info] (Process) 0.00.022.512 I srv load_model: loading model '{artifact}'\n"
                "llama_prepare_model_devices: using device ROCm0 (AMD Radeon 8060S) - 97842 MiB free\n"
                "llama_prepare_model_devices: using device RPC0 (127.0.0.1:50062) - 99240 MiB free\n"
                "load_tensors: offloaded 61/61 layers to GPU\n"
                "load_tensors: ROCm0 model buffer size = 8741.85 MiB\n"
                "load_tensors: ROCm_Host model buffer size = 756.00 MiB\n"
                "load_tensors: RPC0[127.0.0.1:50062] model buffer size = 8718.00 MiB\n"
                "srv load_model: loading model '/run/dubu/models/embeddings/qwen/embedding.gguf'\n"
                "load_tensors: offloaded 3/29 layers to GPU\n"
            )
            logs[model] = path.name
        self.data["catalog_matrix"]["placement_logs"] = logs

    def test_catalog_matrix_pins_full_native_placement_for_each_profile(self):
        _, _, expected = self.bind_matrix()
        with self.assertRaisesRegex(ValueError, "native placement evidence is required"):
            verify(self.collect(), expected, require_native_placement=True)
        self.add_placement_logs()
        receipt = self.collect()
        placements = receipt["catalog_matrix"]["native_placement"]
        raw = (self.root / "gemma-4-31b.log").read_bytes()
        self.assertEqual(placements["gemma-4-31b"], {
            "sha256": hashlib.sha256(raw).hexdigest(), "placement": "pooled", "offloaded_layers": 61,
            "weight_mib": {"ROCm0": 8741.85, "RPC0": 8718.0},
        })
        verify(receipt, expected, require_native_placement=True)
        placements["gemma-4-31b"]["weight_mib"].pop("RPC0")
        with self.assertRaisesRegex(ValueError, "invalid native placement evidence"):
            verify(receipt, expected, require_native_placement=True)

    def test_native_placement_rejects_wrong_weight_missing_gpu_or_cpu_fallback(self):
        self.bind_matrix()
        self.add_placement_logs()
        path = self.root / "gemma-4-31b.log"
        valid = path.read_text()
        for old, new, message in (
            ("gemma-4-31b.gguf", "another.gguf", "must load the catalog artifact"),
            ("offloaded 61/61", "offloaded 35/61", "must offload every eligible layer"),
            ("offloaded 61/61", "assigned to device CPU\nload_tensors: offloaded 61/61", "CPU fallback"),
            ("offloaded 61/61", "fallback to CPU\nload_tensors: offloaded 61/61", "CPU fallback"),
            ("RPC0[127.0.0.1:50062] model buffer", "CPU model buffer", "every selected device"),
        ):
            with self.subTest(old=old, new=new):
                path.write_text(valid.replace(old, new))
                with self.assertRaisesRegex(ValueError, message):
                    self.collect()
        del self.data["catalog_matrix"]["placement_logs"]["gemma-4-31b"]
        with self.assertRaisesRegex(ValueError, "must cover every selected generation model"):
            self.collect()

    def test_binds_selected_models_and_completions_to_exact_manifest_bytes(self):
        _, sdk = self.bind_catalog()
        receipt = self.collect()
        self.assertEqual(receipt["catalog_manifest"], {
            "sha256": self.data["catalog_manifest"]["sha256"], "nodes": 2,
            "generation_models": ["inkling-2-mini", "gemma-4-31b"],
        })
        self.assertEqual(receipt["sdk"]["legacy_completions_sse"], sdk["legacy_completions_sse"])
        self.assertEqual(receipt["sdk"]["models"], sdk["models"])

    def test_single_selected_generation_preserves_model_list_without_multi_model_field(self):
        self.bind_catalog(("gemma-4-31b",))
        receipt = self.collect()
        self.assertEqual(receipt["sdk"]["models"], ["gemma-4-31b"])
        self.assertNotIn("generation_models", receipt["sdk"])

    def test_bound_catalog_requires_byte_hash_and_relative_evidence(self):
        self.bind_catalog()
        lock = self.data["catalog_manifest"]
        path = self.root / lock["evidence"]
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "catalog_manifest SHA-256 mismatch"):
            self.collect()
        lock["evidence"] = "../tier.json"
        with self.assertRaisesRegex(ValueError, "outside the descriptor"):
            self.collect()

    def test_catalog_binding_rejects_unselected_sdk_ids_even_with_self_consistent_evidence(self):
        sdk_path, sdk = self.bind_catalog()
        sdk["models"].append("optional-generation")
        sdk["generation_models"].append("optional-generation")
        sdk["legacy_completions_sse"]["optional-generation"] = sdk["legacy_completions_sse"]["gemma-4-31b"]
        sdk_path.write_text(json.dumps(sdk))
        with self.assertRaisesRegex(ValueError, "generation IDs must match"):
            self.collect()

    def test_catalog_binding_rejects_intended_id_absent_from_locked_manifest(self):
        self.bind_catalog(("gemma-4-31b", "missing-generation"))
        with self.assertRaisesRegex(ValueError, "outside the active catalog"):
            self.collect()

    def test_catalog_binding_requires_listed_default_embedding(self):
        sdk_file, sdk = self.bind_catalog(embedding=True)
        with self.assertRaisesRegex(ValueError, "embedding selections must match"):
            self.collect()
        self.data["sdk"] = {"evidence": sdk_file.name, "embeddings": [DEFAULT_EMBEDDING]}
        sdk.update(
            models=[*sdk["models"], DEFAULT_EMBEDDING], routes_checked=6, embeddings_status=200,
            embeddings={DEFAULT_EMBEDDING: {"dimensions": 1024, "unit_norm": True, "batch_order": True}},
            rejected_embedding_ids=sorted((set(EMBEDDING_DIMENSIONS) - {DEFAULT_EMBEDDING}) | {UNKNOWN_EMBEDDING}),
        )
        sdk_file.write_text(json.dumps(sdk))
        self.assertEqual(self.collect()["sdk"]["expected_embeddings"], [DEFAULT_EMBEDDING])

    def test_bound_catalog_requires_per_model_legacy_completions_sse_proof(self):
        sdk_path, sdk = self.bind_catalog()
        sdk["legacy_completions_sse"].pop("inkling-2-mini")
        sdk_path.write_text(json.dumps(sdk))
        with self.assertRaisesRegex(ValueError, "legacy Completions SSE evidence must cover exactly"):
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

        def measure(*_, request_timeout):
            self.assertEqual(request_timeout, 300)
            barrier.wait()
            return {"ttft_seconds": 0.001, "elapsed_seconds": 0.001, "completion_tokens": 1}

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as stdout:
            key = Path(directory) / "key"
            key.write_text("fixture")
            args = ["bench_api", "https://example.invalid", str(key), "--concurrency", "4", "--requests", "4",
                    "--request-timeout", "300"]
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
                            b'data: {"choices":[{"delta":{"content":"  "}}]}\n'
                            b'data: {"choices":[{"delta":{"content":"visible"}}]}\n'
                            b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n'
                            b'data: {"usage":{"prompt_tokens":12,"completion_tokens":4},"timings":{"prompt_per_second":77,"predicted_per_second":9}}\n'
                            b'data: [DONE]\n')
        with patch.object(bench_api, "urlopen", return_value=stream):
            with patch.object(bench_api.time, "monotonic", side_effect=(0, 1, 2, 3, 4)):
                sample = bench_api.measure("https://example.invalid", "fixture", "inkling-2-mini", 0)
        self.assertEqual(sample["prefill_tokens_per_second"], 77)
        self.assertEqual(sample["backend_decode_tokens_per_second"], 9)
        self.assertEqual(sample["first_generated_token_seconds"], 1)
        self.assertEqual(sample["ttft_seconds"], 3)
        self.assertEqual(sample["decode_tokens_per_second"], 1.5)
        self.assertEqual(sample["finish_reason"], "length")

    def test_done_requires_visible_text_finish_reason_and_positive_usage(self):
        for content, finish, usage, message in (
            ("  ", "stop", {"prompt_tokens": 12, "completion_tokens": 1}, "no visible output"),
            ("visible", None, {"prompt_tokens": 12, "completion_tokens": 1}, "no finish reason"),
            ("visible", "stop", None, "no positive token usage"),
            ("visible", "stop", {"prompt_tokens": 0, "completion_tokens": 1}, "no positive token usage"),
        ):
            with self.subTest(message=message, usage=usage):
                events = (
                    {"choices": [{"delta": {"content": content}}]},
                    {"choices": [{"delta": {}, "finish_reason": finish}]},
                    {"usage": usage},
                )
                stream = io.BytesIO(b"".join(f"data: {json.dumps(event)}\n".encode() for event in events)
                                    + b"data: [DONE]\n")
                with patch.object(bench_api, "urlopen", return_value=stream):
                    with self.assertRaisesRegex(bench_api.IncompleteStream, message):
                        bench_api.measure("https://example.invalid", "fixture", "inkling-2-mini", 0)

    def test_reasoning_budget_and_length_exhaustion_go_into_receipt(self):
        stream = io.BytesIO(b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n'
                            b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n'
                            b'data: {"usage":{"completion_tokens":96}}\n'
                            b'data: [DONE]\n')
        with patch.object(bench_api, "urlopen", return_value=stream) as open_request:
            with self.assertRaises(bench_api.IncompleteStream) as captured:
                bench_api.measure("https://example.invalid", "fixture", "inkling-2-mini", 0, reasoning_budget=32)
        self.assertEqual(json.loads(open_request.call_args.args[0].data)["reasoning_budget_tokens"], 32)
        self.assertEqual(captured.exception.finish_reason, "length")
        self.assertEqual(captured.exception.completion_tokens, 96)


if __name__ == "__main__":
    unittest.main()
