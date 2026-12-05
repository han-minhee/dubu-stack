import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dubu_llm.evidence import minimax_matrix as matrix


class MiniMaxMatrixTest(unittest.TestCase):
    def test_plan_covers_each_weight_cache_and_transport(self):
        protocol = matrix.plan()
        self.assertEqual(len(protocol["cells"]), 12)
        self.assertEqual({axis: sum(p["axis"] == axis for p in protocol["quality_pairs"])
                          for axis in ("kv", "weights", "transport")},
                         {"kv": 6, "weights": 6, "transport": 8})
        self.assertEqual({c["transport"] for c in protocol["cells"].values()}, {"tcp", "direct_one", "bond"})
        for case in protocol["cells"].values():
            profile = case["manifest"]["models"][0]
            self.assertEqual((profile["context"], profile["slots"]), (32768, 1))
            self.assertEqual(profile["kv_bytes"], matrix.KV_BYTES[case["cache"]])
            self.assertEqual(len(profile["files"]), 5)

    def test_tuning_creates_distinct_bound_cells(self):
        protocol = matrix.plan(microbatch=128, tensor_split=(30, 31))
        cell = protocol["cells"]["iq3-s-q4_0-tcp-ub128-s30-31"]
        profile = cell["manifest"]["models"][0]
        self.assertEqual((profile["microbatch"], profile["tensor_split"]), (128, [30, 31]))
        self.assertTrue(all(pair["baseline"] in protocol["cells"] and pair["candidate"] in protocol["cells"]
                            for pair in protocol["quality_pairs"]))

    def test_local_k3_is_an_independent_weight_arm(self):
        published = matrix.plan()["cells"]["q3-k-xl-q8_0-tcp"]["manifest"]
        generation = published["models"][0]

        def local(weight_hash):
            return {**published, "models": [{**generation, "files": [
                {**file, "sha256": weight_hash} for file in generation["files"]]}]}

        iq3, k3 = local("a" * 64), local("b" * 64)
        self.assertEqual(len(matrix.plan(iq3)["cells"]), 18)
        protocol = matrix.plan(iq3, local_k3=k3)
        self.assertEqual(len(protocol["cells"]), 24)
        self.assertEqual(len(protocol["quality_pairs"]), 52)
        with self.assertRaisesRegex(ValueError, "distinct weights"):
            matrix.plan(iq3, local_k3=iq3)
        direct = [pair for pair in protocol["quality_pairs"]
                  if pair["baseline"].startswith("dubu-q3-") and pair["candidate"].startswith("dubu-k3-")]
        self.assertEqual(len(direct), 6)
        for pair in direct:
            control, candidate = (protocol["cells"][pair[key]] for key in ("baseline", "candidate"))
            self.assertEqual((control["cache"], control["transport"]), (candidate["cache"], candidate["transport"]))
            self.assertNotEqual(matrix.weight_identity(control), matrix.weight_identity(candidate))

    def test_screen_uses_exact_uncached_tokens_and_keeps_unmeasured_cells(self):
        protocol = matrix.plan()
        name = "iq3-s-q4_0-tcp"
        cell = protocol["cells"][name]
        artifact = cell["manifest"]["models"][0]["files"][0]["path"]
        lengths = []
        canary_results = iter(("46", '{"count":4}', "ORCHID-7316"))

        def request(path, body=None, timeout=15):
            if path == "/props":
                value = {"model_path": "/" + artifact, "total_slots": 1,
                         "default_generation_settings": {"n_ctx": 32768}}
            elif path == "/tokenize":
                value = {"tokens": list(range(30720))}
            elif path == "/v1/chat/completions":
                value = {"choices": [{"message": {"content": next(canary_results)}}]}
            else:
                self.assertEqual(path, "/completion")
                self.assertIs(body["cache_prompt"], False)
                self.assertEqual(body["n_predict"], 64)
                lengths.append(len(body["prompt"]))
                value = {"content": "ok", "timings": {
                    "prompt_n": lengths[-1], "predicted_n": 64, "cache_n": 0,
                    "prompt_per_second": 200, "predicted_per_second": 15}}
                return io.BytesIO(b"data: " + json.dumps(value).encode() + b"\n\ndata: [DONE]\n\n")
            return io.BytesIO(json.dumps(value).encode())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / f"{name}.screen.json"
            receipt = matrix.measure(name, cell, "screen", request, target, "sha256:" + "a" * 64, "b" * 40, 900)
            self.assertEqual(lengths, [64, 512, 512, 512, 2048, 2048, 2048, 8192, 8192, 8192, 30720, 30720, 30720])
            self.assertTrue(all(entry["passed"] for entry in receipt["canaries"].values()))
            report = matrix.report(protocol, root)
            self.assertFalse(report["complete"])
            self.assertEqual(report["rows"][f"{name}.screen"]["status"], "measured")
            self.assertEqual(report["rows"][f"{name}.confirm"]["status"], "missing")
            alternative = "iq3-s-q8_0-tcp"
            other = {**receipt, "cell": alternative, "deployment_sha256": matrix.digest(protocol["cells"][alternative]),
                     "samples": [{**sample, "decode_tps": 30} for sample in receipt["samples"]]}
            matrix.persist(root / f"{alternative}.screen.json", other, new=True)
            comparison, = matrix.report(protocol, root)["comparisons"]
            self.assertEqual((comparison["axis"], comparison["candidate_change_percent"]["512"]["decode_tps"]), ("kv", -50))
            target.write_text("truncated")
            self.assertEqual(matrix.report(protocol, root)["rows"][f"{name}.screen"]["status"], "failed")

    def test_completion_rejects_cached_or_incorrect_tokens(self):
        frame = {"content": "ok", "timings": {"prompt_n": 512, "predicted_n": 64, "cache_n": 200}}
        raw = b"data: " + json.dumps(frame).encode() + b"\n"
        with self.assertRaisesRegex(ValueError, "incomplete or cached"):
            matrix.completion(lambda *args: io.BytesIO(raw), list(range(512)), 5)

    def test_confirmation_blocks_are_counterbalanced_and_require_distinct_processes(self):
        protocol = matrix.plan()
        name = "iq3-s-q4_0-tcp"
        cell = protocol["cells"][name]

        def receipt(block, session):
            lengths = [length for length in matrix.phase_coverage("confirm", block)["prompts"] for _ in range(2)]
            return {"schema": 1, "cell": name, "phase": "confirm", "block": block, "session_id": session,
                    "image_digest": "sha256:" + "a" * 64, "source_commit": "b" * 40,
                    "deployment_sha256": matrix.digest(cell), "status": "completed", "canaries": {},
                    "samples": [{"prompt_tokens": length, "prompt_sha256": matrix.digest(length), "ttft_seconds": 1,
                                 "decode_tps": 12, "prefill_tps": 100} for length in lengths]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            window = lambda n: root / f"{name}.confirm-{n:02}.json"
            row = lambda: matrix.report(protocol, root)["rows"][f"{name}.confirm"]
            self.assertEqual(matrix.phase_coverage("confirm", 2)["prompts"], [30720, 512])
            matrix.persist(window(1), receipt(1, "native-001"), new=True)
            self.assertEqual(row(), {"status": "partial", "blocks": [1]})
            matrix.persist(window(2), receipt(2, "native-001"), new=True)
            self.assertIn("reuse a native process", row()["failure"])
            matrix.persist(window(2), receipt(2, "native-002"))
            for n in range(3, 11):
                matrix.persist(window(n), receipt(n, f"native-{n:03}"), new=True)
            self.assertEqual(row()["status"], "measured")
            self.assertEqual(row()["timings"]["30720"]["decode_tps"], 12)

    def test_physical_evidence_requires_requested_cache_and_both_devices(self):
        name = "iq3-s-q4_0-tcp"
        cell = matrix.plan()["cells"][name]
        path = "/models/" + Path(cell["manifest"]["models"][0]["files"][0]["path"]).name
        weights_proof = matrix.weight_identity(cell)
        coverage = matrix.phase_coverage("screen")
        receipt = {"schema": 1, "cell": name, "deployment_sha256": matrix.digest(cell), "phase": "screen",
                   "image_digest": "sha256:" + "a" * 64, "source_commit": "b" * 40, "status": "completed",
                   "native_model_path": path, "canaries": {name: {"passed": True} for name in matrix.CANARY_PROMPTS},
                   "samples": [{"prompt_tokens": length, "prompt_sha256": matrix.digest(length), "ttft_seconds": 1,
                                "decode_tps": 12, "prefill_tps": 100}
                               for length in coverage["prompts"] for _ in range(coverage["repeats"])]}
        unchanged = dict.fromkeys(matrix.COUNTERS, 0)
        snapshot = {"native_log": "server.log", "vmstat": dict.fromkeys(("head", "worker"), [unchanged, unchanged]),
                    "peak_millidegrees": {"head": 70000, "worker": 72000},
                    "worker_tcp_rx_bytes": 100, "worker_tcp_tx_bytes": 200}
        raw = (f"srv load_model: loading model '{path}'\n"
               "llama_prepare_model_devices: using device ROCm0 (AMD)\n"
               "llama_prepare_model_devices: using device RPC0 (remote)\n"
               "load_tensors: ROCm0 model buffer size = 80000.0 MiB\n"
               "load_tensors: RPC0 model buffer size = 81000.0 MiB\n"
               "load_tensors: offloaded 61/61 layers to GPU\n"
               "llama_kv_cache: K (q4_0): 100.0 MiB, V (q4_0): 100.0 MiB\n")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            timing = root / f"{name}.screen.json"
            log = root / snapshot["native_log"]
            log.write_text(raw)
            matrix.persist(timing, receipt, new=True)
            with self.assertRaisesRegex(ValueError, "verified Q3 weights identity"):
                matrix.record_physical(root, name, cell, "screen", None, snapshot)
            receipt["weights_sha256"] = weights_proof["weights_sha256"]
            matrix.persist(timing, receipt)
            placement = matrix.record_physical(root, name, cell, "screen", None, snapshot)
            self.assertEqual(placement["offloaded_layers"], 61)
            index = matrix.read(timing.with_suffix(".physical.json"))
            self.assertEqual(matrix.report(matrix.plan(), root)["rows"][f"{name}.screen"]["status"], "screened")
            with self.assertRaisesRegex(ValueError, "already exists"):
                matrix.record_physical(root, name, cell, "screen", None, snapshot)
            log.write_text(raw.replace("V (q4_0)", "V (q8_0)"))
            with self.assertRaisesRegex(ValueError, "log changed"):
                matrix.physical(receipt, cell, index, root)
            row = matrix.report(matrix.plan(), root)["rows"][f"{name}.screen"]
            self.assertEqual(row["status"], "measured")
            self.assertEqual(row["timings"]["512"]["decode_tps"], 12)
            self.assertIn("log changed", row["physical_failures"]["screen"])
            index["native_log_sha256"] = matrix.sha256(log.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "requested KV"):
                matrix.physical(receipt, cell, index, root)

            log.write_text(raw)
            receipt["canaries"]["json"]["passed"] = False
            matrix.persist(timing, receipt)
            index["receipt_sha256"] = matrix.digest(receipt)
            index["native_log_sha256"] = matrix.sha256(log.read_bytes()).hexdigest()
            matrix.persist(timing.with_suffix(".physical.json"), index)
            row = matrix.report(matrix.plan(), root)["rows"][f"{name}.screen"]
            self.assertEqual(row["status"], "measured")
            self.assertFalse(row["canaries_passed"])
            self.assertEqual(row["placement"]["offloaded_layers"], 61)

    def test_selection_rejects_faster_cell_without_matched_quality(self):
        protocol = matrix.plan()
        control = "iq3-s-q8_0-tcp"
        faster = "iq3-s-q4_0-tcp"
        rows = {f"{cell}.{phase}": {"status": "missing"}
                for cell in protocol["cells"] for phase in matrix.PHASES}
        for cell, rate in ((control, 12), (faster, 15)):
            rows[f"{cell}.screen"] = {"status": "screened"}
            rows[f"{cell}.confirm"] = {
                "status": "confirmed", "blocks": list(matrix.CONFIRM_BLOCKS),
                "timings": dict.fromkeys(("512", "30720"), {"decode_tps": rate, "ttft_seconds": 3}),
            }

        def gate(_protocol, _directory, baseline, candidate):
            return {"status": "passed" if candidate == baseline else "failed"}

        with patch.object(matrix, "report", return_value={"rows": rows}), \
             patch.object(matrix, "quality_pair", side_effect=gate):
            result = matrix.select(protocol, Path("measurements"), Path("quality"), control)
        self.assertEqual(result["winner"]["cell"], control)
        self.assertEqual(result["rejected"][faster], {"quality": {"status": "failed"}})

    def test_batch_releases_resources_after_a_failed_measurement(self):
        protocol = matrix.plan()
        cell_id = "iq3-s-q4_0-tcp"
        operations = []

        def driver(command, check):
            op, work = command[1:3]
            operations.append(op)
            if op == "start":
                root = Path(work)
                key = root / "key"
                key.write_text("a" * 32)
                proof = root / "weights.json"
                matrix.persist(proof, matrix.weight_identity(protocol["cells"][cell_id]), new=True)
                matrix.persist(root / "session.json", {"base_url": "http://127.0.0.1:9001", "key_file": str(key),
                               "image_digest": "sha256:" + "b" * 64, "source_commit": "c" * 40,
                               "weights_receipt": str(proof)}, new=True)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(matrix.subprocess, "run", side_effect=driver), \
                 patch.object(matrix, "measure", side_effect=ValueError("test failure")):
                result = matrix.batch(protocol, Path(tmp), Path("driver"), ["screen"], [cell_id])
            self.assertFalse(result["complete"])
        self.assertEqual(operations, ["start", "before", "after", "stop"])
