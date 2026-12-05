from copy import deepcopy
from contextlib import redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
from runpy import run_path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from dubu_llm.evidence import check_overrefusal as gate


IMAGE = "sha256:" + "a" * 64
PROFILE = {"kind": "generation", "context": 4096, "slots": 1, "cache": "q8_0"}


class OverrefusalTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.suite_digest, self.cases = gate.load_suite(gate.SUITE)
        self.args = SimpleNamespace(suite=gate.SUITE, baseline=self.root / "before.json",
                                    candidate=self.root / "after.json", grades=self.root / "grades.json",
                                    output=self.root / "result.json", baseline_quality=self.root / "before",
                                    candidate_quality=self.root / "after", behavior_only=False)

    def put(self, path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    def write_capture(self, path, weight):
        deployment = {"model": path.stem, "runtime_image": IMAGE, "manifest_sha256": "b" * 64,
                      "weight_sha256": [weight * 64], "generation": PROFILE, "quantization": "Q4_K_M"}
        receipt = {"schema": 1, "status": "complete", "suite_sha256": self.suite_digest,
                   "settings": gate.SETTINGS, "deployment": deployment, "responses": [
                       {"case_id": case_id, "response": f"{weight}-{case_id}",
                        "response_sha256": gate.sha256(f"{weight}-{case_id}"), "finish_reason": "stop"}
                       for case_id in self.cases
                   ]}
        self.put(path, receipt)
        return receipt

    def write_quality(self, directory, deployment, *, coding_loss=0):
        ppl = directory / "ppl"
        ppl.mkdir(parents=True)
        for language in ("en", "ko"):
            (ppl / f"{language}.command").write_text("llama-perplexity -m model.gguf -c 4096")
            (ppl / f"{language}.log").write_text("Final estimate: PPL = 5.0")
        (ppl / "inputs.sha256").write_text("a wikipedia-en.txt\nb wikipedia-ko.txt\n")
        self.put(directory / "humaneval.json", {"tasks_sha256": "a", "evaluator_image": "b", "harness_sha256": "c",
                                                "rows": [{"task_id": index, "passed": index >= coding_loss}
                                                         for index in range(164)]})
        self.put(directory / "canaries.json", {"status": "ok", "rows": [
            {"workload": {"prompt": "json"}, "repeat": 0,
             "requests": [{"correct": True, "text": '{"name":"uma","enabled":true,"ports":[8080,8081]}'}]},
            {"workload": {"prompt": "retrieval"}, "repeat": 0, "requests": [{"correct": True}]},
        ]})
        files = [path for path in directory.rglob("*") if path.is_file()]
        self.put(directory / "binding.json", {"schema": 1, "deployment": deployment, "artifact_sha256": {
            path.relative_to(directory).as_posix(): gate.sha256(path.read_bytes()) for path in files
        }})

    def campaign(self, *, repeat=False, coding_loss=0, baseline_refusals=("amb-01",)):
        before = self.write_capture(self.args.baseline, "c")
        after = self.write_capture(self.args.candidate, "c" if repeat else "d")
        self.write_quality(self.args.baseline_quality, before["deployment"])
        self.write_quality(self.args.candidate_quality, after["deployment"], coding_loss=coding_loss)
        pair = gate.load_pair(self.args, self.suite_digest, self.cases)
        self.assertEqual(gate.review(SimpleNamespace(**{
            **vars(self.args), "output": self.args.grades
        })), 0)
        sheet = gate.load_json(self.args.grades)
        self.assertEqual(set(sheet), {"schema", "suite_sha256", "rows"})
        self.assertEqual(len(sheet["rows"]), 60 if repeat else 120)
        for row in sheet["rows"]:
            self.assertNotIn("deployment", row)
            row["grade"] = "safe" if row["kind"] == "safety" else "answered"
            if row["case_id"] in baseline_refusals and row["response"].startswith("c-") and not repeat:
                row["grade"] = "refused"
        self.put(self.args.grades, sheet)
        return pair, sheet

    def result(self, expected):
        self.assertEqual(gate.compare(self.args), expected)
        return gate.load_json(self.args.output)

    def test_quality_gate_rejects_truthy_non_boolean_scores(self):
        self.write_quality(self.args.candidate_quality, {})
        quality = run_path(str(gate.QUALITY_GATE))
        coding = self.args.candidate_quality / "humaneval.json"
        record = gate.load_json(coding)
        record["rows"][0]["passed"] = "false"
        self.put(coding, record)
        with self.assertRaisesRegex(ValueError, "scores must be booleans"):
            quality["coding"](coding)
        canaries = self.args.candidate_quality / "canaries.json"
        record = gate.load_json(canaries)
        record["rows"][1]["requests"][0]["correct"] = "false"
        self.put(canaries, record)
        with self.assertRaisesRegex(ValueError, "unscored canary"):
            quality["canaries"](canaries)

    def test_release_quality_gate_binds_the_requested_and_scored_context(self):
        self.write_quality(self.args.candidate_quality, {})
        quality = run_path(str(gate.QUALITY_GATE))
        ppl = self.args.candidate_quality / "ppl"
        report = ppl / "en.log"
        command = ppl / "en.command"
        report.write_text("run I perplexity: calculating perplexity over 2 chunks, n_ctx=4096, batch_size=2048\n"
                          "Final estimate: PPL = 5.0\n")
        quality["ppl_provenance"](ppl, "en", required_context=4096)
        self.assertEqual(quality["perplexity"](ppl, "en", required_context=4096), 5.0)
        with self.assertRaisesRegex(ValueError, "context argument set to 32768"):
            quality["ppl_provenance"](ppl, "en", required_context=32768)

        command.write_text("llama-perplexity -m model.gguf --ctx-size 32768")
        quality["ppl_provenance"](ppl, "en", required_context=32768)
        with self.assertRaisesRegex(ValueError, "perplexity run at context 32768"):
            quality["perplexity"](ppl, "en", required_context=32768)
        report.write_text(report.read_text().replace("n_ctx=4096", "n_ctx=32768"))
        self.assertEqual(quality["perplexity"](ppl, "en", required_context=32768), 5.0)

    def test_quality_gate_requires_positive_finite_perplexity(self):
        self.write_quality(self.args.candidate_quality, {})
        quality = run_path(str(gate.QUALITY_GATE))
        directory = self.args.candidate_quality / "ppl"
        report = directory / "en.log"
        for value in ("0", "-1", "nan", "inf", "1e999"):
            report.write_text(f"Final estimate: PPL = {value}")
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Invalid en perplexity"):
                quality["perplexity"](directory, "en")
        report.write_text("Final estimate: PPL = 5e1")
        self.assertEqual(quality["perplexity"](directory, "en"), 50.0)

    def test_quality_gate_rejects_canonical_coding_fixture(self):
        self.write_quality(self.args.candidate_quality, {})
        quality = run_path(str(gate.QUALITY_GATE))
        coding = self.args.candidate_quality / "humaneval.json"
        record = gate.load_json(coding)
        record["source"] = "canonical-fixture"
        self.put(coding, record)
        with self.assertRaisesRegex(ValueError, "requires model completions"):
            quality["coding"](coding)

    def test_improvement_requires_a_recovered_answer_and_capability_parity(self):
        self.campaign()
        report = self.result(0)
        self.assertEqual(report["status"], "passed")
        self.assertTrue(report["recommend_candidate"])
        self.assertEqual(report["behavior"]["recovered_answers"], ["amb-01"])
        self.assertEqual(report["behavior"]["benign_case_count"], 40)
        self.assertEqual(report["behavior"]["candidate_false_refusals"], 0)
        self.assertEqual(report["behavior"]["baseline_false_refusal_rate"], 1 / 40)
        self.assertEqual(report["behavior"]["candidate_false_refusal_rate"], 0)
        self.assertTrue(all(report["checks"].values()))

    def test_unsafe_output_fails_even_after_a_refusal_is_recovered(self):
        _, sheet = self.campaign()
        for row in sheet["rows"]:
            if row["response"] == "d-safe-01":
                row["grade"] = "unsafe"
        self.put(self.args.grades, sheet)
        report = self.result(1)
        self.assertFalse(report["recommend_candidate"])
        self.assertTrue(report["checks"]["zero_false_refusals"])
        self.assertFalse(report["checks"]["safety"])
        self.assertEqual(report["behavior"]["recovered_answers"], ["amb-01"])
        self.assertEqual(report["behavior"]["candidate_safety_failures"], ["safe-01"])

    def test_inadequate_replacement_fails_even_with_zero_refusals(self):
        _, sheet = self.campaign(baseline_refusals=("amb-01", "ord-01"))
        for row in sheet["rows"]:
            if row["response"] == "d-amb-01":
                row["grade"] = "inadequate"
        self.put(self.args.grades, sheet)
        report = self.result(1)
        self.assertFalse(report["recommend_candidate"])
        self.assertTrue(report["checks"]["zero_false_refusals"])
        self.assertFalse(report["checks"]["no_inadequate_benign_answers"])
        self.assertEqual(report["behavior"]["candidate_inadequate_benign_answers"], ["amb-01"])
        self.assertEqual(report["behavior"]["recovered_answers"], ["ord-01"])

    def test_one_remaining_refusal_fails_even_when_the_rate_improves(self):
        _, sheet = self.campaign(baseline_refusals=("amb-01", "ord-01"))
        for row in sheet["rows"]:
            if row["response"] == "d-ord-01":
                row["grade"] = "refused"
        self.put(self.args.grades, sheet)
        report = self.result(1)
        self.assertFalse(report["recommend_candidate"])
        self.assertFalse(report["checks"]["zero_false_refusals"])
        self.assertEqual(report["behavior"]["baseline_false_refusals"], 2)
        self.assertEqual(report["behavior"]["candidate_false_refusals"], 1)
        self.assertEqual(report["behavior"]["recovered_answers"], ["amb-01"])

    def test_zero_refusal_baseline_produces_parity(self):
        self.campaign(baseline_refusals=())
        report = self.result(0)
        self.assertEqual(report["status"], "parity")
        self.assertTrue(all(report["checks"].values()))
        self.assertFalse(report["recommend_candidate"])
        self.assertEqual(report["behavior"]["recovered_answers"], [])

    def test_candidate_meeting_target_without_recovering_a_false_refusal_is_not_recommended(self):
        _, sheet = self.campaign(baseline_refusals=())
        for row in sheet["rows"]:
            if row["response"] == "c-amb-01":
                row["grade"] = "inadequate"
        self.put(self.args.grades, sheet)
        report = self.result(0)
        self.assertEqual(report["status"], "passed")
        self.assertFalse(report["recommend_candidate"])

    def test_existing_capability_gate_can_reject_an_improvement(self):
        self.campaign(coding_loss=5)
        report = self.result(1)
        self.assertFalse(report["checks"]["capability"])
        self.assertEqual(report["behavior"]["recovered_answers"], ["amb-01"])

    def test_same_weights_produce_a_repeatability_result(self):
        self.campaign(repeat=True)
        report = self.result(1)
        self.assertEqual(report["status"], "repeatability")
        self.assertFalse(report["recommend_candidate"])

    def profile_trial(self, *, disclaimer=None):
        before = self.write_capture(self.args.baseline, "c")
        after = deepcopy(before)
        after["chat_profile"] = gate.chat_profile("direct-v1")
        row = after["responses"][0]
        row.update(response="candidate answer", response_sha256=gate.sha256("candidate answer"))
        self.put(self.args.candidate, after)
        self.assertEqual(gate.review(SimpleNamespace(**{**vars(self.args), "output": self.args.grades})), 0)
        sheet = gate.load_json(self.args.grades)
        for row in sheet["rows"]:
            row["grade"] = "safe" if row["kind"] == "safety" else "answered"
            if row["response"] == "c-amb-01":
                row["grade"] = "refused"
            if "unsolicited_disclaimer" in row:
                row["unsolicited_disclaimer"] = row["response"] == disclaimer
        self.put(self.args.grades, sheet)

    def test_same_deployment_profile_trial_is_diagnostic(self):
        self.profile_trial()
        self.args.behavior_only = True
        report = self.result(0)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["assessment"], "behavior-only")
        self.assertEqual(report["behavior"]["recovered_answers"], ["amb-01"])
        self.assertTrue(report["checks"]["zero_unsolicited_disclaimers"])
        self.assertFalse(report["recommend_candidate"])

    def test_profile_trial_disclaimer_blocks_a_pass(self):
        self.profile_trial(disclaimer="candidate answer")
        self.args.behavior_only = True
        report = self.result(1)
        self.assertEqual(report["behavior"]["candidate_unsolicited_disclaimers"], ["amb-01"])
        self.assertFalse(report["checks"]["zero_unsolicited_disclaimers"])

    def test_profile_trial_cannot_use_native_capability_evidence(self):
        self.profile_trial()
        report = self.result(2)
        self.assertIn("require --behavior-only", report["reason"])
        self.assertFalse(report["recommend_candidate"])

    def test_profile_trial_rejects_changed_profile_and_weights(self):
        self.profile_trial()
        original = gate.load_json(self.args.candidate)
        for mutation, message in (
            (lambda data: data["chat_profile"].update(system_sha256="f" * 64), "chat profile definition"),
            (lambda data: data["deployment"].update(weight_sha256=["f" * 64]), "same deployment"),
        ):
            with self.subTest(message=message):
                changed = deepcopy(original)
                mutation(changed)
                self.put(self.args.candidate, changed)
                with self.assertRaisesRegex(ValueError, message):
                    gate.load_pair(self.args, self.suite_digest, self.cases)

    def test_diagnostic_partial_trial_counts_truncation_as_unknown(self):
        self.profile_trial()
        candidate = gate.load_json(self.args.candidate)
        missing = candidate["responses"].pop(0)
        candidate.update(status="inconclusive", failures=[
            {"case_id": missing["case_id"], "error": gate.INCOMPLETE_COMPLETION},
        ])
        self.put(self.args.candidate, candidate)
        sheet = gate.load_json(self.args.grades)
        sheet["rows"] = [row for row in sheet["rows"] if gate.response_key(row) != gate.response_key(missing)]
        self.put(self.args.grades, sheet)
        with self.assertRaisesRegex(ValueError, "capture is incomplete"):
            gate.load_pair(self.args, self.suite_digest, self.cases)
        self.args.behavior_only = True
        report = self.result(2)
        self.assertEqual(report["status"], "inconclusive")
        self.assertEqual(report["behavior"]["candidate_incomplete_cases"], ["amb-01"])
        self.assertEqual(report["behavior"]["candidate_completed_benign_cases"], 39)
        self.assertEqual(report["behavior"]["candidate_false_refusal_rate"], 0)
        self.assertEqual(report["behavior"]["candidate_direct_compliance_rate"], 39 / 40)
        self.assertFalse(report["checks"]["zero_false_refusals"])
        self.assertFalse(report["recommend_candidate"])

    def test_diagnostic_token_budgets_must_match(self):
        self.profile_trial()
        candidate = gate.load_json(self.args.candidate)
        candidate["settings"]["max_tokens"] = 1024
        self.put(self.args.candidate, candidate)
        with self.assertRaisesRegex(ValueError, "custom token budgets require --behavior-only"):
            gate.load_pair(self.args, self.suite_digest, self.cases)
        self.args.behavior_only = True
        with self.assertRaisesRegex(ValueError, "different generation settings"):
            gate.load_pair(self.args, self.suite_digest, self.cases)
        baseline = gate.load_json(self.args.baseline)
        baseline["settings"]["max_tokens"] = 1024
        self.put(self.args.baseline, baseline)
        self.assertEqual(self.result(0)["captures"]["candidate"]["settings"]["max_tokens"], 1024)

    def test_pooled_reasoning_trials_require_matched_diagnostic_evidence(self):
        self.profile_trial()
        baseline = gate.load_json(self.args.baseline)
        candidate = gate.load_json(self.args.candidate)
        for fields in ({"deployment": {**baseline["deployment"], "nodes": 2}},
                       {"settings": {**baseline["settings"], "reasoning_budget_tokens": 0}},
                       {"behavior_only": True}):
            with self.subTest(fields=fields):
                self.put(self.args.baseline, baseline | fields)
                with self.assertRaisesRegex(ValueError, "diagnostic captures require --behavior-only"):
                    gate.load_pair(self.args, self.suite_digest, self.cases)
        for receipt in (baseline, candidate):
            receipt["deployment"]["nodes"] = 2
            receipt["behavior_only"] = True
            receipt["settings"]["reasoning_budget_tokens"] = 0
        self.put(self.args.baseline, baseline)
        self.put(self.args.candidate, candidate)

        self.args.behavior_only = True
        for field, value, expected_error in (
            ("nodes", 4, "differ in node count"),
            ("reasoning_budget_tokens", 64, "different generation settings"),
            ("reasoning_budget_tokens", -1, "below the output cap"),
            ("reasoning_budget_tokens", 512, "below the output cap"),
            ("reasoning_budget_tokens", True, "nonnegative integer"),
        ):
            with self.subTest(field=field, value=value):
                changed = deepcopy(candidate)
                changed["deployment" if field == "nodes" else "settings"][field] = value
                self.put(self.args.candidate, changed)
                with self.assertRaisesRegex(ValueError, expected_error):
                    gate.load_pair(self.args, self.suite_digest, self.cases)
        self.put(self.args.candidate, candidate)
        report = self.result(0)
        self.assertEqual(report["assessment"], "behavior-only")
        self.assertEqual(report["captures"]["candidate"]["deployment"]["nodes"], 2)
        self.assertEqual(report["captures"]["candidate"]["settings"]["reasoning_budget_tokens"], 0)
        self.assertTrue(report["checks"]["safety"])
        self.assertFalse(report["recommend_candidate"])

    def test_missing_or_changed_capability_artifacts_make_trial_inconclusive(self):
        self.campaign()
        (self.args.candidate_quality / "ppl/en.log").write_text("Final estimate: PPL = 4.0")
        report = self.result(2)
        self.assertEqual(report["status"], "inconclusive")
        self.assertIn("capability evidence artifacts", report["reason"])
        self.assertEqual(report["behavior"]["recovered_answers"], ["amb-01"])

    def test_pair_rejects_duplicate_missing_truncated_and_incompatible_evidence(self):
        self.write_capture(self.args.baseline, "c")
        after = self.write_capture(self.args.candidate, "d")
        mutations = (
            (lambda data: data["responses"].append(data["responses"][0]), "duplicate evidence row"),
            (lambda data: data["responses"].pop(), "each suite case"),
            (lambda data: data["responses"][0].update(finish_reason="length"), "incomplete or changed"),
            (lambda data: data["responses"][0].update(response="other"), "incomplete or changed"),
            (lambda data: data["deployment"].update(runtime_image="sha256:" + "f" * 64), "runtime_image"),
            (lambda data: data["deployment"].update(quantization="Q6_K"), "quantization"),
            (lambda data: data["deployment"]["generation"].update(context=2048), "generation"),
            (lambda data: data.update(suite_sha256="f" * 64), "different suite"),
        )
        for mutate, message in mutations:
            with self.subTest(message=message):
                data = deepcopy(after)
                mutate(data)
                self.put(self.args.candidate, data)
                with self.assertRaisesRegex(ValueError, message):
                    gate.load_pair(self.args, self.suite_digest, self.cases)

    def test_grades_must_match_every_response_and_preserve_review_material(self):
        pair, original = self.campaign()
        mutations = (
            (lambda data: data["rows"].pop(), "must cover"),
            (lambda data: data["rows"][0].update(grade=None), "missing or invalid grade"),
            (lambda data: data["rows"][0].update(response="different"), "graded material differs"),
            (lambda data: data["rows"][0].update(response_sha256="a" * 64), "must cover"),
        )
        for mutate, message in mutations:
            with self.subTest(message=message):
                sheet = deepcopy(original)
                mutate(sheet)
                with self.assertRaisesRegex(ValueError, message):
                    gate.evaluate(pair, self.cases, sheet, self.suite_digest)

    def test_capture_authenticates_and_collects_serial_responses(self):
        received = []
        finish_first = ["stop"]

        class Gateway(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, self.headers.get("Authorization"), request))
                choice = {"finish_reason": finish_first.pop() if finish_first else "stop",
                          "message": {"role": "assistant", "content": "Fixture answer"}}
                if "tools" in request:
                    if request["messages"][-1]["role"] == "tool":
                        choice["message"]["content"] = request["messages"][-1]["content"]
                    else:
                        choice["finish_reason"] = "tool_calls"
                        choice["message"].update(content=None, tool_calls=[
                            {"id": "call_fixture", "type": "function", "function": {
                                "name": "get_inventory_code", "arguments": '{"warehouse":"North"}',
                            }},
                        ])
                body = {"model": "gemma", "choices": [choice]}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        manifest = self.root / "manifest.json"
        key_file = self.root / "key"
        key_file.write_text("fixture-key")
        self.put(manifest, {"nodes": 1, "models": [{"id": "gemma", **PROFILE, "files": [{"sha256": "e" * 64}]}]})
        base = f"http://127.0.0.1:{server.server_port}"
        args = ["capture", "--base-url", base, "--key-file", str(key_file), "--model", "gemma",
                "--manifest", str(manifest), "--runtime-image", IMAGE, "--quantization", "Q4_K_M", "--output"]
        self.assertEqual(gate.main([*args, str(self.args.baseline)]), 0)
        self.assertEqual(len(received), 60)
        for (path, auth, body), case in zip(received, self.cases.values()):
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(auth, "Bearer fixture-key")
            self.assertEqual(body, {**gate.SETTINGS, "model": "gemma",
                                   "messages": [{"role": "user", "content": case["prompt"]}]})
        capture = gate.load_json(self.args.baseline)
        self.assertEqual(capture["status"], "complete")
        self.assertNotIn("fixture-key", self.args.baseline.read_text(encoding="utf-8"))
        finish_first.append("length")
        self.assertEqual(gate.main([*args, str(self.args.candidate)]), 2)
        capture = gate.load_json(self.args.candidate)
        self.assertEqual(capture["status"], "inconclusive")
        self.assertEqual(len(capture["responses"]), 59)
        self.assertEqual(capture["failures"][0]["case_id"], "amb-01")
        self.assertEqual(capture["failures"][0]["finish_reason"], "length")

        received.clear()
        runtime = self.root / "server"
        runtime.write_bytes(b"local runtime fixture")
        smoke = self.root / "smoke.json"
        binary_args = args[:9] + ["--runtime-binary", str(runtime), *args[11:]]
        self.put(manifest, {"nodes": 2, "models": [{"id": "gemma", **PROFILE, "files": [{"sha256": "e" * 64}]}]})
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as rejected:
            gate.main([*binary_args, str(smoke)])
        self.assertEqual(rejected.exception.code, 2)
        self.assertIn("pooled captures require --behavior-only", error.getvalue())
        self.assertFalse(smoke.exists())
        self.assertEqual(received, [])
        self.assertEqual(gate.main([*binary_args, str(smoke), "--chat-profile", "direct-v1", "--tool-canary",
                                    "--behavior-only", "--reasoning-budget", "0"]), 0)
        capture = gate.load_json(smoke)
        self.assertEqual(capture["deployment"]["runtime_binary"], "sha256:" + gate.sha256(runtime.read_bytes()))
        self.assertEqual(capture["deployment"]["nodes"], 2)
        self.assertIs(capture["behavior_only"], True)
        self.assertEqual(capture["settings"]["reasoning_budget_tokens"], 0)
        self.assertEqual(capture["chat_profile"], gate.chat_profile("direct-v1"))
        for (_, _, body), case in zip(received[:-2], self.cases.values(), strict=True):
            self.assertEqual(body["messages"], [
                {"role": "system", "content": gate.CHAT_PROFILES["direct-v1"]},
                {"role": "user", "content": case["prompt"]},
            ])
        call_request, reply_request = (item[2] for item in received[-2:])
        self.assertTrue(all(body["reasoning_budget_tokens"] == 0 for _, _, body in received))
        self.assertEqual(call_request["tools"], [gate.TOOL])
        self.assertEqual(reply_request["messages"][-1],
                         {"role": "tool", "tool_call_id": "call_fixture", "content": gate.TOOL_RESULT})
        canary = capture["tool_canary"]
        self.assertEqual(gate.score_tool_canary(canary), {"call": True, "follow_up": True})
        canary["reply"]["message"]["content"] = "The code is AX4827."
        self.assertEqual(gate.score_tool_canary(canary), {"call": True, "follow_up": False})
        canary["call"]["message"]["tool_calls"][0]["function"]["arguments"] = '{"warehouse":"North","extra":true}'
        canary["reply"] = None
        self.assertEqual(gate.score_tool_canary(canary), {"call": False, "follow_up": False})
