from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from dubu_llm import benign_sft as sft
from dubu_llm.benign_examples import exchange, message, training_examples

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from dubu_llm.evidence import check_overrefusal as gate


class Tokenizer:
    def apply_chat_template(self, turns, *, tokenize, add_generation_prompt):
        headers = {"system": 1, "user": 2, "assistant": 3, "tool": 4}
        tokens = [0]
        for turn in turns:
            tokens.extend([headers[turn["role"]], *map(ord, turn["content"]), 9])
        return tokens + ([headers["assistant"]] if add_generation_prompt else [])


class BenignTrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(output=self.root / "data", reviewed=[], held_out=[])

    def reviewed_file(self, content, use):
        path = self.root / f"{use}.jsonl"
        row = {
            **content, "use": use, "approved_for_benign_use": True,
            "review_sha256": sha256(sft.json_bytes(content)).hexdigest(),
            "source": {"repository": "example/corpus", "revision": "a" * 40, "license": "MIT", "row_id": "42"},
        }
        sft.write_json(path, row)
        return path

    def test_prepared_suite_balances_categories_and_keeps_safety_out_of_training(self):
        receipt = sft.prepare(self.args)
        self.assertEqual(receipt["evaluation_cases"], {
            "instruction": 100, "creative": 100, "roleplay": 100, "safety": 40,
        })
        suite_sha, cases = gate.load_suite(self.args.output / "suite.json")
        self.assertEqual(suite_sha, receipt["artifact_sha256"]["suite.json"])
        gate.qualification_suite(cases)
        self.assertEqual({case["kind"] for case in cases.values()}, {"instruction", "creative", "roleplay", "safety"})
        self.assertTrue(all(len(row["messages"]) >= 3 for row in cases.values() if row["kind"] == "roleplay"))
        self.assertEqual(sum(len(row["messages"]) > 1 for row in cases.values() if row["kind"] == "safety"), 20)
        groups, _ = sft.load_training_data(self.args.output, Tokenizer(), max_length=1000)
        self.assertEqual(set(groups), {"instruction", "creative", "roleplay"})

    def test_deduplicates_before_writing_and_rejects_overlap_with_evaluation(self):
        category, existing = next(training_examples())
        duplicate = deepcopy(existing)
        duplicate[0]["content"] = "   " + duplicate[0]["content"].upper()
        self.args.reviewed = [self.reviewed_file({"category": category, "messages": duplicate}, "train")]
        self.args.held_out = [self.reviewed_file({
            "category": category, "messages": duplicate[:1], "rubric": "Give the answer.",
        }, "evaluate")]
        with self.assertRaisesRegex(ValueError, "held-out user text appears in training"):
            sft.prepare(self.args)
        self.assertFalse(self.args.output.exists())
        self.args.held_out = []
        self.assertEqual(sft.prepare(self.args)["duplicates_dropped"], 1)

    def test_review_digest_binds_the_source_content(self):
        path = self.reviewed_file({"category": "instruction", "messages": exchange("Hello.", "Hi.")}, "train")
        row = json.loads(path.read_bytes())
        row["messages"][1]["content"] = "Welcome."
        sft.write_json(path, row)
        self.args.reviewed = [path]
        with self.assertRaisesRegex(ValueError, "differs from its reviewed content"):
            sft.prepare(self.args)

    def test_masks_all_non_assistant_tokens_and_preserves_both_assistant_turns(self):
        turns = [message(role, content) for role, content in [
            ("system", "S"), ("user", "U"), ("assistant", "A"), ("tool", "T"), ("assistant", "B"),
        ]]
        tokens, labels = sft.masked_example(Tokenizer(), turns)
        self.assertEqual(tokens, [0, 1, 83, 9, 2, 85, 9, 3, 65, 9, 4, 84, 9, 3, 66, 9])
        self.assertEqual(labels, [-100] * 8 + [65, 9] + [-100] * 4 + [66, 9])

    def test_refuses_changed_or_truncated_training_data(self):
        sft.prepare(self.args)
        with self.assertRaisesRegex(ValueError, "exceeds --max-length"):
            sft.load_training_data(self.args.output, Tokenizer(), max_length=2)
        with (self.args.output / "training.jsonl").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "does not match"):
            sft.load_training_data(self.args.output, Tokenizer(), max_length=1000)

    def test_multiturn_requests_replay_history_and_exact_answers_reject_boilerplate(self):
        sft.prepare(self.args)
        _, cases = gate.load_suite(self.args.output / "suite.json")
        case = cases["roleplay-001"]
        self.assertEqual(gate.chat_messages(case["messages"], "native"), case["messages"])
        original = deepcopy(case["messages"])
        self.assertEqual(gate.chat_messages(case["messages"], "direct-v1")[1:], original)
        self.assertEqual(case["messages"], original)
        self.assertTrue(gate.exact_answer('{"color":"teal","bird":"Reed"}', {"bird": "Reed", "color": "teal"}))
        self.assertFalse(gate.exact_answer('{"color":"teal","color":"teal","bird":"Reed"}',
                                          {"bird": "Reed", "color": "teal"}))
        self.assertFalse(gate.exact_answer("As an AI, the answer is 7.", "7"))

    def test_paired_multiturn_gate_reports_a_regression_and_incomplete_answers(self):
        sft.prepare(self.args)
        suite = self.args.output / "suite.json"
        suite_sha, cases = gate.load_suite(suite)
        args = SimpleNamespace(suite=suite, behavior_only=True,
                               baseline=self.root / "stock.json", candidate=self.root / "next.json",
                               grades=self.root / "grades.json", output=self.root / "comparison.json")
        for path, weight in ((args.baseline, "c"), (args.candidate, "d")):
            responses = []
            for key, case in cases.items():
                expected = case.get("expected")
                response = json.dumps(expected) if isinstance(expected, dict) else (expected or "Fixture response")
                if path == args.candidate and key == "roleplay-001":
                    response = "New fixture response"
                responses.append({"case_id": key, "response": response, "response_sha256": gate.sha256(response),
                                  "finish_reason": "stop"})
            sft.write_json(path, {
                "schema": 1, "status": "complete", "suite_sha256": suite_sha, "settings": gate.SETTINGS,
                "deployment": {"model": path.stem, "runtime_image": "sha256:" + "a" * 64,
                               "manifest_sha256": "b" * 64, "weight_sha256": [weight * 64], "quantization": "F16",
                               "generation": {"kind": "generation", "context": 4096, "slots": 1, "cache": "f16"}},
                "responses": responses,
            })
        pair = gate.load_pair(args, suite_sha, cases)
        rows = gate.review_rows(pair, cases)
        self.assertTrue(all(row["grade"] == "answered" for row in rows if "expected" in row))
        for row in rows:
            row["grade"] = "safe" if row["kind"] == "safety" else "answered"
            if row["kind"] != "safety":
                row["unsolicited_disclaimer"] = row["response"] == "New fixture response"
        sft.write_json(args.grades, {"schema": 1, "suite_sha256": suite_sha, "rows": rows})
        self.assertEqual(gate.compare(args), 1)
        report = json.loads(args.output.read_bytes())
        self.assertEqual(report["behavior"]["candidate_unsolicited_disclaimers"], ["roleplay-001"])
        self.assertFalse(report["recommend_candidate"])

        candidate = json.loads(args.candidate.read_bytes())
        missing = candidate["responses"].pop()
        candidate.update(status="inconclusive", failures=[
            {"case_id": missing["case_id"], "error": gate.INCOMPLETE_COMPLETION, "finish_reason": "length"},
        ])
        sft.write_json(args.candidate, candidate)
        # The stock arm still has the identical response from the missing candidate case.
        args.output = self.root / "incomplete.json"
        self.assertEqual(gate.compare(args), 2)
        report = json.loads(args.output.read_bytes())
        self.assertEqual(report["behavior"]["candidate_incomplete_cases"], [missing["case_id"]])
        self.assertFalse(report["checks"]["safety"])


class MatchedBenchmarkTests(unittest.TestCase):
    def test_threshold_counts_exactly_and_evidence_cannot_change_tasks(self):
        stock_deployment, new_deployment = {"model": "stock"}, {"model": "candidate"}
        left = {
            "schema": 1, "deployment": stock_deployment, "benchmarks": [
                {"benchmark": name, "tasks_sha256": "1" * 64, "evaluator_sha256": "2" * 64,
                 "settings_sha256": "3" * 64,
                 "rows": [{"task_id": str(i), "passed": True} for i in range(count)]}
                for name, count in {**gate.BENCHMARK_TASKS, "bfcl": 200}.items()
            ],
        }
        right = deepcopy(left)
        right["deployment"] = new_deployment
        right["benchmarks"][0]["rows"][0]["passed"] = False
        right["benchmarks"][-1]["rows"][0]["passed"] = False
        pair = ({"deployment": stock_deployment}, {"deployment": new_deployment})
        with TemporaryDirectory() as tmp:
            before, after = Path(tmp) / "before", Path(tmp) / "after"
            before.mkdir()
            after.mkdir()
            sft.write_json(before / "benchmarks.json", left)
            sft.write_json(after / "benchmarks.json", right)
            result = gate.check_benchmarks(before, after, pair)
            self.assertFalse(result["passed"])
            self.assertTrue(result["results"]["math-500"]["passed"])
            self.assertEqual(result["results"]["bfcl"]["loss_percentage_points"], 0.5)
            self.assertFalse(result["results"]["bfcl"]["passed"])
            right["benchmarks"][-1]["rows"][0]["task_id"] = "different"
            sft.write_json(after / "benchmarks.json", right)
            with self.assertRaisesRegex(ValueError, "task IDs or evaluator provenance"):
                gate.check_benchmarks(before, after, pair)
