"""Quant search v2: held-out corpora, the win rule, calibration and source screening,
the surrogate, adaptive bands, presets, priors, capability-aware queues and spec generation."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from halo_llm.quantsearch import corpora, pareto, spec as specs

HAS_JINJA = importlib.util.find_spec("jinja2") is not None


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def lock_file(path, root, name, rows, role, fields, **extra):
    """Write one jsonl dataset under root/name and return its registry entry."""
    data = write_jsonl(root / name / "data.jsonl", rows)
    from halo_llm.common import identity
    facts = identity(data)
    return {"kind": "hf-dataset", "role": role, "repo": f"owner/{name}", "revision": "c" * 40, "license": "mit",
            "format": "jsonl", "fields": fields, "files": [{"path": "data.jsonl", **facts}], **extra}


def tiny_registry(root, *, leak=False):
    chat = [{"messages": [{"role": "user", "content": f"Question {i} about rivers?"},
                          {"role": "assistant", "content": f"Answer {i}: rivers flow downhill."}]} for i in range(60)]
    math = [{"q": f"What is {i} + {i}?", "a": f"{2 * i}"} for i in range(60)]
    held = [{"q": f"Explain lighthouse {i}.", "a": f"Lighthouse {i} guides ships."} for i in range(40)]
    if leak:
        held.append({"q": "Question 3 about rivers?", "a": "A different answer."})
    entries = {
        "cal-chat": lock_file(None, root, "cal-chat", chat, "calibration", {"messages": "messages"}),
        "cal-math": lock_file(None, root, "cal-math", math, "calibration", {"prompt": "q", "response": "a"}),
        "held": lock_file(None, root, "held", held, "eval", {"prompt": "q", "response": "a"}),
        "synthetic-v1": {"kind": "generated", "role": "calibration", "variant": "synthetic-v1", "license": "MIT"},
        "chat-v1": {"kind": "generated", "role": "both", "variant": "chat-v1", "license": "MIT"},
    }
    path = root / "corpora-lock.json"
    path.write_text(json.dumps({"schema": 1, "corpora": entries}), encoding="utf-8")
    return corpora.registry(path)


class RegistryTest(unittest.TestCase):
    def test_shipped_lock_and_default_spec(self):
        registry = corpora.registry()
        for name, entry in registry.items():
            if entry["kind"] == "hf-dataset":
                self.assertRegex(entry["revision"], r"^[0-9a-f]{40}$", name)
        default = specs.DEFAULT_CALIBRATION["corpora"]
        self.assertTrue(all(corpora.usable(registry[name], "calibration") for name in default))
        self.assertTrue(all(corpora.usable(registry[name], "eval") for name in specs.DEFAULT_EVAL["corpora"]))
        # Calibration and evaluation come from different datasets by default.
        cal_repos = {registry[name]["repo"] for name in default}
        eval_files = {f["sha256"] for name in specs.DEFAULT_EVAL["corpora"] for f in registry[name]["files"]}
        cal_files = {f["sha256"] for name in default for f in registry[name]["files"]}
        self.assertFalse(eval_files & cal_files)
        self.assertTrue(cal_repos)
        for name in ("gemma-4-31b", "inkling-2-mini"):
            spec = specs.load(name)
            self.assertEqual(spec["win"]["decode_floor_pct"], -2.0)
            self.assertEqual({c["id"] for c in spec["calibration"]}, {"public-v1", "public-v1-c2048", "synthetic-v1"})
            self.assertEqual(spec["calibration"][1]["chunks"], 1000000 // 2048)

    def test_rejects_templated_eval_when_calibrating_with_templates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            base = {"schema": 1, "model": "gemma-4-31b",
                    "references": [{"id": "ref-a", "kind": "unsloth", "repo": "o/r", "revision": "a" * 40,
                                    "files": [{"path": "r.gguf", "bytes": 1, "sha256": "b" * 64}]}]}
            path.write_text(json.dumps({**base, "calibration": ["synthetic-v1"], "eval": {"corpora": ["chat-v1"]}}))
            with self.assertRaisesRegex(ValueError, "same templates"):
                specs.load(str(path))
            path.write_text(json.dumps({**base, "eval": {"corpora": ["tulu3-sft"]}}))
            with self.assertRaisesRegex(ValueError, "calibration-only"):
                specs.load(str(path))
            path.write_text(json.dumps({**base, "win": {"decode_floor_pct": 3}}))
            with self.assertRaisesRegex(ValueError, "win rule"):
                specs.load(str(path))

    def test_materialized_corpora_are_disjoint_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = tiny_registry(root)
            mix = specs.calibration_entry({"id": "mix", "corpora": {"cal-chat": 2, "cal-math": 1}, "tokens": 16384,
                                           "ctx": 256, "chat_template": False}, registry)
            first = corpora.materialize_calibration(mix, registry, root, root / "cal-a.txt")
            second = corpora.materialize_calibration(mix, registry, root, root / "cal-b.txt")
            self.assertEqual(first["sha256"], second["sha256"])
            text = (root / "cal-a.txt").read_text(encoding="utf-8")
            self.assertIn("<|user|>", text)
            self.assertIn("rivers flow downhill", text)
            self.assertIn("What is 3 + 3?", text)
            held = corpora.materialize_eval("held", registry["held"], root, root / "eval.txt", 16384)
            corpora.require_disjoint({"held": held}, {"mix": first})

            leaky = tiny_registry(root / "leak", leak=True)
            cal = corpora.materialize_calibration(mix, leaky, root / "leak", root / "leak-cal.txt")
            bad = corpora.materialize_eval("held", leaky["held"], root / "leak", root / "leak-eval.txt", 16384)
            with self.assertRaisesRegex(ValueError, "shares 1 documents or prompts"):
                corpora.require_disjoint({"held": bad}, {"mix": cal})

    def test_shared_dataset_splits_by_document_hash(self):
        entry = {"role": "both", "eval_percent": 20}
        documents = [{"text": f"paragraph {i}"} for i in range(500)]
        roles = [corpora.partition(entry, document) for document in documents]
        self.assertTrue(60 <= roles.count("eval") <= 140)
        self.assertEqual(roles, [corpora.partition(entry, document) for document in documents])

    @unittest.skipUnless(HAS_JINJA, "jinja2 is not installed")
    def test_chat_template_rendering_with_fallback(self):
        template = ("{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('no system') }}{% endif %}"
                    "<start_of_turn>{{ m.role }}\n{{ m.content }}<end_of_turn>\n{% endfor %}")
        renderer = corpora.Renderer(template)
        text = renderer({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]})
        self.assertIn("<start_of_turn>user\nhi<end_of_turn>", text)
        renderer({"messages": [{"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}]})
        self.assertEqual(renderer.summary()["fallbacks"], 1)


def point(id, size, kld, **extra):
    values = {"kld_se": 0.0005, "tps": 10.0, "tps_samples": (9.98, 10.0, 10.02), "top_p": 95.0, "top_p_se": 0.1,
              "kld_p99": 0.3, "corpora": (("chat", kld, 0.0005), ("ko", kld, 0.0005))}
    values.update(extra)
    return pareto.Point(id, size, kld, **values)


class WinRuleTest(unittest.TestCase):
    def test_win_rule_checks(self):
        ref = point("ref", 1000, 0.030, kind="reference")
        self.assertTrue(pareto.beats(point("a", 1000, 0.020), ref)[0])
        self.assertTrue(pareto.beats(point("slightly-slower", 1000, 0.020, tps=9.85,
                                           tps_samples=(9.84, 9.85, 9.86)), ref)[0])
        cases = {
            "size": point("big", 1001, 0.020),
            "kld": point("noisy", 1000, 0.0295),
            "top_p": point("disagrees", 1000, 0.020, top_p=94.0),
            "kld_p99": point("tails", 1000, 0.020, kld_p99=0.35),
            "corpora": point("ko-regression", 1000, 0.020,
                             corpora=(("chat", 0.005, 0.0005), ("ko", 0.040, 0.0005))),
            "decode": point("slow", 1000, 0.020, tps=9.5, tps_samples=(9.49, 9.5, 9.51)),
        }
        for failed, candidate in cases.items():
            verdict, checks = pareto.beats(candidate, ref)
            self.assertFalse(verdict, failed)
            self.assertFalse(checks[failed], failed)
        relaxed = pareto.beats(point("big", 1004, 0.020), ref, {"size_slack_pct": 0.5})
        self.assertTrue(relaxed[0])
        summary = pareto.report([cases["decode"]], [ref])
        self.assertEqual(summary["references"][0]["nearest_miss"]["failed"], ["decode"])
        self.assertIn("closest `slow` failed decode", pareto.markdown(summary, [ref, cases["decode"]]))


if __name__ == "__main__":
    unittest.main()
