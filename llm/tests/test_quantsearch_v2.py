"""Quant search v2: held-out corpora, the win rule, calibration and source screening,
the surrogate, adaptive bands, presets, priors, capability-aware queues and spec generation."""

from argparse import Namespace
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quant_sim  # noqa: E402
import test_quantsearch as base  # noqa: E402

from dubu_llm.common import ASSETS
from dubu_llm import model  # noqa: E402
from dubu_llm.common import identity  # noqa: E402
from dubu_llm.quantsearch import allocator, corpora, evaluate, pareto, promote, search, spec as specs  # noqa: E402
from dubu_llm.quantsearch import surrogate, taxonomy  # noqa: E402
from dubu_llm.quantsearch import worker as worker_module  # noqa: E402

HAS_JINJA = importlib.util.find_spec("jinja2") is not None


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def lock_file(path, root, name, rows, role, fields, **extra):
    """Write one jsonl dataset under root/name and return its registry entry."""
    data = write_jsonl(root / name / "data.jsonl", rows)
    from dubu_llm.common import identity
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
            self.assertIsNone(spec["win"]["decode_floor_pct"])
            self.assertIsNone(spec["win"]["size_slack_pct"])
            self.assertEqual(spec["eval"]["long_ctx"]["ctx"], 32768)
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

    @unittest.skipUnless(HAS_JINJA, "jinja2 is not installed")
    def test_chat_template_generation_block_keeps_assistant_text(self):
        renderer = corpora.Renderer("{% for m in messages %}{% if m.role == 'assistant' %}"
                                    "{% generation %}{{ m.content }}{% endgeneration %}{% endif %}{% endfor %}")
        document = {"messages": [{"role": "user", "content": "question"},
                                 {"role": "assistant", "content": "answer"}]}
        self.assertEqual(renderer(document), "answer")
        self.assertEqual(renderer.summary()["fallbacks"], 0)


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


WEIGHTS = {"ffn_down": 40.0, "attn_v": 20.0}


class Harness:
    """Build a tiny BF16 model, references and a search store, then drive it with a fake worker."""

    def __init__(self, root, worker_class=base.FakeWorker, sources=(), **overrides):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        tensors = base.dense_tensors()
        self.reference = base.write_gguf(root / "reference.gguf", tensors)
        ref_dir = root / "refs" / "ref-a"
        ref_dir.mkdir(parents=True)
        ref_file = base.write_gguf(ref_dir / "ref.gguf", base.dense_tensors(kind=base.Q4_K))
        source_args, source_specs = [], []
        for name in sources:
            path = base.write_gguf(root / f"{name}.gguf", tensors)
            source_args.append(f"{name}={path}")
            source_specs.append({"id": name, "kind": "qat", "repo": "owner/qat", "revision": "d" * 40})
        spec = base.spec_dict(
            references=[{"id": "ref-a", "kind": "unsloth", "repo": "owner/repo", "revision": "a" * 40,
                         "files": [{"path": "ref.gguf", **identity(ref_file)}]}],
            type_palette=["q3_k", "q4_k", "q5_k", "q6_k", "q8_0"], calibration=["synthetic-v1"],
            layer_bands={"edge": 2, "split": 2}, eval={"corpora": ["chat"]}, sources=source_specs,
            budget={"refine_trials": 16, "sensitivity_types": ["q8_0", "q3_k"]})
        spec.update(overrides)
        spec_path = root / "spec.json"
        spec_path.write_text(json.dumps(spec))
        held_out = root / "held-out.txt"
        held_out.write_text("\n\n".join(f"Held-out paragraph {i} about tides and ferries." for i in range(40)))
        self.args = Namespace(spec=str(spec_path), store=root / "store", reference=self.reference,
                              references=root / "refs", corpus=[f"chat={held_out}"], corpora=None, imatrix=None,
                              threads=4, hash_reference=False, source=source_args)
        self.tensors = tensors
        self.worker_class = worker_class

    def init(self):
        with patch.object(evaluate, "tool_identity", return_value={"llama-quantize.bin": "0" * 64}), \
                patch.object(evaluate.Runner, "dry_run", return_value=base.dry_run_log(self.tensors)):
            created = search.init(self.args)
        self.store = self.root / "store"
        self.worker = self.worker_class(self.store, WEIGHTS)
        return created

    def run(self, rounds=80):
        result = None
        for _ in range(rounds):
            self.worker.run()
            result = search.step(self.store, self.worker.queue)
            if result["status"] == "complete":
                break
        return result

    def state(self):
        return json.loads((self.store / "state.json").read_text())

    def report(self):
        return json.loads((self.store / "report.json").read_text())


class QatWorker(base.FakeWorker):
    """The QAT source with the chat calibration quantizes best."""

    def factor(self, payload):
        source = 0.8 if payload.get("source") == "qat" else 1.0
        calibration = 0.9 if payload["calibration"] == "chat-v1" else 1.0
        return source * calibration


class ScreenTest(unittest.TestCase):
    def test_standalone_holdout_only_runs_after_shortlisting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            harness = Harness(root, eval={"corpora": ["chat"], "holdout_corpora": ["validation"],
                                          "screen_chunks": 4, "full_chunks": 6,
                                          "long_ctx": {"ctx": 1024, "chunks": 2}})
            validation = root / "validation.txt"
            validation.write_text((root / "held-out.txt").read_text(encoding="utf-8"), encoding="utf-8")
            harness.args.corpus.append(f"validation={validation}")
            with self.assertRaisesRegex(ValueError, "with search evaluation chat"):
                harness.init()
            validation.write_text("A separate corpus on yellow stars and blue galaxies.", encoding="utf-8")
            harness.init()
            pending = harness.worker.queue.list("pending")
            self.assertEqual([t["payload"] for t in pending if t["kind"] == "kld-base"], [{"corpus": "chat"}])
            self.assertTrue(all(t["payload"]["fidelity"] == "screen" for t in pending if t["kind"] == "reference"))
            self.assertEqual(harness.run()["status"], "complete")
            report = harness.report()
            self.assertTrue(report["independent_holdout"])
            self.assertEqual(set(report["eval_corpora"]), {"validation"})
            queue = harness.worker.queue
            done = queue.list("done")
            holdout_ids = {t["id"] for t in done if t["kind"] == "kld-base" and t["phase"] == "final"}
            self.assertEqual(len(holdout_ids), 2)
            for trial in (t for t in done if t["kind"] in {"reference", "candidate"}):
                deps = set(trial["requires"])
                if trial["payload"]["fidelity"] == "full":
                    self.assertTrue(holdout_ids <= deps)
                else:
                    self.assertTrue(holdout_ids.isdisjoint(deps))
            final = next(t for t in done if t["kind"] == "reference" and t["payload"]["fidelity"] == "full")
            with patch.object(evaluate, "evaluate") as score:
                worker_module.evaluate_trial(None, harness.store, harness.state(), final, None, "control")
            self.assertEqual(set(score.call_args.args[2]), {"validation"})
            self.assertEqual(set(score.call_args.kwargs["long"]["bases"]), {"validation"})
            validation.write_text("Changed after shortlisting.", encoding="utf-8")
            base_trial = next(t for t in done if t["id"] in holdout_ids)
            with self.assertRaisesRegex(ValueError, "changed after initialization"):
                worker_module.run_kld_base(None, harness.store, harness.state(), base_trial)

    def test_screen_picks_the_best_source_and_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(Path(tmp), QatWorker, sources=("qat",), calibration=["synthetic-v1", "chat-v1"])
            harness.init()
            pending = {t["meta"].get("origin") for t in harness.worker.queue.list("pending")}
            self.assertIn("screen:qat/chat-v1:anchor", pending)
            self.assertIn("replica:ref-a@qat/synthetic-v1", pending)
            self.assertFalse(any(origin and origin.startswith("uniform:") for origin in pending))
            result = harness.run()
            self.assertEqual(result["status"], "complete", result)
            state = harness.state()
            self.assertEqual((state["primary"]["source"], state["primary"]["calibration"]), ("qat", "chat-v1"))
            sensitivity = [t for t in harness.worker.queue.list("done") if t["phase"] == "sensitivity"]
            self.assertTrue(sensitivity and all(t["payload"]["source"] == "qat" for t in sensitivity))
            groups = harness.worker.groups
            probe = sensitivity[0]
            _, group, kind = probe["meta"]["origin"].split(":")
            uniform = taxonomy.compact_lines(groups, search.uniform(groups, state["anchor"]))
            expected = harness.worker.score(uniform)[1] * harness.worker.factor(probe["payload"])
            observed = harness.worker.queue.receipt(probe["id"])["quality"]["kld"]
            measured = json.loads((harness.store / "allocation.json").read_text())["measured"]
            self.assertAlmostEqual(measured[group][kind], observed - expected)
            self.assertTrue((harness.store / "artifacts" / "imatrix" / "qat--chat-v1.imatrix").is_file())
            report = harness.report()
            self.assertTrue(report["all_references_beaten"])
            self.assertEqual(report["primary"]["calibration"], "chat-v1")

            winner = report["references"][0]["best"]["id"]
            checkout = Path(tmp) / "checkout"
            (checkout / "catalog").mkdir(parents=True)
            (checkout / "recipes").mkdir()
            (checkout / "recipes" / "gemma-4-31b.json").write_text(
                (ASSETS / "recipes/gemma-4-31b.json").read_text(encoding="utf-8"), encoding="utf-8")
            promoted = promote.promote(Namespace(store=harness.store, trial=winner, tier=[1], rules_name=None,
                                                 checkout=checkout, allow_screen=False, imatrix_output=None))
            variant = json.loads((checkout / "recipes" / "gemma-4-31b.json").read_text())["variants"]["1"]
            self.assertEqual(variant["source"]["id"], "qat")
            self.assertEqual(variant["source"]["gguf_sha256"], [identity(Path(tmp) / "qat.gguf")["sha256"]])
            self.assertEqual(variant["imatrix"]["calibration"], "chat-v1")
            self.assertEqual(promoted["source_gguf"], str((Path(tmp) / "qat.gguf").resolve()))

    def test_init_requires_every_spec_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(Path(tmp), sources=("qat",))
            harness.args.source = []
            with self.assertRaisesRegex(ValueError, "exactly the spec sources"):
                harness.init()


class BuildPinTest(unittest.TestCase):
    def test_build_requires_the_pinned_imatrix_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix = root / "m.imatrix"
            matrix.write_bytes(b"matrix")
            source = root / "qat.gguf"
            source.write_bytes(b"source")
            recipe = {"variants": {"1": {"quant": "Q4_K_M", "output_gib": 22, "imatrix": {
                "calibration": "public-v1", "ctx": 512, "chunks": 100, "sha256": identity(matrix)["sha256"]},
                "source": {"id": "qat", "repo": "o/r", "revision": "d" * 40,
                           "gguf_sha256": [identity(source)["sha256"]]}},
                "2": {"quant": "Q4_K_S", "output_gib": 22}}}
            pins = model.search_pins(Namespace(imatrix=matrix, source_gguf=source), recipe, [1, 2])
            self.assertEqual(pins["imatrix"]["tiers"], ["1"])
            self.assertEqual(pins["source_gguf"]["tiers"], ["1"])
            self.assertEqual(model.search_pins(Namespace(imatrix=None, source_gguf=None), recipe, [2]), {})
            with self.assertRaisesRegex(ValueError, "pass --imatrix"):
                model.search_pins(Namespace(imatrix=None, source_gguf=source), recipe, [1])
            matrix.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "differs from the SHA-256"):
                model.search_pins(Namespace(imatrix=matrix, source_gguf=source), recipe, [1])


class SurrogateTest(unittest.TestCase):
    def test_fit_accepts_an_out_of_palette_probe_without_deploying_that_type(self):
        group = taxonomy.Group("weights", "weights", (0,), ["blk.0.weights.weight"], ("q4_k", "iq4_xs"), 256)
        observations = [({"weights": "q4_k"}, 0.04), ({"weights": "q3_k"}, 0.12), ({"weights": "iq4_xs"}, 0.035)]
        prior = surrogate.prior_sensitivity([group], "q4_k", {"weights": {"q3_k": 0.08}})
        model = surrogate.fit([group], observations, "q4_k", prior)
        self.assertGreater(model.predict({"weights": "q3_k"}), model.predict({"weights": "q4_k"}))
        self.assertEqual(set(model.costs()["weights"]), {"q4_k", "iq4_xs"})

    def groups(self):
        tensors = base.dense_tensors()
        spec = {"type_palette": ["q3_k", "q4_k", "q5_k", "q6_k", "q8_0"], "groups": [],
                "layer_bands": {"edge": 2, "split": 2}}
        groups = taxonomy.classify(tensors, taxonomy.heuristic_quantizable(tensors), spec)
        return groups, taxonomy.shapes_of(tensors)

    def test_fit_recovers_an_additive_model(self):
        groups, shapes = self.groups()
        truth = {g.id: (5.0 if g.role == "ffn_down" else 0.5) * (1 + i % 3) for i, g in enumerate(groups)}
        rng = __import__("random").Random(7)
        palette = ["q3_k", "q4_k", "q5_k", "q6_k", "q8_0"]

        def kld(assignment):
            return 0.01 + sum(truth[g] * (allocator.noise(t) - allocator.noise("q4_k")) for g, t in assignment.items())

        rows = []
        for _ in range(120):
            assignment = {g.id: rng.choice([t for t in palette if t in g.types]) for g in groups}
            rows.append((assignment, kld(assignment)))
        model = surrogate.fit(groups, rows, "q4_k", {g.id: 0.0 for g in groups})
        held_out = [{g.id: rng.choice([t for t in palette if t in g.types]) for g in groups} for _ in range(20)]
        errors = [abs(model.predict(a) - kld(a)) / kld(a) for a in held_out]
        self.assertLess(max(errors), 0.05)
        down = [g.id for g in groups if g.role == "ffn_down"]
        self.assertGreater(min(model.sensitivity[g] for g in down),
                           max(model.sensitivity[g.id] for g in groups if g.role == "attn_q"))
        effective = [model.effective[t] for t in palette]
        self.assertEqual(effective, sorted(effective, reverse=True))
        # Swaps never grow the recipe and are ranked by predicted gain.
        parent = {g.id: "q4_k" for g in groups}
        moves = surrogate.swaps(model, groups, shapes, parent, limit=5, explore=0.0)
        self.assertTrue(moves)
        for move in moves:
            self.assertLessEqual(taxonomy.assignment_bytes(groups, move["assignment"], shapes),
                                 taxonomy.assignment_bytes(groups, parent, shapes))
            self.assertLess(move["predicted_delta"], 0)

    def test_split_and_expand(self):
        groups, shapes = self.groups()
        mid = next(g for g in groups if g.id == "ffn_down.mid0")
        children = taxonomy.split(mid, shapes)
        self.assertEqual(sorted(n for c in children for n in c.tensors), sorted(mid.tensors))
        parents = {child.id: mid.id for child in children}
        expanded = taxonomy.expand({"ffn_down.mid0": "q6_k", "attn_q.head": "q4_k"}, parents)
        self.assertEqual({k: v for k, v in expanded.items() if k.startswith("ffn_down")},
                         {c.id: "q6_k" for c in children})
        self.assertNotIn("ffn_down.mid0", expanded)
        single = taxonomy.Group("x", "x", (3,), ["blk.3.x.weight"], ("q4_k",), 1)
        self.assertEqual(taxonomy.split(single, {"blk.3.x.weight": [32, 32]}), [])


class FidelityTest(unittest.TestCase):
    def test_advance_reports_failed_trials_until_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(Path(tmp))
            harness.init()
            queue = harness.worker.queue
            failed = queue.claim()
            queue.fail(failed, "native scoring failed")
            args = Namespace(store=harness.store, watch=True, interval=0)
            result = search.advance(args)
            self.assertEqual(result["status"], "blocked")
            self.assertEqual(result["failed"], [failed["id"]])
            queue.retry_failed()
            self.assertEqual(search.step(harness.store, queue)["status"], "running")

    def test_init_rejects_same_size_reference_with_invalid_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(Path(tmp))
            reference = harness.args.references / "ref-a" / "ref.gguf"
            damaged = bytearray(reference.read_bytes())
            damaged[-1] ^= 1
            reference.write_bytes(damaged)
            with self.assertRaisesRegex(ValueError, "differs from its size or SHA-256 lock"):
                harness.init()

    def test_split_quantization_is_scheduled_for_each_fidelity(self):
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(Path(tmp))
            harness.init()
            harness.worker.run()
            state = harness.state()
            state["spec"]["budget"]["split_quantize"] = True
            queue = harness.worker.queue
            groups, _, _ = search.load_groups(harness.store, state["spec"])
            self.assertGreater(search.enqueue_mid(harness.store, queue, state, groups), 0)
            self.assertGreater(search.enqueue_final(harness.store, queue, state, groups), 0)
            scorers = [trial for trial in queue.list("pending") if trial["kind"] == "candidate"]
            self.assertEqual({trial["phase"] for trial in scorers}, {"mid", "final"})
            prepared = {trial["meta"]["quantize"] for trial in scorers}
            self.assertEqual(len(prepared), len(scorers))
            for trial in scorers:
                cpu = queue.get(trial["meta"]["quantize"])
                self.assertEqual(cpu["needs"], "cpu")
                self.assertEqual(cpu["payload"]["consumer"], trial["id"])
                self.assertIn(cpu["id"], trial["requires"])

    def test_mid_fidelity_rescores_before_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            harness = Harness(Path(tmp), eval={"corpora": ["chat"], "mid_chunks": 64})
            harness.init()
            result = harness.run()
            self.assertEqual(result["status"], "complete", result)
            done = harness.worker.queue.list("done")
            mids = {t["id"] for t in done if t["phase"] == "mid"}
            self.assertTrue(mids)
            finals = [t for t in done if t["phase"] == "final"]
            from_mid = [t for t in finals if t["meta"]["origin"].split(":", 1)[1] in mids]
            self.assertTrue(from_mid)
            self.assertTrue(harness.report()["all_references_beaten"])


SIM_SPEC = {"type_palette": ["q3_k", "q4_k", "q5_k", "q6_k", "q8_0"],
            "layer_bands": {"edge": 1, "split": 2, "adaptive": {"split_top": 4, "max_groups": 60}},
            "budget": {"refine_trials": 32, "sensitivity_types": ["q8_0", "q3_k"]}}


class SimulatorTest(unittest.TestCase):
    def run_strategy(self, root, legacy):
        harness = Harness(root, quant_sim.SimWorker, **SIM_SPEC)
        harness.init()
        if legacy:
            with patch.object(search, "enqueue_refinement", quant_sim.legacy_refinement):
                result = harness.run(120)
        else:
            result = harness.run(120)
        self.assertEqual(result["status"], "complete", result)
        worker = harness.worker
        refined = [t for t in worker.queue.list("done") if t["phase"] == "refine"]
        budget = quant_sim.reference_bytes(worker, harness.state())
        return quant_sim.best_true_kld(worker, budget), len(refined), harness

    def test_surrogate_search_beats_random_refinement(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy, legacy_trials, _ = self.run_strategy(Path(tmp) / "v1", legacy=True)
            guided, guided_trials, harness = self.run_strategy(Path(tmp) / "v2", legacy=False)
            self.assertLessEqual(guided_trials, legacy_trials)
            self.assertLess(guided, legacy, (guided, legacy))
            model = json.loads((harness.store / "surrogate.json").read_text())
            self.assertGreater(model["observations"], 10)
            groups = json.loads((harness.store / "groups.json").read_text())
            self.assertGreater(groups["version"], 1)
            self.assertTrue(harness.report()["all_references_beaten"])


if __name__ == "__main__":
    unittest.main()
