from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import struct
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "catalog"))
from dubu_llm.common import ASSETS
from dubu_llm.catalog.generate_calibration import records, variant_records  # noqa: E402

from dubu_llm.catalog.gguf import aligned, row_size  # noqa: E402
from dubu_llm.common import identity  # noqa: E402
from dubu_llm.quantsearch import allocator, evaluate, ggml, pareto, promote, search, spec as specs, taxonomy  # noqa: E402
from dubu_llm.quantsearch import queue as queue_module  # noqa: E402
from dubu_llm.quantsearch.queue import Queue  # noqa: E402
from dubu_llm.quantsearch import worker as worker_module  # noqa: E402

BF16, Q4_K, Q6_K, F32 = 30, 12, 14, 0
ROLES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")


def string(text):
    return struct.pack("<Q", len(text)) + text.encode()


def write_gguf(path, tensors, architecture="llama"):
    """A minimal valid GGUF v3 with the given {name: (shape, kind)} tensors."""
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1)
    header += string("general.architecture") + struct.pack("<I", 8) + string(architecture)
    offset = 0
    for name, (shape, kind) in tensors.items():
        offset = aligned(offset, 32)
        header += string(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        header += struct.pack("<IQ", kind, offset)
        offset += row_size(shape[0], kind) * math.prod(shape[1:])
    header = header.ljust(aligned(len(header), 32), b"\0")
    path.write_bytes(header + bytes(aligned(offset, 32)))
    return path


def dense_tensors(layers=8, kind=BF16, width=256):
    tensors = {"token_embd.weight": ([width, 64], kind), "output_norm.weight": ([width], F32),
               "output.weight": ([width, 64], kind)}
    for layer in range(layers):
        tensors[f"blk.{layer}.attn_norm.weight"] = ([width], F32)
        for role in ROLES:
            rows = 128 if role in ("ffn_gate", "ffn_up") else 64
            columns = 512 if role == "ffn_down" else width
            tensors[f"blk.{layer}.{role}.weight"] = ([columns, rows], kind)
    return tensors


def dry_run_log(tensors, target="q8_0"):
    lines = []
    for index, (name, (shape, kind)) in enumerate(tensors.items(), 1):
        prefix = f"[{index:4d}/{len(tensors):4d}] {name:<36s} - [{', '.join(map(str, shape))}], type = {ggml.name_of(kind):>6s}, "
        if len(shape) > 1:
            lines.append(prefix + f"size = 1.00 MiB -> 0.50 MiB ({target})")
        else:
            lines.append(prefix + "size = 0.01 MiB")
    return "\n".join(lines) + "\nllama_model_quantize_impl: quant size =  9.25 MiB (4.85 BPW)\n"


def apply_rules(rules, names):
    """Emulate llama-quantize: the first matching pattern wins."""
    patterns = [(re.compile(line.rsplit("=", 1)[0]), line.rsplit("=", 1)[1]) for line in rules.splitlines() if line]
    result = {}
    for name in names:
        result[name] = next((kind for pattern, kind in patterns if pattern.search(name)), None)
    return result


def spec_dict(**overrides):
    value = {"schema": 1, "model": "gemma-4-31b",
             "references": [{"id": "ref-a", "kind": "unsloth", "repo": "owner/repo", "revision": "a" * 40,
                             "files": [{"path": "ref.gguf", "bytes": 10, "sha256": "b" * 64}]}]}
    value.update(overrides)
    return value


class SpecTest(unittest.TestCase):
    def test_shipped_specs_validate(self):
        for name in ("gemma-4-31b", "inkling-2-mini"):
            spec = specs.load(name)
            self.assertTrue(spec["references"])
            self.assertEqual(spec["eval"]["speed"]["repetitions"], 5)

    def test_rejects_unknown_keys_and_missing_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            path.write_text(json.dumps(spec_dict(surprise=1)))
            with self.assertRaisesRegex(ValueError, "unknown search spec keys"):
                specs.load(str(path))
            path.write_text(json.dumps(spec_dict(references=[])))
            with self.assertRaisesRegex(ValueError, "at least one reference"):
                specs.load(str(path))
            path.write_text(json.dumps(spec_dict(type_palette=["q4_k", "bf16"])))
            with self.assertRaisesRegex(ValueError, "type_palette"):
                specs.load(str(path))


class TaxonomyTest(unittest.TestCase):
    def spec(self, **overrides):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            path.write_text(json.dumps(spec_dict(**overrides)))
            return specs.load(str(path))

    def test_groups_cover_every_quantizable_tensor_once(self):
        tensors = dense_tensors()
        quantizable = taxonomy.quantizable_from_dry_run(dry_run_log(tensors))
        self.assertNotIn("output_norm.weight", quantizable)
        groups = taxonomy.classify(tensors, quantizable, self.spec())
        covered = [name for group in groups for name in group.tensors]
        self.assertEqual(sorted(covered), sorted(quantizable))
        ids = {group.id for group in groups}
        self.assertTrue({"attn_q.head", "attn_q.mid0", "attn_q.tail", "token_embd", "output"} <= ids)
        head = next(group for group in groups if group.id == "ffn_down.head")
        self.assertEqual(head.layers, (0, 1))

    def test_custom_groups_merge_and_fail_closed(self):
        tensors = dense_tensors()
        quantizable = taxonomy.heuristic_quantizable(tensors)
        merged = self.spec(groups=[{"id": "ffn_all", "pattern": r"\.ffn_(gate|up)\.", "types": ["q4_k", "q6_k"]}])
        groups = taxonomy.classify(tensors, quantizable, merged)
        ffn = next(group for group in groups if group.id == "ffn_all")
        self.assertEqual(len(ffn.tensors), 16)
        self.assertEqual(ffn.types, ("q4_k", "q6_k"))
        stale = self.spec(groups=[{"id": "mtp", "pattern": r"nextn"}])
        with self.assertRaisesRegex(ValueError, "match no quantizable tensor"):
            taxonomy.classify(tensors, quantizable, stale)

    def test_compact_rules_match_exact_rules(self):
        tensors = dense_tensors()
        quantizable = taxonomy.heuristic_quantizable(tensors)
        groups = taxonomy.classify(tensors, quantizable, self.spec())
        assignment = {group.id: ("q6_k" if index % 3 == 0 else "q4_k") for index, group in enumerate(groups)}
        exact = apply_rules(taxonomy.types_lines(groups, assignment), tensors)
        compact = apply_rules(taxonomy.compact_lines(groups, assignment), tensors)
        self.assertEqual(exact, compact)
        self.assertTrue(all(compact[name] for name in quantizable))
        self.assertIsNone(compact["output_norm.weight"])
        self.assertLess(len(taxonomy.compact_lines(groups, assignment)), len(taxonomy.types_lines(groups, assignment)))

    def test_reference_mix_extraction(self):
        tensors = dense_tensors()
        reference = dense_tensors(kind=Q4_K)
        reference["blk.0.ffn_down.weight"] = (reference["blk.0.ffn_down.weight"][0], Q6_K)
        quantizable = taxonomy.heuristic_quantizable(tensors)
        groups = taxonomy.classify(tensors, quantizable, self.spec())
        assignment, mixed = taxonomy.reference_assignment(groups, reference)
        self.assertEqual(assignment["attn_q.mid0"], "q4_k")
        self.assertIn("ffn_down.head", mixed)
        rules = apply_rules(taxonomy.exact_reference_lines(quantizable, reference), tensors)
        self.assertEqual(rules["blk.0.ffn_down.weight"], "q6_k")
        self.assertEqual(rules["blk.1.ffn_down.weight"], "q4_k")

    def test_reference_allocation_reports_unsupported_nvfp4_weights(self):
        name = "blk.0.ffn_down_exps.weight"
        tensors = {name: ([1152, 2304, 128], 40)}
        self.assertEqual(ggml.name_of(40), "nvfp4")
        self.assertNotIn("nvfp4", ggml.TYPES)
        with self.assertRaisesRegex(ValueError, "NVFP4 requires weight scales"):
            taxonomy.exact_reference_lines({name}, tensors)

    def test_reads_sharded_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tensors = dense_tensors(layers=2)
            names = list(tensors)
            first = write_gguf(Path(tmp) / "m-00001-of-00002.gguf", {n: tensors[n] for n in names[:5]})
            write_gguf(Path(tmp) / "m-00002-of-00002.gguf", {n: tensors[n] for n in names[5:]})
            _, inventory = taxonomy.read_inventory(first)
            self.assertEqual(set(inventory), set(tensors))

    def test_quantizer_fallback_sizes_for_unaligned_expert_rows(self):
        for source, target in (("q4_k", "q5_0"), ("q5_k", "q5_1"), ("iq4_xs", "iq4_nl"), ("q3_k", "q4_0")):
            self.assertEqual(ggml.tensor_bytes([1152, 128], source), ggml.tensor_bytes([1152, 128], target))
        self.assertEqual(ggml.fallback(1153, "q4_k"), "f16")


KLD_LOG = """
====== Perplexity statistics ======
Mean PPL(Q)                   :   8.123456 ±   0.051234
Mean PPL(base)                :   8.000000 ±   0.050000
Cor(ln(PPL(Q)), ln(PPL(base))):  99.12%
Mean ln(PPL(Q)/PPL(base))     :   0.015315 ±   0.000812

====== KL divergence statistics ======
Mean    KLD:   0.021234 ±   0.000310
Maximum KLD:   4.512300
99.9%   KLD:   1.234500
99.0%   KLD:   0.301200
Median  KLD:   0.008100

====== Token probability statistics ======
Mean    Δp: -0.412 ± 0.021 %
RMS Δp    :  3.912 ± 0.040 %
Same top p: 95.123 ± 0.071 %
"""


class EvaluateTest(unittest.TestCase):
    def test_parse_kld(self):
        result = evaluate.parse_kld(KLD_LOG)
        self.assertAlmostEqual(result["kld"], 0.021234)
        self.assertAlmostEqual(result["kld_se"], 0.000310)
        self.assertAlmostEqual(result["same_top_p"], 95.123)
        self.assertAlmostEqual(result["kld_p99"], 0.3012)
        with self.assertRaisesRegex(ValueError, "no KL divergence"):
            evaluate.parse_kld("Final estimate: PPL = 8.1")

    def test_combine_adds_errors_in_quadrature(self):
        combined = evaluate.combine({"en": {"kld": 0.02, "kld_se": 0.003}, "ko": {"kld": 0.04, "kld_se": 0.004}})
        self.assertAlmostEqual(combined["kld"], 0.03)
        self.assertAlmostEqual(combined["kld_se"], 0.0025)

    def test_parse_bench_and_speed_cell(self):
        rows = [{"n_depth": 0, "n_prompt": 512, "n_gen": 0, "avg_ts": 600.0, "samples_ts": [598.0, 602.0, 600.0],
                 "build_commit": "abc", "gpu_info": "gfx1151"},
                {"n_depth": 0, "n_prompt": 0, "n_gen": 128, "avg_ts": 12.0, "samples_ts": [11.9, 12.1, 12.0],
                 "build_commit": "abc", "gpu_info": "gfx1151"},
                {"n_depth": 4096, "n_prompt": 0, "n_gen": 128, "avg_ts": 10.0, "samples_ts": [10.0, 10.1, 9.9],
                 "build_commit": "abc", "gpu_info": "gfx1151"}]
        bench = evaluate.parse_bench("\n".join(json.dumps(row) for row in rows))
        self.assertEqual(set(bench["cells"]), {"d0-p512-g0", "d0-p0-g128", "d4096-p0-g128"})
        tps, samples = evaluate.speed_of({"speed": bench})
        self.assertEqual(tps, 12.0)
        self.assertEqual(len(samples), 3)

    def test_parse_dry_run_size(self):
        self.assertEqual(evaluate.parse_dry_run_size(dry_run_log(dense_tensors()))["bpw"], 4.85)

    def test_kld_requires_full_offload(self):
        runner = evaluate.Runner()
        with patch.object(runner, "execute", return_value=KLD_LOG + "\noffloaded 30/31 layers to GPU\n"):
            with self.assertRaisesRegex(ValueError, "fully offloaded"):
                runner.kld("m.gguf", "base.kld", 32, Path("x.log"))
        with patch.object(runner, "execute", return_value=KLD_LOG + "\noffloaded 31/31 layers to GPU\n") as run:
            self.assertAlmostEqual(runner.kld("m.gguf", "base.kld", 32, Path("x.log"))["kld"], 0.021234)
            self.assertIn("--chunks", run.call_args[0][0])
            self.assertIn("--verbose", run.call_args[0][0])

    def test_bench_keeps_native_diagnostics_out_of_json_and_checks_placement(self):
        runner = evaluate.Runner(gpu_args=["-dev", "ROCm0", "--rpc", "rpc.local:50052", "-ub", "256"])
        row = {"n_depth": 0, "n_prompt": 0, "n_gen": 64, "avg_ts": 30, "gpu_info": "gfx1151"}
        result = Namespace(stdout=json.dumps(row), stderr="ggml_cuda_init: found 1 ROCm devices\noffloaded 31/31 layers to GPU\n",
                           returncode=0)
        config = {"prompts": [512], "tokens": 64, "depths": [0], "repetitions": 3}
        with tempfile.TemporaryDirectory() as tmp, patch.object(evaluate.subprocess, "run", return_value=result) as run:
            log = Path(tmp) / "bench.log"
            self.assertEqual(runner.bench("m.gguf", config, "q8_0", log)["cells"]["d0-p0-g64"]["median_tps"], 30)
            command = run.call_args.args[0]
            self.assertLess(command.index("--rpc"), command.index("--device"))
            self.assertEqual(command[command.index("--ubatch-size") + 1], "256")
            self.assertEqual(run.call_args.kwargs["stderr"], evaluate.subprocess.PIPE)
            self.assertIn("offloaded 31/31", log.with_suffix(".stderr.log").read_text())
            result.stderr = result.stderr.replace("31/31", "30/31")
            with self.assertRaisesRegex(ValueError, "fully offloaded"):
                runner.bench("m.gguf", config, "q8_0", log)

    def test_quality_cache_is_explicit_for_new_stores_and_preserves_legacy_worker_options(self):
        runner = evaluate.Runner(gpu_args=["-ctk", "f16", "-ctv", "f16"])
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "kld", return_value={"kld": 0.005}) as kld:
            root = Path(tmp)
            model = root / "model.gguf"
            model.write_bytes(b"mock GGUF")
            for quality_cache, expected in ((None, ()), ("q8_0", ("-ctk", "q8_0", "-ctv", "q8_0"))):
                evaluate.evaluate(runner, model, {"en": root / "en.kld"}, chunks=4, speed={}, cache="q8_0",
                                  directory=root, with_speed=False, quality_cache=quality_cache)
                self.assertEqual(kld.call_args.kwargs["extra"], expected)


class AllocatorTest(unittest.TestCase):
    def test_balanced_corpora_change_the_allocation_when_kld_scales_differ(self):
        groups = [taxonomy.Group(name, name, (0,), [name], ("q4_k", "q8_0"), 256)
                  for name in ("attention", "ffn")]
        shapes = {group.id: (256, 1) for group in groups}
        budget = groups[0].bytes_for("q8_0", shapes) + groups[1].bytes_for("q4_k", shapes)
        math_costs = {"attention": {"q4_k": 0.0, "q8_0": -0.004},
                      "ffn": {"q4_k": 0.0, "q8_0": -0.020}}
        wiki_costs = {"attention": {"q4_k": 0.0, "q8_0": -0.003},
                      "ffn": {"q4_k": 0.0, "q8_0": 0.0005}}
        balanced = allocator.balanced_costs({"math": math_costs, "wiki": wiki_costs}, {"math": 0.10, "wiki": 0.01})
        self.assertEqual(allocator.allocate(groups, shapes, math_costs, budget)["ffn"], "q8_0")
        self.assertEqual(allocator.allocate(groups, shapes, balanced, budget)["attention"], "q8_0")

    def groups(self):
        tensors = dense_tensors()
        quantizable = taxonomy.heuristic_quantizable(tensors)
        spec = {"type_palette": ["q3_k", "q4_k", "q5_k", "q6_k", "q8_0"], "groups": [],
                "layer_bands": {"edge": 2, "split": 2}}
        return taxonomy.classify(tensors, quantizable, spec), taxonomy.shapes_of(tensors)

    def test_budget_is_respected_and_sensitive_groups_get_bits(self):
        groups, shapes = self.groups()
        measured = {group.id: {"q8_0": -0.001, "q3_k": 0.002} for group in groups}
        measured["ffn_down.head"] = {"q8_0": -0.05, "q3_k": 0.2}
        costs = allocator.fit_costs(groups, "q4_k", measured)
        uniform = {group.id: "q4_k" for group in groups}
        budget = taxonomy.assignment_bytes(groups, uniform, shapes)
        chosen = allocator.allocate(groups, shapes, costs, budget)
        self.assertLessEqual(taxonomy.assignment_bytes(groups, chosen, shapes), budget)
        self.assertIn(chosen["ffn_down.head"], ("q6_k", "q8_0"))
        self.assertLessEqual(allocator.predicted(groups, costs, chosen), allocator.predicted(groups, costs, uniform))

    def test_more_budget_never_predicts_worse(self):
        groups, shapes = self.groups()
        measured = {group.id: {"q8_0": -0.001 * (i + 1), "q3_k": 0.003 * (i + 1)} for i, group in enumerate(groups)}
        costs = allocator.fit_costs(groups, "q4_k", measured)
        small = taxonomy.assignment_bytes(groups, {g.id: "q3_k" for g in groups}, shapes)
        large = taxonomy.assignment_bytes(groups, {g.id: "q8_0" for g in groups}, shapes)
        predictions = [allocator.predicted(groups, costs, allocator.allocate(groups, shapes, costs, budget))
                       for budget in (small, (small + large) // 2, large)]
        self.assertEqual(predictions, sorted(predictions, reverse=True))
        with self.assertRaisesRegex(ValueError, "cannot fit"):
            allocator.allocate(groups, shapes, costs, small // 2)


class ParetoTest(unittest.TestCase):
    def test_strict_throughput_requires_every_matching_cell(self):
        def point(name, kld, cells):
            measured = {cell: {"median_tps": tps, "samples_tps": [tps]} for cell, tps in cells.items()}
            receipt = {"bytes": 900, "quality": {"kld": kld}, "speed": {"cells": measured}}
            return pareto.Point.from_receipt(name, receipt)

        rates = {"d0-p0-g128": 10.0, "d0-p512-g0": 200.0, "d4096-p0-g128": 9.0}
        ref = point("ref", 0.030, rates)
        rule = {"all_speed_cells_no_worse": True}
        self.assertTrue(pareto.beats(point("match", 0.020, rates), ref, rule)[0])
        self.assertFalse(pareto.beats(point("slow", 0.020, {**rates, "d4096-p0-g128": 8.9}), ref, rule)[0])
        del rates["d4096-p0-g128"]
        self.assertFalse(pareto.beats(point("missing", 0.020, rates), ref, rule)[0])

    def test_front_keeps_the_prefill_tradeoff(self):
        small = pareto.Point("small", 900, 0.015, tps=11.0, prefill=400.0)
        fast = pareto.Point("fast", 950, 0.016, tps=10.0, prefill=520.0)
        slower = pareto.Point("slower", 960, 0.016, tps=10.0, prefill=510.0)
        self.assertEqual([p.id for p in pareto.front([small, fast, slower])], ["small", "fast"])

    def test_noise_aware_dominance(self):
        ref = pareto.Point("ref", 1000, 0.030, 0.001, 10.0, (9.9, 10.0, 10.1), "reference")
        better = pareto.Point("a", 990, 0.020, 0.001, 10.0, (9.9, 10.0, 10.1))
        noisy = pareto.Point("b", 1000, 0.029, 0.001, 10.0, (9.9, 10.0, 10.1))
        slower = pareto.Point("c", 900, 0.020, 0.001, 8.0, (7.9, 8.0, 8.1))
        self.assertTrue(pareto.dominates(better, ref))
        self.assertFalse(pareto.dominates(noisy, ref))
        self.assertFalse(pareto.dominates(slower, ref))
        self.assertEqual({p.id for p in pareto.front([ref, better, noisy, slower])}, {"a", "c"})
        summary = pareto.report([better, noisy, slower], [ref])
        self.assertTrue(summary["all_references_beaten"])
        self.assertEqual(summary["references"][0]["best"]["id"], "a")
        self.assertIn("| `ref` |", pareto.markdown(summary, [ref, better, noisy, slower]))


class QueueTest(unittest.TestCase):
    def test_worker_tolerates_another_worker_moving_a_listed_trial(self):
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(thread_name_prefix="starting") as pool:
            queue = Queue(Path(tmp))
            first = queue.add("kld-base", "setup", {"corpus": "en"})
            listed, moved = Event(), Event()
            original = queue_module.read_json

            def delayed_read(path):
                from threading import current_thread

                if path == queue.path("pending", first) and current_thread().name.startswith("starting"):
                    listed.set()
                    if not moved.wait(5):
                        raise AssertionError("competing worker did not finish")
                return original(path)

            with patch.object(queue_module, "read_json", side_effect=delayed_read):
                slow = pool.submit(queue.claim, owner="first")
                self.assertTrue(listed.wait(5))
                try:
                    self.assertEqual(queue.claim(owner="second")["id"], first)
                finally:
                    moved.set()
                self.assertIsNone(slow.result(timeout=5))

    def test_reclaimed_trial_rejects_old_receipts_and_heartbeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = Queue(Path(tmp))
            tid = queue.add("kld-base", "setup", {"corpus": "en"})
            old = queue.claim(owner="old")
            self.assertEqual(queue.requeue_expired(now=10**12), [tid])
            new = queue.claim(owner="new")
            queue.touch(tid, "old", old["claim_token"])
            self.assertNotEqual(queue.get(tid)["claim_token"], old["claim_token"])
            self.assertFalse(queue.finish(old, {"owner": "old"}))
            self.assertTrue(queue.finish(new, {"owner": "new"}))
            self.assertEqual(queue.receipt(tid), {"owner": "new"})

    def test_claims_respect_dependencies_nodes_and_leases(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = Queue(Path(tmp))
            first = queue.add("kld-base", "setup", {"corpus": "en"})
            self.assertEqual(queue.add("kld-base", "seed", {"corpus": "en"}), first)
            second = queue.add("candidate", "seed", {"rules": "x"}, requires=[first])
            pooled = queue.add("candidate", "seed", {"rules": "y"}, nodes=2)
            self.assertEqual(queue.claim()["id"], first)
            self.assertIsNone(queue.claim())
            self.assertEqual(queue.requeue_expired(lease_seconds=3600), [])
            self.assertEqual(queue.requeue_expired(now=10**12), [first])
            claimed = queue.claim()
            queue.finish(claimed, {"ok": True})
            self.assertEqual(queue.receipt(first), {"ok": True})
            self.assertEqual(queue.claim()["id"], second)
            self.assertEqual(queue.claim(nodes=2)["id"], pooled)
            queue.fail(queue.get(pooled), "boom")
            self.assertEqual(queue.retry_failed(), [pooled])
            self.assertFalse(queue.phase_done("seed"))


class CalibrationTest(unittest.TestCase):
    def test_default_corpus_is_unchanged_and_variants_differ(self):
        for index in (0, 7, 255):
            self.assertEqual(variant_records("synthetic-v1", index), "\n".join(records(index)) + "\n")
        chat = variant_records("chat-v1", 3)
        self.assertIn("<|user|>", chat)
        self.assertIn("<|assistant|>", chat)
        self.assertNotEqual(variant_records("mixed-v1", 2), variant_records("mixed-v1", 3))


class FakeWorker:
    """Score trials from a hidden per-group sensitivity, like a GPU worker would measure them."""

    def __init__(self, store, weights):
        self.store, self.queue = store, Queue(store)
        groups, shapes, fixed = search.load_groups(store, None)
        self.groups, self.shapes, self.fixed = groups, shapes, fixed
        self.names = [name for group in groups for name in group.tensors]
        self.weights = weights

    def kld_model(self, types):
        return sum(self.weights.get(name.split(".")[2] if name.startswith("blk.") else name, 1.0) *
                   allocator.noise(types[name]) for name in self.names)

    def factor(self, payload):
        """Calibration or source effect on candidate KLD (none by default)."""
        return 1.0

    def score(self, rules):
        types = apply_rules(rules, self.names)
        size = self.fixed + sum(ggml.tensor_bytes(self.shapes[name], types[name])[0] for name in self.names)
        return size, self.kld_model(types)

    def run(self):
        while (trial := self.queue.claim()) is not None:
            payload = trial["payload"]
            if trial["kind"] in ("kld-base", "imatrix"):
                if trial["kind"] == "imatrix":
                    path = worker_module.imatrix_path(self.store, payload["calibration"], payload.get("source"))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(f"imatrix {payload}".encode())
                receipt = {"schema": 1}
            else:
                if trial["kind"] == "reference":
                    # A uniform Q4_K file with a worse calibration than ours.
                    size, kld = self.score(taxonomy.types_lines(self.groups, {g.id: "q4_k" for g in self.groups}))
                    kld *= 1.25
                else:
                    size, kld = self.score(payload["rules"])
                    kld *= self.factor(payload)
                if payload["fidelity"] == "full":
                    kld *= 1.02
                tps = 1e6 / size
                receipt = {"bytes": size, "quality": {"kld": kld, "kld_se": kld * 0.002},
                           "fidelity": payload["fidelity"], "assignment": payload.get("assignment")}
                if payload.get("speed"):
                    receipt["speed"] = {"cells": {"d0-p0-g128": {"median_tps": tps,
                                                                  "samples_tps": [tps * 0.999, tps, tps * 1.001]}}}
            self.queue.finish(trial, receipt)


class SearchFlowTest(unittest.TestCase):
    def test_full_search_beats_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tensors = dense_tensors()
            reference = write_gguf(root / "reference.gguf", tensors)
            ref_dir = root / "refs" / "ref-a"
            ref_dir.mkdir(parents=True)
            ref_file = write_gguf(ref_dir / "ref.gguf", dense_tensors(kind=Q4_K))
            spec = spec_dict(
                references=[{"id": "ref-a", "kind": "unsloth", "repo": "owner/repo", "revision": "a" * 40,
                             "files": [{"path": "ref.gguf", **identity(ref_file)}]}],
                type_palette=["q3_k", "q4_k", "q5_k", "q6_k", "q8_0"], calibration=["synthetic-v1", "chat-v1"],
                layer_bands={"edge": 2, "split": 2}, eval={"corpora": ["chat"]},
                budget={"refine_trials": 16, "sensitivity_types": ["q8_0", "q3_k"]})
            spec_path = root / "spec.json"
            spec_path.write_text(json.dumps(spec))
            held_out = root / "held-out.txt"
            held_out.write_text("\n\n".join(f"Held-out paragraph {i} about tides and ferries." for i in range(40)))
            args = Namespace(spec=str(spec_path), store=root / "store", reference=reference, references=root / "refs",
                             corpus=[f"chat={held_out}"], corpora=None, imatrix=None, threads=4, hash_reference=False)
            with patch.object(evaluate, "tool_identity", return_value={"llama-quantize.bin": "0" * 64}), \
                    patch.object(evaluate.Runner, "dry_run", return_value=dry_run_log(tensors)):
                created = search.init(args)
            self.assertGreater(created["groups"], 10)
            weights = {"ffn_down": 40.0, "attn_v": 20.0}
            worker = FakeWorker(root / "store", weights)
            # The replica of the reference's mix is a seed.
            seeds = [t["meta"].get("origin") for t in worker.queue.list("pending")]
            self.assertIn("replica:ref-a@bf16/synthetic-v1", seeds)
            result = None
            for _ in range(60):
                worker.run()
                result = search.step(root / "store", worker.queue)
                if result["status"] == "complete":
                    break
            self.assertEqual(result["status"], "complete", result)
            self.assertFalse(result["failed"])
            report = json.loads((root / "store" / "report.json").read_text())
            self.assertEqual(report["fidelity"], "full")
            self.assertTrue(report["all_references_beaten"])
            attribution = report["attribution"][0]
            self.assertIsNotNone(attribution["replica"])
            self.assertLess(attribution["calibration_delta"], 0)
            self.assertLessEqual(attribution["allocation_delta"], 0)
            self.assertIn("Gap attribution", (root / "store" / "report.md").read_text())
            phases = {t["phase"] for t in worker.queue.list("done")}
            self.assertTrue({"setup", "screen", "seed", "sensitivity", "allocate", "refine", "calibration", "final"} <= phases)
            allocation = json.loads((root / "store" / "allocation.json").read_text())
            self.assertTrue(allocation["plans"])
            self.assertIn("q3_k", allocation["efficiency"])

            # Promotion writes the shipped recipe format, which model build already validates.
            winner = report["references"][0]["best"]["id"]
            checkout = root / "checkout"
            (checkout / "catalog").mkdir(parents=True)
            (checkout / "recipes").mkdir()
            (checkout / "recipes" / "gemma-4-31b.json").write_text(
                (ASSETS / "recipes/gemma-4-31b.json").read_text(encoding="utf-8"), encoding="utf-8")
            receipt_path = worker.queue.trial_dir(winner) / "receipt.json"
            saved_receipt = receipt_path.read_text(encoding="utf-8")
            receipt = json.loads(saved_receipt)
            receipt["quality"]["kld"] *= 100
            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "measured win"):
                promote.promote(Namespace(store=root / "store", trial=winner, tier=[1], rules_name=None,
                                          checkout=checkout, allow_screen=False))
            self.assertFalse(list((checkout / "catalog").glob("*.types")))
            receipt_path.write_text(saved_receipt, encoding="utf-8")
            promoted = promote.promote(Namespace(store=root / "store", trial=winner, tier=[1], rules_name=None,
                                                 checkout=checkout, allow_screen=False))
            recipe = json.loads((checkout / "recipes" / "gemma-4-31b.json").read_text())
            pinned = recipe["variants"]["1"].pop("imatrix")
            rules_path = Path(promoted["rules"])
            self.assertRegex(rules_path.name, r"^gemma-4-31b-search-[a-f0-9]{16}\.types$")
            self.assertEqual(recipe["variants"]["1"], {"quant": "Q4_K_M", "output_gib": 22,
                                                       "rules": rules_path.name, "context": 32768, "slots": 1,
                                                       "placement": "head", "request_timeout_seconds": 900})
            self.assertEqual(pinned["sha256"], promoted["imatrix_sha256"])
            self.assertEqual(Path(promoted["imatrix"]).parent, (root / "store" / "promoted").resolve())
            self.assertEqual(recipe["variants"]["2"]["quant"], "Q4_K_M")
            rules = rules_path.read_text()
            names = [name for group in worker.groups for name in group.tensors]
            self.assertTrue(all(apply_rules(rules, names).values()))
            self.assertEqual(promoted["tiers"], ["1"])
            legacy = checkout / "catalog" / "gemma-4-31b-shared.types"
            legacy.write_text("token_embd.weight=q8_0\n")
            recipe["variants"]["2"]["rules"] = legacy.name
            recipe_path = checkout / "recipes" / "gemma-4-31b.json"
            recipe_path.write_text(json.dumps(recipe))
            with self.assertRaisesRegex(ValueError, "used by an unselected tier"):
                promote.promote(Namespace(store=root / "store", trial=winner, tier=[1], rules_name=legacy.name,
                                          checkout=checkout, allow_screen=False))
            self.assertEqual(legacy.read_text(), "token_embd.weight=q8_0\n")
            screen = next(t["id"] for t in worker.queue.list("done") if t["phase"] == "refine")
            with self.assertRaisesRegex(ValueError, "full-fidelity"):
                promote.promote(Namespace(store=root / "store", trial=screen, tier=[1], rules_name=None,
                                          checkout=checkout, allow_screen=False))


if __name__ == "__main__":
    unittest.main()
