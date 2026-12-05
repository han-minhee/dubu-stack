from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_catalog import tensor_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "catalog"))
from dubu_llm.catalog import pipeline
from dubu_llm.catalog.checkpoint import LOCK, publisher_source
from dubu_llm.catalog.reference_receipt import check_flash_quantization, check_minimax_matrix, load_receipt, make_receipt, validate_reference_geometry


def minimax_expert_tensors():
    return {
        f"blk.{layer}.ffn_{projection}_exps.weight": (shape, 40)
        for layer in range(3, 60)
        for projection, shape in (
            ("gate", [6144, 3072, 128]), ("down", [3072, 6144, 128]), ("up", [6144, 3072, 128]),
        )
    }


def write_matrix_header(path, tensors):
    def string(value):
        return struct.pack("<Q", len(value)) + value.encode("ascii")

    header = (b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1)
              + string("general.type") + struct.pack("<I", 8) + string("imatrix"))
    offset = 0
    for name, (shape, kind) in tensors.items():
        offset = pipeline.aligned(offset, 32)
        header += (string(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
                   + struct.pack("<IQ", kind, offset))
        offset += pipeline.row_size(shape[0], kind) * shape[1]
    path.write_bytes(header)
    return pipeline.aligned(len(header), 32) + offset


class PipelineTest(unittest.TestCase):
    def plan(self, path, **overrides):
        options = dict(nodes=(1, 2), context=4096, slots=1, cache="q8_0", layout=None,
                       generation_only=False, lazy=False)
        return pipeline.prepare(path, "test-model", **(options | overrides))

    def test_quantizer_names_resume_the_existing_tier_option_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            variant, recipe = "my-model-2node", "Q4_K_M"
            current = f"{variant}-{recipe}"
            self.assertEqual(pipeline.quant_basename(work, variant, recipe), current)
            lock = work / "calibration-options.txt"
            # Bash printf %q escapes spaces in any of the preceding paths.
            prefix = r"/reference\ model.gguf /calibration\ corpus.txt /tools/llama-imatrix /tools/llama-quantize "
            for stored in (variant, current):
                with self.subTest(stored=stored):
                    raw = f"{prefix}{stored} {recipe} 32\n"
                    lock.write_text(raw, encoding="utf-8")
                    self.assertEqual(pipeline.quant_basename(work, variant, recipe), stored)
                    self.assertEqual(lock.read_text(encoding="utf-8"), raw)
            with self.assertRaisesRegex(ValueError, "unexpected locked artifact name"):
                pipeline.quant_basename(work, variant, "Q5_K_M")

    def test_quantization_candidates_keep_tier_embeddings_and_lock_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.gguf"
            path.write_bytes(tensor_file())
            plan, _, profile = self.plan(path, nodes=(1, 2, 4), load_mode="dio")
            self.assertEqual([item["nodes"] for item in plan["variants"]], [1, 2, 4])
            self.assertEqual(plan["load_mode"], "dio")
            self.assertEqual(plan["variants"][0]["estimate"]["recipe"], "Q8_0")
            manifest = pipeline.finalize(plan["variants"][0], profile, [path], generation_only=False, lazy=False)
            self.assertEqual(manifest["status"], "candidate")
            self.assertEqual(manifest["models"][0]["load_mode"], "dio")
            self.assertEqual(manifest["models"][0]["files"][0]["sha256"], pipeline.digest_file(path))
            self.assertEqual(manifest["models"][1]["id"], "qwen3-embedding-0.6b")
            four_node = pipeline.finalize(plan["variants"][2], profile, [path], generation_only=False, lazy=False)
            self.assertEqual(four_node["nodes"], 4)
            self.assertEqual(four_node["reserve_gib"], [12, 8, 8, 8])
            self.assertEqual(four_node["models"][0]["id"], "test-model-4node")

    def test_minimax_q3_estimate_accounts_for_native_down_types(self):
        shape = (256, 32, 128)
        tensors = {
            "blk.2.ffn_down.weight": (shape, 0),
            "blk.3.ffn_down_exps.weight": (shape, 0),
            "blk.3.ffn_down_shexp.weight": (shape, 0),
            "blk.3.ffn_up_exps.weight": (shape, 0),
        }
        fields = {"general.architecture": "minimax-m3", "minimax-m3.block_count": 60}
        q3 = next(recipe for recipe in pipeline.RECIPES if recipe.name == "Q3_K_M")
        types = (13, 12, 12, 11)
        expected_bytes = sum(pipeline.row_size(256, kind) * 32 * 128 for kind in types)
        self.assertEqual(pipeline.estimate(tensors, q3, False, fields=fields)["estimated_resident_bytes"],
                         expected_bytes)

    def test_complex_layout_requires_explicit_geometry_and_accepts_16_kib_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.gguf"
            data = tensor_file(architecture="deepseek41", **{"general.alignment": 16384})
            path.write_bytes(data[:-34].ljust(16384, b"\0") + data[-34:])
            plan, _, _ = self.plan(path)
            self.assertEqual(plan["status"], "requires-kv-layout")
            layout = {"context": 4096, "slots": 1, "cache": "q8_0",
                      "kv_layout": [{"layer": 0, "cells": 64, "k": 32, "v": 0}]}
            plan, _, _ = self.plan(path, layout=layout)
            self.assertEqual(plan["kv_bytes"], 64 * 34)
            with self.assertRaisesRegex(ValueError, "must match"):
                self.plan(path, layout=layout, slots=2)

    def test_qwen_hybrid_kv_uses_dense_trunk_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.gguf"
            path.write_bytes(tensor_file(architecture="qwen35", **{
                "qwen35.block_count": 9, "qwen35.nextn_predict_layers": 1,
                "qwen35.attention.key_length": 256, "qwen35.attention.value_length": 256,
            }))
            plan, _, _ = self.plan(path, slots=4)
            self.assertEqual(plan["kv_bytes"], 2 * 4 * 4096 * 2 * (1024 // 32) * 34)

    def test_rejects_legacy_pack_without_context_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.gguf"
            path.write_bytes(tensor_file(architecture="deepseek41", **{"deepseek41.context_length": 0}))
            plan, _, _ = self.plan(path)
            self.assertEqual(plan["status"], "incompatible-reference")

    def test_qwen_flash_counts_main_and_qsa_rows_at_full_cell_count(self):
        fields = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 48,
                  "qwen4exp.context_length": 262144, "qwen4exp.attention.head_count_kv": 2,
                  "qwen4exp.attention.key_length": 256, "qwen4exp.attention.value_length": 256,
                  "qwen4exp.attention.indexer.key_length": 128,
                  "qwen4exp.attention.compress_ratios": [0, 0, 0, 4] * 12}
        profile = pipeline.profile_for("qwen-flash", fields, 4096, 4, "q8_0", None)
        self.assertEqual(profile["kv_bytes"], 267386880)

    def test_minimax_msa_counts_index_values_and_legacy_dense_layers(self):
        fields = {"general.architecture": "minimax-m3", "minimax-m3.block_count": 60,
                  "minimax-m3.context_length": 1048576, "minimax-m3.leading_dense_block_count": 3,
                  "minimax-m3.attention.head_count_kv": 4, "minimax-m3.attention.key_length": 128,
                  "minimax-m3.attention.value_length": 128, "minimax-m3.attention.indexer.key_length": 128}
        key = "minimax-m3.attention.indexer.types"
        profile = pipeline.profile_for("minimax", fields | {key: [True] * 60}, 4096, 4, "q8_0", None)
        self.assertEqual(profile["kv_bytes"], 1336934400)
        legacy = pipeline.profile_for("minimax", fields, 4096, 4, "q8_0", None)
        self.assertEqual(legacy["kv_bytes"], 1323565056)
        with self.assertRaisesRegex(ValueError, "indexer mask"):
            pipeline.profile_for("minimax", fields | {key: [True]}, 4096, 4, "q8_0", None)

    def test_recipe_selection_honors_explicit_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.gguf"
            path.write_bytes(tensor_file())
            plan, _, _ = self.plan(path, recipe_name="Q4_K_S")
            self.assertEqual([v["estimate"]["recipe"] for v in plan["variants"]], ["Q4_K_S", "Q4_K_S"])

    def test_requantization_follows_tensor_types_when_file_metadata_disagrees(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.gguf"
            for tensor_type, file_type, requires_requantize in ((30, 39, False), (8, 32, True), (43, 32, True)):
                with self.subTest(tensor_type=tensor_type, file_type=file_type):
                    path.write_bytes(tensor_file(tensor_type=tensor_type, **{"general.file_type": file_type}))
                    plan, _, _ = self.plan(path)
                    self.assertEqual(plan["requires_requantize"], requires_requantize)

    def test_solver_target_is_planned_only_within_the_tier_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.gguf"
            path.write_bytes(tensor_file())
            plan, _, _ = self.plan(path, target_gib=100)
            one, two = plan["variants"]
            self.assertEqual(one["status"], "infeasible")
            self.assertIsNone(one["estimate"])
            self.assertEqual(two["target_artifact_bytes"], 100 * pipeline.GIB)
            self.assertEqual(two["estimate"], {"recipe": "solver"})

    def test_head_placement_cannot_use_worker_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.gguf"
            path.write_bytes(tensor_file())
            plan, _, profile = self.plan(path, nodes=(2,), placement="head", target_gib=120)
            self.assertEqual(plan["variants"][0]["status"], "infeasible")
            self.assertEqual(profile["placement"], "head")
            plan, _, profile = self.plan(path, nodes=(2,), placement="head", generation_only=True,
                                         node_gib_list=(13, 9))
            with patch.object(pipeline, "resident_model_bytes", return_value=2 * pipeline.GIB):
                with self.assertRaisesRegex(ValueError, "actual output exceeds the tier memory budget"):
                    pipeline.finalize(plan["variants"][0], profile, [path], generation_only=True, lazy=False)

    def test_measured_gtt_uses_head_first_runtime_reserves_and_limits_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.gguf"
            path.write_bytes(tensor_file())
            nominal, _, _ = self.plan(path, nodes=(2,), target_gib=180)
            measured, _, _ = self.plan(path, nodes=(2,), node_gib_list=(95, 95), target_gib=180)
            variant = measured["variants"][0]
            self.assertEqual(nominal["variants"][0]["status"], "planned")
            self.assertEqual(variant["status"], "infeasible")
            self.assertEqual(variant["node_gib_list"], [95, 95])
            self.assertEqual(variant["generation_split_gib"], [81, 87])
            self.assertEqual(variant["available_weight_bytes"], 168 * pipeline.GIB - measured["kv_bytes"])
            with self.assertRaisesRegex(ValueError, "single node tier"):
                self.plan(path, node_gib_list=(95, 95))
            for capacities in ((95,), (95, 110), (95, 8)):
                with self.subTest(capacities=capacities), self.assertRaisesRegex(ValueError, "GTT"):
                    self.plan(path, nodes=(2,), node_gib_list=capacities)

            small, _, profile = self.plan(path, nodes=(2,), generation_only=True, node_gib_list=(13, 9))
            with patch.object(pipeline, "resident_model_bytes", return_value=2 * pipeline.GIB):
                with self.assertRaisesRegex(ValueError, "actual output exceeds the tier memory budget"):
                    pipeline.finalize(small["variants"][0], profile, [path], generation_only=True, lazy=False)

    def test_native_fixed_recipe_sizing_uses_the_deployed_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.gguf"
            path.write_bytes(tensor_file(tensor_type=0))
            rules = Path(tmp) / "protected.types"
            rule_log = "llama_model_quantize_impl: quant size  = 162009.59 MiB ( 3.1889 BPW)\n"
            with patch.object(pipeline.subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], 0, stdout=rule_log)) as run:
                plan, _, _ = self.plan(path, nodes=(2,), node_gib_list=(95, 95), native_dry_run=True,
                                       rules=rules, recipe_name="Q3_K_M")
            self.assertEqual(run.call_args.args[0], ["llama-quantize.bin", "--dry-run", "--tensor-type-file",
                                                     str(rules), str(path), "Q3_K_M"])
            selection = plan["variants"][0]["estimate"]
            self.assertEqual(selection["size_source"], "native-dry-run")
            self.assertGreater(selection["estimated_resident_bytes"], 162009.59 * 1024 ** 2)

    def test_native_lazy_estimate_deducts_output_lookup_and_checks_log(self):
        recipe = next(recipe for recipe in pipeline.RECIPES if recipe.name == "IQ4_NL")
        first = Path("reference-00001-of-00002.gguf")
        output = "llama_model_quantize_impl: quant size  = 98062.33 MiB ( 4.0310 BPW)\n"
        lookup = ("[ 72/1176] per_layer_token_embd.weight - [160, 320001536, 1, 1], "
                  "type = bf16, size = 97656.72 MiB -> 27465.95 MiB (q4_0)\n")
        with patch.object(pipeline.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=lookup + output)) as run:
            estimate = pipeline.estimate_native(first, recipe, True, None, True)
        self.assertEqual(run.call_args.args[0][1:4], ["--dry-run", "--keep-split", "--allow-requantize"])
        self.assertAlmostEqual(estimate["estimated_resident_bytes"] / 1024 ** 2, 70596.40, places=2)
        with patch.object(pipeline.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=output)):
            with self.assertRaisesRegex(ValueError, "did not report one lazy lookup size"):
                pipeline.estimate_native(first, recipe, True, None, True)

    def test_solver_passes_target_and_rules_to_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reference = directory / "reference.gguf"
            reference.write_bytes(tensor_file())
            corpus = directory / "corpus.txt"
            corpus.write_text("test corpus", encoding="utf-8")
            rules = directory / "test.types"
            rules.write_text("attn=q8_0\n", encoding="utf-8")
            candidate = directory / "candidate.gguf"
            candidate.write_bytes(tensor_file())
            with patch.object(pipeline.subprocess, "run") as run:
                files = pipeline.quantize(reference, directory, "candidate", "solver", 90 * pipeline.GIB,
                                          corpus, False, False, target_gib=18, rules=rules)
            self.assertEqual(files, [candidate])
            self.assertEqual(run.call_args.args[0][-2], "18")
            self.assertEqual(run.call_args.kwargs["env"]["DUBU_QUANT_TYPE"], "solver")
            self.assertEqual(run.call_args.kwargs["env"]["DUBU_QUANT_RULES_FILE"], str(rules))

    def test_conversion_receipt_keeps_locked_publisher_and_complete_shard_set(self):
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        model = "qwen3-8-27b"
        source, files = publisher_source(model, lock)
        publisher = {**source, "files": files, "bytes": sum(item["bytes"] for item in files)}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = [root / f"reference-{part:05d}-of-00002.gguf" for part in (1, 2)]
            for part, path in enumerate(files):
                path.write_bytes(bytes([part]))
            checksums = root / "reference.sha256"
            lines = [f"{pipeline.digest_file(path)}  {path.name}\n" for path in files]
            checksums.write_text("".join(lines), encoding="ascii")
            result = make_receipt(publisher, checksums, lock)
            recorded = root / "conversion-receipt.json"
            recorded.write_text(json.dumps(result), encoding="utf-8")
            binding = load_receipt(recorded, files[0], model, lock)
            self.assertEqual(binding.reference_hashes, tuple(line.split()[0] for line in lines))
            with self.assertRaisesRegex(ValueError, "locked checkpoint"):
                load_receipt(recorded, files[0], "inkling-2-mini", lock)
            checksums.write_text(lines[0], encoding="ascii")
            with self.assertRaisesRegex(ValueError, "complete canonical shard set"):
                make_receipt(publisher, checksums, lock)

    def test_locked_minimax_reference_requires_exact_packed_expert_geometry(self):
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        model = "minimax-m3-1-flash"
        fields = {"general.architecture": "minimax-m3"}
        tensors = minimax_expert_tensors()
        tensors["blk.3.ffn_gate_exps.scale"] = ([128], 0)
        validate_reference_geometry(model, lock, fields, tensors)
        wrong_block = dict(tensors)
        wrong_block["blk.60.ffn_gate_exps.weight"] = wrong_block.pop("blk.59.ffn_gate_exps.weight")
        with self.assertRaisesRegex(ValueError, "unexpected MiniMax expert tensor"):
            validate_reference_geometry(model, lock, fields, wrong_block)
        with self.assertRaisesRegex(ValueError, "invalid MiniMax NVFP4 expert geometry"):
            validate_reference_geometry(model, lock, fields, {
                **tensors, "blk.3.ffn_down_exps.weight": ([6144, 3072, 128], 40),
            })
        with self.assertRaisesRegex(ValueError, "invalid MiniMax F32 expert scale geometry"):
            validate_reference_geometry(model, lock, fields, {
                **tensors, "blk.3.ffn_gate_exps.input_scale": ([127], 0),
            })

    def test_minimax_iq3_xxs_preflight_checks_header_geometry_without_payload(self):
        reference_tensors = minimax_expert_tensors()
        matrix_tensors = {
            f"{name}.{suffix}": (dimensions, 0)
            for name, ([width, _, experts], _) in reference_tensors.items()
            for suffix, dimensions in (("counts", [1, experts]), ("in_sum2", [width, experts]))
        }
        with tempfile.TemporaryDirectory() as tmp:
            reference, matrix = Path(tmp) / "reference.gguf", Path(tmp) / "calibration.imatrix"
            with patch("dubu_llm.catalog.reference_receipt.inventory", return_value=(
                {"general.architecture": "minimax-m3"}, reference_tensors, 0,
            )):
                def check(tensors):
                    size = write_matrix_header(matrix, tensors)
                    # Represent large payload ranges without writing or reading any of them.
                    with patch.object(Path, "stat", return_value=SimpleNamespace(st_size=size)):
                        check_minimax_matrix(reference, matrix)

                check(matrix_tensors)
                gate = "blk.3.ffn_gate_exps.weight"
                down = "blk.59.ffn_down_exps.weight"
                without_counts = dict(matrix_tensors)
                del without_counts[f"{gate}.counts"]
                with self.assertRaisesRegex(ValueError, rf"missing or malformed.*{gate}"):
                    check(without_counts)
                with self.assertRaisesRegex(ValueError, rf"missing or malformed.*{down}"):
                    check({**matrix_tensors, f"{down}.in_sum2": ([6144, 128], 0)})
                with self.assertRaisesRegex(ValueError, rf"missing or malformed.*{down}"):
                    check({**matrix_tensors, f"{down}.in_sum2": ([3072, 128], 1)})
                matrix.write_bytes(b"GGUF\x03\x00\x00\x00")
                with self.assertRaisesRegex(ValueError, "GGUF header exceeds bounds"):
                    check_minimax_matrix(reference, matrix)

    def test_flash_preflight_checks_native_layout_and_calibration(self):
        complete = (
            "llama_model_quantize_impl:     blk.48.ffn_gate_exps.weight\n"
            "[   1/3] blk.48.ffn_gate_exps.weight - [2560, 640, 512, 1], type = bf16, size = 1600.00 MiB -> 450.00 MiB (q4_K)\n"
            "[   2/3] blk.48.ffn_up_exps.weight - [2560, 640, 512, 1], type = bf16, size = 1600.00 MiB -> 450.00 MiB (q4_K)\n"
            "[   3/3] blk.48.ffn_up_exps.scale - [512, 1, 1, 1], type = f32, size = 0.00 MiB\n"
            "llama_model_quantize_impl: quant size  = 84791.36 MiB ( 3.9614 BPW)\n"
        )
        check_flash_quantization(complete, 105)
        with self.assertRaisesRegex(ValueError, "requires calibration"):
            check_flash_quantization(complete.replace("(q4_K)", "(iq3_xxs)", 1), 105)
        with self.assertRaisesRegex(ValueError, "every tensor"):
            check_flash_quantization(complete.replace("3/3", "4/4"), 105)
        with self.assertRaisesRegex(ValueError, "output budget"):
            check_flash_quantization(complete, 80)

    def test_minimax_iq3_xxs_preflight_preserves_legacy_and_other_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "reference.gguf"
            matrix = Path(tmp) / "calibration.imatrix"
            with patch("dubu_llm.catalog.reference_receipt.inventory", side_effect=AssertionError("must not inspect weights")):
                matrix.write_bytes(b"legacy format")
                check_minimax_matrix(reference, matrix)
            matrix.write_bytes(b"GGUF")
            reference.write_bytes(tensor_file())
            check_minimax_matrix(reference, matrix)
            reference.write_bytes(tensor_file(architecture="minimax-m3"))
            check_minimax_matrix(reference, matrix)

    @unittest.skipUnless(sys.platform.startswith("linux"), "calibration runs on Linux")
    def test_calibration_checks_minimax_before_candidate_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "tools"
            tools.mkdir()
            binaries = {
                "df": 'printf "\nname 1 1 1000000000 1 mount\n"',
                "llama-imatrix.bin": 'while [[ $1 != -o ]]; do shift; done\nprintf "test matrix\n" > "$2"',
                "python3": ('[[ $# == 4 && -f $1 && $2 == --check-minimax-matrix && $4 == calibration.imatrix && -s $4 ]]\n'
                            '[[ ! -e .quantize ]]\nprintf "preflight\n" >&2\nexit "${DUBU_TEST_PREFLIGHT_EXIT:-0}"'),
                "llama-quantize.bin": 'printf "quantizer\n" >&2\ncp -- "${@: -3:1}" "${@: -2:1}"',
            }
            for name, body in binaries.items():
                executable = tools / name
                executable.write_text("#!/bin/bash\nset -eu\n" + body + "\n", encoding="utf-8")
                executable.chmod(0o700)
            reference, corpus = root / "reference.gguf", root / "corpus.txt"
            reference.write_bytes(tensor_file())
            corpus.write_text("test corpus\n", encoding="utf-8")
            env = {**os.environ, "PATH": f'{tools}:{os.environ["PATH"]}', "DUBU_QUANT_TYPE": "Q3_K_M",
                   "DUBU_QUANT_RULES_FILE": str(pipeline.ROOT / "catalog/minimax-m3-1-flash-gfx1151.types")}
            command = ["bash", "bin/calibrate.sh", str(reference), str(corpus), "1"]
            job = root / "quantization"
            job.mkdir()
            failed = subprocess.run([*command, str(job)], env=env | {"DUBU_TEST_PREFLIGHT_EXIT": "1"},
                                    capture_output=True, text=True, cwd=pipeline.ROOT)
            self.assertEqual(failed.returncode, 1)
            self.assertIn("preflight\n", failed.stderr)
            self.assertNotIn("quantizer\n", failed.stderr)
            self.assertFalse((job / ".quantize").exists())
            subprocess.run([*command, str(job)], env=env, check=True, cwd=pipeline.ROOT, capture_output=True)
            completed = subprocess.run([*command, str(job)], env=env | {"DUBU_TEST_PREFLIGHT_EXIT": "1"},
                                       check=True, cwd=pipeline.ROOT, capture_output=True, text=True)
            self.assertNotIn("preflight\n", completed.stderr)
            matrix_only = root / "matrix-only"
            matrix_only.mkdir()
            calibrated = subprocess.run([*command, str(matrix_only)], cwd=pipeline.ROOT, check=True,
                                        env=env | {"DUBU_CALIBRATION_ONLY": "1", "DUBU_TEST_PREFLIGHT_EXIT": "1"},
                                        capture_output=True, text=True)
            self.assertNotIn("preflight\n", calibrated.stderr)
            self.assertTrue((matrix_only / "calibration.imatrix").is_file())
            self.assertFalse((matrix_only / ".quantize").exists())

            alternative_rules = root / "custom.types"
            alternative_rules.write_bytes(Path(env["DUBU_QUANT_RULES_FILE"]).read_bytes() + b"\n")
            for variant, rules in (("custom", str(alternative_rules)), ("generic", "")):
                with self.subTest(rules=variant):
                    output = root / variant
                    output.mkdir()
                    generated = subprocess.run(
                        [*command, str(output)], check=True, cwd=pipeline.ROOT, capture_output=True, text=True,
                        env=env | {"DUBU_QUANT_RULES_FILE": rules, "DUBU_TEST_PREFLIGHT_EXIT": "1"},
                    )
                    self.assertNotIn("preflight\n", generated.stderr)
                    self.assertIn("quantizer\n", generated.stderr)

    def test_locked_flash_reference_requires_bf16_lookup_and_reachable_buckets(self):
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        model = "qwen3-8-flash-next"
        lookup = {"per_layer_token_embd.weight": ([160, 320_001_536], 30)}
        bucket_size = 20_000_096
        fields = {
            "general.architecture": "qwen4exp", "qwen4exp.embedding_length_per_layer_input": 160,
            "qwen4exp.ple.layers": [1], "qwen4exp.ple.ngram_size": 3, "qwen4exp.ple.heads_per_ngram": 8,
            "qwen4exp.ple.conv_kernel": 4, "qwen4exp.ple.layer_multipliers": [32, 64, 128],
            "qwen4exp.ple.head_offsets": [i * bucket_size for i in range(16)],
            "qwen4exp.ple.head_vocab_sizes": [bucket_size] * 16,
        }
        validate_reference_geometry(model, lock, fields, lookup)
        with self.assertRaisesRegex(ValueError, "invalid Flash Next BF16 lookup geometry"):
            validate_reference_geometry(model, lock, fields, {"per_layer_token_embd.weight": ([160, 320_001_536], 1)})
        with self.assertRaisesRegex(ValueError, "invalid Flash Next PLE layers"):
            validate_reference_geometry(model, lock, {**fields, "qwen4exp.ple.layers": [2]}, lookup)
        with self.assertRaisesRegex(ValueError, "PLE metadata head_offsets"):
            validate_reference_geometry(model, lock, {**fields, "qwen4exp.ple.head_offsets": [0] * 15}, lookup)
        with self.assertRaisesRegex(ValueError, "bucket extends beyond"):
            validate_reference_geometry(model, lock, {
                **fields, "qwen4exp.ple.head_vocab_sizes": [bucket_size + 1] * 16,
            }, lookup)

    def test_pipeline_checks_exact_geometry_only_for_receipt_bound_references(self):
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        model = "minimax-m3-1-flash"
        source, files = publisher_source(model, lock)
        publisher = {**source, "files": files, "bytes": sum(item["bytes"] for item in files)}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = root / "reference.gguf"
            reference.write_bytes(tensor_file())
            checksums = root / "reference.sha256"
            checksums.write_text(f"{pipeline.digest_file(reference)}  {reference.name}\n", encoding="ascii")
            receipt = root / "conversion-receipt.json"
            receipt.write_text(json.dumps(make_receipt(publisher, checksums, lock)), encoding="utf-8")
            command = ["pipeline.py", str(reference), str(root / "candidate"),
                       "--model-id", model, "--nodes", "1", "--plan-only"]
            with patch.object(sys, "argv", command), redirect_stdout(io.StringIO()) as output:
                self.assertIsNone(pipeline.main())
                self.assertEqual(json.loads(output.getvalue())["model_id"], model)
            with patch.object(sys, "argv", command + ["--conversion-receipt", str(receipt)]):
                with self.assertRaises(SystemExit) as failed, redirect_stderr(io.StringIO()) as error:
                    pipeline.main()
            self.assertEqual(failed.exception.code, 1)
            self.assertIn("publisher MiniMax reference must be minimax-m3", error.getvalue())

    @unittest.skipUnless(sys.platform.startswith("linux"), "calibration runs on Linux")
    def test_conversion_digest_is_checked_before_native_calibration(self):
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        model = "qwen3-8-27b"
        source, files = publisher_source(model, lock)
        publisher = {**source, "files": files, "bytes": sum(item["bytes"] for item in files)}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = root / "reference.gguf"
            raw = tensor_file(tensor_type=0)
            reference.write_bytes(raw)
            checksums = root / "reference.sha256"
            checksums.write_text(f"{pipeline.digest_file(reference)}  {reference.name}\n", encoding="ascii")
            receipt = root / "conversion-receipt.json"
            receipt.write_text(json.dumps(make_receipt(publisher, checksums, lock)), encoding="utf-8")
            tools = root / "tools"
            tools.mkdir()
            native_log = root / "native-runs"
            binaries = {"df": 'printf "\nname 1 1 1000000000 1 mount\n"',
                        "llama-imatrix.bin": 'echo run >> "$DUBU_TEST_RUNS"\n'
                                             'while [[ $1 != -o ]]; do shift; done\nprintf matrix > "$2"',
                        "llama-quantize.bin": 'cp -- "${@: -3:1}" "${@: -2:1}"'}
            for name, body in binaries.items():
                executable = tools / name
                executable.write_text(f"#!/bin/bash\nset -eu\n{body}\n", encoding="utf-8")
                executable.chmod(0o700)
            env = {**os.environ, "PATH": f'{tools}:{os.environ["PATH"]}', "DUBU_TEST_RUNS": str(native_log)}
            args = [sys.executable, "-m", "dubu_llm.catalog.pipeline", str(reference), str(root / "candidate"),
                    "--model-id", model, "--nodes", "1", "--target-gib", "1", "--conversion-receipt", str(receipt)]
            reference.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            rejected = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertEqual(rejected.returncode, 1)
            self.assertIn("reference shard SHA-256 differs", rejected.stderr)
            self.assertFalse(native_log.exists())
            reference.write_bytes(raw)
            successful = subprocess.run(args, env=env, capture_output=True, text=True, check=True)
            plan = json.loads(successful.stdout)
            self.assertEqual(plan["conversion_receipt_sha256"], pipeline.digest_file(receipt))
            self.assertEqual(plan["variants"][0]["status"], "candidate")
            self.assertEqual(native_log.read_text(), "run\n")

    @unittest.skipUnless(sys.platform.startswith("linux"), "calibration runs on Linux")
    def test_tiers_share_an_imatrix_and_keep_separate_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "tools"
            tools.mkdir()
            binaries = {
                "df": 'printf "\\nname 1 1 1000000000 1 mount\\n"',
                "llama-imatrix.bin": (
                    'printf "run\\n" >> "$DUBU_TEST_IMATRIX_COUNT"\n'
                    'printf "%s\\n" "$*" >> "$DUBU_TEST_IMATRIX_ARGS"\n'
                    'while [[ $1 != -o ]]; do shift; done\n'
                    'printf "test imatrix\\n" > "$2"'
                ),
                "llama-quantize.bin": (
                    'printf "%s\\n" "$*" >> "$DUBU_TEST_QUANT_ARGS"\n'
                    'if [[ ${!#} =~ ^[1-9][0-9]*$ ]]; then set -- "${@:1:$#-1}"; fi\n'
                    'cp -- "${@: -3:1}" "${@: -2:1}"'
                ),
            }
            for name, script in binaries.items():
                executable = tools / name
                executable.write_text("#!/bin/bash\nset -eu\n" + script + "\n", encoding="utf-8")
                executable.chmod(0o700)
            reference = root / "reference.gguf"
            reference.write_bytes(tensor_file(tensor_type=0))
            work, count, native_args = root / "jobs", root / "imatrix-count", root / "imatrix-args"
            quant_args = root / "quant-args"
            env = {**os.environ, "PATH": f'{tools}:{os.environ["PATH"]}',
                   "DUBU_TEST_IMATRIX_COUNT": str(count), "DUBU_TEST_IMATRIX_ARGS": str(native_args),
                   "DUBU_TEST_QUANT_ARGS": str(quant_args), "LC_ALL": "C"}
            env.pop("DUBU_QUANT_THREADS", None)
            command = [sys.executable, "-m", "dubu_llm.catalog.pipeline", str(reference), str(work),
                       "--model-id", "test-model", "--nodes", "1,2,4", "--target-gib", "1"]
            first = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
            variants = json.loads(first.stdout)["variants"]
            self.assertEqual([variant["status"] for variant in variants], ["candidate"] * 3)
            receipts = [Path(variant["manifest"]).parent / "calibration-results.sha256" for variant in variants]
            self.assertTrue(all(receipt.is_file() for receipt in receipts))
            self.assertEqual(len({receipt.read_text().splitlines()[0] for receipt in receipts}), 1)
            receipts[1].parent.rename(root / "previous-2node")
            subprocess.run(command, env=env, capture_output=True, text=True, check=True)
            self.assertEqual(count.read_text(), "run\n")
            self.assertTrue(receipts[1].is_file())
            self.assertEqual(receipts[1].read_bytes(), (root / "previous-2node" / receipts[1].name).read_bytes())
            self.assertEqual(list(work.glob(".imatrix-*")), [])

            origin = receipts[0].parent
            matched_env = env | {"DUBU_IMATRIX_SOURCE_JOB": str(origin), "DUBU_QUANT_THREADS": "4"}
            recipe_command = [*command[:3], str(root / "alternate"), "--model-id", "test-model",
                              "--nodes", "1", "--recipe", "Q4_K_S", "--corpus", str(work / "corpus.txt")]
            alternate = subprocess.run(recipe_command, env=matched_env, capture_output=True, text=True, check=True)
            revised = Path(json.loads(alternate.stdout)["variants"][0]["manifest"]).parent
            quant_calls = quant_args.read_text().splitlines()
            self.assertTrue(quant_calls[0].endswith(" F16"))
            self.assertTrue(quant_calls[-1].endswith(" Q4_K_S 4"))
            self.assertEqual((revised / "calibration-options.txt").read_text().split()[-1], "4")
            for threads, error in (("2", "options changed"), ("0", "invalid DUBU_QUANT_THREADS")):
                rejected = subprocess.run(recipe_command, env=matched_env | {"DUBU_QUANT_THREADS": threads},
                                          capture_output=True, text=True)
                self.assertEqual(rejected.returncode, 1)
                self.assertIn(error, rejected.stderr)
            self.assertEqual(quant_args.read_text().splitlines(), quant_calls)
            self.assertEqual((revised / "calibration-imatrix.sha256").read_bytes(),
                             (origin / "calibration-imatrix.sha256").read_bytes())
            self.assertEqual(count.read_text(), "run\n")

            (origin / "calibration.imatrix").write_bytes(b"damaged")
            recipe_command[3] = str(root / "damaged-origin")
            rejected = subprocess.run(recipe_command, env=matched_env, capture_output=True, text=True)
            self.assertEqual(rejected.returncode, 1)
            self.assertIn("did NOT match", rejected.stderr)
            self.assertEqual(count.read_text(), "run\n")

            matrix_job = root / "matrix-only"
            matrix_job.mkdir()
            calibration = ["bash", str(pipeline.ROOT / "bin/calibrate.sh"), str(reference),
                           str(work / "corpus.txt"), "999", str(matrix_job)]
            matrix_env = env | {"DUBU_CALIBRATION_ONLY": "1", "DUBU_CALIBRATION_CTX_SIZE": "512",
                                "DUBU_CALIBRATION_BATCH_SIZE": "512", "DUBU_CALIBRATION_UBATCH_SIZE": "128",
                                "DUBU_CALIBRATION_CHUNKS": "24", "DUBU_CALIBRATION_THREADS": "8",
                                "DUBU_CALIBRATION_FIT": "off"}
            subprocess.run(calibration, env=matrix_env, capture_output=True, text=True, check=True)
            expected = "--ctx-size 512 --batch-size 512 --ubatch-size 128 --chunks 24 --threads 8 --fit off"
            default_args, explicit_args = native_args.read_text().splitlines()
            self.assertNotIn("--ctx-size", default_args)
            self.assertTrue(explicit_args.endswith(expected))
            self.assertIn(expected, (matrix_job / "calibration-options.txt").read_text())
            different = subprocess.run(calibration, env=matrix_env | {"DUBU_CALIBRATION_CHUNKS": "1"},
                                       capture_output=True, text=True)
            self.assertEqual(different.returncode, 1)
            self.assertIn("options changed", different.stderr)
            invalid = subprocess.run(calibration, env=matrix_env | {"DUBU_CALIBRATION_BATCH_SIZE": "2147483648"},
                                     capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 1)
            self.assertIn("invalid DUBU_CALIBRATION_BATCH_SIZE", invalid.stderr)
            self.assertTrue((matrix_job / "calibration-imatrix.sha256").is_file())
            self.assertFalse((matrix_job / "calibration-results.sha256").exists())
            self.assertFalse((matrix_job / "candidate.gguf").exists())
            self.assertEqual(count.read_text(), "run\nrun\n")

            mirror = root / "mirror"
            mirror.mkdir()
            mirrored_reference = mirror / reference.name
            mirrored_reference.write_bytes(reference.read_bytes())
            mirrored_corpus = mirror / "corpus.txt"
            mirrored_corpus.write_bytes((work / "corpus.txt").read_bytes())
            portable = [*command[:2], str(mirrored_reference), str(root / "portable"),
                        "--model-id", "test-model", "--nodes", "1", "--target-gib", "1",
                        "--corpus", str(mirrored_corpus)]
            result = subprocess.run(portable, env=env | {"DUBU_IMATRIX_SOURCE_JOB": str(matrix_job)},
                                    capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["status"], "candidate")
            self.assertEqual(count.read_text(), "run\nrun\n")

            legacy = root / "legacy"
            legacy_tier = legacy / "test-model-1node"
            legacy_tier.mkdir(parents=True)
            corpus = work / "corpus.txt"
            legacy_env = env | {"DUBU_QUANT_BASENAME": legacy_tier.name, "DUBU_QUANT_TYPE": "solver",
                                "DUBU_IMATRIX_SOURCE_JOB": str(matrix_job)}
            subprocess.run(["bash", str(pipeline.ROOT / "bin/calibrate.sh"), str(reference), str(corpus),
                            "1", str(legacy_tier)], env=legacy_env, capture_output=True, text=True, check=True)
            lock = legacy_tier / "calibration-options.txt"
            original_lock = lock.read_bytes()
            previous_quant_calls = quant_args.read_bytes()
            resumed = subprocess.run([*command[:3], str(legacy), "--model-id", "test-model", "--nodes", "1",
                                      "--target-gib", "1", "--corpus", str(corpus)], env=legacy_env,
                                     capture_output=True, text=True, check=True)
            manifest = Path(json.loads(resumed.stdout)["variants"][0]["manifest"])
            staged = json.loads(manifest.read_bytes())["models"][0]["files"][0]
            self.assertTrue(staged["path"].endswith(f"/{legacy_tier.name}.gguf"))
            self.assertEqual(lock.read_bytes(), original_lock)
            self.assertEqual(quant_args.read_bytes(), previous_quant_calls)

    def test_output_over_solver_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.gguf"
            path.write_bytes(tensor_file())
            plan, _, profile = self.plan(path, target_gib=18)
            variant = {**plan["variants"][0], "target_artifact_bytes": path.stat().st_size - 1}
            with self.assertRaisesRegex(ValueError, "exceeds the solver target"):
                pipeline.finalize(variant, profile, [path], generation_only=False, lazy=False)
