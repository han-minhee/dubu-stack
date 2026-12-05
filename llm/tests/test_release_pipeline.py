from argparse import Namespace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from dubu_llm import hub, images, model, qualification, release
from dubu_llm.common import identity, save_json
from test_catalog import tensor_file

COMMIT = "a" * 40
CATALOG = "b" * 40


def archive_fixture(path, target, *, attest=True, wrong_subject=False):
    blobs = {}

    def add(value, kind):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        sha = hashlib.sha256(data).hexdigest()
        blobs[f"blobs/sha256/{sha}"] = data
        return {"size": len(data), "digest": f"sha256:{sha}", "mediaType": kind}

    config = add({"os": "linux", "architecture": "amd64", "config": {
        "User": "10001:10001", "Labels": {
            "org.opencontainers.image.source": images.SOURCE_URL,
            "org.opencontainers.image.revision": COMMIT,
            "io.dubu-llm.image.target": target,
        },
    }}, "application/vnd.oci.image.config.v1+json")
    layer = add(b"fixture" * (2 if target == "tools" else 1), "application/vnd.oci.image.layer.v1.tar+gzip")
    runtime = add({"config": config, "layers": [layer]}, images.OCI_MANIFEST)
    runtime["platform"] = {"os": "linux", "architecture": "amd64"}
    entries = [runtime]
    if attest:
        predicates = {"https://spdx.dev/Document": {"spdxVersion": "SPDX-2.3", "packages": [{}]},
                      "https://slsa.dev/provenance/v1": {"buildDefinition": {"buildType": "example"}}}
        statements = []
        for kind, data in predicates.items():
            sha = runtime["digest"].split(":")[1] if not wrong_subject else "0" * 64
            statement = add({"_type": "https://in-toto.io/Statement/v1", "predicateType": kind,
                             "subject": [{"digest": {"sha256": sha}}], "predicate": data},
                            "application/vnd.in-toto+json")
            statement["annotations"] = {"in-toto.io/predicate-type": kind}
            statements.append(statement)
        attestation = add({"config": config, "layers": statements}, images.OCI_MANIFEST)
        attestation["annotations"] = {"vnd.docker.reference.type": "attestation-manifest",
                                      "vnd.docker.reference.digest": runtime["digest"]}
        entries.append(attestation)
    inner = add({"schemaVersion": 2, "mediaType": images.OCI_INDEX, "manifests": entries}, images.OCI_INDEX)
    blobs["index.json"] = json.dumps({"schemaVersion": 2, "manifests": [inner]}).encode()
    with tarfile.open(path, "w") as package:
        for filename, raw in blobs.items():
            member = tarfile.TarInfo(filename)
            member.size = len(raw)
            package.addfile(member, BytesIO(raw))
    return inner["digest"]


class BuildTest(unittest.TestCase):
    def test_all_released_model_recipes_have_locked_checkpoints(self):
        for name in qualification.MODELS:
            with self.subTest(name=name):
                data = model.plan(Namespace(recipe=name, tier=None, reference=None, kv_layout=None))
                self.assertEqual(name, data["model"])
                self.assertRegex(data["checkpoint_revision"], r"^[a-f0-9]{40}$")
                self.assertGreater(data["disk"]["fresh_job_free_bytes"], data["disk"]["source_bytes"])

    def test_disk_budget_counts_head_weights_once_and_pooled_outputs_separately(self):
        recipe, _, source = model.recipe_for("qwen3-8-27b")
        def size(tiers):
            return model.estimate(recipe, source, tiers)["quantized_disk_budget_bytes"]
        self.assertEqual(size([1, 2]), size([2]))
        self.assertEqual(size([1, 2, 4]), size([1]) + size([4]))
        recipe["variants"]["2"]["placement"] = "pooled"
        self.assertEqual(size([1, 2]), size([1]) + size([2]))

    def test_plan_passes_serving_settings_and_measured_kv_receipt_per_tier(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            recipe, _, _ = model.recipe_for("qwen3-8-27b")
            recipe["variants"]["2"].update(context=65536, slots=1, cache="f16", placement="pooled",
                                           request_timeout_seconds=300)
            path = root / "recipe.json"
            path.write_text(json.dumps(recipe))
            args = Namespace(recipe=str(path), tier=[1, 2], reference=None, kv_layout=None, tier_kv_layout=[])
            plan = model.plan(args)
            self.assertTrue(plan["requires_kv_layout"])
            self.assertEqual(plan["tiers"]["1"]["context"], 32768)
            self.assertEqual(plan["tiers"]["2"]["context"], 65536)
            args.reference = root / "reference.gguf"
            args.kv_layout = root / "default.json"
            pair = root / "pair=64k.json"
            for file in (args.reference, args.kv_layout, pair):
                file.touch()
            args.tier_kv_layout = [f"2={pair}"]
            with patch.object(model, "run_script", return_value=Namespace(stdout="{}")) as run:
                self.assertFalse(model.plan(args)["requires_kv_layout"])
                single, pooled = [call.args for call in run.call_args_list]
            self.assertEqual(single[single.index("--kv-layout") + 1], str(args.kv_layout.resolve()))
            for option, value in {"--context": "65536", "--slots": "1", "--cache": "f16",
                                  "--placement": "pooled", "--kv-layout": str(pair.resolve()),
                                  "--request-timeout-seconds": "300"}.items():
                self.assertEqual(pooled[pooled.index(option) + 1], value)

    def test_hy4_build_plan_keeps_one_node_lazy_and_two_nodes_pooled(self):
        data = model.plan(Namespace(recipe="hy4-flash", tier=None, reference=None, kv_layout=None))
        self.assertEqual(data["checkpoint"], "tencent/Hy4-flash")
        self.assertEqual((data["context"], data["slots"], data["cache"]), (32768, 1, "q8_0"))
        self.assertEqual(data["calibration_reference"]["id"], "angelslim-q4-k-m")
        self.assertEqual(len(data["calibration_reference"]["files"]), 2)
        self.assertEqual(set(data["tiers"]), {"1", "2"})
        self.assertTrue(data["tiers"]["1"]["lazy_table"])
        self.assertFalse(data["tiers"]["2"].get("lazy_table", False))
        for tier in data["tiers"].values():
            self.assertEqual(tier["calibration"], "pooled")
            self.assertTrue(tier["native_dry_run"])
            self.assertTrue((model.ASSETS / "catalog" / tier["rules"]).is_file())

    def test_alternate_calibration_verifies_shard_contents_and_native_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "ref-00001-of-00002.gguf"
            second = root / "ref-00002-of-00002.gguf"
            first.write_bytes(b"first shard")
            second.write_bytes(b"second shard")
            files = [{"path": file.name, **identity(file)} for file in (first, second)]
            control = model.lock_calibration_reference({"files": files}, first)
            working = root / "build"
            corpus = root / "corpus.txt"
            env = {"DUBU_CALIBRATION_MODE": "tcp", "DUBU_QUANT_RULES_FILE": "tier.types"}

            def native(command, **kwargs):
                self.assertEqual(command[2:4], [str(first), str(corpus)])
                self.assertEqual(kwargs["env"]["DUBU_CALIBRATION_MODE"], "tcp")
                self.assertEqual(kwargs["env"]["DUBU_CALIBRATION_ONLY"], "1")
                self.assertNotIn("DUBU_QUANT_RULES_FILE", kwargs["env"])
                (working / "calibration.imatrix").write_bytes(b"calibration")
                (working / "calibration-inputs.sha256").write_text(
                    "".join(f"{item['sha256']}  {item['path']}\n" for item in files), encoding="utf-8")

            with patch.object(model.subprocess, "run", side_effect=native):
                matrix = model.calibrate_reference(control, corpus, working, env)
            self.assertEqual(matrix["sha256"], identity(working / "calibration.imatrix")["sha256"])
            (working / "calibration-inputs.sha256").write_text("f" * 64 + "  wrong.gguf\n", encoding="utf-8")
            with patch.object(model.subprocess, "run"), self.assertRaisesRegex(ValueError, "different reference shards"):
                model.calibrate_reference(control, corpus, working, env)
            second.write_bytes(b"change")
            with self.assertRaisesRegex(ValueError, "differs from the pinned artifact"):
                model.lock_calibration_reference({"files": files}, first)

    def test_minimax_native_plans_size_the_shipped_mixed_quantization(self):
        recipe, _, _ = model.recipe_for("minimax-m3-1-flash")
        reference, layout = Path("reference.gguf"), Path("kv-layout.json")
        for tier in (2, 4):
            suffix = "q3-k" if tier == 2 else "gfx1151"
            rules = model.ASSETS / "catalog" / f"minimax-m3-1-flash-{suffix}.types"
            with self.subTest(tier=tier), patch.object(model, "run_script",
                                                       return_value=Namespace(stdout="{}")) as run:
                native_dry_run = recipe["variants"][str(tier)]["native_dry_run"]
                model.native_plan(recipe, tier, layout, reference, native_dry_run=native_dry_run)
                self.assertEqual(run.call_args.args, (
                    "catalog/pipeline.py", reference, ".", "--model-id", "minimax-m3-1-flash",
                    "--nodes", str(tier), "--context", "32768", "--slots", "1", "--cache", "q4_0",
                    "--reasoning", "off", "--disk-gib", "190", "--recipe", "Q3_K_M",
                    "--kv-layout", str(layout), "--rules-file", str(rules), "--native-dry-run",
                    "--allow-requantize", "--plan-only",
                ))
                model.native_plan(recipe, tier, layout, reference)
                self.assertNotIn("--native-dry-run", run.call_args.args)

    def test_native_model_sizing_needs_reference_and_fixed_quantizer(self):
        with patch.object(model, "run_script") as run:
            for name, reference in (("minimax-m3-1-flash", None), ("qwen3-8-27b", Path("reference.gguf"))):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "requires --reference and fixed"):
                    model.plan(Namespace(recipe=name, tier=None, reference=reference,
                                         kv_layout=None, native_dry_run=True))
            run.assert_not_called()

    def test_interrupted_conversion_is_retried_and_completed_reference_is_verified(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            pending = root / ".reference.partial"
            pending.mkdir()
            (pending / "old-part.gguf").write_bytes(b"partial")
            converter = root / "converter"
            converter.mkdir()
            script = converter / "convert_hf_to_gguf.py"
            script.write_text(
                "from pathlib import Path\nimport sys\n"
                "Path(sys.argv[sys.argv.index('--outfile') + 1]).write_bytes(b'reference')\n",
                encoding="utf-8",
            )
            recipe = {"reference_gib": 1}
            with patch("dubu_llm.model.free_space"):
                reference = model.convert(root, converter, recipe, {"source": "fixture"})
            self.assertEqual(reference.read_bytes(), b"reference")
            self.assertFalse(pending.exists())
            self.assertEqual(model.convert(root, converter, recipe, {"source": "fixture"}), reference)
            reference.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "does not match"):
                model.convert(root, converter, recipe, {"source": "fixture"})

    def test_gemma_tokenizer_view_preserves_source_and_special_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            original = {"extra_special_tokens": ["<video>"], "additional_special_tokens": ["<image>"]}
            save_json(source / "tokenizer_config.json", original)
            save_json(source / "tokenizer.json", {"added_tokens": [{"content": "<video>", "special": True, "id": 7}]})
            with patch.object(model, "version", return_value="4.57.6"):
                with model.converter_source(source, "gemma-4-31b", root) as view:
                    self.assertEqual(json.loads((view / "tokenizer_config.json").read_text()),
                                     {"additional_special_tokens": ["<image>", "<video>"]})
                    self.assertTrue((view / "tokenizer.json").samefile(source / "tokenizer.json"))
            self.assertEqual(json.loads((source / "tokenizer_config.json").read_text()), original)

    def test_qwen4_tokenizer_view_uses_fast_backend_without_changing_token_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            compat = source / "tokenizer-compat"
            compat.mkdir(parents=True)
            original = {"tokenizer_class": "TokenizersBackend", "eos_token": "<|im_end|>"}
            save_json(compat / "tokenizer_config.json", original)
            save_json(compat / "tokenizer.json", {"model": {"ignore_merges": True}})
            (compat / "chat_template.jinja").write_text("template", encoding="utf-8")
            (source / "model.safetensors").write_bytes(b"weights")

            with patch.object(model, "version", return_value="4.57.6"):
                with model.converter_source(source, "qwen4-35b-a3b", root) as view:
                    target = view / compat.name
                    self.assertEqual(json.loads((target / "tokenizer_config.json").read_text()),
                                     {**original, "tokenizer_class": "PreTrainedTokenizerFast"})
                    for name in ("tokenizer.json", "chat_template.jinja"):
                        self.assertTrue((target / name).samefile(compat / name))
                    self.assertTrue((view / "model.safetensors").samefile(source / "model.safetensors"))
            self.assertEqual(json.loads((compat / "tokenizer_config.json").read_text()), original)

            with patch.object(model, "version", return_value="5.24.0"):
                with model.converter_source(source, "qwen4-35b-a3b", root) as view:
                    self.assertEqual(view, source)

    def test_head_weights_keep_their_id_and_files_across_topologies(self):
        single = {"id": "tiny-1node", "placement": "head", "files": [{"sha256": "a" * 64}]}
        for tier in (1, 2):
            profile = hub.deployment_profile({"1": single}, tier)
            self.assertEqual(profile, {**single, "id": "tiny"})
        self.assertEqual(single["id"], "tiny-1node")
        pooled = {"id": "tiny-2node", "placement": "pooled", "files": [{"sha256": "b" * 64}]}
        self.assertEqual(hub.deployment_profile({"1": single, "2": pooled}, 2), {**pooled, "id": "tiny"})

    def test_native_plan_and_candidate_verification_reuse_gguf_checks(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            reference = root / "reference.gguf"
            samples = tensor_file()
            reference.write_bytes(samples)
            recipe, _, _ = model.recipe_for("gemma-4-31b")
            recipe["variants"]["1"]["context"] = 4096  # synthetic GGUF training context
            planned = model.native_plan(recipe, 1, None, reference)
            self.assertEqual("planned", planned["variants"][0]["status"])
            directory = root / "quantization" / "1" / "gemma-4-31b-1node"
            directory.mkdir(parents=True)
            target = directory / "tiny.gguf"
            target.write_bytes(samples)
            entry = {"id": directory.name, "kind": "generation", "context": 4096, "slots": 4,
                     "cache": "q8_0", "files": [{"path": "weights/tiny.gguf", **identity(target)}]}
            entry["kv_bytes"] = model.inspect_model(entry, directory)
            save_json(directory / "manifest.json", {"schema": 1, "nodes": 1, "status": "candidate",
                                                    "reserve_gib": [12], "models": [entry]})
            check = model.inspect_candidate(root, 1, directory.name)
            head_entry = {**entry, "placement": "head"}
            pair = {"variants": [{"id": "gemma-4-31b-2node", "nodes": 2, "available_weight_bytes": 1 << 30}],
                    "kv_bytes": entry["kv_bytes"]}
            repeated = model.reuse_head_candidate(root, head_entry, pair)
            self.assertEqual(model.reuse_head_candidate(root, head_entry, pair), repeated)
            self.assertTrue((root / "quantization/2/gemma-4-31b-2node/tiny.gguf").samefile(target))
            inputs = {"recipe": recipe, "tiers": [1]}
            save_json(root / "inputs.json", inputs)
            save_json(root / model.RECEIPT, {"schema": 1, "inputs": inputs, "variants": {"1": check}})
            self.assertEqual(model.verify(root)["variants"]["1"], check)
            target.write_bytes(samples[:-1] + bytes([samples[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                model.verify(root)


class CatalogOwnershipTest(unittest.TestCase):
    def test_release_refuses_stock_weight_locks_before_hub_access(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            configs = root / "configs"
            configs.mkdir()
            for tier in model.TIERS:
                relative = hub.TEMPLATE.format(tier=tier)
                manifest = json.loads((hub.ASSETS / relative).read_text(encoding="utf-8"))
                manifest["status"] = "qualified"
                save_json(root / relative, manifest)
            args = Namespace(catalog=root, version="v0.1.0", token_file=None)
            with patch("dubu_llm.hub.api_for") as api:
                with self.assertRaisesRegex(ValueError, "dedicated han-minhee model repository"):
                    hub.publish_catalog(args)
                api.assert_not_called()


class QualificationTest(unittest.TestCase):
    def test_oci_requires_source_labels_and_matching_attestations(self):
        with tempfile.TemporaryDirectory() as workspace:
            path = Path(workspace) / "image.oci.tar"
            digest = archive_fixture(path, "runtime")
            self.assertEqual(digest, images.inspect_archive(path, COMMIT, "runtime")["digest"])
            with self.assertRaisesRegex(ValueError, "labels"):
                images.inspect_archive(path, CATALOG, "runtime")
            archive_fixture(path, "runtime", attest=False)
            with self.assertRaisesRegex(ValueError, "SPDX and SLSA"):
                images.inspect_archive(path, COMMIT, "runtime")
            archive_fixture(path, "runtime", wrong_subject=True)
            with self.assertRaisesRegex(ValueError, "subject mismatch"):
                images.inspect_archive(path, COMMIT, "runtime")

    def test_release_refuses_an_incomplete_matrix_before_processing_archives(self):
        matrix = qualification.cells()
        self.assertEqual(len(matrix), 150)
        self.assertIn("gemma-4-31b/strix-gorgon-gorgon-gorgon/direct_one", matrix)
        self.assertIn("gemma-4-31b/gorgon-strix-strix-strix/direct_one", matrix)
        with tempfile.TemporaryDirectory() as workspace:
            descriptor = Path(workspace) / "release.json"
            save_json(descriptor, {"schema": 1, "version": "v0.1.0",
                                   "identities": {"image_digest": "sha256:" + "c" * 64, "source_commit": COMMIT,
                                                  "catalog_revision": CATALOG},
                                   "rows": {key: {} for key in list(matrix)[:-1]}})
            with self.assertRaisesRegex(ValueError, "every matrix cell"):
                qualification.qualify(descriptor, {})

    def test_advertised_hy4_profile_requires_the_matching_strix_rows(self):
        extras = set(qualification.cells((1, 2))) - set(qualification.cells())
        self.assertEqual(extras, {"hy4-flash/strix/single", "hy4-flash/strix-strix/tcp",
                                  "hy4-flash/strix-strix/direct_one", "hy4-flash/strix-strix/bond"})
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            descriptor = root / "release.json"
            configs = root / "catalog/configs"
            configs.mkdir(parents=True)
            for tier in qualification.TIERS:
                path = model.ASSETS / "configs" / f"{tier}-node.json"
                manifest = json.loads(path.read_bytes())
                manifest["status"] = "qualified"
                if tier == 1:
                    profile = json.loads((model.ASSETS / "configs/profiles/hy4-flash-nace-iq3-xxs.json").read_bytes())
                    profile["id"] = "hy4-flash-1node"
                    manifest["models"].append(profile)
                    manifest["default_generation"] = "gemma-4-31b"
                save_json(configs / path.name, manifest)
            save_json(descriptor, {"schema": 1, "version": "v0.1.0", "rows": qualification.cells(),
                                   "identities": {"image_digest": "sha256:" + "c" * 64, "source_commit": COMMIT,
                                                  "catalog_revision": CATALOG}})
            with patch.object(qualification, "inspect_archive") as inspect:
                with self.assertRaisesRegex(ValueError, "every matrix cell advertised by its catalog"):
                    qualification.qualify(descriptor, {"runtime": root / "runtime.oci.tar"})
                inspect.assert_not_called()

    def test_advertised_ernie_requires_pooled_f16_and_all_two_node_rows(self):
        base = qualification.cells()
        matrix = qualification.cells(ernie_two_node=True)
        self.assertEqual(set(matrix) - set(base), {
            "ernie-5-5-flash-preview/strix-strix/tcp",
            "ernie-5-5-flash-preview/strix-strix/direct_one",
            "ernie-5-5-flash-preview/strix-strix/bond",
        })
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            descriptor = root / "release.json"
            configs = root / "catalog/configs"
            configs.mkdir(parents=True)
            for tier in qualification.TIERS:
                manifest = json.loads((model.ASSETS / "configs" / f"{tier}-node.json").read_bytes())
                manifest["status"] = "qualified"
                save_json(configs / f"{tier}-node.json", manifest)

            pair_path = configs / "2-node.json"
            pair = json.loads(pair_path.read_bytes())
            profile = {**pair["models"][0], "id": "ernie-5-5-flash-preview-2node",
                       "context": 32768, "slots": 1, "cache": "f16", "placement": "pooled"}
            pair["models"].append(profile)
            release = {"schema": 1, "version": "v0.1.0", "rows": base,
                       "identities": {"image_digest": "sha256:" + "c" * 64, "source_commit": COMMIT,
                                      "catalog_revision": CATALOG}}
            save_json(descriptor, release)
            with patch.object(qualification, "inspect_archive", side_effect=RuntimeError("archive stage")) as inspect:
                save_json(pair_path, pair)
                with self.assertRaisesRegex(ValueError, "every matrix cell advertised by its catalog"):
                    qualification.qualify(descriptor, {"runtime": root / "runtime.oci.tar"})
                inspect.assert_not_called()

                release["rows"] = matrix
                save_json(descriptor, release)
                profile["cache"] = "q8_0"
                save_json(pair_path, pair)
                with self.assertRaisesRegex(ValueError, "pooled placement with F16 KV"):
                    qualification.qualify(descriptor, {"runtime": root / "runtime.oci.tar"})
                inspect.assert_not_called()

                profile["cache"] = "f16"
                save_json(pair_path, pair)
                with self.assertRaisesRegex(RuntimeError, "archive stage"):
                    qualification.qualify(descriptor, {"runtime": root / "runtime.oci.tar"})

    def test_passing_cell_requires_native_placement_for_the_tested_model(self):
        cell = qualification.cells()["gemma-4-31b/strix/single"]
        profile = {"id": "gemma-4-31b-1node", "files": [{"path": "gemma.gguf"}]}
        evidence = {"status": "passed", "benchmark": "benchmark.json", "hosts": {"head": {
            "family": "strix", "architecture": "gfx1151", "gtt_bytes": 1,
            "kernel": "fixture", "rocm": "fixture", "hardware": "fixture",
        }}}
        with tempfile.TemporaryDirectory() as workspace, patch.object(qualification, "benchmark"):
            root = Path(workspace).resolve()
            catalog = {1: (root / "manifest.json", {"models": [profile]})}
            with self.assertRaisesRegex(ValueError, "reasoning differs from the recipe"):
                qualification.qualify_cell(root, evidence, cell, {}, catalog, Mock())
            profile["reasoning"] = "off"
            with self.assertRaisesRegex(ValueError, "native placement log is required"):
                qualification.qualify_cell(root, evidence, cell, {}, catalog, Mock())
            evidence["placement_log"] = "native.log"
            (root / "native.log").write_text("load_tensors: offloaded 61/61 layers to GPU\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "native placement log must load the catalog artifact"):
                qualification.qualify_cell(root, evidence, cell, {}, catalog, Mock())

    def test_candidate_requires_measured_gain_and_no_secondary_regression(self):
        data = {"candidate_peak_bytes": 100, "baseline_peak_bytes": 120}
        self.assertEqual("memory", qualification.improvement(data, 90)["type"])
        data.update(baseline_peak_bytes=100, primary="decode", performance_pairs=[
            {"control_ttft": 0.3, "candidate_ttft": 0.31, "control_decode": 20, "candidate_decode": 22}
            for _ in range(10)
        ])
        self.assertEqual("decode", qualification.improvement(data, 100)["type"])
        data["performance_pairs"][0]["candidate_ttft"] = 100
        for pair in data["performance_pairs"]:
            pair["candidate_ttft"] = 0.4
        with self.assertRaisesRegex(ValueError, "secondary regression"):
            qualification.improvement(data, 90)


class HubTest(unittest.TestCase):
    def tier(self, nodes, weight, *models):
        return {"schema": 1, "status": "qualified", "nodes": nodes,
                "reserve_gib": [12] + [8] * (nodes - 1), "default_generation": models[0],
                "models": [{"id": name, "kind": "generation", "context": 4096, "slots": 4,
                            "cache": "q8_0", "kv_bytes": 1, "files": [weight]} for name in models]}

    def test_catalog_append_is_parent_pinned_and_preserves_all_existing_tier_ids(self):
        api = Mock()
        api.token = "fixture-token"
        api.list_repo_refs.return_value = Namespace(tags=[])
        next_commit = "d" * 40
        version = "v0.2.0"
        weight = {"path": "model.gguf", "repo": "han-minhee/release-fixture-dubu", "revision": CATALOG,
                  "bytes": 1, "sha256": "9" * 64}
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            stage, previous = root / "stage", root / "parent"
            old_paths, new_paths = {}, {}
            for nodes in model.TIERS:
                name = hub.TEMPLATE.format(tier=nodes)
                old, new = previous / name, stage / name
                for path in (old, new):
                    path.parent.mkdir(parents=True, exist_ok=True)
                save_json(old, self.tier(nodes, weight, "stock"))
                save_json(new, self.tier(nodes, weight, "stock", "added"))
                old_paths[name], new_paths[name] = old, new

            def info(_repo, *, revision=None, files_metadata=False):
                paths = new_paths if revision in (next_commit, version) else old_paths
                entries = [Namespace(rfilename=name, size=path.stat().st_size, lfs=None) for name, path in paths.items()]
                return Namespace(private=True, sha=next_commit if paths is new_paths else COMMIT, siblings=entries)

            def download(_api, _repo, revision, names):
                paths = old_paths if revision == COMMIT else new_paths
                return {name: paths[name] for name in names}

            api.model_info.side_effect = info
            api.upload_folder.return_value = Namespace(oid=next_commit)
            args = Namespace(catalog=stage, version=version, expected_parent="f" * 40, token_file=root / "token")
            with patch.object(hub, "api_for", return_value=api), patch.object(hub, "downloads", side_effect=download) as fetch:
                with self.assertRaisesRegex(ValueError, "catalog parent changed"):
                    hub.publish_catalog(args)
                fetch.assert_not_called()
                args.expected_parent = COMMIT
                four = new_paths["configs/4-node.json"]
                save_json(four, self.tier(4, weight, "added"))
                with self.assertRaisesRegex(ValueError, "4-node.json: update would remove published models: stock"):
                    hub.publish_catalog(args)
                api.upload_folder.assert_not_called()
                api.create_tag.assert_not_called()
                save_json(four, self.tier(4, weight, "stock", "added"))
                result = hub.publish_catalog(args)
                self.assertEqual(result["revision"], next_commit)
                self.assertEqual(result["files"], {name: identity(path) for name, path in new_paths.items()})
                api.upload_folder.assert_called_once()
                self.assertEqual(api.upload_folder.call_args.kwargs["parent_commit"], COMMIT)
                self.assertEqual(api.upload_folder.call_args.kwargs["allow_patterns"], list(new_paths))
                api.create_tag.assert_called_once_with(hub.CATALOG_REPO, repo_type="model", tag=version,
                                                      revision=next_commit, exist_ok=True)
                api.create_repo.assert_not_called()
                api.list_repo_refs.return_value = Namespace(tags=[Namespace(name=version, target_commit=next_commit)])
                self.assertEqual(hub.publish_catalog(args), result)
                api.upload_folder.assert_called_once()
                api.create_tag.assert_called_once()

    def test_new_model_version_cannot_overwrite_existing_file(self):
        api = Mock()
        api.model_info.return_value = Namespace(sha=COMMIT, private=True,
                                                siblings=[Namespace(rfilename="model.gguf", size=2, lfs=None)])
        api.list_repo_refs.return_value = Namespace(tags=[])
        with tempfile.TemporaryDirectory() as workspace:
            stage = Path(workspace)
            (stage / "model.gguf").write_bytes(b"new")
            with self.assertRaisesRegex(ValueError, "missing or changed Hub file: model.gguf"):
                hub.resumable_upload(api, "example/model-uma", stage, ["model.gguf"], "v0.2.0")
        api.upload_folder.assert_not_called()
        api.create_tag.assert_not_called()

    def test_materialize_and_release_readback_use_locked_upstream_alias(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            remote = root / "remote.gguf_file"
            remote.write_bytes(b"tiny fixture")
            catalog = root / "catalog"
            repository = "example/inkling"
            alias = "Mainline_Support/inkling.gguf_file"
            filename = "inkling.gguf"
            weight = {"path": f"weights/controls/{filename}", "source_path": alias,
                      "repo": repository, "revision": COMMIT, **identity(remote)}
            for nodes in model.TIERS:
                target = catalog / hub.TEMPLATE.format(tier=nodes)
                target.parent.mkdir(parents=True, exist_ok=True)
                save_json(target, self.tier(nodes, weight, "inkling-2-mini"))

            hf = ModuleType("huggingface_hub")
            hf.hf_hub_download = Mock(return_value=str(remote))
            materialized = root / "models"
            args = Namespace(catalog=catalog, models=materialized, cache=None, token_file=None)
            with patch.dict(sys.modules, {"huggingface_hub": hf}):
                self.assertEqual(hub.materialize(args)["verified_files"], 1)
            hf.hf_hub_download.assert_called_once_with(repository, alias, revision=COMMIT, token=False,
                                                       cache_dir=materialized / ".downloads")
            self.assertTrue((materialized / "inkling-2-mini" / filename).samefile(remote))

            report = {"identities": {"catalog_revision": CATALOG}, "catalog": {
                hub.TEMPLATE.format(tier=nodes): identity(catalog / hub.TEMPLATE.format(tier=nodes))
                for nodes in model.TIERS}}
            api = Mock()
            api.model_info.return_value = Namespace(private=True)
            with patch.object(hub, "confirm") as confirm:
                self.assertEqual(release.verify_hub_artifacts(api, report, root / "release.json"),
                                 [{"repo": repository, "revision": COMMIT}])
                confirm.assert_called_with(api, repository, COMMIT, {alias: identity(remote)}, private=True)
            locked = Namespace(rfilename=alias, size=remote.stat().st_size, lfs=Namespace(sha256=weight["sha256"]))
            with patch.object(hub, "file_map", return_value={alias: locked}), patch.object(hub, "downloads", return_value={}) as fetch:
                hub.confirm(api, repository, COMMIT, {alias: identity(remote)}, private=True)
                fetch.assert_called_once_with(api, repository, COMMIT, [])

    def test_existing_public_version_retries_against_its_pinned_commit(self):
        api = Mock()
        api.model_info.return_value = Namespace(sha=COMMIT, private=False)
        api.list_repo_refs.return_value = Namespace(tags=[Namespace(name="v0.1.0", target_commit=CATALOG)])
        with tempfile.TemporaryDirectory() as workspace:
            stage = Path(workspace)
            artifact = stage / "README.md"
            artifact.write_text("release", encoding="utf-8")
            with patch("dubu_llm.hub.confirm") as confirm:
                self.assertEqual(CATALOG, hub.resumable_upload(api, "test/model", stage, ["README.md"], "v0.1.0"))
                confirm.assert_called_once_with(api, "test/model", CATALOG, {"README.md": identity(artifact)},
                                                private=False)
            api.upload_folder.assert_not_called()
            api.create_tag.assert_not_called()
