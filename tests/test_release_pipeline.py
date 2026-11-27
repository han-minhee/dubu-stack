from argparse import Namespace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from halo_llm import hub, images, model, qualification
from halo_llm.common import identity, save_json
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
            "io.halo-llm.image.target": target,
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
            with patch("halo_llm.model.free_space"):
                reference = model.convert(root, converter, recipe, {"source": "fixture"})
            self.assertEqual(reference.read_bytes(), b"reference")
            self.assertFalse(pending.exists())
            self.assertEqual(model.convert(root, converter, recipe, {"source": "fixture"}), reference)
            reference.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "does not match"):
                model.convert(root, converter, recipe, {"source": "fixture"})

    def test_native_plan_and_candidate_verification_reuse_gguf_checks(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            reference = root / "reference.gguf"
            samples = tensor_file()
            reference.write_bytes(samples)
            recipe, _, _ = model.recipe_for("gemma-4-31b")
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
            with patch("halo_llm.hub.api_for") as api:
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
    def test_existing_public_version_retries_against_its_pinned_commit(self):
        api = unittest.mock.Mock()
        api.model_info.return_value = Namespace(sha=COMMIT, private=False)
        api.list_repo_refs.return_value = Namespace(tags=[Namespace(name="v0.1.0", target_commit=CATALOG)])
        with tempfile.TemporaryDirectory() as workspace:
            stage = Path(workspace)
            artifact = stage / "README.md"
            artifact.write_text("release", encoding="utf-8")
            with patch("halo_llm.hub.confirm") as confirm:
                self.assertEqual(CATALOG, hub.resumable_upload(api, "test/model", stage, ["README.md"], "v0.1.0"))
                confirm.assert_called_once_with(api, "test/model", CATALOG, {"README.md": identity(artifact)},
                                                private=False)
            api.upload_folder.assert_not_called()
            api.create_tag.assert_not_called()
