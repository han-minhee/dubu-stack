"""Validate the publisher transaction against fixture GGUFs and a mock Hub."""

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from test_catalog import tensor_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
import halo_publish


REPO = "example/halo-test"
TOKEN = "fixture-token"
PARENT = "a" * 40
REVISION = "b" * 40
TIERS = (1, 2, 4)
MANIFESTS = [f"configs/{nodes}-node.json" for nodes in TIERS]
WEIGHT = "weights/tiny.gguf"
KV_BYTES = 2 * 256 * 2 * 544


class PublishTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.configs = self.root / "configs"
        self.models = self.root / "models"
        self.output = self.root / "verified"
        self.token_file = self.root / "token"
        self.token_file.write_text(TOKEN + "\n")
        self.configs.mkdir()
        self.artifact, self.lock = self.weight("tiny", tensor_file())
        self.profile = {"id": "tiny", "kind": "generation", "context": 256, "slots": 1,
                        "cache": "q8_0", "files": [self.lock]}
        for nodes in TIERS:
            self.write_tier(nodes, self.profile)
        self.reset_hub()

    def weight(self, model_id, data):
        path = self.models / model_id / "tiny.gguf"
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        return path, {"path": WEIGHT, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def write_tier(self, nodes, profile):
        manifest = {"schema": 1, "status": "candidate", "nodes": nodes,
                    "reserve_gib": [12] + [8] * (nodes - 1), "models": [profile]}
        (self.configs / f"{nodes}-node.json").write_text(json.dumps(manifest))

    def reset_hub(self, *, before_private=True, after_private=True, after_sha=REVISION, **weight_updates):
        self.api = Mock(spec_set=["create_repo", "create_commit", "model_info"])
        self.api.create_commit.return_value = SimpleNamespace(oid=REVISION)
        metadata = {"rfilename": WEIGHT, "size": self.lock["bytes"], "lfs": SimpleNamespace(sha256=self.lock["sha256"])}
        self.api.model_info.side_effect = [
            SimpleNamespace(private=before_private, sha=PARENT),
            SimpleNamespace(private=after_private, sha=after_sha,
                            siblings=[SimpleNamespace(**(metadata | weight_updates))]),
        ]
        self.hub = ModuleType("huggingface_hub")
        self.hub.HfApi = Mock(return_value=self.api)
        self.hub.CommitOperationAdd = SimpleNamespace
        self.hub.hf_hub_download = Mock(side_effect=self.manifest_readback)
        self.bad_manifest = None

    def manifest_readback(self, repo, name, *, revision, token):
        self.assertEqual((repo, revision, token), (REPO, REVISION, TOKEN))
        operations = self.api.create_commit.call_args.kwargs["operations"]
        upload = next(operation for operation in operations if operation.path_in_repo == name)
        target = self.root / "readback" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"changed" if name == self.bad_manifest else upload.path_or_fileobj)
        return str(target)

    def variant(self, alias, nodes, *, tensor="test", folder=None):
        variant_id = f"{alias}-{nodes}node"
        directory = self.root / "variants" / (folder or variant_id)
        directory.mkdir(parents=True)
        filename = f"{variant_id}.gguf"
        data = tensor_file(tensor=tensor)
        (directory / filename).write_bytes(data)
        artifact = {"path": f"weights/{variant_id}/{filename}", "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest()}
        profile = {**self.profile, "id": variant_id, "files": [artifact]}
        manifest = {"schema": 1, "status": "candidate", "nodes": nodes,
                    "reserve_gib": [12] + [8] * (nodes - 1), "models": [profile]}
        path = directory / "manifest.json"
        path.write_text(json.dumps(manifest))
        return path, artifact

    def publish(self, *, online=True, approved=True, variants=(), options=()):
        args = ["halo_publish", "--configs", str(self.configs), "--models", str(self.models),
                "--output", str(self.output)]
        for alias, manifest in variants:
            args.extend(("--variant", f"{alias}={manifest}"))
        if online:
            args.extend(("--repo", REPO, "--token-file", str(self.token_file)))
        if approved:
            args.append("--redistribution-approved")
        args.extend(options)
        with patch.object(sys, "argv", args), patch.dict(sys.modules, {"huggingface_hub": self.hub}), \
                patch("sys.stdout", new_callable=io.StringIO) as stdout:
            halo_publish.main()
        return stdout.getvalue().strip()

    def model_docs(self, *, notice=False):
        directory = self.root / "documents"
        directory.mkdir()
        files = {"LICENSE": b"Example license terms\n", "README.md": b"Example publisher and changes\n"}
        if notice:
            files["NOTICE"] = b"Example publisher copyright\n"
        for name, raw in files.items():
            (directory / name).write_bytes(raw)
        return directory, files

    def test_assembles_stable_aliases_and_checks_weights_beside_each_variant(self):
        added, added_lock = self.variant("extra", 1, tensor="new")
        replacement, replacement_lock = self.variant("tiny", 1, tensor="replacement")
        pooled, pooled_lock = self.variant("extra", 2, tensor="pooled")
        for nodes in TIERS:
            path = self.configs / f"{nodes}-node.json"
            base = json.loads(path.read_text())
            path.write_text(json.dumps({**base, "status": "qualified"}))
        self.publish(online=False, variants=[("tiny", replacement), ("extra", pooled), ("extra", added)])
        manifests = [json.loads((self.output / name).read_bytes()) for name in MANIFESTS]
        for manifest in manifests[:2]:
            self.assertEqual(manifest["status"], "candidate")
            self.assertEqual(manifest["default_generation"], "tiny")
            self.assertEqual([model["id"] for model in manifest["models"]], ["tiny", "extra"])
            self.assertTrue(all(model["kv_bytes"] == KV_BYTES for model in manifest["models"]))
        self.assertEqual([model["files"][0] for model in manifests[0]["models"]], [replacement_lock, added_lock])
        self.assertEqual(manifests[1]["models"][1]["files"], [pooled_lock])
        self.assertEqual(manifests[2]["status"], "qualified")
        shard = added.parent / Path(added_lock["path"]).name
        data = shard.read_bytes()
        shard.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.publish(online=False, variants=[("extra", added)])

    def test_refuses_wrong_or_duplicate_variant_aliases_before_contacting_hub(self):
        first, _ = self.variant("extra", 1)
        second, _ = self.variant("extra", 1, folder="other-recipe")
        with self.assertRaisesRegex(ValueError, "single generated profile different-1node"):
            self.publish(variants=[("different", first)])
        with self.assertRaisesRegex(ValueError, "duplicate variant for extra"):
            self.publish(variants=[("extra", first), ("extra", second)])
        self.hub.HfApi.assert_not_called()

    def test_publishes_variant_weight_from_optimizer_directory_in_the_same_commit(self):
        manifest, lock = self.variant("extra", 4)
        entries = [SimpleNamespace(rfilename=item["path"], size=item["bytes"],
                                   lfs=SimpleNamespace(sha256=item["sha256"]))
                   for item in (self.lock, lock)]
        self.api.model_info.side_effect = [SimpleNamespace(private=True, sha=PARENT),
                                           SimpleNamespace(private=True, sha=REVISION, siblings=entries)]
        self.assertEqual(self.publish(variants=[("extra", manifest)]), REVISION)
        operations = self.api.create_commit.call_args.kwargs["operations"]
        self.assertEqual([item.path_in_repo for item in operations], MANIFESTS + [WEIGHT, lock["path"]])
        self.assertEqual(operations[-1].path_or_fileobj, str(manifest.parent / Path(lock["path"]).name))

    def test_offline_validation_writes_all_tiers_without_hub_access(self):
        self.assertEqual(self.publish(online=False, approved=False), "")
        self.hub.HfApi.assert_not_called()
        for nodes, relative in zip(TIERS, MANIFESTS):
            with self.subTest(nodes=nodes):
                result = json.loads((self.output / relative).read_bytes())
                self.assertEqual(result["nodes"], nodes)
                self.assertEqual(result["status"], "candidate")
                self.assertEqual(result["models"][0]["kv_bytes"], KV_BYTES)
                self.assertEqual(result["models"][0]["files"], [self.lock])

    def test_stages_model_documents_offline(self):
        directory, files = self.model_docs()
        self.publish(online=False, options=("--model-docs", f"tiny={directory}"))
        self.hub.HfApi.assert_not_called()
        published = self.output / "notices" / "tiny"
        self.assertEqual({path.name: path.read_bytes() for path in published.iterdir()}, files)

    def test_rejects_missing_duplicate_or_unassociated_model_documents(self):
        directory, _ = self.model_docs()
        with self.assertRaisesRegex(ValueError, "duplicate model documents"):
            self.publish(options=("--model-docs", f"tiny={directory}", "--model-docs", f"tiny={directory}"))
        with self.assertRaisesRegex(ValueError, "require a catalog-owned weight"):
            self.publish(options=("--model-docs", f"unknown={directory}"))
        (directory / "LICENSE").unlink()
        with self.assertRaisesRegex(ValueError, "missing regular LICENSE file"):
            self.publish(options=("--model-docs", f"tiny={directory}"))
        self.hub.HfApi.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_rejects_nontext_model_documents(self):
        directory, _ = self.model_docs()
        (directory / "README.md").write_bytes(b"\x00")
        with self.assertRaisesRegex(ValueError, "README.md must be UTF-8 text"):
            self.publish(options=("--model-docs", f"tiny={directory}"))
        self.hub.HfApi.assert_not_called()

    def test_reuses_the_hash_but_inspects_every_tier(self):
        inspect = halo_publish.inspect_model
        with patch("checkpoint.hashlib.file_digest", wraps=hashlib.file_digest) as digest, \
                patch.object(halo_publish, "inspect_model", wraps=inspect) as placement:
            self.publish(online=False)
        self.assertEqual(digest.call_count, 1)
        self.assertEqual(placement.call_count, len(TIERS))

    def test_changed_weight_cannot_reuse_a_previous_tier_hash(self):
        inspect = halo_publish.inspect_model
        raw = self.artifact.read_bytes()
        modified = raw[:-1] + bytes([raw[-1] ^ 1])

        def inspect_and_change(*args, **kwargs):
            result = inspect(*args, **kwargs)
            self.artifact.write_bytes(modified)
            return result

        with patch.object(halo_publish, "inspect_model", side_effect=inspect_and_change):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.publish()
        self.assertFalse(self.output.exists())
        self.hub.HfApi.assert_not_called()

    def test_refuses_a_weight_changed_after_validation_before_creating_commit(self):
        raw = self.artifact.read_bytes()
        self.api.create_repo.side_effect = lambda *args, **kwargs: self.artifact.write_bytes(
            raw[:-1] + bytes([raw[-1] ^ 1])
        )
        with self.assertRaisesRegex(ValueError, "file changed during catalog validation"):
            self.publish()
        self.api.create_commit.assert_not_called()

    def test_publishes_one_parent_guarded_commit_and_reads_back_every_manifest(self):
        self.assertEqual(self.publish(), REVISION)
        self.hub.HfApi.assert_called_once_with(token=TOKEN)
        self.api.create_repo.assert_called_once_with(REPO, repo_type="model", private=True, exist_ok=True)
        self.api.create_commit.assert_called_once()
        transaction = self.api.create_commit.call_args
        self.assertEqual(transaction.args, (REPO,))
        self.assertEqual(transaction.kwargs["parent_commit"], PARENT)
        self.assertEqual(transaction.kwargs["repo_type"], "model")
        operations = transaction.kwargs["operations"]
        self.assertEqual([item.path_in_repo for item in operations], MANIFESTS + [WEIGHT])
        self.assertEqual(operations[-1].path_or_fileobj, str(self.artifact))
        for operation in operations[:-1]:
            self.assertEqual(operation.path_or_fileobj, (self.output / operation.path_in_repo).read_bytes())
        self.assertEqual(
            self.api.model_info.call_args_list,
            [call(REPO), call(REPO, revision=REVISION, files_metadata=True)],
        )
        self.assertEqual([call.args[1] for call in self.hub.hf_hub_download.call_args_list], MANIFESTS)

    def test_publishes_model_documents_to_the_pinned_candidate_branch(self):
        directory, files = self.model_docs(notice=True)
        self.assertEqual(self.publish(options=(
            "--model-docs", f"tiny={directory}", "--revision", "candidate", "--expected-parent", PARENT,
        )), REVISION)
        self.api.create_repo.assert_not_called()
        self.assertEqual(self.api.model_info.call_args_list, [
            call(REPO, revision="candidate"), call(REPO, revision=REVISION, files_metadata=True),
        ])
        commit = self.api.create_commit.call_args.kwargs
        self.assertEqual((commit["revision"], commit["parent_commit"]), ("candidate", PARENT))
        names = {f"notices/tiny/{name}": raw for name, raw in files.items()}
        self.assertEqual([item.path_in_repo for item in commit["operations"]], MANIFESTS + list(names) + [WEIGHT])
        self.assertEqual({item.path_in_repo: item.path_or_fileobj for item in commit["operations"]
                          if item.path_in_repo in names}, names)
        self.assertEqual([item.args[1] for item in self.hub.hf_hub_download.call_args_list], MANIFESTS + list(names))

    def test_refuses_unexpected_branch_parent_before_upload(self):
        with self.assertRaisesRegex(ValueError, "catalog parent changed"):
            self.publish(options=("--revision", "candidate", "--expected-parent", "c" * 40))
        self.api.create_repo.assert_not_called()
        self.api.create_commit.assert_not_called()
        self.hub.hf_hub_download.assert_not_called()

    def test_reports_the_written_revision_when_model_document_readback_fails(self):
        directory, _ = self.model_docs()
        self.bad_manifest = "notices/tiny/LICENSE"
        with self.assertRaisesRegex(ValueError, f"Hub created catalog commit {REVISION}.*model document readback"):
            self.publish(options=("--model-docs", f"tiny={directory}"))
        self.api.create_commit.assert_called_once()

    def test_upstream_weight_references_do_not_upload_local_bytes(self):
        reference = {**self.lock, "repo": "example/upstream", "revision": "c" * 40}
        profile = {**self.profile, "files": [reference]}
        for nodes in TIERS:
            self.write_tier(nodes, profile)
        self.assertEqual(self.publish(approved=False), REVISION)
        operations = self.api.create_commit.call_args.kwargs["operations"]
        self.assertEqual([item.path_in_repo for item in operations], MANIFESTS)
        self.assertEqual(json.loads(operations[0].path_or_fileobj)["models"][0]["files"], [reference])

    def test_bad_last_tier_kv_refuses_local_outputs_and_remote_commit(self):
        self.write_tier(4, {**self.profile, "kv_bytes": KV_BYTES + 1})
        with self.assertRaisesRegex(ValueError, "locked KV size mismatch"):
            self.publish()
        self.assertFalse(self.output.exists())
        self.hub.HfApi.assert_not_called()

    def test_corrupt_local_weight_fails_before_any_hub_access(self):
        raw = self.artifact.read_bytes()
        self.artifact.write_bytes(b"X" + raw[1:])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.publish()
        self.assertFalse(self.output.exists())
        self.hub.HfApi.assert_not_called()

    def test_catalog_path_collision_is_rejected_across_tiers(self):
        _, different = self.weight("other", tensor_file(tensor="different"))
        self.write_tier(4, {**self.profile, "id": "other", "files": [different]})
        with self.assertRaisesRegex(ValueError, "catalog path collision"):
            self.publish()
        self.hub.HfApi.assert_not_called()

    def test_requires_redistribution_approval_before_contacting_hub(self):
        with self.assertRaisesRegex(ValueError, "confirm redistribution terms"):
            self.publish(approved=False)
        self.hub.HfApi.assert_not_called()

    def test_public_catalog_refuses_commit(self):
        self.reset_hub(before_private=False)
        with self.assertRaisesRegex(ValueError, "catalog must be private"):
            self.publish()
        self.api.create_commit.assert_not_called()

    def test_stale_parent_stops_before_readback(self):
        self.api.create_commit.side_effect = ValueError("stale parent")
        with self.assertRaisesRegex(ValueError, "stale parent"):
            self.publish()
        self.assertEqual(self.api.create_commit.call_args.kwargs["parent_commit"], PARENT)
        self.api.model_info.assert_called_once_with(REPO)
        self.hub.hf_hub_download.assert_not_called()

    def test_rejects_wrong_revision_or_visibility_at_readback(self):
        for changes in ({"after_sha": "c" * 40}, {"after_private": False}):
            with self.subTest(changes=changes):
                self.reset_hub(**changes)
                with self.assertRaisesRegex(ValueError, "privacy or revision readback"):
                    self.publish()
                self.hub.hf_hub_download.assert_not_called()

    def test_rejects_mismatched_manifest_bytes_on_the_last_tier(self):
        self.bad_manifest = MANIFESTS[-1]
        with self.assertRaisesRegex(ValueError, "manifest readback mismatch for configs/4-node.json"):
            self.publish()
        self.assertEqual(self.hub.hf_hub_download.call_count, len(TIERS))

    def test_rejects_wrong_weight_metadata(self):
        for changes in ({"size": 1}, {"lfs": None}, {"lfs": SimpleNamespace(sha256="c" * 64)},
                        {"rfilename": "weights/missing.gguf"}):
            with self.subTest(changes=changes):
                self.reset_hub(**changes)
                with self.assertRaisesRegex(ValueError, "weight hash readback mismatch"):
                    self.publish()
