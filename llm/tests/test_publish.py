"""Validate the publisher transaction against fixture GGUFs and a mock Hub."""

import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_catalog import tensor_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from dubu_llm.catalog import publish as dubu_publish


REPO = "example/dubu-test"
TOKEN = "fixture-token"
PARENT = "a" * 40
REVISION = "b" * 40
TINY_REPO = "example/Tiny-dubu"
TINYPIN = "d" * 40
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
        self.api.create_commit.side_effect = self.record_commit
        self.api.model_info.side_effect = self.model_info
        self.contents = {}
        self.current = {}
        self.before_private = before_private
        self.after_private = after_private
        self.after_sha = after_sha
        self.weight_updates = weight_updates
        self.hub = ModuleType("huggingface_hub")
        self.hub.HfApi = Mock(return_value=self.api)
        self.hub.CommitOperationAdd = SimpleNamespace
        self.hub.hf_hub_download = Mock(side_effect=self.manifest_readback)
        self.bad_manifest = None

    def record_commit(self, repo, *, operations, **kwargs):
        oid = REVISION if repo == REPO else TINYPIN if repo == TINY_REPO else "e" * 40
        self.contents[repo, oid] = {item.path_in_repo: item.path_or_fileobj for item in operations}
        self.current[repo] = oid
        return SimpleNamespace(oid=oid)

    def model_info(self, repo, *, revision=None, files_metadata=False):
        if revision is None or revision == "candidate":
            oid = self.current.get(repo, PARENT)
            private = self.before_private if repo == REPO else True
        else:
            oid = self.after_sha if repo == REPO else revision
            private = self.after_private if repo == REPO else True
        siblings = []
        for name, raw in self.contents.get((repo, oid), {}).items():
            fields = {"rfilename": name, "size": len(raw), "lfs": None}
            if isinstance(raw, str):
                data = Path(raw).read_bytes()
                fields.update(size=len(data), lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()))
                fields.update(self.weight_updates)
            siblings.append(SimpleNamespace(**fields))
        return SimpleNamespace(private=private, sha=oid, siblings=siblings)

    def operations(self, repo):
        return next(call.kwargs["operations"] for call in self.api.create_commit.call_args_list if call.args == (repo,))

    def test_local_catalog_assembles_only_requested_tiers_and_names_required_topology(self):
        variant, _ = self.variant("extra", 2)
        self.publish(online=False, variants=[("extra", variant)], options=("--tier", "1", "--tier", "2"))
        tiers = self.output / "configs"
        single = json.loads((tiers / "1-node.json").read_text())
        pair = json.loads((tiers / "2-node.json").read_text())
        self.assertEqual(single["minimum_nodes"], {"extra": 2})
        self.assertEqual(pair["status"], "candidate")
        self.assertIn("extra", {profile["id"] for profile in pair["models"]})
        self.assertFalse((tiers / "4-node.json").exists())

    def manifest_readback(self, repo, name, *, revision, token):
        self.assertEqual(token, TOKEN)
        raw = self.contents[repo, revision][name]
        target = self.root / "readback" / repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"changed" if name == self.bad_manifest else raw)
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

    def publish(self, *, online=True, approved=True, variants=(), options=(), defaults=True):
        args = ["dubu_publish", "--configs", str(self.configs), "--models", str(self.models),
                "--output", str(self.output)]
        aliases = set()
        for nodes in TIERS:
            tier = json.loads((self.configs / f"{nodes}-node.json").read_text())
            aliases.update(model["id"] for model in tier["models"] if any("repo" not in file for file in model["files"]))
        for alias, manifest in variants:
            args.extend(("--variant", f"{alias}={manifest}"))
            aliases.add(alias)
        if online:
            args.extend(("--repo", REPO, "--token-file", str(self.token_file)))
            for alias in sorted(aliases):
                if defaults and "--model-repo" not in options:
                    args.extend(("--model-repo", f"{alias}=example/{alias.title()}-dubu"))
                if defaults and "--model-docs" not in options:
                    directory = self.root / "default-documents" / alias
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / "LICENSE").write_text("License")
                    (directory / "README.md").write_text("Card")
                    args.extend(("--model-docs", f"{alias}={directory}"))
        if approved:
            args.append("--redistribution-approved")
        args.extend(options)
        with patch.object(sys, "argv", args), patch.dict(sys.modules, {"huggingface_hub": self.hub}),                 patch("sys.stdout", new_callable=io.StringIO) as stdout:
            dubu_publish.main()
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

    def test_stages_selected_offline_tiers_by_hash(self):
        variant, artifact = self.variant("extra", 2, tensor="pooled")
        cache = self.root / "offline-cache"
        options = ("--tier", "1", "--tier", "2", "--offline-cache", str(cache))
        self.publish(online=False, variants=(("extra", variant),), options=options)
        self.assertTrue((self.output / "configs/1-node.json").is_file())
        self.assertTrue((self.output / "configs/2-node.json").is_file())
        self.assertFalse((self.output / "configs/4-node.json").exists())
        blob = cache / artifact["sha256"]
        self.assertTrue(blob.samefile(variant.with_name("extra-2node.gguf")))
        self.publish(online=False, variants=(("extra", variant),), options=options)
        blob.unlink()
        blob.write_bytes(b"!" * artifact["bytes"])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.publish(online=False, variants=(("extra", variant),), options=options)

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

    def test_publishes_variant_from_optimizer_directory_to_its_own_repo(self):
        manifest, lock = self.variant("extra", 4)
        self.assertEqual(self.publish(variants=[("extra", manifest)]), REVISION)
        operations = self.operations("example/Extra-dubu")
        self.assertEqual(operations[-1].path_in_repo, "Extra-dubu-4node.gguf")
        self.assertEqual(operations[-1].path_or_fileobj, str(manifest.parent / Path(lock["path"]).name))
        tier = json.loads(self.operations(REPO)[-1].path_or_fileobj)
        self.assertEqual(tier["models"][1]["files"][0], {
            **lock, "path": "Extra-dubu-4node.gguf", "repo": "example/Extra-dubu", "revision": "e" * 40,
        })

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
        with self.assertRaisesRegex(ValueError, "require a local weight"):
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
        inspect = dubu_publish.inspect_model
        with patch("dubu_llm.catalog.checkpoint.hashlib.file_digest", wraps=hashlib.file_digest) as digest, \
                patch.object(dubu_publish, "inspect_model", wraps=inspect) as placement:
            self.publish(online=False)
        self.assertEqual(digest.call_count, 1)
        self.assertEqual(placement.call_count, len(TIERS))

    def test_changed_weight_cannot_reuse_a_previous_tier_hash(self):
        inspect = dubu_publish.inspect_model
        raw = self.artifact.read_bytes()
        modified = raw[:-1] + bytes([raw[-1] ^ 1])
        original = self.artifact.stat()

        def inspect_and_change(*args, **kwargs):
            result = inspect(*args, **kwargs)
            self.artifact.write_bytes(modified)
            os.utime(self.artifact, ns=(original.st_atime_ns, original.st_mtime_ns - 2_000_000_000))
            return result

        with patch.object(dubu_publish, "inspect_model", side_effect=inspect_and_change):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.publish()
        self.assertFalse(self.output.exists())
        self.hub.HfApi.assert_not_called()

    def test_refuses_a_weight_changed_after_validation_before_creating_commit(self):
        raw = self.artifact.read_bytes()
        original_stat = self.artifact.stat()

        def change_weight(*args, **kwargs):
            self.artifact.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            os.utime(
                self.artifact,
                ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns + 2_000_000_000),
            )

        self.api.create_repo.side_effect = change_weight
        with self.assertRaisesRegex(ValueError, "file changed during catalog validation"):
            self.publish()
        self.api.create_commit.assert_not_called()

    def test_publishes_model_before_parent_guarded_manifest_only_commit(self):
        self.assertEqual(self.publish(), REVISION)
        self.hub.HfApi.assert_called_once_with(token=TOKEN)
        self.assertEqual([item.args for item in self.api.create_commit.call_args_list], [(TINY_REPO,), (REPO,)])
        transaction = self.api.create_commit.call_args
        self.assertEqual(transaction.kwargs["parent_commit"], PARENT)
        self.assertEqual(transaction.kwargs["repo_type"], "model")
        files = [item.path_in_repo for item in self.operations(TINY_REPO)]
        self.assertEqual(files, ["LICENSE", "README.md", "dubu-model.json", "SHA256SUMS"] +
                         [f"Tiny-dubu-{nodes}node.gguf" for nodes in TIERS])
        operations = self.operations(REPO)
        self.assertEqual([item.path_in_repo for item in operations], MANIFESTS)
        for nodes, operation in zip(TIERS, operations):
            self.assertEqual(operation.path_or_fileobj, (self.output / operation.path_in_repo).read_bytes())
            self.assertEqual(json.loads(operation.path_or_fileobj)["models"][0]["files"][0], {
                **self.lock, "path": f"Tiny-dubu-{nodes}node.gguf", "repo": TINY_REPO, "revision": TINYPIN,
            })

    def test_publishes_model_documents_to_root_and_pins_candidate_branch(self):
        directory, files = self.model_docs(notice=True)
        self.assertEqual(self.publish(options=(
            "--model-docs", f"tiny={directory}", "--revision", "candidate", "--expected-parent", PARENT,
        )), REVISION)
        self.api.create_repo.assert_called_once_with(TINY_REPO, repo_type="model", private=True, exist_ok=True)
        commit = self.api.create_commit.call_args.kwargs
        self.assertEqual((commit["revision"], commit["parent_commit"]), ("candidate", PARENT))
        self.assertEqual([item.path_in_repo for item in commit["operations"]], MANIFESTS)
        self.assertEqual({item.path_in_repo: item.path_or_fileobj for item in self.operations(TINY_REPO)
                          if item.path_in_repo in files}, files)

    def test_refuses_unexpected_branch_parent_before_upload(self):
        with self.assertRaisesRegex(ValueError, "catalog parent changed"):
            self.publish(options=("--revision", "candidate", "--expected-parent", "c" * 40))
        self.api.create_repo.assert_not_called()
        self.api.create_commit.assert_not_called()
        self.hub.hf_hub_download.assert_not_called()

    def test_catalog_append_cannot_drop_profiles_from_any_pinned_parent_tier(self):
        reference = {**self.lock, "repo": "example/upstream", "revision": "c" * 40}
        prior_profile = {**self.profile, "id": "retained", "files": [reference]}
        for nodes in TIERS:
            with self.subTest(nodes=nodes):
                self.reset_hub()
                filename = f"configs/{nodes}-node.json"
                proposed = json.loads((self.configs / f"{nodes}-node.json").read_bytes())
                proposed["default_generation"] = "tiny"
                proposed["models"].append(prior_profile)
                self.contents[REPO, PARENT] = {filename: json.dumps(proposed).encode()}
                with self.assertRaisesRegex(ValueError, "would remove published models: retained"):
                    self.publish(options=("--expected-parent", PARENT))
                self.hub.hf_hub_download.assert_called_once_with(REPO, filename, revision=PARENT, token=TOKEN)
                self.api.create_repo.assert_not_called()
                self.api.create_commit.assert_not_called()

    def test_partial_model_publish_retains_existing_tier_checksums(self):
        old_path = self.root / "retained.gguf"
        old_weight = tensor_file(tensor="retained")
        old_path.write_bytes(old_weight)
        old_name = "Tiny-dubu-1node-Q8_0.gguf"
        self.contents[TINY_REPO, PARENT] = {
            "dubu-model.json": b'{\n  "schema": 1,\n  "model": "tiny"\n}\n',
            old_name: str(old_path),
        }
        self.assertEqual(self.publish(), REVISION)
        operations = {item.path_in_repo: item.path_or_fileobj for item in self.operations(TINY_REPO)}
        self.assertNotIn(old_name, operations)
        checksums = dict(line.split("  ")[::-1] for line in operations["SHA256SUMS"].decode().splitlines())
        self.assertEqual(checksums, {old_name: hashlib.sha256(old_weight).hexdigest(),
                                     **{f"Tiny-dubu-{n}node.gguf": self.lock["sha256"] for n in TIERS}})

    def test_reports_the_written_revision_when_model_document_readback_fails(self):
        self.bad_manifest = "LICENSE"
        with self.assertRaisesRegex(ValueError, f"Hub created model commit {TINYPIN}.*model document readback"):
            self.publish()
        self.api.create_commit.assert_called_once()
        self.assertEqual(self.api.create_commit.call_args.args, (TINY_REPO,))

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

    def test_different_models_can_have_the_same_local_basename(self):
        _, different = self.weight("other", tensor_file(tensor="different"))
        self.write_tier(4, {**self.profile, "id": "other", "files": [different]})
        self.assertEqual(self.publish(), REVISION)
        four = json.loads(self.operations(REPO)[-1].path_or_fileobj)["models"][0]["files"][0]
        self.assertEqual(four["repo"], "example/Other-dubu")
        self.assertEqual(four["path"], "Other-dubu-4node-tiny.gguf")

    def test_foreign_weight_lock_allowed_locally_but_rejected_before_hub(self):
        reference = {**self.lock, "repo": "upstream/Tiny", "revision": "c" * 40}
        self.write_tier(4, {**self.profile, "files": [reference]})
        self.publish(online=False)
        with self.assertRaisesRegex(ValueError, "repository owned by example"):
            self.publish()
        self.hub.HfApi.assert_not_called()

    def test_rejects_foreign_model_upload_destination_before_hub(self):
        with self.assertRaisesRegex(ValueError, "repository owned by example"):
            self.publish(options=("--model-repo", "tiny=upstream/Tiny-dubu"))
        self.hub.HfApi.assert_not_called()

    def test_checks_ownership_of_every_model_before_uploading_weights(self):
        variant, _ = self.variant("zeta", 4)
        existing = "example/Zeta-dubu"
        self.contents[existing, PARENT] = {"model.safetensors": b"unrelated weight"}
        with self.assertRaisesRegex(ValueError, "use an empty model repository"):
            self.publish(variants=[("zeta", variant)])
        self.api.create_commit.assert_not_called()

    def test_requires_separate_model_repo_and_documents_before_accessing_hub(self):
        with self.assertRaisesRegex(ValueError, "supply --model-repo"):
            self.publish(defaults=False)
        with self.assertRaisesRegex(ValueError, "supply --model-docs"):
            self.publish(defaults=False, options=("--model-repo", f"tiny={TINY_REPO}"))
        with self.assertRaisesRegex(ValueError, "uma-models is retired"):
            self.publish(options=("--repo", "han-minhee/uma-models"))
        self.hub.HfApi.assert_not_called()

    def test_published_filename_preserves_quantization_and_shard_sequence(self):
        self.assertEqual(
            dubu_publish.release_filename("han-minhee/Inkling-2-Mini-dubu", "inkling-2-mini", 2,
                                          "inkling-2-mini-2node-UD-Q4_K_M-00001-of-00002.gguf"),
            "Inkling-2-Mini-dubu-2node-UD-Q4_K_M-00001-of-00002.gguf",
        )

    def test_requires_redistribution_approval_before_contacting_hub(self):
        with self.assertRaisesRegex(ValueError, "confirm redistribution terms"):
            self.publish(approved=False)
        self.hub.HfApi.assert_not_called()

    def test_public_catalog_refuses_commit(self):
        self.reset_hub(before_private=False)
        with self.assertRaisesRegex(ValueError, "pinned private Hugging Face catalog"):
            self.publish()
        self.api.create_commit.assert_not_called()

    def test_stale_catalog_parent_keeps_model_commit_reusable(self):
        def commit(repo, **kwargs):
            if repo == REPO:
                raise ValueError("stale parent")
            return self.record_commit(repo, **kwargs)
        self.api.create_commit.side_effect = commit
        with self.assertRaisesRegex(ValueError, "stale parent"):
            self.publish()
        self.api.create_commit.side_effect = self.record_commit
        self.assertEqual(self.publish(), REVISION)
        self.assertEqual([item.args for item in self.api.create_commit.call_args_list],
                         [(TINY_REPO,), (REPO,), (REPO,)])

    def test_rejects_wrong_revision_or_visibility_at_readback(self):
        for changes in ({"after_sha": "c" * 40}, {"after_private": False}):
            with self.subTest(changes=changes):
                self.reset_hub(**changes)
                with self.assertRaisesRegex(ValueError, "privacy or revision readback"):
                    self.publish()
                self.assertFalse(any(item.args[0] == REPO for item in self.hub.hf_hub_download.call_args_list))

    def test_rejects_mismatched_manifest_bytes_on_the_last_tier(self):
        self.bad_manifest = MANIFESTS[-1]
        with self.assertRaisesRegex(ValueError, "manifest readback mismatch for configs/4-node.json"):
            self.publish()
        self.assertEqual(sum(item.args[0] == REPO for item in self.hub.hf_hub_download.call_args_list), len(TIERS))

    def test_rejects_wrong_weight_metadata(self):
        for changes in ({"size": 1}, {"lfs": None}, {"lfs": SimpleNamespace(sha256="c" * 64)},
                        {"rfilename": "weights/missing.gguf"}):
            with self.subTest(changes=changes):
                self.reset_hub(**changes)
                with self.assertRaisesRegex(ValueError, "weight hash readback mismatch"):
                    self.publish()
