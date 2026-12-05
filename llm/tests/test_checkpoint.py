import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "catalog"))
from dubu_llm.catalog import checkpoint


class CheckpointTest(unittest.TestCase):
    def test_public_checkpoint_inventory(self):
        lock = json.loads(checkpoint.LOCK.read_text())
        expected = {"inkling-2-mini": 2, "qwen3-8-flash-next": 131, "qwen3-8-27b": 18,
                    "gemma-4-31b": 2, "minimax-m3-1-flash": 48, "hy4-flash": 148, "qwen4-35b-a3b": 33}
        self.assertEqual(set(lock["models"]), set(expected))
        for model, shards in expected.items():
            files = checkpoint.checkpoint_files(lock["models"][model])
            self.assertEqual(sum(item["path"].endswith(".safetensors") for item in files), shards)
        for name, model in lock["models"].items():
            source, _ = checkpoint.publisher_source(name, lock)
            self.assertEqual(source["converter_revision"], model.get("converter_revision", lock["converter_revision"]))

    def test_stage_resumes_verified_files_and_verify_hashes_again(self):
        assets = {"config.json": b"{}", "model.safetensors.index.json": b'{"weight_map":{"weight":"model.safetensors"}}',
                  "model.safetensors": b"original"}
        files = [{"path": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                 for name, raw in assets.items()]
        model = {"repo": "publisher/checkpoint", "revision": "a" * 40, "license": "MIT", "files": files}
        lock = {"schema": 1, "converter_revision": "b" * 40, "models": {"demo": model}}

        def download(_, item, root, rate, scratch):
            self.assertEqual(rate, "12M")
            self.assertIsNone(scratch)
            (root / item["path"]).write_bytes(assets[item["path"]])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(checkpoint, "download_aria2", side_effect=download) as fetch, \
                    patch.object(checkpoint, "GIB", 1):
                result = checkpoint.run("stage", "demo", lock, root, True, "12M")
                self.assertEqual(fetch.call_count, len(assets))
                fetch.reset_mock()
                self.assertEqual(checkpoint.run("stage", "demo", lock, root, True, "12M"), result)
                fetch.assert_not_called()
            with patch.object(checkpoint.hashlib, "file_digest", wraps=hashlib.file_digest) as verify:
                self.assertEqual(checkpoint.run("verify", "demo", lock, root), result)
                self.assertEqual(verify.call_count, len(assets))
            (root / "model.safetensors").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                checkpoint.run("verify", "demo", lock, root)

    def test_scratch_keeps_completed_download_until_it_can_be_promoted(self):
        raw = b"verified weights"
        item = {"path": "model.safetensors", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        model = {"repo": "publisher/checkpoint", "revision": "a" * 40}

        def finish_transfer_then_fail(command, **_kwargs):
            directory = Path(next(arg.removeprefix("--dir=") for arg in command if arg.startswith("--dir=")))
            self.assertTrue(directory.is_relative_to(scratch))
            (directory / item["path"]).write_bytes(raw)
            raise subprocess.CalledProcessError(1, command)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkpoint"
            scratch = Path(directory) / "scratch"
            root.mkdir()
            with patch.object(checkpoint.subprocess, "run", side_effect=finish_transfer_then_fail) as fetch:
                with self.assertRaises(subprocess.CalledProcessError):
                    checkpoint.download_aria2(model, item, root, "1M", scratch)
                self.assertFalse((root / item["path"]).exists())
                receipt = checkpoint.download_aria2(model, item, root, "1M", scratch)
                fetch.assert_called_once()
            self.assertEqual(receipt["sha256"], item["sha256"])
            self.assertEqual((root / item["path"]).read_bytes(), raw)
            self.assertFalse(list(scratch.rglob(item["path"])))

    def test_verified_copy_never_overwrites_a_conflicting_destination(self):
        raw = b"verified weights"
        item = {"path": "model.safetensors", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            partial, target = root / "scratch", root / item["path"]
            partial.write_bytes(raw)
            target.write_bytes(b"other checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                checkpoint.copy_verified(partial, target, item)
            self.assertEqual(target.read_bytes(), b"other checkpoint")
            self.assertEqual(partial.read_bytes(), raw)
            self.assertEqual(set(root.iterdir()), {partial, target})
            target.unlink()
            checkpoint.copy_verified(partial, target, item)
            self.assertEqual(target.read_bytes(), raw)
            self.assertEqual(list(root.iterdir()), [target])

    def test_same_volume_download_preserves_a_shard_published_during_transfer(self):
        raw = b"verified weights"
        item = {"path": "model.safetensors", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        model = {"repo": "publisher/checkpoint", "revision": "a" * 40}
        for published in (raw, b"other checkpoint"):
            with self.subTest(published=published), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                target = root / item["path"]
                partial = root / ".dubu-downloads" / item["path"]
                installed = {}

                def finish_transfer(_command, **_kwargs):
                    partial.write_bytes(raw)
                    target.write_bytes(published)
                    installed["identity"] = checkpoint.stat_identity(target.stat())

                with patch.object(checkpoint.subprocess, "run", side_effect=finish_transfer):
                    if published == raw:
                        receipt = checkpoint.download_aria2(model, item, root, "1M")
                        self.assertEqual(receipt["stat"], installed["identity"])
                        self.assertFalse(partial.exists())
                    else:
                        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                            checkpoint.download_aria2(model, item, root, "1M")
                        self.assertEqual(partial.read_bytes(), raw)
                self.assertEqual(checkpoint.stat_identity(target.stat()), installed["identity"])
                self.assertEqual(target.read_bytes(), published)

    def test_reference_fetch_reuses_the_checksum_of_a_single_download(self):
        from dubu_llm.quantsearch import promote

        raw = b"verified weights"
        file = {"path": "part-01.gguf", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        ref = {"id": "direct", "repo": "publisher/checkpoint", "revision": "a" * 40, "files": [file]}

        def complete_transfer(command, **_kwargs):
            partial = Path(next(arg.removeprefix("--dir=") for arg in command if arg.startswith("--dir=")))
            (partial / file["path"]).write_bytes(raw)

        runtime = promote.checkpoint
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(spec="example", output=root, only=None, aria2=True, rate_limit="1M", scratch=None)
            with patch.object(promote.specs, "load", return_value={"references": [ref]}), \
                    patch.object(runtime.subprocess, "run", side_effect=complete_transfer) as fetch, \
                    patch.object(runtime.hashlib, "file_digest", wraps=hashlib.file_digest) as digest:
                result = promote.fetch_refs(args)
                self.assertEqual(digest.call_count, 1)
                fetch.assert_called_once()
                digest.reset_mock()
                self.assertEqual(promote.fetch_refs(args), result)
                self.assertEqual(digest.call_count, 1)
                path = Path(result["references"]["direct"])
                path.write_bytes(b"changed weights!")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    promote.fetch_refs(args)


if __name__ == "__main__":
    unittest.main()
