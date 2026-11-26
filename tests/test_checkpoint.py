import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "catalog"))
import checkpoint


class CheckpointTest(unittest.TestCase):
    def test_public_checkpoint_inventory(self):
        lock = json.loads(checkpoint.LOCK.read_text())
        expected = {"inkling-2-mini": 2, "qwen3-8-flash-next": 131, "qwen3-8-27b": 18,
                    "gemma-4-31b": 2, "deepseek-v4-1-flash-1017": 48}
        self.assertEqual(set(lock["models"]), set(expected))
        for model, shards in expected.items():
            files = checkpoint.checkpoint_files(lock["models"][model])
            self.assertEqual(sum(item["path"].endswith(".safetensors") for item in files), shards)

    def test_stage_resumes_verified_files_and_verify_hashes_again(self):
        assets = {"config.json": b"{}", "model.safetensors.index.json": b'{"weight_map":{"weight":"model.safetensors"}}',
                  "model.safetensors": b"original"}
        files = [{"path": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                 for name, raw in assets.items()]
        model = {"repo": "publisher/checkpoint", "revision": "a" * 40, "license": "MIT", "files": files}
        lock = {"schema": 1, "converter_revision": "b" * 40, "models": {"demo": model}}

        def download(_, item, root, rate):
            self.assertEqual(rate, "12M")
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


if __name__ == "__main__":
    unittest.main()
