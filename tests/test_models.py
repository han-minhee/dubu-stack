from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from unsown_image.models import (
    assemble_comfy_root,
    iter_locked_artifacts,
    load_lock,
    verify_model_root,
)


class ModelsTest(unittest.TestCase):
    def test_default_lock_contains_expected_models_and_loras(self) -> None:
        lock = load_lock()
        self.assertIn("krea-2-turbo-bf16", lock["models"])
        self.assertIn("minimax-h3-image", lock["models"])
        items = iter_locked_artifacts(lock)
        self.assertEqual(len(items), 12)
        loras = {i.lora_name for i in items if i.kind == "lora"}
        self.assertEqual(
            loras,
            {
                "retro-anime",
                "felt-miniature",
                "warm-editorial",
                "risograph",
                "minimalist",
                "chibi-pastel-anime",
            },
        )

    def test_verify_and_assemble_synthetic_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_a = root / "src_a"
            src_b = root / "src_b"
            dest = root / "comfy_models"
            (src_a / "diffusion_models").mkdir(parents=True)
            (src_b / "loras").mkdir(parents=True)

            blob_a = b"model-a-bytes"
            blob_b = b"lora-b-bytes"
            (src_a / "diffusion_models/a.safetensors").write_bytes(blob_a)
            (src_b / "loras/b.safetensors").write_bytes(blob_b)

            lock_path = root / "lock.json"
            lock_data = {
                "schema": 1,
                "models": {
                    "m1": {
                        "name": "M1",
                        "repo": "org/m1",
                        "revision": "rev1",
                        "files": [
                            {
                                "role": "diffusion",
                                "repo": "org/m1",
                                "revision": "rev1",
                                "path": "diffusion_models/a.safetensors",
                                "target": "diffusion_models/a.safetensors",
                                "size": len(blob_a),
                                "sha256": hashlib.sha256(blob_a).hexdigest(),
                            }
                        ],
                        "loras": {
                            "style-b": {
                                "style_id": "style-b",
                                "trigger": "style b",
                                "scale": 1.0,
                                "repo": "org/b",
                                "revision": "revb",
                                "path": "loras/b.safetensors",
                                "target": "loras/b.safetensors",
                                "size": len(blob_b),
                                "sha256": hashlib.sha256(blob_b).hexdigest(),
                            }
                        },
                    }
                },
            }
            lock_path.write_text(json.dumps(lock_data), encoding="utf-8")
            loaded = load_lock(lock_path)

            manifest = assemble_comfy_root([src_a, src_b], dest, loaded, mode="copy")
            self.assertEqual(len(manifest["artifacts"]), 2)
            self.assertTrue((dest / "verified-manifest.json").is_file())

            report = verify_model_root(dest, loaded)
            self.assertTrue(report["ok"])
            self.assertEqual(report["verified_count"], 2)

            (dest / "loras/b.safetensors").write_bytes(b"corrupt")
            bad = verify_model_root(dest, loaded)
            self.assertFalse(bad["ok"])
            self.assertEqual(bad["failure_count"], 1)


if __name__ == "__main__":
    unittest.main()
