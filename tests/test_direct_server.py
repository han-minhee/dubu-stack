import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "appliance"))
from direct_server import DirectControl, write_presets


class DirectServerTest(unittest.TestCase):
    def test_preset_keeps_embeddings_local_and_generation_on_declared_peers(self):
        profile = {"id": "g", "kind": "generation", "context": 4096, "slots": 4, "cache": "q8_0",
                   "peers": ["10.5.0.2:50052"], "split": [90, 88], "reasoning": "off", "lazy_table": True}
        embed = {**profile, "id": "e", "kind": "embedding", "slots": 1, "cache": "f16", "peers": [],
                 "lazy_table": False}
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "models.ini"
            write_presets(file, {"/models/g.gguf": profile, "/models/e.gguf": embed})
            generation, embedding = file.read_text().split("[e]")
        self.assertIn("ctx-size = 16384", generation)
        self.assertIn("device = ROCm0,RPC0", generation)
        self.assertIn("lazy-mode = on", generation)
        self.assertIn("embeddings = true", embedding)
        self.assertIn("device = ROCm0\n", embedding)
        self.assertNotIn("rpc = ", embedding)

    def test_switch_polls_before_loading_and_restores_previous_model(self):
        control = DirectControl({"a": {"kind": "generation"}, "b": {"kind": "generation"},
                                 "e": {"kind": "embedding"}}, 1)
        calls = []
        states = {"a": "loaded", "b": "unloaded", "e": "loaded"}
        pending = {}

        def request(route, payload=None):
            calls.append((route, payload))
            if route == "/models":
                for key, next_state in list(pending.items()):
                    states[key] = next_state
                    del pending[key]
                return json.loads(json.dumps({"data": [
                    {"id": key, "status": {"value": value, "failed": key == "b" and value == "unloaded"}}
                    for key, value in states.items()
                ]}))
            model = payload["model"]
            if route == "/models/load":
                self.assertNotEqual(states["a"], "loaded")
                pending[model] = "loaded" if model == "a" else "unloaded"
            else:
                pending[model] = "unloaded"
            return {"success": True}

        with patch.object(control, "request", side_effect=request):
            self.assertEqual("a", control.switch("a", "b"))
        self.assertEqual({"a": "loaded", "b": "unloaded", "e": "loaded"}, states)
        self.assertEqual([route for route, _ in calls if route != "/models"],
                         ["/models/unload", "/models/load", "/models/load"])
