import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Event, Thread
import unittest
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "appliance"))
from router import EMBEDDINGS, MODEL_LOAD_TIMEOUT_SECONDS, LemonadeControl, Router


class Backend(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, status, data):
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/v1/health":
            models = [{"model_name": name, "type": kind} for name, kind in self.server.loaded.items()]
            self.reply(200, {"all_models_loaded": models})
        else:
            self.reply(404, {})

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path in ("/v1/load", "/v1/unload"):
            model = data["model_name"]
            self.server.operations.append((self.path, model))
            if self.path == "/v1/unload":
                del self.server.loaded[model]
            elif model == "failed":
                self.reply(500, {"status": "error"})
                return
            else:
                self.server.loaded[model] = "llm"
            self.reply(200, {"status": "success"})
            return
        model = data["model"]
        if model not in self.server.loaded or self.headers.get("Authorization") or self.headers.get("X-Api-Key"):
            self.reply(500, {})
        elif data.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"data: {model}\n\n".encode())
            self.wfile.flush()
            if self.server.finish_stream.wait(3):
                self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.reply(200, {"model": model})


class RouterTest(unittest.TestCase):
    def setUp(self):
        self.backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        self.backend.loaded = {"first": "llm", "embedding": "embedding"}
        self.backend.operations = []
        self.backend.finish_stream = Event()
        self.start(self.backend)
        backend_port = self.backend.server_address[1]
        port_patch = patch("router.LEMONADE_PORT", backend_port)
        port_patch.start()
        self.addCleanup(port_patch.stop)
        models = {name: {"context": 4096, "kind": "generation"} for name in ("first", "next", "failed")}
        models["embedding"] = {"context": 4096, "kind": "embedding"}
        self.switched = Event()
        control = LemonadeControl(models)

        def switch(previous, target):
            try:
                return control.switch(previous, target)
            finally:
                self.switched.set()

        self.router = Router(("127.0.0.1", 0), models, "first", switch)
        self.start(self.router)

    def start(self, server):
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def request(self, route, data=None, method="POST"):
        connection = http.client.HTTPConnection("127.0.0.1", self.router.server_address[1], timeout=3)
        self.addCleanup(connection.close)
        headers = {"Authorization": "Bearer external", "X-Api-Key": "external"}
        connection.request(method, route, json.dumps(data).encode() if isinstance(data, dict) else data, headers)
        return connection.getresponse()

    def wait_for_switch(self):
        self.assertTrue(self.switched.wait(3))
        slot = self.router.generation
        with slot.condition:
            self.assertTrue(slot.condition.wait_for(lambda: slot.pending is None, timeout=3))

    def test_switch_waits_for_stream_and_keeps_embeddings_available(self):
        stream = self.request("/v1/chat/completions", {"model": "first", "stream": True})
        self.assertEqual(stream.readline(), b"data: first\n")
        cold = self.request("/v1/responses", {"model": "next"})
        self.assertEqual(cold.status, 503)
        self.assertEqual(cold.headers["Retry-After"], "3")
        self.assertEqual(self.request("/v1/messages", {"model": "first"}).status, 503)
        self.assertEqual(json.load(self.request(EMBEDDINGS, {"model": "embedding"}))["model"], "embedding")
        self.assertEqual(self.backend.operations, [])
        self.backend.finish_stream.set()
        self.assertIn(b"[DONE]", stream.read())
        self.wait_for_switch()
        self.assertEqual(self.backend.operations, [("/v1/unload", "first"), ("/v1/load", "next")])
        self.assertEqual(json.load(self.request("/v1/responses", {"model": "next"}))["model"], "next")
        self.assertEqual(self.backend.loaded, {"next": "llm", "embedding": "embedding"})

    def test_failed_switch_restores_the_previous_model(self):
        self.assertEqual(self.request("/v1/messages", {"model": "failed"}).status, 503)
        self.wait_for_switch()
        self.assertEqual(self.backend.operations, [
            ("/v1/unload", "first"), ("/v1/load", "failed"), ("/v1/load", "first")])
        self.assertEqual(json.load(self.request("/v1/chat/completions", {}))["model"], "first")
        retry = self.request("/v1/chat/completions", {"model": "failed"})
        self.assertEqual(retry.status, 503)
        self.assertGreater(int(retry.headers["Retry-After"]), 3)
        self.assertEqual(self.backend.loaded, {"first": "llm", "embedding": "embedding"})

    def test_load_deadline_allows_backend_timeout_and_child_cleanup(self):
        self.assertGreater(MODEL_LOAD_TIMEOUT_SECONDS, 900)
        control = LemonadeControl({"first": {"context": 4096, "kind": "generation"}})
        with patch.object(control, "request", side_effect=[{"status": "success"}, {
            "all_models_loaded": [{"model_name": "first", "type": "llm"}],
        }]) as request:
            control.load("first")
        self.assertEqual(request.call_args_list, [
            call("/v1/load", MODEL_LOAD_TIMEOUT_SECONDS, {"model_name": "first", "ctx_size": 4096}),
            call("/v1/health", 15),
        ])

    def test_only_admitted_models_are_routed(self):
        response = self.request("/v1/models?unused=1", method="GET")
        self.assertEqual([item["id"] for item in json.load(response)["data"]], ["first", "next", "failed", "embedding"])
        for method, route, data, status in (
            ("POST", "/v1/load", {"model": "first"}, 404),
            ("POST", "/v1/completions", {"model": "unknown"}, 404),
            ("POST", "/v1/completions", {"model": "embedding"}, 404),
            ("POST", EMBEDDINGS, {"model": "first"}, 404),
            ("POST", EMBEDDINGS, {}, 400),
            ("POST", "/v1/messages", b'{"model":"first","model":"next"}', 400),
        ):
            with self.subTest(method=method, route=route, data=data):
                self.assertEqual(self.request(route, data, method).status, status)
        self.assertEqual(self.backend.operations, [])


if __name__ == "__main__":
    unittest.main()
