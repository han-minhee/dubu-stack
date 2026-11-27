"""Exercise the private NF4 seam without a GPU or a real supervisor."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
from pathlib import Path
import socket
import socketserver
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from test_router import Backend, Router
from nf4 import CHAT, COMPLETIONS, CONTEXT, IDENTITY, MESSAGES, MODEL, RESPONSES, Nf4Session, stateless_body
from router import EMBEDDINGS, LemonadeControl


TEXT = {"role": "user", "content": "What is two plus two?"}
REQUESTS = {
    CHAT: {"model": MODEL, "messages": [TEXT]},
    COMPLETIONS: {"model": MODEL, "prompt": "Two plus two is"},
    RESPONSES: {"model": MODEL, "input": "What is two plus two?"},
    MESSAGES: {"model": MODEL, "messages": [TEXT], "max_tokens": 32},
}


class RequestPolicyTests(unittest.TestCase):
    def test_approved_payloads_and_stateless_responses(self):
        for route, request in REQUESTS.items():
            with self.subTest(route=route):
                decoded = json.loads(stateless_body(route, request))
                expected = {**request, "store": False} if route == RESPONSES else request
                self.assertEqual(decoded, expected)
        anthropic = {**REQUESTS[MESSAGES], "messages": [{**TEXT, "content": [{"type": "text", "text": "Hello"}]}]}
        self.assertEqual(json.loads(stateless_body(MESSAGES, anthropic)), anthropic)

    def test_unsupported_modes_cannot_activate_nf4(self):
        unsupported = (
            (RESPONSES, {"store": True}),
            (RESPONSES, {"store": 0}),
            (RESPONSES, {"previous_response_id": "other"}),
            (RESPONSES, {"background": True}),
            (RESPONSES, {"input": [{"type": "input_image"}]}),
            (RESPONSES, {"tools": [{"type": "shell"}]}),
            (CHAT, {"tools": [{"type": "function"}]}),
            (CHAT, {"messages": [{"role": "tool", "content": "hello"}]}),
            (CHAT, {"messages": [{"role": [], "content": "hello"}]}),
            (CHAT, {"messages": [{**TEXT, "name": "extra"}]}),
            (CHAT, {"stream": "true"}),
            (CHAT, {"stream": True, "stream_options": {"extended": True}}),
            (CHAT, {"max_tokens": True}),
            (CHAT, {"max_tokens": CONTEXT + 1}),
            (CHAT, {"temperature": float("nan")}),
            (COMPLETIONS, {"prompt": ["two plus two"]}),
            (MESSAGES, {"messages": [{"role": "user", "content": [{"type": "image", "text": "x"}]}]}),
            (MESSAGES, {"system": [{"type": "text", "text": "hello"}]}),
        )
        for route, forbidden in unsupported:
            with self.subTest(route=route, fields=list(forbidden)):
                with self.assertRaises(ValueError):
                    stateless_body(route, {**REQUESTS[route], **forbidden})
        with self.assertRaises(ValueError):
            stateless_body(RESPONSES + "?debug=1", REQUESTS[RESPONSES])
        with self.assertRaises(ValueError):
            stateless_body("/v1/load", REQUESTS[CHAT])


if hasattr(socket, "SO_PEERCRED"):
    class UnixTestServer(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True


class SupervisorControl(socketserver.StreamRequestHandler):
    def handle(self):
        owner = False
        try:
            for raw in self.rfile:
                request = json.loads(raw)
                expected_keys = {"model", "version", "action"}
                if not owner:
                    expected_keys.add("key")
                if request.keys() != expected_keys or request["model"] != MODEL or request["version"] != 1:
                    return
                action = request["action"]
                if action == "claim" and not owner and self.server.key is None:
                    self.server.key = request["key"]
                    owner = True
                elif not owner:
                    return
                elif action == "start":
                    self.server.operations.append(("nf4", "start"))
                    if self.server.native.loaded.keys() - {"embedding"}:
                        self.server.overlap = True
                    if self.server.start_failure == "unknown":
                        return
                    self.server.state = "idle" if self.server.start_failure == "clean" else "ready"
                elif action == "stop":
                    self.server.operations.append(("nf4", "stop"))
                    self.server.state = "idle"
                elif action != "status":
                    return
                reply = {"version": 1, "model": MODEL, "identity": self.server.identity, "state": self.server.state}
                self.wfile.write(json.dumps(reply).encode() + b"\n")
        finally:
            if owner:
                self.server.key = None
                self.server.state = "idle"
                self.server.released.set()


class SupervisorData(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        control = self.server.control
        if (self.path not in REQUESTS or control.state != "ready" or not control.key
                or self.headers.get("X-Api-Key") or self.headers.get("Anthropic-Beta")
                or self.headers.get("OpenAI-Beta") or self.headers.get("Authorization") != "Bearer " + control.key):
            self.send_error(401)
            return
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, data))
        if data.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"data: 4\n\n")
            self.wfile.flush()
            if self.server.finish.wait(3):
                self.wfile.write(b"data: [DONE]\n\n")
        else:
            response = json.dumps({"model": data["model"], "text": "4"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)


@unittest.skipUnless(hasattr(socket, "SO_PEERCRED"), "requires Linux Unix socket peer credentials")
class Nf4RouterTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.native = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        self.operations = self.native.operations = []
        self.native.loaded = {"native": "llm", "embedding": "embedding"}
        self.native.finish_stream = Event()
        self.start(self.native)
        port = patch("router.LEMONADE_PORT", self.native.server_address[1])
        port.start()
        self.addCleanup(port.stop)
        self.control = UnixTestServer(str(self.directory / "control.sock"), SupervisorControl)
        self.control.native = self.native
        self.control.operations = self.operations
        self.control.identity = IDENTITY
        self.control.key = None
        self.control.state = "idle"
        self.control.overlap = False
        self.control.start_failure = None
        self.control.released = Event()
        self.start(self.control)
        self.data = UnixTestServer(str(self.directory / "inference.sock"), SupervisorData)
        self.data.control = self.control
        self.data.finish = Event()
        self.data.requests = []
        self.start(self.data)
        (self.directory / "control.sock").chmod(0o600)
        (self.directory / "inference.sock").chmod(0o600)
        self.models = {
            "native": {"context": 4096, "kind": "generation"},
            "embedding": {"context": 4096, "kind": "embedding"},
        }

    def start(self, server):
        Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def configure(self):
        self.session = Nf4Session(self.directory)
        self.addCleanup(self.session.close)
        self.router = Router(("127.0.0.1", 0), self.models, "native", nf4_session=self.session)
        self.start(self.router)

    def request(self, path, data=None, method="POST"):
        connection = http.client.HTTPConnection("127.0.0.1", self.router.server_address[1], timeout=4)
        self.addCleanup(connection.close)
        headers = {
            "Authorization": "Bearer external", "X-Api-Key": "external",
            "OpenAI-Beta": "sample", "Anthropic-Beta": "sample",
        }
        connection.request(method, path, json.dumps(data).encode() if data is not None else None, headers)
        return connection.getresponse()

    def wait_switch(self, expected):
        slot = self.router.generation
        with slot.condition:
            self.assertTrue(slot.condition.wait_for(lambda: slot.pending is None, 4))
            self.assertEqual(slot.active, expected)

    def switch(self, model):
        response = self.request(CHAT, {"model": model, "messages": [TEXT]})
        self.assertEqual(response.status, 503)
        self.assertEqual(response.headers["Retry-After"], "3")
        response.read()

    def test_one_router_drains_in_both_directions_and_routes_all_sdk_posts(self):
        self.configure()
        listed = json.load(self.request("/v1/models", method="GET"))
        self.assertEqual([entry["id"] for entry in listed["data"]], ["native", "embedding", MODEL])
        invalid = self.request(RESPONSES, {**REQUESTS[RESPONSES], "store": True})
        self.assertEqual(invalid.status, 400)
        self.assertEqual(self.operations, [])

        stream = self.request(CHAT, {"model": "native", "stream": True})
        self.assertEqual(stream.readline(), b"data: native\n")
        self.switch(MODEL)
        self.assertEqual(self.operations, [])
        self.assertEqual(json.load(self.request(EMBEDDINGS, {"model": "embedding"}))["model"], "embedding")
        self.native.finish_stream.set()
        self.assertIn(b"[DONE]", stream.read())
        self.wait_switch(MODEL)
        self.assertEqual(self.operations, [("/v1/unload", "native"), ("nf4", "start")])
        self.assertFalse(self.control.overlap)

        for route, request in REQUESTS.items():
            self.assertEqual(json.load(self.request(route, request))["model"], MODEL)
        self.assertIs(self.data.requests[2][1]["store"], False)
        self.assertEqual(self.request("/v1/unload", {"model": MODEL}).status, 404)
        self.assertEqual(self.request(EMBEDDINGS, {"model": MODEL}).status, 404)

        stream = self.request(CHAT, {**REQUESTS[CHAT], "stream": True})
        self.assertEqual(stream.readline(), b"data: 4\n")
        self.switch("native")
        self.assertEqual(self.operations[-1], ("nf4", "start"))
        self.data.finish.set()
        self.assertIn(b"[DONE]", stream.read())
        self.wait_switch("native")
        self.assertEqual(self.operations[-2:], [("nf4", "stop"), ("/v1/load", "native")])
        self.assertEqual(json.load(self.request(CHAT, {}))["model"], "native")
        self.assertEqual(self.control.state, "idle")
        self.session.close()
        self.assertTrue(self.control.released.wait(2))

    def test_clean_nf4_failure_restores_native(self):
        self.configure()
        self.control.start_failure = "clean"
        self.switch(MODEL)
        self.wait_switch("native")
        self.assertEqual(self.operations, [("/v1/unload", "native"), ("nf4", "start"), ("/v1/load", "native")])
        self.assertEqual(json.load(self.request(CHAT, {}))["model"], "native")

    def test_lost_supervisor_fences_generation_and_allows_embeddings(self):
        self.configure()
        self.control.start_failure = "unknown"
        self.switch(MODEL)
        self.wait_switch(None)
        self.assertEqual(self.operations, [("/v1/unload", "native"), ("nf4", "start")])
        self.switch("native")
        self.wait_switch(None)
        self.assertEqual(self.operations, [("/v1/unload", "native"), ("nf4", "start")])
        self.assertEqual(json.load(self.request(EMBEDDINGS, {"model": "embedding"}))["model"], "embedding")

    def test_active_supervisor_loss_invalidates_the_slot_without_implicit_fallback(self):
        self.configure()
        self.switch(MODEL)
        self.wait_switch(MODEL)
        self.session.close()
        self.assertTrue(self.control.released.wait(2))
        self.assertEqual(self.request(CHAT, REQUESTS[CHAT]).status, 502)
        self.wait_switch(None)
        self.assertEqual(self.operations, [("/v1/unload", "native"), ("nf4", "start")])

    def test_uncertain_native_unload_never_starts_nf4(self):
        self.configure()
        with patch.object(LemonadeControl, "unload", side_effect=TimeoutError):
            self.switch(MODEL)
            self.wait_switch(None)
        self.switch("native")
        self.wait_switch(None)
        self.assertEqual(self.operations, [])
        self.assertEqual(self.control.state, "idle")

    def test_private_socket_mode_and_exact_identity_are_required(self):
        socket_path = self.directory / "control.sock"
        socket_path.chmod(0o666)
        with self.assertRaisesRegex(RuntimeError, "private"):
            Nf4Session(self.directory)
        socket_path.chmod(0o600)
        self.control.identity = {**IDENTITY, "sdk_wheel": "different"}
        with self.assertRaisesRegex(RuntimeError, "pinned profile"):
            Nf4Session(self.directory)
        self.assertTrue(self.control.released.wait(2))

    def test_second_claim_is_refused_while_session_is_live(self):
        self.configure()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            Nf4Session(self.directory)
        self.assertEqual(self.session.status(), "idle")
        self.assertFalse(self.control.released.is_set())
