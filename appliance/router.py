"""Route admitted model IDs to private inference backends."""

import http.client
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import BoundedSemaphore, Condition, Thread
import time

from direct_server import DirectControl

LEMONADE_PORT = 13305
ROUTER_PORT = 13306
MAX_BODY = 8 * 1024 * 1024
MAX_ACTIVE_REQUESTS = 128
SWITCH_RETRY_SECONDS = 3
FAILED_SWITCH_RETRY_SECONDS = 30
SWITCH_DRAIN_SECONDS = 120
# Allow the native 900-second startup deadline and time for child cleanup.
MODEL_LOAD_TIMEOUT_SECONDS = 960
EMBEDDINGS = "/v1/embeddings"
MESSAGES = "/v1/messages"
GENERATION_ROUTES = frozenset({"/v1/chat/completions", "/v1/responses", "/v1/completions", MESSAGES})
RESPONSE_HEADERS = ("Content-Type", "Content-Encoding", "Retry-After", "X-Request-Id", "Request-Id")


def json_object(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError("duplicate JSON key")
        data[key] = value
    return data


class Router(ThreadingHTTPServer):
    def __init__(self, address, models, default_generation, switch=None, *, nf4_session=None,
                 direct=False):
        self.mixed_generation = None
        if nf4_session is not None:
            from nf4 import CONTEXT, MODEL, MixedGeneration

            if switch is not None or direct or MODEL in models:
                raise ValueError("The NF4 profile must use the shared native generation controller")
            self.mixed_generation = MixedGeneration(LemonadeControl(models), nf4_session, default_generation)
            switch = self.mixed_generation.switch
            models = {**models, MODEL: {"kind": "generation", "context": CONTEXT}}
        super().__init__(address, RequestHandler)
        self.models = models
        self.default_generation = default_generation
        self.in_flight = BoundedSemaphore(MAX_ACTIVE_REQUESTS)
        self.direct = direct
        if switch is None:
            control = DirectControl(models, LEMONADE_PORT) if direct else LemonadeControl(models)
            switch = control.switch
        self.generation = GenerationSlot(default_generation, switch)


class GenerationSlot:
    """Keep one generation backend resident and hold leases until responses finish."""

    def __init__(self, active, switch):
        self.condition = Condition()
        self.active = active
        self.pending = None
        self.readers = 0
        self.failed_until = {}
        self.switch = switch

    def acquire(self, model):
        with self.condition:
            if self.pending is not None:
                return SWITCH_RETRY_SECONDS
            if self.active == model:
                self.readers += 1
                return 0
            wait = self.failed_until.get(model, 0) - time.monotonic()
            if wait > 0:
                return int(wait) + 1
            self.pending = model
            Thread(target=self.activate, args=(model,), daemon=True).start()
            return SWITCH_RETRY_SECONDS

    def release(self):
        with self.condition:
            self.readers -= 1
            if not self.readers:
                self.condition.notify()

    def invalidate(self, model):
        with self.condition:
            if self.active == model and self.pending is None:
                self.active = None

    def activate(self, model):
        with self.condition:
            previous = self.active
            drained = self.condition.wait_for(lambda: not self.readers, timeout=SWITCH_DRAIN_SECONDS)
        active = previous
        if drained:
            try:
                active = self.switch(previous, model)
            except (OSError, RuntimeError, ValueError, http.client.HTTPException):
                active = None
        with self.condition:
            self.active = active
            self.pending = None
            if active != model:
                self.failed_until[model] = time.monotonic() + FAILED_SWITCH_RETRY_SECONDS
            self.condition.notify_all()
        if active != model:
            print(f"Halo model activation for {model} did not complete. Active model: {active}.", flush=True)


class LemonadeControl:
    def __init__(self, models):
        self.models = {name: config["context"] for name, config in models.items() if config["kind"] == "generation"}

    def request(self, route, timeout, payload=None):
        body = json.dumps(payload).encode() if payload is not None else None
        method = "GET" if body is None else "POST"
        with closing(http.client.HTTPConnection("127.0.0.1", LEMONADE_PORT, timeout=timeout)) as connection:
            connection.request(method, route, body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            content = response.read(1024 * 1024 + 1)
        if response.status != 200 or len(content) > 1024 * 1024:
            raise RuntimeError(f"Lemonade control operation {route} returned HTTP {response.status}")
        return json.loads(content)

    def loaded(self):
        result = self.request("/v1/health", 15)
        models = result.get("all_models_loaded") if isinstance(result, dict) else None
        if not isinstance(models, list) or any(not isinstance(item, dict) for item in models):
            raise ValueError("Lemonade did not return a model inventory")
        return {item.get("model_name") for item in models if item.get("type") == "llm"}

    def load(self, model):
        result = self.request("/v1/load", MODEL_LOAD_TIMEOUT_SECONDS,
                              {"model_name": model, "ctx_size": self.models[model]})
        if not isinstance(result, dict) or result.get("status") != "success" or self.loaded() != {model}:
            raise RuntimeError("Lemonade did not make the requested model the only resident generation model")

    def unload(self, model):
        result = self.request("/v1/unload", 45, {"model_name": model})
        if not isinstance(result, dict) or result.get("status") != "success" or self.loaded():
            raise RuntimeError("Lemonade did not release the generation slot")

    def switch(self, previous, target):
        loaded = self.loaded()
        if previous is None and len(loaded) == 1 and loaded.issubset(self.models):
            previous = next(iter(loaded))
            if previous == target:
                return target
        expected = {previous} if previous is not None else set()
        if not loaded.issubset(expected):
            raise RuntimeError("the backend has an unexpected resident generation model")
        try:
            if previous in loaded:
                self.unload(previous)
            self.load(target)
        except (OSError, RuntimeError, ValueError, http.client.HTTPException):
            loaded = self.loaded()
            if loaded == {target}:
                self.unload(target)
                loaded = set()
            if previous is not None and not loaded:
                self.load(previous)
                return previous
            return previous if loaded == expected else None
        return target


class RequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 15

    def log_message(self, *_):
        pass

    def send_json(self, status, document, retry_after=0):
        content = json.dumps(document, separators=(",", ":")).encode()
        self.send_response_only(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        if retry_after:
            self.send_header("Retry-After", str(retry_after))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self.wfile.write(content)

    def error(self, status, code, message, retry_after=0):
        error_type = "invalid_request_error" if status < 500 else "api_error"
        if self.path.partition("?")[0] == MESSAGES:
            error_type = {404: "not_found_error", 429: "rate_limit_error", 503: "overloaded_error"}.get(
                status, error_type)
            self.send_json(status, {"type": "error", "error": {"type": error_type, "message": message}}, retry_after)
        else:
            self.send_json(status, {"error": {"message": message, "type": error_type, "code": code}}, retry_after)

    def do_GET(self):
        if self.path.partition("?")[0] != "/v1/models":
            self.error(404, "not_found", "Not found")
            return
        self.send_json(200, {"object": "list", "data": [
            {"id": model, "object": "model", "created": 0, "owned_by": "halo"}
            for model in self.server.models
        ]})

    def do_POST(self):
        route = self.path.partition("?")[0]
        if route not in GENERATION_ROUTES and route != EMBEDDINGS:
            self.error(404, "not_found", "Not found")
            return
        if self.headers.get("Transfer-Encoding") is not None:
            self.error(400, "invalid_request", "A valid Content-Length is required")
            return
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit() or len(lengths[0]) > 10:
            self.error(400, "invalid_request", "A valid Content-Length is required")
            return
        length = int(lengths[0])
        if length > MAX_BODY:
            self.error(413, "request_too_large", "Request body exceeds 8 MiB")
            return
        if not self.server.in_flight.acquire(blocking=False):
            self.error(429, "rate_limit_exceeded", "Too many requests in progress")
            return
        try:
            self.route_request(route, length)
        except (ConnectionError, TimeoutError):
            pass
        finally:
            self.server.in_flight.release()

    def route_request(self, route, length):
        body = self.rfile.read(length)
        try:
            document = json.loads(body.decode(), object_pairs_hook=json_object)
            if len(body) != length or not isinstance(document, dict):
                raise ValueError("expected an object")
        except (ValueError, RecursionError):
            self.error(400, "invalid_request", "Expected a valid JSON object")
            return
        kind = "embedding" if route == EMBEDDINGS else "generation"
        model = document.get("model", self.server.default_generation if kind == "generation" else None)
        if not isinstance(model, str) or not model:
            self.error(400, "invalid_request", "A model ID is required")
            return
        config = self.server.models.get(model)
        if config is None or config["kind"] != kind:
            self.error(404, "model_not_found", "Model is unavailable on this route")
            return
        mixed = self.server.mixed_generation
        if mixed is not None and model == mixed.model:
            try:
                body = mixed.request_body(self.path, document)
            except ValueError as error:
                self.error(400, "invalid_request", str(error))
                return
        elif "model" not in document:
            document["model"] = model
            body = json.dumps(document).encode()
        if kind == "embedding":
            self.proxy(body)
            return
        retry_after = self.server.generation.acquire(model)
        if retry_after:
            self.error(503, "model_activating", "Generation model is temporarily unavailable", retry_after)
            return
        try:
            if mixed is None:
                self.proxy(body)
                return
            try:
                connection, private_headers = mixed.upstream(model)
            except (OSError, RuntimeError, ValueError, http.client.HTTPException):
                self.server.generation.invalidate(model)
                self.error(502, "upstream_unavailable", "Model backend is unavailable")
                return
            self.proxy(body, connection, private_headers)
        finally:
            self.server.generation.release()

    def proxy(self, body, connection=None, private_headers=None):
        if connection is None:
            connection = http.client.HTTPConnection("127.0.0.1", LEMONADE_PORT, timeout=115)
        headers = {"Content-Type": "application/json", "Accept-Encoding": "identity", **(private_headers or {})}
        forwarded = ("Accept", "Anthropic-Version")
        if not private_headers:
            forwarded += ("Anthropic-Beta", "OpenAI-Beta")
        for name in forwarded:
            if value := self.headers.get(name):
                headers[name] = value
        try:
            # Native router query options must stay under Halo control.
            target = self.path.partition("?")[0] if self.server.direct else self.path
            connection.request("POST", target, body, headers)
            result = connection.getresponse()
        except (OSError, http.client.HTTPException):
            connection.close()
            self.error(502, "upstream_unavailable", "Model backend is unavailable")
            return
        try:
            self.send_response_only(result.status)
            for name in RESPONSE_HEADERS:
                value = result.getheader(name)
                if value and "\r" not in value and "\n" not in value:
                    self.send_header(name, value)
            self.send_header("Connection", "close")
            self.close_connection = True
            chunked = result.length is None and result.status not in (204, 304)
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            elif result.length is not None:
                self.send_header("Content-Length", str(result.length))
            self.end_headers()
            while data := result.read1(64 * 1024):
                if chunked:
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                else:
                    self.wfile.write(data)
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
        except (OSError, http.client.HTTPException):
            # Closing an incomplete response preserves stream failure for the client.
            pass
        finally:
            connection.close()


def main(path):
    configuration = json.loads(Path(path).read_bytes())
    with Router(("127.0.0.1", ROUTER_PORT), configuration["models"], configuration["default_generation"],
                direct=configuration.get("backend") == "direct") as server:
        server.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1])
