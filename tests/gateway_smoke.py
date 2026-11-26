"""Exercise the packaged Nginx perimeter with a deterministic loopback upstream."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
import os
import secrets
import ssl
import subprocess
import sys
import threading
import time

sys.path.insert(0, "/opt/halo")
from entrypoint import RUN, configure_gateway
from router import LEMONADE_PORT, ROUTER_PORT, Router


class Upstream(BaseHTTPRequestHandler):
    def do_GET(self):
        assert "Authorization" not in self.headers
        assert "X-Api-Key" not in self.headers
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"object":"list","data":[]}')

    def do_POST(self):
        assert "Authorization" not in self.headers
        assert "X-Api-Key" not in self.headers
        model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
        self.send_response(200)
        if self.path.partition("?")[0] == "/v1/embeddings":
            assert model == "qwen3-embedding-0.6b"
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"object":"list","data":[{"embedding":[0.6,0.8]}]}')
            return
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(f"data: {model}\n\n".encode())
        self.wfile.flush()
        assert second.wait(timeout=5), "gateway buffered the first SSE frame"
        self.wfile.write(b"data: done\n\n")

    def log_message(self, *_):
        pass


def request(path, method="GET", key=None, model=None):
    headers = {"x-api-key": "upstream-must-not-see-this"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if tls_context:
        conn = http.client.HTTPSConnection("127.0.0.1", 8000, timeout=3, context=tls_context)
    else:
        conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=3)
    body = json.dumps({"model": model} if model is not None else {}).encode() if method == "POST" else None
    conn.request(method, path, body, headers)
    response = conn.getresponse()
    assert response.getheader("Server") is None
    return conn, response


assert os.getuid() == 10001
assert not os.access("/opt/halo", os.W_OK)
key = secrets.token_urlsafe(32)
keyfile = RUN / "test.key"
keyfile.write_text(key)
tls = os.environ.get("HALO_SMOKE_TLS", "0")
embeddings = os.environ.get("HALO_SMOKE_EMBEDDINGS") == "1"
tls_context = ssl.create_default_context(cafile="/run/secrets/tls.crt") if tls == "1" else None
os.environ.update(HALO_TLS=tls, API_KEY_FILE=str(keyfile))
configure_gateway(allow_embeddings=embeddings)
second = threading.Event()
upstream = ThreadingHTTPServer(("127.0.0.1", LEMONADE_PORT), Upstream)
threading.Thread(target=upstream.serve_forever, daemon=True).start()
default = "gemma-4-31b"
alternate = "qwen3.8-27b"
models = {name: {"kind": "generation"} for name in (default, alternate)}
if embeddings:
    models["qwen3-embedding-0.6b"] = {"kind": "embedding"}
router = Router(("127.0.0.1", ROUTER_PORT), models, default, lambda previous, target: target)
threading.Thread(target=router.serve_forever, daemon=True).start()
nginx = subprocess.Popen(["nginx", "-c", "/opt/halo/nginx.conf", "-g", "daemon off;"])
try:
    for _ in range(50):
        try:
            connection, response = request("/v1/models")
            assert response.status == 401
            connection.close()
            break
        except ConnectionRefusedError:
            if nginx.poll() is not None:
                raise RuntimeError("Nginx exited during startup")
            time.sleep(0.1)
    else:
        raise RuntimeError("Nginx never listened")

    blocked = [
        ("/v1/system-stats", "GET"), ("/v1/pull", "GET"), ("/v1/pull", "POST"),
        ("/internal/set", "POST"), ("/api/v1/chat/completions", "POST"),
        ("/v1/embeddings", "GET"), ("/v1/embeddings/extra", "POST"),
        ("/v1/%6dodels", "GET"), ("/v1/models/foo", "GET"), ("/v1/models", "POST"),
    ]
    if not embeddings:
        blocked.extend((path, "POST") for path in ("/v1/embeddings", "/v1/embeddings?x=1"))
    for path, method in blocked:
        for token in (None, key):
            connection, response = request(path, method, token)
            assert response.status == 404, (path, method, response.status)
            assert b"not_found" in response.read()
            connection.close()

    connection, response = request("/v1/models", key=key.swapcase())
    assert response.status == 401
    connection.close()
    connection, response = request("/v1/models", key=key)
    assert response.status == 200
    assert {model["id"] for model in json.loads(response.read())["data"]} == set(models)
    connection.close()

    if embeddings:
        for path in ("/v1/embeddings", "/v1/embeddings?x=1"):
            connection, response = request(path, "POST")
            assert response.status == 401
            connection.close()
            connection, response = request(path, "POST", key, "qwen3-embedding-0.6b")
            assert response.status == 200 and b'"embedding":[0.6,0.8]' in response.read()
            connection.close()

    for route in ("chat/completions", "responses", "completions", "messages"):
        second.clear()
        expected = alternate if route in ("responses", "completions", "messages") else default
        model = alternate if expected == alternate else None
        if route == "responses":
            connection, response = request(f"/v1/{route}", "POST", key, model)
            assert response.status == 503 and response.getheader("Retry-After")
            connection.close()
        for attempt in range(10):
            connection, response = request(f"/v1/{route}", "POST", key, model)
            if response.status != 503:
                break
            connection.close()
            time.sleep(0.01)
        assert response.status == 200
        assert response.readline() == f"data: {expected}\n".encode()
        second.set()
        assert b"data: done" in response.read()
        connection.close()
    protocol = "HTTPS" if tls_context else "HTTP"
    print(f"{protocol} gateway passed auth, headers, route isolation, and unbuffered SSE "
          f"with embeddings {'enabled' if embeddings else 'disabled'}")
finally:
    nginx.terminate()
    nginx.wait(timeout=10)
    router.shutdown()
    upstream.shutdown()
