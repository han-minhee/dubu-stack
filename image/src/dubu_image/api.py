"""HTTP authentication, routing, and response encoding."""

from __future__ import annotations

import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import ssl
from typing import Any

from .errors import GatewayError
from .service import ImageGatewayEngine

MAX_BODY_BYTES = 32 * 1024 * 1024  # allow portrait reference_b64 payloads


def create_http_server(
    host: str,
    port: int,
    engine: ImageGatewayEngine,
    *,
    tls_cert: Path | None = None,
    tls_key: Path | None = None,
) -> ThreadingHTTPServer:
    if not engine.config.bearer_token:
        if not (engine.config.allow_unauthenticated_loopback and host in {"127.0.0.1", "localhost", "::1"}):
            raise ValueError("Gateway requires a bearer token unless allow_unauthenticated_loopback=True on loopback")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover - quiet server logs
            return

        def _send_json(self, status: int, payload: Any) -> None:
            raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, status: int, raw: bytes, content_type: str, etag: str = "") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            if etag:
                self.send_header("ETag", f'"{etag}"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid_content_length"})
                return None
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(400, {"error": "invalid_body_size"})
                return None
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "invalid_json"})
                return None
            if not isinstance(body, dict):
                self._send_json(400, {"error": "invalid_json"})
                return None
            return body

        def _authorized(self) -> bool:
            token = engine.config.bearer_token
            if not token:
                return True
            header = self.headers.get("Authorization") or ""
            if not header.startswith("Bearer "):
                return False
            supplied = header[7:].strip()
            return hmac.compare_digest(supplied, token)

        def _norm_path(self) -> str:
            path = self.path.split("?", 1)[0]
            if path.startswith("/v1/"):
                return path[3:]
            return path

        def do_GET(self) -> None:
            path = self._norm_path()
            if path == "/health":
                health = engine.health()
                self._send_json(200 if health["comfy_reachable"] else 503, health)
                return
            if not self._authorized():
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                return
            if path == "/models":
                self._send_json(200, {"object": "list", "data": engine.models_status()})
                return
            if path == "/loras":
                self._send_json(200, engine.loras_status())
                return
            if path == "/media/jobs":
                self._send_json(200, {"object": "list", "data": engine.list_media_jobs()})
                return
            if path.startswith("/media/jobs/"):
                rest = path[len("/media/jobs/") :]
                try:
                    if rest.endswith("/artifact"):
                        job_id = rest[: -len("/artifact")]
                        if not job_id or "/" in job_id:
                            self._send_json(404, {"error": "not_found"})
                            return
                        raw, mime, sha = engine.get_media_artifact(job_id)
                        self._send_bytes(200, raw, mime, sha)
                        return
                    if "/" in rest or not rest:
                        self._send_json(404, {"error": "not_found"})
                        return
                    self._send_json(200, engine.get_media_job(rest))
                except GatewayError as exc:
                    self._send_json(exc.status, {"error": exc.code, "message": exc.message})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if not self._authorized():
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                return
            path = self._norm_path()
            if path not in {"/images/generations", "/media/jobs"}:
                self._send_json(404, {"error": "not_found"})
                return
            body = self._read_json_body()
            if body is None:
                return
            try:
                if path == "/images/generations":
                    result = engine.generate(body)
                    self._send_json(200, result)
                else:
                    job, created = engine.submit_media_job(body)
                    self._send_json(202 if created else 200, job)
            except GatewayError as exc:
                self._send_json(exc.status, {"error": exc.code, "message": exc.message})
            except Exception as exc:  # pragma: no cover
                self._send_json(502, {"error": "upstream_error", "message": str(exc)})

        def do_DELETE(self) -> None:
            if not self._authorized():
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                return
            path = self._norm_path()
            if path.startswith("/media/jobs/"):
                job_id = path[len("/media/jobs/") :]
                if job_id and "/" not in job_id:
                    try:
                        self._send_json(200, engine.cancel_media_job(job_id))
                    except GatewayError as exc:
                        self._send_json(exc.status, {"error": exc.code, "message": exc.message})
                    return
            self._send_json(404, {"error": "not_found"})

    server = ThreadingHTTPServer((host, port), Handler)
    if tls_cert or tls_key:
        if not (tls_cert and tls_key):
            raise ValueError("Both tls_cert and tls_key are required for TLS")
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(certfile=str(tls_cert), keyfile=str(tls_key))
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
    return server
