from __future__ import annotations

import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import struct
import tempfile
from threading import Thread
import time
import unittest
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

from unsown_image.admission import AdmissionGovernor, AdmissionPolicy
from unsown_image.gateway import GatewayConfig, ImageGatewayEngine, create_http_server
from unsown_image.models import load_lock
from unsown_image.workflows import krea2_workflow_sha256


def _fake_png(width: int, height: int, tag: bytes = b"test") -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + tag


class _MockComfy:
    def __init__(self) -> None:
        self.submitted: list[dict] = []
        self.uploaded: list[str] = []
        self.outputs: dict[str, bytes] = {}
        self.busy = False

        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args) -> None:
                return

            def _send(self, code: int, body: bytes, content_type: str = "application/json") -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path == "/queue":
                    payload = {"queue_running": ["busy"] if parent.busy else [], "queue_pending": []}
                    self._send(200, json.dumps(payload).encode())
                    return
                if parsed.path.startswith("/history/"):
                    pid = parsed.path.split("/", 2)[2]
                    if pid in parent.outputs:
                        hist = {
                            pid: {
                                "status": {"status_str": "success"},
                                "outputs": {"8": {"images": [{"filename": f"{pid}.png", "subfolder": "", "type": "output"}]}},
                            }
                        }
                    else:
                        hist = {}
                    self._send(200, json.dumps(hist).encode())
                    return
                if parsed.path == "/view":
                    fname = parse_qs(parsed.query)["filename"][0]
                    pid = fname[:-4]
                    self._send(200, parent.outputs[pid], "image/png")
                    return
                self._send(404, b"{}")

            def do_POST(self) -> None:
                length = int(self.headers["Content-Length"])
                raw = self.rfile.read(length)
                if self.path == "/upload/image":
                    text = raw.decode("latin-1")
                    marker = 'filename="'
                    start = text.index(marker) + len(marker)
                    end = text.index('"', start)
                    fname = text[start:end]
                    parent.uploaded.append(fname)
                    self._send(200, json.dumps({"name": fname, "subfolder": ""}).encode())
                    return
                if self.path == "/prompt":
                    req = json.loads(raw.decode())
                    pid = req["prompt_id"]
                    graph = req["prompt"]
                    parent.submitted.append(graph)
                    if "latent" in graph and "width" in graph["latent"]["inputs"]:
                        w = graph["latent"]["inputs"]["width"]
                        h = graph["latent"]["inputs"]["height"]
                    elif "4" in graph:
                        w = graph["4"]["inputs"]["width"]
                        h = graph["4"]["inputs"]["height"]
                    else:
                        w, h = 1280, 704
                    parent.outputs[pid] = _fake_png(w, h, pid.encode())
                    self._send(200, json.dumps({"prompt_id": pid}).encode())
                    return
                self._send(404, b"{}")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_MockComfy":
        self.thread.start()
        return self

    def __exit__(self, *args) -> None:
        self.server.shutdown()
        self.server.server_close()

    @property
    def url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}"


def _req(
    url: str,
    payload: dict | None = None,
    token: str | None = None,
    *,
    method: str | None = None,
) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except HTTPError as err:
        try:
            return err.code, json.loads(err.read().decode())
        finally:
            err.close()


def _req_bytes(url: str, token: str | None = None) -> tuple[int, bytes, str]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = Request(url, headers=headers)
    with urlopen(req, timeout=10) as resp:
        return resp.status, resp.read(), resp.headers.get("Content-Type", "")


class GatewayTest(unittest.TestCase):
    def _populate_dummy_models_and_lock(self, root: Path, lock_path: Path) -> None:
        lock = load_lock()
        for entry in lock["models"].values():
            for f in entry["files"]:
                p = root / f["target"]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"dummy-weight")
                f["size"] = len(b"dummy-weight")
            for lora in (entry.get("loras") or {}).values():
                p = root / lora["target"]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"dummy-lora")
                lora["size"] = len(b"dummy-lora")
        lock_path.write_text(json.dumps(lock), encoding="utf-8")

    def test_auth_loras_and_generations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _MockComfy() as comfy:
            tmp_path = Path(tmp)
            model_root = tmp_path / "models"
            lock_path = tmp_path / "lock.json"
            self._populate_dummy_models_and_lock(model_root, lock_path)
            state_dir = tmp_path / "state"
            token = "test-secret-token"
            engine = ImageGatewayEngine(
                GatewayConfig(
                    comfy_url=comfy.url,
                    state_dir=state_dir,
                    model_root=model_root,
                    lock_path=lock_path,
                    bearer_token=token,
                    poll_interval_s=0.01,
                )
            )
            server = create_http_server("127.0.0.1", 0, engine)
            t = Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                status, _ = _req(base + "/v1/loras")
                self.assertEqual(status, 401)

                status, health = _req(base + "/v1/health")
                self.assertEqual(status, 200)
                self.assertTrue(health["comfy_idle"])

                status, loras = _req(base + "/v1/loras", token=token)
                self.assertEqual(status, 200)
                self.assertEqual(loras["minimalist"]["status"], "verified")
                self.assertEqual(loras["minimalist"]["source"]["repo"], "ilkerzgi/krea-2-airy-gouache-minimalist-lora")

                # Glancey Krea 2 LoRA request
                glancey_body = {
                    "prompt": "Purple retro anime style. A lantern on a rainy street.",
                    "n": 1,
                    "size": "1536x1024",
                    "seed": 12345,
                    "steps": 8,
                    "cfg": 1.0,
                    "loras": [{"name": "retro-anime", "strength": 1.0}],
                    "response_format": "b64_json",
                    "wait": True,
                }
                status, res = _req(base + "/v1/images/generations", glancey_body, token=token)
                self.assertEqual(status, 200)
                self.assertEqual(res["data"][0]["seed"], 12345)
                raw = base64.b64decode(res["data"][0]["b64_json"])
                self.assertEqual(struct.unpack(">II", raw[16:24]), (1536, 1024))
                self.assertEqual(comfy.submitted[-1]["lora"]["inputs"]["lora_name"], "krea2_retroanime.safetensors")

                # Flowy Krea 2 cover request with idempotent request_id
                rid = hashlib.sha256(b"flowy-cover-1").hexdigest()
                flowy_krea = {
                    "model": "krea-2-turbo-bf16",
                    "prompt": "Woodcut cover",
                    "style": {"id": "flowy-cover"},
                    "n": 1,
                    "size": "1472x1104",
                    "response_format": "b64_json",
                    "workflow_sha256": krea2_workflow_sha256(),
                    "request_id": rid,
                }
                status, res1 = _req(base + "/v1/images/generations", flowy_krea, token=token)
                self.assertEqual(status, 200)
                submitted_before = len(comfy.submitted)
                status, res2 = _req(base + "/v1/images/generations", flowy_krea, token=token)
                self.assertEqual(status, 200)
                self.assertEqual(res1["data"][0]["sha256"], res2["data"][0]["sha256"])
                self.assertEqual(len(comfy.submitted), submitted_before)

                # Conflicting request_id -> 409
                conflict = dict(flowy_krea, prompt="Different prompt")
                status, err = _req(base + "/v1/images/generations", conflict, token=token)
                self.assertEqual(status, 409)
                self.assertEqual(err["error"], "image_request_id_conflict")

                # Flowy MiniMax H3 portrait with reference upload
                h3_portrait = {
                    "model": "minimax-h3-image",
                    "kind": "portrait",
                    "prompt": "Woodcut portrait of <Picture 1>",
                    "size": "1152x1536",
                    "seed": 42,
                    "n": 1,
                    "reference_b64": base64.b64encode(b"fake-jpeg").decode(),
                    "reference_filename": "author.jpg",
                    "response_format": "b64_json",
                }
                status, res_h3 = _req(base + "/v1/images/generations", h3_portrait, token=token)
                self.assertEqual(status, 200)
                raw_h3 = base64.b64decode(res_h3["data"][0]["b64_json"])
                self.assertEqual(struct.unpack(">II", raw_h3[16:24]), (1152, 1536))
                self.assertEqual(len(comfy.uploaded), 1)
                self.assertEqual(comfy.submitted[-1]["9"]["inputs"]["image"], comfy.uploaded[0])
            finally:
                server.shutdown()
                server.server_close()
                engine.shutdown()

    def test_disabled_models_and_async_media_jobs_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _MockComfy() as comfy:
            tmp_path = Path(tmp)
            model_root = tmp_path / "models"
            lock_path = tmp_path / "lock.json"
            self._populate_dummy_models_and_lock(model_root, lock_path)
            state_dir = tmp_path / "state"
            token = "test-secret-token"

            def fake_transcoder(
                input_path: Path,
                _scratch: Path,
                artifact_path: Path,
                **_kwargs: object,
            ) -> dict:
                artifact_path.parent.mkdir(parents=True, exist_ok=True)
                mp4 = b"\x00\x00\x00\x18ftypmp42" + input_path.read_bytes()
                artifact_path.write_bytes(mp4)
                return {
                    "codec": "hevc_vaapi",
                    "sha256": hashlib.sha256(mp4).hexdigest(),
                    "bytes": len(mp4),
                    "path": str(artifact_path),
                }

            governor = AdmissionGovernor(
                AdmissionPolicy(),
                meminfo_path=tmp_path / "missing-meminfo",
                drm_root=tmp_path / "missing-drm",
            )
            engine = ImageGatewayEngine(
                GatewayConfig(
                    comfy_url=comfy.url,
                    state_dir=state_dir,
                    model_root=model_root,
                    lock_path=lock_path,
                    bearer_token=token,
                    poll_interval_s=0.01,
                    disabled_models=("minimax-h3-image",),
                ),
                governor=governor,
                transcoder=fake_transcoder,
            )
            server = create_http_server("127.0.0.1", 0, engine)
            t = Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                status, err = _req(
                    base + "/v1/images/generations",
                    {"model": "minimax-h3-image", "prompt": "Disabled cover"},
                    token=token,
                )
                self.assertEqual(status, 403)
                self.assertEqual(err["error"], "model_disabled_by_policy")

                video_req = {
                    "model": "wan2.2-ti2v-5b",
                    "prompt": "Lantern swaying in breeze",
                    "size": "1280x704",
                    "frames": 121,
                    "fps": 24,
                    "steps": 24,
                    "idempotency_key": "video-job-1",
                }
                status, created = _req(base + "/v1/media/jobs", video_req, token=token)
                self.assertEqual(status, 202)
                job_id = created["job_id"]

                status, replay = _req(base + "/v1/media/jobs", video_req, token=token)
                self.assertEqual(status, 200)
                self.assertEqual(replay["job_id"], job_id)

                deadline = time.monotonic() + 5.0
                job = created
                while time.monotonic() < deadline and job["status"] not in {"SUCCEEDED", "FAILED"}:
                    _, job = _req(base + f"/v1/media/jobs/{job_id}", token=token)
                    time.sleep(0.02)
                self.assertEqual(job["status"], "SUCCEEDED")
                self.assertEqual(job["artifact_mime"], "video/mp4")

                art_status, art_bytes, art_mime = _req_bytes(
                    base + f"/v1/media/jobs/{job_id}/artifact", token=token
                )
                self.assertEqual(art_status, 200)
                self.assertEqual(art_mime, "video/mp4")
                self.assertIn(b"ftypmp42", art_bytes)

                status, listing = _req(base + "/v1/media/jobs", token=token)
                self.assertEqual(status, 200)
                self.assertEqual(len(listing["data"]), 1)

                status, del_res = _req(
                    base + f"/v1/media/jobs/{job_id}",
                    token=token,
                    method="DELETE",
                )
                self.assertEqual(status, 200)
                self.assertEqual(del_res["status"], "SUCCEEDED")
            finally:
                server.shutdown()
                server.server_close()
                engine.shutdown()


if __name__ == "__main__":
    unittest.main()
