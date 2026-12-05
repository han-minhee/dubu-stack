"""ComfyUI HTTP client and rendering adapter."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Callable
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

from ..errors import GatewayError


class ComfyClient:
    """Minimal stdlib HTTP client for a local ComfyUI server."""

    def __init__(self, base_url: str, *, poll_interval_s: float = 1.0, timeout_s: float = 900.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.poll_interval_s = poll_interval_s
        self.timeout_s = timeout_s

    def _json_request(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = Request(self.base_url + path, data=data, headers=headers)
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def queue_idle(self) -> bool:
        queue = self._json_request("/queue", timeout=15.0)
        return not (queue.get("queue_running") or queue.get("queue_pending"))

    def upload_image(self, filename: str, raw_bytes: bytes) -> str:
        boundary = uuid4().hex
        suffix = Path(filename).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            suffix = ".png"
        safe_name = f"{uuid4().hex}{suffix}"
        header = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{safe_name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8")
        body = header + raw_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
        req = Request(
            self.base_url + "/upload/image",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urlopen(req, timeout=60.0) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        returned = result.get("name")
        if not returned or result.get("subfolder"):
            raise GatewayError(502, "comfy_upload_failed", "Unexpected ComfyUI upload response")
        return str(returned)

    def interrupt(self) -> None:
        try:
            self._json_request("/interrupt", {}, timeout=5.0)
        except Exception:
            pass

    def cancel_queued(self, prompt_id: str) -> None:
        try:
            self._json_request("/queue", {"delete": [prompt_id]}, timeout=5.0)
        except Exception:
            pass

    @staticmethod
    def _mime_for_filename(filename: str) -> str:
        suffix = Path(filename).suffix.lower()
        return {
            ".png": "image/png",
            ".webp": "image/webp",
            ".mp4": "video/mp4",
            ".gif": "image/gif",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
        }.get(suffix, "application/octet-stream")

    def render_media(
        self,
        prompt_id: str,
        graph: dict[str, Any],
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[bytes, str, str]:
        reply = self._json_request(
            "/prompt",
            {"prompt_id": prompt_id, "prompt": graph},
            timeout=30.0,
        )
        if reply.get("prompt_id") not in (None, prompt_id):
            raise GatewayError(409, "prompt_id_mismatch")
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            if cancel_check is not None and cancel_check():
                self.cancel_queued(prompt_id)
                self.interrupt()
                raise GatewayError(499, "job_cancelled", f"Cancelled {prompt_id}")
            history = self._json_request(f"/history/{prompt_id}", timeout=30.0)
            entry = history.get(prompt_id)
            if entry:
                status = (entry.get("status") or {}).get("status_str")
                if status != "success":
                    raise GatewayError(502, "comfy_render_failed", f"ComfyUI status={status}")
                outputs = entry.get("outputs") or {}
                media_info = None
                for node_out in outputs.values():
                    for key in ("images", "videos", "gifs"):
                        items = node_out.get(key) or []
                        if items:
                            media_info = items[0]
                            break
                    if media_info:
                        break
                if not media_info:
                    raise GatewayError(502, "comfy_missing_output", "No output media in history")
                filename = str(media_info["filename"])
                query = urlencode(
                    {
                        "filename": filename,
                        "subfolder": media_info.get("subfolder", ""),
                        "type": media_info.get("type", "output"),
                    }
                )
                with urlopen(self.base_url + "/view?" + query, timeout=60.0) as resp:
                    return resp.read(), filename, self._mime_for_filename(filename)
            time.sleep(self.poll_interval_s)
        raise GatewayError(504, "comfy_render_timeout", f"Timed out waiting for {prompt_id}")

    def render_graph(self, prompt_id: str, graph: dict[str, Any]) -> bytes:
        raw, _, _ = self.render_media(prompt_id, graph)
        return raw
