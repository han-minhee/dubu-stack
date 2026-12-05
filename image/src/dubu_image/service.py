"""Model catalog, request validation, and media execution orchestration."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from threading import Lock
import time
from typing import Any, Callable
from uuid import NAMESPACE_URL, uuid4, uuid5

from .admission import AdmissionGovernor, AdmissionPolicy
from .backends.comfyui import ComfyClient
from .backends.diffusers import PhasedDiffusersRunner
from .errors import GatewayError
from .job_runner import MediaJobRunner
from .jobs import JobConflictError, MediaJobStore, SUCCEEDED
from .models import DEFAULT_LOCK_PATH, load_lock
from .video import transcode_to_mp4_atomic
from .workflows import (
    DEFAULT_WORKFLOWS_DIR,
    WAN22_ALLOWED_SIZES,
    build_krea2_workflow,
    build_minimax_h3_workflow,
    build_wan22_ti2v_workflow,
    krea2_workflow_sha256,
    load_workflow_spec,
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

KREA_ALLOWED_SIZES = {
    "1536x1024": (1536, 1024),
    "1472x1104": (1472, 1104),
    "1024x1024": (1024, 1024),
    "768x512": (768, 512),
    "736x552": (736, 552),
}

H3_ALLOWED_SIZES = {
    "cover": {
        "1536x1152": (1536, 1152),
        "768x576": (768, 576),
    },
    "portrait": {
        "1152x1536": (1152, 1536),
        "576x768": (576, 768),
    },
}


def canonical_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    part.write_bytes(data)
    os.replace(part, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(
        path,
        (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )


@dataclass
class GatewayConfig:
    comfy_url: str
    state_dir: Path
    model_root: Path | None = None
    lock_path: Path = DEFAULT_LOCK_PATH
    workflows_dir: Path = DEFAULT_WORKFLOWS_DIR
    bearer_token: str | None = None
    allow_unauthenticated_loopback: bool = False
    poll_interval_s: float = 1.0
    render_timeout_s: float = 900.0
    disabled_models: tuple[str, ...] = ()
    admission_policy: AdmissionPolicy | None = None
    render_device: str = "/dev/dri/renderD128"
    backend: str = "comfyui"
    enable_torch_compile: bool = False
    inductor_cache_dir: Path | None = None
    start_job_worker: bool = True


class ImageGatewayEngine:
    """Core request validation, admission control, LoRA verification, and media dispatch."""

    def __init__(
        self,
        config: GatewayConfig,
        comfy: ComfyClient | None = None,
        governor: AdmissionGovernor | None = None,
        transcoder: Callable[..., dict[str, Any]] | None = None,
        diffusers_runner: PhasedDiffusersRunner | None = None,
    ) -> None:
        if config.backend not in {"comfyui", "diffusers"}:
            raise ValueError(f"Unsupported media backend: {config.backend!r}")
        self.config = config
        self.config.state_dir.mkdir(parents=True, exist_ok=True)
        self.lock_data = load_lock(config.lock_path)
        self.krea_workflow_sha = krea2_workflow_sha256(config.workflows_dir)
        self.krea_styles = load_workflow_spec("krea2.json", config.workflows_dir)["styles"]
        self.comfy = comfy or ComfyClient(
            config.comfy_url,
            poll_interval_s=config.poll_interval_s,
            timeout_s=config.render_timeout_s,
        )
        self._disabled_models = {m.strip() for m in config.disabled_models if m.strip()}
        self.governor = governor or AdmissionGovernor(config.admission_policy)
        self._transcoder = transcoder or transcode_to_mp4_atomic
        self._diffusers_runner = diffusers_runner or (
            PhasedDiffusersRunner(
                self.governor,
                model_root=config.model_root,
                enable_compile=config.enable_torch_compile,
                inductor_cache_dir=config.inductor_cache_dir,
            )
            if config.backend == "diffusers"
            else None
        )
        self._render_lock = Lock()
        self.job_store = MediaJobStore(config.state_dir)
        self.job_store.recover_incomplete_jobs()
        self._runner = MediaJobRunner(
            job_store=self.job_store,
            governor=self.governor,
            comfy=self.comfy,
            diffusers_runner=self._diffusers_runner,
            backend=config.backend,
            render_device=config.render_device,
            render_lock=self._render_lock,
            build_graph=self._build_media_job_graph,
            transcoder=self._transcoder,
        )
        if config.start_job_worker:
            self._runner.start()

    def shutdown(self) -> None:
        self._runner.shutdown()
        self.job_store.close()

    def _ensure_model_enabled(self, model: str) -> None:
        if model in self._disabled_models:
            raise GatewayError(
                403,
                "model_disabled_by_policy",
                f"Model {model!r} is disabled by deployment policy",
            )

    def _artifact_present(self, target: str, expected_size: int) -> bool:
        if self.config.model_root is None:
            return True
        path = self.config.model_root / target
        return path.is_file() and path.stat().st_size == expected_size

    def loras_status(self) -> dict[str, Any]:
        krea = self.lock_data["models"]["krea-2-turbo-bf16"]
        out: dict[str, Any] = {}
        for name, spec in krea["loras"].items():
            ok = self._artifact_present(spec["target"], int(spec["size"]))
            out[name] = {
                "status": "verified" if ok else "missing",
                "file": Path(spec["target"]).name,
                "trigger": spec["trigger"],
                "scale": spec["scale"],
                "style_id": spec["style_id"],
                "source": {
                    "repo": spec["repo"],
                    "revision": spec["revision"],
                },
            }
        return out

    def models_status(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for model_id, entry in self.lock_data["models"].items():
            ready = all(
                self._artifact_present(item["target"], int(item["size"]))
                for item in entry["files"]
            )
            result.append(
                {
                    "id": model_id,
                    "object": "model",
                    "name": entry["name"],
                    "ready": ready and model_id not in self._disabled_models,
                    "disabled": model_id in self._disabled_models,
                    "revision": entry["revision"],
                }
            )
        return result

    def health(self) -> dict[str, Any]:
        try:
            idle = self.comfy.queue_idle()
            comfy_ok = True
        except Exception:
            idle = False
            comfy_ok = False
        return {
            "status": "ok" if comfy_ok else "degraded",
            "comfy_reachable": comfy_ok,
            "comfy_idle": idle,
            "models": {m["id"]: m["ready"] for m in self.models_status()},
            "admission": self.governor.sample(),
        }

    def _resolve_krea_lora(self, body: dict[str, Any]) -> tuple[str | None, float]:
        loras = body.get("loras")
        if loras is not None:
            if not isinstance(loras, list) or len(loras) > 1:
                raise GatewayError(400, "invalid_loras", "At most one LoRA per request is supported")
            if len(loras) == 1:
                item = loras[0]
                if not isinstance(item, dict) or not item.get("name"):
                    raise GatewayError(400, "invalid_loras")
                name = str(item["name"])
                krea_loras = self.lock_data["models"]["krea-2-turbo-bf16"]["loras"]
                if name not in krea_loras:
                    raise GatewayError(400, "unknown_lora", f"Unknown LoRA {name!r}")
                spec = krea_loras[name]
                if not self._artifact_present(spec["target"], int(spec["size"])):
                    raise GatewayError(503, "lora_not_staged", f"LoRA {name!r} is not staged")
                strength = float(item.get("strength", spec["scale"]))
                return Path(spec["target"]).name, strength

        style = body.get("style")
        if style is not None:
            style_entry = self.krea_styles.get(canonical_digest(style))
            if style_entry is None:
                raise GatewayError(400, "image_style_not_admitted")
            if style_entry.get("lora"):
                return str(style_entry["lora"]), float(style_entry.get("scale", 1.0))
        return None, 1.0

    def _prepare_request(self, body: dict[str, Any]) -> tuple[str, dict[str, Any], int, dict[str, Any]]:
        if not isinstance(body, dict):
            raise GatewayError(400, "invalid_json")
        if body.get("n", 1) != 1:
            raise GatewayError(400, "invalid_n", "Only n=1 is supported")
        fmt = body.get("response_format", "b64_json")
        if fmt != "b64_json":
            raise GatewayError(400, "invalid_response_format", "Only response_format='b64_json' is supported")
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8000:
            raise GatewayError(400, "invalid_prompt")

        request_id = body.get("request_id")
        if request_id is not None and (not isinstance(request_id, str) or not HEX64_RE.fullmatch(request_id)):
            raise GatewayError(400, "invalid_request_id", "request_id must be 64 lowercase hex chars")

        model = body.get("model") or "krea-2-turbo-bf16"
        self._ensure_model_enabled(str(model))
        payload_hash = canonical_digest(body)

        if model == "krea-2-turbo-bf16":
            if body.get("workflow_sha256") and body["workflow_sha256"] != self.krea_workflow_sha:
                raise GatewayError(400, "workflow_sha256_mismatch")
            size_str = str(body.get("size") or "1536x1024")
            dims = KREA_ALLOWED_SIZES.get(size_str)
            if not dims:
                raise GatewayError(400, "invalid_size", f"Unsupported Krea size: {size_str}")
            seed = body.get("seed")
            if seed is None:
                seed = int(payload_hash[:15], 16)
            elif isinstance(seed, bool) or not isinstance(seed, int):
                raise GatewayError(400, "invalid_seed")
            steps = int(body.get("steps", 8))
            cfg = float(body.get("cfg", 1.0))
            lora_file, lora_strength = self._resolve_krea_lora(body)
            prompt_id = str(
                uuid5(NAMESPACE_URL, f"dubu-image:krea2:{request_id or payload_hash}")
            )
            graph = build_krea2_workflow(
                prompt,
                width=dims[0],
                height=dims[1],
                seed=seed,
                steps=steps,
                cfg=cfg,
                lora_file=lora_file,
                lora_strength=lora_strength,
                filename_prefix=f"dubu/krea2/{prompt_id}",
                workflows_dir=self.config.workflows_dir,
            )
            meta = {"model": model, "size": size_str, "seed": seed, "prompt_id": prompt_id}
            return prompt_id, graph, seed, meta

        if model == "minimax-h3-image":
            kind = str(body.get("kind") or "cover")
            if kind not in H3_ALLOWED_SIZES:
                raise GatewayError(400, "invalid_kind", "kind must be 'cover' or 'portrait'")
            default_size = "1536x1152" if kind == "cover" else "1152x1536"
            size_str = str(body.get("size") or default_size)
            dims = H3_ALLOWED_SIZES[kind].get(size_str)
            if not dims:
                raise GatewayError(400, "invalid_size", f"Unsupported MiniMax H3 {kind} size: {size_str}")
            seed = body.get("seed", 42)
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise GatewayError(400, "invalid_seed")
            prompt_id = str(
                uuid5(NAMESPACE_URL, f"dubu-image:h3:{request_id or payload_hash}")
            )
            ref_uploaded: str | None = None
            if kind == "portrait":
                ref_b64 = body.get("reference_b64")
                if not isinstance(ref_b64, str) or not ref_b64:
                    raise GatewayError(400, "missing_reference", "Portraits require reference_b64")
                try:
                    ref_bytes = base64.b64decode(ref_b64, validate=True)
                except Exception as exc:
                    raise GatewayError(400, "invalid_reference_b64") from exc
                ref_name = str(body.get("reference_filename") or "reference.png")
                ref_uploaded = self.comfy.upload_image(ref_name, ref_bytes)
            elif body.get("reference_b64") is not None:
                raise GatewayError(400, "unexpected_reference", "Covers do not accept reference_b64")

            try:
                graph = build_minimax_h3_workflow(
                    prompt,
                    kind=kind,
                    seed=seed,
                    width=dims[0],
                    height=dims[1],
                    reference_image=ref_uploaded,
                    filename_prefix=f"flowy/{kind}/{prompt_id}",
                    workflows_dir=self.config.workflows_dir,
                )
            except ValueError as exc:
                raise GatewayError(400, "invalid_h3_request", str(exc)) from exc
            meta = {"model": model, "kind": kind, "size": size_str, "seed": seed, "prompt_id": prompt_id}
            return prompt_id, graph, seed, meta

        raise GatewayError(400, "unknown_model", f"Unsupported image model: {model!r}")

    def generate(self, body: dict[str, Any]) -> dict[str, Any]:
        request_id = body.get("request_id") if isinstance(body, dict) else None
        payload_hash = canonical_digest(body) if isinstance(body, dict) else ""
        if isinstance(request_id, str) and HEX64_RE.fullmatch(request_id):
            record_path = self.config.state_dir / f"{request_id}.json"
            image_path = self.config.state_dir / f"{request_id}.png"
            if record_path.is_file():
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if record.get("payload_sha256") != payload_hash:
                    raise GatewayError(409, "image_request_id_conflict")
                if record.get("state") == "completed" and image_path.is_file():
                    raw = image_path.read_bytes()
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest != record.get("output_sha256"):
                        raise GatewayError(409, "image_output_changed")
                    return {
                        "data": [
                            {
                                "b64_json": base64.b64encode(raw).decode("ascii"),
                                "seed": record["seed"],
                                "sha256": digest,
                                "prompt_id": record["prompt_id"],
                                "request_id": request_id,
                            }
                        ]
                    }

        with self._render_lock:
            model_for_admission = str(body.get("model") or "krea-2-turbo-bf16")
            self._ensure_model_enabled(model_for_admission)
            admitted, reason, _ = self.governor.check_admission(model_for_admission)
            if not admitted:
                raise GatewayError(503, reason, f"Unified-memory/thermal admission denied: {reason}")
            if not self.comfy.queue_idle():
                raise GatewayError(503, "image_worker_busy")
            prompt_id, graph, seed, meta = self._prepare_request(body)
            if isinstance(request_id, str) and HEX64_RE.fullmatch(request_id):
                atomic_write_json(
                    self.config.state_dir / f"{request_id}.json",
                    {
                        "payload_sha256": payload_hash,
                        "prompt_id": prompt_id,
                        "seed": seed,
                        "state": "submitted",
                        **meta,
                    },
                )
            raw_png = self.comfy.render_graph(prompt_id, graph)
            out_sha = hashlib.sha256(raw_png).hexdigest()
            if isinstance(request_id, str) and HEX64_RE.fullmatch(request_id):
                atomic_write_bytes(self.config.state_dir / f"{request_id}.png", raw_png)
                atomic_write_json(
                    self.config.state_dir / f"{request_id}.json",
                    {
                        "payload_sha256": payload_hash,
                        "prompt_id": prompt_id,
                        "seed": seed,
                        "output_sha256": out_sha,
                        "state": "completed",
                        **meta,
                    },
                )
        item: dict[str, Any] = {
            "b64_json": base64.b64encode(raw_png).decode("ascii"),
            "seed": seed,
            "sha256": out_sha,
            "prompt_id": prompt_id,
        }
        if isinstance(request_id, str) and HEX64_RE.fullmatch(request_id):
            item["request_id"] = request_id
        return {"data": [item]}

    @staticmethod
    def _public_job(job: dict[str, Any]) -> dict[str, Any]:
        return {
            "job_id": job["job_id"],
            "idempotency_key": job["idempotency_key"],
            "media_type": job["media_type"],
            "model": job["model"],
            "priority": job["priority"],
            "status": job["status"],
            "step_current": job["step_current"],
            "step_total": job["step_total"],
            "cancel_requested": job["cancel_requested"],
            "retries": job["retries"],
            "error_code": job["error_code"],
            "error_message": job["error_message"],
            "artifact_sha256": job["artifact_sha256"],
            "artifact_mime": job["artifact_mime"],
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
        }

    def _validate_media_job_payload(self, body: dict[str, Any]) -> tuple[str, str, str, int]:
        if not isinstance(body, dict):
            raise GatewayError(400, "invalid_json")
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8000:
            raise GatewayError(400, "invalid_prompt")

        model = str(body.get("model") or "krea-2-turbo-bf16")
        self._ensure_model_enabled(model)

        if model == "wan2.2-ti2v-5b":
            size_str = str(body.get("size") or "1280x704")
            dims = WAN22_ALLOWED_SIZES.get(size_str)
            if not dims:
                raise GatewayError(400, "invalid_size", f"Unsupported Wan 2.2 size: {size_str}")
            frames = int(body.get("frames", 121))
            fps = int(body.get("fps", 24))
            steps = int(body.get("steps", 24))
            cfg = float(body.get("cfg", 5.0))
            seed = body.get("seed", 42)
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise GatewayError(400, "invalid_seed")
            ref_b64 = body.get("reference_b64")
            if ref_b64 is not None:
                if not isinstance(ref_b64, str) or not ref_b64:
                    raise GatewayError(400, "invalid_reference_b64")
                try:
                    base64.b64decode(ref_b64, validate=True)
                except Exception as exc:
                    raise GatewayError(400, "invalid_reference_b64") from exc
            try:
                build_wan22_ti2v_workflow(
                    prompt,
                    width=dims[0],
                    height=dims[1],
                    frames=frames,
                    fps=fps,
                    steps=steps,
                    cfg=cfg,
                    seed=seed,
                    reference_image="placeholder.png" if ref_b64 else None,
                    workflows_dir=self.config.workflows_dir,
                )
            except ValueError as exc:
                raise GatewayError(400, "invalid_video_request", str(exc)) from exc
            priority = str(body.get("priority") or "P3_video")
            return "video", model, priority, steps

        if model == "krea-2-turbo-bf16":
            size_str = str(body.get("size") or "1536x1024")
            if size_str not in KREA_ALLOWED_SIZES:
                raise GatewayError(400, "invalid_size", f"Unsupported Krea size: {size_str}")
            steps = int(body.get("steps", 8))
            self._resolve_krea_lora(body)
            priority = str(body.get("priority") or "P2_image")
            return "image", model, priority, steps

        if model == "minimax-h3-image":
            kind = str(body.get("kind") or "cover")
            if kind not in H3_ALLOWED_SIZES:
                raise GatewayError(400, "invalid_kind", "kind must be 'cover' or 'portrait'")
            default_size = "1536x1152" if kind == "cover" else "1152x1536"
            size_str = str(body.get("size") or default_size)
            if size_str not in H3_ALLOWED_SIZES[kind]:
                raise GatewayError(400, "invalid_size", f"Unsupported MiniMax H3 {kind} size: {size_str}")
            if kind == "portrait":
                ref_b64 = body.get("reference_b64")
                if not isinstance(ref_b64, str) or not ref_b64:
                    raise GatewayError(400, "missing_reference", "Portraits require reference_b64")
                try:
                    base64.b64decode(ref_b64, validate=True)
                except Exception as exc:
                    raise GatewayError(400, "invalid_reference_b64") from exc
            priority = str(body.get("priority") or "P2_image")
            return "image", model, priority, 6

        raise GatewayError(400, "unknown_model", f"Unsupported media model: {model!r}")

    def submit_media_job(self, body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        media_type, model, priority, step_total = self._validate_media_job_payload(body)
        idem = body.get("idempotency_key") or body.get("request_id") or uuid4().hex
        if not isinstance(idem, str) or not idem.strip():
            raise GatewayError(400, "invalid_idempotency_key")
        payload_hash = canonical_digest(body)
        try:
            job, created = self.job_store.submit_job(
                idempotency_key=idem.strip(),
                payload_sha256=payload_hash,
                media_type=media_type,
                model=model,
                priority=priority,
                payload=body,
                step_total=step_total,
            )
        except JobConflictError as exc:
            raise GatewayError(409, "media_job_conflict", str(exc)) from exc
        except ValueError as exc:
            raise GatewayError(400, "invalid_media_job", str(exc)) from exc
        self._runner.wake()
        return self._public_job(job), created

    def get_media_job(self, job_id: str) -> dict[str, Any]:
        job = self.job_store.get_job(job_id)
        if job is None:
            raise GatewayError(404, "job_not_found")
        return self._public_job(job)

    def list_media_jobs(self) -> list[dict[str, Any]]:
        return [self._public_job(j) for j in self.job_store.list_jobs()]

    def cancel_media_job(self, job_id: str) -> dict[str, Any]:
        job = self.job_store.request_cancel(job_id)
        if job is None:
            raise GatewayError(404, "job_not_found")
        self._runner.wake()
        return self._public_job(job)

    def get_media_artifact(self, job_id: str) -> tuple[bytes, str, str]:
        job = self.job_store.get_job(job_id)
        if job is None:
            raise GatewayError(404, "job_not_found")
        if job["status"] != SUCCEEDED or not job.get("artifact_path"):
            raise GatewayError(409, "artifact_not_ready", f"Job status is {job['status']}")
        artifact_path = Path(job["artifact_path"])
        if not artifact_path.is_file():
            raise GatewayError(404, "artifact_missing")
        return (
            artifact_path.read_bytes(),
            str(job.get("artifact_mime") or "application/octet-stream"),
            str(job.get("artifact_sha256") or ""),
        )

    def _build_media_job_graph(self, job_id: str, payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        model = str(payload.get("model") or "krea-2-turbo-bf16")
        if model == "wan2.2-ti2v-5b":
            size_str = str(payload.get("size") or "1280x704")
            dims = WAN22_ALLOWED_SIZES[size_str]
            ref_uploaded: str | None = None
            if payload.get("reference_b64"):
                ref_bytes = base64.b64decode(payload["reference_b64"], validate=True)
                ref_name = str(payload.get("reference_filename") or "reference.png")
                ref_uploaded = self.comfy.upload_image(ref_name, ref_bytes)
            prompt_id = str(uuid5(NAMESPACE_URL, f"dubu-video:wan22:{job_id}"))
            graph = build_wan22_ti2v_workflow(
                payload["prompt"],
                width=dims[0],
                height=dims[1],
                frames=int(payload.get("frames", 121)),
                fps=int(payload.get("fps", 24)),
                steps=int(payload.get("steps", 24)),
                cfg=float(payload.get("cfg", 5.0)),
                seed=int(payload.get("seed", 42)),
                reference_image=ref_uploaded,
                filename_prefix=f"dubu/wan22/{job_id}",
                workflows_dir=self.config.workflows_dir,
            )
            return prompt_id, graph

        prompt_id, graph, _, _ = self._prepare_request(payload)
        return prompt_id, graph
