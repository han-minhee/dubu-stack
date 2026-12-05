"""Manage the media job worker and publish completed artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event, Lock, Thread
import time
from typing import Any, Callable

from .admission import AdmissionGovernor
from .backends.comfyui import ComfyClient
from .backends.diffusers import PhasedDiffusersRunner
from .errors import GatewayError, JobCancelledError
from .jobs import (
    CANCELLED, DENOISING, ENCODING, FAILED, MediaJobStore, SCHEDULED,
    SUCCEEDED, TRANSCODING, VAE_DECODE,
)


class MediaJobRunner:
    def __init__(
        self,
        *,
        job_store: MediaJobStore,
        governor: AdmissionGovernor,
        comfy: ComfyClient,
        diffusers_runner: PhasedDiffusersRunner | None,
        backend: str,
        render_device: str,
        render_lock: Lock,
        build_graph: Callable[[str, dict[str, Any]], tuple[str, dict[str, Any]]],
        transcoder: Callable[..., dict[str, Any]],
    ) -> None:
        self.job_store = job_store
        self.governor = governor
        self.comfy = comfy
        self._diffusers_runner = diffusers_runner
        self.backend = backend
        self.render_device = render_device
        self._render_lock = render_lock
        self._build_graph = build_graph
        self._transcoder = transcoder
        self._stop_event = Event()
        self._worker_wake = Event()
        self._worker_thread: Thread | None = None

    def start(self) -> None:
        self._worker_thread = Thread(target=self._job_worker_loop, daemon=True)
        self._worker_thread.start()

    def wake(self) -> None:
        self._worker_wake.set()

    def shutdown(self) -> None:
        self._stop_event.set()
        self.wake()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5.0)

    def _job_worker_loop(self) -> None:
        while not self._stop_event.is_set():
            job = self.job_store.claim_next_queued()
            if job is None:
                self._worker_wake.wait(timeout=0.2)
                self._worker_wake.clear()
                continue
            self._execute_media_job(job)

    def _execute_media_job(self, job: dict[str, Any]) -> None:
        job_id = job["job_id"]
        model = job["model"]
        priority = job["priority"]
        payload = json.loads(job["payload_json"])
        retries = int(job.get("retries") or 0)
        stage = SCHEDULED

        try:
            wait_start = time.monotonic()
            while self.governor.should_yield_to_llm(priority, time.monotonic() - wait_start):
                if self._stop_event.is_set() or self.job_store.is_cancel_requested(job_id):
                    break
                time.sleep(0.1)

            if self.job_store.is_cancel_requested(job_id):
                self.job_store.transition(job_id, CANCELLED)
                return

            admitted, reason, snap = self.governor.check_admission(model)
            if not admitted:
                self.job_store.transition(
                    job_id,
                    FAILED,
                    error_code=reason.upper(),
                    error_message=f"Admission denied before start: {reason}",
                    peak_gtt_bytes=(
                        int(snap["gtt_used_bytes"] * (1024**3))
                        if snap.get("gtt_used_bytes") is not None
                        else None
                    ),
                )
                return

            if self.backend == "diffusers" and self._diffusers_runner is not None:
                def on_phase(new_phase: str) -> None:
                    nonlocal stage
                    stage = new_phase
                    self.job_store.transition(job_id, new_phase)

                def on_progress(step_idx: int, _total: int) -> None:
                    self.job_store.transition(job_id, DENOISING, step_current=step_idx)

                with self._render_lock:
                    raw_bytes, filename, mime = self._diffusers_runner.run(
                        model,
                        payload,
                        priority=priority,
                        cancel_check=lambda: self._stop_event.is_set()
                        or self.job_store.is_cancel_requested(job_id),
                        phase_cb=on_phase,
                        progress_cb=on_progress,
                    )
            else:
                stage = ENCODING
                self.job_store.transition(job_id, ENCODING)
                prompt_id, graph = self._build_graph(job_id, payload)

                if self.job_store.is_cancel_requested(job_id):
                    self.job_store.transition(job_id, CANCELLED)
                    return

                stage = DENOISING
                self.job_store.transition(job_id, DENOISING, step_current=0)
                with self._render_lock:
                    raw_bytes, filename, mime = self.comfy.render_media(
                        prompt_id,
                        graph,
                        cancel_check=lambda: self._stop_event.is_set()
                        or self.job_store.is_cancel_requested(job_id),
                    )

                if self.job_store.is_cancel_requested(job_id):
                    self.job_store.transition(job_id, CANCELLED)
                    return

                stage = VAE_DECODE
                self.job_store.transition(
                    job_id,
                    VAE_DECODE,
                    step_current=int(job.get("step_total") or 0),
                )

            if job["media_type"] == "video":
                stage = TRANSCODING
                self.job_store.transition(job_id, TRANSCODING)
                scratch = self.job_store.scratch_dir(job_id)
                raw_ext = Path(filename).suffix or ".webp"
                raw_path = scratch / f"raw{raw_ext}"
                raw_path.write_bytes(raw_bytes)
                final_mp4 = self.job_store.artifacts_root / f"{job_id}.mp4"
                transcoded = self._transcoder(
                    raw_path,
                    scratch,
                    final_mp4,
                    render_device=self.render_device,
                    fps=int(payload.get("fps", 24)),
                )
                self.job_store.transition(
                    job_id,
                    SUCCEEDED,
                    artifact_path=str(final_mp4),
                    artifact_sha256=transcoded["sha256"],
                    artifact_mime="video/mp4",
                )
                self.job_store.purge_scratch(job_id)
            else:
                ext = Path(filename).suffix or ".png"
                final_path, digest = self.job_store.commit_artifact(job_id, raw_bytes, ext, mime)
                self.job_store.transition(
                    job_id,
                    SUCCEEDED,
                    artifact_path=str(final_path),
                    artifact_sha256=digest,
                    artifact_mime=mime,
                )
        except JobCancelledError:
            self.job_store.transition(job_id, CANCELLED)
            return
        except GatewayError as exc:
            if exc.code == "job_cancelled":
                self.job_store.transition(job_id, CANCELLED)
                return
            if stage in {ENCODING, TRANSCODING} and retries < 2:
                self.job_store.requeue_for_retry(
                    job_id,
                    retries=retries + 1,
                    error_message=exc.message,
                )
                self._worker_wake.set()
            else:
                self.job_store.transition(
                    job_id,
                    FAILED,
                    error_code=exc.code.upper(),
                    error_message=exc.message,
                )
        except Exception as exc:
            if stage in {ENCODING, TRANSCODING} and retries < 2:
                self.job_store.requeue_for_retry(
                    job_id,
                    retries=retries + 1,
                    error_message=str(exc),
                )
                self._worker_wake.set()
            else:
                self.job_store.transition(
                    job_id,
                    FAILED,
                    error_code="MEDIA_JOB_FAILED",
                    error_message=str(exc),
                )
