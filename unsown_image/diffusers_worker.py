"""Phased PyTorch/Diffusers 0.40+ media worker with per-step LLM yielding."""

from __future__ import annotations

import gc
from pathlib import Path
import time
from typing import Any, Callable

from .admission import AdmissionGovernor


class JobCancelledError(Exception):
    """Raised when a job is cancelled at a denoising step boundary."""


class StepPermitController:
    """Enforces cooperative step-boundary LLM yielding and <= 1-step cancellation."""

    def __init__(
        self,
        governor: AdmissionGovernor,
        *,
        poll_sleep_s: float = 0.1,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.governor = governor
        self.poll_sleep_s = poll_sleep_s
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn

    def acquire_step_permit(
        self,
        step_idx: int,
        total_steps: int,
        *,
        priority: str,
        cancel_check: Callable[[], bool] | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> float:
        if cancel_check is not None and cancel_check():
            raise JobCancelledError(f"Cancelled before step {step_idx}/{total_steps}")

        wait_start = self.clock_fn()
        while self.governor.should_yield_to_llm(priority, self.clock_fn() - wait_start):
            if cancel_check is not None and cancel_check():
                raise JobCancelledError(f"Cancelled while yielding at step {step_idx}/{total_steps}")
            self.sleep_fn(self.poll_sleep_s)

        if cancel_check is not None and cancel_check():
            raise JobCancelledError(f"Cancelled after yield at step {step_idx}/{total_steps}")

        if progress_cb is not None:
            progress_cb(step_idx, total_steps)

        return self.clock_fn() - wait_start


def _default_release_gpu_memory(phase_obj: Any = None) -> None:
    del phase_obj
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class PhasedDiffusersRunner:
    """Executes encode -> evict -> denoise (step-yield) -> evict -> tiled VAE decode."""

    def __init__(
        self,
        governor: AdmissionGovernor,
        *,
        model_root: Path | None = None,
        enable_compile: bool = False,
        inductor_cache_dir: Path | None = None,
        pipeline_factory: Callable[[str, Path | None, bool, Path | None], Any] | None = None,
        release_fn: Callable[[Any], None] = _default_release_gpu_memory,
        permit_controller: StepPermitController | None = None,
    ) -> None:
        self.governor = governor
        self.model_root = model_root
        self.enable_compile = enable_compile
        self.inductor_cache_dir = inductor_cache_dir
        self._pipeline_factory = pipeline_factory
        self._release_fn = release_fn
        self.permits = permit_controller or StepPermitController(governor)

    def _build_pipeline(self, model: str) -> Any:
        if self._pipeline_factory is not None:
            return self._pipeline_factory(
                model,
                self.model_root,
                self.enable_compile,
                self.inductor_cache_dir,
            )
        try:
            import diffusers  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PhasedDiffusersRunner requires diffusers>=0.40 and torch installed"
            ) from exc

        if self.inductor_cache_dir is not None:
            self.inductor_cache_dir.mkdir(parents=True, exist_ok=True)
            import os

            os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(self.inductor_cache_dir))

        model_dir = (self.model_root / model) if self.model_root else model
        pipe_cls = getattr(diffusers, "WanPipeline" if model == "wan2.2-ti2v-5b" else "DiffusionPipeline")
        pipe = pipe_cls.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16)
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        if self.enable_compile and hasattr(pipe, "transformer"):
            pipe.transformer = torch.compile(pipe.transformer, mode="reduce-overhead")
        return pipe

    def run(
        self,
        model: str,
        payload: dict[str, Any],
        *,
        priority: str,
        cancel_check: Callable[[], bool] | None = None,
        phase_cb: Callable[[str], None] | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> tuple[bytes, str, str]:
        pipe = self._build_pipeline(model)
        steps = int(payload.get("steps", 24 if model == "wan2.2-ti2v-5b" else 8))

        try:
            # Phase 1: Text encoding + immediate encoder eviction before denoising.
            if phase_cb is not None:
                phase_cb("ENCODING")
            encoded = pipe.encode_prompt(payload)
            if hasattr(pipe, "evict_text_encoders"):
                pipe.evict_text_encoders()
            self._release_fn(getattr(pipe, "text_encoder", None))

            # Phase 2: Denoising loop with cooperative step-boundary yielding.
            if phase_cb is not None:
                phase_cb("DENOISING")

            def on_step(step_idx: int) -> None:
                self.permits.acquire_step_permit(
                    step_idx,
                    steps,
                    priority=priority,
                    cancel_check=cancel_check,
                    progress_cb=progress_cb,
                )

            latents = pipe.denoise(encoded, payload, steps=steps, step_callback=on_step)
            if hasattr(pipe, "evict_denoiser"):
                pipe.evict_denoiser()
            self._release_fn(getattr(pipe, "transformer", None))

            # Phase 3: Tiled VAE decode + final memory release.
            if phase_cb is not None:
                phase_cb("VAE_DECODE")
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
            raw_bytes, filename, mime = pipe.decode_latents(latents, payload)
            return raw_bytes, filename, mime
        finally:
            self._release_fn(pipe)
