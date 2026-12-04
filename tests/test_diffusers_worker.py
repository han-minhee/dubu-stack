from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from unsown_image.admission import AdmissionGovernor, AdmissionPolicy
from unsown_image.diffusers_worker import (
    JobCancelledError,
    PhasedDiffusersRunner,
    StepPermitController,
)


class _FakePipeline:
    def __init__(self, events: list[str], *, cancel_after_step: int | None = None) -> None:
        self.events = events
        self.cancel_after_step = cancel_after_step
        self.text_encoder = object()
        self.transformer = object()
        self.vae_tiling_enabled = False
        self.steps_completed = 0

    def encode_prompt(self, payload: dict) -> dict:
        self.events.append("encode_prompt")
        return {"prompt": payload["prompt"]}

    def evict_text_encoders(self) -> None:
        self.events.append("evict_text_encoders")

    def denoise(self, encoded: dict, payload: dict, *, steps: int, step_callback) -> dict:
        del encoded, payload
        for step_idx in range(1, steps + 1):
            step_callback(step_idx)
            self.steps_completed = step_idx
            self.events.append(f"denoise_step:{step_idx}")
        return {"latents": True}

    def evict_denoiser(self) -> None:
        self.events.append("evict_denoiser")

    def enable_vae_tiling(self) -> None:
        self.vae_tiling_enabled = True
        self.events.append("enable_vae_tiling")

    def decode_latents(self, latents: dict, payload: dict) -> tuple[bytes, str, str]:
        del latents, payload
        self.events.append("decode_latents")
        return b"png-bytes", "out.png", "image/png"


class DiffusersWorkerTest(unittest.TestCase):
    def test_phased_execution_evicts_encoder_and_yields_to_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coord = root / "llm-coord.json"
            now_s = [1_700_000_000.0]

            def write_coord(active: int) -> None:
                coord.write_text(
                    json.dumps(
                        {
                            "schema": 1,
                            "service": "unsown-llm",
                            "active_generation_requests": active,
                            "updated_at_ms": int(now_s[0] * 1000),
                        }
                    ),
                    encoding="utf-8",
                )

            write_coord(1)
            gov = AdmissionGovernor(
                AdmissionPolicy(llm_coord_file=coord, p2_aging_s=30.0),
                meminfo_path=root / "missing",
                drm_root=root / "missing-drm",
                now_fn=lambda: now_s[0],
            )
            sleep_count = [0]

            def fake_sleep(dt: float) -> None:
                now_s[0] += dt
                sleep_count[0] += 1
                if sleep_count[0] >= 2:
                    write_coord(0)

            permits = StepPermitController(
                gov,
                poll_sleep_s=0.5,
                sleep_fn=fake_sleep,
                clock_fn=lambda: now_s[0],
            )
            events: list[str] = []
            pipe = _FakePipeline(events)
            released: list[object] = []
            progress: list[tuple[int, int]] = []
            phases: list[str] = []

            runner = PhasedDiffusersRunner(
                gov,
                pipeline_factory=lambda *_args: pipe,
                release_fn=lambda obj: released.append(obj),
                permit_controller=permits,
            )
            raw, fname, mime = runner.run(
                "krea-2-turbo-bf16",
                {"prompt": "stone lantern", "steps": 3},
                priority="P2_image",
                phase_cb=phases.append,
                progress_cb=lambda s, t: progress.append((s, t)),
            )

            self.assertEqual(raw, b"png-bytes")
            self.assertEqual((fname, mime), ("out.png", "image/png"))
            self.assertEqual(phases, ["ENCODING", "DENOISING", "VAE_DECODE"])
            self.assertEqual(progress, [(1, 3), (2, 3), (3, 3)])
            self.assertEqual(sleep_count[0], 2)
            self.assertTrue(pipe.vae_tiling_enabled)
            self.assertLess(events.index("evict_text_encoders"), events.index("denoise_step:1"))
            self.assertLess(events.index("evict_denoiser"), events.index("decode_latents"))
            self.assertGreaterEqual(len(released), 3)

    def test_cancellation_stops_within_one_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gov = AdmissionGovernor(
                AdmissionPolicy(),
                meminfo_path=root / "missing",
                drm_root=root / "missing-drm",
            )
            events: list[str] = []
            pipe = _FakePipeline(events)
            runner = PhasedDiffusersRunner(
                gov,
                pipeline_factory=lambda *_args: pipe,
                release_fn=lambda _obj: None,
            )
            cancel_flag = [False]

            def on_progress(step: int, _total: int) -> None:
                if step == 1:
                    cancel_flag[0] = True

            with self.assertRaises(JobCancelledError):
                runner.run(
                    "wan2.2-ti2v-5b",
                    {"prompt": "foggy coast", "steps": 5},
                    priority="P3_video",
                    cancel_check=lambda: cancel_flag[0],
                    progress_cb=on_progress,
                )
            self.assertEqual(pipe.steps_completed, 1)


if __name__ == "__main__":
    unittest.main()
