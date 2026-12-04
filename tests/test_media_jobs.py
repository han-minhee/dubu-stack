from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from unsown_image.jobs import (
    CANCELLED,
    DENOISING,
    ENCODING,
    FAILED,
    JobConflictError,
    MediaJobStore,
    QUEUED,
    SCHEDULED,
    SUCCEEDED,
    TRANSCODING,
    VAE_DECODE,
)


class MediaJobsStoreTest(unittest.TestCase):
    def test_idempotency_priority_transitions_and_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            store = MediaJobStore(state_dir)
            try:
                vid, created = store.submit_job(
                    idempotency_key="vid-1",
                    payload_sha256="a" * 64,
                    media_type="video",
                    model="wan2.2-ti2v-5b",
                    priority="P3_video",
                    payload={"model": "wan2.2-ti2v-5b", "prompt": "ocean waves"},
                    step_total=24,
                )
                self.assertTrue(created)
                self.assertEqual(vid["status"], QUEUED)

                # Idempotent replay returns existing job.
                vid_replay, created_replay = store.submit_job(
                    idempotency_key="vid-1",
                    payload_sha256="a" * 64,
                    media_type="video",
                    model="wan2.2-ti2v-5b",
                    priority="P3_video",
                    payload={"model": "wan2.2-ti2v-5b", "prompt": "ocean waves"},
                    step_total=24,
                )
                self.assertFalse(created_replay)
                self.assertEqual(vid_replay["job_id"], vid["job_id"])

                # Conflicting payload raises JobConflictError.
                with self.assertRaises(JobConflictError):
                    store.submit_job(
                        idempotency_key="vid-1",
                        payload_sha256="b" * 64,
                        media_type="video",
                        model="wan2.2-ti2v-5b",
                        priority="P3_video",
                        payload={"model": "wan2.2-ti2v-5b", "prompt": "different"},
                        step_total=24,
                    )

                # Higher priority P2_image claims ahead of P3_video.
                img, _ = store.submit_job(
                    idempotency_key="img-1",
                    payload_sha256="c" * 64,
                    media_type="image",
                    model="krea-2-turbo-bf16",
                    priority="P2_image",
                    payload={"model": "krea-2-turbo-bf16", "prompt": "lantern"},
                    step_total=8,
                )
                claimed_first = store.claim_next_queued()
                self.assertIsNotNone(claimed_first)
                assert claimed_first is not None
                self.assertEqual(claimed_first["job_id"], img["job_id"])
                self.assertEqual(claimed_first["status"], SCHEDULED)

                # Valid transition sequence through SUCCEEDED purges scratch.
                scratch = store.scratch_dir(img["job_id"])
                (scratch / "temp.bin").write_bytes(b"scratch")
                store.transition(img["job_id"], ENCODING)
                store.transition(img["job_id"], DENOISING, step_current=4)
                with self.assertRaises(ValueError):
                    store.transition(img["job_id"], TRANSCODING)
                store.transition(img["job_id"], VAE_DECODE, step_current=8)
                final_path, sha = store.commit_artifact(img["job_id"], b"png-bytes", ".png", "image/png")
                done = store.transition(
                    img["job_id"],
                    SUCCEEDED,
                    artifact_path=str(final_path),
                    artifact_sha256=sha,
                    artifact_mime="image/png",
                )
                self.assertEqual(done["status"], SUCCEEDED)
                self.assertFalse(scratch.exists())

                # Queued cancel transitions directly to CANCELLED.
                cancelled = store.request_cancel(vid["job_id"])
                self.assertIsNotNone(cancelled)
                assert cancelled is not None
                self.assertEqual(cancelled["status"], CANCELLED)

                # Crash recovery marks active jobs FAILED and purges scratch.
                stuck, _ = store.submit_job(
                    idempotency_key="vid-2",
                    payload_sha256="d" * 64,
                    media_type="video",
                    model="wan2.2-ti2v-5b",
                    priority="P3_video",
                    payload={"model": "wan2.2-ti2v-5b", "prompt": "forest"},
                    step_total=24,
                )
                store.claim_next_queued()
                store.transition(stuck["job_id"], ENCODING)
                stuck_scratch = store.scratch_dir(stuck["job_id"])
                (stuck_scratch / "frame.raw").write_bytes(b"raw")
                recovered = store.recover_incomplete_jobs()
                self.assertEqual(recovered, [stuck["job_id"]])
                stuck_after = store.get_job(stuck["job_id"])
                assert stuck_after is not None
                self.assertEqual(stuck_after["status"], FAILED)
                self.assertEqual(stuck_after["error_code"], "worker_restarted")
                self.assertFalse(stuck_scratch.exists())
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
