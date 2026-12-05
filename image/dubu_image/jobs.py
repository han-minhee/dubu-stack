"""Durable SQLite WAL media job store and atomic artifact management."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
from threading import Lock
import time
from typing import Any
from uuid import uuid4

QUEUED = "QUEUED"
SCHEDULED = "SCHEDULED"
ENCODING = "ENCODING"
DENOISING = "DENOISING"
VAE_DECODE = "VAE_DECODE"
TRANSCODING = "TRANSCODING"
SUCCEEDED = "SUCCEEDED"
FAILED = "FAILED"
CANCELLED = "CANCELLED"

TERMINAL_STATES = frozenset({SUCCEEDED, FAILED, CANCELLED})

VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    QUEUED: frozenset({SCHEDULED, FAILED, CANCELLED}),
    SCHEDULED: frozenset({ENCODING, FAILED, CANCELLED}),
    ENCODING: frozenset({DENOISING, FAILED, CANCELLED}),
    DENOISING: frozenset({DENOISING, VAE_DECODE, FAILED, CANCELLED}),
    VAE_DECODE: frozenset({TRANSCODING, SUCCEEDED, FAILED, CANCELLED}),
    TRANSCODING: frozenset({SUCCEEDED, FAILED, CANCELLED}),
    SUCCEEDED: frozenset(),
    FAILED: frozenset(),
    CANCELLED: frozenset(),
}

PRIORITY_ORDER: dict[str, int] = {
    "P2_image": 2,
    "P3_video": 3,
}


class JobConflictError(Exception):
    """Raised when an idempotency_key is reused with a different payload digest."""


class MediaJobStore:
    """SQLite WAL-backed media job ledger with scratch isolation and atomic artifacts."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.scratch_root = self.state_dir / "scratch"
        self.artifacts_root = self.state_dir / "artifacts"
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "media_jobs.db"
        self._lock = Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS media_jobs (
                    job_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    model TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    priority_rank INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    step_current INTEGER NOT NULL DEFAULT 0,
                    step_total INTEGER NOT NULL DEFAULT 0,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    retries INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL,
                    error_code TEXT,
                    error_message TEXT,
                    artifact_path TEXT,
                    artifact_sha256 TEXT,
                    artifact_mime TEXT,
                    peak_gtt_bytes INTEGER,
                    peak_rss_bytes INTEGER,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_media_jobs_queue ON media_jobs (status, priority_rank, created_at)"
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["cancel_requested"] = bool(d["cancel_requested"])
        return d

    def scratch_dir(self, job_id: str) -> Path:
        path = self.scratch_root / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def purge_scratch(self, job_id: str) -> None:
        path = self.scratch_root / job_id
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)

    def submit_job(
        self,
        *,
        idempotency_key: str,
        payload_sha256: str,
        media_type: str,
        model: str,
        priority: str,
        payload: dict[str, Any],
        step_total: int,
    ) -> tuple[dict[str, Any], bool]:
        if priority not in PRIORITY_ORDER:
            raise ValueError(f"Unsupported media job priority: {priority!r}")
        now = time.time()
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM media_jobs WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if existing["payload_sha256"] != payload_sha256:
                    raise JobConflictError(
                        f"idempotency_key {idempotency_key!r} already exists with a different payload"
                    )
                return self._row_to_dict(existing), False

            job_id = f"mj_{uuid4().hex}"
            self._conn.execute(
                """
                INSERT INTO media_jobs (
                    job_id, idempotency_key, payload_sha256, media_type, model,
                    priority, priority_rank, status, step_current, step_total,
                    cancel_requested, retries, payload_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 0, 0, ?, ?, ?)
                """,
                (
                    job_id,
                    idempotency_key,
                    payload_sha256,
                    media_type,
                    model,
                    priority,
                    PRIORITY_ORDER[priority],
                    QUEUED,
                    int(step_total),
                    payload_json,
                    now,
                    now,
                ),
            )
            self._conn.commit()
            created = self._conn.execute(
                "SELECT * FROM media_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            assert created is not None
            return self._row_to_dict(created), True

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM media_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def list_jobs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM media_jobs ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def claim_next_queued(self) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM media_jobs
                WHERE status = ?
                ORDER BY priority_rank ASC, created_at ASC
                LIMIT 1
                """,
                (QUEUED,),
            ).fetchone()
            if row is None:
                return None
            if row["cancel_requested"]:
                self._conn.execute(
                    "UPDATE media_jobs SET status = ?, updated_at = ? WHERE job_id = ?",
                    (CANCELLED, now, row["job_id"]),
                )
                self._conn.commit()
                return None
            self._conn.execute(
                "UPDATE media_jobs SET status = ?, updated_at = ? WHERE job_id = ?",
                (SCHEDULED, now, row["job_id"]),
            )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM media_jobs WHERE job_id = ?", (row["job_id"],)
            ).fetchone()
            assert updated is not None
            return self._row_to_dict(updated)

    def transition(
        self,
        job_id: str,
        new_status: str,
        *,
        step_current: int | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        artifact_path: str | None = None,
        artifact_sha256: str | None = None,
        artifact_mime: str | None = None,
        peak_gtt_bytes: int | None = None,
        peak_rss_bytes: int | None = None,
        retries: int | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM media_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            current_status = row["status"]
            if new_status not in VALID_TRANSITIONS.get(current_status, frozenset()):
                raise ValueError(f"Illegal media job transition: {current_status} -> {new_status}")

            self._conn.execute(
                """
                UPDATE media_jobs
                SET status = ?,
                    step_current = COALESCE(?, step_current),
                    error_code = COALESCE(?, error_code),
                    error_message = COALESCE(?, error_message),
                    artifact_path = COALESCE(?, artifact_path),
                    artifact_sha256 = COALESCE(?, artifact_sha256),
                    artifact_mime = COALESCE(?, artifact_mime),
                    peak_gtt_bytes = COALESCE(?, peak_gtt_bytes),
                    peak_rss_bytes = COALESCE(?, peak_rss_bytes),
                    retries = COALESCE(?, retries),
                    updated_at = ?
                WHERE job_id = ?
                """,
                (
                    new_status,
                    step_current,
                    error_code,
                    error_message,
                    artifact_path,
                    artifact_sha256,
                    artifact_mime,
                    peak_gtt_bytes,
                    peak_rss_bytes,
                    retries,
                    now,
                    job_id,
                ),
            )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM media_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            assert updated is not None
            result = self._row_to_dict(updated)

        if new_status in TERMINAL_STATES:
            self.purge_scratch(job_id)
        return result

    def requeue_for_retry(self, job_id: str, *, retries: int, error_message: str) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM media_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            if row["status"] in TERMINAL_STATES:
                raise ValueError(f"Cannot retry terminal job {job_id}")
            self._conn.execute(
                """
                UPDATE media_jobs
                SET status = ?, step_current = 0, retries = ?, error_message = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (QUEUED, int(retries), error_message, now, job_id),
            )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM media_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            assert updated is not None
            return self._row_to_dict(updated)

    def request_cancel(self, job_id: str) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM media_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            status = row["status"]
            if status in TERMINAL_STATES:
                return self._row_to_dict(row)
            if status == QUEUED:
                self._conn.execute(
                    "UPDATE media_jobs SET status = ?, cancel_requested = 1, updated_at = ? WHERE job_id = ?",
                    (CANCELLED, now, job_id),
                )
            else:
                self._conn.execute(
                    "UPDATE media_jobs SET cancel_requested = 1, updated_at = ? WHERE job_id = ?",
                    (now, job_id),
                )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM media_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            assert updated is not None
            result = self._row_to_dict(updated)
        if result["status"] == CANCELLED:
            self.purge_scratch(job_id)
        return result

    def is_cancel_requested(self, job_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT cancel_requested FROM media_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return bool(row and row["cancel_requested"])

    def recover_incomplete_jobs(self) -> list[str]:
        now = time.time()
        recovered: list[str] = []
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id FROM media_jobs WHERE status IN (?, ?, ?, ?, ?)",
                (SCHEDULED, ENCODING, DENOISING, VAE_DECODE, TRANSCODING),
            ).fetchall()
            recovered = [r["job_id"] for r in rows]
            if recovered:
                self._conn.execute(
                    """
                    UPDATE media_jobs
                    SET status = ?, error_code = 'worker_restarted',
                        error_message = 'Job interrupted by gateway restart', updated_at = ?
                    WHERE status IN (?, ?, ?, ?, ?)
                    """,
                    (FAILED, now, SCHEDULED, ENCODING, DENOISING, VAE_DECODE, TRANSCODING),
                )
                self._conn.commit()
        for job_id in recovered:
            self.purge_scratch(job_id)
        return recovered

    def commit_artifact(self, job_id: str, raw_bytes: bytes, ext: str, mime: str) -> tuple[Path, str]:
        ext_clean = ext.lstrip(".")
        scratch = self.scratch_dir(job_id)
        tmp_path = scratch / f"out.tmp.{ext_clean}"
        final_path = self.artifacts_root / f"{job_id}.{ext_clean}"
        with tmp_path.open("wb") as handle:
            handle.write(raw_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        digest = hashlib.sha256(raw_bytes).hexdigest()
        os.replace(tmp_path, final_path)
        self.purge_scratch(job_id)
        return final_path, digest
