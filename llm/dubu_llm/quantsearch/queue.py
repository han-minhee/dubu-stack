"""A file-based trial queue that several Strix Halo nodes share through one volume.

Workers claim a pending trial by atomic rename, keep a lease fresh while they
run, and publish a receipt before moving the trial to ``done``. The
coordinator returns trials with expired leases to ``pending``. Every state is
a file, so a restarted coordinator or worker resumes from the volume.
"""

from contextlib import contextmanager
import os
from pathlib import Path
import socket
import time
import uuid

from ..common import object_digest, read_json, require, save_json

STATES = ("pending", "claimed", "done", "failed")
PHASES = ("setup", "screen", "seed", "sensitivity", "allocate", "refine", "calibration", "mid", "final")
LEASE_SECONDS = 15 * 60
# What a trial needs from a worker: a gfx1151 GPU (scoring, imatrix, speed) or only CPU (quantization).
CAPABILITIES = ("gpu", "cpu")


def trial_id(kind, payload):
    return f"{kind}-{object_digest({'kind': kind, 'payload': payload})[:16]}"


class Queue:
    def __init__(self, root):
        self.root = Path(root)
        for state in STATES:
            (self.root / "queue" / state).mkdir(parents=True, exist_ok=True)
        (self.root / "trials").mkdir(parents=True, exist_ok=True)

    def path(self, state, tid):
        return self.root / "queue" / state / f"{tid}.json"

    def state_of(self, tid):
        return next((state for state in STATES if self.path(state, tid).exists()), None)

    def trial_dir(self, tid):
        return self.root / "trials" / tid

    @contextmanager
    def lock(self):
        with (self.root / "queue" / ".lock").open("a+b") as stream:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def lease(self, tid):
        return self.path("claimed", tid).with_suffix(".lease")

    def add(self, kind, phase, payload, *, requires=(), nodes=1, priority=None, meta=None, needs="gpu"):
        """Enqueue once; an identical payload maps to the same trial, whatever its phase or meta."""
        require(phase in PHASES, f"unknown phase {phase}")
        require(needs in CAPABILITIES, f"unknown capability {needs}")
        tid = trial_id(kind, payload)
        with self.lock():
            if self.state_of(tid) is None:
                save_json(self.path("pending", tid), {
                    "id": tid, "kind": kind, "phase": phase, "payload": payload, "requires": list(requires),
                    "nodes": nodes, "priority": PHASES.index(phase) if priority is None else priority,
                    "meta": meta or {}, "needs": needs, "created": time.time()})
        return tid

    def get(self, tid):
        with self.lock():
            state = self.state_of(tid)
            if state is None:
                return None
            trial = read_json(self.path(state, tid))
            if state == "claimed" and self.lease(tid).is_file():
                trial["claim_token"] = read_json(self.lease(tid)).get("token")
            return trial

    def list(self, state):
        trials = []
        for path in sorted((self.root / "queue" / state).glob("*.json")):
            try:
                trials.append(read_json(path))
            except FileNotFoundError:
                continue  # a worker moved the state entry after it was enumerated
        return trials

    def receipt(self, tid):
        path = self.trial_dir(tid) / "receipt.json"
        return read_json(path) if self.state_of(tid) == "done" and path.is_file() else None

    def ready(self, trial):
        return all(self.state_of(dep) == "done" for dep in trial["requires"])

    def blocked(self, trial):
        return any(self.state_of(dep) == "failed" for dep in trial["requires"])

    def claim(self, nodes=1, owner=None, capabilities=CAPABILITIES):
        owner = owner or f"{socket.gethostname()}:{os.getpid()}"
        pending = sorted(self.list("pending"), key=lambda t: (t["priority"], t["created"], t["id"]))
        for trial in pending:
            if trial.get("needs", "gpu") not in capabilities:
                continue
            # CPU-only work (quantization) is never pooled across nodes.
            if trial["nodes"] != nodes and trial.get("needs", "gpu") == "gpu":
                continue
            tid = trial["id"]
            with self.lock():
                pending = self.path("pending", tid)
                if not pending.is_file() or not self.ready(trial):
                    continue
                token = uuid.uuid4().hex
                # Write the lease first so a newly claimed, old pending entry cannot immediately expire.
                save_json(self.lease(tid), {"owner": owner, "time": time.time(), "token": token})
                os.rename(pending, self.path("claimed", tid))
                return {**trial, "claim_token": token}
        return None

    def owns_claim(self, tid, token):
        lease = self.lease(tid)
        return self.path("claimed", tid).is_file() and lease.is_file() and read_json(lease).get("token") == token

    def touch(self, tid, owner, token):
        with self.lock():
            if self.owns_claim(tid, token):
                save_json(self.lease(tid), {"owner": owner, "time": time.time(), "token": token})

    def finish(self, trial, receipt):
        return self.complete(trial, "done", receipt)

    def fail(self, trial, error):
        return self.complete(trial, "failed", error)

    def complete(self, trial, state, result):
        tid = trial["id"]
        with self.lock():
            if not self.owns_claim(tid, trial.get("claim_token")):
                return False
            directory = self.trial_dir(tid)
            directory.mkdir(parents=True, exist_ok=True)
            if state == "done":
                save_json(directory / "receipt.json", result)
                (directory / "error.txt").unlink(missing_ok=True)
            else:
                (directory / "error.txt").write_text(str(result) + "\n", encoding="utf-8")
            os.rename(self.path("claimed", tid), self.path(state, tid))
            self.lease(tid).unlink(missing_ok=True)
            return True

    def requeue_expired(self, now=None, lease_seconds=LEASE_SECONDS):
        now = time.time() if now is None else now
        moved = []
        with self.lock():
            for path in (self.root / "queue" / "claimed").glob("*.json"):
                lease = path.with_suffix(".lease")
                stamp = read_json(lease)["time"] if lease.is_file() else path.stat().st_mtime
                if now - stamp > lease_seconds:
                    os.rename(path, self.path("pending", path.stem))
                    lease.unlink(missing_ok=True)
                    moved.append(path.stem)
        return moved

    def retry_failed(self):
        moved = []
        with self.lock():
            for path in (self.root / "queue" / "failed").glob("*.json"):
                os.rename(path, self.path("pending", path.stem))
                moved.append(path.stem)
        return moved

    def phase_done(self, phase):
        trials = [t for state in ("pending", "claimed") for t in self.list(state) if t["phase"] == phase]
        return not trials

    def summary(self):
        counts = {}
        for state in STATES:
            for trial in self.list(state):
                counts.setdefault(trial["phase"], {}).setdefault(state, 0)
                counts[trial["phase"]][state] += 1
        return counts
