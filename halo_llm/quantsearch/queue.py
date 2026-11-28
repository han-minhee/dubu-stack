"""A file-based trial queue that several Strix Halo nodes share through one volume.

Workers claim a pending trial by atomic rename, keep a lease fresh while they
run, and publish a receipt before moving the trial to ``done``. The
coordinator returns trials with expired leases to ``pending``. Every state is
a file, so a restarted coordinator or worker resumes from the volume.
"""

import json
import os
from pathlib import Path
import socket
import time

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

    def add(self, kind, phase, payload, *, requires=(), nodes=1, priority=None, meta=None, needs="gpu"):
        """Enqueue once; an identical payload maps to the same trial, whatever its phase or meta."""
        require(phase in PHASES, f"unknown phase {phase}")
        require(needs in CAPABILITIES, f"unknown capability {needs}")
        tid = trial_id(kind, payload)
        if self.state_of(tid) is None:
            save_json(self.path("pending", tid), {
                "id": tid, "kind": kind, "phase": phase, "payload": payload, "requires": list(requires),
                "nodes": nodes, "priority": PHASES.index(phase) if priority is None else priority,
                "meta": meta or {}, "needs": needs, "created": time.time()})
        return tid

    def get(self, tid):
        state = self.state_of(tid)
        return None if state is None else read_json(self.path(state, tid))

    def list(self, state):
        return [read_json(path) for path in sorted((self.root / "queue" / state).glob("*.json"))]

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
            if (trial["nodes"] != nodes and trial.get("needs", "gpu") == "gpu") or not self.ready(trial):
                continue
            try:
                os.rename(self.path("pending", trial["id"]), self.path("claimed", trial["id"]))
            except (FileNotFoundError, FileExistsError, PermissionError):
                continue  # another worker won the race
            self.touch(trial["id"], owner)
            return trial
        return None

    def touch(self, tid, owner):
        lease = self.root / "queue" / "claimed" / f"{tid}.lease"
        lease.write_text(json.dumps({"owner": owner, "time": time.time()}), encoding="utf-8")

    def finish(self, trial, receipt):
        directory = self.trial_dir(trial["id"])
        directory.mkdir(parents=True, exist_ok=True)
        save_json(directory / "receipt.json", receipt)
        os.rename(self.path("claimed", trial["id"]), self.path("done", trial["id"]))
        (self.root / "queue" / "claimed" / f"{trial['id']}.lease").unlink(missing_ok=True)

    def fail(self, trial, error):
        directory = self.trial_dir(trial["id"])
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "error.txt").write_text(str(error) + "\n", encoding="utf-8")
        os.rename(self.path("claimed", trial["id"]), self.path("failed", trial["id"]))
        (self.root / "queue" / "claimed" / f"{trial['id']}.lease").unlink(missing_ok=True)

    def requeue_expired(self, now=None, lease_seconds=LEASE_SECONDS):
        now = time.time() if now is None else now
        moved = []
        for path in (self.root / "queue" / "claimed").glob("*.json"):
            lease = path.with_suffix(".lease")
            stamp = json.loads(lease.read_text(encoding="utf-8"))["time"] if lease.is_file() else path.stat().st_mtime
            if now - stamp > lease_seconds:
                os.rename(path, self.path("pending", path.stem))
                lease.unlink(missing_ok=True)
                moved.append(path.stem)
        return moved

    def retry_failed(self):
        moved = []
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
