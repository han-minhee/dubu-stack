"""Access the same locks and validators from a checkout or an installed wheel."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


WHEEL_ASSETS = Path(__file__).with_name("_assets")
IN_WHEEL = WHEEL_ASSETS.is_dir()
ASSETS = WHEEL_ASSETS if IN_WHEEL else Path(__file__).resolve().parent.parent

if IN_WHEEL:
    from ._assets.appliance.catalog import digest_file, require
else:
    from appliance.catalog import digest_file, require


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                     dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def identity(path):
    before = path.stat()
    require(path.is_file() and not path.is_symlink(), f"expected a regular file: {path}")
    digest = digest_file(path)
    after = path.stat()
    require(all(getattr(before, key) == getattr(after, key) for key in
                ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")),
            f"file changed while hashing: {path}")
    return {"bytes": before.st_size, "sha256": digest}


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run_script(relative, *args, env=None, capture=False):
    command = [sys.executable, str(ASSETS / relative), *map(str, args)]
    return subprocess.run(command, env=env, check=True, text=True, encoding="utf-8",
                          stdout=subprocess.PIPE if capture else None)


@contextmanager
def job_lock(root):
    try:
        import fcntl
    except ImportError:
        fcntl = None

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".halo-job.lock").open("a+b") as stream:
        if fcntl is not None:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("another model build holds this job directory") from exc
        yield
