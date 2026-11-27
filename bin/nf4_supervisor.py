#!/usr/bin/env python3
"""Private Qwen NF4 supervisor for the pinned alternate image.

Run as non-root PID 1 in a dedicated network-none PID namespace. The operator
verifies the OCI image identity before writing /opt/halo-nf4/identity.json.
Mount that directory and /model read-only, with the pinned wheel and model
lock in the former. Share /run/halo-nf4 read-only with the head at the same
numeric UID. A crashed supervisor leaves its socket paths in place so a new
instance cannot reuse an unverified lease directory.
"""

from contextlib import closing
import ctypes
from dataclasses import dataclass
import fcntl
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import re
from select import poll, POLLIN, POLLERR, POLLHUP, POLLRDHUP
import secrets
import signal
import socket
import socketserver
import stat
import struct
import subprocess
import sys
from threading import Condition, Event, Thread
import time


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "appliance"))
from nf4 import CONTROL_BYTES, CONTROL_ERRORS, IDENTITY, MODEL, ROUTE_FIELDS, private_mode, stateless_body, unique_fields


ROOT = Path("/run/halo-nf4")
ASSETS = Path("/opt/halo-nf4")
WHEEL = ASSETS / "openai-2.38.0-py3-none-any.whl"
LOCK = ASSETS / "qwen-nf4.sha256"
WEIGHTS = Path("/model")
PROC = Path("/proc")
GTT = Path("/sys/class/drm/renderD128/device")
GIB = 1024 ** 3
MAX_BODY = 8 * 1024 ** 2
MAX_STREAMS = 4
KEY = re.compile(r"[A-Za-z0-9_-]{43}")
DATA_HEADERS = ("Content-Type", "Content-Encoding", "Retry-After", "X-Request-Id", "Request-Id")


@dataclass(frozen=True)
class Memory:
    available: int
    gtt_total: int
    gtt_used: int
    oom: int


def metric(path, name, unit=""):
    matches = re.findall(rf"^{re.escape(name)}[ :]+([0-9]+){unit}$", path.read_text(), re.MULTILINE)
    if len(matches) != 1:
        raise RuntimeError(f"Missing or malformed memory metric {name}")
    return int(matches[0])


def memory():
    available = metric(PROC / "meminfo", "MemAvailable", r"\s+kB") * 1024
    total = int((GTT / "mem_info_gtt_total").read_text())
    used = int((GTT / "mem_info_gtt_used").read_text())
    oom = metric(PROC / "vmstat", "oom_kill")
    if available <= 0 or total <= 0 or not 0 <= used < total:
        raise RuntimeError("Invalid RAM or GTT counters")
    return Memory(available, total, used, oom)


def children(owner):
    """Snapshot descendants, including children adopted after a worker detaches."""
    by_parent = {}
    for path in PROC.iterdir():
        if not path.name.isdecimal():
            continue
        try:
            fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
            pid, parent, group = int(path.name), int(fields[1]), int(fields[2])
            start = int(fields[19])
        except (FileNotFoundError, ProcessLookupError):
            continue
        by_parent.setdefault(parent, []).append((pid, group, start, fields[0]))
    result = []
    pending = [owner]
    seen = {owner}
    while pending:
        for entry in by_parent.get(pending.pop(), ()):
            if entry[0] not in seen:
                seen.add(entry[0])
                result.append(entry)
                pending.append(entry[0])
    return result


class ProcessTree:
    def __init__(self):
        if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
            raise RuntimeError("Linux pidfd process supervision is required")
        if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "Could not become a child subreaper")
        self.owner = os.getpid()
        self.leader = None

    def start(self, command, env):
        if children(self.owner):
            raise RuntimeError("A previous process tree has not been reaped")
        self.leader = subprocess.Popen(command, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def alive(self):
        return self.leader is not None and self.leader.poll() is None

    def reap(self):
        self.alive()
        while True:
            try:
                if os.waitpid(-1, os.WNOHANG)[0] == 0:
                    return
            except ChildProcessError:
                return

    def stop(self, graceful=8, hard=8):
        deadline = time.monotonic() + graceful + hard
        escalate = deadline - hard
        empty = 0
        while True:
            self.reap()
            remaining = children(self.owner)
            empty = empty + 1 if not remaining and not self.alive() else 0
            if empty == 2:
                self.leader = None
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("A generation descendant remains after forced shutdown")
            for pid, _, start, state in remaining:
                if state == "Z":
                    continue
                try:
                    fd = os.pidfd_open(pid)
                    try:
                        fields = (PROC / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
                        if int(fields[19]) == start:
                            sig = signal.SIGTERM if time.monotonic() < escalate else signal.SIGKILL
                            signal.pidfd_send_signal(fd, sig)
                    finally:
                        os.close(fd)
                except (FileNotFoundError, ProcessLookupError):
                    continue
            time.sleep(0.05)


class Engine:
    def __init__(self, launcher, connection, measure=memory, tree=None):
        self.launcher = launcher
        self.connection = connection
        self.measure = measure
        self.tree = tree if tree is not None else ProcessTree()
        self.baseline = None
        self.key = None

    def probe(self, route):
        with closing(self.connection(2)) as connection:
            connection.request("GET", route, headers={"Authorization": "Bearer " + self.key})
            result = connection.getresponse()
            body = result.read(65537)
        if result.status != 200 or len(body) > 65536:
            raise RuntimeError("Pinned engine is not ready")
        return body

    def start(self, cancelled, timeout=230):
        if self.baseline is not None or cancelled():
            raise RuntimeError("No verified NF4 slot is available")
        before = self.measure()
        # Match the successful 8K/single-slot canary memory preflight and leave
        # substantially more free GTT than the pinned 0.42 memory fraction uses.
        if before.available < 100 * GIB or before.gtt_total - before.gtt_used < 64 * GIB:
            raise RuntimeError("Insufficient free host RAM or GTT for the pinned NF4 profile")
        self.baseline = before
        self.key = secrets.token_urlsafe(32)
        command, env = self.launcher(self.key)
        if cancelled():
            raise RuntimeError("NF4 lost its owner before launch")
        self.tree.start(command, env)
        deadline = time.monotonic() + timeout
        while not cancelled() and self.tree.alive() and time.monotonic() < deadline:
            try:
                self.probe("/health")
                inventory = json.loads(self.probe("/v1/models"), object_pairs_hook=unique_fields)
                models = inventory.get("data") if isinstance(inventory, dict) else None
                if (not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict)
                        or models[0].get("id") != MODEL):
                    raise ValueError("Pinned engine returned a different model")
                if not cancelled() and self.tree.alive():
                    return
            except (OSError, RuntimeError, http.client.HTTPException):
                pass
            time.sleep(0.2)
        raise RuntimeError("Pinned engine startup failed, timed out, or lost its owner")

    def stop(self, drain_timeout=12):
        self.key = None
        self.tree.stop()
        deadline = time.monotonic() + drain_timeout
        while True:
            released = self.measure()
            baseline = self.baseline
            if baseline is None:
                return
            if released.oom != baseline.oom or released.gtt_total != baseline.gtt_total:
                raise RuntimeError("Host memory counters changed during NF4 generation")
            if released.gtt_used <= baseline.gtt_used + 64 * 1024 ** 2:
                print(json.dumps({"nf4_gtt_before": baseline.gtt_used, "nf4_gtt_released": released.gtt_used,
                                  "ram_available_before": baseline.available, "ram_available_after": released.available,
                                  "oom_delta": released.oom - baseline.oom}), flush=True)
                self.baseline = None
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("NF4 GTT release could not be verified")
            time.sleep(0.1)


def peer_uid(client):
    size = struct.calcsize("3i")
    return struct.unpack("3i", client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, size))[1]


def peer_lost(client):
    monitor = poll()
    monitor.register(client, POLLIN | POLLERR | POLLHUP | POLLRDHUP)
    # The control protocol is strictly sequential, so any unsolicited data
    # while a command is outstanding also revokes the session.
    return bool(monitor.poll(0))


class Lease:
    def __init__(self, engine):
        self.engine = engine
        self.condition = Condition()
        self.owner = None
        self.token = None
        self.ready = False
        self.failed = False
        self.closing = False
        self.readers = set()

    def claim(self, client, token):
        with self.condition:
            if self.owner is not None or self.failed or self.closing or self.readers:
                raise RuntimeError("NF4 session is occupied or fenced")
            self.engine.stop()
            self.owner = client
            self.token = token

    def command(self, action, client):
        if self.closing:
            raise RuntimeError("NF4 supervisor is shutting down")
        if action == "status":
            if self.ready and not self.engine.tree.alive():
                raise RuntimeError("NF4 engine exited while it owned the slot")
            return "ready" if self.ready else "idle"
        with self.condition:
            self.ready = False
            drained = self.condition.wait_for(lambda: not self.readers, timeout=5)
        if not drained:
            raise RuntimeError("NF4 requests did not drain")
        if action == "start":
            if self.engine.tree.alive():
                raise RuntimeError("NF4 generation is already running")
            try:
                self.engine.start(lambda: peer_lost(client))
            except CONTROL_ERRORS:
                self.engine.stop()
                return "idle"
            with self.condition:
                self.ready = True
            return "ready"
        self.engine.stop()
        return "idle"

    def release(self, client):
        with self.condition:
            if self.owner is not client:
                return
            self.ready = False
            self.token = None
            for reader in self.readers:
                try:
                    reader.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        try:
            self.engine.stop()
            with self.condition:
                if not self.condition.wait_for(lambda: not self.readers, timeout=5):
                    raise RuntimeError("NF4 data socket failed to drain after disconnect")
        except CONTROL_ERRORS:
            self.failed = True
            print("NF4 supervisor fenced after an unverified release", file=sys.stderr, flush=True)
        finally:
            with self.condition:
                self.owner = None
                self.condition.notify_all()

    def add(self, request, token):
        with self.condition:
            if not self.token or not token.isascii() or not hmac.compare_digest(token, "Bearer " + self.token):
                return 401, None
            if not self.ready or self.closing or len(self.readers) >= MAX_STREAMS:
                return 503, None
            self.readers.add(request)
            return 200, self.engine.key

    def discard(self, request):
        with self.condition:
            self.readers.discard(request)
            self.condition.notify_all()


class Control(socketserver.StreamRequestHandler):
    rbufsize = 0

    def handle(self):
        lease = self.server.lease
        self.connection.settimeout(5)
        try:
            if peer_uid(self.connection) != os.geteuid():
                return
            row = self.read_command({"version", "action", "model", "key"})
            if row["action"] != "claim" or not isinstance(row["key"], str) or not KEY.fullmatch(row["key"]):
                return
            lease.claim(self.connection, row["key"])
            self.reply("idle")
            self.connection.settimeout(None)
            while True:
                row = self.read_command({"version", "action", "model"})
                if row["action"] not in ("status", "start", "stop"):
                    return
                self.reply(lease.command(row["action"], self.connection))
        except CONTROL_ERRORS:
            pass
        finally:
            lease.release(self.connection)

    def read_command(self, fields):
        raw = self.rfile.readline(CONTROL_BYTES + 1)
        if not raw.endswith(b"\n") or len(raw) > CONTROL_BYTES:
            raise ValueError("Invalid control frame")
        row = json.loads(raw, object_pairs_hook=unique_fields)
        if (not isinstance(row, dict) or row.keys() != fields or type(row["version"]) is not int
                or row["version"] != 1 or row["model"] != MODEL):
            raise ValueError("Invalid control document")
        return row

    def reply(self, state):
        content = {"version": 1, "model": MODEL, "identity": IDENTITY, "state": state}
        self.wfile.write(json.dumps(content, separators=(",", ":")).encode() + b"\n")


class Inference(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *_):
        pass

    def do_POST(self):
        if self.path not in ROUTE_FIELDS:
            self.send_error(404)
            return
        lease = self.server.lease
        auth = self.headers.get_all("Authorization", [])
        if len(auth) != 1 or peer_uid(self.connection) != os.geteuid():
            self.send_error(401)
            return
        status, key = lease.add(self.connection, auth[0])
        if status != 200:
            self.send_error(status)
            return
        try:
            lengths = self.headers.get_all("Content-Length", [])
            if (self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1
                    or not re.fullmatch(r"[0-9]{1,8}", lengths[0]) or not 0 < int(lengths[0]) <= MAX_BODY):
                self.send_error(400)
                return
            body = self.rfile.read(int(lengths[0]))
            if len(body) != int(lengths[0]):
                raise ValueError("Incomplete inference body")
            document = json.loads(body, object_pairs_hook=unique_fields)
            if not isinstance(document, dict):
                raise ValueError("Inference requires an object")
            body = stateless_body(self.path, document)
            self.forward(key, body)
        except (ValueError, RecursionError):
            self.send_error(400)
        except OSError:
            pass
        finally:
            lease.discard(self.connection)

    def forward(self, key, body):
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json", "Accept-Encoding": "identity"}
        for name in ("Accept", "Anthropic-Version"):
            if value := self.headers.get(name):
                headers[name] = value
        with closing(self.server.lease.engine.connection(115)) as backend:
            try:
                backend.request("POST", self.path, body, headers)
                response = backend.getresponse()
            except (OSError, http.client.HTTPException):
                self.send_error(502)
                return
            self.send_response_only(response.status)
            for name in DATA_HEADERS:
                value = response.getheader(name)
                if value and "\r" not in value and "\n" not in value:
                    self.send_header(name, value)
            if response.length is not None:
                self.send_header("Content-Length", str(response.length))
            self.close_connection = True
            self.end_headers()
            try:
                while data := response.read1(64 * 1024):
                    self.wfile.write(data)
            except http.client.HTTPException:
                pass


class Service(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


class Supervisor:
    def __init__(self, directory, engine):
        self.directory = directory
        self.lease = Lease(engine)
        self.lock = None
        self.servers = []

    def __enter__(self):
        private_mode(self.directory, stat.S_ISDIR)
        lock = self.directory / "supervisor.lock"
        self.lock = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            private_mode(lock, stat.S_ISREG)
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if any(os.path.lexists(self.directory / name) for name in ("control.sock", "inference.sock")):
                raise RuntimeError("Stale NF4 socket paths require a verified fresh directory")
            self.lease.engine.stop()
            for name, handler in (("control.sock", Control), ("inference.sock", Inference)):
                path = self.directory / name
                server = Service(str(path), handler)
                server.lease = self.lease
                thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                self.servers.append((server, path, thread))
                path.chmod(0o600)
                thread.start()
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, *_):
        lease = self.lease
        with lease.condition:
            lease.closing = True
            lease.ready = False
            if lease.owner is not None:
                try:
                    lease.owner.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            released = lease.condition.wait_for(lambda: lease.owner is None, timeout=40)
        for server, path, thread in self.servers:
            if thread.is_alive():
                server.shutdown()
                thread.join()
            server.server_close()
            if released and not lease.failed:
                path.unlink(missing_ok=True)
        if self.lock is not None:
            os.close(self.lock)
        if not released or lease.failed:
            raise RuntimeError("Could not prove clean supervisor shutdown")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_assets():
    cache = Path("/run/jit")
    private_mode(cache, stat.S_ISDIR)
    if not os.statvfs("/tmp").f_flag & os.ST_NOEXEC or os.statvfs(cache).f_flag & (os.ST_RDONLY | os.ST_NOEXEC):
        raise RuntimeError("Keep ordinary temporary files noexec and ROCm JIT cache private and executable")
    cgroup = Path("/sys/fs/cgroup")
    if ((cgroup / "memory.max").read_text().strip() != str(40 * GIB)
            or (cgroup / "memory.swap.max").read_text().strip() != "0"):
        raise RuntimeError("NF4 requires the pinned 40 GiB cgroup with zero container swap")
    for device in (Path("/dev/kfd"), Path("/dev/dri/renderD128")):
        if not device.is_char_device() or not os.access(device, os.R_OK | os.W_OK):
            raise RuntimeError("Pinned ROCm compute devices are unavailable to the supervisor")
    topology = Path("/sys/class/kfd/kfd/topology/nodes")
    selected = []
    for path in topology.glob("*/properties"):
        fields = dict(line.split(maxsplit=1) for line in path.read_text().splitlines() if " " in line)
        if fields.get("drm_render_minor") == "128":
            selected.append(fields)
    if (len(selected) != 1 or selected[0].get("gfx_target_version") != "110501"
            or int(selected[0].get("cwsr_size", "0")) <= 0):
        raise RuntimeError("NF4 requires the selected gfx1151 device with CWSR")
    for path in (Path("/"), ASSETS, WEIGHTS):
        if not os.statvfs(path).f_flag & os.ST_RDONLY:
            raise RuntimeError("NF4 root, package and model mounts must be read-only")
    if json.loads((ASSETS / "identity.json").read_text(), object_pairs_hook=unique_fields) != IDENTITY:
        raise RuntimeError("Host-verified OCI identity does not match the pinned backend")
    if digest(WHEEL) != IDENTITY["sdk_wheel"] or digest(LOCK) != IDENTITY["weights_lock"]:
        raise RuntimeError("NF4 SDK wheel or weights lock has the wrong digest")
    entries = LOCK.read_text().splitlines()
    if len(entries) != 7:
        raise RuntimeError("NF4 model lock must contain all seven files")
    for entry in entries:
        match = re.fullmatch(r"([a-f0-9]{64})  ([A-Za-z0-9_.-]+)", entry)
        if not match or match[2] in (".", ".."):
            raise RuntimeError("Malformed NF4 model lock")
        path = WEIGHTS / match[2]
        if path.is_symlink() or not path.is_file() or digest(path) != match[1]:
            raise RuntimeError("NF4 model files failed verification")


def launch(key):
    code = """
import os, runpy, sys
key = os.environ.pop('HALO_NF4_ENGINE_KEY')
sys.argv.extend(('--api-key', key))
import openai
from openai.types.responses import ResponseFunctionShellToolCall
if openai.__version__ != '2.38.0' or not openai.__file__.startswith(os.environ['PYTHONPATH'] + '/'):
    raise RuntimeError('Unexpected OpenAI SDK')
runpy.run_module('sglang.launch_server', run_name='__main__', alter_sys=True)
"""
    command = ["/opt/sgl-venv/bin/python", "-c", code, "--model-path", str(WEIGHTS), "--tokenizer-path", str(WEIGHTS),
               "--served-model-name", MODEL, "--quantization", "bitsandbytes", "--load-format", "bitsandbytes",
               "--dtype", "bfloat16", "--host", "127.0.0.1", "--port", "30000", "--attention-backend", "triton",
               "--disable-custom-all-reduce", "--grammar-backend", "xgrammar", "--tool-call-parser", "qwen3_coder",
               "--reasoning-parser", "qwen3", "--default-chat-template-kwargs", '{"enable_thinking":false}',
               "--enable-multimodal", "--cuda-graph-backend-decode", "disabled", "--cuda-graph-backend-prefill",
               "disabled", "--disable-radix-cache", "--context-length", "8192", "--chunked-prefill-size", "2048",
               "--max-running-requests", "1", "--max-total-tokens", "10240", "--mem-fraction-static", "0.42"]
    env = {
        "PATH": "/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/opt/sgl-venv/bin:/usr/local/bin:/usr/bin:/bin",
        "ROCM_HOME": "/opt/rocm", "ROCM_PATH": "/opt/rocm", "HIP_PATH": "/opt/rocm",
        "LD_LIBRARY_PATH": "/opt/rocm/lib:/opt/rocm/lib64", "PYTHONPATH": str(WHEEL), "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": "/tmp", "HF_HOME": "/tmp/huggingface", "XDG_CACHE_HOME": "/tmp/cache", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "TRITON_CACHE_DIR": "/run/jit/triton", "AITER_JIT_DIR": "/run/jit/aiter",
        "SGLANG_JIT_CACHE_DIR": "/run/jit/sglang", "TVM_FFI_CACHE_DIR": "/run/jit/tvm",
        "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor", "PYTORCH_ROCM_ARCH": "gfx1151", "HIP_VISIBLE_DEVICES": "0",
        "SGLANG_USE_AITER": "0", "SGLANG_EMPTY_CACHE_INTERVAL": "0", "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0",
        "HSA_ENABLE_DXG_DETECTION": "0", "OMP_NUM_THREADS": "2", "HALO_NF4_ENGINE_KEY": key,
    }
    return command, env


def main():
    os.umask(0o077)
    if len(sys.argv) != 1 or os.getpid() != 1 or os.geteuid() == 0:
        raise RuntimeError("Use the isolated pinned container as non-root PID 1")
    if sorted(os.listdir("/sys/class/net")) != ["lo"]:
        raise RuntimeError("NF4 supervisor requires an isolated network namespace")
    validate_assets()
    exit_requested = Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: exit_requested.set())
    connection = lambda timeout: http.client.HTTPConnection("127.0.0.1", 30000, timeout=timeout)
    with Supervisor(ROOT, Engine(launch, connection)):
        exit_requested.wait()


if __name__ == "__main__":
    try:
        main()
    except CONTROL_ERRORS as error:
        print(f"NF4 supervisor refused startup or shutdown: {type(error).__name__}", file=sys.stderr)
        sys.exit(1)
