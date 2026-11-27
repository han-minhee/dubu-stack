"""Exercise the real private Unix supervisor and CPU-only child process trees."""

from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest


if sys.platform == "linux":
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "bin"))
    from nf4_supervisor import Engine, GIB, Memory, ProcessTree, Supervisor, children, metric
    from nf4 import MODEL, RESPONSES, Nf4Session, UnixHTTPConnection


BACKEND = """
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

pid_file = Path(os.environ['TEST_PIDS'])
mode = os.environ['TEST_MODE']
worker = subprocess.Popen([
    sys.executable, '-c',
    'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(90)',
], start_new_session=True)
pid_file.write_text(f'{os.getpid()} {worker.pid}')
if mode == 'startup-hang':
    signal.pause()
    sys.exit(1)

class Backend(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, document):
        body = json.dumps(document).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authenticated(self):
        return self.headers.get('Authorization') == 'Bearer ' + os.environ['TEST_KEY']

    def do_GET(self):
        if not self.authenticated():
            self.send_error(401)
        elif self.path == '/health':
            self.send_json({})
        elif self.path == '/v1/models':
            model = 'wrong' if mode == 'wrong-model' else os.environ['TEST_MODEL']
            self.send_json({'data': [{'id': model}]})
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.authenticated():
            self.send_error(401)
            return
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if not body.get('stream'):
            self.send_json({'model': body['model'], 'store': body['store']})
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        self.wfile.write(b'data: first\\n\\n')
        self.wfile.flush()
        deadline = time.monotonic() + 5
        while not pid_file.with_suffix('.stream').is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.wfile.write(b'data: [DONE]\\n\\n')

ThreadingHTTPServer(('127.0.0.1', int(os.environ['TEST_PORT'])), Backend).serve_forever()
"""


def wait_for(test, timeout=6):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if test():
            return True
        time.sleep(0.02)
    return False


if sys.platform == "linux":
    class FastTree(ProcessTree):
        def stop(self):
            super().stop(graceful=0.15, hard=1.0)


    class FastEngine(Engine):
        def stop(self):
            super().stop(drain_timeout=0.15)


@unittest.skipUnless(sys.platform == "linux", "requires Linux processes and Unix sockets")
class SupervisorTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.pid_file = self.directory / "test-pids"
        self.mode = "ordinary"
        self.memory = Memory(116 * GIB, 112 * GIB, GIB, 2)
        with closing(socket.socket()) as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.tree = FastTree()
        self.addCleanup(self.tree.stop)
        self.engine = FastEngine(
            self.launch, lambda timeout: http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout),
            lambda: self.memory, self.tree,
        )

    def launch(self, key):
        return [sys.executable, "-B", "-c", BACKEND], {
            "TEST_KEY": key, "TEST_MODEL": MODEL, "TEST_MODE": self.mode,
            "TEST_PORT": str(self.port), "TEST_PIDS": str(self.pid_file),
        }

    def session(self):
        return closing(Nf4Session(self.directory))

    def pids(self):
        return [int(pid) for pid in self.pid_file.read_text().split()]

    def gone(self, pids):
        return all(not Path(f"/proc/{pid}").exists() for pid in pids)

    def post(self, connection, session, **body):
        connection.request("POST", RESPONSES, json.dumps({"model": MODEL, "input": "Say hello", **body}),
                           {"Authorization": "Bearer " + session.key})
        return connection.getresponse()

    def test_exclusive_claim_stop_reaps_detached_tree_and_allows_restart(self):
        with Supervisor(self.directory, self.engine):
            with self.assertRaises(BlockingIOError):
                with Supervisor(self.directory, self.engine):
                    self.fail("Started a second supervisor")
            with self.session() as session:
                self.assertEqual(session.status(), "idle")
                with self.assertRaises(RuntimeError):
                    with self.session():
                        self.fail("Claimed an active session")
                session.load()
                pids = self.pids()
                self.assertTrue(all(Path(f"/proc/{pid}").exists() for pid in pids))
                self.assertNotEqual(os.getpgid(pids[0]), os.getpgid(pids[1]))
                with closing(UnixHTTPConnection(self.directory)) as connection:
                    connection.request("POST", RESPONSES, b"{}", {"Authorization": "Bearer wrong"})
                    self.assertEqual(connection.getresponse().status, 401)
                with closing(UnixHTTPConnection(self.directory)) as connection:
                    result = self.post(connection, session)
                    self.assertEqual(result.status, 200)
                    self.assertEqual(json.load(result), {"model": MODEL, "store": False})
                with closing(UnixHTTPConnection(self.directory)) as connection:
                    self.assertEqual(self.post(connection, session, store=True).status, 400)
                session.unload()
                self.assertEqual(session.status(), "idle")
                self.assertTrue(self.gone(pids))
            self.assertTrue(wait_for(lambda: not self.engine.tree.alive()))
        self.assertTrue((self.directory / "supervisor.lock").is_file())
        self.assertFalse((self.directory / "control.sock").exists())
        with Supervisor(self.directory, self.engine), self.session() as session:
            session.load()
            self.assertEqual(session.status(), "ready")
            session.unload()
            self.assertTrue(self.gone(self.pids()))

    def test_stale_socket_blocks_start_and_is_preserved(self):
        path = self.directory / "control.sock"
        with closing(socket.socket(socket.AF_UNIX)) as stale:
            stale.bind(str(path))
        inode = path.stat().st_ino
        with self.assertRaisesRegex(RuntimeError, "Stale NF4 socket"):
            with Supervisor(self.directory, self.engine):
                self.fail("Reused a stale socket")
        self.assertEqual(path.stat().st_ino, inode)
        self.assertEqual(children(self.tree.owner), [])

    def test_wrong_model_is_cleaned_and_remains_idle(self):
        self.mode = "wrong-model"
        with Supervisor(self.directory, self.engine), self.session() as session:
            with self.assertRaisesRegex(RuntimeError, "startup"):
                session.load()
            self.assertTrue(self.gone(self.pids()))
            self.assertEqual(session.status(), "idle")

    def test_owner_loss_during_start_reaps_detached_child_before_reclaim(self):
        self.mode = "startup-hang"
        with Supervisor(self.directory, self.engine) as supervisor, self.session() as session:
            errors = []

            def activate():
                try:
                    session.load()
                except (OSError, RuntimeError) as error:
                    errors.append(error)

            starter = Thread(target=activate)
            starter.start()
            self.assertTrue(wait_for(self.pid_file.is_file))
            pids = self.pids()
            session.close()
            starter.join(3)
            self.assertFalse(starter.is_alive())
            self.assertTrue(errors)
            self.assertTrue(wait_for(lambda: supervisor.lease.owner is None))
            self.assertTrue(self.gone(pids))
            with self.session() as replacement:
                self.assertEqual(replacement.status(), "idle")

    def test_crashed_leader_leaves_no_orphan_before_reclaim(self):
        with Supervisor(self.directory, self.engine) as supervisor, self.session() as session:
            session.load()
            pids = self.pids()
            os.kill(pids[0], signal.SIGKILL)
            self.assertTrue(wait_for(lambda: not self.tree.alive()))
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                session.status()
            self.assertTrue(wait_for(lambda: supervisor.lease.owner is None))
            self.assertTrue(self.gone(pids))
            with self.session() as replacement:
                self.assertEqual(replacement.status(), "idle")

    def test_reader_drains_before_tree_stop(self):
        with Supervisor(self.directory, self.engine) as supervisor, self.session() as session:
            session.load()
            pids = self.pids()
            with closing(UnixHTTPConnection(self.directory)) as connection:
                result = self.post(connection, session, stream=True)
                self.assertEqual(result.readline(), b"data: first\n")
                stopper = Thread(target=session.unload)
                stopper.start()
                self.assertTrue(wait_for(lambda: not supervisor.lease.ready))
                self.assertFalse(self.gone(pids))
                with closing(UnixHTTPConnection(self.directory)) as competing:
                    self.assertEqual(self.post(competing, session).status, 503)
                self.pid_file.with_suffix(".stream").touch()
                self.assertIn(b"[DONE]", result.read())
                stopper.join(3)
                self.assertFalse(stopper.is_alive())
            self.assertEqual(session.status(), "idle")
            self.assertTrue(self.gone(pids))

    def test_low_memory_and_missing_numeric_metric_fail_closed(self):
        self.memory = Memory(99 * GIB, 112 * GIB, 0, 2)
        metric_file = self.directory / "numeric"
        metric_file.write_text("MemAvailable: invalid kB\n")
        with self.assertRaisesRegex(RuntimeError, "malformed memory metric"):
            metric(metric_file, "MemAvailable", r"\s+kB")
        with Supervisor(self.directory, self.engine), self.session() as session:
            with self.assertRaisesRegex(RuntimeError, "startup"):
                session.load()
            self.assertEqual(session.status(), "idle")
            self.assertFalse(self.pid_file.exists())

    def test_dirty_gtt_release_fences_new_owner(self):
        with self.assertRaisesRegex(RuntimeError, "prove clean supervisor shutdown"):
            with Supervisor(self.directory, self.engine) as supervisor, self.session() as session:
                session.load()
                pids = self.pids()
                self.memory = Memory(112 * GIB, 112 * GIB, 2 * GIB, 2)
                with self.assertRaisesRegex(RuntimeError, "incomplete"):
                    session.unload()
                self.assertTrue(wait_for(lambda: supervisor.lease.failed))
                self.assertTrue(self.gone(pids))
                with self.assertRaises(RuntimeError):
                    with self.session():
                        self.fail("Claimed a lease with unreadable cleanup")
        self.assertTrue((self.directory / "control.sock").exists())
