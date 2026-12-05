from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Thread
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
import bench_colocation


class BenchColocationTest(unittest.TestCase):
    def test_gate_evaluation_pass_and_failures(self) -> None:
        iso = {"tpot_ms": {"p95": 20.0, "p99": 25.0}}
        ok_col = {"tpot_ms": {"p95": 24.0, "p99": 35.0}}
        res = bench_colocation.evaluate_colocation_gate(iso, ok_col, {"pswpin": 0, "pswpout": 0, "oom_kill": 0})
        self.assertTrue(res["passed"])
        self.assertLessEqual(res["p99_tpot_ratio"], 1.60)

        slow_col = {"tpot_ms": {"p95": 25.0, "p99": 45.0}}
        res_slow = bench_colocation.evaluate_colocation_gate(iso, slow_col, {"pswpin": 0, "pswpout": 0, "oom_kill": 0})
        self.assertFalse(res_slow["passed"])

        res_swap = bench_colocation.evaluate_colocation_gate(iso, ok_col, {"pswpin": 1, "pswpout": 0, "oom_kill": 0})
        self.assertFalse(res_swap["passed"])

    def test_end_to_end_saturation_and_colocation_against_mock_servers(self) -> None:
        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args) -> None:
                return

            def do_GET(self) -> None:
                if self.path.startswith("/v1/media/jobs/"):
                    body = json.dumps({"job_id": "mj_1", "status": "SUCCEEDED"}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/v1/chat/completions":
                    chunk1 = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                    chunk2 = b'data: {"choices":[{"delta":{"content":"!"}}]}\n\ndata: [DONE]\n\n'
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(chunk1) + len(chunk2)))
                    self.end_headers()
                    self.wfile.write(chunk1)
                    self.wfile.flush()
                    time.sleep(0.02)
                    self.wfile.write(chunk2)
                    self.wfile.flush()
                    return
                if self.path == "/v1/media/jobs":
                    body = json.dumps({"job_id": "mj_1", "status": "QUEUED"}).encode()
                    self.send_response(202)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        endpoint = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                vmstat = Path(tmp) / "vmstat"
                vmstat.write_text("pswpin 0\npswpout 0\noom_kill 0\n", encoding="utf-8")
                report = bench_colocation.run_colocation_experiment(
                    endpoint,
                    "gemma-4-31b",
                    endpoint,
                    concurrency=2,
                    requests_per_phase=2,
                    vmstat_path=vmstat,
                )
                self.assertEqual(report["media_job"]["status"], "SUCCEEDED")
                self.assertTrue(report["gate"]["passed"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
