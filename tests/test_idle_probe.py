from __future__ import annotations

import unittest

from unsown_image.idle_probe import evaluate_node_snapshot, parse_meminfo_available_gib


class IdleProbeTest(unittest.TestCase):
    def test_parse_meminfo_and_evaluate_busy_vs_idle(self) -> None:
        meminfo = "MemTotal:       131072000 kB\nMemAvailable:   104857600 kB\n"
        avail = parse_meminfo_available_gib(meminfo)
        self.assertEqual(avail, 100.0)

        idle = evaluate_node_snapshot(
            "gpu-a.example.invalid",
            processes=["123 0.0 /usr/bin/systemd"],
            containers=[],
            mem_available_gib=avail,
            free_disk_gib=300.0,
            gpu_busy_percent=0,
        )
        self.assertTrue(idle["idle"])
        self.assertEqual(idle["reasons"], [])

        busy = evaluate_node_snapshot(
            "gpu-b.example.invalid",
            processes=["456 1.2 llama-server --port 8001"],
            containers=["example-inference (example/inference:latest)"],
            mem_available_gib=12.0,
            free_disk_gib=50.0,
            gpu_busy_percent=80,
        )
        self.assertFalse(busy["idle"])
        self.assertIn("active_processes:1", busy["reasons"])
        self.assertIn("active_containers:1", busy["reasons"])
        self.assertIn("gpu_busy_percent:80", busy["reasons"])
        self.assertIn("low_mem_available_gib:12.0", busy["reasons"])
        self.assertIn("low_free_disk_gib:50.0", busy["reasons"])


if __name__ == "__main__":
    unittest.main()
