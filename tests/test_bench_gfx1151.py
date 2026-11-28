import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
import bench_gfx1151


class Gfx1151BenchmarkTest(unittest.TestCase):
    def test_compares_paired_changes(self):
        cell = (4096, 0, 128)
        pairs = [({cell: speed}, {cell: speed * 1.125}) for speed in (10, 12, 20, 8, 18, 15, 11)]
        (result,) = bench_gfx1151.compare(pairs)
        self.assertAlmostEqual(result["median_change_pct"], 12.5)
        self.assertEqual(result["paired_95pct_ci"], [12.5, 12.5])

    def test_partial_offload_and_incomplete_cells_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "bench"
            log.with_suffix(".jsonl").write_text(json.dumps({
                "n_depth": 0, "n_prompt": 512, "n_gen": 0, "avg_ts": 20,
                "build_commit": "abcdef", "build_number": 123, "gpu_info": "Radeon",
            }))
            log.with_suffix(".log").write_text("load_tensors: offloaded 9/10 layers to GPU\n")
            with self.assertRaisesRegex(ValueError, "placement"):
                bench_gfx1151.read_cells(log, {(0, 512, 0)})
            log.with_suffix(".log").write_text("load_tensors: offloaded 10/10 layers to GPU\n")
            with self.assertRaisesRegex(ValueError, "requested cells"):
                bench_gfx1151.read_cells(log, {(0, 512, 0), (0, 0, 128)})
            cells, identity = bench_gfx1151.read_cells(log, {(0, 512, 0)})
            self.assertEqual(cells, {(0, 512, 0): 20.0})
            self.assertEqual(identity["commit"], "abcdef")

    def test_requires_ordered_shard_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / "weights-00001-of-00002.gguf"
            second = first.with_name("weights-00002-of-00002.gguf")
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            hashes = [bench_gfx1151.file_hash(path) for path in (first, second)]
            self.assertEqual([item["file"] for item in bench_gfx1151.weights(first, hashes)],
                             [first.name, second.name])
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                bench_gfx1151.weights(first, hashes[::-1])
            with self.assertRaisesRegex(ValueError, "first GGUF shard"):
                bench_gfx1151.weights(second, hashes)
