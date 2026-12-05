import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from dubu_llm.evidence import bench_gfx1151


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

    def test_local_memory_budget_uses_gtt_and_physical_ram(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            used = root / "mem_info_gtt_used"
            total = root / "mem_info_gtt_total"
            meminfo = root / "meminfo"
            mib = 1024**2
            total.write_text(str(160 * 1024 * mib))
            used.write_text(str(10 * 1024 * mib))
            meminfo.write_text("MemAvailable: 188743680 kB\n")
            budget = bench_gfx1151.local_memory_budget({used}, meminfo)
            self.assertEqual(budget["reserve_bytes"], 16 * 1024 * mib)
            self.assertEqual(budget["admissible_bytes"], 134 * 1024 * mib)
            meminfo.write_text("MemAvailable: 1048576 kB\nSwapFree: 999999999 kB\n")
            self.assertEqual(bench_gfx1151.local_memory_budget({used}, meminfo)["admissible_bytes"], 0)
            total.unlink()
            self.assertIsNone(bench_gfx1151.local_memory_budget({used}, meminfo))

    def test_tuning_keeps_historical_and_new_arms_selectable(self):
        self.assertEqual(bench_gfx1151.tuning_env(["GGML_HIP_HALO_MMQ_FEW_MIN=4",
                                                   "GGML_HIP_HALO_Q4_K_KSPLIT=2",
                                                   "GGML_HIP_HALO_MMVQ_ROW_WAVES=4"]),
                         {"GGML_HIP_HALO_MMQ_FEW_MIN": "4", "GGML_HIP_HALO_Q4_K_KSPLIT": "2",
                          "GGML_HIP_HALO_MMVQ_ROW_WAVES": "4"})
        with self.assertRaisesRegex(ValueError, "GGML_HIP_HALO_DENSE_MMVQ_MAX"):
            bench_gfx1151.tuning_env(["GGML_HIP_HALO_DENSE_MMVQ_MAX=13"])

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

    def test_paired_quantizations_use_their_own_weights_and_record_the_size_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old, new, bench, hip = (root / name for name in ("old.gguf", "new.gguf", "llama-bench", "libggml-hip.so"))
            for path, raw in zip((old, new, bench, hip), (b"old-weights", b"new-one", b"bench", b"hip"), strict=True):
                path.write_bytes(raw)
            args = SimpleNamespace(baseline=bench, candidate=bench, model=old, candidate_model=new, model_id="test",
                                   weight_sha256=[bench_gfx1151.file_hash(old)],
                                   candidate_weight_sha256=[bench_gfx1151.file_hash(new)], output=root / "result",
                                   admitted_depth=0, depths=[0], prompts=[512], tokens=64, embeddings=False,
                                   rpc=None, tensor_split=None, transport="local", estimated_local_mib=None,
                                   baseline_env=[], candidate_env=[], ubatch=256, candidate_ubatch=None,
                                   cache="q4_0", lazy="off", batch=2048, timeout=60)
            linkage = SimpleNamespace(returncode=0, stdout=f"libggml-hip.so => {hip.as_posix()}")
            probe = SimpleNamespace(returncode=0, stdout="gfx1151\nROCm0: Radeon (114688 MiB, 114688 MiB free)")
            with (patch.object(bench_gfx1151.platform, "system", return_value="Linux"),
                  patch.object(bench_gfx1151.platform, "machine", return_value="x86_64"),
                  patch.object(bench_gfx1151.platform, "release", return_value="fixture-kernel"),
                  patch.object(bench_gfx1151, "rocm_version", return_value="10.1"),
                  patch.object(bench_gfx1151.subprocess, "run", side_effect=[linkage, probe, linkage, probe]),
                  patch.object(bench_gfx1151, "run_once", return_value={"returncode": 0, "vmstat_delta": {}}) as runs,
                  patch.object(bench_gfx1151, "read_cells", return_value=({(0, 512, 0): 100, (0, 0, 64): 15}, {}))):
                bench_gfx1151.run(args)
            result = json.loads((args.output / "receipt.json").read_text())
            self.assertEqual(result["weights"][0]["file"], "old.gguf")
            self.assertEqual(result["candidate_weights"][0]["file"], "new.gguf")
            self.assertAlmostEqual(result["weight_bytes_change_pct"], 100 * (7 / 11 - 1))
            first_pair = [call.args[0] for call in runs.call_args_list[:2]]
            self.assertEqual([cmd[cmd.index("-m") + 1] for cmd in first_pair], [str(old), str(new)])
            self.assertTrue(all(cmd[cmd.index("-ctk") + 1] == "q4_0" for cmd in first_pair))

    def test_rocm_version_probes_10_2_then_10_1(self):
        not_found = SimpleNamespace(returncode=1, stdout="")
        found_102 = SimpleNamespace(returncode=0, stdout="10.2.0-2\n")
        found_101 = SimpleNamespace(returncode=0, stdout="10.1.0-3\n")
        with (patch.object(bench_gfx1151.Path, "is_file", return_value=False),
              patch.object(bench_gfx1151.shutil, "which", return_value="/usr/bin/dpkg-query"),
              patch.object(bench_gfx1151.subprocess, "run", side_effect=[found_102])):
            self.assertEqual(bench_gfx1151.rocm_version(), "10.2.0-2")
        with (patch.object(bench_gfx1151.Path, "is_file", return_value=False),
              patch.object(bench_gfx1151.shutil, "which", return_value="/usr/bin/dpkg-query"),
              patch.object(bench_gfx1151.subprocess, "run", side_effect=[not_found, found_101])):
            self.assertEqual(bench_gfx1151.rocm_version(), "10.1.0-3")

    def test_energy_and_junction_temp_readers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rapl = root / "energy_uj"
            rapl.write_text("12500000\n")
            hwmon = root / "drm/card0/device/hwmon/hwmon3"
            hwmon.mkdir(parents=True)
            (hwmon / "name").write_text("amdgpu\n")
            (hwmon / "energy1_input").write_text("4500000\n")
            (hwmon / "temp2_input").write_text("83500\n")

            energy = bench_gfx1151.read_energy_uj(rapl_path=rapl, drm_root=root / "drm")
            self.assertEqual(energy, {"cpu_uj": 12500000, "gpu_uj": 4500000})
            self.assertAlmostEqual(bench_gfx1151.read_junction_temp_c(drm_root=root / "drm"), 83.5)

            delta = bench_gfx1151._energy_delta_joules(
                {"cpu_uj": 10_000_000, "gpu_uj": 2_000_000},
                energy,
            )
            self.assertAlmostEqual(delta, 5.0)
