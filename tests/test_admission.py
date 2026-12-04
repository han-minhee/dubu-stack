from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from unsown_image.admission import AdmissionGovernor, AdmissionPolicy


class AdmissionTest(unittest.TestCase):
    def _write_host_fixtures(
        self,
        root: Path,
        *,
        mem_total_gib: int,
        mem_avail_gib: int,
        gtt_total_gib: int,
        gtt_used_gib: int,
        temp_c: float,
    ) -> tuple[Path, Path]:
        meminfo = root / "meminfo"
        kib = 1024 * 1024
        meminfo.write_text(
            f"MemTotal:       {mem_total_gib * kib} kB\n"
            f"MemAvailable:   {mem_avail_gib * kib} kB\n",
            encoding="utf-8",
        )
        drm = root / "drm"
        dev = drm / "renderD128/device"
        hwmon = dev / "hwmon/hwmon1"
        hwmon.mkdir(parents=True, exist_ok=True)
        (dev / "vendor").write_text("0x1002\n", encoding="utf-8")
        gib = 1024**3
        (dev / "mem_info_gtt_total").write_text(f"{gtt_total_gib * gib}\n", encoding="utf-8")
        (dev / "mem_info_gtt_used").write_text(f"{gtt_used_gib * gib}\n", encoding="utf-8")
        (hwmon / "name").write_text("amdgpu\n", encoding="utf-8")
        (hwmon / "temp2_input").write_text(f"{int(temp_c * 1000)}\n", encoding="utf-8")
        return meminfo, drm

    def test_memory_and_thermal_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meminfo, drm = self._write_host_fixtures(
                root,
                mem_total_gib=128,
                mem_avail_gib=64,
                gtt_total_gib=112,
                gtt_used_gib=52,
                temp_c=74.0,
            )
            gov = AdmissionGovernor(
                AdmissionPolicy(reserve_gib=16.0, max_junction_c=95.0),
                meminfo_path=meminfo,
                drm_root=drm,
            )
            ok, reason, snap = gov.check_admission("krea-2-turbo-bf16")
            self.assertTrue(ok)
            self.assertEqual(reason, "ok")
            self.assertEqual(snap["usable_gib"], 112.0)

            meminfo, drm = self._write_host_fixtures(
                root,
                mem_total_gib=128,
                mem_avail_gib=35,
                gtt_total_gib=112,
                gtt_used_gib=85,
                temp_c=74.0,
            )
            gov_oom = AdmissionGovernor(meminfo_path=meminfo, drm_root=drm)
            ok, reason, _ = gov_oom.check_admission("krea-2-turbo-bf16")
            self.assertFalse(ok)
            self.assertEqual(reason, "insufficient_headroom")

            meminfo, drm = self._write_host_fixtures(
                root,
                mem_total_gib=128,
                mem_avail_gib=100,
                gtt_total_gib=112,
                gtt_used_gib=10,
                temp_c=95.5,
            )
            gov_hot = AdmissionGovernor(meminfo_path=meminfo, drm_root=drm)
            ok, reason, _ = gov_hot.check_admission("krea-2-turbo-bf16")
            self.assertFalse(ok)
            self.assertEqual(reason, "thermal_throttled")

    def test_llm_priority_yielding_with_bounded_aging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coord = root / "llm-coord.json"
            now_s = 1_700_000_000.0
            coord.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "service": "unsown-llm",
                        "active_generation_requests": 1,
                        "updated_at_ms": int((now_s - 2.0) * 1000),
                    }
                ),
                encoding="utf-8",
            )
            gov = AdmissionGovernor(
                AdmissionPolicy(llm_coord_file=coord, p2_aging_s=30.0, p3_aging_s=90.0),
                meminfo_path=root / "missing-meminfo",
                drm_root=root / "missing-drm",
                now_fn=lambda: now_s,
            )
            self.assertTrue(gov.should_yield_to_llm("P2_image", waited_s=5.0))
            self.assertFalse(gov.should_yield_to_llm("P2_image", waited_s=31.0))
            self.assertTrue(gov.should_yield_to_llm("P3_video", waited_s=45.0))
            self.assertFalse(gov.should_yield_to_llm("P3_video", waited_s=91.0))

            # Stale coordination file does not block media jobs.
            coord.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "service": "unsown-llm",
                        "active_generation_requests": 2,
                        "updated_at_ms": int((now_s - 60.0) * 1000),
                    }
                ),
                encoding="utf-8",
            )
            self.assertFalse(gov.should_yield_to_llm("P2_image", waited_s=0.0))


if __name__ == "__main__":
    unittest.main()
