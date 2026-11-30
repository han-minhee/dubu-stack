from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from bin.strix_thermal import Governor, PACKAGE_FIELDS, package_limits


class ThermalGovernorTest(unittest.TestCase):
    def test_uses_power_and_temperature_to_limit_then_restores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gpu = root / "hwmon/hwmon0"
            gpu.mkdir(parents=True)
            (gpu / "name").write_text("amdgpu")
            mode = root / "power_dpm_force_performance_level"
            mode.write_text("auto")
            temp, power = gpu / "temp1_input", gpu / "power1_input"
            temp.write_text("70000")
            power.write_text("66000000")
            cpu = []
            pauses = []

            def write(path, value):
                path.write_text(str(value))

            with Governor(root, write=write, set_cpu_limited=cpu.append,
                          set_paused=pauses.append, host_sensors=root / "other") as governor:
                hot = governor.sample()
                self.assertTrue(hot["dpm_low"])
                self.assertFalse(hot["hardware_cap"])
                self.assertEqual(mode.read_text(), "low")
                power.write_text("50000000")
                for _ in range(9):
                    self.assertTrue(governor.sample()["cpu_limited"])
                self.assertFalse(governor.sample()["cpu_limited"])
                temp.write_text("87000")
                self.assertTrue(governor.sample()["paused"])
                self.assertEqual(mode.read_text(), "low")
                temp.write_text("79000")
                self.assertFalse(governor.sample()["paused"])
                self.assertEqual(mode.read_text(), "low")
                temp.write_text("76000")
                power.write_text("67000000")
                for _ in range(3):
                    self.assertFalse(governor.sample()["paused"])
                self.assertTrue(governor.sample()["paused"])
                power.write_text("59000000")
                self.assertTrue(governor.sample()["paused"])
                power.write_text("58000000")
                self.assertFalse(governor.sample()["paused"])
            self.assertEqual(mode.read_text(), "auto")
            self.assertEqual(cpu, [True, False, True, False])
            self.assertEqual(pauses, [True, False, True, False])

    def test_hardware_cap_is_restored_on_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gpu = root / "hwmon/hwmon0"
            gpu.mkdir(parents=True)
            for key, value in {"name": "amdgpu", "power1_cap": 100_000_000,
                               "power1_cap_min": 40_000_000, "power1_cap_max": 120_000_000,
                               "temp1_input": 75000}.items():
                (gpu / key).write_text(str(value))
            cap = gpu / "power1_cap"
            with self.assertRaisesRegex(RuntimeError, "request failed"):
                with Governor(root, write=lambda path, value: path.write_text(str(value)),
                              host_sensors=root / "other") as governor:
                    self.assertTrue(governor.sample()["hardware_cap"])
                    self.assertEqual(int(cap.read_text()), 65_000_000)
                    raise RuntimeError("request failed")
            self.assertEqual(int(cap.read_text()), 100_000_000)

    def test_package_caps_preserve_stricter_limits_and_restore_on_failure(self):
        original = {"stapm-limit": 80_000, "fast-limit": 45_000, "slow-limit": 75_000, "tctl-temp": 90}
        applied = {"stapm-limit": 55_000, "fast-limit": 45_000, "slow-limit": 55_000, "tctl-temp": 82}
        for failure in ("workload", "write"):
            with self.subTest(failure=failure):
                limits = original.copy()

                def firmware(args, **_):
                    if args[-1] == "--info":
                        report = ["CPU Family: Strix Halo", *(f"| {label} | {limits[option] / scale:.3f} | {option} |"
                                  for label, option, scale in PACKAGE_FIELDS)]
                        return subprocess.CompletedProcess(args, 0, stdout="\n".join(report))
                    for assignment in args[3:]:
                        key, value = assignment.removeprefix("--").split("=")
                        limits[key] = int(value)
                        if failure == "write" and limits[key] != original[key]:
                            raise subprocess.CalledProcessError(1, args)
                    return subprocess.CompletedProcess(args, 0)

                error = RuntimeError if failure == "workload" else subprocess.CalledProcessError
                message = "workload failed" if failure == "workload" else "returned non-zero"
                with patch("bin.strix_thermal.subprocess.run", side_effect=firmware), self.assertRaisesRegex(error, message):
                    with package_limits(Path(__file__), watts=55, tctl=82) as receipt:
                        self.assertEqual(receipt, {"before": original, "applied": applied})
                        self.assertEqual(limits, applied)
                        raise RuntimeError("workload failed")
                self.assertEqual(limits, original)
