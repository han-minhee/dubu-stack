#!/usr/bin/env python3
"""Keep an isolated native benchmark inside its thermal and power envelope."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import subprocess
from threading import Event
import time


DEFAULT_WATTS = 65
EMERGENCY_MILLIDEGREES = 90000


def strix_device():
    devices = [render / "device" for render in Path("/sys/class/drm").glob("renderD*")
               if (render / "device/vendor").read_text().strip() == "0x1002"]
    if len(devices) != 1:
        raise ValueError("thermal control requires exactly one AMD render device")
    return devices[0]


def write_sysfs(path, value):
    subprocess.run(["sudo", "-n", "tee", str(path)], input=f"{value}\n", text=True,
                   stdout=subprocess.DEVNULL, timeout=5, check=True)
    if path.read_text().strip() != str(value):
        raise RuntimeError(f"{path.name}: the requested limit did not take effect")


class Governor:
    """Reduce task CPU quota and GPU DPM before reaching the hard temperature limit."""

    def __init__(self, device, *, watts=DEFAULT_WATTS, set_cpu_limited=None, set_paused=None, manage_device=True, write=write_sysfs,
                 host_sensors=Path("/sys/class/hwmon")):
        if type(watts) is not int or watts <= 0:
            raise ValueError("expected a positive power target in watts")
        self.target = watts * 1_000_000
        self.set_cpu_limited = set_cpu_limited
        self.set_paused = set_paused
        self.manage_device = manage_device
        self.write = write
        self.mode = device / "power_dpm_force_performance_level"
        gpu, = (directory for directory in (device / "hwmon").glob("hwmon*")
                if (directory / "name").read_text().strip() == "amdgpu")
        self.power = gpu / "power1_input"
        self.cap = gpu / "power1_cap"
        self.temperatures = [gpu / "temp1_input", *(d / "temp1_input" for d in host_sensors.glob("hwmon*")
                             if (d / "name").read_text().strip() in ("k10temp", "zenpower"))]
        self.original_mode = None
        self.original_cap = None
        self.limited = False
        self.paused = False
        self.cool_samples = 0
        self.over_power_samples = 0
        self.cap_changed = False

    def __enter__(self):
        if self.manage_device and self.mode.is_file() and self.mode.read_text().strip() == "auto":
            self.original_mode = "auto"
        bounds = tuple(self.cap.with_name(f"power1_cap_{side}") for side in ("min", "max"))
        if self.manage_device and self.cap.is_file() and all(path.is_file() for path in bounds):
            old = int(self.cap.read_text())
            lower, upper = (int(path.read_text()) for path in bounds)
            if lower <= self.target <= upper and self.target < old:
                self.original_cap = old
                try:
                    self.write(self.cap, self.target)
                    self.cap_changed = True
                except (OSError, RuntimeError, subprocess.SubprocessError):
                    self.__exit__(None, None, None)
                    raise
        return self

    def set_limited(self, limited):
        if limited:
            self.limited = True
        try:
            if self.set_cpu_limited:
                self.set_cpu_limited(limited)
        finally:
            if self.original_mode:
                self.write(self.mode, "low" if limited else self.original_mode)
        self.limited = limited

    def sample(self):
        temp = max(int(path.read_text()) for path in self.temperatures)
        power = int(self.power.read_text()) if self.power.is_file() else None
        over_power = power is not None and power >= self.target
        self.over_power_samples = self.over_power_samples + 1 if over_power else 0
        hot = temp >= 82000 or over_power
        cool = temp <= 76000 and (power is None or power <= self.target * 9 // 10)
        self.cool_samples = self.cool_samples + 1 if cool else 0
        if hot and not self.limited:
            self.set_limited(True)
        elif self.limited and self.cool_samples >= 10:
            self.set_limited(False)
        if self.set_paused:
            power_needs_pacing = not self.cap_changed and self.over_power_samples >= 4
            if not self.paused and self.limited and (temp >= 87000 or power_needs_pacing):
                self.paused = True
                self.set_paused(True)
            elif self.paused and temp <= 79000 and (power is None or power <= self.target * 9 // 10):
                self.set_paused(False)
                self.paused = False
        return {"millidegrees": temp, "power_microwatts": power, "target_microwatts": self.target,
                "hardware_cap": self.cap_changed, "dpm_low": self.limited and self.original_mode is not None,
                "cpu_limited": self.limited and self.set_cpu_limited is not None, "paused": self.paused,
                "emergency": temp >= EMERGENCY_MILLIDEGREES}

    def __exit__(self, exc_type, exc, traceback):
        try:
            try:
                if self.paused:
                    self.set_paused(False)
                    self.paused = False
            finally:
                if self.limited:
                    self.set_limited(False)
        finally:
            if self.original_cap is not None:
                self.write(self.cap, self.original_cap)


@contextmanager
def govern_process(process, log, *, watts=DEFAULT_WATTS, device=None):
    """Pace a native child and keep its thermal trace beside the workload receipt."""
    done = Event()
    state = {"limited_samples": 0, "paused_samples": 0, "emergency": False}

    def pause(paused):
        if process.poll() is None:
            process.send_signal(signal.SIGSTOP if paused else signal.SIGCONT)

    governor = Governor(device if device is not None else strix_device(), watts=watts, set_paused=pause)
    if len(governor.temperatures) < 2:
        raise ValueError("GPU and package thermal telemetry are required")

    def monitor():
        try:
            with governor, log.open("w", encoding="utf-8", buffering=1) as stream:
                while not done.is_set() and process.poll() is None:
                    sample = governor.sample()
                    print(json.dumps({"timestamp": time.time(), **sample}), file=stream)
                    state["limited_samples"] += sample["dpm_low"] or sample["cpu_limited"]
                    state["paused_samples"] += sample["paused"]
                    if sample["emergency"]:
                        state["emergency"] = True
                        break
                    done.wait(0.25)
        finally:
            if not done.is_set() and process.poll() is None:
                process.terminate()

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(monitor)
        try:
            yield state
        finally:
            done.set()
            pending.result()
