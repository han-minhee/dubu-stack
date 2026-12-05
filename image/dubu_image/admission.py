"""Unified-memory admission control, thermal gating, and LLM priority yielding."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable

GIB_BYTES = 1024**3
KIB_PER_GIB = 1024 * 1024

DEFAULT_MODEL_PEAK_GIB: dict[str, float] = {
    "krea-2-turbo-bf16": 36.0,
    "minimax-h3-image": 28.0,
    "wan2.2-ti2v-5b": 32.0,
}


@dataclass(frozen=True)
class AdmissionPolicy:
    reserve_gib: float = 16.0
    max_junction_c: float = 95.0
    llm_coord_file: Path | None = None
    llm_coord_stale_s: float = 30.0
    p2_aging_s: float = 30.0
    p3_aging_s: float = 90.0
    model_peak_gib: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MODEL_PEAK_GIB))


def _parse_meminfo_gib(path: Path) -> tuple[float | None, float | None]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None, None
    values: dict[str, float] = {}
    for line in text.splitlines():
        for key in ("MemTotal:", "MemAvailable:"):
            if line.startswith(key):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    values[key] = int(parts[1]) / KIB_PER_GIB
    return values.get("MemTotal:"), values.get("MemAvailable:")


def _read_amdgpu_gtt_and_temp(drm_root: Path) -> tuple[float | None, float | None, float | None]:
    gtt_total_gib: float | None = None
    gtt_used_gib: float | None = None
    junction_temp_c: float | None = None

    try:
        render_dirs = sorted(drm_root.glob("renderD*"))
    except OSError:
        return None, None, None

    for render in render_dirs:
        dev = render / "device"
        try:
            if (dev / "vendor").read_text(encoding="utf-8").strip() != "0x1002":
                continue
        except OSError:
            continue

        try:
            gtt_total_gib = int((dev / "mem_info_gtt_total").read_text(encoding="utf-8").strip()) / GIB_BYTES
            gtt_used_gib = int((dev / "mem_info_gtt_used").read_text(encoding="utf-8").strip()) / GIB_BYTES
        except (OSError, ValueError):
            pass

        try:
            for hwmon in sorted((dev / "hwmon").glob("hwmon*")):
                name_path = hwmon / "name"
                if name_path.is_file() and name_path.read_text(encoding="utf-8").strip() == "amdgpu":
                    for sensor in ("temp2_input", "temp1_input"):
                        sensor_path = hwmon / sensor
                        if sensor_path.is_file():
                            junction_temp_c = int(sensor_path.read_text(encoding="utf-8").strip()) / 1000.0
                            break
                    if junction_temp_c is not None:
                        break
        except (OSError, ValueError):
            pass
        break

    return gtt_total_gib, gtt_used_gib, junction_temp_c


class AdmissionGovernor:
    """Enforces unified-memory headroom, GPU thermal caps, and LLM priority yielding."""

    def __init__(
        self,
        policy: AdmissionPolicy | None = None,
        *,
        meminfo_path: Path = Path("/proc/meminfo"),
        drm_root: Path = Path("/sys/class/drm"),
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self.policy = policy or AdmissionPolicy()
        self.meminfo_path = meminfo_path
        self.drm_root = drm_root
        self.now_fn = now_fn

    def _read_llm_status(self) -> dict[str, Any] | None:
        coord = self.policy.llm_coord_file
        if coord is None:
            return None
        try:
            data = json.loads(coord.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        updated_ms = data.get("updated_at_ms")
        if isinstance(updated_ms, (int, float)):
            age_s = (self.now_fn() * 1000.0 - float(updated_ms)) / 1000.0
            if age_s > self.policy.llm_coord_stale_s:
                return None
        return data

    def sample(self) -> dict[str, Any]:
        mem_total, mem_available = _parse_meminfo_gib(self.meminfo_path)
        gtt_total, gtt_used, junction_temp_c = _read_amdgpu_gtt_and_temp(self.drm_root)
        llm_status = self._read_llm_status()
        usable_gib = (
            max(0.0, mem_total - self.policy.reserve_gib)
            if mem_total is not None
            else None
        )
        return {
            "mem_total_gib": round(mem_total, 2) if mem_total is not None else None,
            "mem_available_gib": round(mem_available, 2) if mem_available is not None else None,
            "usable_gib": round(usable_gib, 2) if usable_gib is not None else None,
            "gtt_total_gib": round(gtt_total, 2) if gtt_total is not None else None,
            "gtt_used_gib": round(gtt_used, 2) if gtt_used is not None else None,
            "junction_temp_c": round(junction_temp_c, 2) if junction_temp_c is not None else None,
            "llm_status": llm_status,
        }

    def check_admission(
        self,
        model_id: str,
        *,
        required_gib: float | None = None,
    ) -> tuple[bool, str, dict[str, Any]]:
        snap = self.sample()
        temp_c = snap["junction_temp_c"]
        if temp_c is not None and temp_c >= self.policy.max_junction_c:
            return False, "thermal_throttled", snap

        needed = (
            float(required_gib)
            if required_gib is not None
            else float(self.policy.model_peak_gib.get(model_id, 0.0))
        )
        mem_total = snap["mem_total_gib"]
        mem_avail = snap["mem_available_gib"]
        gtt_used = snap["gtt_used_gib"]

        if mem_total is not None and mem_avail is not None:
            usable = max(0.0, mem_total - self.policy.reserve_gib)
            if mem_avail < (self.policy.reserve_gib + needed):
                return False, "insufficient_headroom", snap
            if gtt_used is not None and (gtt_used + needed) > usable:
                return False, "insufficient_headroom", snap

        return True, "ok", snap

    def should_yield_to_llm(self, priority: str, waited_s: float) -> bool:
        llm_status = self._read_llm_status()
        if not llm_status:
            return False
        active = int(llm_status.get("active_generation_requests") or 0)
        if active <= 0:
            return False
        aging_limit = (
            self.policy.p2_aging_s
            if priority == "P2_image"
            else self.policy.p3_aging_s
        )
        return waited_s < aging_limit
