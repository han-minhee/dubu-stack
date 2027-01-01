//! Cross-platform live power, energy, thermal, and AC/battery telemetry.
//!
//! Uses lightweight OS sysfs/command probes with safe `None` fallbacks and zero
//! extra crate dependencies. Supports counter-based energy deltas (`energy_uj`)
//! and trapezoidal integration over instantaneous watt readings.

use std::time::Instant;

use serde::{Deserialize, Serialize};

/// Instantaneous power, energy, thermal, and power-source snapshot for the host.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PowerTelemetrySnapshot {
    pub package_watts: Option<f64>,
    pub gpu_watts: Option<f64>,
    pub npu_watts: Option<f64>,
    pub cpu_watts: Option<f64>,
    pub energy_uj: Option<u64>,
    pub energy_max_uj: Option<u64>,
    pub junction_temp_c: Option<f32>,
    pub thermal_throttled: bool,
    pub on_battery: Option<bool>,
    pub source: String,
}

impl PowerTelemetrySnapshot {
    /// Best single scalar representing active power draw in Watts.
    pub fn effective_watts(&self) -> Option<f64> {
        self.package_watts
            .or(self.gpu_watts)
            .or(self.cpu_watts)
            .or(self.npu_watts)
            .filter(|w| w.is_finite() && *w > 0.0)
    }

    /// True when the system should favor power-efficient Pareto operating points automatically.
    pub fn should_favor_efficiency(&self) -> bool {
        self.on_battery == Some(true) || self.thermal_throttled
    }
}

/// Completed energy measurement produced by [`EnergyMeter::finish`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EnergyMeasurement {
    pub elapsed_s: f64,
    pub avg_watts: Option<f64>,
    pub total_joules: Option<f64>,
    pub peak_temp_c: Option<f32>,
    pub on_battery: Option<bool>,
    pub thermal_throttled: bool,
    pub source: String,
}

impl EnergyMeasurement {
    /// Energy per item (token/op) in Joules, if total energy was measured.
    pub fn joules_per_item(&self, items: u64) -> Option<f64> {
        let j = self.total_joules?;
        (items > 0 && j.is_finite() && j >= 0.0).then_some(j / items as f64)
    }

    /// Throughput per Watt (`items / s / W`), if average power was measured.
    pub fn items_per_sec_per_watt(&self, items: u64) -> Option<f64> {
        let w = self.avg_watts?;
        (items > 0 && self.elapsed_s > 0.0 && w.is_finite() && w > 0.0)
            .then_some((items as f64 / self.elapsed_s) / w)
    }
}

/// Parse a Linux hwmon microwatt file (e.g. `power1_average` / `power1_input`) into Watts.
pub fn parse_microwatts(raw: &str) -> Option<f64> {
    let uw = raw.trim().parse::<u64>().ok()?;
    let w = uw as f64 * 1e-6;
    (w.is_finite() && (0.0..5000.0).contains(&w)).then_some(w)
}

/// Parse a Linux hwmon millidegree Celsius file (`temp*_input`) into Celsius.
pub fn parse_millidegrees_c(raw: &str) -> Option<f32> {
    let mc = raw.trim().parse::<i64>().ok()?;
    let c = mc as f32 * 1e-3;
    (c.is_finite() && c > -40.0 && c < 200.0).then_some(c)
}

/// Parse a Linux powercap energy counter (`energy_uj`).
pub fn parse_energy_uj(raw: &str) -> Option<u64> {
    raw.trim().parse::<u64>().ok()
}

/// Compute energy delta in microjoules handling optional 32-bit/64-bit wraparound.
pub fn energy_delta_uj(start_uj: u64, end_uj: u64, max_range_uj: Option<u64>) -> Option<u64> {
    if end_uj >= start_uj {
        Some(end_uj - start_uj)
    } else {
        let max_r = max_range_uj?;
        if max_r >= start_uj {
            Some((max_r - start_uj).saturating_add(end_uj))
        } else {
            None
        }
    }
}

/// Sample power, energy, thermal, and AC/battery telemetry using platform OS interfaces.
pub fn sample_power_telemetry() -> PowerTelemetrySnapshot {
    #[cfg(target_os = "linux")]
    {
        linux::sample()
    }
    #[cfg(target_os = "macos")]
    {
        macos::sample()
    }
    #[cfg(target_os = "windows")]
    {
        windows::sample()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        PowerTelemetrySnapshot {
            source: "unsupported".to_owned(),
            ..PowerTelemetrySnapshot::default()
        }
    }
}

/// Lightweight wall-clock + energy/power sampler bracketing an inference or benchmark region.
#[derive(Debug, Clone)]
pub struct EnergyMeter {
    start_instant: Instant,
    start_snap: PowerTelemetrySnapshot,
    samples: Vec<(f64, PowerTelemetrySnapshot)>,
    peak_temp_c: Option<f32>,
    thermal_throttled: bool,
}

impl EnergyMeter {
    /// Begin sampling from the current instant and OS telemetry snapshot.
    pub fn start() -> Self {
        let snap = sample_power_telemetry();
        let peak_temp_c = snap.junction_temp_c;
        let thermal_throttled = snap.thermal_throttled;
        Self {
            start_instant: Instant::now(),
            samples: vec![(0.0, snap.clone())],
            start_snap: snap,
            peak_temp_c,
            thermal_throttled,
        }
    }

    /// Record an intermediate sample for long-running regions.
    pub fn tick(&mut self) {
        let t = self.start_instant.elapsed().as_secs_f64();
        let snap = sample_power_telemetry();
        if let Some(temp) = snap.junction_temp_c {
            self.peak_temp_c = Some(self.peak_temp_c.map_or(temp, |p| p.max(temp)));
        }
        self.thermal_throttled |= snap.thermal_throttled;
        self.samples.push((t, snap));
    }

    /// Finish sampling and return elapsed time, average power, total energy, and thermal state.
    pub fn finish(mut self) -> EnergyMeasurement {
        let elapsed_s = self.start_instant.elapsed().as_secs_f64().max(1e-9);
        let end_snap = sample_power_telemetry();
        if let Some(temp) = end_snap.junction_temp_c {
            self.peak_temp_c = Some(self.peak_temp_c.map_or(temp, |p| p.max(temp)));
        }
        self.thermal_throttled |= end_snap.thermal_throttled;
        self.samples.push((elapsed_s, end_snap.clone()));
        Self::from_samples(
            elapsed_s,
            &self.start_snap,
            &end_snap,
            &self.samples,
            self.peak_temp_c,
            self.thermal_throttled,
        )
    }

    /// Compute an [`EnergyMeasurement`] from collected samples (pure helper for unit tests).
    pub fn from_samples(
        elapsed_s: f64,
        start_snap: &PowerTelemetrySnapshot,
        end_snap: &PowerTelemetrySnapshot,
        samples: &[(f64, PowerTelemetrySnapshot)],
        peak_temp_c: Option<f32>,
        thermal_throttled: bool,
    ) -> EnergyMeasurement {
        let dt_total = elapsed_s.max(1e-9);
        let source = if !end_snap.source.is_empty() {
            end_snap.source.clone()
        } else {
            start_snap.source.clone()
        };

        // Prefer hardware energy counter deltas (e.g. RAPL energy_uj) when available.
        if let (Some(e0), Some(e1)) = (start_snap.energy_uj, end_snap.energy_uj)
            && let Some(delta_uj) =
                energy_delta_uj(e0, e1, end_snap.energy_max_uj.or(start_snap.energy_max_uj))
        {
            let joules = delta_uj as f64 * 1e-6;
            let avg_w = joules / dt_total;
            if avg_w.is_finite() && avg_w > 0.0 && avg_w < 5000.0 {
                return EnergyMeasurement {
                    elapsed_s: dt_total,
                    avg_watts: Some(avg_w),
                    total_joules: Some(joules),
                    peak_temp_c,
                    on_battery: end_snap.on_battery.or(start_snap.on_battery),
                    thermal_throttled,
                    source,
                };
            }
        }

        // Fall back to trapezoidal integration over instantaneous watt readings.
        let watt_points: Vec<(f64, f64)> = samples
            .iter()
            .filter_map(|(t, s)| s.effective_watts().map(|w| (*t, w)))
            .collect();
        let (avg_watts, total_joules) = if watt_points.len() >= 2 {
            let mut joules = 0.0f64;
            let mut span = 0.0f64;
            for win in watt_points.windows(2) {
                let dt = (win[1].0 - win[0].0).max(0.0);
                if dt > 0.0 {
                    joules += 0.5 * (win[0].1 + win[1].1) * dt;
                    span += dt;
                }
            }
            if span > 0.0 {
                let avg = joules / span;
                (Some(avg), Some(avg * dt_total))
            } else {
                let avg =
                    watt_points.iter().map(|(_, w)| *w).sum::<f64>() / watt_points.len() as f64;
                (Some(avg), Some(avg * dt_total))
            }
        } else if let Some(&(_, w)) = watt_points.first() {
            (Some(w), Some(w * dt_total))
        } else {
            (None, None)
        };

        EnergyMeasurement {
            elapsed_s: dt_total,
            avg_watts,
            total_joules,
            peak_temp_c,
            on_battery: end_snap.on_battery.or(start_snap.on_battery),
            thermal_throttled,
            source,
        }
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::fs;
    use std::path::Path;

    use super::{PowerTelemetrySnapshot, parse_energy_uj, parse_microwatts, parse_millidegrees_c};

    const THERMAL_THROTTLE_C: f32 = 90.0;

    fn read_power_from_hwmon(dir: &Path) -> Option<f64> {
        for file in ["power1_average", "power1_input"] {
            if let Ok(raw) = fs::read_to_string(dir.join(file))
                && let Some(w) = parse_microwatts(&raw)
                && w > 0.0
            {
                return Some(w);
            }
        }
        None
    }

    fn read_temp_from_hwmon(dir: &Path) -> Option<f32> {
        for file in ["temp2_input", "temp1_input"] {
            if let Ok(raw) = fs::read_to_string(dir.join(file))
                && let Some(c) = parse_millidegrees_c(&raw)
            {
                return Some(c);
            }
        }
        None
    }

    fn detect_on_battery() -> Option<bool> {
        let base = Path::new("/sys/class/power_supply");
        let entries = fs::read_dir(base).ok()?;
        let mut saw_ac = false;
        let mut saw_battery = false;
        for entry in entries.flatten() {
            let p = entry.path();
            let kind = fs::read_to_string(p.join("type")).unwrap_or_default();
            match kind.trim() {
                "Mains" | "USB" => {
                    saw_ac = true;
                    if let Ok(online) = fs::read_to_string(p.join("online"))
                        && online.trim() == "1"
                    {
                        return Some(false);
                    }
                }
                "Battery" => {
                    saw_battery = true;
                    if let Ok(status) = fs::read_to_string(p.join("status"))
                        && status.trim().eq_ignore_ascii_case("discharging")
                    {
                        return Some(true);
                    }
                }
                _ => {}
            }
        }
        if saw_ac && saw_battery {
            Some(true)
        } else {
            None
        }
    }

    pub(super) fn sample() -> PowerTelemetrySnapshot {
        let mut snap = PowerTelemetrySnapshot {
            on_battery: detect_on_battery(),
            ..PowerTelemetrySnapshot::default()
        };
        let mut sources: Vec<&str> = Vec::new();

        // Scan hwmon devices for amdgpu (PPT), amdxdna, intel_vpu, k10temp, coretemp.
        if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
            for entry in entries.flatten() {
                let dir = entry.path();
                let name = fs::read_to_string(dir.join("name"))
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase();
                match name.as_str() {
                    "amdgpu" => {
                        let label = fs::read_to_string(dir.join("power1_label"))
                            .unwrap_or_default()
                            .trim()
                            .to_ascii_uppercase();
                        if let Some(w) = read_power_from_hwmon(&dir) {
                            if label == "PPT" {
                                if snap.package_watts.is_none() {
                                    snap.package_watts = Some(w);
                                }
                                if snap.gpu_watts.is_none() {
                                    snap.gpu_watts = Some(w);
                                }
                                sources.push("amdgpu_ppt");
                            } else if snap.gpu_watts.is_none() {
                                snap.gpu_watts = Some(w);
                                sources.push("amdgpu_hwmon");
                            }
                        }
                        if let Some(t) = read_temp_from_hwmon(&dir) {
                            snap.junction_temp_c =
                                Some(snap.junction_temp_c.map_or(t, |cur| cur.max(t)));
                        }
                    }
                    "amdxdna" | "intel_vpu" => {
                        if let Some(w) = read_power_from_hwmon(&dir) {
                            snap.npu_watts = Some(w);
                            sources.push("npu_hwmon");
                        }
                        if let Some(t) = read_temp_from_hwmon(&dir) {
                            snap.junction_temp_c =
                                Some(snap.junction_temp_c.map_or(t, |cur| cur.max(t)));
                        }
                    }
                    "k10temp" | "coretemp" => {
                        if let Some(w) = read_power_from_hwmon(&dir)
                            && snap.cpu_watts.is_none()
                        {
                            snap.cpu_watts = Some(w);
                            sources.push("cpu_hwmon");
                        }
                        if let Some(t) = read_temp_from_hwmon(&dir) {
                            snap.junction_temp_c =
                                Some(snap.junction_temp_c.map_or(t, |cur| cur.max(t)));
                        }
                    }
                    _ => {}
                }
            }
        }

        // Optional RAPL energy counter (often root-only 0400; silently skipped on EACCES).
        let rapl_dir = Path::new("/sys/class/powercap/intel-rapl:0");
        if let Ok(raw) = fs::read_to_string(rapl_dir.join("energy_uj"))
            && let Some(uj) = parse_energy_uj(&raw)
        {
            snap.energy_uj = Some(uj);
            snap.energy_max_uj = fs::read_to_string(rapl_dir.join("max_energy_range_uj"))
                .ok()
                .and_then(|s| parse_energy_uj(&s));
            sources.push("rapl");
        }

        if snap
            .junction_temp_c
            .is_some_and(|t| t >= THERMAL_THROTTLE_C)
        {
            snap.thermal_throttled = true;
        }
        snap.source = if sources.is_empty() {
            "none".to_owned()
        } else {
            sources.join("+")
        };
        snap
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::process::Command;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    use super::PowerTelemetrySnapshot;

    const CACHE_TTL: Duration = Duration::from_secs(5);

    fn cached_battery_and_thermal() -> (Option<bool>, bool) {
        static CACHE: Mutex<Option<(Instant, Option<bool>, bool)>> = Mutex::new(None);
        if let Ok(guard) = CACHE.lock()
            && let Some((ts, batt, therm)) = *guard
            && ts.elapsed() < CACHE_TTL
        {
            return (batt, therm);
        }
        let on_battery = Command::new("pmset")
            .args(["-g", "batt"])
            .output()
            .ok()
            .and_then(|out| {
                let txt = String::from_utf8_lossy(&out.stdout);
                if txt.contains("Battery Power") {
                    Some(true)
                } else if txt.contains("AC Power") {
                    Some(false)
                } else {
                    None
                }
            });
        let thermal_throttled = Command::new("sysctl")
            .args(["-n", "machdep.xcpm.cpu_thermal_level"])
            .output()
            .ok()
            .and_then(|out| {
                String::from_utf8_lossy(&out.stdout)
                    .trim()
                    .parse::<u32>()
                    .ok()
            })
            .is_some_and(|lvl| lvl >= 80);
        if let Ok(mut guard) = CACHE.lock() {
            *guard = Some((Instant::now(), on_battery, thermal_throttled));
        }
        (on_battery, thermal_throttled)
    }

    pub(super) fn sample() -> PowerTelemetrySnapshot {
        let (on_battery, thermal_throttled) = cached_battery_and_thermal();
        PowerTelemetrySnapshot {
            on_battery,
            thermal_throttled,
            source: "macos_pmset".to_owned(),
            ..PowerTelemetrySnapshot::default()
        }
    }
}

#[cfg(target_os = "windows")]
mod windows {
    use super::PowerTelemetrySnapshot;

    #[repr(C)]
    #[derive(Default)]
    struct SystemPowerStatus {
        ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        system_status_flag: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }

    unsafe extern "system" {
        fn GetSystemPowerStatus(status: *mut SystemPowerStatus) -> i32;
    }

    pub(super) fn sample() -> PowerTelemetrySnapshot {
        let mut status = SystemPowerStatus::default();
        // SAFETY: `status` is a valid writable `SYSTEM_POWER_STATUS` struct.
        let ok = unsafe { GetSystemPowerStatus(&raw mut status) };
        let on_battery = if ok != 0 {
            match status.ac_line_status {
                0 => Some(true),
                1 => Some(false),
                _ => None,
            }
        } else {
            None
        };
        let thermal_throttled = ok != 0 && (status.system_status_flag & 1) != 0;
        PowerTelemetrySnapshot {
            on_battery,
            thermal_throttled,
            source: "win32_power_status".to_owned(),
            ..PowerTelemetrySnapshot::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_microwatts_millidegrees_and_energy_wraparound() {
        assert_eq!(parse_microwatts("22781000\n"), Some(22.781));
        assert_eq!(parse_microwatts("0"), Some(0.0));
        assert_eq!(parse_microwatts("not_a_number"), None);
        assert_eq!(parse_millidegrees_c("65250\n"), Some(65.25));
        assert_eq!(parse_millidegrees_c("bad"), None);
        assert_eq!(energy_delta_uj(100, 250, Some(1000)), Some(150));
        assert_eq!(energy_delta_uj(900, 150, Some(1000)), Some(250));
        assert_eq!(energy_delta_uj(900, 150, None), None);
    }

    #[test]
    fn energy_meter_prefers_counters_and_falls_back_to_trapezoid() {
        let s0 = PowerTelemetrySnapshot {
            package_watts: Some(20.0),
            energy_uj: Some(1_000_000),
            energy_max_uj: Some(100_000_000),
            source: "rapl".to_owned(),
            ..PowerTelemetrySnapshot::default()
        };
        let s1 = PowerTelemetrySnapshot {
            package_watts: Some(40.0),
            energy_uj: Some(51_000_000),
            energy_max_uj: Some(100_000_000),
            source: "rapl".to_owned(),
            ..PowerTelemetrySnapshot::default()
        };
        let m_cnt = EnergyMeter::from_samples(
            2.0,
            &s0,
            &s1,
            &[(0.0, s0.clone()), (2.0, s1.clone())],
            Some(70.0),
            false,
        );
        assert!((m_cnt.total_joules.unwrap() - 50.0).abs() < 1e-6);
        assert!((m_cnt.avg_watts.unwrap() - 25.0).abs() < 1e-6);
        assert!((m_cnt.joules_per_item(50).unwrap() - 1.0).abs() < 1e-6);
        assert!((m_cnt.items_per_sec_per_watt(50).unwrap() - 1.0).abs() < 1e-6);

        // No energy counters -> trapezoidal average (20 + 40)/2 = 30 W -> 60 J over 2 s.
        let p0 = PowerTelemetrySnapshot {
            gpu_watts: Some(20.0),
            source: "amdgpu_ppt".to_owned(),
            ..PowerTelemetrySnapshot::default()
        };
        let p1 = PowerTelemetrySnapshot {
            gpu_watts: Some(40.0),
            source: "amdgpu_ppt".to_owned(),
            ..PowerTelemetrySnapshot::default()
        };
        let m_trap = EnergyMeter::from_samples(
            2.0,
            &p0,
            &p1,
            &[(0.0, p0.clone()), (2.0, p1.clone())],
            Some(62.5),
            false,
        );
        assert!((m_trap.avg_watts.unwrap() - 30.0).abs() < 1e-6);
        assert!((m_trap.total_joules.unwrap() - 60.0).abs() < 1e-6);
    }
}
