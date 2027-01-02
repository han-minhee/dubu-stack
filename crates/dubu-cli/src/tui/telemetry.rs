//! Lightweight host telemetry sampler for the Overview tab.
//!
//! Uses `dubu_core::core::host::sample_power_telemetry()` plus safe `/proc`
//! fallbacks on Linux with zero extra crate dependencies.

use std::collections::VecDeque;

const HISTORY_CAP: usize = 48;

#[derive(Debug, Clone, Default)]
pub(crate) struct HostTelemetry {
    pub cpu_pct: Option<f64>,
    pub ram_used_gib: Option<f64>,
    pub ram_total_gib: Option<f64>,
    pub package_watts: Option<f64>,
    pub gpu_watts: Option<f64>,
    pub npu_watts: Option<f64>,
    pub cpu_watts: Option<f64>,
    pub temp_c: Option<f32>,
    pub thermal_throttled: bool,
    pub on_battery: Option<bool>,
    pub power_source: String,
    pub watts_history: VecDeque<u64>,
    pub cpu_history: VecDeque<u64>,
    #[cfg(target_os = "linux")]
    prev_cpu: Option<(u64, u64)>,
}

impl HostTelemetry {
    pub(crate) fn sample(&mut self) {
        let p = dubu_core::core::host::sample_power_telemetry();
        self.package_watts = p.package_watts;
        self.gpu_watts = p.gpu_watts;
        self.npu_watts = p.npu_watts;
        self.cpu_watts = p.cpu_watts;
        self.temp_c = p.junction_temp_c;
        self.thermal_throttled = p.thermal_throttled;
        self.on_battery = p.on_battery;
        self.power_source = p.source;
        if let Some(w) = self.effective_watts() {
            push_capped(&mut self.watts_history, (w * 10.0).round().max(0.0) as u64);
        }

        if let Some(pct) = self.read_cpu_pct() {
            self.cpu_pct = Some(pct);
            push_capped(&mut self.cpu_history, pct.round().clamp(0.0, 100.0) as u64);
        }

        if let Some((used, total)) = read_mem_usage_gib() {
            self.ram_used_gib = Some(used);
            self.ram_total_gib = Some(total);
        }
    }

    pub(crate) fn effective_watts(&self) -> Option<f64> {
        self.package_watts
            .or(self.gpu_watts)
            .or(self.cpu_watts)
            .or(self.npu_watts)
            .filter(|w| w.is_finite() && *w > 0.0)
    }

    pub(crate) fn ram_ratio(&self, fallback_used: f64, fallback_total: f64) -> f64 {
        let (u, t) = match (self.ram_used_gib, self.ram_total_gib) {
            (Some(u), Some(t)) if t > 0.0 => (u, t),
            _ => (fallback_used, fallback_total),
        };
        if t > 0.0 {
            (u / t).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    #[cfg(target_os = "linux")]
    fn read_cpu_pct(&mut self) -> Option<f64> {
        let raw = std::fs::read_to_string("/proc/stat").ok()?;
        let line = raw.lines().next()?;
        let mut fields = line.split_whitespace();
        if fields.next()? != "cpu" {
            return None;
        }
        let nums: Vec<u64> = fields.filter_map(|f| f.parse::<u64>().ok()).collect();
        if nums.len() < 4 {
            return None;
        }
        let idle = nums[3].saturating_add(*nums.get(4).unwrap_or(&0));
        let total: u64 = nums.iter().copied().sum();
        let prev = self.prev_cpu.replace((idle, total));
        let (prev_idle, prev_total) = prev?;
        let d_total = total.saturating_sub(prev_total);
        let d_idle = idle.saturating_sub(prev_idle);
        if d_total == 0 {
            return None;
        }
        let busy = d_total.saturating_sub(d_idle) as f64 / d_total as f64;
        Some((busy * 100.0).clamp(0.0, 100.0))
    }

    #[cfg(not(target_os = "linux"))]
    fn read_cpu_pct(&mut self) -> Option<f64> {
        None
    }
}

fn push_capped(buf: &mut VecDeque<u64>, val: u64) {
    if buf.len() >= HISTORY_CAP {
        buf.pop_front();
    }
    buf.push_back(val);
}

#[cfg(target_os = "linux")]
fn read_mem_usage_gib() -> Option<(f64, f64)> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kib = None;
    let mut avail_kib = None;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok());
        }
    }
    let total = total_kib?;
    let avail = avail_kib?;
    let used = total.saturating_sub(avail);
    let div = 1024.0 * 1024.0;
    Some((used as f64 / div, total as f64 / div))
}

#[cfg(not(target_os = "linux"))]
fn read_mem_usage_gib() -> Option<(f64, f64)> {
    None
}
