use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostMemorySnapshot {
    pub backing_usable_bytes: u64,
    pub backing_available_bytes: u64,
    pub domain_cap_bytes: Option<u64>,
    pub domain_used_bytes: u64,
    pub junction_temp_c: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalLimits {
    pub reserve_bytes: u64,
    pub max_junction_c: f32,
}

impl Default for ThermalLimits {
    fn default() -> Self {
        Self {
            reserve_bytes: 12 * 1024 * 1024 * 1024,
            max_junction_c: 95.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdmissionDecision {
    Admitted {
        headroom_bytes: u64,
    },
    Denied {
        code: &'static str,
        reason: String,
        retry_after_s: u64,
    },
}

/// Evaluate whether both backing headroom, domain quota, and junction temperature allow admitting `required_bytes`.
pub fn evaluate_host_admission(
    snapshot: &HostMemorySnapshot,
    limits: &ThermalLimits,
    required_bytes: u64,
) -> AdmissionDecision {
    if let Some(temp_c) = snapshot.junction_temp_c
        && (!temp_c.is_finite()
            || !limits.max_junction_c.is_finite()
            || temp_c >= limits.max_junction_c)
    {
        return AdmissionDecision::Denied {
            code: "thermal_throttled",
            reason: format!(
                "junction temperature {temp_c:.1}C reached limit {:.1}C",
                limits.max_junction_c
            ),
            retry_after_s: 5,
        };
    }

    let required_avail = limits.reserve_bytes.saturating_add(required_bytes);
    if snapshot.backing_available_bytes < required_avail {
        return AdmissionDecision::Denied {
            code: "insufficient_backing_headroom",
            reason: format!(
                "backing available {} MiB < required {} MiB (incl reserve)",
                snapshot.backing_available_bytes / (1024 * 1024),
                required_avail / (1024 * 1024),
            ),
            retry_after_s: 5,
        };
    }

    if let Some(cap) = snapshot.domain_cap_bytes {
        let projected = snapshot.domain_used_bytes.saturating_add(required_bytes);
        if projected > cap {
            return AdmissionDecision::Denied {
                code: "domain_cap_exceeded",
                reason: format!(
                    "projected domain usage {} MiB exceeds cap {} MiB",
                    projected / (1024 * 1024),
                    cap / (1024 * 1024),
                ),
                retry_after_s: 5,
            };
        }
    }

    AdmissionDecision::Admitted {
        headroom_bytes: snapshot
            .backing_available_bytes
            .saturating_sub(limits.reserve_bytes),
    }
}
