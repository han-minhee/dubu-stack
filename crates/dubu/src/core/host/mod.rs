pub mod admission;
#[cfg(target_os = "linux")]
pub mod linux;
pub mod power;

pub use admission::{
    AdmissionDecision, AdmissionLimits, CoordinationState, MemorySnapshot, RestartTracker,
    evaluate_admission, now_epoch_ms, write_coordination_state,
};
pub use power::{
    EnergyMeasurement, EnergyMeter, PowerTelemetrySnapshot, energy_delta_uj, parse_energy_uj,
    parse_microwatts, parse_millidegrees_c, sample_power_telemetry,
};
