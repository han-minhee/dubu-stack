pub mod admission;
#[cfg(target_os = "linux")]
pub mod linux;

pub use admission::{
    AdmissionDecision, AdmissionLimits, CoordinationState, MemorySnapshot, RestartTracker,
    evaluate_admission, now_epoch_ms, write_coordination_state,
};
