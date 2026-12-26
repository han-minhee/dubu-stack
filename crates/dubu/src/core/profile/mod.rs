mod calibration;
mod detect;
mod plan;
#[cfg(test)]
mod tests;

pub use calibration::HardwareCalibration;
pub use detect::DeviceProfile;
pub use detect::TargetFamily;
pub use plan::APPLE_LARGE_MODEL_PREFILL_MIN_BYTES;
pub use plan::APPLE_SMALL_MODEL_PREFILL_BATCH;
pub use plan::APPLE_SMALL_MODEL_PREFILL_MAX_BYTES;
pub use plan::CANONICAL_SINGLE_NODE_SIZE_TIERS_GIB;
pub use plan::ComputePlan;
pub use plan::DecodeKernelPath;
pub use plan::PrefillGraphPath;
pub use plan::SyncGraphPolicy;
pub use plan::parse_size_spec_gib;
pub use plan::select_size_profile_name;
