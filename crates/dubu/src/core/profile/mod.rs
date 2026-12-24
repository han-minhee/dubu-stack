mod calibration;
mod detect;
mod plan;
#[cfg(test)]
mod tests;

pub use calibration::HardwareCalibration;
pub use detect::DeviceProfile;
pub use detect::TargetFamily;
pub use plan::CANONICAL_SINGLE_NODE_SIZE_TIERS_GIB;
pub use plan::ComputePlan;
pub use plan::DecodeKernelPath;
pub use plan::PrefillGraphPath;
pub use plan::SyncGraphPolicy;
pub use plan::parse_size_spec_gib;
pub use plan::select_size_profile_name;
