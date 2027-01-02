//! Intel NPU (3720 / 4000 / 5000) backend: static K/N tiling, quantization packing,
//! OpenVINO C API & Level Zero loader discovery, and live OpenVINO NPU executor.

mod discovery;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod openvino_npu;
mod pack;
mod tiling;

#[cfg(test)]
mod tests;

pub(crate) use discovery::IntelScratchBuffers;
pub use discovery::{
    IntelOpenVinoDeviceInfo, discover_level_zero_loader, discover_openvino_c_lib,
    probe_openvino_npu_device,
};
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use openvino_npu::IntelOpenVinoNpuExecutor;
pub use pack::*;
pub use tiling::*;
