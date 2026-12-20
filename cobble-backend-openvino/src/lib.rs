//! OpenVINO backend for cobble.
//!
//! Turns a span of GGUF transformer layers into an in-memory ONNX model at
//! load time (no offline conversion), compiles it with OpenVINO, and serves
//! `cobble_core::Backend::forward` from an InferRequest with a host-owned
//! KV cache.

pub mod backend;
pub mod infer;
pub mod onnx;
pub mod session;
pub mod weights;

pub use backend::OpenVinoBackend;
pub use session::runtime_version;

#[cfg(test)]
mod tests {
    // Requires the OpenVINO runtime on LD_LIBRARY_PATH (source env.sh).
    #[test]
    fn core_loads_and_reports_version() {
        let core = crate::session::make_core().expect("OpenVINO runtime not found");
        let version = crate::session::runtime_version();
        assert!(!version.is_empty());
        eprintln!("OpenVINO runtime: {version}");
        let devices = core.available_devices().unwrap();
        assert!(
            devices.iter().any(|d| format!("{d:?}").contains("CPU")),
            "no CPU device in {devices:?}"
        );
    }
}
