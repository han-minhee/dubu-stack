//! OpenVINO Core/CompiledModel lifecycle helpers.

use openvino::{CompiledModel, Core, DeviceType, Model, PropertyKey, RwPropertyKey};

use cobble_core::BackendError;

pub fn make_core() -> Result<Core, BackendError> {
    Core::new().map_err(|e| BackendError::Load(format!("openvino Core::new: {e}")))
}

/// Compile for the CPU device with inference forced to f32.
///
/// On Sapphire Rapids the CPU plugin otherwise auto-selects bf16 execution,
/// which is far too lossy to validate layer parity against candle. The device
/// string is the single thing that changes for real NPU hardware later.
pub fn compile_f32(core: &mut Core, model: &Model) -> Result<CompiledModel, BackendError> {
    core.set_property(
        &DeviceType::CPU,
        &RwPropertyKey::HintInferencePrecision,
        "f32",
    )
    .map_err(|e| BackendError::Load(format!("openvino set_property: {e}")))?;
    core.compile_model(model, DeviceType::CPU)
        .map_err(|e| BackendError::Load(format!("openvino compile_model: {e}")))
}

/// Effective inference precision of a compiled model; parity tests assert "f32".
pub fn effective_precision(compiled: &CompiledModel) -> Result<String, BackendError> {
    compiled
        .get_property(&PropertyKey::Rw(RwPropertyKey::HintInferencePrecision))
        .map(|v| v.into_owned())
        .map_err(|e| BackendError::Execution(format!("openvino get_property: {e}")))
}

pub fn runtime_version() -> String {
    openvino::version().build_number
}
