//! TensorData <-> candle::Tensor conversion (F32, contiguous).

use candle_core::{Device, Tensor};
use cobble_core::{BackendError, DType, TensorData};

pub fn to_candle(t: &TensorData, device: &Device) -> Result<Tensor, BackendError> {
    let values = t.to_f32_vec()?;
    Tensor::from_vec(values, t.shape(), device).map_err(|e| BackendError::Execution(e.to_string()))
}

pub fn from_candle(t: &Tensor) -> Result<TensorData, BackendError> {
    let t = t
        .to_dtype(candle_core::DType::F32)
        .and_then(|t| t.contiguous())
        .map_err(|e| BackendError::Execution(e.to_string()))?;
    let shape = t.dims().to_vec();
    let values = t
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| BackendError::Execution(e.to_string()))?;
    TensorData::from_f32(shape, &values).map_err(BackendError::from)
}

#[allow(dead_code)]
pub fn dtype_marker() -> DType {
    DType::F32
}
