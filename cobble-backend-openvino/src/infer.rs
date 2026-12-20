//! InferRequest tensor plumbing: f32 slices in, f32 vectors out.

use openvino::{ElementType, InferRequest, Shape, Tensor};

use cobble_core::BackendError;

fn err(context: &str, e: impl std::fmt::Display) -> BackendError {
    BackendError::Execution(format!("openvino {context}: {e}"))
}

pub fn set_f32(
    request: &mut InferRequest,
    name: &str,
    shape: &[i64],
    data: &[f32],
) -> Result<(), BackendError> {
    let shape = Shape::new(shape).map_err(|e| err("Shape::new", e))?;
    let mut tensor = Tensor::new(ElementType::F32, &shape).map_err(|e| err("Tensor::new", e))?;
    tensor
        .get_data_mut::<f32>()
        .map_err(|e| err("tensor data_mut", e))?
        .copy_from_slice(data);
    request
        .set_tensor(name, &tensor)
        .map_err(|e| err(&format!("set_tensor {name}"), e))
}

pub fn get_f32(request: &InferRequest, name: &str) -> Result<(Vec<usize>, Vec<f32>), BackendError> {
    let tensor = request
        .get_tensor(name)
        .map_err(|e| err(&format!("get_tensor {name}"), e))?;
    let shape = tensor
        .get_shape()
        .map_err(|e| err("get_shape", e))?
        .get_dimensions()
        .iter()
        .map(|&d| d as usize)
        .collect();
    let data = tensor
        .get_data::<f32>()
        .map_err(|e| err("tensor data", e))?
        .to_vec();
    Ok((shape, data))
}
