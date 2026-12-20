//! GGUF span tensors -> dequantized f32 `LayerInit`s.
//!
//! candle stores GGUF matrices as `[out, in]` (llama.cpp convention: matmul is
//! `x @ W^T`). ONNX MatMul wants the right operand input-major, so every
//! matrix is transposed to `[in, out]` here, at load time.

use std::path::Path;

use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use cobble_core::{BackendError, LayerSpan, ModelConfig};

use crate::onnx::decoder::LayerInit;

fn load_err<T>(r: candle_core::Result<T>) -> Result<T, BackendError> {
    r.map_err(|e| BackendError::Load(e.to_string()))
}

fn to_vec(t: &Tensor) -> Result<Vec<f32>, BackendError> {
    load_err(
        t.to_dtype(candle_core::DType::F32)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>()),
    )
}

pub fn load_span(
    gguf_path: &Path,
    cfg: &ModelConfig,
    span: LayerSpan,
) -> Result<Vec<LayerInit>, BackendError> {
    let mut file = std::fs::File::open(gguf_path)
        .map_err(|e| BackendError::Load(format!("open {}: {e}", gguf_path.display())))?;
    let ct = load_err(gguf_file::Content::read(&mut file))?;
    let device = Device::Cpu;

    // Dequantize to f32 and transpose [out, in] -> [in, out].
    let matrix = |file: &mut std::fs::File, name: &str| -> Result<Vec<f32>, BackendError> {
        let qt = load_err(ct.tensor(file, name, &device))?;
        let t = load_err(qt.dequantize(&device))?;
        let t = load_err(t.t().and_then(|t| t.contiguous()))?;
        to_vec(&t)
    };

    let mut spans = Vec::with_capacity(span.len());
    for layer_idx in span.start..span.end {
        let p = format!("blk.{layer_idx}");
        let vector = |file: &mut std::fs::File, name: String| -> Result<Vec<f32>, BackendError> {
            let qt = load_err(ct.tensor(file, &name, &device))?;
            to_vec(&load_err(qt.dequantize(&device))?)
        };

        let (bq, bk, bv) = if cfg.qkv_bias {
            (
                Some(vector(&mut file, format!("{p}.attn_q.bias"))?),
                Some(vector(&mut file, format!("{p}.attn_k.bias"))?),
                Some(vector(&mut file, format!("{p}.attn_v.bias"))?),
            )
        } else {
            (None, None, None)
        };

        spans.push(LayerInit {
            attn_norm: vector(&mut file, format!("{p}.attn_norm.weight"))?,
            wq: matrix(&mut file, &format!("{p}.attn_q.weight"))?,
            bq,
            wk: matrix(&mut file, &format!("{p}.attn_k.weight"))?,
            bk,
            wv: matrix(&mut file, &format!("{p}.attn_v.weight"))?,
            bv,
            wo: matrix(&mut file, &format!("{p}.attn_output.weight"))?,
            ffn_norm: vector(&mut file, format!("{p}.ffn_norm.weight"))?,
            w_gate: matrix(&mut file, &format!("{p}.ffn_gate.weight"))?,
            w_up: matrix(&mut file, &format!("{p}.ffn_up.weight"))?,
            w_down: matrix(&mut file, &format!("{p}.ffn_down.weight"))?,
        });
    }
    Ok(spans)
}
