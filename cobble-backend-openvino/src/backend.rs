//! `cobble_core::Backend` implementation over a compiled OpenVINO model.
//!
//! `load` turns the assigned GGUF layer span into an in-memory ONNX model
//! (weights dequantized to f32) and compiles it for the configured device.
//! The KV cache is host-owned: pasts are inputs, presents are outputs, and
//! `forward` shuttles them through the InferRequest each step — exactly the
//! traffic pattern a remote pipeline stage will have in Phase 2.

use std::path::Path;

use cobble_core::{Backend, BackendError, ModelConfig, Positions, StageAssignment, TensorData};
use openvino::InferRequest;

use crate::infer::{get_f32, set_f32};
use crate::onnx::builder::encode;
use crate::onnx::decoder::{build_span_model, causal_mask, io, rope_tables, DecoderConfig};
use crate::session::{compile_f32, make_core};
use crate::weights::load_span;

struct LayerKv {
    k_shape: Vec<i64>,
    k: Vec<f32>,
    v_shape: Vec<i64>,
    v: Vec<f32>,
}

struct State {
    request: InferRequest,
    kv: Vec<LayerKv>,
    hidden: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
}

impl State {
    fn empty_kv(n_layers: usize, n_kv_heads: usize, head_dim: usize) -> Vec<LayerKv> {
        (0..n_layers)
            .map(|_| LayerKv {
                k_shape: vec![1, n_kv_heads as i64, 0, head_dim as i64],
                k: vec![],
                v_shape: vec![1, n_kv_heads as i64, 0, head_dim as i64],
                v: vec![],
            })
            .collect()
    }
}

/// OpenVINO execution backend for a span of transformer layers.
pub struct OpenVinoBackend {
    state: Option<State>,
}

impl OpenVinoBackend {
    pub fn new() -> Self {
        Self { state: None }
    }
}

impl Default for OpenVinoBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for OpenVinoBackend {
    fn name(&self) -> &str {
        "openvino-cpu"
    }

    fn load(
        &mut self,
        gguf_path: &Path,
        cfg: &ModelConfig,
        assignment: &StageAssignment,
    ) -> Result<(), BackendError> {
        if assignment.owns_embedding || assignment.owns_head {
            return Err(BackendError::Unsupported(
                "openvino backend runs decoder layers only (embedding/head belong to the cpu stage)",
            ));
        }
        let layers = load_span(gguf_path, cfg, assignment.span)?;
        let dec_cfg = DecoderConfig::from_model(cfg);
        let model_bytes = encode(&build_span_model(&dec_cfg, &layers));
        drop(layers); // dequantized f32 weights now live inside the protobuf

        let mut core = make_core()?;
        let model = core
            .read_model_from_buffer(&model_bytes, None)
            .map_err(|e| BackendError::Load(format!("openvino read_model: {e}")))?;
        drop(model_bytes);
        let mut compiled = compile_f32(&mut core, &model)?;
        let request = compiled
            .create_infer_request()
            .map_err(|e| BackendError::Load(format!("openvino create_infer_request: {e}")))?;

        self.state = Some(State {
            request,
            kv: State::empty_kv(assignment.span.len(), cfg.n_kv_heads, cfg.head_dim),
            hidden: cfg.hidden_size,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
        });
        Ok(())
    }

    fn forward(
        &mut self,
        hidden: TensorData,
        positions: Positions,
    ) -> Result<TensorData, BackendError> {
        let state = self.state.as_mut().ok_or(BackendError::NotLoaded)?;
        let (s, index_pos) = (positions.len, positions.start);
        if hidden.shape() != [1, s, state.hidden] {
            return Err(BackendError::Execution(format!(
                "forward expects hidden [1, {s}, {}], got {:?}",
                state.hidden,
                hidden.shape()
            )));
        }
        let t = index_pos + s;

        let x = hidden.to_f32_vec()?;
        let mask = causal_mask(s, index_pos);
        let (cos, sin) = rope_tables(state.head_dim, state.rope_theta, index_pos, s);
        let half = (state.head_dim / 2) as i64;

        let request = &mut state.request;
        set_f32(request, io::HIDDEN, &[1, s as i64, state.hidden as i64], &x)?;
        set_f32(request, io::ATTN_MASK, &[1, 1, s as i64, t as i64], &mask)?;
        set_f32(request, io::ROPE_COS, &[s as i64, half], &cos)?;
        set_f32(request, io::ROPE_SIN, &[s as i64, half], &sin)?;
        for (j, kv) in state.kv.iter().enumerate() {
            set_f32(request, &io::past_k(j), &kv.k_shape, &kv.k)?;
            set_f32(request, &io::past_v(j), &kv.v_shape, &kv.v)?;
        }
        request
            .infer()
            .map_err(|e| BackendError::Execution(format!("openvino infer: {e}")))?;

        for (j, kv) in state.kv.iter_mut().enumerate() {
            let (ks, kd) = get_f32(request, &io::present_k(j))?;
            let (vs, vd) = get_f32(request, &io::present_v(j))?;
            kv.k_shape = ks.iter().map(|&d| d as i64).collect();
            kv.k = kd;
            kv.v_shape = vs.iter().map(|&d| d as i64).collect();
            kv.v = vd;
        }

        let (out_shape, out) = get_f32(request, io::HIDDEN_OUT)?;
        TensorData::from_f32(out_shape, &out).map_err(BackendError::from)
    }

    fn reset(&mut self) -> Result<(), BackendError> {
        if let Some(state) = self.state.as_mut() {
            state.kv = State::empty_kv(state.kv.len(), state.n_kv_heads, state.head_dim);
        }
        Ok(())
    }
}
