//! candle CPU backend over a vendored copy of candle-transformers' quantized
//! qwen2 model.
//!
//! Vendored & adapted from candle-transformers 0.11.0
//! `src/models/quantized_qwen2.rs` (Apache-2.0 OR MIT, (c) the candle authors).
//! Upstream exposes only a whole-model `forward`; cobble needs to run an
//! arbitrary span of layers per backend, so the private internals are copied
//! here and reshaped into:
//!   - span-only weight loading (`load` reads just this stage's tensors),
//!   - `forward` over a layer range with an external position cursor,
//!   - separate `embed` / `lm_head` entry points,
//!   - an optional dequantized-f32 mode (`QMatMul::Tensor`) used as the
//!     numeric arbitration baseline when comparing against OpenVINO.
//! Tracing spans from upstream are dropped.

use std::path::Path;

use candle_core::quantized::{gguf_file, QMatMul, QTensor};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Embedding, Module};
use candle_transformers::quantized_nn::RmsNorm;
use candle_transformers::utils::{build_causal_mask, repeat_kv};
use cobble_core::{Backend, BackendError, ModelConfig, Positions, StageAssignment, TensorData};

use crate::convert::{from_candle, to_candle};

const FALLBACK_CONTEXT_LENGTH: usize = 4096;

fn exec<T>(r: candle_core::Result<T>) -> Result<T, BackendError> {
    r.map_err(|e| BackendError::Execution(e.to_string()))
}

fn load_err<T>(r: candle_core::Result<T>) -> Result<T, BackendError> {
    r.map_err(|e| BackendError::Load(e.to_string()))
}

#[derive(Debug, Clone)]
struct Mlp {
    feed_forward_w1: QMatMul, // ffn_gate
    feed_forward_w2: QMatMul, // ffn_down
    feed_forward_w3: QMatMul, // ffn_up
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        let w1 = self.feed_forward_w1.forward(xs)?;
        let w3 = self.feed_forward_w3.forward(xs)?;
        self.feed_forward_w2
            .forward(&(candle_nn::ops::silu(&w1)? * w3)?)
    }
}

#[derive(Debug, Clone)]
struct LayerWeights {
    attention_wq: QMatMul,
    attention_wk: QMatMul,
    attention_wv: QMatMul,
    attention_bq: Option<Tensor>,
    attention_bk: Option<Tensor>,
    attention_bv: Option<Tensor>,
    attention_wo: QMatMul,
    attention_norm: RmsNorm,
    mlp: Mlp,
    ffn_norm: RmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
    neg_inf: Tensor,
    kv_cache: Option<(Tensor, Tensor)>,
}

fn masked_fill(on_false: &Tensor, mask: &Tensor, on_true: &Tensor) -> candle_core::Result<Tensor> {
    let shape = mask.shape();
    mask.where_cond(&on_true.broadcast_as(shape.dims())?, on_false)
}

impl LayerWeights {
    fn apply_rotary_emb(&self, x: &Tensor, index_pos: usize) -> candle_core::Result<Tensor> {
        let (_b_sz, _n_head, seq_len, _n_embd) = x.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        candle_nn::rotary_emb::rope(&x.contiguous()?, &cos, &sin)
    }

    fn forward_attn(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
    ) -> candle_core::Result<Tensor> {
        let (b_sz, seq_len, n_embd) = x.dims3()?;

        let q = self.attention_wq.forward(x)?;
        let k = self.attention_wk.forward(x)?;
        let v = self.attention_wv.forward(x)?;

        let q = match &self.attention_bq {
            Some(b) => q.broadcast_add(b)?,
            None => q,
        };
        let k = match &self.attention_bk {
            Some(b) => k.broadcast_add(b)?,
            None => k,
        };
        let v = match &self.attention_bv {
            Some(b) => v.broadcast_add(b)?,
            None => v,
        };

        let q = q
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = self.apply_rotary_emb(&q, index_pos)?;
        let k = self.apply_rotary_emb(&k, index_pos)?;

        let (k, v) = match &self.kv_cache {
            None => (k, v),
            Some((k_cache, v_cache)) => {
                if index_pos == 0 {
                    (k, v)
                } else {
                    let k = Tensor::cat(&[k_cache, &k], 2)?;
                    let v = Tensor::cat(&[v_cache, &v], 2)?;
                    (k, v)
                }
            }
        };
        self.kv_cache = Some((k.clone(), v.clone()));

        let k = repeat_kv(k, self.n_head / self.n_kv_head)?;
        let v = repeat_kv(v, self.n_head / self.n_kv_head)?;

        let att = (q.matmul(&k.t()?)? / (self.head_dim as f64).sqrt())?;
        let att = match mask {
            None => att,
            Some(mask) => {
                let mask = mask.broadcast_as(att.shape())?;
                masked_fill(&att, &mask, &self.neg_inf)?
            }
        };
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&v.contiguous()?)?;
        let y = y.transpose(1, 2)?.reshape(&[b_sz, seq_len, n_embd])?;
        self.attention_wo.forward(&y)
    }
}

struct Loaded {
    layers: Vec<LayerWeights>,
    /// Present when the assignment has `owns_embedding`.
    embedding: Option<Embedding>,
    /// Present when the assignment has `owns_head`: final RMSNorm + LM head.
    head: Option<(RmsNorm, QMatMul)>,
    hidden_size: usize,
}

/// candle-based CPU backend running a span of quantized transformer layers.
pub struct CpuBackend {
    name: &'static str,
    device: Device,
    /// Run matmuls on weights dequantized to f32 instead of quantized kernels.
    /// Slower; used as the numeric arbitration baseline for OpenVINO parity.
    dequant_f32: bool,
    state: Option<Loaded>,
}

impl CpuBackend {
    pub fn new() -> Self {
        Self {
            name: "cpu-candle",
            device: Device::Cpu,
            dequant_f32: false,
            state: None,
        }
    }

    /// Baseline mode for numeric parity arbitration: identical math to `new()`
    /// but every matmul runs on f32-dequantized weights.
    pub fn new_dequant_f32() -> Self {
        Self {
            name: "cpu-candle-f32",
            device: Device::Cpu,
            dequant_f32: true,
            state: None,
        }
    }

    fn qmat(&self, qt: QTensor) -> candle_core::Result<QMatMul> {
        if self.dequant_f32 {
            Ok(QMatMul::Tensor(qt.dequantize(&self.device)?))
        } else {
            QMatMul::from_qtensor(qt)
        }
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &str {
        self.name
    }

    fn load(
        &mut self,
        gguf_path: &Path,
        cfg: &ModelConfig,
        assignment: &StageAssignment,
    ) -> Result<(), BackendError> {
        let mut file = std::fs::File::open(gguf_path)
            .map_err(|e| BackendError::Load(format!("open {}: {e}", gguf_path.display())))?;
        let ct = load_err(gguf_file::Content::read(&mut file))?;
        let device = self.device.clone();

        let tensor = |file: &mut std::fs::File, name: &str| -> Result<QTensor, BackendError> {
            load_err(ct.tensor(file, name, &device))
        };

        let context_length = ct
            .metadata
            .get(&format!("{}.context_length", cfg.arch))
            .and_then(|v| v.to_u32().ok())
            .map(|v| v as usize)
            .unwrap_or(FALLBACK_CONTEXT_LENGTH);

        let (cos, sin) = load_err(precomput_freqs_cis(
            cfg.head_dim,
            cfg.rope_theta,
            context_length,
            &device,
        ))?;
        let neg_inf = load_err(Tensor::new(f32::NEG_INFINITY, &device))?;

        let embedding = if assignment.owns_embedding {
            let tok = tensor(&mut file, "token_embd.weight")?;
            let tok = load_err(tok.dequantize(&device))?;
            Some(Embedding::new(tok, cfg.hidden_size))
        } else {
            None
        };

        let head = if assignment.owns_head {
            let norm = load_err(RmsNorm::from_qtensor(
                tensor(&mut file, "output_norm.weight")?,
                cfg.rms_eps,
            ))?;
            let output = if cfg.tied_embeddings {
                load_err(self.qmat(tensor(&mut file, "token_embd.weight")?))?
            } else {
                load_err(self.qmat(tensor(&mut file, "output.weight")?))?
            };
            Some((norm, output))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(assignment.span.len());
        for layer_idx in assignment.span.start..assignment.span.end {
            let prefix = format!("blk.{layer_idx}");
            let attention_wq = tensor(&mut file, &format!("{prefix}.attn_q.weight"))?;
            let attention_wk = tensor(&mut file, &format!("{prefix}.attn_k.weight"))?;
            let attention_wv = tensor(&mut file, &format!("{prefix}.attn_v.weight"))?;
            let (attention_bq, attention_bk, attention_bv) = if cfg.qkv_bias {
                let bq = tensor(&mut file, &format!("{prefix}.attn_q.bias"))?;
                let bk = tensor(&mut file, &format!("{prefix}.attn_k.bias"))?;
                let bv = tensor(&mut file, &format!("{prefix}.attn_v.bias"))?;
                (
                    Some(load_err(bq.dequantize(&device))?),
                    Some(load_err(bk.dequantize(&device))?),
                    Some(load_err(bv.dequantize(&device))?),
                )
            } else {
                (None, None, None)
            };
            let attention_wo = tensor(&mut file, &format!("{prefix}.attn_output.weight"))?;

            let mlp = Mlp {
                feed_forward_w1: load_err(
                    self.qmat(tensor(&mut file, &format!("{prefix}.ffn_gate.weight"))?),
                )?,
                feed_forward_w2: load_err(
                    self.qmat(tensor(&mut file, &format!("{prefix}.ffn_down.weight"))?),
                )?,
                feed_forward_w3: load_err(
                    self.qmat(tensor(&mut file, &format!("{prefix}.ffn_up.weight"))?),
                )?,
            };

            let attention_norm = load_err(RmsNorm::from_qtensor(
                tensor(&mut file, &format!("{prefix}.attn_norm.weight"))?,
                cfg.rms_eps,
            ))?;
            let ffn_norm = load_err(RmsNorm::from_qtensor(
                tensor(&mut file, &format!("{prefix}.ffn_norm.weight"))?,
                cfg.rms_eps,
            ))?;

            layers.push(LayerWeights {
                attention_wq: load_err(self.qmat(attention_wq))?,
                attention_wk: load_err(self.qmat(attention_wk))?,
                attention_wv: load_err(self.qmat(attention_wv))?,
                attention_bq,
                attention_bk,
                attention_bv,
                attention_wo: load_err(self.qmat(attention_wo))?,
                attention_norm,
                mlp,
                ffn_norm,
                n_head: cfg.n_heads,
                n_kv_head: cfg.n_kv_heads,
                head_dim: cfg.head_dim,
                cos: cos.clone(),
                sin: sin.clone(),
                neg_inf: neg_inf.clone(),
                kv_cache: None,
            });
        }

        self.state = Some(Loaded {
            layers,
            embedding,
            head,
            hidden_size: cfg.hidden_size,
        });
        Ok(())
    }

    fn forward(
        &mut self,
        hidden: TensorData,
        positions: Positions,
    ) -> Result<TensorData, BackendError> {
        let state = self.state.as_mut().ok_or(BackendError::NotLoaded)?;
        if hidden.shape() != [1, positions.len, state.hidden_size] {
            return Err(BackendError::Execution(format!(
                "forward expects hidden [1, {}, {}], got {:?}",
                positions.len,
                state.hidden_size,
                hidden.shape()
            )));
        }
        let index_pos = positions.start;
        let seq_len = positions.len;

        let mask = if seq_len == 1 {
            None
        } else {
            Some(exec(build_causal_mask(seq_len, index_pos, &self.device))?)
        };

        let mut layer_in = to_candle(&hidden, &self.device)?;
        for layer in state.layers.iter_mut() {
            let x = layer_in;
            let residual = &x;
            let x = exec(layer.attention_norm.forward(&x))?;
            let attn = exec(layer.forward_attn(&x, mask.as_ref(), index_pos))?;
            let x = exec(attn + residual)?;

            let residual = &x;
            let x = exec(layer.ffn_norm.forward(&x))?;
            let x = exec(layer.mlp.forward(&x))?;
            layer_in = exec(x + residual)?;
        }
        from_candle(&layer_in)
    }

    fn reset(&mut self) -> Result<(), BackendError> {
        if let Some(state) = self.state.as_mut() {
            for layer in state.layers.iter_mut() {
                layer.kv_cache = None;
            }
        }
        Ok(())
    }

    fn embed(&mut self, tokens: &[u32]) -> Result<TensorData, BackendError> {
        let state = self.state.as_ref().ok_or(BackendError::NotLoaded)?;
        let embedding = state
            .embedding
            .as_ref()
            .ok_or(BackendError::Unsupported("embed"))?;
        let x = exec(Tensor::new(tokens, &self.device))?;
        let x = exec(x.reshape((1, tokens.len())))?;
        let x = exec(embedding.forward(&x))?;
        from_candle(&x)
    }

    fn lm_head(&mut self, hidden_last: TensorData) -> Result<TensorData, BackendError> {
        let state = self.state.as_ref().ok_or(BackendError::NotLoaded)?;
        let (norm, output) = state
            .head
            .as_ref()
            .ok_or(BackendError::Unsupported("lm_head"))?;
        let x = to_candle(&hidden_last, &self.device)?; // [1, 1, hidden]
        let x = exec(norm.forward(&x))?;
        let x = exec(x.i((.., 0, ..)))?; // [1, hidden]
        let logits = exec(output.forward(&x))?; // [1, vocab]
        let logits = exec(logits.to_dtype(DType::F32))?;
        from_candle(&logits)
    }
}

fn precomput_freqs_cis(
    head_dim: usize,
    freq_base: f32,
    context_length: usize,
    device: &Device,
) -> candle_core::Result<(Tensor, Tensor)> {
    let theta: Vec<_> = (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx_theta = Tensor::arange(0, context_length as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((context_length, 1))?
        .matmul(&theta.reshape((1, theta.elem_count()))?)?;
    let cos = idx_theta.cos()?;
    let sin = idx_theta.sin()?;
    Ok((cos, sin))
}
