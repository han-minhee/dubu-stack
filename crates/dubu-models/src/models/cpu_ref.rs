use dubu_core::core::{DType, dequantize_row};
use dubu_core::gguf::{GgmlType, GgufFile};
use half::{bf16, f16};

use crate::models::config::{ModelConfig, ModelError, Result};

/// Pure-Rust `f32` CPU reference implementation over the exact same `GgufFile`,
/// used for end-to-end numerical parity verification of GPU kernels & model execution.
pub struct CpuReferenceModel {
    pub config: ModelConfig,
    pub token_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: Option<Vec<f32>>,
    pub layers: Vec<CpuLayer>,
}

pub struct CpuLayer {
    pub attn_norm: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub o_proj: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

impl CpuReferenceModel {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let config = ModelConfig::from_gguf(gguf)?;
        if config.n_experts > 0 {
            return Err(ModelError::Unsupported(
                "CPU reference supports dense layers".into(),
            ));
        }

        let token_embd = load_matrix_f32(gguf, "token_embd.weight")?;
        let output_norm = load_vec_f32(gguf, "output_norm.weight")?;
        let output = if config.tie_word_embeddings {
            None
        } else {
            Some(load_matrix_f32(gguf, "output.weight")?)
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for l in 0..config.n_layers {
            layers.push(CpuLayer {
                attn_norm: load_vec_f32(gguf, &format!("blk.{l}.attn_norm.weight"))?,
                q_proj: load_matrix_f32(gguf, &format!("blk.{l}.attn_q.weight"))?,
                k_proj: load_matrix_f32(gguf, &format!("blk.{l}.attn_k.weight"))?,
                v_proj: load_matrix_f32(gguf, &format!("blk.{l}.attn_v.weight"))?,
                q_bias: load_opt_vec(gguf, &format!("blk.{l}.attn_q.bias"))?,
                k_bias: load_opt_vec(gguf, &format!("blk.{l}.attn_k.bias"))?,
                v_bias: load_opt_vec(gguf, &format!("blk.{l}.attn_v.bias"))?,
                q_norm: load_opt_vec(gguf, &format!("blk.{l}.attn_q_norm.weight"))?,
                k_norm: load_opt_vec(gguf, &format!("blk.{l}.attn_k_norm.weight"))?,
                o_proj: load_matrix_f32(gguf, &format!("blk.{l}.attn_output.weight"))?,
                ffn_norm: load_vec_f32(gguf, &format!("blk.{l}.ffn_norm.weight"))?,
                gate: load_matrix_f32(gguf, &format!("blk.{l}.ffn_gate.weight"))?,
                up: load_matrix_f32(gguf, &format!("blk.{l}.ffn_up.weight"))?,
                down: load_matrix_f32(gguf, &format!("blk.{l}.ffn_down.weight"))?,
            });
        }

        Ok(Self {
            config,
            token_embd,
            output_norm,
            output,
            layers,
        })
    }

    pub fn forward(&self, tokens: &[u32]) -> Vec<f32> {
        let batch = tokens.len();
        let h = self.config.hidden_size;
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let hd = self.config.head_dim;
        let eps = self.config.rms_norm_eps;

        let mut x = vec![0.0f32; batch * h];
        for (b, &tok) in tokens.iter().enumerate() {
            let off = (tok as usize) * h;
            x[b * h..(b + 1) * h].copy_from_slice(&self.token_embd[off..off + h]);
        }

        for layer in &self.layers {
            let mut normed = vec![0.0f32; batch * h];
            for b in 0..batch {
                cpu_rms_norm(
                    &x[b * h..(b + 1) * h],
                    &layer.attn_norm,
                    &mut normed[b * h..(b + 1) * h],
                    eps,
                );
            }

            let mut q = cpu_matmul(&normed, &layer.q_proj, batch, q_dim, h);
            let mut k = cpu_matmul(&normed, &layer.k_proj, batch, kv_dim, h);
            let mut v = cpu_matmul(&normed, &layer.v_proj, batch, kv_dim, h);

            if let Some(qb) = &layer.q_bias {
                add_bias(&mut q, qb, batch, q_dim);
            }
            if let Some(kb) = &layer.k_bias {
                add_bias(&mut k, kb, batch, kv_dim);
            }
            if let Some(vb) = &layer.v_bias {
                add_bias(&mut v, vb, batch, kv_dim);
            }

            for b in 0..batch {
                for head in 0..self.config.n_heads {
                    let off = (b * self.config.n_heads + head) * hd;
                    if let Some(qn) = &layer.q_norm {
                        let tmp = q[off..off + hd].to_vec();
                        cpu_rms_norm(&tmp, qn, &mut q[off..off + hd], eps);
                    }
                    apply_rope(
                        &mut q[off..off + hd],
                        b,
                        self.config.rope_theta,
                        self.config.rope_neox,
                    );
                }
                for head in 0..self.config.n_kv_heads {
                    let off = (b * self.config.n_kv_heads + head) * hd;
                    if let Some(kn) = &layer.k_norm {
                        let tmp = k[off..off + hd].to_vec();
                        cpu_rms_norm(&tmp, kn, &mut k[off..off + hd], eps);
                    }
                    apply_rope(
                        &mut k[off..off + hd],
                        b,
                        self.config.rope_theta,
                        self.config.rope_neox,
                    );
                }
            }

            let mut attn_out = vec![0.0f32; batch * q_dim];
            let gqa = self.config.n_heads / self.config.n_kv_heads;
            let scale = 1.0 / (hd as f32).sqrt();
            for b in 0..batch {
                for head in 0..self.config.n_heads {
                    let kv_h = head / gqa;
                    let qh = &q[(b * self.config.n_heads + head) * hd
                        ..(b * self.config.n_heads + head + 1) * hd];
                    let mut scores = Vec::with_capacity(b + 1);
                    for t in 0..=b {
                        let kh = &k[(t * self.config.n_kv_heads + kv_h) * hd
                            ..(t * self.config.n_kv_heads + kv_h + 1) * hd];
                        let s: f32 =
                            qh.iter().zip(kh.iter()).map(|(a, c)| a * c).sum::<f32>() * scale;
                        scores.push(s);
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    let dst = &mut attn_out[(b * self.config.n_heads + head) * hd
                        ..(b * self.config.n_heads + head + 1) * hd];
                    for (t, &e) in exps.iter().enumerate() {
                        let p = e / sum;
                        let vh = &v[(t * self.config.n_kv_heads + kv_h) * hd
                            ..(t * self.config.n_kv_heads + kv_h + 1) * hd];
                        for d in 0..hd {
                            dst[d] += p * vh[d];
                        }
                    }
                }
            }

            let o_out = cpu_matmul(&attn_out, &layer.o_proj, batch, h, q_dim);
            for i in 0..batch * h {
                x[i] += o_out[i];
            }

            let mut ffn_in = vec![0.0f32; batch * h];
            for b in 0..batch {
                cpu_rms_norm(
                    &x[b * h..(b + 1) * h],
                    &layer.ffn_norm,
                    &mut ffn_in[b * h..(b + 1) * h],
                    eps,
                );
            }
            let gate = cpu_matmul(
                &ffn_in,
                &layer.gate,
                batch,
                self.config.intermediate_size,
                h,
            );
            let up = cpu_matmul(&ffn_in, &layer.up, batch, self.config.intermediate_size, h);
            let act: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let down = cpu_matmul(&act, &layer.down, batch, h, self.config.intermediate_size);
            for i in 0..batch * h {
                x[i] += down[i];
            }
        }

        let last = &x[(batch - 1) * h..batch * h];
        let mut final_norm = vec![0.0f32; h];
        cpu_rms_norm(last, &self.output_norm, &mut final_norm, eps);
        let lm_head = self.output.as_ref().unwrap_or(&self.token_embd);
        cpu_matmul(&final_norm, lm_head, 1, self.config.vocab_size, h)
    }
}

fn cpu_rms_norm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ss + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn cpu_matmul(x: &[f32], w: &[f32], batch: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * rows];
    for b in 0..batch {
        for r in 0..rows {
            out[b * rows + r] = x[b * cols..(b + 1) * cols]
                .iter()
                .zip(w[r * cols..(r + 1) * cols].iter())
                .map(|(a, c)| a * c)
                .sum();
        }
    }
    out
}

fn add_bias(buf: &mut [f32], bias: &[f32], batch: usize, cols: usize) {
    for b in 0..batch {
        for c in 0..cols {
            buf[b * cols + c] += bias[c];
        }
    }
}

fn apply_rope(v: &mut [f32], pos: usize, theta: f32, neox: bool) {
    let hd = v.len();
    let half = hd / 2;
    let orig = v.to_vec();
    for i in 0..half {
        let freq = theta.powf(-2.0 * (i as f32) / (hd as f32));
        let angle = (pos as f32) * freq;
        let (s, c) = angle.sin_cos();
        if neox {
            let x0 = orig[i];
            let x1 = orig[i + half];
            v[i] = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        } else {
            let x0 = orig[i * 2];
            let x1 = orig[i * 2 + 1];
            v[i * 2] = x0 * c - x1 * s;
            v[i * 2 + 1] = x0 * s + x1 * c;
        }
    }
}

fn load_opt_vec(gguf: &GgufFile, name: &str) -> Result<Option<Vec<f32>>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(load_vec_f32(gguf, name)?))
    } else {
        Ok(None)
    }
}

fn load_vec_f32(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = gguf.tensor_info(name)?;
    let raw = gguf.tensor_bytes(name)?;
    let n = info.n_elements();
    let mut out = vec![0.0f32; n];
    match info.ggml_type {
        GgmlType::F32 => {
            for (i, c) in raw[..n * 4].as_chunks::<4>().0.iter().enumerate() {
                out[i] = f32::from_le_bytes(*c);
            }
        }
        GgmlType::F16 => {
            for (i, c) in raw[..n * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = f16::from_le_bytes(*c).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (i, c) in raw[..n * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = bf16::from_le_bytes(*c).to_f32();
            }
        }
        other => {
            return Err(ModelError::Unsupported(format!(
                "cpu ref vector {name} type {other:?}"
            )));
        }
    }
    Ok(out)
}

fn load_matrix_f32(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let dtype = info.ggml_type.to_dtype()?;
    let raw = gguf.tensor_bytes(name)?;
    let row_bytes = DType::row_bytes(dtype, cols)?;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_row(
            dtype,
            &raw[r * row_bytes..(r + 1) * row_bytes],
            &mut out[r * cols..(r + 1) * cols],
        )?;
    }
    Ok(out)
}
