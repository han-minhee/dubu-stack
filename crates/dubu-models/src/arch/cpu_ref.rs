#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::config::{FfnActivation, ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{
    ExpertWeights, LoadOptions, prepare_raw_slice, read_f32_vector, upload_matrix,
};
#[allow(unused_imports)]
use cubecl::prelude::*;
#[allow(unused_imports)]
use dubu_core::DType;
#[allow(unused_imports)]
use dubu_dist::{CommBackend, WireDType};
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{GpuBuffer, UmaDevice, activation, moe, sampling, uma_quant_kernels};
#[allow(unused_imports)]
use half::{bf16, f16};
#[allow(unused_imports)]
use rayon::prelude::*;

// ---------- CPU Reference Loaders & Primitives ----------

pub fn cpu_load_matrix(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    cpu_dequant_slice(
        info.ggml_type.to_dtype()?,
        gguf.tensor_bytes(name)?,
        rows,
        cols,
    )
}

pub fn cpu_load_opt_matrix(gguf: &GgufFile, name: &str) -> Result<Option<Vec<f32>>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(cpu_load_matrix(gguf, name)?))
    } else {
        Ok(None)
    }
}

pub fn cpu_load_vec_any(gguf: &GgufFile, names: &[&str]) -> Result<Vec<f32>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return read_f32_vector(gguf, name);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing tensor (tried: {})",
        names.join(", ")
    )))
}

pub fn cpu_load_opt_vec_any(gguf: &GgufFile, names: &[&str]) -> Result<Option<Vec<f32>>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return Ok(Some(read_f32_vector(gguf, name)?));
        }
    }
    Ok(None)
}

pub fn cpu_load_opt_matrix_any(gguf: &GgufFile, names: &[&str]) -> Result<Option<Vec<f32>>> {
    for &name in names {
        if gguf.tensors.contains_key(name) {
            return cpu_load_opt_matrix(gguf, name);
        }
    }
    Ok(None)
}

pub fn cpu_load_3d_slices(gguf: &GgufFile, name: &str) -> Result<Vec<Vec<f32>>> {
    let info = gguf.tensor_info(name)?;
    let (slices, rows, cols) = info.shape_3d()?;
    let dt = info.ggml_type.to_dtype()?;
    let mut out = Vec::with_capacity(slices);
    for s in 0..slices {
        let raw = gguf.tensor_3d_slice_bytes(name, s)?;
        out.push(cpu_dequant_slice(dt, raw, rows, cols)?);
    }
    Ok(out)
}

pub fn cpu_dequant_slice(dtype: DType, raw: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; rows * cols];
    match dtype {
        DType::F32 => {
            for (i, c) in raw[..rows * cols * 4].as_chunks::<4>().0.iter().enumerate() {
                out[i] = f32::from_le_bytes(*c);
            }
        }
        DType::F16 => {
            for (i, c) in raw[..rows * cols * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = f16::from_le_bytes(*c).to_f32();
            }
        }
        DType::BF16 => {
            for (i, c) in raw[..rows * cols * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = bf16::from_le_bytes(*c).to_f32();
            }
        }
        other => {
            let rb = other.row_bytes(cols)?;
            for r in 0..rows {
                dubu_core::dequantize_row(
                    other,
                    &raw[r * rb..(r + 1) * rb],
                    &mut out[r * cols..(r + 1) * cols],
                )?;
            }
        }
    }
    Ok(out)
}

pub struct CpuExpert {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

pub enum CpuFrontierFfn {
    Dense {
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
        inter: usize,
    },
    Moe {
        router: Vec<f32>,
        exp_probs_b: Option<Vec<f32>>,
        experts: Vec<CpuExpert>,
        inter: usize,
        shared_gate: Option<Vec<f32>>,
        shared_up: Option<Vec<f32>>,
        shared_down: Option<Vec<f32>>,
        shared_gate_inp: Option<Vec<f32>>,
        shared_inter: usize,
    },
}

pub fn cpu_load_frontier_ffn(
    gguf: &GgufFile,
    l: usize,
    cfg: &ModelConfig,
) -> Result<CpuFrontierFfn> {
    let h = cfg.hidden_size;
    let is_dense = cfg.n_experts == 0 || l < cfg.frontier.n_layer_dense_lead;
    if is_dense {
        let gate_name = format!("blk.{l}.ffn_gate.weight");
        let (inter, _) = gguf.tensor_info(&gate_name)?.matrix_shape()?;
        return Ok(CpuFrontierFfn::Dense {
            gate: cpu_load_matrix(gguf, &gate_name)?,
            up: cpu_load_matrix(gguf, &format!("blk.{l}.ffn_up.weight"))?,
            down: cpu_load_matrix(gguf, &format!("blk.{l}.ffn_down.weight"))?,
            inter,
        });
    }
    let router = cpu_load_matrix(gguf, &format!("blk.{l}.ffn_gate_inp.weight"))?;
    let exp_probs_b = load_opt_host_vec(gguf, &format!("blk.{l}.exp_probs_b.bias"))?
        .or(load_opt_host_vec(
            gguf,
            &format!("blk.{l}.ffn_exp_probs_b"),
        )?)
        .or(load_opt_host_vec(
            gguf,
            &format!("blk.{l}.ffn_exp_probs_b.weight"),
        )?);

    let mut experts = Vec::with_capacity(cfg.n_experts);
    let inter: usize;
    let gate_up_3d = format!("blk.{l}.ffn_gate_up_exps.weight");
    let gate_3d = format!("blk.{l}.ffn_gate_exps.weight");
    let up_3d = format!("blk.{l}.ffn_up_exps.weight");
    let down_3d = format!("blk.{l}.ffn_down_exps.weight");

    if gguf.tensors.contains_key(&gate_up_3d) && gguf.tensors.contains_key(&down_3d) {
        let gu_info = gguf.tensor_info(&gate_up_3d)?;
        let (slices, total_rows, cols) = gu_info.shape_3d()?;
        inter = total_rows / 2;
        let down_info = gguf.tensor_info(&down_3d)?;
        let (_, dr, dc) = down_info.shape_3d()?;
        for e in 0..slices.min(cfg.n_experts) {
            let gu_raw = gguf.tensor_3d_slice_bytes(&gate_up_3d, e)?;
            let hb = gu_raw.len() / 2;
            let dt = gu_info.ggml_type.to_dtype()?;
            experts.push(CpuExpert {
                gate: cpu_dequant_slice(dt, &gu_raw[..hb], inter, cols)?,
                up: cpu_dequant_slice(dt, &gu_raw[hb..], inter, cols)?,
                down: cpu_dequant_slice(
                    down_info.ggml_type.to_dtype()?,
                    gguf.tensor_3d_slice_bytes(&down_3d, e)?,
                    dr,
                    dc,
                )?,
            });
        }
    } else if gguf.tensors.contains_key(&gate_3d) {
        let info = gguf.tensor_info(&gate_3d)?;
        inter = info.shape_3d()?.1;
        let gates = cpu_load_3d_slices(gguf, &gate_3d)?;
        let ups = cpu_load_3d_slices(gguf, &up_3d)?;
        let downs = cpu_load_3d_slices(gguf, &down_3d)?;
        for ((g, u), d) in gates.into_iter().zip(ups).zip(downs) {
            experts.push(CpuExpert {
                gate: g,
                up: u,
                down: d,
            });
        }
    } else {
        let (r, _) = gguf
            .tensor_info(&format!("blk.{l}.ffn_gate.0.weight"))?
            .matrix_shape()?;
        inter = r;
        for e in 0..cfg.n_experts {
            experts.push(CpuExpert {
                gate: cpu_load_matrix(gguf, &format!("blk.{l}.ffn_gate.{e}.weight"))?,
                up: cpu_load_matrix(gguf, &format!("blk.{l}.ffn_up.{e}.weight"))?,
                down: cpu_load_matrix(gguf, &format!("blk.{l}.ffn_down.{e}.weight"))?,
            });
        }
    }
    let shared_gate = cpu_load_opt_matrix(gguf, &format!("blk.{l}.ffn_gate_shexp.weight"))?;
    let shared_up = cpu_load_opt_matrix(gguf, &format!("blk.{l}.ffn_up_shexp.weight"))?;
    let shared_down = cpu_load_opt_matrix(gguf, &format!("blk.{l}.ffn_down_shexp.weight"))?;
    let shared_gate_inp = cpu_load_opt_matrix(gguf, &format!("blk.{l}.ffn_gate_inp_shexp.weight"))?;
    let shared_inter = shared_gate
        .as_ref()
        .map(|g| g.len() / h)
        .unwrap_or(cfg.frontier.shared_intermediate_size);

    Ok(CpuFrontierFfn::Moe {
        router,
        exp_probs_b,
        experts,
        inter,
        shared_gate,
        shared_up,
        shared_down,
        shared_gate_inp,
        shared_inter,
    })
}

pub fn cpu_matmul(a: &[f32], b: &[f32], batch: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * rows];
    for t in 0..batch {
        let xr = &a[t * cols..(t + 1) * cols];
        for r in 0..rows {
            let wr = &b[r * cols..(r + 1) * cols];
            out[t * rows + r] = xr.iter().zip(wr.iter()).map(|(x, w)| x * w).sum();
        }
    }
    out
}

pub fn cpu_rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
}

pub fn cpu_rms_norm_no_weight(x: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().map(|&a| a * inv).collect()
}

pub fn cpu_l2_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().map(|&a| a * inv).collect()
}

pub fn cpu_l2_clip(x: &[f32], scale: Option<&[f32]>, thresh: f32, eps: f32) -> Vec<f32> {
    let norm = (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    let c = (thresh / norm).min(1.0);
    x.iter()
        .enumerate()
        .map(|(i, &v)| v * scale.map(|s| s[i]).unwrap_or(1.0) * c)
        .collect()
}

pub fn cpu_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn cpu_gelu_tanh(g: f32) -> f32 {
    let t = (0.797_884_6_f32 * (g + 0.044715 * g * g * g)).tanh();
    0.5 * g * (1.0 + t)
}

pub fn cpu_apply_ffn_act(cfg: &ModelConfig, gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| match cfg.frontier.ffn_activation {
            FfnActivation::SwiGlu => (g * cpu_sigmoid(g)) * u,
            FfnActivation::GeGlu => cpu_gelu_tanh(g) * u,
            FfnActivation::SwiGluOai => {
                let lim = cfg.frontier.swiglu_oai_limit;
                let a = cfg.frontier.swiglu_oai_alpha;
                let gc = g.min(lim);
                let uc = u.clamp(-lim, lim);
                gc * cpu_sigmoid(a * gc) * (uc + 1.0)
            }
            FfnActivation::SiTu => {
                let b = cfg.frontier.inkling2.situ_beta;
                let lb = cfg.frontier.inkling2.situ_linear_beta;
                let act = b * (g / b).tanh() * cpu_sigmoid(g);
                let uu = if lb > 0.0 { lb * (u / lb).tanh() } else { u };
                act * uu
            }
            FfnActivation::SwiGluClamped => {
                let lim = cfg.frontier.swiglu_clamp_limit;
                let gc = g.min(lim);
                let uc = u.clamp(-lim, lim);
                (gc * cpu_sigmoid(gc)) * uc
            }
            FfnActivation::ReluSqrClamped => {
                let lim = cfg.frontier.nemochonk.relu_sqr_limit;
                if u <= 0.0 {
                    0.0
                } else {
                    let c = lim * (u / lim).tanh();
                    c * c
                }
            }
        })
        .collect()
}

pub fn cpu_forward_ffn(
    cfg: &ModelConfig,
    ffn: &CpuFrontierFfn,
    inp: &[f32],
    router_inp: Option<&[f32]>,
    batch: usize,
) -> Vec<f32> {
    let h = cfg.hidden_size;
    match ffn {
        CpuFrontierFfn::Dense {
            gate,
            up,
            down,
            inter,
        } => {
            let g = cpu_matmul(inp, gate, batch, *inter, h);
            let u = cpu_matmul(inp, up, batch, *inter, h);
            let act = cpu_apply_ffn_act(cfg, &g, &u);
            cpu_matmul(&act, down, batch, h, *inter)
        }
        CpuFrontierFfn::Moe {
            router,
            exp_probs_b,
            experts,
            inter,
            shared_gate,
            shared_up,
            shared_down,
            shared_gate_inp,
            shared_inter,
        } => {
            let n_exp = experts.len();
            let k_used = cfg.n_experts_used.min(n_exp).max(1);
            let r_src = router_inp.unwrap_or(inp);
            let mut out = vec![0.0f32; batch * h];
            for t in 0..batch {
                let x_row = &inp[t * h..(t + 1) * h];
                let r_row = &r_src[t * h..(t + 1) * h];
                let logits = cpu_matmul(r_row, router, 1, n_exp, h);
                let weights: Vec<f32> = if cfg.arch == crate::config::ModelArch::DeepSeekV41
                    && cfg.frontier.deepseek41.scoring_func == "sqrtsoftplus"
                {
                    logits
                        .iter()
                        .map(|&v| (v.max(0.0) + (-v.abs()).exp().ln_1p()).sqrt())
                        .collect()
                } else if cfg.frontier.expert_gating_sigmoid {
                    logits.iter().map(|&v| cpu_sigmoid(v)).collect()
                } else {
                    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
                    let sm: f32 = ex.iter().sum();
                    ex.into_iter().map(|v| v / sm).collect()
                };
                let mut scored: Vec<(usize, f32)> = (0..n_exp)
                    .map(|i| {
                        (
                            i,
                            weights[i] + exp_probs_b.as_ref().map(|b| b[i]).unwrap_or(0.0),
                        )
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                let sel: Vec<(usize, f32)> = scored[..k_used]
                    .iter()
                    .map(|&(id, _)| (id, weights[id]))
                    .collect();
                let sum_w: f32 = sel.iter().map(|&(_, w)| w).sum();
                let scale = cfg.frontier.expert_weights_scale;

                for (ex_id, w) in sel {
                    let eff_w = if cfg.frontier.expert_weights_norm && k_used > 1 {
                        (w / sum_w.max(1e-9)) * scale
                    } else {
                        w * scale
                    };
                    let ex = &experts[ex_id];
                    let g = cpu_matmul(x_row, &ex.gate, 1, *inter, h);
                    let u = cpu_matmul(x_row, &ex.up, 1, *inter, h);
                    let act = cpu_apply_ffn_act(cfg, &g, &u);
                    let y = cpu_matmul(&act, &ex.down, 1, h, *inter);
                    for d in 0..h {
                        out[t * h + d] += eff_w * y[d];
                    }
                }

                if let (Some(sg), Some(su), Some(sd)) = (shared_gate, shared_up, shared_down) {
                    let g = cpu_matmul(x_row, sg, 1, *shared_inter, h);
                    let u = cpu_matmul(x_row, su, 1, *shared_inter, h);
                    let act: Vec<f32> = g
                        .iter()
                        .zip(u.iter())
                        .map(|(&gv, &uv)| gv * cpu_sigmoid(gv) * uv)
                        .collect();
                    let y = cpu_matmul(&act, sd, 1, h, *shared_inter);
                    let gs = if let Some(gi) = shared_gate_inp {
                        cpu_sigmoid(cpu_matmul(x_row, gi, 1, 1, h)[0])
                    } else {
                        1.0
                    };
                    for d in 0..h {
                        out[t * h + d] += gs * y[d];
                    }
                }
            }
            out
        }
    }
}

pub fn cpu_rope_ex(
    v: &mut [f32],
    pos: usize,
    rot_dim: usize,
    rope_offset: usize,
    theta: f32,
    neox: bool,
    inverse: bool,
    custom_freqs: Option<&[f32]>,
) {
    if rot_dim < 2 {
        return;
    }
    let slice = &mut v[rope_offset..rope_offset + rot_dim];
    let half = rot_dim / 2;
    for pair_idx in 0..half {
        let base_freq = theta.powf(-2.0 * (pair_idx as f32) / (rot_dim as f32));
        let inv_freq = if let Some(freqs) = custom_freqs {
            let ff = freqs[pair_idx];
            if !ff.is_finite() || ff > 1.0e20 {
                0.0
            } else {
                base_freq / ff
            }
        } else {
            base_freq
        };
        let angle = (pos as f32) * inv_freq;
        let cos_a = angle.cos();
        let sin_a = if inverse { -angle.sin() } else { angle.sin() };
        let (i0, i1) = if neox {
            (pair_idx, pair_idx + half)
        } else {
            (pair_idx * 2, pair_idx * 2 + 1)
        };
        let x0 = slice[i0];
        let x1 = slice[i1];
        slice[i0] = x0 * cos_a - x1 * sin_a;
        slice[i1] = x0 * sin_a + x1 * cos_a;
    }
}

/// CPU reference LayerNorm over `[batch, w.len()]` flattened input with bias.
pub(crate) fn cpu_layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = w.len();
    let batch = x.len() / n;
    let mut out = vec![0.0f32; x.len()];
    for t in 0..batch {
        let row = &x[t * n..(t + 1) * n];
        let mean: f32 = row.iter().sum::<f32>() / (n as f32);
        let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (n as f32);
        let inv = 1.0 / (var + eps).sqrt();
        for d in 0..n {
            out[t * n + d] = (row[d] - mean) * inv * w[d] + b[d];
        }
    }
    out
}
