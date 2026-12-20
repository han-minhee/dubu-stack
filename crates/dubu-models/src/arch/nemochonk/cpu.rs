#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use super::{
    PackedMoeProj, add_inplace, copy_slice, cpu_dequant_slice, cpu_load_matrix, cpu_matmul,
    cpu_rms_norm, cpu_sigmoid, linear_blocksum, linear_normed_group, load_matrix,
    load_packed_moe_proj, load_vec, scatter_strided_cols, tp_allreduce_f32_inplace,
    upload_q8_0_soa_moe,
};
#[allow(unused_imports)]
use crate::config::{ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::dist::DistContext;
#[allow(unused_imports)]
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_packed_moe, load_shard_vec, prepare_raw_slice,
    read_f32_vector, upload_matrix,
};
#[allow(unused_imports)]
use dubu_core::{DType, DubuShardFile};
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, deltanet, hyperconn, indexer, moe, norm, rope,
    uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::time::Instant;

// ---------- CPU Reference Implementation (Parity & Golden Diffs) ----------

pub enum CpuNemoChonkAttn {
    Gdp {
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wg: Vec<f32>,
        wo: Vec<f32>,
        ssm_conv1d: Vec<f32>,
        ssm_alpha: Vec<f32>,
        ssm_beta: Vec<f32>,
        ssm_a: Vec<f32>,
        ssm_dt_b: Vec<f32>,
        ssm_norm: Vec<f32>,
        n_heads: usize,
        d_k: usize,
        d_v: usize,
        r_steps: usize,
        conv_k: usize,
    },
    Mqa {
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        indexer_q_norm: Vec<f32>,
        indexer_q_norm_b: Vec<f32>,
        indexer_k_norm: Vec<f32>,
        indexer_k_norm_b: Vec<f32>,
        indexer_attn_q_b: Vec<f32>,
        indexer_attn_k: Vec<f32>,
        indexer_proj: Vec<f32>,
    },
}

#[allow(clippy::large_enum_variant)]
pub enum CpuNemoChonkFfn {
    Dense {
        up: Vec<f32>,
        down: Vec<f32>,
        inter: usize,
    },
    LatentMoe {
        hc_moe_read: Option<Vec<f32>>,
        pre_exp_norm: Option<Vec<f32>>,
        gate_inp: Vec<f32>,
        exp_probs_b: Vec<f32>,
        latent_down: Vec<f32>,
        latent_up: Vec<f32>,
        routed_norm: Vec<f32>,
        up_exps: Vec<f32>,
        down_exps: Vec<f32>,
        shexp_up: Vec<f32>,
        shexp_down: Vec<f32>,
        d_ff_exp: usize,
    },
}

pub struct CpuNemoChonkLayer {
    pub attn_norm: Vec<f32>,
    pub hc_attn_read: Vec<f32>,
    pub hc_attn_write: Vec<f32>,
    pub hc_attn_mix: Vec<f32>,
    pub attn: CpuNemoChonkAttn,
    pub ffn_norm: Option<Vec<f32>>,
    pub hc_ffn_read: Option<Vec<f32>>,
    pub hc_ffn_write: Option<Vec<f32>>,
    pub hc_ffn_mix: Option<Vec<f32>>,
    pub ffn: Option<CpuNemoChonkFfn>,
}

pub struct CpuNemoChonkWeights {
    pub embed: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: Vec<f32>,
    pub hc_head_read: Vec<f32>,
    pub layers: Vec<CpuNemoChonkLayer>,
}

#[derive(Default)]
pub struct CpuNemoChonkState {
    pub conv_states: HashMap<usize, Vec<f32>>,
    pub ssm_states: HashMap<usize, Vec<f32>>,
    pub k_cache: HashMap<usize, Vec<Vec<f32>>>,
    pub v_cache: HashMap<usize, Vec<Vec<f32>>>,
    pub ik_cache: HashMap<usize, Vec<Vec<f32>>>,
    pub pos: usize,
}

pub(super) fn cpu_load_3d_all(
    gguf: &GgufFile,
    name: &str,
) -> Result<(Vec<f32>, usize, usize, usize)> {
    let info = gguf.tensor_info(name)?;
    let (s, r, c) = info.shape_3d()?;
    let dt = info.ggml_type.to_dtype()?;
    let raw = gguf.tensor_bytes(name)?;
    let f32s = cpu_dequant_slice(dt, raw, s * r, c)?;
    Ok((f32s, s, r, c))
}

pub(super) fn cpu_rms_norm_batch(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = w.len();
    let batch = x.len() / n;
    let mut out = Vec::with_capacity(x.len());
    for t in 0..batch {
        out.extend_from_slice(&cpu_rms_norm(&x[t * n..(t + 1) * n], w, eps));
    }
    out
}

pub(super) fn cpu_relu_sqr_clamped(x: f32, limit: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else {
        let c = limit * (x / limit).tanh();
        c * c
    }
}

pub fn cpu_load_nemochonk_weights(
    gguf: &GgufFile,
    cfg: &ModelConfig,
) -> Result<CpuNemoChonkWeights> {
    let nc = &cfg.frontier.nemochonk;
    let embed = cpu_load_matrix(gguf, "token_embd.weight")?;
    let output_norm = read_f32_vector(gguf, "output_norm.weight")?;
    let output = if gguf.tensors.contains_key("output.weight") {
        cpu_load_matrix(gguf, "output.weight")?
    } else {
        embed.clone()
    };
    let hc_head_read = read_f32_vector(gguf, "hc_head_read.weight")?;
    let mut layers = Vec::with_capacity(cfg.n_layers);

    for l in 0..cfg.n_layers {
        let pfx = format!("blk.{l}");
        let attn_norm = read_f32_vector(gguf, &format!("{pfx}.attn_norm.weight"))?;
        let hc_attn_read = read_f32_vector(gguf, &format!("{pfx}.hc_attn_read.weight"))?;
        let hc_attn_write = read_f32_vector(gguf, &format!("{pfx}.hc_attn_write.weight"))?;
        let hc_attn_mix = read_f32_vector(gguf, &format!("{pfx}.hc_attn_mix.weight"))?;

        let attn = if nc.is_gdp.get(l).copied().unwrap_or(false) {
            let ssm_a = if gguf.tensors.contains_key(&format!("{pfx}.ssm_a.weight")) {
                read_f32_vector(gguf, &format!("{pfx}.ssm_a.weight"))?
            } else {
                read_f32_vector(gguf, &format!("{pfx}.ssm_a"))?
            };
            CpuNemoChonkAttn::Gdp {
                wq: cpu_load_matrix(gguf, &format!("{pfx}.attn_q.weight"))?,
                wk: cpu_load_matrix(gguf, &format!("{pfx}.attn_k.weight"))?,
                wv: cpu_load_matrix(gguf, &format!("{pfx}.attn_v.weight"))?,
                wg: cpu_load_matrix(gguf, &format!("{pfx}.attn_gate.weight"))?,
                wo: cpu_load_matrix(gguf, &format!("{pfx}.attn_output.weight"))?,
                ssm_conv1d: read_f32_vector(gguf, &format!("{pfx}.ssm_conv1d.weight"))?,
                ssm_alpha: cpu_load_matrix(gguf, &format!("{pfx}.ssm_alpha.weight"))?,
                ssm_beta: cpu_load_matrix(gguf, &format!("{pfx}.ssm_beta.weight"))?,
                ssm_a,
                ssm_dt_b: read_f32_vector(gguf, &format!("{pfx}.ssm_dt.bias"))?,
                ssm_norm: read_f32_vector(gguf, &format!("{pfx}.ssm_norm.weight"))?,
                n_heads: nc.ssm_n_heads,
                d_k: nc.ssm_d_k,
                d_v: nc.ssm_d_v,
                r_steps: nc.ssm_r_steps,
                conv_k: nc.ssm_conv_kernel,
            }
        } else {
            CpuNemoChonkAttn::Mqa {
                wq: cpu_load_matrix(gguf, &format!("{pfx}.attn_q.weight"))?,
                wk: cpu_load_matrix(gguf, &format!("{pfx}.attn_k.weight"))?,
                wv: cpu_load_matrix(gguf, &format!("{pfx}.attn_v.weight"))?,
                wo: cpu_load_matrix(gguf, &format!("{pfx}.attn_output.weight"))?,
                indexer_q_norm: read_f32_vector(gguf, &format!("{pfx}.indexer.q_norm.weight"))?,
                indexer_q_norm_b: read_f32_vector(gguf, &format!("{pfx}.indexer.q_norm.bias"))?,
                indexer_k_norm: read_f32_vector(gguf, &format!("{pfx}.indexer.k_norm.weight"))?,
                indexer_k_norm_b: read_f32_vector(gguf, &format!("{pfx}.indexer.k_norm.bias"))?,
                indexer_attn_q_b: cpu_load_matrix(gguf, &format!("{pfx}.indexer.attn_q_b.weight"))?,
                indexer_attn_k: cpu_load_matrix(gguf, &format!("{pfx}.indexer.attn_k.weight"))?,
                indexer_proj: cpu_load_matrix(gguf, &format!("{pfx}.indexer.proj.weight"))?,
            }
        };

        let n_ff = nc.layer_ffn_len.get(l).copied().unwrap_or(0);
        let n_ff_exp = nc.layer_expert_ffn_len.get(l).copied().unwrap_or(0);
        let (ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix, ffn) = if n_ff == 0 && n_ff_exp == 0 {
            (None, None, None, None, None)
        } else {
            let fnorm = read_f32_vector(gguf, &format!("{pfx}.ffn_norm.weight"))?;
            let hfr = read_f32_vector(gguf, &format!("{pfx}.hc_ffn_read.weight"))?;
            let hfw = read_f32_vector(gguf, &format!("{pfx}.hc_ffn_write.weight"))?;
            let hfm = read_f32_vector(gguf, &format!("{pfx}.hc_ffn_mix.weight"))?;
            let f = if n_ff_exp == 0 {
                let up = cpu_load_matrix(gguf, &format!("{pfx}.ffn_up.weight"))?;
                let down = cpu_load_matrix(gguf, &format!("{pfx}.ffn_down.weight"))?;
                CpuNemoChonkFfn::Dense {
                    up,
                    down,
                    inter: n_ff,
                }
            } else {
                let (up_exps, _, d_ff_exp, _) =
                    cpu_load_3d_all(gguf, &format!("{pfx}.ffn_up_exps.weight"))?;
                let (down_exps, _, _, _) =
                    cpu_load_3d_all(gguf, &format!("{pfx}.ffn_down_exps.weight"))?;
                CpuNemoChonkFfn::LatentMoe {
                    hc_moe_read: Some(read_f32_vector(gguf, &format!("{pfx}.hc_moe_read.weight"))?),
                    pre_exp_norm: Some(read_f32_vector(
                        gguf,
                        &format!("{pfx}.ffn_pre_exp_norm.weight"),
                    )?),
                    gate_inp: cpu_load_matrix(gguf, &format!("{pfx}.ffn_gate_inp.weight"))?,
                    exp_probs_b: {
                        let cand = format!("{pfx}.exp_probs_b.bias");
                        let key = if gguf.tensors.contains_key(&cand) {
                            cand
                        } else {
                            format!("{pfx}.ffn_exp_probs_b.bias")
                        };
                        read_f32_vector(gguf, &key)?
                    },
                    latent_down: cpu_load_matrix(gguf, &format!("{pfx}.ffn_latent_down.weight"))?,
                    latent_up: cpu_load_matrix(gguf, &format!("{pfx}.ffn_latent_up.weight"))?,
                    routed_norm: read_f32_vector(gguf, &format!("{pfx}.ffn_routed_norm.weight"))?,
                    up_exps,
                    down_exps,
                    shexp_up: cpu_load_matrix(gguf, &format!("{pfx}.ffn_up_shexp.weight"))?,
                    shexp_down: cpu_load_matrix(gguf, &format!("{pfx}.ffn_down_shexp.weight"))?,
                    d_ff_exp,
                }
            };
            (Some(fnorm), Some(hfr), Some(hfw), Some(hfm), Some(f))
        };

        layers.push(CpuNemoChonkLayer {
            attn_norm,
            hc_attn_read,
            hc_attn_write,
            hc_attn_mix,
            attn,
            ffn_norm,
            hc_ffn_read,
            hc_ffn_write,
            hc_ffn_mix,
            ffn,
        });
    }

    Ok(CpuNemoChonkWeights {
        embed,
        output_norm,
        output,
        hc_head_read,
        layers,
    })
}

pub(super) fn cpu_wide_res_read(
    streams: &[f32],
    w: &[f32],
    batch: usize,
    h: usize,
    hc: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * h];
    for t in 0..batch {
        for d in 0..h {
            let mut acc = 0.0f32;
            for s in 0..hc {
                acc += w[s] * streams[(t * hc + s) * h + d];
            }
            out[t * h + d] = acc;
        }
    }
    out
}

pub(super) fn cpu_wide_res_write(
    streams: &mut [f32],
    mix: &[f32],
    w: &[f32],
    upd: &[f32],
    batch: usize,
    h: usize,
    hc: usize,
) {
    let orig = streams.to_vec();
    for t in 0..batch {
        for d in 0..h {
            let u = upd[t * h + d];
            for s in 0..hc {
                let mut acc = w[s] * u;
                for k in 0..hc {
                    acc += mix[s * hc + k] * orig[(t * hc + k) * h + d];
                }
                streams[(t * hc + s) * h + d] = acc;
            }
        }
    }
}

pub fn cpu_forward_nemochonk(
    cfg: &ModelConfig,
    w: &CpuNemoChonkWeights,
    tokens: &[u32],
    state: &mut CpuNemoChonkState,
) -> Vec<f32> {
    let nc = &cfg.frontier.nemochonk;
    let h = cfg.hidden_size;
    let hc = nc.hc_mult.max(1);
    let eps = cfg.rms_norm_eps;
    let batch = tokens.len();

    let mut streams = vec![0.0f32; batch * hc * h];
    for (t, &tok) in tokens.iter().enumerate() {
        let emb = &w.embed[tok as usize * h..(tok as usize + 1) * h];
        for s in 0..hc {
            streams[(t * hc + s) * h..(t * hc + s + 1) * h].copy_from_slice(emb);
        }
    }

    for (l, layer) in w.layers.iter().enumerate() {
        let cur_in = cpu_wide_res_read(&streams, &layer.hc_attn_read, batch, h, hc);
        let cur_normed = cpu_rms_norm_batch(&cur_in, &layer.attn_norm, eps);
        let shortcut_normed = match &layer.ffn {
            Some(CpuNemoChonkFfn::LatentMoe {
                hc_moe_read: Some(mr),
                pre_exp_norm: Some(pn),
                ..
            }) => {
                let sr = cpu_wide_res_read(&streams, mr, batch, h, hc);
                Some(cpu_rms_norm_batch(&sr, pn, eps))
            }
            _ => None,
        };

        let attn_out = match &layer.attn {
            CpuNemoChonkAttn::Gdp {
                wq,
                wk,
                wv,
                wg,
                wo,
                ssm_conv1d,
                ssm_alpha,
                ssm_beta,
                ssm_a,
                ssm_dt_b,
                ssm_norm,
                n_heads,
                d_k,
                d_v,
                r_steps,
                conv_k,
            } => {
                let nh = *n_heads;
                let dk = *d_k;
                let dv = *d_v;
                let r = *r_steps;
                let ck = *conv_k;
                let q_dim = nh * dk;
                let k_dim = r * nh * dk;
                let v_dim = r * nh * dv;
                let channels = q_dim + k_dim + v_dim;

                let qp = cpu_matmul(&cur_normed, wq, batch, q_dim, h);
                let kp = cpu_matmul(&cur_normed, wk, batch, k_dim, h);
                let vp = cpu_matmul(&cur_normed, wv, batch, v_dim, h);
                let mut qkv = vec![0.0f32; batch * channels];
                for t in 0..batch {
                    qkv[t * channels..t * channels + q_dim]
                        .copy_from_slice(&qp[t * q_dim..(t + 1) * q_dim]);
                    qkv[t * channels + q_dim..t * channels + q_dim + k_dim]
                        .copy_from_slice(&kp[t * k_dim..(t + 1) * k_dim]);
                    qkv[t * channels + q_dim + k_dim..t * channels + channels]
                        .copy_from_slice(&vp[t * v_dim..(t + 1) * v_dim]);
                }

                let hist = ck - 1;
                let cstate = state
                    .conv_states
                    .entry(l)
                    .or_insert_with(|| vec![0.0f32; hist * channels]);
                let mut mixed = vec![0.0f32; batch * channels];
                for t in 0..batch {
                    for c in 0..channels {
                        let mut acc = 0.0f32;
                        for k in 0..ck {
                            let xv = if t + k >= hist {
                                qkv[(t + k - hist) * channels + c]
                            } else {
                                cstate[(t + k) * channels + c]
                            };
                            acc += xv * ssm_conv1d[c * ck + k];
                        }
                        mixed[t * channels + c] = acc * cpu_sigmoid(acc);
                    }
                }
                for s in 0..hist {
                    let row = if batch + s >= hist {
                        let src_t = batch + s - hist;
                        qkv[src_t * channels..(src_t + 1) * channels].to_vec()
                    } else {
                        cstate[(batch + s) * channels..(batch + s + 1) * channels].to_vec()
                    };
                    cstate[s * channels..(s + 1) * channels].copy_from_slice(&row);
                }

                let alpha = cpu_matmul(&cur_normed, ssm_alpha, batch, nh, h);
                let beta_raw = cpu_matmul(&cur_normed, ssm_beta, batch, r * nh, h);
                let sstate = state
                    .ssm_states
                    .entry(l)
                    .or_insert_with(|| vec![0.0f32; nh * dv * dk]);
                let q_scale = 1.0 / (dk as f32).sqrt();
                let mut gdp_y = vec![0.0f32; batch * nh * dv];

                for t in 0..batch {
                    let mb = t * channels;
                    for h_i in 0..nh {
                        let q_slice = &mixed[mb + h_i * dk..mb + (h_i + 1) * dk];
                        let qn = (q_slice.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                        let qv: Vec<f32> = q_slice.iter().map(|v| v / qn * q_scale).collect();
                        let st = &mut sstate[h_i * dv * dk..(h_i + 1) * dv * dk];

                        for u in 0..r {
                            let k_off = mb + q_dim + (u * nh + h_i) * dk;
                            let ks = &mixed[k_off..k_off + dk];
                            let kn = (ks.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                            let kv: Vec<f32> = ks.iter().map(|v| v / kn).collect();

                            let v_off = mb + q_dim + k_dim + (u * nh + h_i) * dv;
                            let vs = &mixed[v_off..v_off + dv];

                            let beta = cpu_sigmoid(beta_raw[(t * r + u) * nh + h_i]);
                            let g_log = if u == 0 {
                                let a_in = alpha[t * nh + h_i] + ssm_dt_b[h_i];
                                let sp = a_in.max(0.0) + (1.0 + (-a_in.abs()).exp()).ln();
                                let mut gv = sp * ssm_a[h_i];
                                if nc.ssm_decay_min < 0.0 {
                                    gv = gv.clamp(nc.ssm_decay_min, 0.0);
                                }
                                gv
                            } else {
                                0.0
                            };
                            let decay = g_log.exp();
                            for sv in st.iter_mut() {
                                *sv *= decay;
                            }
                            for j in 0..dv {
                                let row = &mut st[j * dk..(j + 1) * dk];
                                let pred: f32 = row.iter().zip(&kv).map(|(a, b)| a * b).sum();
                                let dval = beta * (vs[j] - pred);
                                for i in 0..dk {
                                    row[i] += kv[i] * dval;
                                }
                                if u == r - 1 {
                                    let out_v: f32 = row.iter().zip(&qv).map(|(a, b)| a * b).sum();
                                    gdp_y[(t * nh + h_i) * dv + j] = out_v;
                                }
                            }
                        }
                    }
                }

                let gate = cpu_matmul(&cur_normed, wg, batch, nh * dv, h);
                let mut gated = vec![0.0f32; batch * nh * dv];
                for t in 0..batch {
                    for h_i in 0..nh {
                        let base = (t * nh + h_i) * dv;
                        let mut ss = 0.0f32;
                        let mut tmp = vec![0.0f32; dv];
                        for d in 0..dv {
                            let gv = gate[base + d];
                            let v = gdp_y[base + d] * (gv * cpu_sigmoid(gv));
                            tmp[d] = v;
                            ss += v * v;
                        }
                        let inv = 1.0 / (ss / dv as f32 + eps).sqrt();
                        for d in 0..dv {
                            gated[base + d] = tmp[d] * inv * ssm_norm[h_i * dv + d];
                        }
                    }
                }
                cpu_matmul(&gated, wo, batch, h, nh * dv)
            }
            CpuNemoChonkAttn::Mqa {
                wq,
                wk,
                wv,
                wo,
                indexer_q_norm,
                indexer_q_norm_b,
                indexer_k_norm,
                indexer_k_norm_b,
                indexer_attn_q_b,
                indexer_attn_k,
                indexer_proj,
            } => {
                let nh = cfg.n_heads;
                let hd = cfg.head_dim;
                let idx_dim = nc.indexer_head_dim;
                let idx_nh = nc.indexer_n_heads;

                let q = cpu_matmul(&cur_normed, wq, batch, nh * hd, h);
                let k = cpu_matmul(&cur_normed, wk, batch, hd, h);
                let v = cpu_matmul(&cur_normed, wv, batch, hd, h);

                let ik_pre = cpu_matmul(&cur_normed, indexer_attn_k, batch, idx_dim, h);
                let ik = crate::arch::cpu_layer_norm(
                    &ik_pre,
                    indexer_k_norm,
                    indexer_k_norm_b,
                    nc.layer_norm_eps,
                );
                let iq_n = crate::arch::cpu_layer_norm(
                    &cur_normed,
                    indexer_q_norm,
                    indexer_q_norm_b,
                    nc.layer_norm_eps,
                );
                let iq = cpu_matmul(&iq_n, indexer_attn_q_b, batch, idx_nh * idx_dim, h);
                let iw_raw = cpu_matmul(&cur_normed, indexer_proj, batch, idx_nh, h);
                let iw_scale = 1.0 / ((idx_nh * idx_dim) as f32).sqrt();

                let kc = state.k_cache.entry(l).or_default();
                let vc = state.v_cache.entry(l).or_default();
                let ikc = state.ik_cache.entry(l).or_default();
                for t in 0..batch {
                    kc.push(k[t * hd..(t + 1) * hd].to_vec());
                    vc.push(v[t * hd..(t + 1) * hd].to_vec());
                    ikc.push(ik[t * idx_dim..(t + 1) * idx_dim].to_vec());
                }

                let total_kv = kc.len();
                let attn_scale = 1.0 / (hd as f32).sqrt();
                let mut a_out = vec![0.0f32; batch * nh * hd];
                for t in 0..batch {
                    let pos_q = state.pos + t;
                    let selected: Vec<usize> = if total_kv <= nc.indexer_top_k {
                        (0..=pos_q).collect()
                    } else {
                        let mut scores = vec![f32::NEG_INFINITY; pos_q + 1];
                        for kp in 0..=pos_q {
                            let mut sum_h = 0.0f32;
                            for hi in 0..idx_nh {
                                let qs = &iq
                                    [(t * idx_nh + hi) * idx_dim..(t * idx_nh + hi + 1) * idx_dim];
                                let dot: f32 = qs.iter().zip(&ikc[kp]).map(|(a, b)| a * b).sum();
                                sum_h += (iw_raw[t * idx_nh + hi] * iw_scale) * dot.max(0.0);
                            }
                            scores[kp] = sum_h;
                        }
                        indexer::select_top_k_indices(&scores, nc.indexer_top_k.min(pos_q + 1))
                    };

                    for head in 0..nh {
                        let qs = &q[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                        let mut logits = Vec::with_capacity(selected.len());
                        let mut mx = f32::NEG_INFINITY;
                        for &kp in &selected {
                            let dot: f32 = qs.iter().zip(&kc[kp]).map(|(a, b)| a * b).sum();
                            let s = dot * attn_scale;
                            mx = mx.max(s);
                            logits.push(s);
                        }
                        let exps: Vec<f32> = logits.iter().map(|&s| (s - mx).exp()).collect();
                        let sum: f32 = exps.iter().sum();
                        for (&kp, &ev) in selected.iter().zip(&exps) {
                            let p = ev / sum;
                            for d in 0..hd {
                                a_out[(t * nh + head) * hd + d] += p * vc[kp][d];
                            }
                        }
                    }
                }
                cpu_matmul(&a_out, wo, batch, h, nh * hd)
            }
        };

        cpu_wide_res_write(
            &mut streams,
            &layer.hc_attn_mix,
            &layer.hc_attn_write,
            &attn_out,
            batch,
            h,
            hc,
        );

        if let (Some(ffn), Some(ffn_norm), Some(hc_r), Some(hc_w), Some(hc_m)) = (
            &layer.ffn,
            &layer.ffn_norm,
            &layer.hc_ffn_read,
            &layer.hc_ffn_write,
            &layer.hc_ffn_mix,
        ) {
            let cur_f = cpu_wide_res_read(&streams, hc_r, batch, h, hc);
            let cur_fn = cpu_rms_norm_batch(&cur_f, ffn_norm, eps);
            let ffn_out = match ffn {
                CpuNemoChonkFfn::Dense { up, down, inter } => {
                    let u: Vec<f32> = cpu_matmul(&cur_fn, up, batch, *inter, h)
                        .into_iter()
                        .map(|v| cpu_relu_sqr_clamped(v, nc.relu_sqr_limit))
                        .collect();
                    cpu_matmul(&u, down, batch, h, *inter)
                }
                CpuNemoChonkFfn::LatentMoe {
                    gate_inp,
                    exp_probs_b,
                    latent_down,
                    latent_up,
                    routed_norm,
                    up_exps,
                    down_exps,
                    shexp_up,
                    shexp_down,
                    d_ff_exp,
                    ..
                } => {
                    let r_inp = shortcut_normed.as_deref().unwrap_or(&cur_fn);
                    let lat_d = nc.moe_latent_size;
                    let n_exp = cfg.n_experts;
                    let k_used = cfg.n_experts_used;
                    let router_logits = cpu_matmul(r_inp, gate_inp, batch, n_exp, h);
                    let lat_in = cpu_matmul(r_inp, latent_down, batch, lat_d, h);
                    let mut routed_lat = vec![0.0f32; batch * lat_d];

                    for t in 0..batch {
                        let row = &router_logits[t * n_exp..(t + 1) * n_exp];
                        let mut cands: Vec<(usize, f32, f32)> = (0..n_exp)
                            .map(|e| {
                                let sig = cpu_sigmoid(row[e]);
                                if nc.router_bias_on_logits {
                                    (e, cpu_sigmoid(row[e] + exp_probs_b[e]), sig)
                                } else {
                                    (e, sig + exp_probs_b[e], sig)
                                }
                            })
                            .collect();
                        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        let top = &cands[..k_used];
                        let wsum: f32 = top.iter().map(|c| c.2).sum();
                        let scale = if nc.router_norm && wsum > 0.0 {
                            nc.router_scale / wsum
                        } else {
                            nc.router_scale
                        };
                        let x = &lat_in[t * lat_d..(t + 1) * lat_d];
                        for &(ex, _, sig) in top {
                            let ew = sig * scale;
                            let mut act = vec![0.0f32; *d_ff_exp];
                            for r in 0..*d_ff_exp {
                                let u_row = &up_exps[(ex * *d_ff_exp + r) * lat_d
                                    ..(ex * *d_ff_exp + r + 1) * lat_d];
                                let dot: f32 = x.iter().zip(u_row).map(|(a, b)| a * b).sum();
                                act[r] = cpu_relu_sqr_clamped(dot, nc.relu_sqr_limit);
                            }
                            for d in 0..lat_d {
                                let d_row = &down_exps[(ex * lat_d + d) * *d_ff_exp
                                    ..(ex * lat_d + d + 1) * *d_ff_exp];
                                let dot: f32 = act.iter().zip(d_row).map(|(a, b)| a * b).sum();
                                routed_lat[t * lat_d + d] += ew * dot;
                            }
                        }
                    }

                    let lat_norm = cpu_rms_norm_batch(&routed_lat, routed_norm, eps);
                    let mut total = cpu_matmul(&lat_norm, latent_up, batch, h, lat_d);
                    let sh_u: Vec<f32> = cpu_matmul(&cur_fn, shexp_up, batch, *d_ff_exp, h)
                        .into_iter()
                        .map(|v| cpu_relu_sqr_clamped(v, nc.relu_sqr_limit))
                        .collect();
                    let sh_out = cpu_matmul(&sh_u, shexp_down, batch, h, *d_ff_exp);
                    for (dst, src) in total.iter_mut().zip(&sh_out) {
                        *dst += *src;
                    }
                    total
                }
            };
            cpu_wide_res_write(&mut streams, hc_m, hc_w, &ffn_out, batch, h, hc);
        }
    }

    state.pos += batch;
    let out_raw = cpu_wide_res_read(&streams, &w.hc_head_read, batch, h, hc);
    let out_normed = cpu_rms_norm_batch(&out_raw, &w.output_norm, eps);
    cpu_matmul(&out_normed, &w.output, batch, cfg.vocab_size, h)
}
