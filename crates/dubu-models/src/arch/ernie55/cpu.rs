#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use super::{
    PackedMoeProj, add_inplace, copy_slice, cpu_dequant_slice, cpu_load_3d_slices, cpu_load_matrix,
    cpu_matmul, cpu_rms_norm, cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid,
    extract_strided_cols, load_3d_matrix_slices, load_matrix, load_packed_moe_proj, load_vec,
    scatter_strided_cols, upload_q8_0_soa_moe,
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
use cubecl::prelude::*;
#[allow(unused_imports)]
use dubu_core::{DType, DubuShardFile};
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, hyperconn, indexer, moe, norm, rope,
    uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::f32::consts::PI;
#[allow(unused_imports)]
use std::time::Instant;

// ============================================================================
// CPU Reference Implementation (for strict parity tests)
// ============================================================================

pub struct Ernie55CpuMhc {
    pub fn_w: (usize, usize, Vec<f32>),
    pub base: Vec<f32>,
    pub scale: Vec<f32>,
}

pub enum Ernie55CpuAttn {
    Hca {
        wkv: (usize, usize, Vec<f32>),
        attn_kv_norm: Vec<f32>,
        wo_a: Vec<(usize, usize, Vec<f32>)>,
        wo_b: (usize, usize, Vec<f32>),
        comp_wkv: (usize, usize, Vec<f32>),
        comp_wgate: (usize, usize, Vec<f32>),
        comp_ape: Vec<f32>,
        comp_norm: Vec<f32>,
        ratio: usize,
    },
    Mla {
        wkv_a_mqa: (usize, usize, Vec<f32>),
        attn_kv_a_norm: Vec<f32>,
        wk_b: Vec<(usize, usize, Vec<f32>)>,
        wv_b: Vec<(usize, usize, Vec<f32>)>,
        wo: (usize, usize, Vec<f32>),
        indexer_attn_k: (usize, usize, Vec<f32>),
        indexer_k_norm: Vec<f32>,
        indexer_k_norm_b: Vec<f32>,
        indexer_attn_q_b: (usize, usize, Vec<f32>),
        indexer_proj: (usize, usize, Vec<f32>),
    },
}

#[allow(clippy::large_enum_variant)]
pub enum Ernie55CpuFfn {
    Dense {
        gate: (usize, usize, Vec<f32>),
        up: (usize, usize, Vec<f32>),
        down: (usize, usize, Vec<f32>),
    },
    LatentMoe {
        gate_inp: (usize, usize, Vec<f32>),
        exp_probs_b: Vec<f32>,
        exp_scale: Vec<f32>,
        routed_down: (usize, usize, Vec<f32>),
        routed_norm: Vec<f32>,
        routed_up: (usize, usize, Vec<f32>),
        gate_exps: Vec<(usize, usize, Vec<f32>)>,
        up_exps: Vec<(usize, usize, Vec<f32>)>,
        down_exps: Vec<(usize, usize, Vec<f32>)>,
        shexp_gate: (usize, usize, Vec<f32>),
        shexp_up: (usize, usize, Vec<f32>),
        shexp_down: (usize, usize, Vec<f32>),
    },
}

pub struct Ernie55CpuLayer {
    pub attn_norm: Vec<f32>,
    pub attn_sinks: Vec<f32>,
    pub attn_vha: Vec<f32>,
    pub wq_a: (usize, usize, Vec<f32>),
    pub attn_q_a_norm: Vec<f32>,
    pub wq_b: (usize, usize, Vec<f32>),
    pub wqkv_gate: (usize, usize, Vec<f32>),
    pub attn: Ernie55CpuAttn,
    pub attn_mhc: Ernie55CpuMhc,
    pub ffn_norm: Vec<f32>,
    pub ffn_mhc: Ernie55CpuMhc,
    pub ffn: Ernie55CpuFfn,
}

pub struct Ernie55CpuWeights {
    pub token_embd: (usize, usize, Vec<f32>),
    pub output_norm: Vec<f32>,
    pub output: (usize, usize, Vec<f32>),
    pub hc_head_fn: (usize, usize, Vec<f32>),
    pub hc_head_base: Vec<f32>,
    pub hc_head_scale: Vec<f32>,
    pub layers: Vec<Ernie55CpuLayer>,
}

pub(super) fn cpu_load_mat_shape(gguf: &GgufFile, name: &str) -> Result<(usize, usize, Vec<f32>)> {
    let (rows, cols) = gguf.tensor_info(name)?.matrix_shape()?;
    let data = cpu_load_matrix(gguf, name)?;
    Ok((rows, cols, data))
}

pub(super) fn cpu_load_3d_shape(
    gguf: &GgufFile,
    name: &str,
) -> Result<Vec<(usize, usize, Vec<f32>)>> {
    let (_, rows, cols) = gguf.tensor_info(name)?.shape_3d()?;
    let slices = cpu_load_3d_slices(gguf, name)?;
    Ok(slices.into_iter().map(|s| (rows, cols, s)).collect())
}

pub(super) fn cpu_mm(w: &(usize, usize, Vec<f32>), inp: &[f32]) -> Vec<f32> {
    cpu_matmul(inp, &w.2, 1, w.0, w.1)
}

pub(super) fn cpu_situ_act(gate: &[f32], up: &[f32], beta: f32, lin_beta: f32) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| {
            let act = beta * (g / beta).tanh() * cpu_sigmoid(g);
            let uu = if lin_beta > 0.0 {
                lin_beta * (u / lin_beta).tanh()
            } else {
                u
            };
            act * uu
        })
        .collect()
}

pub(super) fn cpu_load_3d_exps(
    gguf: &GgufFile,
    name: &str,
) -> Result<Vec<(usize, usize, Vec<f32>)>> {
    let info = gguf.tensor_info(name)?;
    let (slices, rows, cols) = info.shape_3d()?;
    let dt = info.ggml_type.to_dtype()?;
    let mut out = Vec::with_capacity(slices);
    for s in 0..slices {
        let raw = gguf.tensor_3d_slice_bytes(name, s)?;
        out.push((rows, cols, cpu_dequant_slice(dt, raw, rows, cols)?));
    }
    Ok(out)
}

pub fn cpu_load_ernie55_weights(gguf: &GgufFile, cfg: &ModelConfig) -> Result<Ernie55CpuWeights> {
    let e55 = &cfg.frontier.ernie55;
    let token_embd = cpu_load_mat_shape(gguf, "token_embd.weight")?;
    let output_norm = read_f32_vector(gguf, "output_norm.weight")?;
    let output = cpu_load_mat_shape(gguf, "output.weight")?;
    let hc_head_fn = cpu_load_mat_shape(gguf, "output_hc_fn.weight")?;
    let hc_head_base = read_f32_vector(gguf, "output_hc_base.weight")?;
    let hc_head_scale = read_f32_vector(gguf, "output_hc_scale.weight")?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let pfx = format!("blk.{l}");
        let attn_mhc = Ernie55CpuMhc {
            fn_w: cpu_load_mat_shape(gguf, &format!("{pfx}.hc_attn_fn.weight"))?,
            base: read_f32_vector(gguf, &format!("{pfx}.hc_attn_base.weight"))?,
            scale: read_f32_vector(gguf, &format!("{pfx}.hc_attn_scale.weight"))?,
        };
        let ffn_mhc = Ernie55CpuMhc {
            fn_w: cpu_load_mat_shape(gguf, &format!("{pfx}.hc_ffn_fn.weight"))?,
            base: read_f32_vector(gguf, &format!("{pfx}.hc_ffn_base.weight"))?,
            scale: read_f32_vector(gguf, &format!("{pfx}.hc_ffn_scale.weight"))?,
        };
        let ratio = e55.compress_ratios.get(l).copied().unwrap_or(128);
        let attn = if ratio != 0 {
            let kv_norm_name = if gguf
                .tensors
                .contains_key(&format!("{pfx}.attn_kv_a_norm.weight"))
            {
                format!("{pfx}.attn_kv_a_norm.weight")
            } else {
                format!("{pfx}.attn_kv_norm.weight")
            };
            Ernie55CpuAttn::Hca {
                wkv: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_kv.weight"))?,
                attn_kv_norm: read_f32_vector(gguf, &kv_norm_name)?,
                wo_a: cpu_load_3d_shape(gguf, &format!("{pfx}.attn_output_a.weight"))?,
                wo_b: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_output_b.weight"))?,
                comp_wkv: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_compressor_kv.weight"))?,
                comp_wgate: cpu_load_mat_shape(
                    gguf,
                    &format!("{pfx}.attn_compressor_gate.weight"),
                )?,
                comp_ape: read_f32_vector(gguf, &format!("{pfx}.attn_compressor_ape.weight"))?,
                comp_norm: read_f32_vector(gguf, &format!("{pfx}.attn_compressor_norm.weight"))?,
                ratio,
            }
        } else {
            Ernie55CpuAttn::Mla {
                wkv_a_mqa: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_kv_a_mqa.weight"))?,
                attn_kv_a_norm: read_f32_vector(gguf, &format!("{pfx}.attn_kv_a_norm.weight"))?,
                wk_b: cpu_load_3d_shape(gguf, &format!("{pfx}.attn_k_b.weight"))?,
                wv_b: cpu_load_3d_shape(gguf, &format!("{pfx}.attn_v_b.weight"))?,
                wo: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_output.weight"))?,
                indexer_attn_k: cpu_load_mat_shape(gguf, &format!("{pfx}.indexer.attn_k.weight"))?,
                indexer_k_norm: read_f32_vector(gguf, &format!("{pfx}.indexer.k_norm.weight"))?,
                indexer_k_norm_b: read_f32_vector(gguf, &format!("{pfx}.indexer.k_norm.bias"))?,
                indexer_attn_q_b: cpu_load_mat_shape(
                    gguf,
                    &format!("{pfx}.indexer.attn_q_b.weight"),
                )?,
                indexer_proj: cpu_load_mat_shape(gguf, &format!("{pfx}.indexer.proj.weight"))?,
            }
        };
        let ffn = if l < cfg.frontier.n_layer_dense_lead || cfg.n_experts == 0 {
            Ernie55CpuFfn::Dense {
                gate: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_gate.weight"))?,
                up: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_up.weight"))?,
                down: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_down.weight"))?,
            }
        } else {
            Ernie55CpuFfn::LatentMoe {
                gate_inp: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_gate_inp.weight"))?,
                exp_probs_b: read_f32_vector(gguf, &format!("{pfx}.exp_probs_b.bias"))?,
                exp_scale: read_f32_vector(gguf, &format!("{pfx}.exp_scale.weight"))?,
                routed_down: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_routed_down.weight"))?,
                routed_norm: read_f32_vector(gguf, &format!("{pfx}.ffn_routed_norm.weight"))?,
                routed_up: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_routed_up.weight"))?,
                gate_exps: cpu_load_3d_exps(gguf, &format!("{pfx}.ffn_gate_exps.weight"))?,
                up_exps: cpu_load_3d_exps(gguf, &format!("{pfx}.ffn_up_exps.weight"))?,
                down_exps: cpu_load_3d_exps(gguf, &format!("{pfx}.ffn_down_exps.weight"))?,
                shexp_gate: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_gate_shexp.weight"))?,
                shexp_up: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_up_shexp.weight"))?,
                shexp_down: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_down_shexp.weight"))?,
            }
        };
        layers.push(Ernie55CpuLayer {
            attn_norm: read_f32_vector(gguf, &format!("{pfx}.attn_norm.weight"))?,
            attn_sinks: read_f32_vector(gguf, &format!("{pfx}.attn_sinks.weight"))?,
            attn_vha: read_f32_vector(gguf, &format!("{pfx}.attn_vha.weight"))?,
            wq_a: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_q_a.weight"))?,
            attn_q_a_norm: read_f32_vector(gguf, &format!("{pfx}.attn_q_a_norm.weight"))?,
            wq_b: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_q_b.weight"))?,
            wqkv_gate: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_gate.weight"))?,
            attn,
            attn_mhc,
            ffn_norm: read_f32_vector(gguf, &format!("{pfx}.ffn_norm.weight"))?,
            ffn_mhc,
            ffn,
        });
    }
    Ok(Ernie55CpuWeights {
        token_embd,
        output_norm,
        output,
        hc_head_fn,
        hc_head_base,
        hc_head_scale,
        layers,
    })
}

pub(super) fn cpu_rms_norm_no_weight_add_eps(x: &[f32], eps: f32) -> Vec<f32> {
    let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
    let denom = ms.sqrt() + eps;
    x.iter().map(|v| v / denom).collect()
}

pub(super) fn cpu_mhc_split_ernie(
    mhc: &Ernie55CpuMhc,
    streams: &[f32],
    hc: usize,
    hc_eps: f32,
    sinkhorn_iters: usize,
    rms_eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let norm = cpu_rms_norm_no_weight_add_eps(streams, rms_eps);
    let raw = cpu_mm(&mhc.fn_w, &norm);
    let mut pre = vec![0.0f32; hc];
    let mut post = vec![0.0f32; hc];
    let mut comb = vec![0.0f32; hc * hc];
    for s in 0..hc {
        pre[s] = cpu_sigmoid(raw[s] * mhc.scale[0] + mhc.base[s]) + hc_eps;
        post[s] = 2.0 * cpu_sigmoid(raw[hc + s] * mhc.scale[1] + mhc.base[hc + s]);
    }
    for i in 0..hc * hc {
        let mut mx = f32::NEG_INFINITY;
        let _ = &mut mx;
        comb[i] = (raw[2 * hc + i] * mhc.scale[2] + mhc.base[2 * hc + i])
            .min(88.0)
            .exp();
    }
    for it in 0..sinkhorn_iters {
        if it > 0 {
            for r in 0..hc {
                let s: f32 = (0..hc).map(|c| comb[r * hc + c]).sum::<f32>() + hc_eps;
                for c in 0..hc {
                    comb[r * hc + c] /= s;
                }
            }
        }
        for c in 0..hc {
            let s: f32 = (0..hc).map(|r| comb[r * hc + c]).sum::<f32>() + hc_eps;
            for r in 0..hc {
                comb[r * hc + c] /= s;
            }
        }
    }
    (pre, post, comb)
}

pub type HcaRawCache = HashMap<usize, Vec<(Vec<f32>, Vec<f32>)>>;

#[derive(Default)]
pub struct Ernie55CpuKvCache {
    pub raw_k: HashMap<usize, Vec<Vec<f32>>>,
    pub hca_raw: HcaRawCache,
    pub hca_comp: HashMap<usize, Vec<Vec<f32>>>,
    pub mla_ik: HashMap<usize, Vec<Vec<f32>>>,
}

pub fn cpu_forward_ernie55(
    cfg: &ModelConfig,
    weights: &Ernie55CpuWeights,
    tokens: &[u32],
    cache: &mut Ernie55CpuKvCache,
) -> Vec<f32> {
    let e55 = &cfg.frontier.ernie55;
    let h = cfg.hidden_size;
    let hc = e55.hc_mult;
    let eps = cfg.rms_norm_eps;
    let rot_dim = cfg.frontier.rope_dim;
    let yarn_freqs = ernie55_yarn_freqs(
        rot_dim,
        e55.compress_rope_theta,
        e55.yarn_factor,
        e55.yarn_orig_ctx,
        e55.yarn_beta_fast,
        e55.yarn_beta_slow,
    );

    let mut last_logits = Vec::new();
    for &tok in tokens {
        let tid = tok as usize;
        let emb = &weights.token_embd.2[tid * h..(tid + 1) * h];
        let mut streams = Vec::with_capacity(hc * h);
        for _ in 0..hc {
            streams.extend_from_slice(emb);
        }

        for (l, layer) in weights.layers.iter().enumerate() {
            let (pre, post, comb) = cpu_mhc_split_ernie(
                &layer.attn_mhc,
                &streams,
                hc,
                e55.hc_eps,
                e55.hc_sinkhorn_iters,
                eps,
            );
            let mut cur = vec![0.0f32; h];
            for s in 0..hc {
                for d in 0..h {
                    cur[d] += pre[s] * streams[s * h + d];
                }
            }
            let normed = cpu_rms_norm(&cur, &layer.attn_norm, eps);
            let qr = cpu_rms_norm(&cpu_mm(&layer.wq_a, &normed), &layer.attn_q_a_norm, eps);

            let pos = cache.raw_k.entry(l).or_default().len();
            let attn_out = match &layer.attn {
                Ernie55CpuAttn::Hca {
                    wkv,
                    attn_kv_norm,
                    wo_a,
                    wo_b,
                    comp_wkv,
                    comp_wgate,
                    comp_ape,
                    comp_norm,
                    ratio,
                } => {
                    let hd = e55.hca_head_dim;
                    let rope_off = hd - rot_dim;
                    let q_raw = cpu_mm(&layer.wq_b, &qr);
                    let mut q = vec![0.0f32; cfg.n_heads * hd];
                    for hi in 0..cfg.n_heads {
                        let qn = cpu_rms_norm_no_weight(&q_raw[hi * hd..(hi + 1) * hd], eps);
                        q[hi * hd..(hi + 1) * hd].copy_from_slice(&qn);
                        cpu_rope_ex(
                            &mut q[hi * hd..(hi + 1) * hd],
                            pos,
                            rot_dim,
                            rope_off,
                            e55.compress_rope_theta,
                            false,
                            false,
                            yarn_freqs.as_deref(),
                        );
                    }
                    let mut k_vec = cpu_rms_norm(&cpu_mm(wkv, &normed), attn_kv_norm, eps);
                    cpu_rope_ex(
                        &mut k_vec,
                        pos,
                        rot_dim,
                        rope_off,
                        e55.compress_rope_theta,
                        false,
                        false,
                        yarn_freqs.as_deref(),
                    );
                    cache.raw_k.get_mut(&l).unwrap().push(k_vec);

                    let c_kv = cpu_mm(comp_wkv, &normed);
                    let mut c_g = cpu_mm(comp_wgate, &normed);
                    let r_off = pos % *ratio;
                    for d in 0..hd {
                        c_g[d] += comp_ape[r_off * hd + d];
                    }
                    let raw_list = cache.hca_raw.entry(l).or_default();
                    raw_list.push((c_kv, c_g));
                    let n_comp = raw_list.len() / *ratio;
                    let comp_list = cache.hca_comp.entry(l).or_default();
                    while comp_list.len() < n_comp {
                        let blk = comp_list.len();
                        let mut c_out = vec![0.0f32; hd];
                        for d in 0..hd {
                            let mut mx = f32::NEG_INFINITY;
                            for r in 0..*ratio {
                                mx = mx.max(raw_list[blk * *ratio + r].1[d]);
                            }
                            let mut ws = 0.0f32;
                            let mut acc = 0.0f32;
                            for r in 0..*ratio {
                                let w = (raw_list[blk * *ratio + r].1[d] - mx).exp();
                                ws += w;
                                acc += w * raw_list[blk * *ratio + r].0[d];
                            }
                            c_out[d] = acc / ws;
                        }
                        let mut c_norm = cpu_rms_norm(&c_out, comp_norm, eps);
                        cpu_rope_ex(
                            &mut c_norm,
                            blk * *ratio,
                            rot_dim,
                            rope_off,
                            e55.compress_rope_theta,
                            false,
                            false,
                            yarn_freqs.as_deref(),
                        );
                        comp_list.push(c_norm);
                    }

                    let raw_kv = cache.raw_k.get(&l).unwrap();
                    let kv_len = raw_kv.len();
                    let t_start = kv_len.saturating_sub(cfg.frontier.sliding_window);
                    let scale = 1.0 / (hd as f32).sqrt();
                    let mut out_heads = vec![0.0f32; cfg.n_heads * hd];
                    for hi in 0..cfg.n_heads {
                        let q_h = &q[hi * hd..(hi + 1) * hd];
                        let mut logits = Vec::with_capacity(1 + (kv_len - t_start) + n_comp);
                        let mut vals: Vec<&[f32]> = Vec::new();
                        for k_v in raw_kv.iter().take(kv_len).skip(t_start) {
                            let dot: f32 = q_h.iter().zip(k_v).map(|(a, b)| a * b).sum();
                            logits.push(dot * scale);
                            vals.push(k_v);
                        }
                        for comp_v in &comp_list[..n_comp] {
                            let dot: f32 = q_h.iter().zip(comp_v).map(|(a, b)| a * b).sum();
                            logits.push(dot * scale);
                            vals.push(comp_v);
                        }
                        let mut mx = layer.attn_sinks[hi];
                        for &lg in &logits {
                            mx = mx.max(lg);
                        }
                        let mut wsum = (layer.attn_sinks[hi] - mx).exp();
                        for (idx, &lg) in logits.iter().enumerate() {
                            let w = (lg - mx).exp();
                            wsum += w;
                            for d in 0..hd {
                                out_heads[hi * hd + d] += w * vals[idx][d];
                            }
                        }
                        for d in 0..hd {
                            out_heads[hi * hd + d] /= wsum;
                        }
                        cpu_rope_ex(
                            &mut out_heads[hi * hd..(hi + 1) * hd],
                            pos,
                            rot_dim,
                            rope_off,
                            e55.compress_rope_theta,
                            false,
                            true,
                            yarn_freqs.as_deref(),
                        );
                    }

                    let mut vha_out = vec![0.0f32; cfg.n_heads * hd];
                    for ho in 0..cfg.n_heads {
                        for d in 0..hd {
                            let mut acc = 0.0f32;
                            for gi in 0..cfg.n_heads {
                                acc +=
                                    layer.attn_vha[ho * cfg.n_heads + gi] * out_heads[gi * hd + d];
                            }
                            vha_out[ho * hd + d] = acc;
                        }
                    }

                    let hpg = cfg.n_heads / e55.o_groups;
                    let mut oa = Vec::with_capacity(e55.o_groups * e55.o_lora_rank);
                    for g in 0..e55.o_groups {
                        let sl = &vha_out[g * hpg * hd..(g + 1) * hpg * hd];
                        oa.extend_from_slice(&cpu_mm(&wo_a[g], sl));
                    }
                    let gate = cpu_mm(&layer.wqkv_gate, &qr);
                    for i in 0..oa.len() {
                        oa[i] *= cpu_sigmoid(gate[i]);
                    }
                    cpu_mm(wo_b, &oa)
                }
                Ernie55CpuAttn::Mla {
                    wkv_a_mqa,
                    attn_kv_a_norm,
                    wk_b,
                    wv_b,
                    wo,
                    indexer_attn_k,
                    indexer_k_norm,
                    indexer_k_norm_b,
                    indexer_attn_q_b,
                    indexer_proj,
                } => {
                    let kv_lora = e55.kv_lora_rank;
                    let qk_nope = e55.mla_qk_head_dim - rot_dim;
                    let qk_head = e55.mla_qk_head_dim;
                    let v_mla = e55.mla_v_head_dim;
                    let abs_dim = kv_lora + rot_dim;

                    let q_raw = cpu_mm(&layer.wq_b, &qr);
                    let mut q_abs = Vec::with_capacity(cfg.n_heads * abs_dim);
                    for hi in 0..cfg.n_heads {
                        let q_n = &q_raw[hi * qk_head..hi * qk_head + qk_nope];
                        let mut q_p = q_raw[hi * qk_head + qk_nope..(hi + 1) * qk_head].to_vec();
                        cpu_rope_ex(
                            &mut q_p,
                            pos,
                            rot_dim,
                            0,
                            cfg.rope_theta,
                            false,
                            false,
                            None,
                        );
                        q_abs.extend_from_slice(&cpu_mm(&wk_b[hi], q_n));
                        q_abs.extend_from_slice(&q_p);
                    }
                    let kv_pe = cpu_mm(wkv_a_mqa, &normed);
                    let kv_c = cpu_rms_norm(&kv_pe[..kv_lora], attn_kv_a_norm, eps);
                    let mut k_pe = kv_pe[kv_lora..abs_dim].to_vec();
                    cpu_rope_ex(
                        &mut k_pe,
                        pos,
                        rot_dim,
                        0,
                        cfg.rope_theta,
                        false,
                        false,
                        None,
                    );
                    let mut kv_entry = Vec::with_capacity(abs_dim);
                    kv_entry.extend_from_slice(&kv_c);
                    kv_entry.extend_from_slice(&k_pe);
                    cache.raw_k.get_mut(&l).unwrap().push(kv_entry);

                    let mut ik = crate::arch::cpu_layer_norm(
                        &cpu_mm(indexer_attn_k, &normed),
                        indexer_k_norm,
                        indexer_k_norm_b,
                        e55.indexer_k_norm_eps,
                    );
                    cpu_rope_ex(&mut ik, pos, rot_dim, 0, cfg.rope_theta, true, false, None);
                    cache.mla_ik.entry(l).or_default().push(ik);

                    let raw_kv = cache.raw_k.get(&l).unwrap();
                    let kv_len = raw_kv.len();
                    let topk_thresh = e55.indexer_top_k + cfg.frontier.sliding_window;
                    let selected_pos: Vec<usize> = if kv_len <= topk_thresh {
                        (0..kv_len).collect()
                    } else {
                        let idx_nh = e55.indexer_n_heads;
                        let idx_d = e55.indexer_head_dim;
                        let mut iq = cpu_mm(indexer_attn_q_b, &qr);
                        for hi in 0..idx_nh {
                            cpu_rope_ex(
                                &mut iq[hi * idx_d..(hi + 1) * idx_d],
                                pos,
                                rot_dim,
                                0,
                                cfg.rope_theta,
                                true,
                                false,
                                None,
                            );
                        }
                        let mut iw = cpu_mm(indexer_proj, &normed);
                        let sc_w = 1.0 / ((idx_nh * idx_d) as f32).sqrt();
                        for w in &mut iw {
                            *w *= sc_w;
                        }
                        let ik_all = cache.mla_ik.get(&l).unwrap();
                        let mut scored: Vec<(usize, f32)> = (0..kv_len)
                            .map(|kp| {
                                if kp + cfg.frontier.sliding_window > pos {
                                    (kp, f32::INFINITY)
                                } else {
                                    let mut sum = 0.0f32;
                                    for hi in 0..idx_nh {
                                        let dot: f32 = iq[hi * idx_d..(hi + 1) * idx_d]
                                            .iter()
                                            .zip(&ik_all[kp])
                                            .map(|(a, b)| a * b)
                                            .sum();
                                        sum += iw[hi] * dot.max(0.0);
                                    }
                                    (kp, sum)
                                }
                            })
                            .collect();
                        scored.sort_by(|a, b| {
                            b.1.partial_cmp(&a.1)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| a.0.cmp(&b.0))
                        });
                        scored.into_iter().take(topk_thresh).map(|x| x.0).collect()
                    };

                    let kq_scale = 1.0 / (qk_head as f32).sqrt();
                    let mut v_expanded = Vec::with_capacity(cfg.n_heads * v_mla);
                    for hi in 0..cfg.n_heads {
                        let q_h = &q_abs[hi * abs_dim..(hi + 1) * abs_dim];
                        let logits: Vec<f32> = selected_pos
                            .iter()
                            .map(|&kp| {
                                q_h.iter().zip(&raw_kv[kp]).map(|(a, b)| a * b).sum::<f32>()
                                    * kq_scale
                            })
                            .collect();
                        let mut mx = layer.attn_sinks[hi];
                        for &lg in &logits {
                            mx = mx.max(lg);
                        }
                        let mut wsum = (layer.attn_sinks[hi] - mx).exp();
                        let mut lat_out = vec![0.0f32; kv_lora];
                        for (&kp, &lg) in selected_pos.iter().zip(&logits) {
                            let w = (lg - mx).exp();
                            wsum += w;
                            for d in 0..kv_lora {
                                lat_out[d] += w * raw_kv[kp][d];
                            }
                        }
                        for v in &mut lat_out {
                            *v /= wsum;
                        }
                        v_expanded.extend_from_slice(&cpu_mm(&wv_b[hi], &lat_out));
                    }

                    let mut vha_out = vec![0.0f32; cfg.n_heads * v_mla];
                    for ho in 0..cfg.n_heads {
                        for d in 0..v_mla {
                            let mut acc = 0.0f32;
                            for gi in 0..cfg.n_heads {
                                acc += layer.attn_vha[ho * cfg.n_heads + gi]
                                    * v_expanded[gi * v_mla + d];
                            }
                            vha_out[ho * v_mla + d] = acc;
                        }
                    }
                    let gate = cpu_mm(&layer.wqkv_gate, &qr);
                    for i in 0..vha_out.len() {
                        vha_out[i] *= cpu_sigmoid(gate[i]);
                    }
                    cpu_mm(wo, &vha_out)
                }
            };

            let mut next_streams = vec![0.0f32; hc * h];
            for dst in 0..hc {
                for d in 0..h {
                    let mut acc = post[dst] * attn_out[d];
                    for src in 0..hc {
                        acc += comb[dst * hc + src] * streams[src * h + d];
                    }
                    next_streams[dst * h + d] = acc;
                }
            }
            streams = next_streams;

            let (f_pre, f_post, f_comb) = cpu_mhc_split_ernie(
                &layer.ffn_mhc,
                &streams,
                hc,
                e55.hc_eps,
                e55.hc_sinkhorn_iters,
                eps,
            );
            let mut ffn_in = vec![0.0f32; h];
            for s in 0..hc {
                for d in 0..h {
                    ffn_in[d] += f_pre[s] * streams[s * h + d];
                }
            }
            let f_normed = cpu_rms_norm(&ffn_in, &layer.ffn_norm, eps);
            let ffn_out = match &layer.ffn {
                Ernie55CpuFfn::Dense { gate, up, down } => {
                    let g = cpu_mm(gate, &f_normed);
                    let u = cpu_mm(up, &f_normed);
                    let act = cpu_situ_act(&g, &u, e55.situ_beta, e55.situ_linear_beta);
                    cpu_mm(down, &act)
                }
                Ernie55CpuFfn::LatentMoe {
                    gate_inp,
                    exp_probs_b,
                    exp_scale,
                    routed_down,
                    routed_norm,
                    routed_up,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                } => {
                    let raw_r = cpu_mm(gate_inp, &f_normed);
                    let ne = cfg.n_experts;
                    let probs: Vec<f32> = (0..ne)
                        .map(|e| cpu_sigmoid(raw_r[e]) + cpu_sigmoid(raw_r[ne + e]))
                        .collect();
                    let mut scored: Vec<(usize, f32)> =
                        (0..ne).map(|e| (e, probs[e] + exp_probs_b[e])).collect();
                    scored.sort_by(|a, b| {
                        b.1.partial_cmp(&a.1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    let top: Vec<usize> = scored
                        .into_iter()
                        .take(cfg.n_experts_used)
                        .map(|x| x.0)
                        .collect();
                    let w_sum = top.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
                    let routed_in = cpu_mm(routed_down, &f_normed);
                    let mut moe_lat = vec![0.0f32; e55.expert_latent_size];
                    for &e in &top {
                        let w = (probs[e] / w_sum) * exp_scale[e];
                        let g = cpu_mm(&gate_exps[e], &routed_in);
                        let u = cpu_mm(&up_exps[e], &routed_in);
                        let act = cpu_situ_act(&g, &u, e55.situ_beta, e55.situ_linear_beta);
                        let d_out = cpu_mm(&down_exps[e], &act);
                        for i in 0..moe_lat.len() {
                            moe_lat[i] += w * d_out[i];
                        }
                    }
                    let lat_n = cpu_rms_norm(&moe_lat, routed_norm, eps);
                    let mut out = cpu_mm(routed_up, &lat_n);
                    let sg = cpu_mm(shexp_gate, &f_normed);
                    let su = cpu_mm(shexp_up, &f_normed);
                    let s_act = cpu_situ_act(&sg, &su, e55.situ_beta, e55.situ_linear_beta);
                    let s_out = cpu_mm(shexp_down, &s_act);
                    for i in 0..h {
                        out[i] += s_out[i];
                    }
                    out
                }
            };

            let mut next_streams = vec![0.0f32; hc * h];
            for dst in 0..hc {
                for d in 0..h {
                    let mut acc = f_post[dst] * ffn_out[d];
                    for src in 0..hc {
                        acc += f_comb[dst * hc + src] * streams[src * h + d];
                    }
                    next_streams[dst * h + d] = acc;
                }
            }
            streams = next_streams;
        }

        let flat_norm = cpu_rms_norm_no_weight(&streams, eps);
        let head_mix = cpu_mm(&weights.hc_head_fn, &flat_norm);
        let mut head_vec = vec![0.0f32; h];
        for s in 0..hc {
            let w = cpu_sigmoid(head_mix[s] * weights.hc_head_scale[0] + weights.hc_head_base[s])
                + e55.hc_eps;
            for d in 0..h {
                head_vec[d] += w * streams[s * h + d];
            }
        }
        let out_normed = cpu_rms_norm(&head_vec, &weights.output_norm, eps);
        let mut logits = cpu_mm(&weights.output, &out_normed);
        let mm = &e55.multimax;
        for l in &mut logits {
            let v = *l;
            *l = v
                + mm[4] * (mm[0] - v).max(0.0)
                + mm[5] * (v - mm[1]).max(0.0)
                + mm[6] * (mm[2] - v).max(0.0).powi(2)
                + mm[7] * (v - mm[3]).max(0.0).powi(2);
        }
        last_logits = logits;
    }

    last_logits
}
