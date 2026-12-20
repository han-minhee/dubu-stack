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

/// Shared MoE + Dense + Shared Expert FFN block across all frontier architectures.
#[allow(clippy::large_enum_variant)]
pub enum FrontierFfnWeights {
    InklingPacked {
        router: WeightMatrix,
        bias: Option<GpuBuffer>,
        gate_up: GpuBuffer,
        down: GpuBuffer,
        down_type: DType,
    },
    Dense {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
    Moe {
        router: WeightMatrix,
        exp_probs_b: Option<Vec<f32>>,
        experts: Vec<ExpertWeights>,
        shared_gate: Option<WeightMatrix>,
        shared_up: Option<WeightMatrix>,
        shared_down: Option<WeightMatrix>,
        shared_gate_inp: Option<WeightMatrix>,
    },
    PackedMoe {
        router: WeightMatrix,
        exp_probs_b: Option<GpuBuffer>,
        gate: PackedMoeProj,
        up: PackedMoeProj,
        down: PackedMoeProj,
        shared_gate: Option<WeightMatrix>,
        shared_up: Option<WeightMatrix>,
        shared_down: Option<WeightMatrix>,
        shared_gate_inp: Option<WeightMatrix>,
        d_ff_local: usize,
    },
}

impl FrontierFfnWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        match self {
            Self::InklingPacked {
                router,
                bias,
                gate_up,
                down,
                ..
            } => {
                let per_expert = (gate_up.byte_len() + down.byte_len()) / router.rows();
                router.gpu_bytes()
                    + bias.as_ref().map_or(0, |b| b.byte_len() as u64)
                    + (per_expert * n_experts_used.min(router.rows())) as u64
            }
            Self::Dense { gate, up, down } => gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes(),
            Self::Moe {
                router,
                experts,
                shared_gate,
                shared_up,
                shared_down,
                shared_gate_inp,
                ..
            } => {
                let mut total = router.gpu_bytes();
                if let Some(ex) = experts.first() {
                    total += (ex.gate.gpu_bytes() + ex.up.gpu_bytes() + ex.down.gpu_bytes())
                        * (n_experts_used as u64);
                }
                for m in [shared_gate, shared_up, shared_down, shared_gate_inp]
                    .into_iter()
                    .flatten()
                {
                    total += m.gpu_bytes();
                }
                total
            }
            Self::PackedMoe {
                router,
                exp_probs_b,
                gate,
                up,
                down,
                shared_gate,
                shared_up,
                shared_down,
                shared_gate_inp,
                ..
            } => {
                let mut total = router.gpu_bytes()
                    + exp_probs_b.as_ref().map_or(0, |b| b.byte_len() as u64)
                    + gate.active_gpu_bytes(n_experts_used)
                    + up.active_gpu_bytes(n_experts_used)
                    + down.active_gpu_bytes(n_experts_used);
                for m in [shared_gate, shared_up, shared_down, shared_gate_inp]
                    .into_iter()
                    .flatten()
                {
                    total += m.gpu_bytes();
                }
                total
            }
        }
    }
}

pub fn load_frontier_ffn_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    l: usize,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<FrontierFfnWeights> {
    let is_dense = cfg.n_experts == 0 || l < cfg.frontier.n_layer_dense_lead;
    if is_dense {
        let gate = load_matrix(dev, gguf, &format!("blk.{l}.ffn_gate.weight"), opts, bytes)?;
        let up = load_matrix(dev, gguf, &format!("blk.{l}.ffn_up.weight"), opts, bytes)?;
        let down = load_matrix(dev, gguf, &format!("blk.{l}.ffn_down.weight"), opts, bytes)?;
        return Ok(FrontierFfnWeights::Dense { gate, up, down });
    }

    let router = load_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_inp.weight"),
        opts,
        bytes,
    )?;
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
    let gate_up_3d = format!("blk.{l}.ffn_gate_up_exps.weight");
    let gate_3d = format!("blk.{l}.ffn_gate_exps.weight");
    let up_3d = format!("blk.{l}.ffn_up_exps.weight");
    let down_3d = format!("blk.{l}.ffn_down_exps.weight");

    if gguf.tensors.contains_key(&gate_up_3d) && gguf.tensors.contains_key(&down_3d) {
        let gu_info = gguf.tensor_info(&gate_up_3d)?;
        let (slices, total_rows, cols) = gu_info.shape_3d()?;
        let half_rows = total_rows / 2;
        let down_info = gguf.tensor_info(&down_3d)?;
        let (down_slices, d_rows, d_cols) = down_info.shape_3d()?;
        // Inkling Mini uses Q5_K gate/up and alternates Q5_1 and Q8_0 down projections.
        // Keep all expert IDs, weights and activations on device across the entire batch.
        let down_type = down_info.ggml_type.to_dtype()?;
        if matches!(cfg.frontier.ffn_activation, FfnActivation::SiTu)
            && cfg.frontier.expert_gating_sigmoid
            && !cfg.frontier.has_shared_expert
            && gu_info.ggml_type.to_dtype()? == DType::Q5_K
            && matches!(down_type, DType::Q5_1 | DType::Q8_0)
            && cfg.n_experts <= 512
            && (1..=32).contains(&cfg.n_experts_used)
            && cfg.n_experts_used <= cfg.n_experts
        {
            if slices != cfg.n_experts
                || down_slices != slices
                || router.rows() != slices
                || router.cols() != cfg.hidden_size
                || cols != cfg.hidden_size
                || d_rows != cols
                || total_rows != 2 * cfg.expert_intermediate_size
                || d_cols != half_rows
                || !cols.is_multiple_of(256)
                || !d_cols.is_multiple_of(32)
                || exp_probs_b.as_ref().is_some_and(|b| b.len() != slices)
            {
                return Err(crate::config::ModelError::Unsupported(format!(
                    "invalid Inkling expert layout at layer {l}"
                )));
            }
            let gate_up = dev.create_u32_from_bytes(gguf.tensor_bytes(&gate_up_3d)?);
            let down = dev.create_u32_from_bytes(gguf.tensor_bytes(&down_3d)?);
            let bias = exp_probs_b.as_deref().map(|b| dev.create_f32(b));
            *bytes += (gate_up.byte_len()
                + down.byte_len()
                + bias.as_ref().map_or(0, GpuBuffer::byte_len)) as u64;
            return Ok(FrontierFfnWeights::InklingPacked {
                router,
                bias,
                gate_up,
                down,
                down_type,
            });
        }
        for e in 0..slices.min(cfg.n_experts) {
            let gu_raw = gguf.tensor_3d_slice_bytes(&gate_up_3d, e)?;
            let half_bytes = gu_raw.len() / 2;
            let gp = prepare_raw_slice(
                &format!("blk.{l}.ffn_gate.{e}"),
                gu_info.ggml_type,
                half_rows,
                cols,
                &gu_raw[..half_bytes],
                opts.repack_soa,
            )?;
            let up = prepare_raw_slice(
                &format!("blk.{l}.ffn_up.{e}"),
                gu_info.ggml_type,
                half_rows,
                cols,
                &gu_raw[half_bytes..],
                opts.repack_soa,
            )?;
            let dp_raw = gguf.tensor_3d_slice_bytes(&down_3d, e)?;
            let dp = prepare_raw_slice(
                &format!("blk.{l}.ffn_down.{e}"),
                down_info.ggml_type,
                d_rows,
                d_cols,
                dp_raw,
                opts.repack_soa,
            )?;
            let gate = upload_matrix(dev, gp);
            let up = upload_matrix(dev, up);
            let down = upload_matrix(dev, dp);
            *bytes += gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes();
            experts.push(ExpertWeights { gate, up, down });
        }
    } else if gguf.tensors.contains_key(&gate_3d)
        && gguf.tensors.contains_key(&up_3d)
        && gguf.tensors.contains_key(&down_3d)
    {
        let gates = load_3d_matrix_slices(dev, gguf, &gate_3d, opts, bytes)?;
        let ups = load_3d_matrix_slices(dev, gguf, &up_3d, opts, bytes)?;
        let downs = load_3d_matrix_slices(dev, gguf, &down_3d, opts, bytes)?;
        for ((g, u), d) in gates.into_iter().zip(ups).zip(downs) {
            experts.push(ExpertWeights {
                gate: g,
                up: u,
                down: d,
            });
        }
    } else {
        for e in 0..cfg.n_experts {
            let gate = load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ffn_gate.{e}.weight"),
                opts,
                bytes,
            )?;
            let up = load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ffn_up.{e}.weight"),
                opts,
                bytes,
            )?;
            let down = load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ffn_down.{e}.weight"),
                opts,
                bytes,
            )?;
            experts.push(ExpertWeights { gate, up, down });
        }
    }

    let shared_gate = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_shexp.weight"),
        opts,
        bytes,
    )?;
    let shared_up = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_up_shexp.weight"),
        opts,
        bytes,
    )?;
    let shared_down = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_down_shexp.weight"),
        opts,
        bytes,
    )?;
    let shared_gate_inp = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
        opts,
        bytes,
    )?;

    Ok(FrontierFfnWeights::Moe {
        router,
        exp_probs_b,
        experts,
        shared_gate,
        shared_up,
        shared_down,
        shared_gate_inp,
    })
}

pub fn apply_ffn_activation_gpu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    out: &GpuBuffer,
    len: usize,
) {
    match cfg.frontier.ffn_activation {
        FfnActivation::SwiGlu => activation::fused_swiglu(dev, gate, up, out, len),
        FfnActivation::GeGlu => activation::fused_geglu(dev, gate, up, out, len),
        FfnActivation::SwiGluOai => activation::fused_swiglu_oai(
            dev,
            gate,
            up,
            out,
            len,
            cfg.frontier.swiglu_oai_alpha,
            cfg.frontier.swiglu_oai_limit,
        ),
        FfnActivation::SiTu => activation::fused_situ(
            dev,
            gate,
            up,
            out,
            len,
            cfg.frontier.inkling2.situ_beta,
            cfg.frontier.inkling2.situ_linear_beta,
        ),
        FfnActivation::SwiGluClamped => activation::fused_swiglu_clamped(
            dev,
            gate,
            up,
            out,
            len,
            cfg.frontier.swiglu_clamp_limit,
        ),
        FfnActivation::ReluSqrClamped => {
            if !std::ptr::eq(up, out) {
                copy_slice(dev, up, out, 0, 0, len);
            }
            activation::relu_sqr_tanh_clamp_inplace(
                dev,
                out,
                len,
                cfg.frontier.nemochonk.relu_sqr_limit,
            );
        }
    }
}

pub(crate) fn try_fused_swiglu_ffn_b1(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    down: &WeightMatrix,
    inp: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
    prequant_x_q8: bool,
) -> bool {
    let h = gate.cols();
    let inter = gate.rows();
    if batch != 1
        || inter > 2048
        || cfg.frontier.ffn_activation != FfnActivation::SwiGlu
        || !dev.has_fixed_plane_dim(32)
        || !down.supports_fwht_q8_1_dp4a(dev)
        || !h.is_multiple_of(32)
        || !inter.is_multiple_of(32)
        || !matches!(
            (gate, up),
            (WeightMatrix::UProg24 { .. }, WeightMatrix::UProg24 { .. })
                | (WeightMatrix::UProg45 { .. }, WeightMatrix::UProg45 { .. })
                | (WeightMatrix::UProg46 { .. }, WeightMatrix::UProg46 { .. })
        )
    {
        return false;
    }
    if prequant_x_q8 {
        if scratch.x_q8_qs.len < (h / 4).next_multiple_of(4)
            || scratch.x_q8_scales.len < h / 32
            || scratch.x_q8_sums.len < h / 32
            || scratch.x_q8_qs_alt.len < (inter / 4).next_multiple_of(4)
            || scratch.x_q8_scales_alt.len < inter / 32
            || scratch.x_q8_sums_alt.len < inter / 32
        {
            return false;
        }
    } else {
        scratch.ensure_x_q8_1(dev, 1, h.max(inter));
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            dev,
            inp,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            h,
        );
    }
    match (gate, up) {
        (
            WeightMatrix::UProg24 {
                plane_hi: g_hi,
                plane_lo: g_lo,
                scales: g_sc,
                ..
            },
            WeightMatrix::UProg24 {
                plane_hi: u_hi,
                plane_lo: u_lo,
                scales: u_sc,
                ..
            },
        ) => {
            uma_quant_kernels::gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                dev,
                g_hi,
                g_lo,
                g_sc,
                u_hi,
                u_lo,
                u_sc,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                inter,
                h,
            );
        }
        (
            WeightMatrix::UProg45 {
                plane_b4: g_b4,
                plane_b1: g_b1,
                scales: g_sc,
                ..
            },
            WeightMatrix::UProg45 {
                plane_b4: u_b4,
                plane_b1: u_b1,
                scales: u_sc,
                ..
            },
        ) => {
            uma_quant_kernels::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                dev,
                g_b4,
                g_b1,
                g_sc,
                u_b4,
                u_b1,
                u_sc,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                inter,
                h,
                5,
            );
        }
        (
            WeightMatrix::UProg46 {
                plane_b4: g_b4,
                plane_b2: g_b2,
                scales: g_sc,
                ..
            },
            WeightMatrix::UProg46 {
                plane_b4: u_b4,
                plane_b2: u_b2,
                scales: u_sc,
                ..
            },
        ) => {
            uma_quant_kernels::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                dev,
                g_b4,
                g_b2,
                g_sc,
                u_b4,
                u_b2,
                u_sc,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                inter,
                h,
                6,
            );
        }
        _ => unreachable!(),
    }
    down.linear_prequantized_fwht_q8_1_blocksum(
        dev,
        &scratch.x_q8_qs_alt,
        &scratch.x_q8_scales_alt,
        &scratch.x_q8_sums_alt,
        out,
    )
}

#[derive(Debug, Default, Clone, Copy)]
pub struct PackedMoeProf {
    pub router_ms: f64,
    pub shexp_ms: f64,
    pub moe_s1_ms: f64,
    pub moe_s2_ms: f64,
}

/// Executes dense or MoE (+ optional shared expert) FFN on GPU, writing result into `out_buf` (`[batch, hidden_size]`).
/// Optionally accepts pre-computed router input (`router_inp_opt`) for Gemma 4's normalized/scaled MoE router.
pub fn gpu_forward_ffn(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    ffn: &FrontierFfnWeights,
    inp: &GpuBuffer,
    router_inp_opt: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    gpu_forward_ffn_ex(
        dev,
        cfg,
        ffn,
        inp,
        router_inp_opt,
        out_buf,
        batch,
        scratch,
        false,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_ffn_ex(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    ffn: &FrontierFfnWeights,
    inp: &GpuBuffer,
    router_inp_opt: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
    prequant_x_q8: bool,
    mut moe_prof: Option<&mut PackedMoeProf>,
) -> Result<()> {
    let h = cfg.hidden_size;
    match ffn {
        FrontierFfnWeights::InklingPacked {
            router,
            bias,
            gate_up,
            down,
            down_type,
        } => {
            let k = cfg.n_experts_used;
            let width = cfg.expert_intermediate_size;
            let router_input = router_inp_opt.unwrap_or(inp);
            let renorm = cfg.frontier.expert_weights_norm && k > 1;
            let scale = cfg.frontier.expert_weights_scale;
            if batch == 1
                && cfg.n_experts * h <= 65_536
                && let WeightMatrix::F32 { buf, .. } = router
            {
                moe::moe_router_gemv_topk_sigmoid_bias_b1(
                    dev,
                    buf,
                    router_input,
                    bias.as_ref(),
                    &scratch.q4_moe_top_idx,
                    &scratch.q4_moe_top_w,
                    cfg.n_experts,
                    h,
                    k,
                    renorm,
                    scale,
                );
            } else {
                router.linear(
                    dev,
                    router_input,
                    &scratch.moe_router_logits,
                    &scratch.partial_scratch,
                    batch,
                );
                moe::moe_topk_sigmoid_bias(
                    dev,
                    &scratch.moe_router_logits,
                    bias.as_ref(),
                    &scratch.q4_moe_top_idx,
                    &scratch.q4_moe_top_w,
                    batch,
                    cfg.n_experts,
                    k,
                    renorm,
                    scale,
                );
            }
            let ink = &cfg.frontier.inkling2;
            moe::inkling_gate_up(
                dev,
                gate_up,
                inp,
                &scratch.q4_moe_top_idx,
                &scratch.q4_moe_act,
                batch,
                h,
                width,
                k,
                ink.situ_beta,
                ink.situ_linear_beta,
            );
            moe::moe_stage2_ggml_raw(
                dev,
                down,
                *down_type,
                &scratch.q4_moe_act,
                &scratch.q4_moe_top_idx,
                &scratch.q4_moe_top_w,
                out_buf,
                batch,
                h,
                width,
                k,
            );
            Ok(())
        }
        FrontierFfnWeights::Dense { gate, up, down } => {
            let inter = gate.rows();
            if !try_fused_swiglu_ffn_b1(
                dev,
                cfg,
                gate,
                up,
                down,
                inp,
                out_buf,
                batch,
                scratch,
                prequant_x_q8,
            ) {
                let g_buf = scratch.gate.clone();
                let u_buf = scratch.up.clone();
                linear_normed_group_prequant_fwht(
                    dev,
                    scratch,
                    inp,
                    batch,
                    h,
                    prequant_x_q8,
                    &[(gate, &g_buf), (up, &u_buf)],
                );
                apply_ffn_activation_gpu(
                    dev,
                    cfg,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * inter,
                );
                linear_blocksum(dev, scratch, down, &g_buf, out_buf, batch);
            }
            Ok(())
        }
        FrontierFfnWeights::Moe {
            router,
            exp_probs_b,
            experts,
            shared_gate,
            shared_up,
            shared_down,
            shared_gate_inp,
        } => {
            let n_exp = experts.len();
            let k_used = cfg.n_experts_used.min(n_exp).max(1);
            let mut out_host = vec![0.0f32; batch * h];
            let router_src = router_inp_opt.unwrap_or(inp);
            let tok_in_buf = dev.empty_f32(h);
            let router_row_buf = dev.empty_f32(h);

            for t in 0..batch {
                copy_slice(dev, inp, &tok_in_buf, t * h, 0, h);
                copy_slice(dev, router_src, &router_row_buf, t * h, 0, h);
                router.linear(
                    dev,
                    &router_row_buf,
                    &scratch.moe_router_logits,
                    &scratch.partial_scratch,
                    1,
                );
                let weights = if cfg.frontier.expert_gating_sigmoid {
                    let logits = dev.read_f32(&scratch.moe_router_logits)?;
                    logits[..n_exp]
                        .iter()
                        .map(|&z| 1.0 / (1.0 + (-z).exp()))
                        .collect::<Vec<_>>()
                } else {
                    activation::softmax_rows(
                        dev,
                        &scratch.moe_router_logits,
                        &scratch.moe_probs,
                        1,
                        n_exp,
                    );
                    dev.read_f32(&scratch.moe_probs)?[..n_exp].to_vec()
                };

                let mut scored: Vec<(usize, f32)> = (0..n_exp)
                    .map(|i| {
                        let bias = exp_probs_b.as_ref().map(|b| b[i]).unwrap_or(0.0);
                        (i, weights[i] + bias)
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));

                let raw_selected: Vec<(usize, f32)> = scored[..k_used]
                    .iter()
                    .map(|&(idx, _)| (idx, weights[idx]))
                    .collect();
                let sum_w: f32 = raw_selected.iter().map(|&(_, w)| w).sum();
                let scale = cfg.frontier.expert_weights_scale;

                sampling::zero_f32(dev, &scratch.moe_accum, h);
                for (ex_id, w_val) in raw_selected {
                    let eff_w = if cfg.frontier.expert_weights_norm && k_used > 1 {
                        (w_val / sum_w.max(1e-9)) * scale
                    } else {
                        w_val * scale
                    };
                    let ex = &experts[ex_id];
                    let e_inter = ex.gate.rows();
                    ex.gate
                        .linear(dev, &tok_in_buf, &scratch.gate, &scratch.partial_scratch, 1);
                    ex.up
                        .linear(dev, &tok_in_buf, &scratch.up, &scratch.partial_scratch, 1);
                    apply_ffn_activation_gpu(
                        dev,
                        cfg,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        e_inter,
                    );
                    ex.down.linear(
                        dev,
                        &scratch.gate,
                        &scratch.ffn_out,
                        &scratch.partial_scratch,
                        1,
                    );
                    sampling::scale_add_f32(dev, &scratch.moe_accum, &scratch.ffn_out, eff_w, h);
                }

                // Shared expert (+ optional sigmoid shared gate)
                if let (Some(sg), Some(su), Some(sd)) = (shared_gate, shared_up, shared_down) {
                    let sh_inter = sg.rows();
                    sg.linear(dev, &tok_in_buf, &scratch.gate, &scratch.partial_scratch, 1);
                    su.linear(dev, &tok_in_buf, &scratch.up, &scratch.partial_scratch, 1);
                    activation::fused_swiglu(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        sh_inter,
                    );
                    sd.linear(
                        dev,
                        &scratch.gate,
                        &scratch.ffn_out,
                        &scratch.partial_scratch,
                        1,
                    );
                    let gate_scale = if let Some(ginp) = shared_gate_inp {
                        ginp.linear(
                            dev,
                            &tok_in_buf,
                            &scratch.moe_router_logits,
                            &scratch.partial_scratch,
                            1,
                        );
                        let gv = dev.read_f32(&scratch.moe_router_logits)?[0];
                        1.0 / (1.0 + (-gv).exp())
                    } else {
                        1.0
                    };
                    sampling::scale_add_f32(
                        dev,
                        &scratch.moe_accum,
                        &scratch.ffn_out,
                        gate_scale,
                        h,
                    );
                }

                let acc_host = dev.read_f32(&scratch.moe_accum)?;
                out_host[t * h..(t + 1) * h].copy_from_slice(&acc_host[..h]);
            }

            let uploaded = dev.create_f32(&out_host);
            copy_slice(dev, &uploaded, out_buf, 0, 0, batch * h);
            Ok(())
        }
        FrontierFfnWeights::PackedMoe {
            router,
            exp_probs_b,
            gate,
            up,
            down,
            shared_gate,
            shared_up,
            shared_down,
            shared_gate_inp,
            d_ff_local,
        } => {
            let k = cfg.n_experts_used;
            let router_input = router_inp_opt.unwrap_or(inp);
            let renorm = cfg.frontier.expert_weights_norm && k > 1;
            let scale = cfg.frontier.expert_weights_scale;
            let is_sqrtsoftplus = cfg.arch == crate::config::ModelArch::DeepSeekV41
                && cfg.frontier.deepseek41.scoring_func == "sqrtsoftplus";
            let t_rt = moe_prof.as_ref().map(|_| {
                let _ = dev.sync();
                std::time::Instant::now()
            });
            if batch == 1
                && cfg.n_experts <= 512
                && cfg.n_experts * h <= 65_536
                && let WeightMatrix::F32 { buf, .. } = router
            {
                if is_sqrtsoftplus {
                    moe::moe_router_gemv_topk_sqrtsoftplus_bias_b1(
                        dev,
                        buf,
                        router_input,
                        exp_probs_b.as_ref(),
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        cfg.n_experts,
                        h,
                        k,
                        renorm,
                        scale,
                    );
                } else {
                    moe::moe_router_gemv_topk_sigmoid_bias_b1(
                        dev,
                        buf,
                        router_input,
                        exp_probs_b.as_ref(),
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        cfg.n_experts,
                        h,
                        k,
                        renorm,
                        scale,
                    );
                }
            } else {
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.moe_router_logits,
                    batch * cfg.n_experts,
                );
                router.linear(
                    dev,
                    router_input,
                    &scratch.moe_router_logits,
                    &scratch.partial_scratch,
                    batch,
                );
                if is_sqrtsoftplus {
                    moe::moe_topk_sqrtsoftplus_bias(
                        dev,
                        &scratch.moe_router_logits,
                        exp_probs_b.as_ref(),
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        batch,
                        cfg.n_experts,
                        k,
                        renorm,
                        scale,
                    );
                } else {
                    moe::moe_topk_sigmoid_bias(
                        dev,
                        &scratch.moe_router_logits,
                        exp_probs_b.as_ref(),
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        batch,
                        cfg.n_experts,
                        k,
                        renorm,
                        scale,
                    );
                }
            }
            if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_rt) {
                let _ = dev.sync();
                prof.router_ms += t0.elapsed().as_secs_f64() * 1e3;
            }

            let (act_kind, p0, p1) = match cfg.frontier.ffn_activation {
                FfnActivation::SwiGlu => (0u32, 0.0f32, 0.0f32),
                FfnActivation::SwiGluOai => (
                    1u32,
                    cfg.frontier.swiglu_oai_alpha,
                    cfg.frontier.swiglu_oai_limit,
                ),
                FfnActivation::SiTu => (
                    2u32,
                    cfg.frontier.inkling2.situ_beta,
                    cfg.frontier.inkling2.situ_linear_beta,
                ),
                FfnActivation::SwiGluClamped => (3u32, 0.0f32, cfg.frontier.swiglu_clamp_limit),
                FfnActivation::ReluSqrClamped => {
                    (4u32, 0.0f32, cfg.frontier.nemochonk.relu_sqr_limit)
                }
                FfnActivation::GeGlu => {
                    return Err(ModelError::Unsupported(
                        "PackedMoe does not support GeGlu activation".to_owned(),
                    ));
                }
            };

            let router_preserves_q8 = matches!(router, WeightMatrix::F32 { .. });
            let prequant_shexp = prequant_x_q8 && router_preserves_q8;
            let (sh_out_opt, sh_gate_opt) =
                if let (Some(sg), Some(su), Some(sd)) = (shared_gate, shared_up, shared_down) {
                    let t_sh = moe_prof.as_ref().map(|_| std::time::Instant::now());
                    let sh_inter = sg.rows();
                    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_shexp_out, batch * h);
                    let sh_out = scratch.hy4_shexp_out.clone();
                    if !try_fused_swiglu_ffn_b1(
                        dev,
                        cfg,
                        sg,
                        su,
                        sd,
                        inp,
                        &sh_out,
                        batch,
                        scratch,
                        prequant_shexp,
                    ) {
                        let g_buf = scratch.gate.clone();
                        let u_buf = scratch.up.clone();
                        linear_normed_group_prequant_fwht(
                            dev,
                            scratch,
                            inp,
                            batch,
                            h,
                            prequant_shexp,
                            &[(sg, &g_buf), (su, &u_buf)],
                        );
                        apply_ffn_activation_gpu(
                            dev,
                            cfg,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.gate,
                            batch * sh_inter,
                        );
                        linear_blocksum(dev, scratch, sd, &g_buf, &sh_out, batch);
                    }
                    let sh_gate_buf = if let Some(ginp) = shared_gate_inp {
                        ExecutionScratch::ensure_gpu_f32(
                            dev,
                            &mut scratch.moe_router_logits,
                            batch.max(cfg.n_experts),
                        );
                        let rlog = scratch.moe_router_logits.clone();
                        linear_blocksum(dev, scratch, ginp, inp, &rlog, batch);
                        Some(rlog)
                    } else {
                        None
                    };
                    if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_sh) {
                        let _ = dev.sync();
                        prof.shexp_ms += t0.elapsed().as_secs_f64() * 1e3;
                    }
                    (Some(sh_out), sh_gate_buf)
                } else {
                    (None, None)
                };

            let fused_shared = gpu_forward_packed_moe_exec(
                dev,
                gate,
                up,
                down,
                inp,
                out_buf,
                batch,
                h,
                *d_ff_local,
                k,
                act_kind,
                p0,
                p1,
                sh_out_opt.as_ref(),
                sh_gate_opt.as_ref(),
                moe_prof,
                scratch,
            )?;

            if let Some(sh_out) = sh_out_opt.as_ref()
                && !fused_shared
            {
                if let Some(rlog) = sh_gate_opt.as_ref() {
                    moe::add_sigmoid_gated_inplace(dev, out_buf, sh_out, rlog, batch, h);
                } else {
                    add_inplace(dev, out_buf, sh_out, batch * h);
                }
            }
            Ok(())
        }
    }
}

pub(crate) fn packed_moe_supports_b1_blocksum(
    dev: &UmaDevice,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
) -> bool {
    dev.supports_native_dp4a
        && dev.supports_f16
        && dev.plane_size_min >= 16
        && match (gate, up, down) {
            (
                PackedMoeProj::UProg24 {
                    plane_hi: g_hi,
                    plane_lo: g_lo,
                    ..
                },
                PackedMoeProj::UProg24 {
                    plane_hi: u_hi,
                    plane_lo: u_lo,
                    ..
                },
                PackedMoeProj::UProg24 {
                    plane_hi: d_hi,
                    plane_lo: d_lo,
                    ..
                },
            ) => {
                g_hi.len.is_multiple_of(2)
                    && g_lo.len.is_multiple_of(2)
                    && u_hi.len.is_multiple_of(2)
                    && u_lo.len.is_multiple_of(2)
                    && d_hi.len.is_multiple_of(2)
                    && d_lo.len.is_multiple_of(2)
            }
            (
                PackedMoeProj::U3Sliced {
                    plane_b2: g_b2,
                    plane_b1: g_b1,
                    ..
                },
                PackedMoeProj::U3Sliced {
                    plane_b2: u_b2,
                    plane_b1: u_b1,
                    ..
                },
                PackedMoeProj::U3Sliced {
                    plane_b2: d_b2,
                    plane_b1: d_b1,
                    ..
                },
            ) => {
                dev.has_fixed_plane_dim(32)
                    && std::env::var_os("DUBU_MOE_S1_DP4A").is_some()
                    && g_b2.len.is_multiple_of(4)
                    && g_b1.len.is_multiple_of(4)
                    && u_b2.len.is_multiple_of(4)
                    && u_b1.len.is_multiple_of(4)
                    && d_b2.len.is_multiple_of(4)
                    && d_b1.len.is_multiple_of(4)
            }
            (
                PackedMoeProj::U2I8 { plane_b2: g_b2, .. },
                PackedMoeProj::U2I8 { plane_b2: u_b2, .. },
                PackedMoeProj::U2I8 { plane_b2: d_b2, .. },
            ) => {
                dev.has_fixed_plane_dim(32)
                    && std::env::var_os("DUBU_MOE_S1_DP4A").is_some()
                    && g_b2.len.is_multiple_of(4)
                    && u_b2.len.is_multiple_of(4)
                    && d_b2.len.is_multiple_of(4)
            }
            _ => false,
        }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_moe_forward_uma_b1_blocksum(
    dev: &UmaDevice,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    scratch: &ExecutionScratch,
    in_dim: usize,
    d_ff_local: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) -> bool {
    try_moe_forward_uma_b1_blocksum_prof(
        dev,
        gate,
        up,
        down,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        top_idx,
        top_w,
        shared_out,
        shared_gate,
        out_buf,
        scratch,
        in_dim,
        d_ff_local,
        k_used,
        alpha,
        limit,
        act_type,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_moe_forward_uma_b1_blocksum_prof(
    dev: &UmaDevice,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    scratch: &ExecutionScratch,
    in_dim: usize,
    d_ff_local: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
    moe_prof: Option<&mut PackedMoeProf>,
) -> bool {
    if !dev.supports_native_dp4a
        || !dev.supports_f16
        || dev.plane_size_min < 16
        || k_used == 0
        || !in_dim.is_multiple_of(32)
        || !d_ff_local.is_multiple_of(32)
        || x_q8_qs.len < (in_dim / 4).next_multiple_of(4)
        || x_q8_scales.len < in_dim / 32
        || x_q8_sums.len < in_dim / 32
        || scratch.q4_moe_act_qs.len < (k_used * d_ff_local / 4).next_multiple_of(4)
        || scratch.q4_moe_act_sc.len < k_used * d_ff_local / 32
        || scratch.moe_act_q8_sums.len < k_used * d_ff_local / 32
    {
        return false;
    }
    match (gate, up, down) {
        (
            PackedMoeProj::UProg24 {
                plane_hi: g_hi,
                plane_lo: g_lo,
                scales: g_sc,
                ..
            },
            PackedMoeProj::UProg24 {
                plane_hi: u_hi,
                plane_lo: u_lo,
                scales: u_sc,
                ..
            },
            PackedMoeProj::UProg24 {
                plane_hi: d_hi,
                plane_lo: d_lo,
                scales: d_sc,
                ..
            },
        ) if g_hi.len.is_multiple_of(2)
            && g_lo.len.is_multiple_of(2)
            && u_hi.len.is_multiple_of(2)
            && u_lo.len.is_multiple_of(2)
            && d_hi.len.is_multiple_of(2)
            && d_lo.len.is_multiple_of(2) =>
        {
            moe::moe_forward_uprog24_q8_1_blocksum(
                dev,
                g_hi,
                g_lo,
                g_sc,
                u_hi,
                u_lo,
                u_sc,
                d_hi,
                d_lo,
                d_sc,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                top_idx,
                top_w,
                &scratch.q4_moe_act_qs,
                &scratch.q4_moe_act_sc,
                &scratch.moe_act_q8_sums,
                shared_out,
                shared_gate,
                out_buf,
                1,
                in_dim,
                d_ff_local,
                k_used,
                alpha,
                limit,
                act_type,
            );
            true
        }
        (
            PackedMoeProj::U3Sliced {
                plane_b2: g_b2,
                plane_b1: g_b1,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U3Sliced {
                plane_b2: u_b2,
                plane_b1: u_b1,
                scales: u_sc,
                ..
            },
            PackedMoeProj::U3Sliced {
                plane_b2: d_b2,
                plane_b1: d_b1,
                scales: d_sc,
                ..
            },
        ) if dev.has_fixed_plane_dim(32)
            && std::env::var_os("DUBU_MOE_S1_DP4A").is_some()
            && g_b2.len.is_multiple_of(4)
            && g_b1.len.is_multiple_of(4)
            && u_b2.len.is_multiple_of(4)
            && u_b1.len.is_multiple_of(4)
            && d_b2.len.is_multiple_of(4)
            && d_b1.len.is_multiple_of(4) =>
        {
            if let Some(prof) = moe_prof {
                let t1 = std::time::Instant::now();
                moe::moe_stage1_u3_sliced_dp4a_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                    alpha,
                    limit,
                    act_type,
                );
                let _ = dev.sync();
                prof.moe_s1_ms += t1.elapsed().as_secs_f64() * 1e3;
                let t2 = std::time::Instant::now();
                moe::moe_stage2_u3_sliced_q8_1_blocksum(
                    dev,
                    d_b2,
                    d_b1,
                    d_sc,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    top_idx,
                    top_w,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                );
                let _ = dev.sync();
                prof.moe_s2_ms += t2.elapsed().as_secs_f64() * 1e3;
            } else {
                moe::moe_forward_u3_sliced_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    d_b2,
                    d_b1,
                    d_sc,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    top_idx,
                    top_w,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                    alpha,
                    limit,
                    act_type,
                );
            }
            true
        }
        (
            PackedMoeProj::U2I8 {
                plane_b2: g_b2,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U2I8 {
                plane_b2: u_b2,
                scales: u_sc,
                ..
            },
            PackedMoeProj::U2I8 {
                plane_b2: d_b2,
                scales: d_sc,
                ..
            },
        ) if dev.has_fixed_plane_dim(32)
            && std::env::var_os("DUBU_MOE_S1_DP4A").is_some()
            && g_b2.len.is_multiple_of(4)
            && u_b2.len.is_multiple_of(4)
            && d_b2.len.is_multiple_of(4) =>
        {
            if let Some(prof) = moe_prof {
                let t1 = std::time::Instant::now();
                moe::moe_stage1_u2_i8_dp4a_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                    alpha,
                    limit,
                    act_type,
                );
                let _ = dev.sync();
                prof.moe_s1_ms += t1.elapsed().as_secs_f64() * 1e3;
                let t2 = std::time::Instant::now();
                moe::moe_stage2_u2_i8_q8_1_blocksum(
                    dev,
                    d_b2,
                    d_sc,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    top_idx,
                    top_w,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                );
                let _ = dev.sync();
                prof.moe_s2_ms += t2.elapsed().as_secs_f64() * 1e3;
            } else {
                moe::moe_forward_u2_i8_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    d_b2,
                    d_sc,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    top_idx,
                    top_w,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k_used,
                    alpha,
                    limit,
                    act_type,
                );
            }
            true
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_forward_packed_moe_exec(
    dev: &UmaDevice,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    ffn_in: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    in_dim: usize,
    d_ff_local: usize,
    k: usize,
    act_kind: u32,
    p0: f32,
    p1: f32,
    shared_out: Option<&GpuBuffer>,
    shared_gate: Option<&GpuBuffer>,
    mut moe_prof: Option<&mut PackedMoeProf>,
    scratch: &mut ExecutionScratch,
) -> Result<bool> {
    if batch == 1
        && packed_moe_supports_b1_blocksum(dev, gate, up, down)
        && in_dim.is_multiple_of(32)
        && d_ff_local.is_multiple_of(32)
        && ffn_in.len.is_multiple_of(4)
        && scratch.x_q8_qs.len >= (in_dim / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= in_dim / 32
        && scratch.x_q8_sums.len >= in_dim / 32
    {
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            dev,
            ffn_in,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            in_dim,
        );
        if try_moe_forward_uma_b1_blocksum_prof(
            dev,
            gate,
            up,
            down,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &scratch.q4_moe_top_idx,
            &scratch.q4_moe_top_w,
            shared_out,
            shared_gate,
            out_buf,
            scratch,
            in_dim,
            d_ff_local,
            k,
            p0,
            p1,
            act_kind,
            moe_prof.as_deref_mut(),
        ) {
            return Ok(true);
        }
    }
    if batch >= 2 {
        scratch.ensure_mm_moe_slot_out(dev, batch * k * in_dim);
    }
    if scratch.mm_normed_fwht.len < batch * in_dim {
        scratch.mm_normed_fwht = dev.empty_f32((batch * in_dim).next_power_of_two());
    }
    let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
        materialize_active_moe_trio(dev, gate, up, down, &scratch.q4_moe_top_idx, batch * k)?;
    let gate = &*gate_staged;
    let up = &*up_staged;
    let down = &*down_staged;
    let s1_top_idx = &*s1_top_idx;
    let s2_top_idx = &*s2_top_idx;
    if same_idx
        && let (
            PackedMoeProj::F32 { buf: g_f32, .. },
            PackedMoeProj::F32 { buf: u_f32, .. },
            PackedMoeProj::F32 { buf: d_f32, .. },
        ) = (gate, up, down)
    {
        moe::moe_forward_f32_packed_act(
            dev,
            g_f32,
            u_f32,
            d_f32,
            ffn_in,
            s1_top_idx,
            &scratch.q4_moe_top_w,
            &scratch.q4_moe_act,
            None,
            out_buf,
            batch,
            in_dim,
            d_ff_local,
            k,
            p0,
            p1,
            act_kind,
        );
        return Ok(false);
    }

    let stage1_needs_fwht = gate.expects_fwht_input() || up.expects_fwht_input();
    if stage1_needs_fwht {
        uma_quant_kernels::fwht_rows_block32(dev, ffn_in, &scratch.mm_normed_fwht, batch * in_dim);
    }
    let down_needs_fwht = down.expects_fwht_input();
    let n_slots = batch * k;
    let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
    let tiles_opt = if scratch.mm_moe_tile_meta.len >= max_tiles * 34 {
        Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
    } else {
        None
    };
    let slot_opt_wmma = if batch >= 2 {
        Some(&scratch.mm_moe_slot_out)
    } else {
        None
    };
    if same_idx {
        match (gate, up, down) {
            (
                PackedMoeProj::U3Sliced {
                    plane_b2: g_b2,
                    plane_b1: g_b1,
                    scales: g_sc,
                    ..
                },
                PackedMoeProj::U3Sliced {
                    plane_b2: u_b2,
                    plane_b1: u_b1,
                    scales: u_sc,
                    ..
                },
                PackedMoeProj::U3Sliced {
                    plane_b2: d_b2,
                    plane_b1: d_b1,
                    scales: d_sc,
                    ..
                },
            ) => {
                if moe::moe_forward_u3_sliced_grouped_wmma(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    d_b2,
                    d_b1,
                    d_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_moe_act_rot,
                    None,
                    slot_opt_wmma,
                    tiles_opt,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                ) {
                    return Ok(false);
                }
            }
            (
                PackedMoeProj::U2I8 {
                    plane_b2: g_b2,
                    scales: g_sc,
                    ..
                },
                PackedMoeProj::U2I8 {
                    plane_b2: u_b2,
                    scales: u_sc,
                    ..
                },
                PackedMoeProj::U2I8 {
                    plane_b2: d_b2,
                    scales: d_sc,
                    ..
                },
            ) => {
                if moe::moe_forward_u2_i8_grouped_wmma(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    d_b2,
                    d_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_top_w,
                    &scratch.q4_moe_act_rot,
                    None,
                    slot_opt_wmma,
                    tiles_opt,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                ) {
                    return Ok(false);
                }
            }
            (
                PackedMoeProj::Q8_0SoA {
                    qs: g_qs,
                    scales: g_sc,
                    qs_row_stride_u32: gu_qs_str,
                    scales_per_row_u32: gu_sc_str,
                    ..
                },
                PackedMoeProj::Q8_0SoA {
                    qs: u_qs,
                    scales: u_sc,
                    ..
                },
                PackedMoeProj::Q8_0SoA {
                    qs: d_qs,
                    scales: d_sc,
                    qs_row_stride_u32: dn_qs_str,
                    scales_per_row_u32: dn_sc_str,
                    ..
                },
            ) if moe::moe_forward_q8_0_soa_grouped_wmma(
                dev,
                g_qs,
                g_sc,
                u_qs,
                u_sc,
                d_qs,
                d_sc,
                ffn_in,
                s1_top_idx,
                &scratch.q4_moe_top_w,
                &scratch.q4_moe_act,
                None,
                slot_opt_wmma,
                tiles_opt,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                *gu_qs_str,
                *gu_sc_str,
                *dn_qs_str,
                *dn_sc_str,
                p0,
                p1,
                act_kind,
            ) =>
            {
                return Ok(false);
            }
            _ => {}
        }
    }

    let use_stage2_dp4a = batch == 1
        && dev.has_fixed_plane_dim(32)
        && dev.supports_native_dp4a
        && dev.supports_f16
        && in_dim.is_multiple_of(32)
        && d_ff_local.is_multiple_of(32)
        && matches!(
            (gate, up),
            (
                PackedMoeProj::U3Sliced { .. },
                PackedMoeProj::U3Sliced { .. }
            ) | (PackedMoeProj::U2I8 { .. }, PackedMoeProj::U2I8 { .. })
        )
        && match down {
            PackedMoeProj::U3Sliced {
                plane_b2, plane_b1, ..
            } => plane_b2.len.is_multiple_of(2) && plane_b1.len.is_multiple_of(2),
            PackedMoeProj::U2I8 { plane_b2, .. } => plane_b2.len.is_multiple_of(2),
            _ => false,
        }
        && std::env::var_os("DUBU_MOE_S2_FP32").is_none();

    if use_stage2_dp4a {
        let act_blocks = (k * (d_ff_local / 32)).max(1);
        let act_qs_words = (act_blocks * 8).next_multiple_of(4).max(4);
        ExecutionScratch::ensure_gpu_u32(dev, &mut scratch.q4_moe_act_qs, act_qs_words);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_moe_act_sc, act_blocks);
        ExecutionScratch::ensure_gpu_u32(dev, &mut scratch.moe_act_q8_sums, act_blocks);

        let t_s1 = moe_prof.as_ref().map(|_| std::time::Instant::now());
        match (gate, up) {
            (
                PackedMoeProj::U3Sliced {
                    plane_b2: g_b2,
                    plane_b1: g_b1,
                    scales: g_sc,
                    ..
                },
                PackedMoeProj::U3Sliced {
                    plane_b2: u_b2,
                    plane_b1: u_b1,
                    scales: u_sc,
                    ..
                },
            ) => {
                moe::moe_stage1_u3_sliced_act_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                );
            }
            (
                PackedMoeProj::U2I8 {
                    plane_b2: g_b2,
                    scales: g_sc,
                    ..
                },
                PackedMoeProj::U2I8 {
                    plane_b2: u_b2,
                    scales: u_sc,
                    ..
                },
            ) => {
                moe::moe_stage1_u2_i8_act_q8_1_blocksum(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    1,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                );
            }
            _ => unreachable!(),
        }
        if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_s1) {
            let _ = dev.sync();
            prof.moe_s1_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        let t_s2 = moe_prof.as_ref().map(|_| std::time::Instant::now());
        match down {
            PackedMoeProj::U3Sliced {
                plane_b2: d_b2,
                plane_b1: d_b1,
                scales: d_sc,
                ..
            } => {
                moe::moe_stage2_u3_sliced_q8_1_blocksum(
                    dev,
                    d_b2,
                    d_b1,
                    d_sc,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k,
                );
            }
            PackedMoeProj::U2I8 {
                plane_b2: d_b2,
                scales: d_sc,
                ..
            } => {
                moe::moe_stage2_u2_i8_q8_1_blocksum(
                    dev,
                    d_b2,
                    d_sc,
                    &scratch.q4_moe_act_qs,
                    &scratch.q4_moe_act_sc,
                    &scratch.moe_act_q8_sums,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    shared_out,
                    shared_gate,
                    out_buf,
                    1,
                    in_dim,
                    d_ff_local,
                    k,
                );
            }
            _ => unreachable!(),
        }
        if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_s2) {
            let _ = dev.sync();
            prof.moe_s2_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        return Ok(true);
    }

    let can_share_tile16 = same_idx
        && batch >= moe::moe_wmma_min_batch()
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && tiles_opt.is_some();
    if can_share_tile16 && let Some((tm, tc)) = tiles_opt {
        moe::moe_build_tiles16_gpu(dev, s1_top_idx, tm, tc, n_slots, k);
    }

    let t_s1 = moe_prof.as_ref().map(|_| std::time::Instant::now());
    match (gate, up) {
        (
            PackedMoeProj::UProg24 {
                plane_hi: g_hi,
                plane_lo: g_lo,
                scales: g_sc,
                ..
            },
            PackedMoeProj::UProg24 {
                plane_hi: u_hi,
                plane_lo: u_lo,
                scales: u_sc,
                ..
            },
        ) => {
            moe::moe_stage1_uprog24_act(
                dev,
                g_hi,
                g_lo,
                g_sc,
                u_hi,
                u_lo,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                tiles_opt,
                &scratch.q4_moe_act,
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                in_dim,
                d_ff_local,
                k,
                p0,
                p1,
                act_kind,
                false,
            );
        }
        (
            PackedMoeProj::Q8_0SoA {
                qs: g_qs,
                scales: g_sc,
                qs_row_stride_u32: g_qrs,
                scales_per_row_u32: g_spr,
                ..
            },
            PackedMoeProj::Q8_0SoA {
                qs: u_qs,
                scales: u_sc,
                ..
            },
        ) => {
            match act_kind {
                2 => moe::moe_stage1_q8_0_soa_f32_situ(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    ffn_in,
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    *g_qrs,
                    *g_spr,
                    p0,
                    p1,
                ),
                3 => moe::moe_stage1_q8_0_soa_f32_clamped(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    ffn_in,
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    *g_qrs,
                    *g_spr,
                    p1,
                ),
                _ => moe::moe_stage1_q8_0_soa_f32(
                    dev,
                    g_qs,
                    g_sc,
                    u_qs,
                    u_sc,
                    ffn_in,
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    *g_qrs,
                    *g_spr,
                ),
            }
            if down_needs_fwht {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch * k * d_ff_local,
                );
            }
        }
        (
            PackedMoeProj::U3Sliced {
                plane_b2: g_b2,
                plane_b1: g_b1,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U3Sliced {
                plane_b2: u_b2,
                plane_b1: u_b1,
                scales: u_sc,
                ..
            },
        ) => {
            let did_wmma = moe::moe_stage1_u3_sliced_grouped_wmma(
                dev,
                g_b2,
                g_b1,
                g_sc,
                u_b2,
                u_b1,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                tiles_opt,
                can_share_tile16,
                if down_needs_fwht {
                    &scratch.q4_moe_act_rot
                } else {
                    &scratch.q4_moe_act
                },
                batch,
                in_dim,
                d_ff_local,
                k,
                p0,
                p1,
                act_kind,
                down_needs_fwht,
            );
            if !did_wmma {
                let fuse_rot = (batch == 1 && down_needs_fwht).then_some(&scratch.q4_moe_act_rot);
                moe::moe_stage1_u3_sliced_act(
                    dev,
                    g_b2,
                    g_b1,
                    g_sc,
                    u_b2,
                    u_b1,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    fuse_rot,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                );
                if down_needs_fwht && fuse_rot.is_none() {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &scratch.q4_moe_act,
                        &scratch.q4_moe_act_rot,
                        batch * k * d_ff_local,
                    );
                }
            }
        }
        (
            PackedMoeProj::U2I8 {
                plane_b2: g_b2,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U2I8 {
                plane_b2: u_b2,
                scales: u_sc,
                ..
            },
        ) => {
            let did_wmma = moe::moe_stage1_u2_i8_grouped_wmma(
                dev,
                g_b2,
                g_sc,
                u_b2,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                tiles_opt,
                can_share_tile16,
                if down_needs_fwht {
                    &scratch.q4_moe_act_rot
                } else {
                    &scratch.q4_moe_act
                },
                batch,
                in_dim,
                d_ff_local,
                k,
                p0,
                p1,
                act_kind,
                down_needs_fwht,
            );
            if !did_wmma {
                let fuse_rot = (batch == 1 && down_needs_fwht).then_some(&scratch.q4_moe_act_rot);
                moe::moe_stage1_u2_i8_act(
                    dev,
                    g_b2,
                    g_sc,
                    u_b2,
                    u_sc,
                    &scratch.mm_normed_fwht,
                    s1_top_idx,
                    &scratch.q4_moe_act,
                    fuse_rot,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    p0,
                    p1,
                    act_kind,
                );
                if down_needs_fwht && fuse_rot.is_none() {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &scratch.q4_moe_act,
                        &scratch.q4_moe_act_rot,
                        batch * k * d_ff_local,
                    );
                }
            }
        }
        _ => {
            return Err(ModelError::Unsupported(
                "unsupported PackedMoeProj gate/up combination".to_owned(),
            ));
        }
    }
    if let (Some(prof), Some(t0)) = (moe_prof.as_deref_mut(), t_s1) {
        let _ = dev.sync();
        prof.moe_s1_ms += t0.elapsed().as_secs_f64() * 1e3;
    }

    let slot_opt = if batch >= 2 {
        Some(&scratch.mm_moe_slot_out)
    } else {
        None
    };
    let s2_act = if down_needs_fwht {
        &scratch.q4_moe_act_rot
    } else {
        &scratch.q4_moe_act
    };
    let t_s2 = moe_prof.as_ref().map(|_| std::time::Instant::now());
    let fused_shared = match down {
        PackedMoeProj::UProg24 {
            plane_hi: d_hi,
            plane_lo: d_lo,
            scales: d_sc,
            ..
        } => {
            let can_fuse_shared = batch == 1 && shared_gate.is_none() && shared_out.is_some();
            moe::moe_stage2_uprog24_ex(
                dev,
                d_hi,
                d_lo,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                if can_fuse_shared { shared_out } else { None },
                slot_opt,
                tiles_opt,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                false,
            );
            can_fuse_shared
        }
        PackedMoeProj::Q8_0SoA {
            qs: d_qs,
            scales: d_sc,
            qs_row_stride_u32: d_qrs,
            scales_per_row_u32: d_spr,
            ..
        } => {
            moe::moe_stage2_q8_0_soa_f32(
                dev,
                d_qs,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                *d_qrs,
                *d_spr,
            );
            false
        }
        PackedMoeProj::U3Sliced {
            plane_b2: d_b2,
            plane_b1: d_b1,
            scales: d_sc,
            ..
        } => {
            if moe::moe_stage2_u3_sliced_grouped_wmma(
                dev,
                d_b2,
                d_b1,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                slot_opt,
                tiles_opt,
                can_share_tile16,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
            ) {
                false
            } else {
                let can_fuse_shared = batch == 1 && shared_out.is_some();
                moe::moe_stage2_u3_sliced_splitk(
                    dev,
                    d_b2,
                    d_b1,
                    d_sc,
                    s2_act,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    if can_fuse_shared { shared_out } else { None },
                    if can_fuse_shared { shared_gate } else { None },
                    &scratch.partial_scratch,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    0,
                );
                can_fuse_shared
            }
        }
        PackedMoeProj::U2I8 {
            plane_b2: d_b2,
            scales: d_sc,
            ..
        } => {
            if moe::moe_stage2_u2_i8_grouped_wmma(
                dev,
                d_b2,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                slot_opt,
                tiles_opt,
                can_share_tile16,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
            ) {
                false
            } else {
                let can_fuse_shared = batch == 1 && shared_out.is_some();
                moe::moe_stage2_u2_i8_splitk(
                    dev,
                    d_b2,
                    d_sc,
                    s2_act,
                    s2_top_idx,
                    &scratch.q4_moe_top_w,
                    if can_fuse_shared { shared_out } else { None },
                    if can_fuse_shared { shared_gate } else { None },
                    &scratch.partial_scratch,
                    out_buf,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    0,
                );
                can_fuse_shared
            }
        }
        _ => {
            return Err(ModelError::Unsupported(
                "unsupported PackedMoeProj down projection".to_owned(),
            ));
        }
    };
    if let (Some(prof), Some(t0)) = (moe_prof, t_s2) {
        let _ = dev.sync();
        prof.moe_s2_ms += t0.elapsed().as_secs_f64() * 1e3;
    }
    Ok(fused_shared)
}
