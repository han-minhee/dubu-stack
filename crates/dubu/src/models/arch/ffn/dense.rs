use super::super::*;
use super::{FrontierFfnWeights, gpu_forward_packed_moe_exec};
use crate::kernels::{Device, GpuBuffer, activation, moe, quant, sampling};
use crate::models::config::{FfnActivation, ModelConfig, ModelError, Result};
use crate::models::scratch::{ExecutionScratch, WeightMatrix};

pub fn apply_ffn_activation_gpu(
    dev: &Device,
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
    dev: &Device,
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
        quant::fwht_rows_block32_q8_1_blocksum(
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
            quant::gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1(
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
            quant::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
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
            quant::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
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
    dev: &Device,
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
    dev: &Device,
    cfg: &ModelConfig,
    ffn: &FrontierFfnWeights,
    inp: &GpuBuffer,
    router_inp_opt: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
    prequant_x_q8: bool,
    moe_prof: Option<&mut PackedMoeProf>,
) -> Result<()> {
    gpu_forward_ffn_with_npu(
        dev,
        cfg,
        ffn,
        inp,
        router_inp_opt,
        out_buf,
        batch,
        scratch,
        prequant_x_q8,
        moe_prof,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_ffn_with_npu(
    dev: &Device,
    cfg: &ModelConfig,
    ffn: &FrontierFfnWeights,
    inp: &GpuBuffer,
    router_inp_opt: Option<&GpuBuffer>,
    out_buf: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
    prequant_x_q8: bool,
    mut moe_prof: Option<&mut PackedMoeProf>,
    npu_prefill: Option<&crate::npu::NpuSession>,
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
            let mut done = false;
            if batch > 1
                && let Some(n) = npu_prefill
            {
                let force_fused = std::env::var_os("DUBU_NPU_FUSED_FFN").is_some_and(|v| v == "1");
                let parallel_split = n.should_parallel_split_gemm(
                    crate::core::DType::F16,
                    batch,
                    gate.rows() * 2,
                    gate.cols(),
                );
                if (force_fused || !parallel_split)
                    && crate::models::npu_bridge::try_ffn_npu_fused(
                        dev, n, cfg, gate, up, down, inp, out_buf, batch, false,
                    )
                {
                    done = true;
                } else if parallel_split
                    || n.should_offload_prefill_gemm(
                        crate::core::DType::F16,
                        batch,
                        gate.rows(),
                        gate.cols(),
                    )
                {
                    let g_buf = scratch.gate.clone();
                    let u_buf = scratch.up.clone();
                    crate::models::npu_bridge::linear_pair_gpu_npu(
                        dev,
                        Some(n),
                        gate,
                        up,
                        inp,
                        &g_buf,
                        &u_buf,
                        &scratch.partial_scratch,
                        batch,
                        false,
                    );
                    apply_ffn_activation_gpu(
                        dev,
                        cfg,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        batch * inter,
                    );
                    if !crate::models::npu_bridge::try_linear_npu(
                        dev, n, down, &g_buf, out_buf, batch, false,
                    ) {
                        linear_blocksum(dev, scratch, down, &g_buf, out_buf, batch);
                    }
                    done = true;
                }
            }
            if !done
                && !try_fused_swiglu_ffn_b1(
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
                )
            {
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
            let is_sqrtsoftplus = cfg.arch == crate::models::config::ModelArch::DeepSeekV41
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

            if batch > 1
                && !dev.is_capturing()
                && let Some(b_exp) = scratch.moe_spec_expert_budget
                && scratch.q4_moe_top_idx.len >= batch * k
                && scratch.q4_moe_top_w.len >= batch * k
                && let (Ok(mut top_idx), Ok(mut top_w)) = (
                    dev.read_u32(&scratch.q4_moe_top_idx.slice_elems(0, batch * k)),
                    dev.read_f32(&scratch.q4_moe_top_w.slice_elems(0, batch * k)),
                )
            {
                let before_w = top_w.clone();
                super::apply_moe_spec_expert_budget(
                    &mut top_idx,
                    &mut top_w,
                    batch,
                    k,
                    cfg.n_experts,
                    b_exp,
                );
                if top_w != before_w {
                    dev.write_u32_inplace(&scratch.q4_moe_top_idx, &top_idx);
                    dev.write_f32_inplace(&scratch.q4_moe_top_w, &top_w);
                }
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

            // Concurrent Shared Expert (NPU) || Routed MoE (GPU) when weights are cached and
            // parallel split is approved (avoids serializing shared expert before routed MoE).
            let mut concurrent_sh_out: Option<Vec<f32>> = None;
            let concurrent_sh_attempted = if batch > 1
                && shared_gate_inp.is_none()
                && let (Some(n), Some(sg), Some(su), Some(sd)) =
                    (npu_prefill, shared_gate, shared_up, shared_down)
                && n.should_parallel_split_gemm(
                    crate::core::DType::F16,
                    batch,
                    sg.rows(),
                    sg.cols(),
                )
                && let Some(sh_weights) =
                    crate::models::npu_bridge::prepare_shared_expert_weights(dev, n, sg, su, sd)
            {
                let x_host_opt = dev.read_f32(&inp.slice_elems(0, batch * h)).ok();
                if let Some(x_host) = x_host_opt {
                    let use_geglu = cfg.frontier.ffn_activation == FfnActivation::GeGlu;
                    let mut gpu_res = Ok(false);
                    std::thread::scope(|s| {
                        let h_npu = s.spawn(|| {
                            crate::models::npu_bridge::run_shared_expert_host(
                                n,
                                &x_host,
                                sg,
                                su,
                                sd,
                                &sh_weights,
                                batch,
                                use_geglu,
                            )
                        });
                        gpu_res = gpu_forward_packed_moe_exec(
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
                            None,
                            None,
                            moe_prof.as_deref_mut(),
                            scratch,
                        );
                        let _ = dev.sync();
                        concurrent_sh_out = h_npu.join().ok().flatten();
                    });
                    gpu_res?;
                    if let Some(sh_vec) = concurrent_sh_out.as_ref() {
                        ExecutionScratch::ensure_gpu_f32(
                            dev,
                            &mut scratch.hy4_shexp_out,
                            batch * h,
                        );
                        let sh_buf = scratch.hy4_shexp_out.clone();
                        let tmp = dev.create_f32(sh_vec);
                        copy_slice(dev, &tmp, &sh_buf, 0, 0, sh_vec.len().min(batch * h));
                        add_inplace(dev, out_buf, &sh_buf, batch * h);
                        return Ok(());
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };

            if concurrent_sh_attempted {
                // GPU routed MoE already ran; finish shared expert on GPU since NPU returned None.
                if let (Some(sg), Some(su), Some(sd)) = (shared_gate, shared_up, shared_down) {
                    let sh_inter = sg.rows();
                    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_shexp_out, batch * h);
                    let sh_out = scratch.hy4_shexp_out.clone();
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
                    add_inplace(dev, out_buf, &sh_out, batch * h);
                }
                return Ok(());
            }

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
