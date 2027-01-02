use super::super::super::*;
use super::host_deltanet_gates;
use crate::models::arch::{copy_slice, split_deltanet_qkv};
use crate::models::config::{ModelConfig, Result};
use crate::models::lora::LoraRuntimeContext;
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer, deltanet, norm};
use dubu_kv::kv::SequenceKv;
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_qwen4_deltanet_attn(
    dev: &Device,
    _cfg: &ModelConfig,
    q4: &crate::models::config::Qwen4Config,
    _layer: &Qwen4LayerWeights,
    l_idx: usize,
    qkv_gate: &Option<WeightMatrix>,
    qkv_gate_ba_fused: bool,
    wqkv: &Option<WeightMatrix>,
    wqkv_gate: &Option<WeightMatrix>,
    beta_alpha: &Option<WeightMatrix>,
    ssm_beta: &Option<WeightMatrix>,
    ssm_alpha: &Option<WeightMatrix>,
    ssm_dt: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_conv1d: &GpuBuffer,
    ssm_norm: &GpuBuffer,
    ssm_out: &WeightMatrix,
    batch: usize,
    h: usize,
    eps: f32,
    draft_mode: bool,
    attn_emit_plain_q8: bool,
    attn_cur_fwht_q8: bool,
    attn_cur_f32_fwht: bool,
    seqs: &mut [&mut SequenceKv],
    scratch: &mut ExecutionScratch,
    lora: Option<LoraRuntimeContext<'_>>,
    npu: Option<&dubu_npu::npu::NpuSession>,
    profile: &mut Option<&mut Qwen4DecodeProfile>,
    scoped: &mut Option<&mut ScopedRunControl<'_>>,
    verify_ckpts: &mut Option<&mut [dubu_kv::kv::RecurrentStateSnapshot]>,
    is_batched: bool,
) -> Result<()> {
    let il = l_idx;
    let qkv_gate_ba_fused = &qkv_gate_ba_fused;
    let t_dn = profile.as_ref().map(|_| Instant::now());
    let dk = q4.ssm_d_k;
    let dv = q4.ssm_d_v;
    let nkh = q4.ssm_k_heads;
    let nvh = q4.ssm_v_heads;
    let k_dim = dk * nkh;
    let v_dim = dv * nvh;
    let conv_ch = 2 * k_dim + v_dim;
    let reuse_cur_q8 =
        (attn_emit_plain_q8 && batch == 1 && dev.supports_f16 && h.is_multiple_of(32))
            || batch > dev.profile.dense_gemv_max_batch.min(8);

    let x_stride = if let Some(m) = qkv_gate {
        if reuse_cur_q8 && batch == 1 && dev.supports_f16 && m.can_gemv_q8_0_b1() {
            m.linear_prequantized_q8_1(dev, &scratch.x_q8_qs, &scratch.x_q8_scales, &scratch.q);
        } else if attn_cur_fwht_q8
            && batch == 1
            && if draft_mode {
                m.linear_prequantized_fwht_q8_1_draft(
                    dev,
                    &scratch.mm_moe_tile_meta,
                    &scratch.q4_moe_grouped_out,
                    &scratch.q,
                ) || m.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.mm_moe_tile_meta,
                    &scratch.q4_moe_grouped_out,
                    &scratch.x_q8_sums,
                    &scratch.q,
                )
            } else {
                qwen4_linear_prequantized_fwht_q8_1_blocksum(
                    m,
                    dev,
                    &scratch.mm_moe_tile_meta,
                    &scratch.q4_moe_grouped_out,
                    &scratch.x_q8_sums,
                    &scratch.q,
                )
            }
        {
        } else if !(batch > 1
            && npu.is_some_and(|n| {
                batch >= n.config.effective_prefill_min_batch()
                    && lora.is_none()
                    && (crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                        dev,
                        Some(n),
                        m,
                        &scratch.q4_cur,
                        &scratch.q,
                        &scratch.partial_scratch,
                        batch,
                        false,
                    ) || crate::models::npu_bridge::try_linear_npu(
                        dev,
                        n,
                        m,
                        &scratch.q4_cur,
                        &scratch.q,
                        batch,
                        false,
                    ))
            }))
        {
            if attn_cur_f32_fwht && m.expects_fwht_input() && scratch.q4_hc_gate.len >= batch * h {
                m.linear_pre_fwht(
                    dev,
                    &scratch.q4_hc_gate,
                    &scratch.q,
                    &scratch.partial_scratch,
                    batch,
                );
            } else if reuse_cur_q8 && !m.expects_fwht_input() {
                m.linear_with_q8_1_reuse_x(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            } else {
                m.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    batch,
                );
            }
        }
        if *qkv_gate_ba_fused {
            conv_ch + v_dim + 2 * nvh
        } else {
            conv_ch + v_dim
        }
    } else {
        let mq = wqkv.as_ref().unwrap();
        let mg = wqkv_gate.as_ref().unwrap();
        for (mat, dst) in [(mq, &scratch.q), (mg, &scratch.q4_q_gate)] {
            if reuse_cur_q8 && batch == 1 && dev.supports_f16 && mat.can_gemv_q8_0_b1() {
                mat.linear_prequantized_q8_1(dev, &scratch.x_q8_qs, &scratch.x_q8_scales, dst);
            } else if attn_cur_fwht_q8
                && batch == 1
                && if draft_mode {
                    mat.linear_prequantized_fwht_q8_1_draft(
                        dev,
                        &scratch.mm_moe_tile_meta,
                        &scratch.q4_moe_grouped_out,
                        dst,
                    ) || mat.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.mm_moe_tile_meta,
                        &scratch.q4_moe_grouped_out,
                        &scratch.x_q8_sums,
                        dst,
                    )
                } else {
                    qwen4_linear_prequantized_fwht_q8_1_blocksum(
                        mat,
                        dev,
                        &scratch.mm_moe_tile_meta,
                        &scratch.q4_moe_grouped_out,
                        &scratch.x_q8_sums,
                        dst,
                    )
                }
            {
            } else if !(batch > 1
                && npu.is_some_and(|n| {
                    batch >= n.config.effective_prefill_min_batch()
                        && lora.is_none()
                        && (crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                            dev,
                            Some(n),
                            mat,
                            &scratch.q4_cur,
                            dst,
                            &scratch.partial_scratch,
                            batch,
                            false,
                        ) || crate::models::npu_bridge::try_linear_npu(
                            dev,
                            n,
                            mat,
                            &scratch.q4_cur,
                            dst,
                            batch,
                            false,
                        ))
                }))
            {
                if attn_cur_f32_fwht
                    && mat.expects_fwht_input()
                    && scratch.q4_hc_gate.len >= batch * h
                {
                    mat.linear_pre_fwht(
                        dev,
                        &scratch.q4_hc_gate,
                        dst,
                        &scratch.partial_scratch,
                        batch,
                    );
                } else if reuse_cur_q8 && !mat.expects_fwht_input() {
                    mat.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.q4_cur,
                        dst,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        batch,
                    );
                } else {
                    mat.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.q4_cur,
                        dst,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                }
            }
        }
        conv_ch
    };

    if *qkv_gate_ba_fused {
        // Already projected into scratch.q[.. + conv_ch + v_dim .. conv_ch + v_dim + 2*nvh]
    } else if let Some(mba) = beta_alpha {
        if reuse_cur_q8 && batch == 1 && dev.supports_f16 && mba.can_gemv_q8_0_b1() {
            mba.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.q4_ba,
            );
        } else if reuse_cur_q8 {
            mba.linear_with_q8_1_reuse_x(
                dev,
                &scratch.q4_cur,
                &scratch.q4_ba,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                batch,
            );
        } else {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let ba_hip = if batch == 1
                && let WeightMatrix::F32 {
                    buf: ba_w,
                    rows: ba_rows,
                    cols: ba_cols,
                } = mba
                && *ba_cols == h
            {
                dubu_kernels::kernels::hiprtc::try_gemv_f32_b1_w32(
                    dev,
                    ba_w,
                    &scratch.q4_cur,
                    &scratch.q4_ba,
                    None,
                    *ba_rows,
                    h,
                )
            } else {
                false
            };
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let ba_hip = false;
            if !ba_hip {
                mba.linear(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q4_ba,
                    &scratch.partial_scratch,
                    batch,
                );
            }
        }
        if lora.is_some() {
            apply_lora_2d(
                dev,
                lora,
                &format!("blk.{il}.ssm_beta_alpha.weight"),
                &scratch.q4_cur,
                &scratch.q4_ba,
                &scratch.lora_h,
                batch,
                2 * nvh,
            );
        }
    } else {
        let mb = ssm_beta.as_ref().unwrap();
        let ma = ssm_alpha.as_ref().unwrap();
        mb.linear(
            dev,
            &scratch.q4_cur,
            &scratch.k,
            &scratch.partial_scratch,
            batch,
        );
        ma.linear(
            dev,
            &scratch.q4_cur,
            &scratch.v,
            &scratch.partial_scratch,
            batch,
        );
        deltanet::deltanet_gates(
            dev,
            &scratch.v,
            &scratch.k,
            ssm_dt,
            ssm_a,
            &scratch.q4_dn_beta,
            &scratch.q4_dn_g,
            batch,
            nvh,
        );
    }

    if lora.is_some() {
        if qkv_gate.is_some() {
            apply_lora_2d(
                dev,
                lora,
                &format!("blk.{il}.attn_qkv_gate.weight"),
                &scratch.q4_cur,
                &scratch.q,
                &scratch.lora_h,
                batch,
                x_stride,
            );
        } else {
            apply_lora_2d(
                dev,
                lora,
                &format!("blk.{il}.attn_qkv.weight"),
                &scratch.q4_cur,
                &scratch.q,
                &scratch.lora_h,
                batch,
                conv_ch,
            );
            apply_lora_2d(
                dev,
                lora,
                &format!("blk.{il}.attn_gate.weight"),
                &scratch.q4_cur,
                &scratch.q4_q_gate,
                &scratch.lora_h,
                batch,
                v_dim,
            );
        }
    }

    let hist = q4.ssm_d_conv - 1;
    let pdim = dev.profile.plane_dim as usize;
    let use_split_l2norm = dk <= 4 * pdim && dv <= 4 * pdim && dk <= 128 && dv <= 128;
    if is_batched {
        for s in seqs.iter_mut() {
            s.conv_states
                .entry(il)
                .or_insert_with(|| gpu_zero_f32(dev, hist * conv_ch));
        }
        let cstates: Vec<&GpuBuffer> = seqs.iter().filter_map(|s| s.conv_states.get(&il)).collect();
        if cstates.len() == batch {
            if use_split_l2norm {
                deltanet::deltanet_conv1d_split_l2norm_slots(
                    dev,
                    &scratch.q,
                    &cstates,
                    ssm_conv1d,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    x_stride,
                    nkh,
                    nvh,
                    dk,
                    dv,
                    q4.ssm_d_conv,
                    eps,
                );
            } else {
                deltanet::ssm_conv1d_slots(
                    dev,
                    &scratch.q,
                    &cstates,
                    ssm_conv1d,
                    &scratch.attn_out,
                    x_stride,
                    conv_ch,
                    q4.ssm_d_conv,
                    1,
                    true,
                );
            }
        }
        if !use_split_l2norm {
            split_deltanet_qkv(
                dev,
                &scratch.attn_out,
                &scratch.q4_dn_q,
                &scratch.q4_dn_k,
                &scratch.q4_dn_v,
                batch,
                k_dim,
                v_dim,
            );
            norm::l2_norm_rows(
                dev,
                &scratch.q4_dn_q,
                &scratch.q4_dn_q,
                batch * nkh,
                dk,
                eps,
            );
            norm::l2_norm_rows(
                dev,
                &scratch.q4_dn_k,
                &scratch.q4_dn_k,
                batch * nkh,
                dk,
                eps,
            );
        }
    } else if let Some(ckpts) = verify_ckpts.as_deref_mut()
        && batch > 1
    {
        let cstate = seqs[0]
            .conv_states
            .entry(il)
            .or_insert_with(|| gpu_zero_f32(dev, hist * conv_ch));
        for step in 0..batch {
            if use_split_l2norm {
                deltanet::deltanet_conv1d_split_l2norm_slot(
                    dev,
                    &scratch.q,
                    cstate,
                    ssm_conv1d,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    step,
                    x_stride,
                    nkh,
                    nvh,
                    dk,
                    dv,
                    q4.ssm_d_conv,
                    eps,
                );
            } else {
                deltanet::ssm_conv1d_slot(
                    dev,
                    &scratch.q,
                    cstate,
                    ssm_conv1d,
                    &scratch.attn_out,
                    step,
                    x_stride,
                    conv_ch,
                    q4.ssm_d_conv,
                    1,
                    true,
                );
            }
            if step < ckpts.len() {
                ckpts[step].copy_conv_entry(dev, il, cstate);
            }
        }
        if !use_split_l2norm {
            split_deltanet_qkv(
                dev,
                &scratch.attn_out,
                &scratch.q4_dn_q,
                &scratch.q4_dn_k,
                &scratch.q4_dn_v,
                batch,
                k_dim,
                v_dim,
            );
            norm::l2_norm_rows(
                dev,
                &scratch.q4_dn_q,
                &scratch.q4_dn_q,
                batch * nkh,
                dk,
                eps,
            );
            norm::l2_norm_rows(
                dev,
                &scratch.q4_dn_k,
                &scratch.q4_dn_k,
                batch * nkh,
                dk,
                eps,
            );
        }
    } else {
        let cstate = seqs[0]
            .conv_states
            .entry(il)
            .or_insert_with(|| gpu_zero_f32(dev, hist * conv_ch));
        if use_split_l2norm {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let conv_hip = batch == 1
                && dubu_kernels::kernels::hiprtc::try_deltanet_conv1d_split_l2norm_b1_w32(
                    dev,
                    &scratch.q,
                    cstate,
                    ssm_conv1d,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    conv_ch,
                    nkh,
                    nvh,
                    dk,
                    dv,
                    q4.ssm_d_conv,
                    eps,
                );
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let conv_hip = false;
            if !conv_hip {
                deltanet::deltanet_conv1d_split_l2norm(
                    dev,
                    &scratch.q,
                    cstate,
                    ssm_conv1d,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    batch,
                    x_stride,
                    nkh,
                    nvh,
                    dk,
                    dv,
                    q4.ssm_d_conv,
                    eps,
                );
            }
        } else {
            deltanet::ssm_conv1d_strided(
                dev,
                &scratch.q,
                cstate,
                ssm_conv1d,
                &scratch.attn_out,
                batch,
                x_stride,
                conv_ch,
                q4.ssm_d_conv,
                1,
                true,
            );
            split_deltanet_qkv(
                dev,
                &scratch.attn_out,
                &scratch.q4_dn_q,
                &scratch.q4_dn_k,
                &scratch.q4_dn_v,
                batch,
                k_dim,
                v_dim,
            );
            norm::l2_norm_rows(
                dev,
                &scratch.q4_dn_q,
                &scratch.q4_dn_q,
                batch * nkh,
                dk,
                eps,
            );
            norm::l2_norm_rows(
                dev,
                &scratch.q4_dn_k,
                &scratch.q4_dn_k,
                batch * nkh,
                dk,
                eps,
            );
        }
    }

    let q_scale = 1.0 / (dk as f32).sqrt();
    let (has_ba, ba_buf, ba_off, ba_str) = if *qkv_gate_ba_fused {
        (true, &scratch.q, conv_ch + v_dim, x_stride)
    } else if beta_alpha.is_some() {
        (true, &scratch.q4_ba, 0, 2 * nvh)
    } else {
        (false, &scratch.q4_ba, 0, 2 * nvh)
    };
    let (z_buf, z_off, z_str) = if qkv_gate.is_some() {
        (&scratch.q, conv_ch, x_stride)
    } else {
        (&scratch.q4_q_gate, 0, v_dim)
    };
    let capture_io = scoped.as_ref().is_some_and(|s| s.opts.capture_module_io);
    let ssm_out_name = (lora.is_some() || capture_io).then(|| format!("blk.{il}.ssm_out.weight"));
    let has_ssm_out_lora = ssm_out_name
        .as_deref()
        .is_some_and(|n| has_lora_target(lora, n));
    let hook_ssm_out = has_ssm_out_lora || capture_io;
    let mut did_fused_dn_norm_q8_1 = false;
    let mut did_fused_dn_norm_fwht_q8_1 = false;
    if is_batched {
        let use_fused_step_128 = has_ba
            && dk == 128
            && dv.is_multiple_of(8)
            && (dev.profile.plane_dim == 64
                || (dev.plane_size_min >= 16
                    && scratch.q4_dn_q.len.is_multiple_of(4)
                    && scratch.q4_dn_k.len.is_multiple_of(4)));
        if !use_fused_step_128 && has_ba {
            let (b_h, g_h) =
                host_deltanet_gates(dev, ba_buf, ssm_dt, ssm_a, batch, nvh, ba_off, ba_str)?;
            let gb = dev.create_f32(&b_h);
            let gg = dev.create_f32(&g_h);
            copy_slice(dev, &gb, &scratch.q4_dn_beta, 0, 0, b_h.len());
            copy_slice(dev, &gg, &scratch.q4_dn_g, 0, 0, g_h.len());
        }
        for s in seqs.iter_mut() {
            s.ssm_states
                .entry(il)
                .or_insert_with(|| gpu_zero_f32(dev, nvh * dk * dv));
        }
        let sstates: Vec<&GpuBuffer> = seqs.iter().filter_map(|s| s.ssm_states.get(&il)).collect();
        if sstates.len() == batch {
            if use_fused_step_128 && sstates.iter().all(|s| s.len.is_multiple_of(4)) {
                deltanet::gated_delta_rule_step_fused_gates_slots(
                    dev,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    ba_buf,
                    ssm_dt,
                    ssm_a,
                    &sstates,
                    &scratch.q4_dn_out,
                    nkh,
                    nvh,
                    dk,
                    dv,
                    q_scale,
                    ba_off,
                    ba_str,
                );
            } else {
                for (b, sstate) in sstates.iter().enumerate() {
                    deltanet::gated_delta_rule_step_slot(
                        dev,
                        &scratch.q4_dn_q,
                        &scratch.q4_dn_k,
                        &scratch.q4_dn_v,
                        &scratch.q4_dn_beta,
                        &scratch.q4_dn_g,
                        sstate,
                        &scratch.q4_dn_out,
                        b,
                        nkh,
                        nvh,
                        dk,
                        dv,
                        q_scale,
                    );
                }
            }
        }
    } else {
        let sstate = seqs[0]
            .ssm_states
            .entry(il)
            .or_insert_with(|| gpu_zero_f32(dev, nvh * dk * dv));
        let ssm_out_is_fwht_dp4a =
            ssm_out.supports_fwht_q8_1_dp4a(dev) && scratch.x_q8_sums_alt.len >= (nvh * dv) / 32;
        if !has_ssm_out_lora
            && has_ba
            && dk == 128
            && batch == 1
            && dv.is_multiple_of(32)
            && dv <= 256
            && dev.plane_size_min >= 16
            && dev.supports_f16
            && ssm_out.can_gemv_q8_0_b1()
            && scratch.q4_dn_q.len.is_multiple_of(4)
            && scratch.q4_dn_k.len.is_multiple_of(4)
            && sstate.len.is_multiple_of(4)
        {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let dn_hip = dubu_kernels::kernels::hiprtc::try_deltanet_step_128_norm_q8_1_b1_w32(
                dev,
                &scratch.q4_dn_q,
                &scratch.q4_dn_k,
                &scratch.q4_dn_v,
                ba_buf,
                ssm_dt,
                ssm_a,
                sstate,
                ssm_norm,
                z_buf,
                None,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                None,
                nkh,
                nvh,
                dv,
                q_scale,
                ba_off,
                z_off,
                eps,
                false,
                true,
            );
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let dn_hip = false;
            if !dn_hip {
                deltanet::gated_delta_rule_step_fused_gates_gated_rms_q8_1_strided_b1(
                    dev,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    ba_buf,
                    ssm_dt,
                    ssm_a,
                    sstate,
                    ssm_norm,
                    z_buf,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    nkh,
                    nvh,
                    dk,
                    dv,
                    q_scale,
                    ba_off,
                    z_off,
                    eps,
                );
            }
            did_fused_dn_norm_q8_1 = true;
        } else if !has_ssm_out_lora
            && has_ba
            && dk == 128
            && batch == 1
            && dv.is_multiple_of(32)
            && dv <= 256
            && ssm_out_is_fwht_dp4a
            && scratch.q4_dn_q.len.is_multiple_of(4)
            && scratch.q4_dn_k.len.is_multiple_of(4)
            && sstate.len.is_multiple_of(4)
        {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let dn_hip = dubu_kernels::kernels::hiprtc::try_deltanet_step_128_norm_q8_1_b1_w32(
                dev,
                &scratch.q4_dn_q,
                &scratch.q4_dn_k,
                &scratch.q4_dn_v,
                ba_buf,
                ssm_dt,
                ssm_a,
                sstate,
                ssm_norm,
                z_buf,
                None,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                Some(&scratch.x_q8_sums_alt),
                nkh,
                nvh,
                dv,
                q_scale,
                ba_off,
                z_off,
                eps,
                true,
                true,
            );
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let dn_hip = false;
            if !dn_hip {
                deltanet::gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_blocksum_strided_b1(
                    dev,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    ba_buf,
                    ssm_dt,
                    ssm_a,
                    sstate,
                    ssm_norm,
                    z_buf,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    nkh,
                    nvh,
                    dk,
                    dv,
                    q_scale,
                    ba_off,
                    z_off,
                    eps,
                );
            }
            did_fused_dn_norm_fwht_q8_1 = true;
        } else if has_ba
            && dk == 128
            && batch == 1
            && dv.is_multiple_of(8)
            && (dev.profile.plane_dim == 64
                || (dev.plane_size_min >= 16
                    && scratch.q4_dn_q.len.is_multiple_of(4)
                    && scratch.q4_dn_k.len.is_multiple_of(4)
                    && sstate.len.is_multiple_of(4)))
        {
            deltanet::gated_delta_rule_step_fused_gates_strided(
                dev,
                &scratch.q4_dn_q,
                &scratch.q4_dn_k,
                &scratch.q4_dn_v,
                ba_buf,
                ssm_dt,
                ssm_a,
                sstate,
                &scratch.q4_dn_out,
                batch,
                nkh,
                nvh,
                dk,
                dv,
                q_scale,
                ba_off,
                ba_str,
            );
        } else if let Some(ckpts) = verify_ckpts.as_deref_mut()
            && batch > 1
        {
            let use_fused_step_128 = has_ba
                && dk == 128
                && dv.is_multiple_of(8)
                && (dev.profile.plane_dim == 64
                    || (dev.plane_size_min >= 16
                        && scratch.q4_dn_q.len.is_multiple_of(4)
                        && scratch.q4_dn_k.len.is_multiple_of(4)
                        && sstate.len.is_multiple_of(4)));
            if !use_fused_step_128 && has_ba {
                let (b_h, g_h) =
                    host_deltanet_gates(dev, ba_buf, ssm_dt, ssm_a, batch, nvh, ba_off, ba_str)?;
                let gb = dev.create_f32(&b_h);
                let gg = dev.create_f32(&g_h);
                copy_slice(dev, &gb, &scratch.q4_dn_beta, 0, 0, b_h.len());
                copy_slice(dev, &gg, &scratch.q4_dn_g, 0, 0, g_h.len());
            }
            for step in 0..batch {
                if use_fused_step_128 {
                    deltanet::gated_delta_rule_step_fused_gates_slot(
                        dev,
                        &scratch.q4_dn_q,
                        &scratch.q4_dn_k,
                        &scratch.q4_dn_v,
                        ba_buf,
                        ssm_dt,
                        ssm_a,
                        sstate,
                        &scratch.q4_dn_out,
                        step,
                        nkh,
                        nvh,
                        dk,
                        dv,
                        q_scale,
                        ba_off,
                        ba_str,
                    );
                } else {
                    deltanet::gated_delta_rule_step_slot(
                        dev,
                        &scratch.q4_dn_q,
                        &scratch.q4_dn_k,
                        &scratch.q4_dn_v,
                        &scratch.q4_dn_beta,
                        &scratch.q4_dn_g,
                        sstate,
                        &scratch.q4_dn_out,
                        step,
                        nkh,
                        nvh,
                        dk,
                        dv,
                        q_scale,
                    );
                }
                if step < ckpts.len() {
                    ckpts[step].copy_ssm_entry(dev, il, sstate);
                }
            }
        } else if has_ba
            && dk == 128
            && batch >= 32
            && dv.is_multiple_of(32)
            && dev.has_fixed_plane_dim(32)
            && dev.supports_cmma_f16_f32
            && scratch.q4_dn_q.len.is_multiple_of(4)
            && scratch.q4_dn_k.len.is_multiple_of(4)
            && sstate.len.is_multiple_of(4)
            && (dev.profile.backend_name != "rocm-hip"
                || std::env::var_os("DUBU_DN_PREFILL_WY").is_some_and(|v| v == "1"))
        {
            ExecutionScratch::ensure_gpu_f32(
                dev,
                &mut scratch.q4_wy_w,
                (batch * nvh * 128).next_multiple_of(4),
            );
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_wy_u, batch * nvh * dv);
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_wy_gcum, batch * nvh);
            ExecutionScratch::ensure_gpu_f32(
                dev,
                &mut scratch.q4_wy_m,
                batch.div_ceil(32) * nvh * 1024,
            );
            deltanet::gated_delta_rule_prefill_chunked_wy_fused_gates_strided(
                dev,
                &scratch.q4_dn_q,
                &scratch.q4_dn_k,
                &scratch.q4_dn_v,
                ba_buf,
                ssm_dt,
                ssm_a,
                &scratch.q4_wy_w,
                &scratch.q4_wy_u,
                &scratch.q4_wy_gcum,
                &scratch.q4_wy_m,
                sstate,
                &scratch.q4_dn_out,
                batch,
                nkh,
                nvh,
                dk,
                dv,
                q_scale,
                ba_off,
                ba_str,
            );
        } else if has_ba
            && dk == 128
            && ((batch > 1 && dv.is_multiple_of(16) && dev.profile.plane_dim == 64)
                || (dv.is_multiple_of(32) && dev.profile.plane_dim >= 8 && batch > 1))
        {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            let did_hiprtc_dn = if batch >= 32
                && dv.is_multiple_of(32)
                && dev.has_fixed_plane_dim(32)
                && dev.supports_cmma_f16_f32
                && std::env::var_os("DUBU_HIPRTC_DN_WY").is_some_and(|v| v == "1")
            {
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.q4_wy_w,
                    (batch * nvh * 128).next_multiple_of(4),
                );
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_wy_u, batch * nvh * dv);
                ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_wy_gcum, batch * nvh);
                ExecutionScratch::ensure_gpu_f32(
                    dev,
                    &mut scratch.q4_wy_m,
                    batch.div_ceil(32) * nvh * 1024,
                );
                dubu_kernels::kernels::hiprtc::try_deltanet_wy_prefill_c32_w32(
                    dev,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    ba_buf,
                    ssm_dt,
                    ssm_a,
                    &scratch.q4_wy_w,
                    &scratch.q4_wy_u,
                    &scratch.q4_wy_gcum,
                    &scratch.q4_wy_m,
                    sstate,
                    &scratch.q4_dn_out,
                    batch,
                    nkh,
                    nvh,
                    dk,
                    dv,
                    q_scale,
                    ba_off,
                    ba_str,
                )
            } else {
                false
            };
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let did_hiprtc_dn = false;
            if !did_hiprtc_dn {
                deltanet::gated_delta_rule_prefill_4col_strided(
                    dev,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    ba_buf,
                    ssm_dt,
                    ssm_a,
                    &scratch.q4_dn_beta,
                    &scratch.q4_dn_g,
                    sstate,
                    &scratch.q4_dn_out,
                    batch,
                    nkh,
                    nvh,
                    dk,
                    dv,
                    q_scale,
                    ba_off,
                    ba_str,
                );
            }
        } else if has_ba && dk == 128 && dv.is_multiple_of(8) && dev.profile.plane_dim == 64 {
            deltanet::gated_delta_rule_step_fused_gates_strided(
                dev,
                &scratch.q4_dn_q,
                &scratch.q4_dn_k,
                &scratch.q4_dn_v,
                ba_buf,
                ssm_dt,
                ssm_a,
                sstate,
                &scratch.q4_dn_out,
                batch,
                nkh,
                nvh,
                dk,
                dv,
                q_scale,
                ba_off,
                ba_str,
            );
        } else {
            if has_ba {
                let (b_h, g_h) =
                    host_deltanet_gates(dev, ba_buf, ssm_dt, ssm_a, batch, nvh, ba_off, ba_str)?;
                let gb = dev.create_f32(&b_h);
                let gg = dev.create_f32(&g_h);
                deltanet::gated_delta_rule_step(
                    dev,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    &gb,
                    &gg,
                    sstate,
                    &scratch.q4_dn_out,
                    batch,
                    nkh,
                    nvh,
                    dk,
                    dv,
                    q_scale,
                );
            } else {
                deltanet::gated_delta_rule_step(
                    dev,
                    &scratch.q4_dn_q,
                    &scratch.q4_dn_k,
                    &scratch.q4_dn_v,
                    &scratch.q4_dn_beta,
                    &scratch.q4_dn_g,
                    sstate,
                    &scratch.q4_dn_out,
                    batch,
                    nkh,
                    nvh,
                    dk,
                    dv,
                    q_scale,
                );
            }
        }
    }

    let dn_attn_f32_opt = if hook_ssm_out {
        Some(&scratch.attn_out)
    } else {
        None
    };
    if did_fused_dn_norm_fwht_q8_1 {
        if !(draft_mode
            && ssm_out.linear_prequantized_fwht_q8_1_draft(
                dev,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.q4_block_out,
            ))
        {
            qwen4_linear_prequantized_fwht_q8_1_blocksum(
                ssm_out,
                dev,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                &scratch.q4_block_out,
            );
        }
    } else if did_fused_dn_norm_q8_1 {
        ssm_out.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.q4_block_out,
        );
    } else if batch == 1 && dev.supports_f16 && ssm_out.can_gemv_q8_0_b1() && dv.is_multiple_of(32)
    {
        norm::gated_rms_norm_sigmoid_q8_1(
            dev,
            &scratch.q4_dn_out,
            ssm_norm,
            z_buf,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            dn_attn_f32_opt,
            1,
            nvh,
            dv,
            z_off,
            z_str,
            eps,
        );
        ssm_out.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.q4_block_out,
        );
    } else if batch > dev.profile.dense_gemv_max_batch.min(8)
        && dev.auto_prefers_cmma_i8()
        && dv.is_multiple_of(32)
        && matches!(ssm_out, WeightMatrix::Q8_0SoA { .. })
    {
        norm::gated_rms_norm_sigmoid_q8_1(
            dev,
            &scratch.q4_dn_out,
            ssm_norm,
            z_buf,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            dn_attn_f32_opt,
            batch,
            nvh,
            dv,
            z_off,
            z_str,
            eps,
        );
        ssm_out.linear_with_q8_1_reuse_x(
            dev,
            &scratch.attn_out,
            &scratch.q4_block_out,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.x_q8_sums_alt,
            batch,
        );
    } else {
        norm::gated_rms_norm_sigmoid(
            dev,
            &scratch.q4_dn_out,
            ssm_norm,
            z_buf,
            &scratch.attn_out,
            batch,
            nvh,
            dv,
            z_off,
            z_str,
            eps,
        );
        if !(!has_ssm_out_lora
            && npu.is_some_and(|n| {
                batch > 1
                    && batch >= n.config.effective_prefill_min_batch()
                    && (crate::models::npu_bridge::try_linear_m_split_gpu_npu(
                        dev,
                        Some(n),
                        ssm_out,
                        &scratch.attn_out,
                        &scratch.q4_block_out,
                        &scratch.partial_scratch,
                        batch,
                        false,
                    ) || crate::models::npu_bridge::try_linear_npu(
                        dev,
                        n,
                        ssm_out,
                        &scratch.attn_out,
                        &scratch.q4_block_out,
                        batch,
                        false,
                    ))
            }))
        {
            ssm_out.linear_with_q8_1_blocksum(
                dev,
                &scratch.attn_out,
                &scratch.q4_block_out,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                batch,
            );
        }
    }
    if has_ssm_out_lora {
        apply_lora_2d(
            dev,
            lora,
            ssm_out_name.as_deref().unwrap(),
            &scratch.attn_out,
            &scratch.q4_block_out,
            &scratch.lora_h,
            batch,
            h,
        );
    }
    if let Some(sc) = scoped.as_deref_mut()
        && sc.opts.capture_module_io
    {
        let _ = sc.record_last_row_io(
            dev,
            ssm_out_name.unwrap(),
            &scratch.attn_out,
            ssm_out.cols(),
            &scratch.q4_block_out,
            h,
            batch,
        );
    }
    if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_dn) {
        let _ = dev.sync();
        prof.deltanet_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }
    Ok(())
}
