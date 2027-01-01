use super::*;

use std::time::Instant;

use dubu_kernels::kernels::{Device, GpuBuffer, activation, attention, gemm, norm, quant, rope};
use dubu_kv::kv::{PagedKvCache, SequenceKv};

use crate::models::arch::{
    copy_slice, dist_tp_allreduce_gpu_inplace, linear_blocksum, linear_normed_group,
};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::lora::{LoraRuntimeContext, apply_lora_2d, has_lora_target};
use crate::models::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::models::scratch::ExecutionScratch;

fn tp_allreduce_x(
    dev: &Device,
    tp_dist: Option<&DistContext>,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    if let Some(d) = tp_dist
        && len > 0
    {
        let x_buf = scratch.x.clone();
        dist_tp_allreduce_gpu_inplace(dev, &*d.comm, &x_buf, scratch, len)?;
    }
    Ok(())
}

/// Pure-FP16 HIPRTC Wave32 `64x128_bk64` WMMA dispatch for Muse-Glimmer prefill (`batch >= 32`).
/// Bypasses slower CubeCL `K=32` WMMA while preserving exact FP16 precision (no Q8_1 drift basin).
#[inline]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
fn try_muse_hiprtc_fp16_linear_pre_fwht(
    dev: &Device,
    mat: &WeightMatrix,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        if batch < 32 {
            return false;
        }
        match mat {
            WeightMatrix::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                rows,
                cols,
                ..
            } => {
                (batch >= 64
                    && dubu_kernels::kernels::hiprtc::try_gemm_uprog24_128x128(
                        dev, plane_hi, plane_lo, scales, x_rot, out, batch, *rows, *cols,
                    ))
                    || dubu_kernels::kernels::hiprtc::try_gemm_uprog24_64x128(
                        dev, plane_hi, plane_lo, scales, x_rot, out, batch, *rows, *cols,
                    )
            }
            WeightMatrix::UProg45 {
                plane_b4,
                plane_b1,
                scales,
                rows,
                cols,
                ..
            } => {
                (batch >= 64
                    && dubu_kernels::kernels::hiprtc::try_gemm_rq_128x128(
                        dev, plane_b4, plane_b1, scales, scales, x_rot, out, batch, *rows, *cols, 3,
                    ))
                    || dubu_kernels::kernels::hiprtc::try_gemm_rq_64x128(
                        dev, plane_b4, plane_b1, scales, scales, x_rot, out, batch, *rows, *cols, 3,
                    )
            }
            WeightMatrix::UProg46 {
                plane_b4,
                plane_b2,
                scales,
                rows,
                cols,
                ..
            } => {
                (batch >= 64
                    && dubu_kernels::kernels::hiprtc::try_gemm_rq_128x128(
                        dev, plane_b4, plane_b2, scales, scales, x_rot, out, batch, *rows, *cols, 4,
                    ))
                    || dubu_kernels::kernels::hiprtc::try_gemm_rq_64x128(
                        dev, plane_b4, plane_b2, scales, scales, x_rot, out, batch, *rows, *cols, 4,
                    )
            }
            WeightMatrix::U3Sliced {
                plane_b2,
                plane_b1,
                scales,
                rows,
                cols,
                ..
            } => {
                (batch >= 64
                    && dubu_kernels::kernels::hiprtc::try_gemm_rq_128x128(
                        dev, plane_b2, plane_b1, scales, scales, x_rot, out, batch, *rows, *cols, 1,
                    ))
                    || dubu_kernels::kernels::hiprtc::try_gemm_rq_64x128(
                        dev, plane_b2, plane_b1, scales, scales, x_rot, out, batch, *rows, *cols, 1,
                    )
            }
            WeightMatrix::U8H {
                qs,
                scales,
                rows,
                cols,
                ..
            } => {
                (batch >= 64
                    && dubu_kernels::kernels::hiprtc::try_gemm_rq_128x128(
                        dev, qs, qs, scales, scales, x_rot, out, batch, *rows, *cols, 5,
                    ))
                    || dubu_kernels::kernels::hiprtc::try_gemm_rq_64x128(
                        dev, qs, qs, scales, scales, x_rot, out, batch, *rows, *cols, 5,
                    )
            }
            _ => false,
        }
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

/// Fused B=1 HIPRTC `gate + up + SwiGLU + FWHT-32 + Q8_1_BlockSum` GEMV directly into `out_q8_*`.
#[inline]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
#[allow(clippy::too_many_arguments)]
fn try_muse_hiprtc_b1_gate_up_swiglu_fwht_q8_1(
    dev: &Device,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    out_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        if !dev.recipe_fused_gate_up_b1() {
            return false;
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
            ) => dubu_kernels::kernels::hiprtc::try_gemv_uprog24_gate_up_swiglu_fwht_q8_1_b1_w32(
                dev, g_hi, g_lo, g_sc, u_hi, u_lo, u_sc, x_qs, x_scales, x_sums, out_qs,
                out_scales, out_sums, rows, cols,
            ),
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
            ) => dubu_kernels::kernels::hiprtc::try_gemv_uprog45_gate_up_swiglu_fwht_q8_1_b1_w32(
                dev, g_b4, g_b1, g_sc, u_b4, u_b1, u_sc, x_qs, x_scales, x_sums, out_qs,
                out_scales, out_sums, rows, cols,
            ),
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
            ) => dubu_kernels::kernels::hiprtc::try_gemv_uprog46_gate_up_swiglu_fwht_q8_1_b1_w32(
                dev, g_b4, g_b2, g_sc, u_b4, u_b2, u_sc, x_qs, x_scales, x_sums, out_qs,
                out_scales, out_sums, rows, cols,
            ),
            _ => false,
        }
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

/// Fused B=1 HIPRTC Row-Pair `gate + up + SwiGLU` SDOT4 GEMV for Muse-Glimmer FWHT FFN.
#[inline]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
fn try_muse_hiprtc_b1_gate_up_swiglu(
    dev: &Device,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        if !dev.recipe_fused_gate_up_b1()
            || matches!(
                dev.recipe_hiprtc_gemv_policy(),
                dubu_core::core::HiprtcGemvPolicy::Off
            )
            || std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_some()
        {
            return false;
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
            ) => dubu_kernels::kernels::hiprtc::try_gemv_uprog24_gate_up_swiglu_sdot4(
                dev, g_hi, g_lo, g_sc, u_hi, u_lo, u_sc, x_qs, x_scales, x_sums, out, rows, cols,
            ),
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
            ) => dubu_kernels::kernels::hiprtc::try_gemv_uprog45_gate_up_swiglu_sdot4(
                dev, g_b4, g_b1, g_sc, u_b4, u_b1, u_sc, x_qs, x_scales, x_sums, out, rows, cols,
            ),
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
            ) => dubu_kernels::kernels::hiprtc::try_gemv_uprog46_gate_up_swiglu_sdot4(
                dev, g_b4, g_b2, g_sc, u_b4, u_b2, u_sc, x_qs, x_scales, x_sums, out, rows, cols,
            ),
            _ => false,
        }
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_muse_glimmer_core(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    mut scoped: Option<&mut ScopedRunControl>,
    lora: Option<LoraRuntimeContext<'_>>,
    compute_logits: bool,
    verify_k: usize,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    // Muse-Glimmer's DQ4/DQ5/DQ6 prefill hits a Q8_1 drift basin (<|eom|>/lone-byte
    // token at step 0) and is faster on FP16 WMMA at both pp66 and pp512.
    #[cfg(all(feature = "hip", target_os = "linux"))]
    let _fp16_rq_guard = (dev.recipe_rq_wmma_policy() == dubu_core::core::RqWmmaPolicy::Fp16Only)
        .then(dubu_kernels::kernels::hiprtc::enter_fp16_rq_wmma);
    let batch = tokens.len();
    let npu_prefill = npu.filter(|n| {
        batch > 1
            && batch >= n.config.effective_prefill_min_batch()
            && lora.is_none()
            && n.supports_f16_gemm()
    });
    if kv.config.dtype.uses_fwht() {
        return Err(ModelError::Unsupported(format!(
            "MuseGlimmer does not yet support rotated KV dtype {:?}; use f16 or q8",
            kv.config.dtype
        )));
    }
    let muse_graph_enabled =
        dubu_kernels::kernels::env::env_bool("DUBU_MUSE_GPU_GRAPH", dev.recipe_gpu_graph());
    let batch_sync_stride = dev.effective_periodic_batch_sync_stride();
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let post_eps = if cfg.frontier.post_norm_eps > 0.0 {
        cfg.frontier.post_norm_eps
    } else {
        1e-8
    };
    let tp_dist = dist.filter(|d| d.is_tp());
    let pp_non_first = dist.is_some_and(|d| d.is_pp() && d.rank() > 0);
    let pp_non_last = dist.is_some_and(|d| d.is_pp() && d.rank() + 1 < d.world_size());
    let tp_ws = tp_dist.map_or(1, DistContext::world_size);
    let nh = cfg.n_heads / tp_ws;
    let hd = cfg.head_dim;
    let q_dim_local = nh * hd;
    let inter_local = cfg.intermediate_size / tp_ws;
    let block_size = kv.config.block_size;
    let kv_q8 = kv.config.dtype == dubu_kv::kv::KvDType::Q8;
    let row_stride_u32 = kv.config.row_stride_u32();
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    if !pp_non_first && scoped.as_ref().is_none_or(|s| s.opts.run_embed) {
        token_embd.embed_gather_tokens(dev, tokens, &scratch.residual);
        if cfg.frontier.embd_rms_norm {
            norm::rms_norm_no_weight(dev, &scratch.residual, &scratch.residual, batch, h, eps);
        }
        if let Some(sc) = scoped.as_deref_mut() {
            sc.profile.active_bytes +=
                (token_embd.gpu_bytes() / (cfg.vocab_size.max(1) as u64)) * (batch as u64);
            sc.record_embed_hidden(dev, &scratch.residual, batch, h)?;
        }
    } else if pp_non_first && let Some(d) = dist {
        const PP_TAG_MUSE: u64 = 0x4D47_0001;
        let res_buf = scratch.residual.clone();
        crate::models::arch::dist_pp_recv_residual(
            dev,
            &*d.comm,
            d.rank() - 1,
            PP_TAG_MUSE,
            &res_buf,
            scratch,
            batch * h,
        )?;
    }

    for (local_l_idx, layer) in weights.layers.iter().enumerate() {
        let l_idx = weights.layer_offset + local_l_idx;
        if let Some(sc) = scoped.as_ref()
            && !sc.should_run_layer(l_idx)
        {
            continue;
        }
        let layer_t0 = Instant::now();
        let launches_before = dev.launch_count();
        let sync_prof = scoped.as_ref().is_some_and(|s| s.opts.sync_profile);
        let mark = |t0: Instant| -> f64 {
            if sync_prof {
                let _ = dev.sync();
                t0.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            }
        };
        let t_qkv = Instant::now();

        // 1-2. Pre-attention RMSNorm + Q / K / V (and early wgate when scratch.gate fits).
        let q_buf = scratch.q.clone();
        let k_buf = scratch.k.clone();
        let v_buf = scratch.v.clone();
        let gate_buf = scratch.gate.clone();
        let early_wgate = gate_buf.len >= batch * q_dim_local;
        let attn_fwht_b1_graph_ok = batch == 1
            && early_wgate
            && muse_graph_enabled
            && dev.supports_graph_capture()
            && !seq.gpu_graph_disabled
            && scoped.is_none()
            && tp_dist.is_none()
            && lora.is_none()
            && h.is_multiple_of(32)
            && layer.wq.supports_fwht_q8_1_dp4a(dev)
            && layer.wk.supports_fwht_q8_1_dp4a(dev)
            && layer.wv.supports_fwht_q8_1_dp4a(dev)
            && layer.wgate.supports_fwht_q8_1_dp4a(dev);
        let fuse_attn_norm_fwht = !attn_fwht_b1_graph_ok
            && (batch > 1 || !dev.supports_native_dp4a)
            && early_wgate
            && h.is_multiple_of(32)
            && dev.profile.plane_dim >= 32
            && layer.wq.expects_fwht_input()
            && layer.wk.expects_fwht_input()
            && layer.wv.expects_fwht_input()
            && layer.wgate.expects_fwht_input();
        if attn_fwht_b1_graph_ok {
            scratch.ensure_x_q8_1(dev, 1, h.max(inter_local).max(q_dim_local));
            let gkey = 0x5152_0000usize | l_idx;
            let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                dev,
                seq,
                scratch,
                "muse-attn-pre",
                gkey,
                |sc| {
                    norm::rms_norm_fwht_q8_1_blocksum(
                        dev,
                        &sc.residual,
                        &layer.attn_norm,
                        &sc.normed,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        1,
                        h,
                        eps,
                    );
                    layer.wq.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        &sc.q,
                    );
                    layer.wk.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        &sc.k,
                    );
                    layer.wv.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        &sc.v,
                    );
                    layer.wgate.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        &sc.gate,
                    );
                    Ok(())
                },
            )?;
        } else if fuse_attn_norm_fwht {
            if let Some(n) = npu_prefill
                && (crate::models::npu_bridge::will_dispatch_pair_npu(
                    npu_prefill,
                    &layer.wgate,
                    batch,
                ) || crate::models::npu_bridge::will_dispatch_pair_npu(
                    npu_prefill,
                    &layer.wv,
                    batch,
                ))
            {
                norm::rms_norm(
                    dev,
                    &scratch.residual,
                    &layer.attn_norm,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
                let normed_buf = scratch.normed.clone();
                crate::models::npu_bridge::linear_pair_gpu_npu(
                    dev,
                    Some(n),
                    &layer.wq,
                    &layer.wgate,
                    &normed_buf,
                    &q_buf,
                    &gate_buf,
                    &scratch.partial_scratch,
                    batch,
                    false,
                );
                crate::models::npu_bridge::linear_pair_gpu_npu(
                    dev,
                    Some(n),
                    &layer.wk,
                    &layer.wv,
                    &normed_buf,
                    &k_buf,
                    &v_buf,
                    &scratch.partial_scratch,
                    batch,
                    false,
                );
            } else {
                norm::rms_norm(
                    dev,
                    &scratch.residual,
                    &layer.attn_norm,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
                let normed_buf = scratch.normed.clone();
                crate::models::arch::linear_normed_group(
                    dev,
                    scratch,
                    &normed_buf,
                    batch,
                    h,
                    &[
                        (&layer.wq, &q_buf),
                        (&layer.wk, &k_buf),
                        (&layer.wv, &v_buf),
                        (&layer.wgate, &gate_buf),
                    ],
                );
            }
        } else {
            let attn_plain_q8_ok = batch == 1
                && h.is_multiple_of(32)
                && layer.wq.supports_plain_q8_1_sums_b1(dev)
                && layer.wk.supports_plain_q8_1_sums_b1(dev)
                && layer.wv.supports_plain_q8_1_sums_b1(dev)
                && (!early_wgate || layer.wgate.supports_plain_q8_1_sums_b1(dev));
            if attn_plain_q8_ok {
                scratch.ensure_x_q8_1(dev, 1, h);
                norm::rms_norm_to_q8_1_sums(
                    dev,
                    &scratch.residual,
                    &layer.attn_norm,
                    if early_wgate {
                        None
                    } else {
                        Some(&scratch.normed)
                    },
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                    h,
                    eps,
                );
                layer.wq.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &q_buf,
                );
                layer.wk.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &k_buf,
                );
                layer.wv.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &v_buf,
                );
                if early_wgate {
                    layer.wgate.linear_prequantized_q8_1_sums(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &gate_buf,
                    );
                }
            } else {
                // Keep scratch.normed intact for wgate after attention when !early_wgate.
                norm::rms_norm(
                    dev,
                    &scratch.residual,
                    &layer.attn_norm,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
                let normed_in = scratch.normed.clone();
                if early_wgate {
                    linear_normed_group(
                        dev,
                        scratch,
                        &normed_in,
                        batch,
                        h,
                        &[
                            (&layer.wq, &q_buf),
                            (&layer.wk, &k_buf),
                            (&layer.wv, &v_buf),
                            (&layer.wgate, &gate_buf),
                        ],
                    );
                } else {
                    linear_normed_group(
                        dev,
                        scratch,
                        &normed_in,
                        batch,
                        h,
                        &[
                            (&layer.wq, &q_buf),
                            (&layer.wk, &k_buf),
                            (&layer.wv, &v_buf),
                        ],
                    );
                }
            }
        }

        // 3. QK-RMSNorm + conditional RoPE (SWA layers use interleaved RoPE; global layers are NoPE) + KV write.
        let qkv_ms = mark(t_qkv);
        let t_rope = Instant::now();
        let rcfg = rope::RopeConfig {
            rot_dim: if layer.is_swa { hd } else { 0 },
            rope_offset: 0,
            theta: cfg.rope_theta,
            neox: false,
            inverse: false,
            custom_freqs: None,
            v_rms_norm: false,
            tie_k_v: false,
            write_kv: true,
        };
        rope::fused_rope_kv_write_ex(
            dev,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            Some(&layer.attn_q_norm),
            Some(&layer.attn_k_norm),
            &seq.gpu_table,
            &kv.k_layers[l_idx],
            &kv.v_layers[l_idx],
            start_pos,
            batch,
            nh,
            layer.n_kv_heads,
            hd,
            block_size,
            row_stride_u32,
            eps,
            kv_q8,
            rcfg,
        );

        // 4. Causal SDPA (with sliding window on local layers).
        let rope_kv_ms = mark(t_rope);
        let t_attn = Instant::now();
        let acfg = attention::AttnConfig {
            scale: 1.0f32 / (hd as f32).sqrt(),
            window_size: if layer.is_swa {
                cfg.frontier.sliding_window
            } else {
                0
            },
            sinks: None,
        };
        attention::flash_attention_ex_with_split(
            dev,
            &scratch.q,
            &seq.gpu_table,
            &kv.k_layers[l_idx],
            &kv.v_layers[l_idx],
            &scratch.attn_out,
            Some(&scratch.attn_split_out),
            start_pos,
            batch,
            nh,
            layer.n_kv_heads,
            hd,
            block_size,
            row_stride_u32,
            kv_q8,
            acfg,
        );

        // 5-6. Attention output gate: sigmoid(wgate @ attn_inp) * attn_out (+ fused FWHT or Q8_1 sums for wo).
        let attn_ms = mark(t_attn);
        let t_o = Instant::now();
        let mut o_proj_ms = 0.0f64;
        let mut ffn_ms = 0.0f64;
        let capture_io = scoped.as_ref().is_some_and(|s| s.opts.capture_module_io);
        let wo_key =
            (capture_io || lora.is_some()).then(|| format!("blk.{l_idx}.attn_output.weight"));
        let hook_wo = wo_key.as_deref().is_some_and(|k| has_lora_target(lora, k)) || capture_io;
        let down_key =
            (capture_io || lora.is_some()).then(|| format!("blk.{l_idx}.ffn_down.weight"));
        let hook_down = down_key
            .as_deref()
            .is_some_and(|k| has_lora_target(lora, k))
            || capture_io;
        let fused_ffn_ok = !hook_down
            && batch == 1
            && inter_local <= 2048
            && dev.has_fixed_plane_dim(32)
            && layer.ffn_down.supports_fwht_q8_1_dp4a(dev)
            && h.is_multiple_of(32)
            && inter_local.is_multiple_of(32)
            && matches!(
                (&layer.ffn_gate, &layer.ffn_up),
                (WeightMatrix::UProg24 { .. }, WeightMatrix::UProg24 { .. })
                    | (WeightMatrix::UProg45 { .. }, WeightMatrix::UProg45 { .. })
                    | (WeightMatrix::UProg46 { .. }, WeightMatrix::UProg46 { .. })
            );
        let ffn_plain_b1_base = !hook_down
            && batch == 1
            && !fused_ffn_ok
            && scoped.is_none()
            && h.is_multiple_of(32)
            && inter_local.is_multiple_of(32)
            && layer.ffn_gate.supports_plain_q8_1_sums_b1(dev)
            && layer.ffn_up.supports_plain_q8_1_sums_b1(dev)
            && layer.ffn_down.supports_plain_q8_1_sums_b1(dev);
        let ffn_fwht_b1_base = !hook_down
            && batch == 1
            && !fused_ffn_ok
            && !ffn_plain_b1_base
            && scoped.is_none()
            && h.is_multiple_of(32)
            && inter_local.is_multiple_of(32)
            && layer.ffn_gate.supports_fwht_q8_1_dp4a(dev)
            && layer.ffn_up.supports_fwht_q8_1_dp4a(dev)
            && layer.ffn_down.supports_fwht_q8_1_dp4a(dev);
        let ffn_graph_ok =
            muse_graph_enabled && dev.supports_graph_capture() && !seq.gpu_graph_disabled;
        let ffn_plain_b1_graph_ok = ffn_plain_b1_base && ffn_graph_ok && tp_dist.is_none();
        let ffn_fwht_b1_graph_ok = ffn_fwht_b1_base && ffn_graph_ok && tp_dist.is_none();
        let ffn_plain_b1_tp2_ok = ffn_plain_b1_base && tp_dist.is_some();
        let ffn_fwht_b1_tp2_ok = ffn_fwht_b1_base && tp_dist.is_some();
        let post_attn_ffn_fwht_graph_ok = ffn_fwht_b1_graph_ok
            && !hook_wo
            && early_wgate
            && q_dim_local.is_multiple_of(32)
            && layer.wo.supports_fwht_q8_1_dp4a(dev);

        if post_attn_ffn_fwht_graph_ok {
            scratch.ensure_x_q8_1(dev, 1, h.max(inter_local).max(q_dim_local));
            let gkey = 0x5153_0000usize | l_idx;
            let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                dev,
                seq,
                scratch,
                "muse-post-attn-ffn",
                gkey,
                |sc| {
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    let fused_sig =
                        dubu_kernels::kernels::hiprtc::try_sigmoid_mul_fwht32_q8_1_blocksum(
                            dev,
                            &sc.attn_out,
                            &sc.gate,
                            &sc.x_q8_qs,
                            &sc.x_q8_scales,
                            &sc.x_q8_sums,
                            q_dim_local,
                        );
                    #[cfg(not(all(feature = "hip", target_os = "linux")))]
                    let fused_sig = false;
                    if !fused_sig {
                        activation::sigmoid_mul(
                            dev,
                            &sc.attn_out,
                            &sc.gate,
                            &sc.attn_out,
                            q_dim_local,
                        );
                        quant::fwht_rows_block32_q8_1_blocksum(
                            dev,
                            &sc.attn_out,
                            &sc.x_q8_qs,
                            &sc.x_q8_scales,
                            &sc.x_q8_sums,
                            q_dim_local,
                        );
                    }
                    layer.wo.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        &sc.x,
                    );
                    norm::rms_norm_add_residual(
                        dev,
                        &sc.x,
                        &layer.attn_post_norm,
                        &sc.residual,
                        1,
                        h,
                        post_eps,
                    );
                    norm::rms_norm_fwht_q8_1_blocksum(
                        dev,
                        &sc.residual,
                        &layer.ffn_norm,
                        &sc.normed,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        1,
                        h,
                        eps,
                    );
                    if try_muse_hiprtc_b1_gate_up_swiglu_fwht_q8_1(
                        dev,
                        &layer.ffn_gate,
                        &layer.ffn_up,
                        &sc.x_q8_qs,
                        &sc.x_q8_scales,
                        &sc.x_q8_sums,
                        &sc.x_q8_qs_alt,
                        &sc.x_q8_scales_alt,
                        &sc.x_q8_sums_alt,
                        inter_local,
                        h,
                    ) {
                        layer.ffn_down.linear_prequantized_fwht_q8_1_blocksum(
                            dev,
                            &sc.x_q8_qs_alt,
                            &sc.x_q8_scales_alt,
                            &sc.x_q8_sums_alt,
                            &sc.x,
                        );
                    } else {
                        if try_muse_hiprtc_b1_gate_up_swiglu(
                            dev,
                            &layer.ffn_gate,
                            &layer.ffn_up,
                            &sc.x_q8_qs,
                            &sc.x_q8_scales,
                            &sc.x_q8_sums,
                            &sc.gate,
                            inter_local,
                            h,
                        ) {
                            quant::fwht_rows_block32_q8_1_blocksum(
                                dev,
                                &sc.gate,
                                &sc.x_q8_qs,
                                &sc.x_q8_scales,
                                &sc.x_q8_sums,
                                inter_local,
                            );
                        } else {
                            layer.ffn_gate.linear_prequantized_fwht_q8_1_blocksum(
                                dev,
                                &sc.x_q8_qs,
                                &sc.x_q8_scales,
                                &sc.x_q8_sums,
                                &sc.gate,
                            );
                            layer.ffn_up.linear_prequantized_fwht_q8_1_blocksum(
                                dev,
                                &sc.x_q8_qs,
                                &sc.x_q8_scales,
                                &sc.x_q8_sums,
                                &sc.up,
                            );
                            #[cfg(all(feature = "hip", target_os = "linux"))]
                            let fused_sw =
                                dubu_kernels::kernels::hiprtc::try_swiglu_fwht32_q8_1_blocksum(
                                    dev,
                                    &sc.gate,
                                    &sc.up,
                                    &sc.x_q8_qs,
                                    &sc.x_q8_scales,
                                    &sc.x_q8_sums,
                                    inter_local,
                                );
                            #[cfg(not(all(feature = "hip", target_os = "linux")))]
                            let fused_sw = false;
                            if !fused_sw {
                                activation::fused_swiglu(
                                    dev,
                                    &sc.gate,
                                    &sc.up,
                                    &sc.gate,
                                    inter_local,
                                );
                                quant::fwht_rows_block32_q8_1_blocksum(
                                    dev,
                                    &sc.gate,
                                    &sc.x_q8_qs,
                                    &sc.x_q8_scales,
                                    &sc.x_q8_sums,
                                    inter_local,
                                );
                            }
                        }
                        layer.ffn_down.linear_prequantized_fwht_q8_1_blocksum(
                            dev,
                            &sc.x_q8_qs,
                            &sc.x_q8_scales,
                            &sc.x_q8_sums,
                            &sc.x,
                        );
                    }
                    norm::rms_norm_add_residual(
                        dev,
                        &sc.x,
                        &layer.ffn_post_norm,
                        &sc.residual,
                        1,
                        h,
                        post_eps,
                    );
                    Ok(())
                },
            )?;
        } else {
            let fuse_wo_fwht = !hook_wo
                && (batch > 1 || !dev.supports_native_dp4a)
                && q_dim_local.is_multiple_of(32)
                && dev.profile.plane_dim >= 32
                && layer.wo.expects_fwht_input();
            let fuse_wo_q8_sums = !hook_wo
                && batch == 1
                && !fuse_wo_fwht
                && q_dim_local.is_multiple_of(32)
                && layer.wo.supports_plain_q8_1_sums_b1(dev);
            let x_buf = scratch.x.clone();
            if fuse_wo_q8_sums {
                let gate_src = if early_wgate {
                    scratch.gate.clone()
                } else {
                    let normed_in = scratch.normed.clone();
                    let q_buf = scratch.q.clone();
                    linear_blocksum(dev, scratch, &layer.wgate, &normed_in, &q_buf, 1);
                    q_buf
                };
                scratch.ensure_x_q8_1(dev, 1, q_dim_local);
                activation::sigmoid_mul_q8_1_sums(
                    dev,
                    &scratch.attn_out,
                    &gate_src,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                    q_dim_local,
                );
                layer.wo.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &x_buf,
                );
            } else {
                if early_wgate {
                    if fuse_wo_fwht {
                        activation::sigmoid_mul_fwht(
                            dev,
                            &scratch.attn_out,
                            &scratch.gate,
                            &scratch.attn_out,
                            batch * q_dim_local,
                        );
                    } else {
                        activation::sigmoid_mul(
                            dev,
                            &scratch.attn_out,
                            &scratch.gate,
                            &scratch.attn_out,
                            batch * q_dim_local,
                        );
                    }
                } else {
                    let normed_in = scratch.normed.clone();
                    let q_buf = scratch.q.clone();
                    linear_blocksum(dev, scratch, &layer.wgate, &normed_in, &q_buf, batch);
                    if fuse_wo_fwht {
                        activation::sigmoid_mul_fwht(
                            dev,
                            &scratch.attn_out,
                            &scratch.q,
                            &scratch.attn_out,
                            batch * q_dim_local,
                        );
                    } else {
                        activation::sigmoid_mul(
                            dev,
                            &scratch.attn_out,
                            &scratch.q,
                            &scratch.attn_out,
                            batch * q_dim_local,
                        );
                    }
                }

                // O-proj + post-attention RMSNorm (eps=1e-8) + residual add.
                let attn_out_buf = scratch.attn_out.clone();
                if fuse_wo_fwht {
                    if !(batch > 1
                        && !hook_wo
                        && npu_prefill.is_some_and(|n| {
                            crate::models::npu_bridge::try_linear_npu(
                                dev,
                                n,
                                &layer.wo,
                                &attn_out_buf,
                                &x_buf,
                                batch,
                                true,
                            )
                        }))
                        && !try_muse_hiprtc_fp16_linear_pre_fwht(
                            dev,
                            &layer.wo,
                            &attn_out_buf,
                            &x_buf,
                            batch,
                        )
                    {
                        layer.wo.linear_pre_fwht(
                            dev,
                            &attn_out_buf,
                            &x_buf,
                            &scratch.partial_scratch,
                            batch,
                        );
                    }
                } else if !(batch > 1
                    && !hook_wo
                    && crate::models::npu_bridge::dispatch_linear_gpu_npu(
                        dev,
                        npu_prefill,
                        &layer.wo,
                        &attn_out_buf,
                        &x_buf,
                        &scratch.partial_scratch,
                        batch,
                        false,
                    ))
                {
                    linear_blocksum(dev, scratch, &layer.wo, &attn_out_buf, &x_buf, batch);
                }
            }
            if hook_wo && let Some(wo_key) = wo_key.as_deref() {
                if has_lora_target(lora, wo_key) {
                    apply_lora_2d(
                        dev,
                        lora,
                        wo_key,
                        &scratch.attn_out,
                        &x_buf,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
                if let Some(sc) = scoped.as_deref_mut() {
                    sc.record_last_row_io(
                        dev,
                        wo_key.to_owned(),
                        &scratch.attn_out,
                        q_dim_local,
                        &x_buf,
                        h,
                        batch,
                    )?;
                }
            }

            #[cfg(all(feature = "hip", target_os = "linux"))]
            let (attn_ar_done, ffn_q8_ready) = if let Some(d) = tp_dist {
                let x_buf = scratch.x.clone();
                if ffn_plain_b1_tp2_ok || ffn_fwht_b1_tp2_ok {
                    scratch.ensure_x_q8_1(dev, 1, h.max(inter_local));
                    match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_post_add_pre_rms_norm_hip(
                        dev,
                        &d.comm,
                        &x_buf,
                        &layer.attn_post_norm,
                        &scratch.residual,
                        &layer.ffn_norm,
                        None,
                        Some(&scratch.x_q8_qs),
                        Some(&scratch.x_q8_scales),
                        Some(&scratch.x_q8_sums),
                        1,
                        h,
                        post_eps,
                        eps,
                        1.0f32,
                        ffn_fwht_b1_tp2_ok,
                        2,
                    ) {
                        Ok(Some(true)) => (true, true),
                        Ok(Some(false)) | Ok(None) => (false, false),
                        Err(e) => return Err(crate::models::config::ModelError::Unsupported(e)),
                    }
                } else {
                    match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_add_rms_norm_hip(
                        dev,
                        &d.comm,
                        Some(&scratch.residual),
                        &x_buf,
                        &layer.attn_post_norm,
                        None,
                        batch,
                        h,
                        post_eps,
                        2,
                    ) {
                        Ok(Some(true)) => (true, false),
                        Ok(Some(false)) | Ok(None) => (false, false),
                        Err(e) => return Err(crate::models::config::ModelError::Unsupported(e)),
                    }
                }
            } else {
                (false, false)
            };
            #[cfg(not(all(feature = "hip", target_os = "linux")))]
            let (attn_ar_done, ffn_q8_ready) = (false, false);

            if !attn_ar_done {
                tp_allreduce_x(dev, tp_dist, scratch, batch * h)?;
                norm::rms_norm_add_residual(
                    dev,
                    &scratch.x,
                    &layer.attn_post_norm,
                    &scratch.residual,
                    batch,
                    h,
                    post_eps,
                );
            }

            // 7. Pre-FFN RMSNorm + dense SwiGLU FFN + post-FFN RMSNorm (eps=1e-8) + residual add.
            o_proj_ms = mark(t_o);
            let t_ffn = Instant::now();
            // Fused gate+up+SwiGLU GEMV only beats separate plane-wide GEMVs on smaller FFNs
            // (`inter <= 2048`) where launch overhead dominates DRAM saturation.
            if ffn_plain_b1_graph_ok {
                scratch.ensure_x_q8_1(dev, 1, h.max(inter_local));
                let gkey = 0x5150_0000usize | l_idx;
                let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                    dev,
                    seq,
                    scratch,
                    "muse-ffn",
                    gkey,
                    |sc| {
                        norm::rms_norm_to_q8_1_sums(
                            dev,
                            &sc.residual,
                            &layer.ffn_norm,
                            None,
                            &sc.x_q8_qs,
                            &sc.x_q8_scales,
                            &sc.x_q8_sums,
                            1,
                            h,
                            eps,
                        );
                        layer.ffn_gate.linear_prequantized_q8_1_sums(
                            dev,
                            &sc.x_q8_qs,
                            &sc.x_q8_scales,
                            &sc.x_q8_sums,
                            &sc.gate,
                        );
                        layer.ffn_up.linear_prequantized_q8_1_sums(
                            dev,
                            &sc.x_q8_qs,
                            &sc.x_q8_scales,
                            &sc.x_q8_sums,
                            &sc.up,
                        );
                        activation::fused_swiglu_q8_1_sums(
                            dev,
                            &sc.gate,
                            &sc.up,
                            &sc.x_q8_qs,
                            &sc.x_q8_scales,
                            &sc.x_q8_sums,
                            1,
                            inter_local,
                        );
                        layer.ffn_down.linear_prequantized_q8_1_sums(
                            dev,
                            &sc.x_q8_qs,
                            &sc.x_q8_scales,
                            &sc.x_q8_sums,
                            &sc.x,
                        );
                        norm::rms_norm_add_residual(
                            dev,
                            &sc.x,
                            &layer.ffn_post_norm,
                            &sc.residual,
                            1,
                            h,
                            post_eps,
                        );
                        Ok(())
                    },
                )?;
            } else if ffn_fwht_b1_graph_ok {
                scratch.ensure_x_q8_1(dev, 1, h.max(inter_local));
                let gkey = 0x5151_0000usize | l_idx;
                let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
                    dev,
                    seq,
                    scratch,
                    "muse-ffn-fwht",
                    gkey,
                    |sc| {
                        norm::rms_norm_fwht_q8_1_blocksum(
                            dev,
                            &sc.residual,
                            &layer.ffn_norm,
                            &sc.normed,
                            &sc.x_q8_qs,
                            &sc.x_q8_scales,
                            &sc.x_q8_sums,
                            1,
                            h,
                            eps,
                        );
                        if try_muse_hiprtc_b1_gate_up_swiglu_fwht_q8_1(
                            dev,
                            &layer.ffn_gate,
                            &layer.ffn_up,
                            &sc.x_q8_qs,
                            &sc.x_q8_scales,
                            &sc.x_q8_sums,
                            &sc.x_q8_qs_alt,
                            &sc.x_q8_scales_alt,
                            &sc.x_q8_sums_alt,
                            inter_local,
                            h,
                        ) {
                            layer.ffn_down.linear_prequantized_fwht_q8_1_blocksum(
                                dev,
                                &sc.x_q8_qs_alt,
                                &sc.x_q8_scales_alt,
                                &sc.x_q8_sums_alt,
                                &sc.x,
                            );
                        } else {
                            layer.ffn_gate.linear_prequantized_fwht_q8_1_blocksum(
                                dev,
                                &sc.x_q8_qs,
                                &sc.x_q8_scales,
                                &sc.x_q8_sums,
                                &sc.gate,
                            );
                            layer.ffn_up.linear_prequantized_fwht_q8_1_blocksum(
                                dev,
                                &sc.x_q8_qs,
                                &sc.x_q8_scales,
                                &sc.x_q8_sums,
                                &sc.up,
                            );
                            activation::fused_swiglu(dev, &sc.gate, &sc.up, &sc.gate, inter_local);
                            quant::fwht_rows_block32_q8_1_blocksum(
                                dev,
                                &sc.gate,
                                &sc.x_q8_qs,
                                &sc.x_q8_scales,
                                &sc.x_q8_sums,
                                inter_local,
                            );
                            layer.ffn_down.linear_prequantized_fwht_q8_1_blocksum(
                                dev,
                                &sc.x_q8_qs,
                                &sc.x_q8_scales,
                                &sc.x_q8_sums,
                                &sc.x,
                            );
                        }
                        norm::rms_norm_add_residual(
                            dev,
                            &sc.x,
                            &layer.ffn_post_norm,
                            &sc.residual,
                            1,
                            h,
                            post_eps,
                        );
                        Ok(())
                    },
                )?;
            } else if ffn_plain_b1_tp2_ok {
                scratch.ensure_x_q8_1(dev, 1, h.max(inter_local));
                if !ffn_q8_ready {
                    norm::rms_norm_to_q8_1_sums(
                        dev,
                        &scratch.residual,
                        &layer.ffn_norm,
                        None,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        1,
                        h,
                        eps,
                    );
                }
                layer.ffn_gate.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &scratch.gate,
                );
                layer.ffn_up.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &scratch.up,
                );
                activation::fused_swiglu_q8_1_sums(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                    inter_local,
                );
                layer.ffn_down.linear_prequantized_q8_1_sums(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &scratch.x,
                );
            } else if ffn_fwht_b1_tp2_ok {
                scratch.ensure_x_q8_1(dev, 1, h.max(inter_local));
                if !ffn_q8_ready {
                    norm::rms_norm_fwht_q8_1_blocksum(
                        dev,
                        &scratch.residual,
                        &layer.ffn_norm,
                        &scratch.normed,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        1,
                        h,
                        eps,
                    );
                }
                layer.ffn_gate.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &scratch.gate,
                );
                layer.ffn_up.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &scratch.up,
                );
                activation::fused_swiglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    inter_local,
                );
                quant::fwht_rows_block32_q8_1_blocksum(
                    dev,
                    &scratch.gate,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    inter_local,
                );
                layer.ffn_down.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    &scratch.x,
                );
            } else if fused_ffn_ok {
                scratch.ensure_x_q8_1(dev, 1, h.max(inter_local));
                norm::rms_norm_fwht_q8_1_blocksum(
                    dev,
                    &scratch.residual,
                    &layer.ffn_norm,
                    &scratch.normed,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                    h,
                    eps,
                );
                let x_out_buf = scratch.x.clone();
                match (&layer.ffn_gate, &layer.ffn_up) {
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
                            inter_local,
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
                            inter_local,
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
                            inter_local,
                            h,
                            6,
                        );
                    }
                    _ => unreachable!(),
                }
                layer.ffn_down.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    &x_out_buf,
                );
            } else {
                let normed_ffn = scratch.normed.clone();
                let ffn_gate_buf = scratch.gate.clone();
                let ffn_up_buf = scratch.up.clone();
                let x_out_buf = scratch.x.clone();
                let fuse_fwht = !hook_down && layer.ffn_down.expects_fwht_input();
                let prefer_hip_128x128_uma = cfg!(all(feature = "hip", target_os = "linux"))
                    && batch >= 128
                    && matches!(
                        (&layer.ffn_gate, &layer.ffn_up),
                        (WeightMatrix::UProg24 { .. }, WeightMatrix::UProg24 { .. })
                            | (WeightMatrix::UProg45 { .. }, WeightMatrix::UProg45 { .. })
                            | (WeightMatrix::UProg46 { .. }, WeightMatrix::UProg46 { .. })
                    );
                let can_fused_wmma = !prefer_hip_128x128_uma
                    && batch >= 32
                    && dev.supports_cmma_f16_f32
                    && dev.profile.plane_dim == 32
                    && dev.plane_size_min >= 32
                    && h.is_multiple_of(64)
                    && inter_local.is_multiple_of(64);
                let is_fused_uma_pair = can_fused_wmma
                    && ffn_up_buf.len >= batch * h
                    && matches!(
                        (&layer.ffn_gate, &layer.ffn_up),
                        (WeightMatrix::UProg24 { .. }, WeightMatrix::UProg24 { .. })
                            | (WeightMatrix::UProg45 { .. }, WeightMatrix::UProg45 { .. })
                            | (WeightMatrix::UProg46 { .. }, WeightMatrix::UProg46 { .. })
                    );
                let ffn_plain_q8_ok = batch == 1
                    && h.is_multiple_of(32)
                    && layer.ffn_gate.supports_plain_q8_1_sums_b1(dev)
                    && layer.ffn_up.supports_plain_q8_1_sums_b1(dev);
                if ffn_plain_q8_ok {
                    scratch.ensure_x_q8_1(dev, 1, h);
                    norm::rms_norm_to_q8_1_sums(
                        dev,
                        &scratch.residual,
                        &layer.ffn_norm,
                        None,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        1,
                        h,
                        eps,
                    );
                    layer.ffn_gate.linear_prequantized_q8_1_sums(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &ffn_gate_buf,
                    );
                    layer.ffn_up.linear_prequantized_q8_1_sums(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &ffn_up_buf,
                    );
                    if !hook_down
                        && inter_local.is_multiple_of(32)
                        && layer.ffn_down.supports_plain_q8_1_sums_b1(dev)
                    {
                        scratch.ensure_x_q8_1(dev, 1, inter_local);
                        activation::fused_swiglu_q8_1_sums(
                            dev,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            1,
                            inter_local,
                        );
                        layer.ffn_down.linear_prequantized_q8_1_sums(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            &x_out_buf,
                        );
                    } else {
                        activation::fused_swiglu(
                            dev,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.gate,
                            inter_local,
                        );
                        linear_blocksum(
                            dev,
                            scratch,
                            &layer.ffn_down,
                            &ffn_gate_buf,
                            &x_out_buf,
                            1,
                        );
                    }
                } else {
                    let fuse_ffn_norm_fwht = !is_fused_uma_pair
                        && !can_fused_wmma
                        && (batch > 1 || !dev.supports_native_dp4a)
                        && h.is_multiple_of(32)
                        && dev.profile.plane_dim >= 32
                        && layer.ffn_gate.expects_fwht_input()
                        && layer.ffn_up.expects_fwht_input();
                    if is_fused_uma_pair {
                        norm::rms_norm_fwht(
                            dev,
                            &scratch.residual,
                            &layer.ffn_norm,
                            &scratch.normed,
                            &ffn_up_buf,
                            batch,
                            h,
                            eps,
                        );
                    } else if fuse_ffn_norm_fwht {
                        scratch.ensure_mm_normed_fwht(dev, batch * h);
                        norm::rms_norm_fwht(
                            dev,
                            &scratch.residual,
                            &layer.ffn_norm,
                            &scratch.normed,
                            &scratch.mm_normed_fwht,
                            batch,
                            h,
                            eps,
                        );
                    } else {
                        norm::rms_norm(
                            dev,
                            &scratch.residual,
                            &layer.ffn_norm,
                            &scratch.normed,
                            batch,
                            h,
                            eps,
                        );
                    }
                    let fused_prefill_ok = can_fused_wmma
                        && match (&layer.ffn_gate, &layer.ffn_up) {
                            (
                                WeightMatrix::Q8_0SoA {
                                    qs: g_qs,
                                    scales: g_sc,
                                    qs_row_stride_u32: g_qst,
                                    scales_per_row_u32: g_sst,
                                    ..
                                },
                                WeightMatrix::Q8_0SoA {
                                    qs: u_qs,
                                    scales: u_sc,
                                    qs_row_stride_u32: u_qst,
                                    scales_per_row_u32: u_sst,
                                    ..
                                },
                            ) if g_qst == u_qst && g_sst == u_sst => {
                                gemm::gemm_q8_0_gate_up_swiglu_wmma(
                                    dev,
                                    g_qs,
                                    g_sc,
                                    u_qs,
                                    u_sc,
                                    &normed_ffn,
                                    &ffn_gate_buf,
                                    batch,
                                    inter_local,
                                    h,
                                    *g_qst,
                                    *g_sst,
                                    fuse_fwht,
                                )
                            }
                            (
                                WeightMatrix::Q4KDirect { raw_u32: g_raw, .. },
                                WeightMatrix::Q4KDirect { raw_u32: u_raw, .. },
                            ) if !fuse_fwht => gemm::gemm_q4k_direct_gate_up_swiglu_wmma(
                                dev,
                                g_raw,
                                u_raw,
                                &normed_ffn,
                                &ffn_gate_buf,
                                batch,
                                inter_local,
                                h,
                            ),
                            (
                                WeightMatrix::Q6KSoA {
                                    ql: g_ql,
                                    qh: g_qh,
                                    scales: g_sc,
                                    ..
                                },
                                WeightMatrix::Q6KSoA {
                                    ql: u_ql,
                                    qh: u_qh,
                                    scales: u_sc,
                                    ..
                                },
                            ) if !fuse_fwht => gemm::gemm_q6k_gate_up_swiglu_wmma(
                                dev,
                                g_ql,
                                g_qh,
                                g_sc,
                                u_ql,
                                u_qh,
                                u_sc,
                                &normed_ffn,
                                &ffn_gate_buf,
                                batch,
                                inter_local,
                                h,
                            ),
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
                            ) if is_fused_uma_pair => {
                                #[cfg(all(feature = "hip", target_os = "linux"))]
                                let hip_ok =
                                    dubu_kernels::kernels::hiprtc::try_gemm_uprog24_gate_up_swiglu_64x64(
                                        dev,
                                        g_hi,
                                        g_lo,
                                        g_sc,
                                        u_hi,
                                        u_lo,
                                        u_sc,
                                        &ffn_up_buf,
                                        &ffn_gate_buf,
                                        batch,
                                        inter_local,
                                        h,
                                        fuse_fwht,
                                    );
                                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                                let hip_ok = false;
                                hip_ok
                                    || quant::gemm_uprog24_gate_up_swiglu_wmma(
                                        dev,
                                        g_hi,
                                        g_lo,
                                        g_sc,
                                        u_hi,
                                        u_lo,
                                        u_sc,
                                        &ffn_up_buf,
                                        &ffn_gate_buf,
                                        batch,
                                        inter_local,
                                        h,
                                        fuse_fwht,
                                    )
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
                            ) if is_fused_uma_pair => {
                                #[cfg(all(feature = "hip", target_os = "linux"))]
                                let hip_ok =
                                    dubu_kernels::kernels::hiprtc::try_gemm_rq_gate_up_swiglu_64x64(
                                        dev,
                                        g_b4,
                                        g_b1,
                                        g_sc,
                                        g_sc,
                                        u_b4,
                                        u_b1,
                                        u_sc,
                                        u_sc,
                                        &ffn_up_buf,
                                        &ffn_gate_buf,
                                        batch,
                                        inter_local,
                                        h,
                                        3,
                                        fuse_fwht,
                                    );
                                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                                let hip_ok = false;
                                hip_ok
                                    || quant::gemm_rq_gate_up_swiglu_wmma(
                                        dev,
                                        g_b4,
                                        g_b1,
                                        g_sc,
                                        g_sc,
                                        u_b4,
                                        u_b1,
                                        u_sc,
                                        u_sc,
                                        &ffn_up_buf,
                                        &ffn_gate_buf,
                                        batch,
                                        inter_local,
                                        h,
                                        3,
                                        fuse_fwht,
                                    )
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
                            ) if is_fused_uma_pair => {
                                #[cfg(all(feature = "hip", target_os = "linux"))]
                                let hip_ok =
                                    dubu_kernels::kernels::hiprtc::try_gemm_rq_gate_up_swiglu_64x64(
                                        dev,
                                        g_b4,
                                        g_b2,
                                        g_sc,
                                        g_sc,
                                        u_b4,
                                        u_b2,
                                        u_sc,
                                        u_sc,
                                        &ffn_up_buf,
                                        &ffn_gate_buf,
                                        batch,
                                        inter_local,
                                        h,
                                        4,
                                        fuse_fwht,
                                    );
                                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                                let hip_ok = false;
                                hip_ok
                                    || quant::gemm_rq_gate_up_swiglu_wmma(
                                        dev,
                                        g_b4,
                                        g_b2,
                                        g_sc,
                                        g_sc,
                                        u_b4,
                                        u_b2,
                                        u_sc,
                                        u_sc,
                                        &ffn_up_buf,
                                        &ffn_gate_buf,
                                        batch,
                                        inter_local,
                                        h,
                                        4,
                                        fuse_fwht,
                                    )
                            }
                            _ => false,
                        };
                    if fused_prefill_ok {
                        if fuse_fwht {
                            if !try_muse_hiprtc_fp16_linear_pre_fwht(
                                dev,
                                &layer.ffn_down,
                                &ffn_gate_buf,
                                &x_out_buf,
                                batch,
                            ) {
                                layer.ffn_down.linear_pre_fwht(
                                    dev,
                                    &ffn_gate_buf,
                                    &x_out_buf,
                                    &scratch.partial_scratch,
                                    batch,
                                );
                            }
                        } else {
                            linear_blocksum(
                                dev,
                                scratch,
                                &layer.ffn_down,
                                &ffn_gate_buf,
                                &x_out_buf,
                                batch,
                            );
                        }
                    } else {
                        let mut ffn_swiglu_down_done = false;
                        if fuse_ffn_norm_fwht {
                            if !try_muse_hiprtc_fp16_linear_pre_fwht(
                                dev,
                                &layer.ffn_gate,
                                &scratch.mm_normed_fwht,
                                &ffn_gate_buf,
                                batch,
                            ) {
                                layer.ffn_gate.linear_pre_fwht(
                                    dev,
                                    &scratch.mm_normed_fwht,
                                    &ffn_gate_buf,
                                    &scratch.partial_scratch,
                                    batch,
                                );
                            }
                            if !try_muse_hiprtc_fp16_linear_pre_fwht(
                                dev,
                                &layer.ffn_up,
                                &scratch.mm_normed_fwht,
                                &ffn_up_buf,
                                batch,
                            ) {
                                layer.ffn_up.linear_pre_fwht(
                                    dev,
                                    &scratch.mm_normed_fwht,
                                    &ffn_up_buf,
                                    &scratch.partial_scratch,
                                    batch,
                                );
                            }
                        } else if batch > 1
                            && crate::models::npu_bridge::will_dispatch_pair_npu(
                                npu_prefill,
                                &layer.ffn_up,
                                batch,
                            )
                        {
                            let ffn_outcome = if !hook_down && !layer.ffn_down.expects_fwht_input()
                            {
                                npu_prefill.map_or(
                                    crate::models::npu_bridge::FusedFfnOutcome::NotEligible,
                                    |n| {
                                        crate::models::npu_bridge::try_ffn_npu_fused_with_act_ex(
                                            dev,
                                            n,
                                            &layer.ffn_gate,
                                            &layer.ffn_up,
                                            &layer.ffn_down,
                                            &normed_ffn,
                                            &x_out_buf,
                                            batch,
                                            false,
                                            false,
                                        )
                                    },
                                )
                            } else {
                                crate::models::npu_bridge::FusedFfnOutcome::NotEligible
                            };
                            ffn_swiglu_down_done =
                                ffn_outcome == crate::models::npu_bridge::FusedFfnOutcome::Executed;
                            if !ffn_swiglu_down_done {
                                if ffn_outcome
                                    != crate::models::npu_bridge::FusedFfnOutcome::AttemptedFailed
                                {
                                    crate::models::npu_bridge::linear_pair_gpu_npu(
                                        dev,
                                        npu_prefill,
                                        &layer.ffn_gate,
                                        &layer.ffn_up,
                                        &normed_ffn,
                                        &ffn_gate_buf,
                                        &ffn_up_buf,
                                        &scratch.partial_scratch,
                                        batch,
                                        false,
                                    );
                                } else {
                                    linear_normed_group(
                                        dev,
                                        scratch,
                                        &normed_ffn,
                                        batch,
                                        h,
                                        &[
                                            (&layer.ffn_gate, &ffn_gate_buf),
                                            (&layer.ffn_up, &ffn_up_buf),
                                        ],
                                    );
                                }
                            }
                        } else {
                            linear_normed_group(
                                dev,
                                scratch,
                                &normed_ffn,
                                batch,
                                h,
                                &[
                                    (&layer.ffn_gate, &ffn_gate_buf),
                                    (&layer.ffn_up, &ffn_up_buf),
                                ],
                            );
                        }
                        if !ffn_swiglu_down_done {
                            let fuse_down_fwht = !hook_down
                                && inter_local.is_multiple_of(32)
                                && dev.profile.plane_dim >= 32
                                && layer.ffn_down.expects_fwht_input();
                            if fuse_down_fwht {
                                activation::fused_swiglu_fwht(
                                    dev,
                                    &scratch.gate,
                                    &scratch.up,
                                    &scratch.gate,
                                    batch * inter_local,
                                );
                                if !try_muse_hiprtc_fp16_linear_pre_fwht(
                                    dev,
                                    &layer.ffn_down,
                                    &ffn_gate_buf,
                                    &x_out_buf,
                                    batch,
                                ) {
                                    layer.ffn_down.linear_pre_fwht(
                                        dev,
                                        &ffn_gate_buf,
                                        &x_out_buf,
                                        &scratch.partial_scratch,
                                        batch,
                                    );
                                }
                            } else {
                                activation::fused_swiglu(
                                    dev,
                                    &scratch.gate,
                                    &scratch.up,
                                    &scratch.gate,
                                    batch * inter_local,
                                );
                                if !(!hook_down
                                    && crate::models::npu_bridge::dispatch_linear_gpu_npu(
                                        dev,
                                        npu_prefill,
                                        &layer.ffn_down,
                                        &ffn_gate_buf,
                                        &x_out_buf,
                                        &scratch.partial_scratch,
                                        batch,
                                        false,
                                    ))
                                {
                                    linear_blocksum(
                                        dev,
                                        scratch,
                                        &layer.ffn_down,
                                        &ffn_gate_buf,
                                        &x_out_buf,
                                        batch,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            if hook_down && let Some(down_key) = down_key.as_deref() {
                if has_lora_target(lora, down_key) {
                    apply_lora_2d(
                        dev,
                        lora,
                        down_key,
                        &scratch.gate,
                        &scratch.x,
                        &scratch.lora_h,
                        batch,
                        h,
                    );
                }
                if let Some(sc) = scoped.as_deref_mut() {
                    sc.record_last_row_io(
                        dev,
                        down_key.to_owned(),
                        &scratch.gate,
                        inter_local,
                        &scratch.x,
                        h,
                        batch,
                    )?;
                }
            }
            if !ffn_plain_b1_graph_ok && !ffn_fwht_b1_graph_ok {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                let fused_ffn_ar = if let Some(d) = tp_dist {
                    let x_buf = scratch.x.clone();
                    match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_add_rms_norm_hip(
                        dev,
                        &d.comm,
                        Some(&scratch.residual),
                        &x_buf,
                        &layer.ffn_post_norm,
                        None,
                        batch,
                        h,
                        post_eps,
                        2,
                    ) {
                        Ok(Some(true)) => true,
                        Ok(Some(false)) | Ok(None) => false,
                        Err(e) => return Err(crate::models::config::ModelError::Unsupported(e)),
                    }
                } else {
                    false
                };
                #[cfg(not(all(feature = "hip", target_os = "linux")))]
                let fused_ffn_ar = false;
                if !fused_ffn_ar {
                    tp_allreduce_x(dev, tp_dist, scratch, batch * h)?;
                    norm::rms_norm_add_residual(
                        dev,
                        &scratch.x,
                        &layer.ffn_post_norm,
                        &scratch.residual,
                        batch,
                        h,
                        post_eps,
                    );
                }
            }
            ffn_ms = mark(t_ffn);
        }

        if batch > 1
            && let Some(stride) = batch_sync_stride
            && (local_l_idx + 1).is_multiple_of(stride)
        {
            let _ = dev.sync();
        }
        if let Some(sc) = scoped.as_deref_mut() {
            if sc.opts.sync_profile {
                let _ = dev.sync();
            }
            let total_ms = layer_t0.elapsed().as_secs_f64() * 1000.0;
            let launches = dev.launch_count().saturating_sub(launches_before);
            sc.profile.layers.push(LayerOpBreakdown {
                layer_idx: l_idx,
                layer_kind: if layer.is_swa {
                    "muse-glimmer-swa"
                } else {
                    "muse-glimmer-global"
                }
                .to_owned(),
                total_ms,
                attn_norm_qkv_ms: qkv_ms,
                rope_kv_ms,
                attn_ms,
                o_proj_ms,
                ffn_or_moe_ms: ffn_ms,
                kernel_launches: launches,
                active_bytes: layer.gpu_bytes(),
                ..Default::default()
            });
            sc.profile.total_kernel_launches += launches;
            sc.profile.active_bytes += layer.gpu_bytes();
            if sc.opts.capture_layer_hidden {
                let row = dev.read_f32(&scratch.residual)?;
                let start = (batch - 1) * h;
                sc.layer_hidden
                    .push((l_idx, row[start..start + h].to_vec()));
            }
        }
    }

    seq.seq_len = start_pos + batch;
    seq.token_history.extend_from_slice(tokens);

    if pp_non_last && let Some(d) = dist {
        const PP_TAG_MUSE: u64 = 0x4D47_0001;
        let res_buf = scratch.residual.clone();
        crate::models::arch::dist_pp_send_residual(
            dev,
            &*d.comm,
            d.rank() + 1,
            PP_TAG_MUSE,
            &res_buf,
            scratch,
            batch * h,
        )?;
    }

    if !compute_logits || pp_non_last || scoped.as_ref().is_some_and(|s| !s.opts.run_lm_head) {
        return Ok(());
    }

    let k = verify_k.clamp(1, batch);
    let vocab_stride = output_head.rows();
    let mut lm_head_done = false;
    let logits_buf = if k == 1 {
        let out_l = scratch.logits.clone();
        if h.is_multiple_of(32)
            && output_head.supports_fwht_q8_1_dp4a(dev)
            && dev.has_fixed_plane_dim(32)
        {
            scratch.ensure_x_q8_1(dev, 1, h);
            let src_res = if batch > 1 {
                copy_slice(dev, &scratch.residual, &scratch.x, (batch - 1) * h, 0, h);
                scratch.x.clone()
            } else {
                scratch.residual.clone()
            };
            norm::rms_norm_fwht_q8_1_blocksum(
                dev,
                &src_res,
                output_norm,
                &scratch.normed,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                1,
                h,
                eps,
            );
            lm_head_done = output_head.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &out_l,
            );
        } else if batch > 1 {
            copy_slice(dev, &scratch.residual, &scratch.x, (batch - 1) * h, 0, h);
            norm::rms_norm(dev, &scratch.x, output_norm, &scratch.normed, 1, h, eps);
        } else {
            norm::rms_norm(
                dev,
                &scratch.residual,
                output_norm,
                &scratch.normed,
                1,
                h,
                eps,
            );
        }
        out_l
    } else {
        if batch > k {
            ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.x, k * h);
            copy_slice(
                dev,
                &scratch.residual,
                &scratch.x,
                (batch - k) * h,
                0,
                k * h,
            );
            norm::rms_norm(dev, &scratch.x, output_norm, &scratch.normed, k, h, eps);
        } else {
            norm::rms_norm(
                dev,
                &scratch.residual,
                output_norm,
                &scratch.normed,
                k,
                h,
                eps,
            );
        }
        scratch.ensure_verify_logits(dev, k, vocab_stride);
        scratch.verify_logits.clone()
    };
    if !lm_head_done {
        let head_in = scratch.normed.clone();
        linear_blocksum(dev, scratch, output_head, &head_in, &logits_buf, k);
    }
    let logit_scale = cfg.frontier.logit_scale;
    if (logit_scale - 1.0).abs() > 1e-6 {
        activation::scale_inplace(dev, &logits_buf, k * vocab_stride, logit_scale);
    }
    if cfg.frontier.final_logit_softcap > 0.0 {
        activation::softcap_masked_batched(
            dev,
            &logits_buf,
            k,
            vocab_stride,
            cfg.vocab_size,
            cfg.frontier.final_logit_softcap,
        );
    }
    if let Some(sc) = scoped {
        sc.profile.active_bytes += output_head.gpu_bytes();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_verify_last_k_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    verify_k: usize,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        None,
        None,
        true,
        verify_k,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_into_scratch_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    compute_logits: bool,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        None,
        None,
        compute_logits,
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_into_scratch_with_lora_dist(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    lora: Option<LoraRuntimeContext<'_>>,
    compute_logits: bool,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        None,
        lora,
        compute_logits,
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_into_scratch_with_lora_dist_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    lora: Option<LoraRuntimeContext<'_>>,
    compute_logits: bool,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        None,
        lora,
        compute_logits,
        1,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_scoped(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl,
) -> Result<()> {
    gpu_forward_muse_glimmer_scoped_with_lora(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        scoped,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_scoped_with_lora(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl,
    lora: Option<LoraRuntimeContext<'_>>,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        Some(scoped),
        lora,
        true,
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_muse_glimmer_scoped_with_lora_npu(
    dev: &Device,
    cfg: &ModelConfig,
    weights: &MuseGlimmerWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl,
    lora: Option<LoraRuntimeContext<'_>>,
    npu: Option<&dubu_npu::npu::NpuSession>,
) -> Result<()> {
    gpu_forward_muse_glimmer_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        Some(scoped),
        lora,
        true,
        1,
        npu,
    )
}
