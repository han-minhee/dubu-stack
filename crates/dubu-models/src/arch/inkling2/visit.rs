#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, PackedMoeProj, add_inplace, copy_slice, cpu_forward_ffn,
    cpu_l2_clip, cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul,
    cpu_rms_norm, cpu_rms_norm_no_weight, cpu_sigmoid, dist_pp_recv_residual,
    dist_pp_send_residual, dist_tp_allreduce_gpu_inplace, load_frontier_ffn_weights, load_matrix,
    load_opt_host_vec, load_opt_vec, load_vec, upload_q8_0_soa_moe,
};
#[allow(unused_imports)]
use crate::config::{ModelArch, ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::dist::DistContext;
#[allow(unused_imports)]
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, read_f32_vector,
};
#[allow(unused_imports)]
use dubu_core::{DType, DubuShardFile, dequantize_row};
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, gemv, hyperconn, moe, norm, rope, shortconv,
    uma_quant_kernels,
};
#[allow(unused_imports)]
use dubu_kv::{PagedKvCache, SequenceKv};
#[allow(unused_imports)]
use std::time::Instant;

/// Completed blocks are immutable until the next residual boundary. Keep the
/// query order [newest .. oldest, current] without reassembling every layer.
#[derive(Default)]
pub(super) struct DepthBank {
    pub(super) blocks: Vec<GpuBuffer>,
    pub(super) flat: Option<GpuBuffer>,
    pub(super) flat_len: usize,
    pub(super) flat_stride: usize,
}

impl DepthBank {
    pub(super) fn from_blocks(blocks: Vec<GpuBuffer>) -> Self {
        Self {
            blocks,
            flat: None,
            flat_len: 0,
            flat_stride: 0,
        }
    }

    pub(super) fn push(&mut self, dev: &UmaDevice, block: GpuBuffer, stride: usize) {
        if let Some(flat) = &self.flat
            && self.flat_stride == stride
            && self.flat_len == self.blocks.len()
            && (self.flat_len + 1) * stride <= flat.len
        {
            copy_slice(dev, &block, flat, 0, self.flat_len * stride, stride);
            self.flat_len += 1;
        }
        self.blocks.push(block);
    }

    pub(super) fn push_into_slot(
        &mut self,
        dev: &UmaDevice,
        block: &GpuBuffer,
        stride: usize,
        pool: &mut Vec<GpuBuffer>,
    ) {
        let idx = self.blocks.len();
        while pool.len() <= idx {
            pool.push(dev.empty_f32(stride));
        }
        if pool[idx].len < stride {
            pool[idx] = dev.empty_f32(stride);
        }
        copy_slice(dev, block, &pool[idx], 0, 0, stride);
        self.push(dev, pool[idx].clone(), stride);
    }

    pub(super) fn truncate(&mut self, new_len: usize) {
        self.blocks.truncate(new_len);
        self.flat_len = self.flat_len.min(new_len);
    }

    pub(super) fn prepare(&mut self, dev: &UmaDevice, cur: &GpuBuffer, stride: usize) -> GpuBuffer {
        if self.blocks.is_empty() {
            return cur.clone();
        }
        let need_realloc = match &self.flat {
            Some(buf) => self.flat_stride != stride || (self.blocks.len() + 1) * stride > buf.len,
            None => true,
        };
        if need_realloc {
            let cap_blocks = (self.blocks.len() + 1).max(32);
            let buf = dev.empty_f32(cap_blocks * stride);
            for (idx, block) in self.blocks.iter().enumerate() {
                copy_slice(dev, block, &buf, 0, idx * stride, stride);
            }
            self.flat = Some(buf);
            self.flat_len = self.blocks.len();
            self.flat_stride = stride;
        } else if let Some(flat) = &self.flat
            && self.flat_len < self.blocks.len()
        {
            for (idx, block) in self.blocks.iter().enumerate().skip(self.flat_len) {
                copy_slice(dev, block, flat, 0, idx * stride, stride);
            }
            self.flat_len = self.blocks.len();
        }
        let flat = self.flat.as_ref().expect("allocated above");
        copy_slice(dev, cur, flat, 0, self.blocks.len() * stride, stride);
        flat.clone()
    }

    pub(super) fn mix_into(
        &mut self,
        dev: &UmaDevice,
        cur: &GpuBuffer,
        query: &GpuBuffer,
        n_queries: usize,
        batch: usize,
        h: usize,
        eps: f32,
        out: &GpuBuffer,
    ) {
        let flat = self.prepare(dev, cur, batch * h);
        hyperconn::depth_mix(
            dev,
            &flat,
            query,
            out,
            self.blocks.len() + 1,
            n_queries,
            batch,
            h,
            eps,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_loop_control_into(
    dev: &UmaDevice,
    cur: &GpuBuffer,
    cur_off: usize,
    msg: &GpuBuffer,
    msg_off: usize,
    ctrl_down: &WeightMatrix,
    ctrl_gain: &WeightMatrix,
    ctrl_forget: &WeightMatrix,
    out: &GpuBuffer,
    out_off: usize,
    batch: usize,
    h: usize,
    eps: f32,
    lc_gcat: &GpuBuffer,
    lc_gate: &GpuBuffer,
    lc_gain: &GpuBuffer,
    lc_forget: &GpuBuffer,
    scratch: &ExecutionScratch,
) {
    let cols_rank = ctrl_down.rows();
    let has_q8_buf = scratch.x_q8_qs.len.is_multiple_of(4);
    let dp4a_b1 = batch == 1
        && crate::scratch::use_dp4a_unfused_gemv(dev)
        && dev.supports_native_dp4a
        && dev.supports_f16
        && dev.profile.plane_dim == 32
        && has_q8_buf
        && (2 * h).is_multiple_of(32)
        && (2 * h) / 32 <= scratch.x_q8_scales.len
        && ctrl_down.can_gemv_q8_0_b1();

    if dp4a_b1 {
        hyperconn::fused_dual_rms_norm_interleave_q8_1_offset(
            dev,
            cur,
            cur_off,
            msg,
            msg_off,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            1,
            h,
            eps,
        );
        if !ctrl_down.linear_prequantized_q8_1(dev, &scratch.x_q8_qs, &scratch.x_q8_scales, lc_gate)
        {
            hyperconn::fused_dual_rms_norm_interleave_offset(
                dev, cur, cur_off, msg, msg_off, lc_gcat, 1, h, eps,
            );
            ctrl_down.linear(dev, lc_gcat, lc_gate, &scratch.partial_scratch, 1);
        }
        if let (
            WeightMatrix::Q8_0SoA {
                qs: g_qs,
                scales: g_sc,
                rows: g_rows,
                cols: g_cols,
                qs_row_stride_u32: g_qrs,
                scales_per_row_u32: g_spr,
            },
            WeightMatrix::Q8_0SoA {
                qs: f_qs,
                scales: f_sc,
                rows: f_rows,
                cols: f_cols,
                qs_row_stride_u32: f_qrs,
                scales_per_row_u32: f_spr,
            },
        ) = (ctrl_gain, ctrl_forget)
            && *g_rows == h
            && *f_rows == h
            && *g_cols == cols_rank
            && *f_cols == cols_rank
            && cols_rank <= 1024
            && cols_rank.is_multiple_of(32)
            && *g_qrs == *f_qrs
            && *g_spr == *f_spr
            && g_qs.len.is_multiple_of(4)
            && f_qs.len.is_multiple_of(4)
        {
            gemv::gemv_q8_0_loop_blend_b1(
                dev, g_qs, g_sc, f_qs, f_sc, lc_gate, cur, cur_off, msg, msg_off, out, out_off, h,
                cols_rank, *g_qrs, *g_spr,
            );
            return;
        }
    } else {
        hyperconn::fused_dual_rms_norm_interleave_offset(
            dev, cur, cur_off, msg, msg_off, lc_gcat, batch, h, eps,
        );
        if has_q8_buf && (batch * 2 * h).div_ceil(32) <= scratch.x_q8_scales.len {
            ctrl_down.linear_with_q8_1(
                dev,
                lc_gcat,
                lc_gate,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                batch,
            );
        } else {
            ctrl_down.linear(dev, lc_gcat, lc_gate, &scratch.partial_scratch, batch);
        }
    }

    if ctrl_gain.expects_fwht_input() && ctrl_forget.expects_fwht_input() {
        let needed = batch * cols_rank;
        let rot = if scratch.partial_scratch.len >= needed {
            uma_quant_kernels::fwht_rows_block32(dev, lc_gate, &scratch.partial_scratch, needed);
            None
        } else {
            let b = dev.empty_f32(needed);
            uma_quant_kernels::fwht_rows_block32(dev, lc_gate, &b, needed);
            Some(b)
        };
        let rot_ref = rot.as_ref().unwrap_or(&scratch.partial_scratch);
        ctrl_gain.linear_pre_fwht(dev, rot_ref, lc_gain, &scratch.partial_scratch, batch);
        ctrl_forget.linear_pre_fwht(dev, rot_ref, lc_forget, &scratch.partial_scratch, batch);
    } else if has_q8_buf && (batch * cols_rank).div_ceil(32) <= scratch.x_q8_scales.len {
        ctrl_gain.linear_with_q8_1(
            dev,
            lc_gate,
            lc_gain,
            &scratch.partial_scratch,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            batch,
        );
        if batch == 1 && crate::scratch::use_dp4a_unfused_gemv(dev) && ctrl_gain.can_gemv_q8_0_b1()
        {
            ctrl_forget.linear_with_q8_1_reuse_x(
                dev,
                lc_gate,
                lc_forget,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                batch,
            );
        } else {
            ctrl_forget.linear_with_q8_1(
                dev,
                lc_gate,
                lc_forget,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                batch,
            );
        }
    } else {
        ctrl_gain.linear(dev, lc_gate, lc_gain, &scratch.partial_scratch, batch);
        ctrl_forget.linear(dev, lc_gate, lc_forget, &scratch.partial_scratch, batch);
    }
    hyperconn::loop_gate_blend_offset(
        dev,
        cur,
        cur_off,
        msg,
        msg_off,
        lc_forget,
        lc_gain,
        out,
        out_off,
        batch * h,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_inkling2_packed_moe(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    router: &WeightMatrix,
    bias: Option<&GpuBuffer>,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    d_ff_local: usize,
    ffn_in: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    prequantized_q8: bool,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    let h = cfg.hidden_size;
    let k = cfg.n_experts_used;
    let ink = &cfg.frontier.inkling2;
    let renorm = cfg.frontier.expert_weights_norm && k > 1;
    let scale = cfg.frontier.expert_weights_scale;

    if batch == 1
        && cfg.n_experts * h <= 65_536
        && let WeightMatrix::F32 { buf, .. } = router
    {
        moe::moe_router_gemv_topk_sigmoid_bias_b1(
            dev,
            buf,
            ffn_in,
            bias,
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
            ffn_in,
            &scratch.moe_router_logits,
            &scratch.partial_scratch,
            batch,
        );
        moe::moe_topk_sigmoid_bias(
            dev,
            &scratch.moe_router_logits,
            bias,
            &scratch.q4_moe_top_idx,
            &scratch.q4_moe_top_w,
            batch,
            cfg.n_experts,
            k,
            renorm,
            scale,
        );
    }

    let top_idx_gpu = scratch.q4_moe_top_idx.clone();
    let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
        crate::arch::materialize_active_moe_trio(dev, gate, up, down, &top_idx_gpu, batch * k)?;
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
            h,
            d_ff_local,
            k,
            ink.situ_beta,
            ink.situ_linear_beta,
            2,
        );
        return Ok(());
    }
    if batch == 1
        && crate::arch::packed_moe_supports_b1_blocksum(dev, gate, up, down)
        && h.is_multiple_of(32)
        && d_ff_local.is_multiple_of(32)
        && ffn_in.len.is_multiple_of(4)
        && scratch.x_q8_qs.len >= (h / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= h / 32
        && scratch.x_q8_sums.len >= h / 32
    {
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            dev,
            ffn_in,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            h,
        );
        if crate::arch::try_moe_forward_uma_b1_blocksum(
            dev,
            gate,
            up,
            down,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &scratch.q4_moe_top_idx,
            &scratch.q4_moe_top_w,
            None,
            None,
            out_buf,
            scratch,
            h,
            d_ff_local,
            k,
            ink.situ_beta,
            ink.situ_linear_beta,
            2,
        ) {
            return Ok(());
        }
    }

    let stage1_needs_fwht = gate.expects_fwht_input() || up.expects_fwht_input();
    if stage1_needs_fwht {
        uma_quant_kernels::fwht_rows_block32(dev, ffn_in, &scratch.mm_normed_fwht, batch * h);
    }
    let down_needs_fwht = down.expects_fwht_input();
    if batch >= 2 {
        scratch.ensure_mm_moe_slot_out(dev, batch * k * h);
    }
    let n_slots = batch * k;
    let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
    let tiles_opt = if scratch.mm_moe_tile_meta.len >= max_tiles * 34 {
        Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
    } else {
        None
    };
    let _stage1_built_tiles = false;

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
                h,
                d_ff_local,
                k,
                ink.situ_beta,
                ink.situ_linear_beta,
                2,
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
                qs_row_stride_u32: u_qrs,
                scales_per_row_u32: u_spr,
                ..
            },
        ) => {
            if let PackedMoeProj::Q8_0SoA {
                qs: d_qs,
                scales: d_sc,
                qs_row_stride_u32: d_qrs,
                scales_per_row_u32: d_spr,
                ..
            } = down
                && dev.supports_f16
                && h.is_multiple_of(32)
                && d_ff_local.is_multiple_of(32)
                && *g_qrs == *u_qrs
                && *g_spr == *u_spr
                && g_qs.len.is_multiple_of(4)
                && u_qs.len.is_multiple_of(4)
                && d_qs.len.is_multiple_of(4)
                && g_qrs.is_multiple_of(4)
                && d_qrs.is_multiple_of(4)
                && (batch * h).div_ceil(32) <= scratch.x_q8_scales.len
                && scratch.x_q8_qs.len.is_multiple_of(4)
            {
                if !prequantized_q8 {
                    gemv::quantize_f32_to_q8_1(
                        dev,
                        ffn_in,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                        h,
                    );
                }
                if batch <= 16 {
                    let act_sc_len = batch * k * (d_ff_local / 32);
                    let act_qs_len = (act_sc_len * 8).next_multiple_of(4);
                    if scratch.q4_moe_act_sc.len >= act_sc_len
                        && scratch.q4_moe_act_qs.len >= act_qs_len
                    {
                        moe::moe_forward_q8_0_direct_act(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            d_qs,
                            d_sc,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.q4_moe_top_idx,
                            &scratch.q4_moe_top_w,
                            &scratch.q4_moe_act_qs,
                            &scratch.q4_moe_act_sc,
                            None,
                            out_buf,
                            batch,
                            h,
                            d_ff_local,
                            k,
                            *g_qrs,
                            *g_spr,
                            *d_qrs,
                            *d_spr,
                            2,
                            ink.situ_beta,
                            ink.situ_linear_beta,
                        );
                        return Ok(());
                    }
                } else {
                    scratch.ensure_q8_moe_grouped(dev, batch, cfg.n_experts, k, d_ff_local, h);
                    moe::moe_forward_q8_0_grouped_act(
                        dev,
                        g_qs,
                        g_sc,
                        u_qs,
                        u_sc,
                        d_qs,
                        d_sc,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.q4_moe_top_idx,
                        &scratch.q4_moe_top_w,
                        &scratch.q4_moe_expert_offsets,
                        &scratch.q4_moe_sorted_tok,
                        &scratch.q4_moe_sorted_w,
                        &scratch.q4_moe_slot_to_sorted,
                        &scratch.q4_moe_grouped_x_qs,
                        &scratch.q4_moe_grouped_x_sc,
                        &scratch.q4_moe_act_qs,
                        &scratch.q4_moe_act_sc,
                        &scratch.q4_moe_grouped_out,
                        None,
                        out_buf,
                        batch,
                        cfg.n_experts,
                        h,
                        d_ff_local,
                        k,
                        *g_qrs,
                        *g_spr,
                        *d_qrs,
                        *d_spr,
                        2,
                        ink.situ_beta,
                        ink.situ_linear_beta,
                    );
                    return Ok(());
                }
            }
            moe::moe_stage1_q8_0_soa_f32_situ(
                dev,
                g_qs,
                g_sc,
                u_qs,
                u_sc,
                ffn_in,
                s1_top_idx,
                &scratch.q4_moe_act,
                batch,
                h,
                d_ff_local,
                k,
                *g_qrs,
                *g_spr,
                ink.situ_beta,
                ink.situ_linear_beta,
            );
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
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                h,
                d_ff_local,
                k,
                ink.situ_beta,
                ink.situ_linear_beta,
                2,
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
            moe::moe_stage1_u2_i8_act(
                dev,
                g_b2,
                g_sc,
                u_b2,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                &scratch.q4_moe_act,
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                h,
                d_ff_local,
                k,
                ink.situ_beta,
                ink.situ_linear_beta,
                2,
            );
        }
        _ => {
            return Err(ModelError::Unsupported(
                "unsupported Inkling2 PackedMoeProj gate/up combination".to_owned(),
            ));
        }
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
    match down {
        PackedMoeProj::UProg24 {
            plane_hi: d_hi,
            plane_lo: d_lo,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_uprog24_ex(
                dev,
                d_hi,
                d_lo,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                slot_opt,
                tiles_opt,
                out_buf,
                batch,
                h,
                d_ff_local,
                k,
                false,
            );
        }
        PackedMoeProj::Q8_0SoA {
            qs: d_qs,
            scales: d_sc,
            qs_row_stride_u32,
            scales_per_row_u32,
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
                h,
                d_ff_local,
                k,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            );
        }
        PackedMoeProj::U3Sliced {
            plane_b2: d_b2,
            plane_b1: d_b1,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_u3_sliced(
                dev,
                d_b2,
                d_b1,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                out_buf,
                batch,
                h,
                d_ff_local,
                k,
            );
        }
        PackedMoeProj::U2I8 {
            plane_b2: d_b2,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_u2_i8(
                dev,
                d_b2,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                out_buf,
                batch,
                h,
                d_ff_local,
                k,
            );
        }
        PackedMoeProj::F32 { .. }
        | PackedMoeProj::GgmlRaw { .. }
        | PackedMoeProj::HostSpilled(_) => {
            return Err(ModelError::Unsupported(
                "unsupported Inkling2 PackedMoeProj down format".to_owned(),
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_inkling2_visit(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    layer: &Inkling2LayerWeights,
    visit_idx: usize,
    phys_idx: usize,
    cur_gpu: GpuBuffer,
    blocks: &mut DepthBank,
    bank_slots: &mut Vec<GpuBuffer>,
    messages_opt: Option<&GpuBuffer>,
    loop_ctrl_opt: Option<&Inkling2LoopCtrl>,
    tau_gpu: &GpuBuffer,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    batch: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<GpuBuffer> {
    let h = cfg.hidden_size;
    let npu_prefill = npu.filter(|n| batch > 1 && batch >= n.config.effective_prefill_min_batch());
    let is_tp = dist.is_some_and(|d| d.is_tp());
    let tp_ws = if is_tp { dist.unwrap().world_size() } else { 1 };
    let nh = cfg.n_heads / tp_ws;
    let nkv = cfg.n_kv_heads / tp_ws;
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;
    let ink = &cfg.frontier.inkling2;
    let k_conv = ink.shortconv_kernel.max(2);
    let hist = k_conv - 1;
    let kv_dim = nkv * hd;
    let conv_slot_base = visit_idx * 4;
    let ctrl_rank = loop_ctrl_opt.map_or(1, |lc| lc.ctrl_down[0].rows());

    let (
        depth_mix_out,
        ctrl_out,
        normed_inputs,
        k_raw,
        v_raw,
        k_dyn_buf,
        v_dyn_buf,
        k_conv_out,
        v_conv_out,
        q_clipped,
        k_clipped,
        v_normed,
        r_raw,
        r_clipped,
        sink_logits,
        attn_gate,
        attn_post_out,
        ffn_mixed,
        moe_raw,
        ffn_conv_out,
        lc_gcat,
        lc_gate,
        lc_gain,
        lc_forget,
    ) = {
        let s =
            scratch.ensure_inkling2_visit(dev, batch, h, nh, nkv, hd, ink.n_rel, k_conv, ctrl_rank);
        let ffn_out_slot = if visit_idx.is_multiple_of(2) {
            s.visit_out_a.clone()
        } else {
            s.visit_out_b.clone()
        };
        (
            s.depth_mix_out.clone(),
            s.ctrl_out.clone(),
            [
                s.normed[0].clone(),
                s.normed[1].clone(),
                s.normed[2].clone(),
            ],
            s.k_raw.clone(),
            s.v_raw.clone(),
            s.k_dyn.clone(),
            s.v_dyn.clone(),
            s.k_conv_out.clone(),
            s.v_conv_out.clone(),
            s.q_clipped.clone(),
            s.k_clipped.clone(),
            s.v_normed.clone(),
            s.r_raw.clone(),
            s.r_clipped.clone(),
            s.sink_logits.clone(),
            s.attn_gate.clone(),
            s.attn_post_out.clone(),
            s.ffn_mixed.clone(),
            s.moe_raw.clone(),
            ffn_out_slot,
            s.lc_gcat.clone(),
            s.lc_gate.clone(),
            s.lc_gain.clone(),
            s.lc_forget.clone(),
        )
    };

    let mut inp_bufs: [GpuBuffer; 3] = if let Some(res_q) = &layer.attn_res_query {
        let n_q = if layer.is_swa { 1 } else { 3 };
        blocks.mix_into(dev, &cur_gpu, res_q, n_q, batch, h, eps, &depth_mix_out);
        [
            depth_mix_out.clone(),
            depth_mix_out.clone(),
            depth_mix_out.clone(),
        ]
    } else {
        [cur_gpu.clone(), cur_gpu.clone(), cur_gpu.clone()]
    };
    let mut inp_offs: [usize; 3] = if layer.attn_res_query.is_some() && !layer.is_swa {
        [0, batch * h, 2 * batch * h]
    } else {
        [0, 0, 0]
    };

    if let (Some(msgs), Some(lc)) = (messages_opt, loop_ctrl_opt) {
        for j in 0..3 {
            let out_off = j * batch * h;
            gpu_loop_control_into(
                dev,
                &inp_bufs[j],
                inp_offs[j],
                msgs,
                out_off,
                &lc.ctrl_down[j],
                &lc.ctrl_gain[j],
                &lc.ctrl_forget[j],
                &ctrl_out,
                out_off,
                batch,
                h,
                eps,
                &lc_gcat,
                &lc_gate,
                &lc_gain,
                &lc_forget,
                scratch,
            );
            inp_bufs[j] = ctrl_out.clone();
            inp_offs[j] = out_off;
        }
    }

    // Fused RMSNorm (+ Q8_1 quantization on decode b=1 / eligible dp4a GEMV) and Q/K/V/QKV-Gate
    let shared_swa_norm = layer.is_swa && messages_opt.is_none();
    let same_qkv_in = shared_swa_norm;
    let (k_in_idx, v_in_idx) = if same_qkv_in {
        (0usize, 0usize)
    } else {
        (1usize, 2usize)
    };
    let can_rms_q8 = h.is_multiple_of(32)
        && scratch.x_q8_qs.len.is_multiple_of(4)
        && (batch * h) / 32 <= scratch.x_q8_scales.len;
    let can_dp4a_b1 = batch == 1
        && can_rms_q8
        && crate::scratch::use_dp4a_unfused_gemv(dev)
        && dev.supports_f16
        && !layer.wq.expects_fwht_input()
        && !layer.wk.expects_fwht_input()
        && !layer.wv.expects_fwht_input()
        && !layer.wqkv_gate.expects_fwht_input();

    let q_norm_w = if layer.is_swa {
        layer.attn_norm.as_ref().unwrap()
    } else {
        layer.attn_q_inp_norm.as_ref().unwrap()
    };

    let mut gate_done = false;
    let (has_k_dyn, has_v_dyn, n0_fwht_q8_ready, n0_rot_buf) = if can_dp4a_b1
        && layer.wq.can_gemv_q8_0_b1()
    {
        norm::rms_norm_to_q8_1_offset(
            dev,
            &inp_bufs[0],
            inp_offs[0],
            q_norm_w,
            Some(&normed_inputs[0]),
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            1,
            h,
            eps,
        );
        layer
            .wq
            .linear_prequantized_q8_1(dev, &scratch.x_q8_qs, &scratch.x_q8_scales, &scratch.q);
        if layer.wqkv_gate.can_gemv_q8_0_b1() {
            layer.wqkv_gate.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &attn_gate,
            );
            gate_done = true;
        }
        if same_qkv_in {
            if !layer.wk.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &k_raw,
            ) {
                layer.wk.linear_with_q8_1_reuse_x(
                    dev,
                    &normed_inputs[0],
                    &k_raw,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                );
            }
            if !layer.wv.linear_prequantized_q8_1(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &v_raw,
            ) {
                layer.wv.linear_with_q8_1_reuse_x(
                    dev,
                    &normed_inputs[0],
                    &v_raw,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                );
            }
        } else {
            let k_nw = if layer.is_swa {
                layer.attn_norm.as_ref().unwrap()
            } else {
                layer.attn_k_inp_norm.as_ref().unwrap()
            };
            let k_need_f32 = layer.attn_k_conv_proj.is_some() || !layer.wk.can_gemv_q8_0_b1();
            if layer.wk.can_gemv_q8_0_b1() {
                norm::rms_norm_to_q8_1_offset(
                    dev,
                    &inp_bufs[1],
                    inp_offs[1],
                    k_nw,
                    if k_need_f32 {
                        Some(&normed_inputs[1])
                    } else {
                        None
                    },
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                    h,
                    eps,
                );
                layer.wk.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &k_raw,
                );
            } else {
                norm::rms_norm_to_q8_1_offset(
                    dev,
                    &inp_bufs[1],
                    inp_offs[1],
                    k_nw,
                    Some(&normed_inputs[1]),
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                    h,
                    eps,
                );
                layer
                    .wk
                    .linear(dev, &normed_inputs[1], &k_raw, &scratch.partial_scratch, 1);
            }

            let v_nw = if layer.is_swa {
                layer.attn_norm.as_ref().unwrap()
            } else {
                layer.attn_v_inp_norm.as_ref().unwrap()
            };
            let v_need_f32 = layer.attn_v_conv_proj.is_some() || !layer.wv.can_gemv_q8_0_b1();
            if layer.wv.can_gemv_q8_0_b1() {
                norm::rms_norm_to_q8_1_offset(
                    dev,
                    &inp_bufs[2],
                    inp_offs[2],
                    v_nw,
                    if v_need_f32 {
                        Some(&normed_inputs[2])
                    } else {
                        None
                    },
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                    h,
                    eps,
                );
                layer.wv.linear_prequantized_q8_1(
                    dev,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &v_raw,
                );
            } else {
                norm::rms_norm_to_q8_1_offset(
                    dev,
                    &inp_bufs[2],
                    inp_offs[2],
                    v_nw,
                    Some(&normed_inputs[2]),
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    1,
                    h,
                    eps,
                );
                layer
                    .wv
                    .linear(dev, &normed_inputs[2], &v_raw, &scratch.partial_scratch, 1);
            }
        }
        let kd = if let Some(kp) = &layer.attn_k_conv_proj {
            kp.linear(
                dev,
                &normed_inputs[k_in_idx],
                &k_dyn_buf,
                &scratch.partial_scratch,
                1,
            );
            true
        } else {
            false
        };
        let vd = if let Some(vp) = &layer.attn_v_conv_proj {
            vp.linear(
                dev,
                &normed_inputs[v_in_idx],
                &v_dyn_buf,
                &scratch.partial_scratch,
                1,
            );
            true
        } else {
            false
        };
        (kd, vd, false, None)
    } else {
        let src0 = if inp_offs[0] == 0 {
            &inp_bufs[0]
        } else {
            copy_slice(dev, &inp_bufs[0], &moe_raw, inp_offs[0], 0, batch * h);
            &moe_raw
        };
        norm::rms_norm(dev, src0, q_norm_w, &normed_inputs[0], batch, h, eps);
        if !same_qkv_in {
            let k_nw = if layer.is_swa {
                layer.attn_norm.as_ref().unwrap()
            } else {
                layer.attn_k_inp_norm.as_ref().unwrap()
            };
            let v_nw = if layer.is_swa {
                layer.attn_norm.as_ref().unwrap()
            } else {
                layer.attn_v_inp_norm.as_ref().unwrap()
            };
            let src1 = if inp_offs[1] == 0 {
                &inp_bufs[1]
            } else {
                copy_slice(dev, &inp_bufs[1], &moe_raw, inp_offs[1], 0, batch * h);
                &moe_raw
            };
            norm::rms_norm(dev, src1, k_nw, &normed_inputs[1], batch, h, eps);
            let src2 = if inp_offs[2] == 0 {
                &inp_bufs[2]
            } else {
                copy_slice(dev, &inp_bufs[2], &moe_raw, inp_offs[2], 0, batch * h);
                &moe_raw
            };
            norm::rms_norm(dev, src2, v_nw, &normed_inputs[2], batch, h, eps);
        }

        let n0_fwht_q8_ready = if batch == 1
            && h.is_multiple_of(32)
            && scratch.x_q8_qs.len >= (h / 4).next_multiple_of(4)
            && scratch.x_q8_scales.len >= h / 32
            && scratch.x_q8_sums.len >= h / 32
            && (layer.wq.supports_fwht_q8_1_dp4a(dev)
                || layer.attn_rel.supports_fwht_q8_1_dp4a(dev)
                || layer.attn_sink_proj.supports_fwht_q8_1_dp4a(dev)
                || layer.wqkv_gate.supports_fwht_q8_1_dp4a(dev)
                || (shared_swa_norm
                    && (layer.wk.supports_fwht_q8_1_dp4a(dev)
                        || layer.wv.supports_fwht_q8_1_dp4a(dev))))
        {
            uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
                dev,
                &normed_inputs[0],
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                h,
            );
            true
        } else {
            false
        };
        let share_n0_fwht = [
            &layer.wq,
            &layer.attn_rel,
            &layer.attn_sink_proj,
            &layer.wqkv_gate,
        ]
        .into_iter()
        .any(|m| m.expects_fwht_input() && !(n0_fwht_q8_ready && m.supports_fwht_q8_1_dp4a(dev)))
            || (shared_swa_norm
                && [&layer.wk, &layer.wv].into_iter().any(|m| {
                    m.expects_fwht_input() && !(n0_fwht_q8_ready && m.supports_fwht_q8_1_dp4a(dev))
                }));
        let n0_rot_buf = if share_n0_fwht {
            let needed = batch * h;
            let b = dev.empty_f32(needed);
            uma_quant_kernels::fwht_rows_block32(dev, &normed_inputs[0], &b, needed);
            Some(b)
        } else {
            None
        };

        // Q, K+ShortConv, V+ShortConv
        if n0_fwht_q8_ready
            && layer.wq.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &scratch.q,
            )
        {
        } else if let Some(n0) = &n0_rot_buf
            && layer.wq.expects_fwht_input()
        {
            layer
                .wq
                .linear_pre_fwht(dev, n0, &scratch.q, &scratch.partial_scratch, batch);
        } else {
            layer.wq.linear_maybe_npu(
                dev,
                npu_prefill,
                &normed_inputs[0],
                &scratch.q,
                &scratch.partial_scratch,
                batch,
            );
        }
        let kd = if let Some(kp) = &layer.attn_k_conv_proj {
            if batch == 1
                && layer.wk.supports_fwht_q8_1_dp4a(dev)
                && kp.supports_fwht_q8_1_dp4a(dev)
            {
                layer.wk.linear_with_q8_1_blocksum(
                    dev,
                    &normed_inputs[k_in_idx],
                    &k_raw,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    1,
                );
                kp.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &normed_inputs[k_in_idx],
                    &k_dyn_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    1,
                );
            } else if layer.wk.expects_fwht_input() && kp.expects_fwht_input() {
                let needed = batch * h;
                let n1 = if scratch.partial_scratch.len >= needed {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &normed_inputs[k_in_idx],
                        &scratch.partial_scratch,
                        needed,
                    );
                    None
                } else {
                    let b1 = dev.empty_f32(needed);
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &normed_inputs[k_in_idx],
                        &b1,
                        needed,
                    );
                    Some(b1)
                };
                let n1_ref = n1.as_ref().unwrap_or(&scratch.partial_scratch);
                layer
                    .wk
                    .linear_pre_fwht(dev, n1_ref, &k_raw, &scratch.partial_scratch, batch);
                kp.linear_pre_fwht(dev, n1_ref, &k_dyn_buf, &scratch.partial_scratch, batch);
            } else {
                layer.wk.linear_maybe_npu(
                    dev,
                    npu_prefill,
                    &normed_inputs[k_in_idx],
                    &k_raw,
                    &scratch.partial_scratch,
                    batch,
                );
                kp.linear(
                    dev,
                    &normed_inputs[k_in_idx],
                    &k_dyn_buf,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            true
        } else if shared_swa_norm
            && n0_fwht_q8_ready
            && layer.wk.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &k_raw,
            )
        {
            false
        } else if shared_swa_norm
            && let Some(n0) = &n0_rot_buf
            && layer.wk.expects_fwht_input()
        {
            layer
                .wk
                .linear_pre_fwht(dev, n0, &k_raw, &scratch.partial_scratch, batch);
            false
        } else if batch == 1 && layer.wk.supports_fwht_q8_1_dp4a(dev) {
            layer.wk.linear_with_q8_1_blocksum(
                dev,
                &normed_inputs[k_in_idx],
                &k_raw,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                1,
            );
            false
        } else {
            layer.wk.linear_maybe_npu(
                dev,
                npu_prefill,
                &normed_inputs[k_in_idx],
                &k_raw,
                &scratch.partial_scratch,
                batch,
            );
            false
        };
        let vd = if let Some(vp) = &layer.attn_v_conv_proj {
            if batch == 1
                && layer.wv.supports_fwht_q8_1_dp4a(dev)
                && vp.supports_fwht_q8_1_dp4a(dev)
            {
                layer.wv.linear_with_q8_1_blocksum(
                    dev,
                    &normed_inputs[v_in_idx],
                    &v_raw,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    1,
                );
                vp.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &normed_inputs[v_in_idx],
                    &v_dyn_buf,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    1,
                );
            } else if layer.wv.expects_fwht_input() && vp.expects_fwht_input() {
                let needed = batch * h;
                let n2 = if scratch.partial_scratch.len >= needed {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &normed_inputs[v_in_idx],
                        &scratch.partial_scratch,
                        needed,
                    );
                    None
                } else {
                    let b2 = dev.empty_f32(needed);
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &normed_inputs[v_in_idx],
                        &b2,
                        needed,
                    );
                    Some(b2)
                };
                let n2_ref = n2.as_ref().unwrap_or(&scratch.partial_scratch);
                layer
                    .wv
                    .linear_pre_fwht(dev, n2_ref, &v_raw, &scratch.partial_scratch, batch);
                vp.linear_pre_fwht(dev, n2_ref, &v_dyn_buf, &scratch.partial_scratch, batch);
            } else {
                layer.wv.linear_maybe_npu(
                    dev,
                    npu_prefill,
                    &normed_inputs[v_in_idx],
                    &v_raw,
                    &scratch.partial_scratch,
                    batch,
                );
                vp.linear(
                    dev,
                    &normed_inputs[v_in_idx],
                    &v_dyn_buf,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            true
        } else if shared_swa_norm
            && n0_fwht_q8_ready
            && layer.wv.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &v_raw,
            )
        {
            false
        } else if shared_swa_norm
            && let Some(n0) = &n0_rot_buf
            && layer.wv.expects_fwht_input()
        {
            layer
                .wv
                .linear_pre_fwht(dev, n0, &v_raw, &scratch.partial_scratch, batch);
            false
        } else if batch == 1 && layer.wv.supports_fwht_q8_1_dp4a(dev) {
            layer.wv.linear_with_q8_1_blocksum(
                dev,
                &normed_inputs[v_in_idx],
                &v_raw,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                1,
            );
            false
        } else {
            layer.wv.linear_maybe_npu(
                dev,
                npu_prefill,
                &normed_inputs[v_in_idx],
                &v_raw,
                &scratch.partial_scratch,
                batch,
            );
            false
        };
        (kd, vd, n0_fwht_q8_ready, n0_rot_buf)
    };
    let k_dyn = has_k_dyn.then_some(&k_dyn_buf);
    let v_dyn = has_v_dyn.then_some(&v_dyn_buf);

    let k_state = seq
        .conv_states
        .entry(conv_slot_base)
        .or_insert_with(|| dev.zeros_f32(hist * kv_dim))
        .clone();
    let v_state = seq
        .conv_states
        .entry(conv_slot_base + 1)
        .or_insert_with(|| dev.zeros_f32(hist * kv_dim))
        .clone();
    let k_res_scale = 1.0 / (((if k_dyn.is_some() { 2 } else { 1 }) * k_conv + 1) as f32).sqrt();
    let v_res_scale = 1.0 / (((if v_dyn.is_some() { 2 } else { 1 }) * k_conv + 1) as f32).sqrt();
    shortconv::causal_shortconv(
        dev,
        &k_raw,
        &k_state,
        &layer.attn_k_conv,
        k_dyn,
        &k_conv_out,
        batch,
        nkv,
        hd,
        k_conv,
        true,
        k_res_scale,
    );
    shortconv::causal_shortconv(
        dev,
        &v_raw,
        &v_state,
        &layer.attn_v_conv,
        v_dyn,
        &v_conv_out,
        batch,
        nkv,
        hd,
        k_conv,
        true,
        v_res_scale,
    );

    // L2-clip Q, K, R (with fused tau scale for full-attention layers); weightless V-RMSNorm
    let tau_opt = if !layer.is_swa { Some(tau_gpu) } else { None };
    norm::l2_clip_rows_tau(
        dev,
        &scratch.q,
        layer.attn_q_clip.as_ref(),
        tau_opt,
        &q_clipped,
        batch * nh,
        hd,
        nh,
        ink.q_clip,
        eps,
    );
    norm::l2_clip_rows(
        dev,
        &k_conv_out,
        None,
        &k_clipped,
        batch * nkv,
        hd,
        ink.k_clip,
        eps,
    );
    norm::rms_norm_no_weight(dev, &v_conv_out, &v_normed, batch * nkv, hd, eps);

    if n0_fwht_q8_ready
        && layer.attn_rel.linear_prequantized_fwht_q8_1_blocksum(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &r_raw,
        )
    {
    } else if let Some(n0) = &n0_rot_buf
        && layer.attn_rel.expects_fwht_input()
    {
        layer
            .attn_rel
            .linear_pre_fwht(dev, n0, &r_raw, &scratch.partial_scratch, batch);
    } else {
        layer.attn_rel.linear(
            dev,
            &normed_inputs[0],
            &r_raw,
            &scratch.partial_scratch,
            batch,
        );
    }
    norm::l2_clip_rows_tau(
        dev,
        &r_raw,
        layer.attn_rel_clip.as_ref(),
        tau_opt,
        &r_clipped,
        batch * nh,
        ink.n_rel,
        nh,
        ink.rel_clip,
        eps,
    );

    rope::kv_write_only(
        dev,
        &k_clipped,
        &v_normed,
        &seq.gpu_table,
        &kv.k_layers[visit_idx],
        &kv.v_layers[visit_idx],
        start_pos,
        batch,
        nkv,
        hd,
        kv.config.block_size,
        kv.layer_row_strides[visit_idx],
        kv.config.dtype.is_q8(),
    );

    if n0_fwht_q8_ready
        && layer.attn_sink_proj.linear_prequantized_fwht_q8_1_blocksum(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &sink_logits,
        )
    {
    } else if let Some(n0) = &n0_rot_buf
        && layer.attn_sink_proj.expects_fwht_input()
    {
        layer.attn_sink_proj.linear_pre_fwht(
            dev,
            n0,
            &sink_logits,
            &scratch.partial_scratch,
            batch,
        );
    } else {
        layer.attn_sink_proj.linear(
            dev,
            &normed_inputs[0],
            &sink_logits,
            &scratch.partial_scratch,
            batch,
        );
    }

    let win = if layer.is_swa {
        cfg.frontier.sliding_window
    } else {
        0
    };
    let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
    attention::relpos_flash_attention_with_split(
        dev,
        &q_clipped,
        &r_clipped,
        &layer.attn_rel_bias,
        &sink_logits,
        &seq.gpu_table,
        &kv.k_layers[visit_idx],
        &kv.v_layers[visit_idx],
        &scratch.attn_out,
        Some(&scratch.attn_split_out),
        start_pos,
        batch,
        nh,
        nkv,
        hd,
        ink.n_rel,
        ink.rel_extent,
        kv.config.block_size,
        kv.layer_row_strides[visit_idx],
        win,
        attn_scale,
        kv.config.dtype.is_q8(),
    );

    if !gate_done {
        if n0_fwht_q8_ready
            && layer.wqkv_gate.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                &attn_gate,
            )
        {
        } else if let Some(n0) = &n0_rot_buf
            && layer.wqkv_gate.expects_fwht_input()
        {
            layer
                .wqkv_gate
                .linear_pre_fwht(dev, n0, &attn_gate, &scratch.partial_scratch, batch);
        } else {
            layer.wqkv_gate.linear_maybe_npu(
                dev,
                npu_prefill,
                &normed_inputs[0],
                &attn_gate,
                &scratch.partial_scratch,
                batch,
            );
        }
    }
    if batch == 1
        && layer.wo.can_gemv_q8_0_b1()
        && crate::scratch::use_dp4a_unfused_gemv(dev)
        && dev.supports_f16
        && (nh * hd).is_multiple_of(32)
        && (nh * hd) / 32 <= scratch.x_q8_scales.len
        && scratch.x_q8_qs.len.is_multiple_of(4)
    {
        activation::sigmoid_mul_q8_1(
            dev,
            &scratch.attn_out,
            &attn_gate,
            None,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            1,
            nh * hd,
        );
        if !layer.wo.linear_prequantized_q8_1(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x,
        ) {
            activation::sigmoid_mul(
                dev,
                &scratch.attn_out,
                &attn_gate,
                &scratch.attn_out,
                nh * hd,
            );
            layer.wo.linear_with_q8_1(
                dev,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                1,
            );
        }
    } else {
        activation::sigmoid_mul(
            dev,
            &scratch.attn_out,
            &attn_gate,
            &scratch.attn_out,
            batch * nh * hd,
        );
        if batch == 1 && layer.wo.supports_fwht_q8_1_dp4a(dev) {
            layer.wo.linear_with_q8_1_blocksum(
                dev,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                1,
            );
        } else {
            layer.wo.linear_maybe_npu(
                dev,
                npu_prefill,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                batch,
            );
        }
    }
    if let Some(d) = dist
        && d.is_tp()
    {
        let x_buf = scratch.x.clone();
        dist_tp_allreduce_gpu_inplace(dev, &*d.comm, &x_buf, scratch, batch * h)?;
    }

    let post_state = seq
        .conv_states
        .entry(conv_slot_base + 2)
        .or_insert_with(|| dev.zeros_f32(hist * h))
        .clone();
    let post_scale = 1.0 / ((k_conv + 1) as f32).sqrt();
    shortconv::causal_shortconv(
        dev,
        &scratch.x,
        &post_state,
        &layer.attn_post_conv,
        None,
        &attn_post_out,
        batch,
        1,
        h,
        k_conv,
        true,
        post_scale,
    );

    if phys_idx.is_multiple_of(ink.attn_res_block_size.max(1)) {
        blocks.push_into_slot(dev, &cur_gpu, batch * h, bank_slots);
    } else {
        add_inplace(dev, &attn_post_out, &cur_gpu, batch * h);
    }

    // FFN Block Attention Residual + Optional Loop Control + SiTU MoE + Post ShortConv (100% GPU)
    let ffn_inp = attn_post_out;
    blocks.mix_into(
        dev,
        &ffn_inp,
        &layer.ffn_res_query,
        1,
        batch,
        h,
        eps,
        &ffn_mixed,
    );
    let (ffn_ctrl_buf, ffn_ctrl_off) = if let (Some(msgs), Some(lc)) = (messages_opt, loop_ctrl_opt)
    {
        let off3 = 3 * batch * h;
        gpu_loop_control_into(
            dev,
            &ffn_mixed,
            0,
            msgs,
            off3,
            &lc.ctrl_down[3],
            &lc.ctrl_gain[3],
            &lc.ctrl_forget[3],
            &ctrl_out,
            off3,
            batch,
            h,
            eps,
            &lc_gcat,
            &lc_gate,
            &lc_gain,
            &lc_forget,
            scratch,
        );
        (&ctrl_out, off3)
    } else {
        (&ffn_mixed, 0)
    };
    let prequantized_moe_q8 = if can_rms_q8 {
        norm::rms_norm_to_q8_1_offset(
            dev,
            ffn_ctrl_buf,
            ffn_ctrl_off,
            &layer.ffn_norm,
            Some(&scratch.normed),
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            batch,
            h,
            eps,
        );
        true
    } else {
        let src_f = if ffn_ctrl_off == 0 {
            ffn_ctrl_buf
        } else {
            copy_slice(dev, ffn_ctrl_buf, &moe_raw, ffn_ctrl_off, 0, batch * h);
            &moe_raw
        };
        norm::rms_norm(dev, src_f, &layer.ffn_norm, &scratch.normed, batch, h, eps);
        false
    };
    let ffn_in = scratch.normed.clone();
    match &layer.ffn {
        Inkling2FfnWeights::Frontier(f) => {
            crate::arch::gpu_forward_ffn(dev, cfg, f, &ffn_in, None, &moe_raw, batch, scratch)?;
        }
        Inkling2FfnWeights::PackedMoe {
            router,
            bias,
            gate,
            up,
            down,
            d_ff,
        } => {
            gpu_forward_inkling2_packed_moe(
                dev,
                cfg,
                router,
                bias.as_ref(),
                gate,
                up,
                down,
                *d_ff,
                &ffn_in,
                &moe_raw,
                batch,
                prequantized_moe_q8,
                scratch,
            )?;
        }
    }
    if let Some(d) = dist
        && d.is_tp()
    {
        dist_tp_allreduce_gpu_inplace(dev, &*d.comm, &moe_raw, scratch, batch * h)?;
    }

    let ffn_state = seq
        .conv_states
        .entry(conv_slot_base + 3)
        .or_insert_with(|| dev.zeros_f32(hist * h))
        .clone();
    shortconv::causal_shortconv(
        dev,
        &moe_raw,
        &ffn_state,
        &layer.ffn_post_conv,
        None,
        &ffn_conv_out,
        batch,
        1,
        h,
        k_conv,
        true,
        post_scale,
    );
    add_inplace(dev, &ffn_conv_out, &ffn_inp, batch * h);
    Ok(ffn_conv_out)
}
