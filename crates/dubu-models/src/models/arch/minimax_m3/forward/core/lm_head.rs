use super::super::super::*;
use crate::models::arch::copy_slice;
use crate::models::config::Result;
use crate::models::dist::DistContext;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer, norm, quant};
use dubu_kv::kv::SequenceKv;
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_minimax_m3_pp_send_or_lm_head(
    dev: &Device,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    seq: &mut SequenceKv,
    start_pos: usize,
    total_tokens: usize,
    batch: usize,
    h: usize,
    eps: f32,
    verify_k: usize,
    run_lm_head: bool,
    prev_ffn_peer_bf16: bool,
    is_pp: bool,
    rank: usize,
    world_size: usize,
    dist: Option<&DistContext>,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut MiniMaxM3DecodeProfile>,
    scoped: &mut Option<&mut crate::models::scope::ScopedRunControl<'_>>,
    t_total: Instant,
    launch_start: u64,
    comm_bytes_start: u64,
) -> Result<bool> {
    // Pipeline Parallel handoff for non-final stages
    if is_pp && rank + 1 < world_size {
        if prev_ffn_peer_bf16 {
            quant::add_residual_comm_bf16_u32(
                dev,
                &scratch.residual,
                &scratch.mm_comm_buf,
                &scratch.mm_comm_bf16_rx,
                batch * h,
            );
        }
        let d = dist.unwrap();
        let res_buf = scratch.residual.clone();
        crate::models::arch::dist_pp_send_residual(
            dev,
            &*d.comm,
            rank + 1,
            0x4D4D_0001,
            &res_buf,
            scratch,
            batch * h,
        )?;
        seq.seq_len = total_tokens;
        seq.token_history.truncate(start_pos);
        seq.token_history.extend_from_slice(tokens);
        if let Some(p) = profile {
            let _ = dev.sync();
            p.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
            p.kernel_launches = dev.launch_count().saturating_sub(launch_start);
            let comm_now = d.comm.stats();
            p.comm_bytes = (comm_now.tx_bytes + comm_now.rx_bytes).saturating_sub(comm_bytes_start);
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
            sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launch_start);
        }
        return Ok(true);
    }

    // Final RMSNorm + LM Head -> `scratch.logits` (lm_batch==1) or `scratch.verify_logits` (lm_batch>1)
    if run_lm_head {
        let t_lm = Instant::now();
        let lm_batch = if verify_k > 0 { verify_k.min(batch) } else { 1 };
        if prev_ffn_peer_bf16 {
            if batch == 1 {
                norm::fused_add_comm_bf16_rms_norm(
                    dev,
                    &scratch.residual,
                    &scratch.mm_comm_buf,
                    &scratch.mm_comm_bf16_rx,
                    output_norm,
                    &scratch.normed,
                    1,
                    h,
                    eps,
                );
            } else {
                quant::add_residual_comm_bf16_u32(
                    dev,
                    &scratch.residual,
                    &scratch.mm_comm_buf,
                    &scratch.mm_comm_bf16_rx,
                    batch * h,
                );
                let norm_src = if lm_batch == batch {
                    &scratch.residual
                } else {
                    copy_slice(
                        dev,
                        &scratch.residual,
                        &scratch.x,
                        (batch - lm_batch) * h,
                        0,
                        lm_batch * h,
                    );
                    &scratch.x
                };
                norm::rms_norm(
                    dev,
                    norm_src,
                    output_norm,
                    &scratch.normed,
                    lm_batch,
                    h,
                    eps,
                );
            }
        } else if batch == lm_batch {
            norm::rms_norm(
                dev,
                &scratch.residual,
                output_norm,
                &scratch.normed,
                lm_batch,
                h,
                eps,
            );
        } else {
            copy_slice(
                dev,
                &scratch.residual,
                &scratch.x,
                (batch - lm_batch) * h,
                0,
                lm_batch * h,
            );
            norm::rms_norm(
                dev,
                &scratch.x,
                output_norm,
                &scratch.normed,
                lm_batch,
                h,
                eps,
            );
        }
        let logits_dst = if lm_batch > 1 {
            scratch.ensure_verify_logits(dev, lm_batch, output_head.rows());
            &scratch.verify_logits
        } else {
            &scratch.logits
        };
        if output_head.supports_fwht_q8_1_dp4a(dev) && h.is_multiple_of(32) {
            scratch.ensure_x_q8_1(dev, lm_batch, h);
            output_head.linear_with_q8_1_blocksum(
                dev,
                &scratch.normed,
                if lm_batch > 1 {
                    &scratch.verify_logits
                } else {
                    &scratch.logits
                },
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                lm_batch,
            );
        } else {
            output_head.linear(
                dev,
                &scratch.normed,
                logits_dst,
                &scratch.partial_scratch,
                lm_batch,
            );
        }
        if let Some(p) = profile {
            let _ = dev.sync();
            p.lm_head_ms += t_lm.elapsed().as_secs_f64() * 1e3;
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += output_head.gpu_bytes();
        }
    } else if prev_ffn_peer_bf16 {
        quant::add_residual_comm_bf16_u32(
            dev,
            &scratch.residual,
            &scratch.mm_comm_buf,
            &scratch.mm_comm_bf16_rx,
            batch * h,
        );
    }

    Ok(false)
}
