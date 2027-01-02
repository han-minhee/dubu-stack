use super::super::super::*;
use crate::models::arch::copy_slice;
use crate::models::config::Result;
use crate::models::dist::DistContext;
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::{ExecutionScratch, WeightMatrix};
use dubu_kernels::kernels::{Device, GpuBuffer, activation, norm};
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gemma4_lm_head(
    dev: &Device,
    cfg: &crate::models::config::ModelConfig,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    cur_batch: usize,
    h: usize,
    eps: f32,
    verify_k: usize,
    local_vocab: usize,
    run_lm_head: bool,
    pre_normed_ready: bool,
    pre_q8_1_ready: bool,
    _tp_dist: Option<&DistContext>,
    scratch: &mut ExecutionScratch,
    scoped: &mut Option<&mut ScopedRunControl<'_>>,
    seq: &mut dubu_kv::kv::SequenceKv,
    tokens: &[u32],
    start_pos: usize,
    batch: usize,
    batched_decode: Option<&super::super::BatchedDecodeInfo<'_>>,
    sync_prof: bool,
    t_total: Instant,
    launches_start: u64,
) -> Result<()> {
    if run_lm_head {
        let t_lm = Instant::now();
        if verify_k == 1 {
            let mut lm_fwht_q8_1_ready = false;
            if cur_batch == 1 {
                if !pre_normed_ready && !pre_q8_1_ready {
                    lm_fwht_q8_1_ready = rms_norm_or_fwht_q8_1_blocksum(
                        dev,
                        scratch,
                        &scratch.residual,
                        output_norm,
                        1,
                        h,
                        eps,
                        output_head.supports_fwht_q8_1_dp4a(dev),
                    );
                }
            } else {
                copy_slice(
                    dev,
                    &scratch.residual,
                    &scratch.x,
                    (cur_batch - 1) * h,
                    0,
                    h,
                );
                lm_fwht_q8_1_ready = rms_norm_or_fwht_q8_1_blocksum(
                    dev,
                    scratch,
                    &scratch.x,
                    output_norm,
                    1,
                    h,
                    eps,
                    output_head.supports_fwht_q8_1_dp4a(dev),
                );
            }
            if !(cur_batch == 1
                && ((lm_fwht_q8_1_ready
                    && output_head.linear_prequantized_fwht_q8_1_blocksum(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        &scratch.logits,
                    ))
                    || (pre_q8_1_ready
                        && output_head.linear_prequantized_q8_1(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.logits,
                        ))))
            {
                output_head.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.logits,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    1,
                );
            }
            if cfg.frontier.final_logit_softcap > 0.0 {
                activation::softcap_tanh(
                    dev,
                    &scratch.logits,
                    local_vocab,
                    cfg.frontier.final_logit_softcap,
                );
            }
        } else {
            if cur_batch == verify_k {
                norm::rms_norm(
                    dev,
                    &scratch.residual,
                    output_norm,
                    &scratch.normed,
                    verify_k,
                    h,
                    eps,
                );
            } else {
                copy_slice(
                    dev,
                    &scratch.residual,
                    &scratch.x,
                    (cur_batch - verify_k) * h,
                    0,
                    verify_k * h,
                );
                norm::rms_norm(
                    dev,
                    &scratch.x,
                    output_norm,
                    &scratch.normed,
                    verify_k,
                    h,
                    eps,
                );
            }
            scratch.ensure_verify_logits(dev, verify_k, local_vocab);
            output_head.linear_with_q8_1(
                dev,
                &scratch.normed,
                &scratch.verify_logits,
                &scratch.partial_scratch,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                &scratch.x_q8_sums,
                verify_k,
            );
            if cfg.frontier.final_logit_softcap > 0.0 {
                activation::softcap_tanh(
                    dev,
                    &scratch.verify_logits,
                    verify_k * local_vocab,
                    cfg.frontier.final_logit_softcap,
                );
            }
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += output_head.gpu_bytes();
            if sync_prof {
                let _ = dev.sync();
                sc.profile.lm_head_ms = t_lm.elapsed().as_secs_f64() * 1000.0;
            }
        }
    }

    if let Some(sc) = scoped.as_mut() {
        if sync_prof {
            let _ = dev.sync();
        }
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_start);
    }

    if batched_decode.is_none() {
        seq.seq_len = start_pos + batch;
        seq.token_history.extend_from_slice(tokens);
    }
    Ok(())
}
