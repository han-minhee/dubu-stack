use super::*;

use crate::models::arch::linear_blocksum;
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, GpuBuffer, hyperconn, norm};

pub(in crate::models::arch::deepseek41) fn gpu_mhc_mixes_into(
    dev: &Device,
    streams: &GpuBuffer,
    mhc: &DeepSeekMhcWeights,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    hc_eps: f32,
    sinkhorn_iters: usize,
    scratch: &mut ExecutionScratch,
    pre: &GpuBuffer,
    post: &GpuBuffer,
    comb: &GpuBuffer,
) {
    let mix_dim = (2 + hc) * hc;
    let hc_dim = hc * h;
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q4_ba, batch * mix_dim);
    let raw = scratch.q4_ba.clone();
    if batch == 1
        && hc_dim.is_multiple_of(32)
        && mhc.fn_w.supports_fwht_q8_1_dp4a(dev)
        && dev.plane_size_min >= 32
    {
        scratch.ensure_x_q8_1(dev, 1, hc_dim);
        norm::rms_norm_no_weight_fwht_q8_1_blocksum(
            dev,
            streams,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            1,
            hc_dim,
            eps,
        );
        if mhc.fn_w.linear_prequantized_fwht_q8_1_blocksum(
            dev,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &raw,
        ) {
            hyperconn::dsv41_mhc_split_sinkhorn(
                dev,
                &raw,
                &mhc.scale,
                &mhc.base,
                pre,
                post,
                comb,
                batch,
                hc,
                hc_eps,
                sinkhorn_iters,
            );
            return;
        }
    }
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.normed, batch * hc_dim);
    let flat_norm = scratch.normed.clone();
    norm::rms_norm_no_weight(dev, streams, &flat_norm, batch, hc_dim, eps);
    linear_blocksum(dev, scratch, &mhc.fn_w, &flat_norm, &raw, batch);
    hyperconn::dsv41_mhc_split_sinkhorn(
        dev,
        &raw,
        &mhc.scale,
        &mhc.base,
        pre,
        post,
        comb,
        batch,
        hc,
        hc_eps,
        sinkhorn_iters,
    );
}
