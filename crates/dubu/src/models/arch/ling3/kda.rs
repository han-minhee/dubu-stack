use super::*;
use crate::kernels::{Device, GpuBuffer, deltanet, norm};
use crate::kv::SequenceKv;
use crate::models::arch::tp_allreduce_f32_inplace;
use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::scratch::ExecutionScratch;

fn ensure_kda_states(
    dev: &Device,
    seq: &mut SequenceKv,
    layer_idx: usize,
    local_nh: usize,
    d: usize,
    conv_k: usize,
) {
    let ssm_len = local_nh * d * d;
    if seq
        .ssm_states
        .get(&layer_idx)
        .is_none_or(|b| b.len < ssm_len)
    {
        seq.ssm_states.insert(layer_idx, dev.zeros_f32(ssm_len));
    }
    let hist = conv_k.saturating_sub(1);
    let conv_len = (hist * local_nh * d).max(1);
    for slot in 0..3 {
        let key = layer_idx * 3 + slot;
        if seq.conv_states.get(&key).is_none_or(|b| b.len < conv_len) {
            seq.conv_states.insert(key, dev.zeros_f32(conv_len));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_forward_ling3_kda(
    dev: &Device,
    cfg: &ModelConfig,
    layer_idx: usize,
    kda: &Ling3KdaWeights,
    normed_in: &GpuBuffer,
    o_out: &GpuBuffer,
    seq: &mut SequenceKv,
    batch: usize,
    scratch: &mut ExecutionScratch,
    tp_dist: Option<&DistContext>,
) -> Result<()> {
    let l3 = &cfg.frontier.ling3;
    let h = cfg.hidden_size;
    let nh = kda.local_nh;
    let d = kda.head_dim;
    let ch = nh * d;
    let ck = kda.conv_k;
    let eps = cfg.rms_norm_eps;
    let q_scale = (d as f32).powf(-0.5);

    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.q, batch * ch);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.k, batch * ch);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.v, batch * ch);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.gate, batch * ch);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.up, batch * ch);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.attn_out, batch * ch);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_nope, batch * ch);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_pe, batch * ch);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_abs, batch * ch);
    ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_q_gate, batch * nh);

    kda.wq
        .linear(dev, normed_in, &scratch.q, &scratch.partial_scratch, batch);
    kda.wk
        .linear(dev, normed_in, &scratch.k, &scratch.partial_scratch, batch);
    kda.wv
        .linear(dev, normed_in, &scratch.v, &scratch.partial_scratch, batch);
    kda.wf.linear(
        dev,
        normed_in,
        &scratch.gate,
        &scratch.partial_scratch,
        batch,
    );
    kda.wb.linear(
        dev,
        normed_in,
        &scratch.hy4_q_gate,
        &scratch.partial_scratch,
        batch,
    );

    ensure_kda_states(dev, seq, layer_idx, nh, d, ck);
    let cs_q = seq.conv_states.get(&(layer_idx * 3)).unwrap();
    let cs_k = seq.conv_states.get(&(layer_idx * 3 + 1)).unwrap();
    let cs_v = seq.conv_states.get(&(layer_idx * 3 + 2)).unwrap();

    deltanet::ssm_conv1d(
        dev,
        &scratch.q,
        cs_q,
        &kda.q_conv1d,
        &scratch.hy4_q_nope,
        batch,
        ch,
        ck,
        1,
        true,
    );
    deltanet::ssm_conv1d(
        dev,
        &scratch.k,
        cs_k,
        &kda.k_conv1d,
        &scratch.hy4_q_pe,
        batch,
        ch,
        ck,
        1,
        true,
    );
    deltanet::ssm_conv1d(
        dev,
        &scratch.v,
        cs_v,
        &kda.v_conv1d,
        &scratch.hy4_q_abs,
        batch,
        ch,
        ck,
        1,
        true,
    );

    let ssm_state = seq.ssm_states.get(&layer_idx).unwrap();
    deltanet::kda_recurrent_step(
        dev,
        &scratch.hy4_q_nope,
        &scratch.hy4_q_pe,
        &scratch.hy4_q_abs,
        &scratch.gate,
        &scratch.hy4_q_gate,
        &kda.a_log,
        &kda.dt_bias,
        ssm_state,
        &scratch.attn_out,
        batch,
        nh,
        d,
        d,
        q_scale,
        l3.kda_safe_gate,
        l3.kda_lower_bound,
    );

    kda.wg
        .linear(dev, normed_in, &scratch.up, &scratch.partial_scratch, batch);
    norm::gated_rms_norm_sigmoid(
        dev,
        &scratch.attn_out,
        &kda.o_norm,
        &scratch.up,
        &scratch.q,
        batch,
        nh,
        d,
        0,
        ch,
        eps,
    );
    kda.wo
        .linear(dev, &scratch.q, o_out, &scratch.partial_scratch, batch);
    tp_allreduce_f32_inplace(
        dev,
        tp_dist,
        o_out,
        &mut scratch.mm_comm_bf16_tx,
        &mut scratch.mm_comm_bf16_rx,
        &mut scratch.mm_comm_bf16_tx_host,
        batch * h,
    )?;
    Ok(())
}
