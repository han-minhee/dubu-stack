use super::*;
use crate::models::config::{ModelConfig, Result};
use crate::models::lora::{LoraRuntimeContext, apply_lora_2d, has_lora_target};
use crate::models::scope::ScopedRunControl;
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, GpuBuffer, deltanet, norm};
use dubu_kv::kv::SequenceKv;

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
    can_graph: bool,
    scratch: &mut ExecutionScratch,
    lora: Option<LoraRuntimeContext<'_>>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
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
    scratch.ensure_x_q8_1(dev, batch, h.max(ch));
    if batch > 1 {
        scratch.ensure_mm_normed_fwht(dev, batch * h.max(ch));
    }

    ensure_kda_states(dev, seq, layer_idx, nh, d, ck);
    let cs_q = seq.conv_states.get(&(layer_idx * 3)).unwrap().clone();
    let cs_k = seq.conv_states.get(&(layer_idx * 3 + 1)).unwrap().clone();
    let cs_v = seq.conv_states.get(&(layer_idx * 3 + 2)).unwrap().clone();
    let ssm_state = seq.ssm_states.get(&layer_idx).unwrap().clone();
    let use_q8 = ling3_use_q8_blocksum(h);

    let capture_io = scoped.as_deref().is_some_and(|s| s.opts.capture_module_io);
    let wo_hooked =
        has_lora_target(lora, &format!("blk.{layer_idx}.attn_output.weight")) || capture_io;
    let mut run_kda = |scratch: &mut ExecutionScratch| -> Result<()> {
        let q_buf = scratch.q.clone();
        let k_buf = scratch.k.clone();
        let v_buf = scratch.v.clone();
        let gate_buf = scratch.gate.clone();
        let q_gate_buf = scratch.hy4_q_gate.clone();
        let up_buf = scratch.up.clone();
        // Share a single FWHT / Q8_1 quantization of `normed_in` across all 6 projections.
        ling3_linear_group(
            dev,
            scratch,
            normed_in,
            batch,
            h,
            use_q8,
            &[
                (&kda.wq, &q_buf),
                (&kda.wk, &k_buf),
                (&kda.wv, &v_buf),
                (&kda.wf, &gate_buf),
                (&kda.wb, &q_gate_buf),
                (&kda.wg, &up_buf),
            ],
        );

        deltanet::ssm_conv1d(
            dev,
            &q_buf,
            &cs_q,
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
            &k_buf,
            &cs_k,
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
            &v_buf,
            &cs_v,
            &kda.v_conv1d,
            &scratch.hy4_q_abs,
            batch,
            ch,
            ck,
            1,
            true,
        );

        deltanet::kda_recurrent_step(
            dev,
            &scratch.hy4_q_nope,
            &scratch.hy4_q_pe,
            &scratch.hy4_q_abs,
            &gate_buf,
            &q_gate_buf,
            &kda.a_log,
            &kda.dt_bias,
            &ssm_state,
            &scratch.attn_out,
            batch,
            nh,
            d,
            d,
            q_scale,
            l3.kda_safe_gate,
            l3.kda_lower_bound,
        );

        norm::gated_rms_norm_sigmoid(
            dev,
            &scratch.attn_out,
            &kda.o_norm,
            &up_buf,
            &q_buf,
            batch,
            nh,
            d,
            0,
            ch,
            eps,
        );
        ling3_linear(dev, scratch, &kda.wo, &q_buf, o_out, batch, use_q8);
        let wo_key = format!("blk.{layer_idx}.attn_output.weight");
        if has_lora_target(lora, &wo_key) {
            apply_lora_2d(dev, lora, &wo_key, &q_buf, o_out, &scratch.lora_h, batch, h);
        }
        if let Some(sc) = scoped.as_deref_mut() {
            sc.record_last_row_io(dev, wo_key, &q_buf, ch, o_out, h, batch)?;
        }
        Ok(())
    };

    if can_graph && batch == 1 && !wo_hooked {
        seq.sync_gpu_graph_gen(scratch.byte_len());
        let gkey = 0x20000usize | layer_idx;
        let _ = crate::models::arch::graph::run_or_capture_gpu_graph_no_seq(
            dev,
            seq,
            scratch,
            &format!("ling3 kda L{layer_idx}"),
            gkey,
            run_kda,
        )?;
    } else {
        run_kda(scratch)?;
    }
    Ok(())
}
