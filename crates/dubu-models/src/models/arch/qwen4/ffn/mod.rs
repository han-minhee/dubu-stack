mod routed;
mod router;
mod shared;

use super::*;
use crate::models::arch::add_inplace;
use crate::models::config::ModelConfig;
use crate::models::lora::LoraRuntimeContext;
pub(super) use crate::models::lora::{apply_lora_2d, has_lora_target, lora_pair_single};
use crate::models::scratch::ExecutionScratch;
use dubu_kernels::kernels::{Device, moe};
use std::time::Instant;

pub(super) fn qwen4_self_draft_topk(k_used: usize) -> usize {
    static TOPK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let ov = *TOPK.get_or_init(|| {
        std::env::var("DUBU_SELF_DRAFT_TOP_K")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
    });
    match ov {
        Some(v) => v.clamp(1, k_used),
        None => k_used.div_ceil(2).max(2).min(k_used),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_run_qwen4_ffn_into_scratch(
    dev: &Device,
    cfg: &ModelConfig,
    ffn: &Qwen4FfnWeights,
    batch: usize,
    cur_already_q8_1: bool,
    cur_fwht_q8_1_ready: bool,
    profile: Option<&mut Qwen4DecodeProfile>,
    scratch: &ExecutionScratch,
    layer_idx: usize,
    lora: Option<LoraRuntimeContext<'_>>,
) {
    gpu_run_qwen4_ffn_into_scratch_ex(
        dev,
        cfg,
        ffn,
        batch,
        cur_already_q8_1,
        cur_fwht_q8_1_ready,
        false,
        profile,
        scratch,
        layer_idx,
        lora,
        false,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_run_qwen4_ffn_into_scratch_ex(
    dev: &Device,
    cfg: &ModelConfig,
    ffn: &Qwen4FfnWeights,
    batch: usize,
    cur_already_q8_1: bool,
    cur_fwht_q8_1_ready: bool,
    cur_f32_fwht_ready: bool,
    profile: Option<&mut Qwen4DecodeProfile>,
    scratch: &ExecutionScratch,
    layer_idx: usize,
    lora: Option<LoraRuntimeContext<'_>>,
    draft_mode: bool,
    npu: Option<&dubu_npu::npu::NpuSession>,
) {
    gpu_run_qwen4_ffn_into_scratch_with_scope(
        dev,
        cfg,
        ffn,
        batch,
        cur_already_q8_1,
        cur_fwht_q8_1_ready,
        cur_f32_fwht_ready,
        profile,
        scratch,
        layer_idx,
        lora,
        draft_mode,
        npu,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_run_qwen4_ffn_into_scratch_with_scope(
    dev: &Device,
    cfg: &ModelConfig,
    ffn: &Qwen4FfnWeights,
    batch: usize,
    cur_already_q8_1: bool,
    cur_fwht_q8_1_ready: bool,
    cur_f32_fwht_ready: bool,
    mut profile: Option<&mut Qwen4DecodeProfile>,
    scratch: &ExecutionScratch,
    layer_idx: usize,
    lora: Option<LoraRuntimeContext<'_>>,
    draft_mode: bool,
    npu: Option<&dubu_npu::npu::NpuSession>,
    mut scoped: Option<&mut crate::models::scope::ScopedRunControl<'_>>,
) {
    let h = cfg.hidden_size;
    let n_exp = ffn.gate_exps.n_experts();
    let d_ff = ffn.gate_exps.rows_per_expert();
    let base_k_used = cfg.n_experts_used.min(n_exp).max(1);
    let k_used = if draft_mode && batch == 1 {
        qwen4_self_draft_topk(base_k_used)
    } else if let Some(b_exp) = scratch.moe_spec_expert_budget {
        b_exp.clamp(1, base_k_used)
    } else {
        base_k_used
    };
    let scale = cfg.frontier.expert_weights_scale;
    let renorm = cfg.frontier.expert_weights_norm;

    // 1. Router logits -> 100% GPU top-k softmax
    let t_rt = profile.as_ref().map(|_| Instant::now());
    let sh_gate_fused_in_router = router::run_router_and_topk(
        dev,
        ffn,
        batch,
        h,
        n_exp,
        k_used,
        scale,
        renorm,
        cur_already_q8_1,
        &mut profile,
        scratch,
    );
    if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_rt) {
        let _ = dev.sync();
        prof.moe_router_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }

    // 2. Shared expert (SwiGLU + scalar gate logit)
    let t_sh = profile.as_ref().map(|_| Instant::now());
    let sh_g_name = format!("blk.{layer_idx}.ffn_gate_shexp.weight");
    let sh_u_name = format!("blk.{layer_idx}.ffn_up_shexp.weight");
    let sh_d_name = format!("blk.{layer_idx}.ffn_down_shexp.weight");
    let capture_io = scoped.as_ref().is_some_and(|s| s.opts.capture_module_io);
    let sh_has_lora = has_lora_target(lora, &sh_g_name)
        || has_lora_target(lora, &sh_u_name)
        || has_lora_target(lora, &sh_d_name)
        || capture_io;
    let npu_sh = npu.filter(|n| {
        batch > 1
            && batch >= n.config.effective_prefill_min_batch()
            && !sh_has_lora
            && !cur_fwht_q8_1_ready
    });
    let concurrent_sh = ffn.shared.as_ref().and_then(|sh| {
        let n = npu_sh?;
        if !n.config.parallel_split
            || !(n.should_parallel_split_gemm(
                dubu_core::core::DType::F16,
                batch,
                sh.gate.rows(),
                sh.gate.cols(),
            ) || n.should_offload_prefill_gemm(
                dubu_core::core::DType::F16,
                batch,
                sh.gate.rows(),
                sh.gate.cols(),
            ))
        {
            return None;
        }
        let sh_w = crate::models::npu_bridge::prepare_shared_expert_weights(
            dev, n, &sh.gate, &sh.up, &sh.down,
        )?;
        let x_host = dev.read_f32(&scratch.q4_cur).ok()?;
        Some((n, sh, sh_w, x_host))
    });

    let run_sync_sh =
        |shared_npu: Option<&dubu_npu::npu::NpuSession>,
         scoped: &mut Option<&mut crate::models::scope::ScopedRunControl<'_>>| {
            shared::run_sync_shared_expert(
                dev,
                ffn,
                batch,
                h,
                layer_idx,
                cur_already_q8_1,
                cur_fwht_q8_1_ready,
                cur_f32_fwht_ready,
                sh_gate_fused_in_router,
                &sh_g_name,
                &sh_u_name,
                &sh_d_name,
                capture_io,
                sh_has_lora,
                lora,
                scratch,
                scoped,
                shared_npu,
            )
        };

    let shared_opt = if concurrent_sh.is_none() {
        let out = run_sync_sh(npu_sh, &mut scoped);
        if let (Some(prof), Some(t0)) = (profile.as_deref_mut(), t_sh) {
            let _ = dev.sync();
            prof.moe_shared_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        out
    } else {
        None
    };

    // 3. Routed MoE experts
    let t_ex = profile.as_ref().map(|_| Instant::now());
    let run_routed = |sh_opt| {
        routed::run_routed_moe(
            dev,
            ffn,
            batch,
            h,
            d_ff,
            k_used,
            layer_idx,
            cur_already_q8_1,
            cur_fwht_q8_1_ready,
            cur_f32_fwht_ready,
            draft_mode,
            lora,
            scratch,
            sh_opt,
        );
    };

    if let Some((n, sh, sh_w, x_host)) = concurrent_sh {
        let sh_res = std::thread::scope(|s| {
            let handle = s.spawn(|| {
                crate::models::npu_bridge::run_shared_expert_host(
                    n, &x_host, &sh.gate, &sh.up, &sh.down, &sh_w, batch, false,
                )
            });
            run_routed(None);
            let _ = dev.sync();
            handle.join().ok().flatten()
        });
        if let Some(sh_host) = sh_res {
            if !ffn.router_has_shared_gate
                && !sh_gate_fused_in_router
                && let Some(gi) = &sh.gate_inp
            {
                gi.linear(
                    dev,
                    &scratch.q4_cur,
                    &scratch.q4_moe_sh_gate,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            let n_write = sh_host.len().min(scratch.q4_moe_sh_out.len);
            dev.write_f32_inplace(&scratch.q4_moe_sh_out, &sh_host[..n_write]);
            if ffn.router_has_shared_gate || sh.gate_inp.is_some() {
                moe::add_sigmoid_gated_inplace(
                    dev,
                    &scratch.q4_block_out,
                    &scratch.q4_moe_sh_out,
                    &scratch.q4_moe_sh_gate,
                    batch,
                    h,
                );
            } else {
                add_inplace(
                    dev,
                    &scratch.q4_block_out,
                    &scratch.q4_moe_sh_out,
                    batch * h,
                );
            }
        } else {
            if let Some((sh_out, sh_gate)) = run_sync_sh(None, &mut scoped) {
                moe::add_sigmoid_gated_inplace(
                    dev,
                    &scratch.q4_block_out,
                    sh_out,
                    sh_gate,
                    batch,
                    h,
                );
            } else {
                add_inplace(
                    dev,
                    &scratch.q4_block_out,
                    &scratch.q4_moe_sh_out,
                    batch * h,
                );
            }
        }
    } else {
        run_routed(shared_opt);
        // If shared expert had no gate_inp (rare legacy test), add un-gated shared_out.
        if let Some(sh) = &ffn.shared
            && !ffn.router_has_shared_gate
            && sh.gate_inp.is_none()
        {
            add_inplace(
                dev,
                &scratch.q4_block_out,
                &scratch.q4_moe_sh_out,
                batch * h,
            );
        }
    }

    if let (Some(prof), Some(t0)) = (profile, t_ex) {
        let _ = dev.sync();
        prof.moe_experts_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }
}
