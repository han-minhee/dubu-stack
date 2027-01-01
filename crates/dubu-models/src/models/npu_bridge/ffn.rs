//! Shared-expert host execution and fused FFN dispatch over `NpuSession`.

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;

use crate::models::config::{FfnActivation, ModelConfig};
use crate::models::scratch::WeightMatrix;
use dubu_core::core::DType;
use dubu_kernels::kernels::{Device, GpuBuffer};
use dubu_npu::npu::NpuSession;

use super::cache::get_cached_kn_f16;
use super::read_x_for_npu;

/// Cached FP16 `[K, N]` host weight matrices `(gate, up, down)` for an MoE shared expert.
pub type SharedExpertWeights = (Arc<Vec<u16>>, Arc<Vec<u16>>, Arc<Vec<u16>>);

/// Pre-fetch (or dequantize & cache) FP16 `[K, N]` host weights for `(gate, up, down)`
/// before launching a scoped background NPU thread concurrently with GPU routed MoE.
pub fn prepare_shared_expert_weights(
    dev: &Device,
    session: &NpuSession,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    down: &WeightMatrix,
) -> Option<SharedExpertWeights> {
    if !session.supports_f16_gemm() {
        return None;
    }
    if gate.rows() != up.rows() || gate.cols() != up.cols() || down.cols() != gate.rows() {
        return None;
    }
    let wg = get_cached_kn_f16(dev, session, gate)?;
    let wu = get_cached_kn_f16(dev, session, up)?;
    let wd = get_cached_kn_f16(dev, session, down)?;
    Some((wg, wu, wd))
}

#[inline]
pub fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEFF * x * x * x)).tanh())
}

/// Execute `(gate, up) -> SwiGLU/GeGLU -> down` for an MoE shared expert purely on host/NPU
/// using pre-fetched `SharedExpertWeights` and unrotated spatial `x_host` (`[batch, h]`),
/// returning `[batch, h]` `Vec<f32>` without touching GPU `ExecutionScratch` (zero aliasing when
/// executed concurrently with GPU routed MoE inside `std::thread::scope`).
#[allow(clippy::too_many_arguments)]
pub fn run_shared_expert_host(
    session: &NpuSession,
    x_host: &[f32],
    gate: &WeightMatrix,
    up: &WeightMatrix,
    down: &WeightMatrix,
    weights: &SharedExpertWeights,
    batch: usize,
    use_geglu: bool,
) -> Option<Vec<f32>> {
    let (inter, h) = (gate.rows(), gate.cols());
    if x_host.len() != batch * h || up.rows() != inter || up.cols() != h || down.cols() != inter {
        return None;
    }
    let (wg, wu, wd) = weights;
    let (mut g_out, u_out) =
        session.try_gemm_dual_f32_with_f16_weights_split(x_host, wg, wu, batch, inter, h)?;
    if use_geglu {
        for (g, &u) in g_out.iter_mut().zip(u_out.iter()) {
            *g = gelu_tanh_f32(*g) * u;
        }
    } else {
        for (g, &u) in g_out.iter_mut().zip(u_out.iter()) {
            let silu = *g / (1.0 + (-*g).exp());
            *g = silu * u;
        }
    }
    let out = session.try_gemm_f32_with_f16_weights_split(
        down.dtype(),
        &g_out,
        wd,
        batch,
        down.rows(),
        down.cols(),
    )?;
    session.record_shared_expert_op();
    session.record_concurrent_branch_op();
    Some(out)
}

/// Execute a dense FFN (`Gate + Up -> SwiGLU/GeGLU -> Down`) in a single host/NPU round-trip
/// (one activation read, one output upload) backed by [`dubu_npu::npu::subgraph::NpuFusedFfnSubgraph`].
///
/// Returns `true` when executed on the NPU and written into `out_buf`, or `false` to fall back.
#[allow(clippy::too_many_arguments)]
pub fn try_ffn_npu_fused(
    dev: &Device,
    session: &NpuSession,
    cfg: &ModelConfig,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    down: &WeightMatrix,
    inp: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
) -> bool {
    let use_geglu = match cfg.frontier.ffn_activation {
        FfnActivation::SwiGlu => false,
        FfnActivation::GeGlu => true,
        _ => return false,
    };
    try_ffn_npu_fused_with_act(
        dev,
        session,
        gate,
        up,
        down,
        inp,
        out_buf,
        batch,
        x_is_pre_fwht,
        use_geglu,
    )
}

/// Outcome of a fused NPU FFN attempt, distinguishing eligibility skips from failed executions
/// so callers never retry the same failing matrices via sequential NPU projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedFfnOutcome {
    Executed,
    NotEligible,
    AttemptedFailed,
}

/// Activation-explicit variant of [`try_ffn_npu_fused`] usable by architectures and blocks
/// without a `ModelConfig` handle.
#[allow(clippy::too_many_arguments)]
pub fn try_ffn_npu_fused_with_act(
    dev: &Device,
    session: &NpuSession,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    down: &WeightMatrix,
    inp: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
    use_geglu: bool,
) -> bool {
    try_ffn_npu_fused_with_act_ex(
        dev,
        session,
        gate,
        up,
        down,
        inp,
        out_buf,
        batch,
        x_is_pre_fwht,
        use_geglu,
    ) == FusedFfnOutcome::Executed
}

/// Extended variant of [`try_ffn_npu_fused_with_act`] distinguishing `NotEligible` from
/// `AttemptedFailed` so callers avoid double NPU attempts after a runtime/guard decline.
#[allow(clippy::too_many_arguments)]
pub fn try_ffn_npu_fused_with_act_ex(
    dev: &Device,
    session: &NpuSession,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    down: &WeightMatrix,
    inp: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    x_is_pre_fwht: bool,
    use_geglu: bool,
) -> FusedFfnOutcome {
    let inter = gate.rows();
    let hidden = gate.cols();
    if batch <= 1
        || hidden == 0
        || inter == 0
        || !session.supports_f16_gemm()
        || up.rows() != inter
        || up.cols() != hidden
        || down.cols() != inter
        || down.rows() == 0
        || gate.expects_fwht_input() != up.expects_fwht_input()
        || !session.should_offload_prefill_gemm(DType::F16, batch, inter, hidden)
        || !session.should_offload_prefill_gemm(DType::F16, batch, inter * 2, hidden)
        || !session.should_offload_prefill_gemm(DType::F16, batch, down.rows(), inter)
        || out_buf.len < batch * down.rows()
    {
        return FusedFfnOutcome::NotEligible;
    }
    let _subgraph = dubu_npu::npu::subgraph::NpuFusedFfnSubgraph::for_ffn_block(
        "fused_ffn",
        hidden as u32,
        inter as u32,
        &session.capability.arch_id,
        session.capability.estimated_tops.max(0.1),
        dev.profile.effective_bandwidth_gbs().max(1.0) * 1.0e9,
    );
    let (Some(wg), Some(wu), Some(wd)) = (
        get_cached_kn_f16(dev, session, gate),
        get_cached_kn_f16(dev, session, up),
        get_cached_kn_f16(dev, session, down),
    ) else {
        return FusedFfnOutcome::NotEligible;
    };
    let t_rd = Instant::now();
    let x_h = read_x_for_npu(
        dev,
        inp,
        batch,
        hidden,
        x_is_pre_fwht,
        gate.expects_fwht_input(),
    );
    session.record_handoff_us(t_rd.elapsed().as_micros() as u64);
    let Some(x_h) = x_h else {
        return FusedFfnOutcome::AttemptedFailed;
    };
    let Some((mut g_out, u_out)) =
        session.try_gemm_dual_f32_with_f16_weights(&x_h, &wg, &wu, batch, inter, hidden)
    else {
        return FusedFfnOutcome::AttemptedFailed;
    };
    if use_geglu {
        g_out
            .par_iter_mut()
            .zip(u_out.par_iter())
            .for_each(|(g, &u)| {
                *g = gelu_tanh_f32(*g) * u;
            });
    } else {
        g_out
            .par_iter_mut()
            .zip(u_out.par_iter())
            .for_each(|(g, &u)| {
                let gv = *g;
                *g = (gv / (1.0 + (-gv).exp())) * u;
            });
    }
    let Some(out_h) =
        session.try_gemm_f32_with_f16_weights(down.dtype(), &g_out, &wd, batch, down.rows(), inter)
    else {
        return FusedFfnOutcome::AttemptedFailed;
    };
    if out_h.len() > out_buf.len {
        return FusedFfnOutcome::AttemptedFailed;
    }
    let t_up = Instant::now();
    let tmp = dev.create_f32(&out_h);
    crate::models::arch::copy_slice(dev, &tmp, out_buf, 0, 0, out_h.len());
    session.record_handoff_us(t_up.elapsed().as_micros() as u64);
    session.record_fused_ffn_op();
    FusedFfnOutcome::Executed
}
