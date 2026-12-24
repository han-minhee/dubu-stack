use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixKvDecision {
    Load,
    Recompute,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum ExpertComputeDecision {
    RunOnCpu { est_ms: f64 },
    StageToGpu { est_ms: f64 },
}

/// Roofline latency lower bound for one decode step (Section E.2).
pub fn roofline_step_lower_bound_sec(
    active_weight_bytes: u64,
    active_kv_bytes: u64,
    step_flops: f64,
    eff_bw_bytes_per_sec: f64,
    eff_flops_per_sec: f64,
) -> f64 {
    let mem = (active_weight_bytes.saturating_add(active_kv_bytes) as f64)
        / eff_bw_bytes_per_sec.max(1.0);
    let cmp = step_flops / eff_flops_per_sec.max(1.0);
    mem.max(cmp)
}

/// Compulsory cold-start transfer floor across deduplicated fast-tier capacity (Section E.2).
pub fn capacity_compulsory_transfer_bytes(working_set_bytes: u64, fast_capacity_bytes: u64) -> u64 {
    working_set_bytes.saturating_sub(fast_capacity_bytes)
}

/// Contention-group cut bound: makespan >= max_g(sum_j b_j / B_eff_g).
pub fn contention_group_cut_bound_sec(group_bytes: &[u64], group_bws: &[f64]) -> f64 {
    group_bytes
        .iter()
        .zip(group_bws.iter())
        .map(|(&b, &bw)| (b as f64) / bw.max(1.0))
        .fold(0.0f64, f64::max)
}

/// Prefix KV load-vs-recompute crossover bandwidth: `B_load > b_KV * C_eff / (2 * P)`.
pub fn prefix_kv_load_vs_recompute_crossover_bw(
    kv_bytes_per_token: f64,
    active_params: f64,
    eff_flops_per_sec: f64,
) -> f64 {
    if active_params <= 0.0 {
        return f64::INFINITY;
    }
    (kv_bytes_per_token * eff_flops_per_sec) / (2.0 * active_params)
}

/// Decide whether to load a sealed prefix KV block from storage or recompute it.
///
/// Always selects `Recompute` when daily NVMe TBW endurance budget is saturated.
pub fn decide_prefix_kv(
    kv_bytes_per_token: f64,
    active_params: f64,
    eff_flops_per_sec: f64,
    link_eff_bw_bytes_per_sec: f64,
    tbw_saturated: bool,
) -> PrefixKvDecision {
    if tbw_saturated {
        return PrefixKvDecision::Recompute;
    }
    let crossover = prefix_kv_load_vs_recompute_crossover_bw(
        kv_bytes_per_token,
        active_params,
        eff_flops_per_sec,
    );
    if link_eff_bw_bytes_per_sec > crossover {
        PrefixKvDecision::Load
    } else {
        PrefixKvDecision::Recompute
    }
}

/// Closed-form B=1 CPU-vs-GPU crossover bandwidth: `(1 / B_link + 1 / B_gpu)^-1` (Section E.4).
pub fn decode_b1_cpu_vs_gpu_crossover_bw(link_bw: f64, gpu_bw: f64) -> f64 {
    let inv = (1.0 / link_bw.max(1.0)) + (1.0 / gpu_bw.max(1.0));
    if inv > 0.0 { 1.0 / inv } else { 0.0 }
}

/// Compare in-place CPU execution vs H2D staging + GPU execution for an uncached MoE expert.
#[allow(clippy::too_many_arguments)]
pub fn decide_uncached_expert_compute(
    batch: u32,
    expert_params: u64,
    expert_bytes: u64,
    cpu_bw: f64,
    cpu_flops: f64,
    gpu_bw: f64,
    gpu_flops: f64,
    link_bw: f64,
    gpu_extra_overhead_us: f64,
    concurrent_streams: u32,
) -> ExpertComputeDecision {
    let w = expert_bytes as f64;
    let flops = 2.0 * (batch as f64) * (expert_params as f64);
    let eff_link = (link_bw / (concurrent_streams.max(1) as f64)).max(1.0);

    let cpu_ms = (w / cpu_bw.max(1.0)).max(flops / cpu_flops.max(1.0)) * 1000.0;
    let gpu_xfer_ms = (w / eff_link) * 1000.0;
    let gpu_exec_ms = (w / gpu_bw.max(1.0)).max(flops / gpu_flops.max(1.0)) * 1000.0;
    let gpu_ms = gpu_extra_overhead_us * 1e-3 + gpu_xfer_ms + gpu_exec_ms;

    if cpu_ms < gpu_ms {
        ExpertComputeDecision::RunOnCpu { est_ms: cpu_ms }
    } else {
        ExpertComputeDecision::StageToGpu { est_ms: gpu_ms }
    }
}

/// Effective memory-bus penalty of a spurious aliased UMA copy (`2 * copy_bytes / uma_bw` in ms).
pub fn spurious_uma_copy_penalty_ms(copy_bytes: u64, uma_eff_bw_bytes_per_sec: f64) -> f64 {
    (2.0 * (copy_bytes as f64) / uma_eff_bw_bytes_per_sec.max(1.0)) * 1000.0
}
