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

/// Strix Halo (`gfx1151`) sustained STREAM read ceiling used for pp512 roofline tracking.
pub const STRIX_HALO_STREAM_BW_BYTES_PER_SEC: f64 = 238.1e9;
/// Strix Halo `16x16x16` WMMA compute ceiling used for the active prefill compute floor.
pub const STRIX_HALO_WMMA_FLOPS_PER_SEC: f64 = 59.4e12;
/// Reference `qwen4-35b-a3b` `dubu-20gb` profile footprint (binary 20 GiB).
pub const QWEN4_35B_A3B_WEIGHT_BYTES_20GIB: u64 = 20 * (1u64 << 30);
/// Reference TP2 `200 GiB` split footprint (binary 200 GiB across two nodes).
pub const TP2_200GIB_WEIGHT_BYTES: u64 = 200 * (1u64 << 30);
/// Reference active parameters per token for the Qwen4 35B-A3B routed/shared path.
pub const QWEN4_35B_A3B_ACTIVE_PARAMS: f64 = 1.2e9;
/// Reference pp512 prompt length used by the roofline target table.
pub const PREFILL_PP512_TOKENS: u64 = 512;

/// Whether a prefill shape is limited by DRAM weight reads or active WMMA compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefillRooflineRegime {
    DramWeightRead,
    ActiveCompute,
}

/// Separated prefill roofline floors. Both floors are kept distinct; `effective_floor_tok_s`
/// is the minimum and never substitutes for either physics floor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PrefillRooflineFloors {
    pub prompt_tokens: u64,
    pub dram_weight_read_floor_tok_s: f64,
    pub active_compute_floor_tok_s: f64,
    pub effective_floor_tok_s: f64,
    pub regime: PrefillRooflineRegime,
}

/// DRAM weight-read floor for a prefill of `prompt_tokens`: `T * BW_agg / W_bytes`.
///
/// Weights are read once per prefill pass (assuming a single pass across fused layers),
/// so this floor rises linearly with prompt length up to the compute ceiling.
pub fn dram_weight_read_floor_tok_s(
    prompt_tokens: u64,
    weight_bytes: u64,
    aggregate_stream_bw_bytes_per_sec: f64,
) -> f64 {
    if prompt_tokens == 0 || weight_bytes == 0 {
        return 0.0;
    }
    let bw = aggregate_stream_bw_bytes_per_sec.max(0.0);
    (prompt_tokens as f64) * bw / (weight_bytes as f64)
}

/// Active compute floor: `F / (2 * P_active)` tokens/s, independent of prompt length.
pub fn active_compute_floor_tok_s(active_params: f64, flops_per_sec: f64) -> f64 {
    let denom = 2.0 * active_params.max(0.0);
    if denom <= 0.0 {
        return 0.0;
    }
    flops_per_sec.max(0.0) / denom
}

/// DRAM-to-compute crossover `T*`: prompt length where memory time equals compute time,
/// `T* = F * W_bytes / (2 * P_active * BW_agg)`.
pub fn dram_to_compute_crossover_tokens(
    weight_bytes: u64,
    active_params: f64,
    aggregate_stream_bw_bytes_per_sec: f64,
    flops_per_sec: f64,
) -> f64 {
    let denom = 2.0 * active_params.max(0.0) * aggregate_stream_bw_bytes_per_sec.max(0.0);
    if denom <= 0.0 || weight_bytes == 0 {
        return 0.0;
    }
    flops_per_sec.max(0.0) * (weight_bytes as f64) / denom
}

/// Compute both separated floors and classify the dominant regime for a prefill shape.
pub fn separate_prefill_roofline_floors(
    prompt_tokens: u64,
    weight_bytes: u64,
    active_params: f64,
    aggregate_stream_bw_bytes_per_sec: f64,
    flops_per_sec: f64,
) -> PrefillRooflineFloors {
    let dram = dram_weight_read_floor_tok_s(
        prompt_tokens,
        weight_bytes,
        aggregate_stream_bw_bytes_per_sec,
    );
    let compute = active_compute_floor_tok_s(active_params, flops_per_sec);
    let (effective, regime) = if dram <= compute {
        (dram, PrefillRooflineRegime::DramWeightRead)
    } else {
        (compute, PrefillRooflineRegime::ActiveCompute)
    };
    PrefillRooflineFloors {
        prompt_tokens,
        dram_weight_read_floor_tok_s: dram,
        active_compute_floor_tok_s: compute,
        effective_floor_tok_s: effective,
        regime,
    }
}

/// Reference pp512 roofline floors for Qwen4 35B-A3B on one Strix Halo node (20 GiB profile).
pub fn qwen4_35b_a3b_pp512_floors_1node() -> PrefillRooflineFloors {
    separate_prefill_roofline_floors(
        PREFILL_PP512_TOKENS,
        QWEN4_35B_A3B_WEIGHT_BYTES_20GIB,
        QWEN4_35B_A3B_ACTIVE_PARAMS,
        STRIX_HALO_STREAM_BW_BYTES_PER_SEC,
        STRIX_HALO_WMMA_FLOPS_PER_SEC,
    )
}

/// Reference pp512 roofline floors for the two-node TP2 200 GiB footprint (2x STREAM BW).
pub fn qwen4_35b_a3b_pp512_floors_tp2_200gib() -> PrefillRooflineFloors {
    separate_prefill_roofline_floors(
        PREFILL_PP512_TOKENS,
        TP2_200GIB_WEIGHT_BYTES,
        QWEN4_35B_A3B_ACTIVE_PARAMS,
        2.0 * STRIX_HALO_STREAM_BW_BYTES_PER_SEC,
        STRIX_HALO_WMMA_FLOPS_PER_SEC,
    )
}
