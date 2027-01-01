//! Analytical roofline/crossover bounds, ContentionGroup fair-share water-filling,
//! offline/epoch PlacementPlanner, and immutable ExecutionTemplate compiler.
//!
//! Never invoked on the steady-state per-token decode critical path.

#![forbid(unsafe_code)]

pub mod bounds;
pub mod cost;
pub mod hetero;
pub mod solver;
pub mod template;

pub use bounds::{
    ExpertComputeDecision, PREFILL_PP512_TOKENS, PrefillRooflineFloors, PrefillRooflineRegime,
    PrefixKvDecision, QWEN4_35B_A3B_ACTIVE_PARAMS, QWEN4_35B_A3B_WEIGHT_BYTES_20GIB,
    STRIX_HALO_STREAM_BW_BYTES_PER_SEC, STRIX_HALO_WMMA_FLOPS_PER_SEC, TP2_200GIB_WEIGHT_BYTES,
    active_compute_floor_tok_s, capacity_compulsory_transfer_bytes, contention_group_cut_bound_sec,
    decide_prefix_kv, decide_uncached_expert_compute, decode_b1_cpu_vs_gpu_crossover_bw,
    dram_to_compute_crossover_tokens, dram_weight_read_floor_tok_s,
    prefix_kv_load_vs_recompute_crossover_bw, qwen4_35b_a3b_pp512_floors_1node,
    qwen4_35b_a3b_pp512_floors_tp2_200gib, roofline_step_lower_bound_sec,
    separate_prefill_roofline_floors, spurious_uma_copy_penalty_ms,
};
pub use cost::{
    ContentionAllocation, ContentionDemand, ObjectiveWeights, RankedTierCandidate, TIER_REMOTE,
    TIER_STORAGE, TIER_VOLATILE, TaskProfile, rank_domain_candidates, score_tier_candidate,
    task_exec_time_sec, waterfill_contention_group,
};
pub use hetero::{
    HeteroEngineSpec, HeteroSplitPlan, PowerParetoObjective, solve_hetero_m_split,
    solve_hetero_m_split_pareto,
};
pub use solver::{
    InitialPlacementPlan, NpuThrottleDecision, ObjectPlacementDecision, PlacementPlanner, PlanError,
};
pub use template::{
    DecodePolicy, ExecutionTemplate, MoeMissPolicy, PlanKind, PrefillPolicy, SlotBinding,
    StagedHeteroPlan, UmaDirectPlan, compile_execution_template,
};

#[cfg(test)]
mod tests;
