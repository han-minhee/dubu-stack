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
    ExpertComputeDecision, PrefixKvDecision, capacity_compulsory_transfer_bytes,
    contention_group_cut_bound_sec, decide_prefix_kv, decide_uncached_expert_compute,
    decode_b1_cpu_vs_gpu_crossover_bw, prefix_kv_load_vs_recompute_crossover_bw,
    roofline_step_lower_bound_sec, spurious_uma_copy_penalty_ms,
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
