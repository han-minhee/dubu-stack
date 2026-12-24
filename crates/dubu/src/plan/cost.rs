use crate::topo::{ComputeNode, ContentionGroup};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveWeights {
    pub alpha_time: f64,
    pub alpha_energy: f64,
    pub alpha_wear: f64,
    pub alpha_quality: f64,
}

impl Default for ObjectiveWeights {
    fn default() -> Self {
        Self {
            alpha_time: 1.0,
            alpha_energy: 0.0,
            alpha_wear: 0.0,
            alpha_quality: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TaskProfile {
    pub batch: u32,
    pub params: u64,
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    pub kv_bytes: u64,
    pub attention_flops: f64,
    pub conv_us: f64,
}

/// Section E.1 roofline execution time model with contention derating `eta_g in (0, 1]`.
pub fn task_exec_time_sec(
    task: &TaskProfile,
    node: &ComputeNode,
    domain_bw_bytes_per_sec: f64,
    contention_derating: f64,
    is_int8: bool,
) -> f64 {
    let eta = contention_derating.clamp(1e-6, 1.0);
    let eff_bw = (domain_bw_bytes_per_sec * eta).max(1.0);
    let eff_compute = if is_int8 {
        node.effective_tops_int8 * 1.0e12
    } else {
        node.effective_tflops_fp16 * 1.0e12
    }
    .max(1.0);

    let total_bytes = (task
        .weight_bytes
        .saturating_add(task.activation_bytes)
        .saturating_add(task.kv_bytes)) as f64;
    let total_flops = 2.0 * (task.batch as f64) * (task.params as f64) + task.attention_flops;

    let mem_time = total_bytes / eff_bw;
    let compute_time = total_flops / eff_compute;
    (node.dispatch_overhead_us + task.conv_us) * 1.0e-6 + mem_time.max(compute_time)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContentionDemand {
    pub stream_id: u32,
    pub requested_bw_bytes_per_sec: f64,
    pub priority_weight: f64,
    pub protected_decode: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContentionAllocation {
    pub stream_id: u32,
    pub granted_bw_bytes_per_sec: f64,
    pub derating_factor: f64,
}

/// Max-min fair-share water-filling over a shared [`ContentionGroup`].
///
/// Protected decode streams are satisfied first up to `agg_bw_bytes_per_sec` so concurrent
/// NPU/storage prefill traffic cannot starve decode ITL p99.
pub fn waterfill_contention_group(
    group: &ContentionGroup,
    demands: &[ContentionDemand],
) -> Vec<ContentionAllocation> {
    if demands.is_empty() {
        return Vec::new();
    }
    let mut granted = vec![0.0f64; demands.len()];
    let mut remaining_cap = group.agg_bw_bytes_per_sec.max(0.0);

    // Phase 1: satisfy protected decode streams first.
    let protected_indices: Vec<usize> = demands
        .iter()
        .enumerate()
        .filter(|(_, d)| d.protected_decode && d.requested_bw_bytes_per_sec > 0.0)
        .map(|(i, _)| i)
        .collect();
    waterfill_subset(
        demands,
        &protected_indices,
        &mut granted,
        &mut remaining_cap,
    );

    // Phase 2: share leftover controller bandwidth among background/prefill streams.
    let other_indices: Vec<usize> = demands
        .iter()
        .enumerate()
        .filter(|(_, d)| !d.protected_decode && d.requested_bw_bytes_per_sec > 0.0)
        .map(|(i, _)| i)
        .collect();
    waterfill_subset(demands, &other_indices, &mut granted, &mut remaining_cap);

    demands
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let req = d.requested_bw_bytes_per_sec.max(0.0);
            let g = granted[i];
            let derating = if req > 0.0 {
                (g / req).clamp(0.0, 1.0)
            } else {
                1.0
            };
            ContentionAllocation {
                stream_id: d.stream_id,
                granted_bw_bytes_per_sec: g,
                derating_factor: derating,
            }
        })
        .collect()
}

fn waterfill_subset(
    demands: &[ContentionDemand],
    indices: &[usize],
    granted: &mut [f64],
    remaining_cap: &mut f64,
) {
    let mut active: Vec<usize> = indices.to_vec();
    while !active.is_empty() && *remaining_cap > 1e-6 {
        let weight_sum: f64 = active
            .iter()
            .map(|&i| demands[i].priority_weight.max(1e-3))
            .sum();
        if weight_sum <= 0.0 {
            break;
        }
        let mut saturated_any = false;
        let mut next_active = Vec::with_capacity(active.len());
        let cap_snapshot = *remaining_cap;
        for &i in &active {
            let need = (demands[i].requested_bw_bytes_per_sec - granted[i]).max(0.0);
            let share = cap_snapshot * (demands[i].priority_weight.max(1e-3) / weight_sum);
            if need <= share + 1e-9 {
                granted[i] += need;
                *remaining_cap = (*remaining_cap - need).max(0.0);
                saturated_any = true;
            } else {
                next_active.push(i);
            }
        }
        if !saturated_any {
            // Distribute all remaining capacity proportionally across remaining unsaturated streams.
            let final_cap = *remaining_cap;
            for &i in &next_active {
                let share = final_cap * (demands[i].priority_weight.max(1e-3) / weight_sum);
                granted[i] += share;
            }
            *remaining_cap = 0.0;
            break;
        }
        active = next_active;
    }
}
