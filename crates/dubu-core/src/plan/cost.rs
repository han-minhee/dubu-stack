use crate::topo::{
    AllocDomainId, BackingKind, ComputeKind, ComputeNode, ComputeNodeId, ContentionGroup,
    ResourceGraph,
};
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

/// Tier class for N-tier roofline placement ordering (lower is placed earlier).
pub const TIER_VOLATILE: u8 = 0;
pub const TIER_REMOTE: u8 = 1;
pub const TIER_STORAGE: u8 = 2;

/// Candidate `(AllocDomain, ComputeNode)` placement scored continuously across arbitrary N tiers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RankedTierCandidate {
    pub domain: AllocDomainId,
    pub compute: ComputeNodeId,
    pub tier_class: u8,
    pub backing_kind: BackingKind,
    pub is_aliased: bool,
    pub effective_bw_bytes_per_sec: f64,
    pub fixed_latency_us: f64,
    pub score: f64,
}

/// Compute a continuous roofline placement score for an arbitrary `(domain, compute)` tier.
///
/// Higher is better within each `tier_class`. Volatile tiers score on effective bandwidth,
/// latency factor `1 / (1 + fixed_latency_us)`, compute capability (`effective_tflops_fp16`),
/// and optional energy weighting. Storage tiers score on effective bandwidth adjusted by
/// `endurance_budget_bytes_per_day` when `alpha_wear > 0`.
pub fn score_tier_candidate(
    backing_kind: BackingKind,
    effective_bw_bytes_per_sec: f64,
    fixed_latency_us: f64,
    node: &ComputeNode,
    endurance_budget_bytes_per_day: Option<u64>,
    weights: ObjectiveWeights,
) -> f64 {
    let bw_gbps = effective_bw_bytes_per_sec.max(0.0) / 1.0e9;
    let lat_factor = 1.0 / (1.0 + fixed_latency_us.max(0.0));
    let time_weight = weights.alpha_time.max(1e-3);
    let energy_factor = if weights.alpha_energy > 0.0 {
        let watts = node.max_power_watts.unwrap_or(0.0).max(0.0) as f64;
        1.0 / (1.0 + weights.alpha_energy * (watts / 100.0))
    } else {
        1.0
    };

    if backing_kind.is_volatile() {
        let compute_factor = 1.0 + node.effective_tflops_fp16.max(0.0).sqrt();
        time_weight * bw_gbps * lat_factor * compute_factor * energy_factor
    } else if backing_kind.is_storage() {
        let wear_factor = if weights.alpha_wear > 0.0 {
            match endurance_budget_bytes_per_day {
                Some(0) => 0.0,
                Some(tbw_per_day) => {
                    let normalized = (tbw_per_day as f64 / 1.0e12).max(1e-3);
                    1.0 / (1.0 + weights.alpha_wear / normalized)
                }
                None => 1.0,
            }
        } else {
            1.0
        };
        time_weight * bw_gbps * wear_factor * energy_factor
    } else {
        // Remote tier: rank primarily by effective link bandwidth and latency factor.
        time_weight * bw_gbps * lat_factor * energy_factor
    }
}

/// Rank all `1..N` domains in `graph` using continuous N-tier roofline scoring.
///
/// Domains with direct `MappingAlias` entries emit one candidate per alias. Unaliased domains
/// (such as CXL Type-3, custom volatile pools, NVMe, or remote tiers reachable only via verified
/// `LinkEdge`s) are also included using their best verified link metrics so arbitrary future
/// topologies are ranked uniformly.
pub fn rank_domain_candidates(
    graph: &ResourceGraph,
    weights: ObjectiveWeights,
) -> Vec<RankedTierCandidate> {
    if graph.alloc_domains.is_empty() || graph.compute_nodes.is_empty() {
        return Vec::new();
    }

    let default_cpu = graph
        .compute_nodes
        .iter()
        .find(|c| c.kind == ComputeKind::Cpu)
        .unwrap_or(&graph.compute_nodes[0]);
    let default_remote = graph
        .compute_nodes
        .iter()
        .find(|c| c.kind == ComputeKind::RemoteWorker)
        .unwrap_or(default_cpu);

    let mut candidates = Vec::new();
    for dom in &graph.alloc_domains {
        let Some(bg) = graph.backing_group(dom.backing) else {
            continue;
        };
        let tier_class = if bg.kind.is_volatile() {
            TIER_VOLATILE
        } else if bg.kind.is_remote() {
            TIER_REMOTE
        } else {
            TIER_STORAGE
        };

        // Skip storage tiers with exhausted endurance budget when wear penalty is active.
        if bg.kind.is_storage()
            && weights.alpha_wear > 0.0
            && bg.endurance_budget_bytes_per_day == Some(0)
        {
            continue;
        }

        let mut emitted_alias = false;
        for alias in graph.mapping_aliases.iter().filter(|a| a.domain == dom.id) {
            let Some(node) = graph.compute_node(alias.compute) else {
                continue;
            };
            let score = score_tier_candidate(
                bg.kind,
                alias.effective_bw_bytes_per_sec,
                alias.fixed_latency_us,
                node,
                bg.endurance_budget_bytes_per_day,
                weights,
            );
            candidates.push(RankedTierCandidate {
                domain: dom.id,
                compute: node.id,
                tier_class,
                backing_kind: bg.kind,
                is_aliased: true,
                effective_bw_bytes_per_sec: alias.effective_bw_bytes_per_sec,
                fixed_latency_us: alias.fixed_latency_us,
                score,
            });
            emitted_alias = true;
        }

        if emitted_alias {
            continue;
        }

        // Unaliased domain: derive effective bandwidth & latency from verified links.
        let best_link = graph
            .links
            .iter()
            .filter(|l| l.verified && (l.src == dom.id || l.dst == dom.id))
            .max_by(|a, b| {
                let a_out = a.src == dom.id;
                let b_out = b.src == dom.id;
                a_out
                    .cmp(&b_out)
                    .then_with(|| {
                        a.eff_bw_bytes_per_sec
                            .partial_cmp(&b.eff_bw_bytes_per_sec)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| {
                        b.fixed_latency_us
                            .partial_cmp(&a.fixed_latency_us)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
            });

        let (eff_bw, fixed_lat_us) = best_link
            .map(|l| (l.eff_bw_bytes_per_sec, l.fixed_latency_us))
            .unwrap_or((1.0, 1.0e6));

        let compute_node = if bg.kind.is_remote() {
            default_remote
        } else if bg.kind.is_storage() {
            default_cpu
        } else {
            best_link
                .and_then(|l| {
                    let peer = if l.src == dom.id { l.dst } else { l.src };
                    graph
                        .mapping_aliases
                        .iter()
                        .find(|a| a.domain == peer)
                        .and_then(|a| graph.compute_node(a.compute))
                })
                .unwrap_or(default_cpu)
        };

        let score = score_tier_candidate(
            bg.kind,
            eff_bw,
            fixed_lat_us,
            compute_node,
            bg.endurance_budget_bytes_per_day,
            weights,
        );
        candidates.push(RankedTierCandidate {
            domain: dom.id,
            compute: compute_node.id,
            tier_class,
            backing_kind: bg.kind,
            is_aliased: false,
            effective_bw_bytes_per_sec: eff_bw,
            fixed_latency_us: fixed_lat_us,
            score,
        });
    }

    candidates.sort_by(|a, b| {
        a.tier_class
            .cmp(&b.tier_class)
            .then_with(|| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| b.is_aliased.cmp(&a.is_aliased))
            .then_with(|| a.domain.cmp(&b.domain))
            .then_with(|| a.compute.cmp(&b.compute))
    });
    candidates
}
