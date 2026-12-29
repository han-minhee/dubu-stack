use super::classify::{is_dtype_valid_for_shape, role_sensitivity};
use super::rco::{BudgetAllocationSolver, RcoConfig, RcoGroup, solve_rco_allocation};
use super::{
    BudgetPlanInput, BudgetQuantPlan, ExpertMixedPrecisionEntry, ExpertMixedPrecisionPlan,
    KvRecommendation, TensorPlanSpec, TensorRole, WEIGHT_EVICTION_THRESHOLD_BYTES, WorkloadClass,
    exact_matrix_bytes,
};
use crate::core::dtype::DType;
use std::collections::{BTreeMap, HashMap};

/// Decoupled MoE expert-level mixed-precision & 3-tier UMA+SSD placement solver:
/// promotes top hot experts (absorbing 60–80% of router probability mass) to `U_PROG24`/`U_PROG45`
/// in Tier-0/Tier-1 UMA, mid-frequency experts to `U3_SLICED`, and demotes cold tail experts to
/// `U2_I8` in Tier-2 NVMe SSD.
pub fn solve_expert_mixed_precision_plan(
    rows: usize,
    cols: usize,
    router_probs: &[f64],
    uma_expert_budget_bytes: u64,
    high_prec_dtype: DType,
    mid_prec_dtype: DType,
    cold_prec_dtype: DType,
) -> ExpertMixedPrecisionPlan {
    let n_exp = router_probs.len();
    let total_prob: f64 = router_probs.iter().copied().sum::<f64>().max(1e-12);
    let mut ranked: Vec<(usize, f64)> = router_probs
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, p / total_prob))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut entries = vec![
        ExpertMixedPrecisionEntry {
            expert_idx: 0,
            router_prob: 0.0,
            dtype: cold_prec_dtype,
            storage_tier: crate::core::shard::StorageTier::SsdColdTail,
            bytes: 0,
        };
        n_exp
    ];

    let mut uma_pinned_bytes = 0u64;
    let mut uma_cache_bytes = 0u64;
    let mut ssd_cold_bytes = 0u64;
    let mut router_mass_in_uma = 0.0f64;

    let tier0_cap = (uma_expert_budget_bytes as f64 * 0.60) as u64;
    let hot_cutoff = (n_exp / 5).max(1); // top 20% hot experts
    let mid_cutoff = (n_exp * 2 / 5).max(hot_cutoff); // next 20% mid experts

    for (rank, &(e_idx, prob)) in ranked.iter().enumerate() {
        let cand_dt = if rank < hot_cutoff {
            high_prec_dtype
        } else if rank < mid_cutoff {
            mid_prec_dtype
        } else {
            cold_prec_dtype
        };
        let b_cand = exact_matrix_bytes(rows, cols, cand_dt);
        let b_mid = exact_matrix_bytes(rows, cols, mid_prec_dtype);
        let b_cold = exact_matrix_bytes(rows, cols, cold_prec_dtype);

        let (dt, tier, bytes) = if uma_pinned_bytes + b_cand <= tier0_cap && rank < hot_cutoff {
            uma_pinned_bytes += b_cand;
            router_mass_in_uma += prob;
            (cand_dt, crate::core::shard::StorageTier::UmaPinned, b_cand)
        } else if uma_pinned_bytes + uma_cache_bytes + b_mid <= uma_expert_budget_bytes
            && rank < mid_cutoff
        {
            uma_cache_bytes += b_mid;
            router_mass_in_uma += prob;
            (
                mid_prec_dtype,
                crate::core::shard::StorageTier::UmaCache,
                b_mid,
            )
        } else if uma_pinned_bytes + uma_cache_bytes + b_cold <= uma_expert_budget_bytes {
            uma_cache_bytes += b_cold;
            router_mass_in_uma += prob;
            (
                cold_prec_dtype,
                crate::core::shard::StorageTier::UmaCache,
                b_cold,
            )
        } else {
            ssd_cold_bytes += b_cold;
            (
                cold_prec_dtype,
                crate::core::shard::StorageTier::SsdColdTail,
                b_cold,
            )
        };

        entries[e_idx] = ExpertMixedPrecisionEntry {
            expert_idx: e_idx,
            router_prob: prob,
            dtype: dt,
            storage_tier: tier,
            bytes,
        };
    }

    let total_bytes = uma_pinned_bytes + uma_cache_bytes + ssd_cold_bytes;
    let total_params = (n_exp as u64) * (rows as u64) * (cols as u64);
    let average_bpw = if total_params > 0 {
        (total_bytes as f64 * 8.0) / (total_params as f64)
    } else {
        0.0
    };

    ExpertMixedPrecisionPlan {
        entries,
        uma_pinned_bytes,
        uma_cache_bytes,
        ssd_cold_bytes,
        average_bpw,
        router_mass_in_uma,
    }
}
fn allowed_ladder(
    spec: &TensorPlanSpec,
    workload: WorkloadClass,
    dynamic_hq: bool,
    prefer_dq3x_over_dq3: bool,
) -> Vec<DType> {
    let is_moe = spec.count > 1 || spec.name.contains("_exps.");
    let protect_floor = dynamic_hq || workload.is_precision_sensitive();
    let raw: &[DType] = if is_moe {
        // Keep MoE experts strictly within kernel-supported {Q8_0, DQ4, DQ3, DQ2}.
        match spec.role {
            TensorRole::LockedF32 => &[DType::F32],
            TensorRole::AttnValueOrOutput | TensorRole::Indexer => &[DType::Q8_0, DType::DQ4],
            TensorRole::SuperWeightDownProj if protect_floor || spec.is_super_weight => {
                &[DType::Q8_0, DType::DQ4]
            }
            TensorRole::SharedExpertOrDenseLead
            | TensorRole::SuperWeightDownProj
            | TensorRole::DownProj
            | TensorRole::EdgeLayerFfn => &[DType::Q8_0, DType::DQ4, DType::DQ3],
            TensorRole::BulkFfnOrExpert if spec.is_super_weight && dynamic_hq => {
                &[DType::Q8_0, DType::DQ4, DType::DQ3]
            }
            TensorRole::BulkFfnOrExpert => &[DType::Q8_0, DType::DQ4, DType::DQ3, DType::DQ2],
            _ => &[DType::Q8_0, DType::DQ4],
        }
    } else {
        match spec.role {
            TensorRole::LockedF32 => &[DType::F32],
            TensorRole::LmHead => &[DType::Q8_0, DType::DQ6, DType::DQ5, DType::DQ4],
            TensorRole::TokenEmbedding => &[DType::Q8_0],
            // Output / value / SSM / gate / PLE / HC up-down projections never drop below DQ4.
            TensorRole::Indexer | TensorRole::AttnValueOrOutput => {
                &[DType::Q8_0, DType::DQ8, DType::DQ6, DType::DQ5, DType::DQ4]
            }
            TensorRole::SharedExpertOrDenseLead => {
                if protect_floor {
                    &[DType::Q8_0, DType::DQ6, DType::DQ5, DType::DQ4]
                } else {
                    &[
                        DType::Q8_0,
                        DType::DQ6,
                        DType::DQ5,
                        DType::DQ4,
                        DType::DQ3X,
                        DType::DQ3,
                    ]
                }
            }
            TensorRole::SuperWeightDownProj => {
                if protect_floor || spec.is_super_weight {
                    &[DType::Q8_0, DType::DQ6, DType::DQ5, DType::DQ4]
                } else {
                    &[
                        DType::Q8_0,
                        DType::DQ6,
                        DType::DQ5,
                        DType::DQ4,
                        DType::DQ3X,
                        DType::DQ3,
                    ]
                }
            }
            TensorRole::DownProj | TensorRole::AttnQuery | TensorRole::EdgeLayerFfn => {
                if protect_floor || spec.is_super_weight {
                    &[DType::Q8_0, DType::DQ6, DType::DQ5, DType::DQ4]
                } else {
                    &[
                        DType::Q8_0,
                        DType::DQ6,
                        DType::DQ5,
                        DType::DQ4,
                        DType::DQ3X,
                        DType::DQ3,
                    ]
                }
            }
            TensorRole::BulkFfnOrExpert => {
                if spec.is_super_weight && dynamic_hq {
                    &[DType::Q8_0, DType::DQ6, DType::DQ5, DType::DQ4]
                } else if prefer_dq3x_over_dq3 {
                    // Prefer outlier-protected 3.50-bpw DQ3X over raw 3.25-bpw DQ3 on dense
                    // bulk FFN layers whenever budget allows, eliminating 3-bit tail noise.
                    &[DType::Q8_0, DType::DQ6, DType::DQ5, DType::DQ4, DType::DQ3X]
                } else {
                    &[
                        DType::Q8_0,
                        DType::DQ6,
                        DType::DQ5,
                        DType::DQ4,
                        DType::DQ3X,
                        DType::DQ3,
                    ]
                }
            }
        }
    };

    let mut out: Vec<DType> = raw
        .iter()
        .copied()
        .filter(|&dt| is_dtype_valid_for_shape(dt, spec.rows, spec.cols))
        .collect();
    if out.is_empty() {
        out.push(if spec.role == TensorRole::LockedF32 {
            DType::F32
        } else {
            DType::BF16
        });
    }
    out
}
struct PackedWeights {
    dtypes: Vec<DType>,
    weights_bytes: u64,
    fits_weight_budget: bool,
}

pub(super) fn spec_weighted_loss(spec: &TensorPlanSpec, workload: WorkloadClass, dt: DType) -> f64 {
    let params = spec.total_params().max(1) as f64;
    let dist = spec.blended_distortion_for(dt);
    let role_sens = role_sensitivity(spec.role, workload);
    let boost = spec.sensitivity_boost.clamp(0.5, 4.0);
    let sw_mult = if spec.is_super_weight { 4.0 } else { 1.0 };
    if let Some(kld) = spec.empirical_kld.as_ref().and_then(|m| m.get(&dt)) {
        // Anchor tail-aware empirical KLD (`kld_mean + 0.25*kld_p99 + 0.10*kld_max`) to the
        // tensor's monotonic weight-space distortion `dist` with a bounded amplification factor so
        // layer-to-layer quadratic proxy skew cannot crush edge/bulk FFN tensors to 3-bit to fund
        // marginal DQ5->DQ6 upgrades elsewhere.
        let kld_gain = if dist > 1e-9 {
            (kld.composite_loss() / dist).clamp(0.5, 6.0)
        } else {
            1.0
        };
        return role_sens * boost * kld_gain * sw_mult * dist * params;
    }
    let kld_mult = spec.layer_kld_sensitivity.clamp(0.5, 64.0);
    let sens = role_sens * boost * kld_mult * sw_mult;
    sens * dist * params
}

fn pack_weights_rco(
    specs: &[TensorPlanSpec],
    ladders: &[Vec<DType>],
    workload: WorkloadClass,
    weight_budget: u64,
) -> PackedWeights {
    let greedy = pack_weights_knapsack(specs, ladders, workload, weight_budget);
    let name_to_idx: HashMap<&str, usize> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| (s.name.as_str(), i))
        .collect();

    // Group coupled MoE gate_exps + up_exps pairs together so they share identical dtypes.
    let mut visited = vec![false; specs.len()];
    let mut groups: Vec<RcoGroup> = Vec::new();
    let mut group_members: Vec<Vec<usize>> = Vec::new();
    for (i, s) in specs.iter().enumerate() {
        if visited[i] {
            continue;
        }
        let mut members = vec![i];
        visited[i] = true;
        if let Some(mate_name) = s
            .name
            .strip_suffix("ffn_gate_exps.weight")
            .map(|p| format!("{p}ffn_up_exps.weight"))
            .or_else(|| {
                s.name
                    .strip_suffix("ffn_up_exps.weight")
                    .map(|p| format!("{p}ffn_gate_exps.weight"))
            })
            && let Some(&sib) = name_to_idx.get(mate_name.as_str())
            && !visited[sib]
            && ladders[i] == ladders[sib]
        {
            visited[sib] = true;
            members.push(sib);
        }
        let k_len = ladders[i].len();
        let mut costs = vec![0u64; k_len];
        let mut losses = vec![0.0f64; k_len];
        for (k, &dt) in ladders[i].iter().enumerate() {
            for &m in &members {
                costs[k] = costs[k].saturating_add(specs[m].bytes_for(dt));
                losses[k] += spec_weighted_loss(&specs[m], workload, dt);
            }
        }
        groups.push(RcoGroup { costs, losses });
        group_members.push(members);
    }

    let rco = solve_rco_allocation(&groups, weight_budget, &RcoConfig::default());
    let mut rco_dtypes = vec![DType::F32; specs.len()];
    for (g_idx, &choice) in rco.choices.iter().enumerate() {
        let members = &group_members[g_idx];
        let dt = ladders[members[0]][choice];
        for &m in members {
            rco_dtypes[m] = dt;
        }
    }
    let greedy_loss: f64 = specs
        .iter()
        .zip(greedy.dtypes.iter())
        .map(|(s, &dt)| spec_weighted_loss(s, workload, dt))
        .sum();
    let rco_fits = rco.fits;

    if (rco_fits && !greedy.fits_weight_budget)
        || (rco_fits == greedy.fits_weight_budget && rco.total_loss < greedy_loss - 1e-12)
    {
        PackedWeights {
            dtypes: rco_dtypes,
            weights_bytes: rco.total_cost,
            fits_weight_budget: rco_fits,
        }
    } else {
        greedy
    }
}

fn pack_weights(
    specs: &[TensorPlanSpec],
    ladders: &[Vec<DType>],
    workload: WorkloadClass,
    weight_budget: u64,
    solver: BudgetAllocationSolver,
) -> PackedWeights {
    match solver {
        BudgetAllocationSolver::Greedy => {
            pack_weights_knapsack(specs, ladders, workload, weight_budget)
        }
        BudgetAllocationSolver::Rco => pack_weights_rco(specs, ladders, workload, weight_budget),
    }
}
fn pack_weights_knapsack(
    specs: &[TensorPlanSpec],
    ladders: &[Vec<DType>],
    workload: WorkloadClass,
    weight_budget: u64,
) -> PackedWeights {
    let name_to_idx: HashMap<&str, usize> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| (s.name.as_str(), i))
        .collect();
    // Fused MoE Stage-1 kernels require ffn_gate_exps and ffn_up_exps on the same layer
    // to share an identical packed DType.
    let mut moe_sibling: HashMap<usize, usize> = HashMap::new();
    for (i, s) in specs.iter().enumerate() {
        if let Some(mate_name) = s
            .name
            .strip_suffix("ffn_gate_exps.weight")
            .map(|p| format!("{p}ffn_up_exps.weight"))
            .or_else(|| {
                s.name
                    .strip_suffix("ffn_up_exps.weight")
                    .map(|p| format!("{p}ffn_gate_exps.weight"))
            })
            && let Some(&sib) = name_to_idx.get(mate_name.as_str())
            && ladders[i] == ladders[sib]
        {
            moe_sibling.insert(i, sib);
        }
    }

    let mut ladder_pos = vec![0usize; specs.len()];
    let mut current_bytes: Vec<u64> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| s.bytes_for(ladders[i][0]))
        .collect();
    let mut total_bytes: u64 = current_bytes.iter().sum();

    while total_bytes > weight_budget {
        let mut best_idx: Option<usize> = None;
        let mut best_cost_per_byte = f64::INFINITY;

        for (i, spec) in specs.iter().enumerate() {
            let pos = ladder_pos[i];
            if pos + 1 >= ladders[i].len() {
                continue;
            }
            let cur_dt = ladders[i][pos];
            let next_dt = ladders[i][pos + 1];
            let cur_b = current_bytes[i];
            let next_b = spec.bytes_for(next_dt);
            if next_b >= cur_b {
                continue;
            }
            let saved = (cur_b - next_b) as f64;
            let delta_loss = (spec_weighted_loss(spec, workload, next_dt)
                - spec_weighted_loss(spec, workload, cur_dt))
            .max(1e-9);
            let cost_per_byte = delta_loss / saved;
            if cost_per_byte < best_cost_per_byte {
                best_cost_per_byte = cost_per_byte;
                best_idx = Some(i);
            }
        }

        let Some(idx) = best_idx else {
            break;
        };
        ladder_pos[idx] += 1;
        let new_b = specs[idx].bytes_for(ladders[idx][ladder_pos[idx]]);
        total_bytes = total_bytes - current_bytes[idx] + new_b;
        current_bytes[idx] = new_b;

        if let Some(&sib) = moe_sibling.get(&idx)
            && ladder_pos[sib] < ladder_pos[idx]
        {
            ladder_pos[sib] = ladder_pos[idx];
            let new_sib_b = specs[sib].bytes_for(ladders[sib][ladder_pos[sib]]);
            total_bytes = total_bytes - current_bytes[sib] + new_sib_b;
            current_bytes[sib] = new_sib_b;
        }
    }

    let dtypes = ladders
        .iter()
        .enumerate()
        .map(|(i, lad)| lad[ladder_pos[i]])
        .collect();
    PackedWeights {
        dtypes,
        weights_bytes: total_bytes,
        fits_weight_budget: total_bytes <= weight_budget,
    }
}
/// Solve a joint weight-precision + KV-cache memory plan under a hard per-node LLM memory ceiling
/// using the default [`BudgetAllocationSolver::Rco`] solver.
pub fn solve_budget_quant_plan(input: &BudgetPlanInput) -> BudgetQuantPlan {
    solve_budget_quant_plan_with_solver(input, BudgetAllocationSolver::Rco)
}

/// Solve a joint weight-precision + KV-cache memory plan using the selected [`BudgetAllocationSolver`].
pub fn solve_budget_quant_plan_with_solver(
    input: &BudgetPlanInput,
    solver: BudgetAllocationSolver,
) -> BudgetQuantPlan {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    let budget_bytes = input.budget_bytes_per_node;
    let reserve_bytes = input.reserve_bytes_per_node.unwrap_or(0);
    let usable = budget_bytes.saturating_sub(reserve_bytes);
    let scratch_bytes = input
        .scratch_bytes_per_node
        .unwrap_or(((usable as f64) * 0.10) as u64)
        .clamp(256 * MIB, 2 * GIB)
        .min(usable / 2);

    let total_params: u64 = input.tensors.iter().map(TensorPlanSpec::total_params).sum();
    let available_after_scratch = usable.saturating_sub(scratch_bytes);
    let max_weight_budget = available_after_scratch
        .saturating_sub(input.kv_bytes_q8_per_node.min(input.kv_bytes_q4h_per_node));
    let est_max_bpw = if total_params > 0 {
        (max_weight_budget as f64 * 8.0) / (total_params as f64)
    } else {
        0.0
    };
    let prefer_dq3x_initial = input.dynamic_hq && est_max_bpw >= 3.6;

    let solve_for_ladders = |prefer_dq3x: bool| -> (PackedWeights, KvRecommendation) {
        let ladders: Vec<Vec<DType>> = input
            .tensors
            .iter()
            .map(|s| allowed_ladder(s, input.workload, input.dynamic_hq, prefer_dq3x))
            .collect();

        // Phase 1: Try high-fidelity Q8_0 KV cache first.
        let q8_weight_budget = available_after_scratch.saturating_sub(input.kv_bytes_q8_per_node);
        let q8_pack = pack_weights(
            &input.tensors,
            &ladders,
            input.workload,
            q8_weight_budget,
            solver,
        );
        let q8_bpw = if total_params > 0 {
            (q8_pack.weights_bytes as f64 * 8.0) / (total_params as f64)
        } else {
            0.0
        };
        let q8_fits = q8_pack.fits_weight_budget
            && (q8_pack.weights_bytes + input.kv_bytes_q8_per_node <= available_after_scratch);

        // Phase 2: Consider stepping KV down to Hadamard Q4_H if Q8_0 KV doesn't fit or forces weights < 4.25 bpw
        // AND static weights are at/above the ~4.2 GiB eviction boundary.
        let q4h_available = input.kv_bytes_q4h_per_node < input.kv_bytes_q8_per_node;
        let should_try_q4h = q4h_available
            && (!q8_fits
                || (q8_bpw < 4.25 && q8_pack.weights_bytes >= WEIGHT_EVICTION_THRESHOLD_BYTES));

        if should_try_q4h {
            let q4h_weight_budget =
                available_after_scratch.saturating_sub(input.kv_bytes_q4h_per_node);
            let q4h_pack = pack_weights(
                &input.tensors,
                &ladders,
                input.workload,
                q4h_weight_budget,
                solver,
            );
            let q4h_bpw = if total_params > 0 {
                (q4h_pack.weights_bytes as f64 * 8.0) / (total_params as f64)
            } else {
                0.0
            };
            let q4h_fits = q4h_pack.fits_weight_budget
                && (q4h_pack.weights_bytes + input.kv_bytes_q4h_per_node
                    <= available_after_scratch);

            if q4h_pack.weights_bytes < WEIGHT_EVICTION_THRESHOLD_BYTES && q8_fits {
                (
                    q8_pack,
                    KvRecommendation {
                        dtype_name: "q8".to_owned(),
                        bytes_per_node: input.kv_bytes_q8_per_node,
                        eviction_preferred: true,
                        rationale: "Static weights are below the ~4.2 GiB threshold; keep Q8 KV and prefer token eviction (StreamingLLM/R-KV) over aggressive KV quantization.".to_owned(),
                    },
                )
            } else if q4h_fits && (!q8_fits || q4h_bpw > q8_bpw + 0.15) {
                (
                    q4h_pack,
                    KvRecommendation {
                        dtype_name: "q4".to_owned(),
                        bytes_per_node: input.kv_bytes_q4h_per_node,
                        eviction_preferred: false,
                        rationale: format!(
                            "Hadamard Q4 KV frees {:.2} GiB at ctx={} (conc={}) to keep weights at {:.2} bpw.",
                            (input.kv_bytes_q8_per_node - input.kv_bytes_q4h_per_node) as f64
                                / (GIB as f64),
                            input.context_len,
                            input.concurrency,
                            q4h_bpw,
                        ),
                    },
                )
            } else {
                (
                    q4h_pack,
                    KvRecommendation {
                        dtype_name: "q4".to_owned(),
                        bytes_per_node: input.kv_bytes_q4h_per_node,
                        eviction_preferred: false,
                        rationale:
                            "Using minimum-footprint Q4 KV cache to maximize budget headroom."
                                .to_owned(),
                    },
                )
            }
        } else {
            let eviction_preferred = q8_pack.weights_bytes < WEIGHT_EVICTION_THRESHOLD_BYTES;
            let rationale = if eviction_preferred {
                "Weights < ~4.2 GiB threshold: keep Q8 KV and apply token eviction before lower-bit KV quant.".to_owned()
            } else {
                format!(
                    "Q8 KV fits cleanly within budget at ctx={} (conc={}) for near-lossless attention.",
                    input.context_len, input.concurrency
                )
            };
            (
                q8_pack,
                KvRecommendation {
                    dtype_name: "q8".to_owned(),
                    bytes_per_node: input.kv_bytes_q8_per_node,
                    eviction_preferred,
                    rationale,
                },
            )
        }
    };

    let (mut chosen_pack, mut kv_rec) = solve_for_ladders(prefer_dq3x_initial);
    // If omitting DQ3 on dense bulk FFN pushed total bytes over budget, fall back to include DQ3.
    if prefer_dq3x_initial
        && reserve_bytes + scratch_bytes + kv_rec.bytes_per_node + chosen_pack.weights_bytes
            > budget_bytes
    {
        let (fb_pack, fb_kv) = solve_for_ladders(false);
        if fb_pack.weights_bytes + fb_kv.bytes_per_node
            < chosen_pack.weights_bytes + kv_rec.bytes_per_node
        {
            chosen_pack = fb_pack;
            kv_rec = fb_kv;
        }
    }

    let mut tensor_dtypes = HashMap::with_capacity(input.tensors.len());
    let mut dtype_param_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut protected_params = 0u64;
    let mut super_weight_tensors = Vec::new();
    let mut empirical_kld_tensors = 0usize;

    for (spec, &dt) in input.tensors.iter().zip(chosen_pack.dtypes.iter()) {
        tensor_dtypes.insert(spec.name.clone(), dt);
        let p = spec.total_params();
        *dtype_param_counts.entry(dt.name().to_owned()).or_insert(0) += p;
        if spec.is_super_weight {
            super_weight_tensors.push(spec.name.clone());
        }
        if spec.empirical_kld.as_ref().is_some_and(|m| !m.is_empty()) {
            empirical_kld_tensors += 1;
        }

        let is_protected_role = spec.is_super_weight
            || matches!(
                spec.role,
                TensorRole::LmHead
                    | TensorRole::TokenEmbedding
                    | TensorRole::Indexer
                    | TensorRole::AttnValueOrOutput
                    | TensorRole::SharedExpertOrDenseLead
                    | TensorRole::SuperWeightDownProj
            );
        let is_high_prec = matches!(
            dt,
            DType::F32
                | DType::F16
                | DType::BF16
                | DType::Q8_0
                | DType::DQ8
                | DType::DQ6
                | DType::DQ5
                | DType::DQ4R
                | DType::DQ4
        );
        if is_protected_role && is_high_prec {
            protected_params += p;
        }
    }

    let weights_bytes = chosen_pack.weights_bytes;
    let total_bytes = reserve_bytes + scratch_bytes + kv_rec.bytes_per_node + weights_bytes;
    let fits = total_bytes <= budget_bytes;
    let effective_bpw = if total_params > 0 {
        (weights_bytes as f64 * 8.0) / (total_params as f64)
    } else {
        0.0
    };
    let protected_param_fraction = if total_params > 0 {
        (protected_params as f64) / (total_params as f64)
    } else {
        0.0
    };
    let below_4_2_gib_threshold = weights_bytes < WEIGHT_EVICTION_THRESHOLD_BYTES;

    let mut advisories = Vec::new();
    if !fits {
        let deficit_gib = (total_bytes - budget_bytes) as f64 / (GIB as f64);
        advisories.push(format!(
            "OVER BUDGET by {deficit_gib:.2} GiB/node: increase --tp, shorten --ctx, or select a smaller model tier."
        ));
    }
    if input.workload.is_precision_sensitive()
        && effective_bpw < input.workload.preferred_min_bulk_bpw()
    {
        if effective_bpw < 4.25 {
            advisories.push(format!(
                "Workload '{}' at {:.2} bpw crosses below the 4-bit reasoning floor: ICLR 2026 Pareto results show a smaller 8-bit model outperforms a compressed sub-4-bit model on math, code, and JSON.",
                input.workload.as_str(),
                effective_bpw
            ));
        } else {
            advisories.push(format!(
                "Workload '{}' is packed to {:.2} bpw (< 6.5 bpw); verify MATH/code/JSON retention against a smaller Q8_0 model under the same memory ceiling.",
                input.workload.as_str(),
                effective_bpw
            ));
        }
    }
    if effective_bpw < 4.0 && total_params > 0 {
        advisories.push(format!(
            "Sub-4-bit regime ({effective_bpw:.2} bpw): PTQ quality drops steeply across the 4->3-bit knee; calibrate with multi-domain 2048-4096 token --imatrix sequences and gate with KLD_99."
        ));
    }
    if let Some(d_n) = input.overtraining_d_over_n
        && d_n > 1000.0
        && effective_bpw < 6.0
    {
        advisories.push(format!(
            "High overtraining ratio D/N={d_n:.0} (>1000): precision scaling laws predict steeper PTQ degradation below 6 bpw; protect attention/down_proj and validate tail KLD_99."
        ));
    }
    if kv_rec.eviction_preferred {
        advisories.push(
            "Static weights < ~4.2 GiB threshold: allocate extra memory to higher-precision weights and use KV token eviction rather than sub-8-bit KV quantization.".to_owned(),
        );
    }
    let exceeds_fast_interleaved = input
        .fast_interleaved_bytes
        .is_some_and(|fast| fast > 0 && total_bytes > fast);
    if let Some(fast) = input.fast_interleaved_bytes
        && exceeds_fast_interleaved
    {
        advisories.push(format!(
            "Asymmetrical / Flex Mode notice: planned resident footprint ({:.2} GiB) exceeds fast interleaved zone ({:.2} GiB); cold expert tail will spill into lower-bandwidth single-channel RAM.",
            total_bytes as f64 / (GIB as f64),
            fast as f64 / (GIB as f64),
        ));
    }

    let super_weight_count = super_weight_tensors.len();
    BudgetQuantPlan {
        fits,
        workload: input.workload,
        budget_bytes,
        reserve_bytes,
        scratch_bytes,
        kv: kv_rec,
        weights_bytes,
        total_bytes,
        total_params,
        effective_bpw,
        protected_param_fraction,
        below_4_2_gib_threshold,
        exceeds_fast_interleaved,
        dynamic_hq: input.dynamic_hq,
        super_weight_count,
        super_weight_tensors,
        empirical_kld_tensors,
        tensor_dtypes,
        dtype_param_counts,
        advisories,
    }
}
