use super::{ModelTensorInventory, collect_model_tensor_inventory};
use crate::quant::SensitivityProfile;
use anyhow::Result;
use dubu_core::core::{
    BudgetPlanInput, BudgetQuantPlan, DType, DeviceProfile, ImatrixTable, TensorPlanSpec,
    WorkloadClass, classify_tensor_role, solve_budget_quant_plan,
};
use dubu_kv::kv::KvDType;
use dubu_models::models::{ModelArch, ModelConfig};

/// Build a budget-constrained mixed-precision weight & KV cache plan for `config`
/// targeting the canonical `.dubu` offset-binary Row-Quad ladder.
#[allow(clippy::too_many_arguments)]
pub fn build_model_budget_plan(
    config: &ModelConfig,
    tp: usize,
    budget_gb: f64,
    workload: WorkloadClass,
    ctx: usize,
    batch: usize,
    d_over_n: Option<f64>,
    imatrix: Option<&ImatrixTable>,
) -> Result<BudgetQuantPlan> {
    build_model_budget_plan_with_calibration(
        config, tp, budget_gb, workload, ctx, batch, d_over_n, imatrix, None,
    )
}

/// Build a budget-constrained mixed-precision plan incorporating optional empirical distortions
/// and per-layer/per-tensor KLD sensitivity overrides.
#[allow(clippy::too_many_arguments)]
pub fn build_model_budget_plan_with_calibration(
    config: &ModelConfig,
    tp: usize,
    budget_gb: f64,
    workload: WorkloadClass,
    ctx: usize,
    batch: usize,
    d_over_n: Option<f64>,
    imatrix: Option<&ImatrixTable>,
    sensitivity: Option<&SensitivityProfile>,
) -> Result<BudgetQuantPlan> {
    build_model_budget_plan_for_recipe(
        config,
        tp,
        budget_gb,
        workload,
        ctx,
        batch,
        d_over_n,
        imatrix,
        sensitivity,
        false,
    )
}

/// Build a budget-constrained mixed-precision plan with optional DynamicHq floor guards,
/// empirical KLD/Max-KLD telemetry, and super-weight protection.
#[allow(clippy::too_many_arguments)]
pub fn build_model_budget_plan_for_recipe(
    config: &ModelConfig,
    tp: usize,
    budget_gb: f64,
    workload: WorkloadClass,
    ctx: usize,
    batch: usize,
    d_over_n: Option<f64>,
    imatrix: Option<&ImatrixTable>,
    sensitivity: Option<&SensitivityProfile>,
    dynamic_hq: bool,
) -> Result<BudgetQuantPlan> {
    let tp = tp.max(1);
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let inventory = collect_model_tensor_inventory(config, tp);
    let tensors = build_tensor_plan_specs(inventory, n_layers, n_dense_lead, imatrix, sensitivity);

    let eff_ctx = ctx.max(16);
    let (kv_q8_single, kv_q4h_single) = estimate_kv_bytes_per_node(config, tp, eff_ctx);
    let batch_mult = batch.max(1) as u64;
    let budget_bytes_per_node = (budget_gb.max(0.5) * 1024.0 * 1024.0 * 1024.0) as u64;
    let topo = dubu_core::core::MemoryTopology::detect();
    let fast_interleaved_bytes = if topo.is_asymmetrical {
        Some(topo.fast_interleaved_bytes)
    } else {
        None
    };

    let mut plan = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node,
        reserve_bytes_per_node: Some(0),
        scratch_bytes_per_node: None,
        kv_bytes_q8_per_node: kv_q8_single.saturating_mul(batch_mult),
        kv_bytes_q4h_per_node: kv_q4h_single.saturating_mul(batch_mult),
        workload,
        context_len: eff_ctx,
        concurrency: batch.max(1),
        overtraining_d_over_n: d_over_n,
        fast_interleaved_bytes,
        dynamic_hq,
        tensors,
    });
    if config.n_experts > 0 && n_layers > n_dense_lead {
        append_moe_advisory(&mut plan, config, tp, budget_bytes_per_node, imatrix);
    }
    Ok(plan)
}

fn build_tensor_plan_specs(
    inventory: ModelTensorInventory,
    n_layers: usize,
    n_dense_lead: usize,
    imatrix: Option<&ImatrixTable>,
    sensitivity: Option<&SensitivityProfile>,
) -> Vec<TensorPlanSpec> {
    let boost = |name: &str, cols: usize, n_exp: usize| -> f64 {
        imatrix.map_or(1.0, |im| im.tensor_sensitivity_boost(name, cols, n_exp))
    };

    let mut tensors = Vec::with_capacity(inventory.tensors.len());
    for entry in inventory.tensors {
        let role = entry.role_override.unwrap_or_else(|| {
            classify_tensor_role(&entry.name, entry.layer_idx, n_layers, n_dense_lead)
        });
        let sb = boost(&entry.name, entry.cols, entry.count);
        let mut spec = TensorPlanSpec::new(
            entry.name.clone(),
            role,
            entry.rows,
            entry.cols,
            entry.count,
            sb,
        );
        if entry.role_override.is_none()
            && let Some(prof) = sensitivity
        {
            spec.layer_kld_sensitivity = prof.tensor_kld_multiplier(&entry.name, entry.layer_idx);
            if let Some(emp) = prof.empirical_distortions.get(&entry.name) {
                spec.empirical_distortions = Some(emp.clone());
            }
            if let Some(worst) = prof.worst_row_distortions.get(&entry.name) {
                spec.worst_row_distortions = Some(worst.clone());
            }
            if let Some(kld) = prof.empirical_kld.get(&entry.name) {
                spec.empirical_kld = Some(kld.clone());
            }
            spec.is_super_weight = prof.is_super_weight(&entry.name);
        }
        tensors.push(spec);
    }
    tensors
}

fn estimate_kv_bytes_per_node(config: &ModelConfig, tp: usize, eff_ctx: usize) -> (u64, u64) {
    let profile = DeviceProfile::detect("generic", "cpu", 64, 32768, true, true);
    let mut tp_cfg = config.clone();
    if tp > 1 {
        tp_cfg.n_kv_heads = (tp_cfg.n_kv_heads / tp).max(1);
        tp_cfg.frontier.gemma4.n_kv_heads_swa = (tp_cfg.frontier.gemma4.n_kv_heads_swa / tp).max(1);
        tp_cfg.frontier.gemma4.n_kv_heads_global =
            (tp_cfg.frontier.gemma4.n_kv_heads_global / tp).max(1);
    }
    let kv_q8_single = if config.arch == ModelArch::Ernie55 {
        let base_kv = tp_cfg
            .kv_cache_config(&profile, eff_ctx, KvDType::F16)
            .map_or(0, |c| c.total_bytes());
        let e55 = &config.frontier.ernie55;
        let comp_b: u64 = (0..config.n_layers)
            .map(|l| {
                let r = e55.compress_ratios.get(l).copied().unwrap_or(128);
                if let Some(q) = eff_ctx.checked_div(r) {
                    (q as u64) * (e55.hca_head_dim as u64) * 4
                } else {
                    (eff_ctx as u64) * (e55.indexer_head_dim as u64) * 4
                }
            })
            .sum();
        base_kv + comp_b
    } else {
        tp_cfg
            .kv_cache_config(&profile, eff_ctx, KvDType::Q8)
            .map_or(0, |c| c.total_bytes())
    };
    let kv_q4h_single = if matches!(
        config.arch,
        ModelArch::Inkling2 | ModelArch::Inkling2Loop | ModelArch::Ernie55 | ModelArch::NemoChonk
    ) {
        kv_q8_single
    } else {
        tp_cfg
            .kv_cache_config(&profile, eff_ctx, KvDType::Q4)
            .map_or(kv_q8_single, |c| c.total_bytes())
    };
    (kv_q8_single, kv_q4h_single)
}

fn append_moe_advisory(
    plan: &mut BudgetQuantPlan,
    config: &ModelConfig,
    tp: usize,
    budget_bytes_per_node: u64,
    imatrix: Option<&ImatrixTable>,
) {
    let h = config.hidden_size;
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let ex_inter = (config.expert_intermediate_size / tp).max(1);
    let n_exp = config.n_experts;
    let mut avg_probs = vec![0.0f64; n_exp];
    let mut prob_layers = 0usize;
    if let Some(im) = imatrix {
        for l in n_dense_lead..n_layers {
            if let Some(lp) = im
                .expert_router_probs(&format!("blk.{l}.ffn_gate_exps.weight"), n_exp)
                .or_else(|| im.expert_router_probs(&format!("blk.{l}.ffn_up_exps.weight"), n_exp))
            {
                for (dst, &p) in avg_probs.iter_mut().zip(lp.iter()) {
                    *dst += p;
                }
                prob_layers += 1;
            }
        }
    }
    let (router_probs, router_source) = if prob_layers > 0 {
        let inv = 1.0 / (prob_layers as f64);
        for p in &mut avg_probs {
            *p *= inv;
        }
        (avg_probs, "imatrix")
    } else {
        let zipf: Vec<f64> = (0..n_exp)
            .map(|e| 1.0 / ((e + 1) as f64).powf(0.85))
            .collect();
        (zipf, "zipf-prior")
    };
    let moe_uma_budget = plan.weights_bytes.min(budget_bytes_per_node) / 2;
    let exp_plan = dubu_core::core::solve_expert_mixed_precision_plan(
        ex_inter,
        h,
        &router_probs,
        moe_uma_budget.max(1),
        DType::DQ4,
        DType::DQ3,
        DType::DQ2,
    );
    let hot_cnt = exp_plan
        .entries
        .iter()
        .filter(|e| e.dtype == DType::DQ4)
        .count();
    let mid_cnt = exp_plan
        .entries
        .iter()
        .filter(|e| e.dtype == DType::DQ3)
        .count();
    let cold_cnt = exp_plan
        .entries
        .iter()
        .filter(|e| e.dtype == DType::DQ2)
        .count();
    plan.advisories.push(format!(
        "MoE mixed-precision plan (4.25/3.25/2.25 bpw across {n_exp} experts, router={router_source}): hot(DQ4)={hot_cnt}, warm(DQ3)={mid_cnt}, cold_ssd(DQ2)={cold_cnt}, avg={:.2} bpw, uma_mass={:.1}%",
        exp_plan.average_bpw,
        exp_plan.router_mass_in_uma * 100.0,
    ));
}
