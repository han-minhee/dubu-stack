use super::*;

const GIB: u64 = 1024 * 1024 * 1024;

fn synthetic_dense_8b_specs(n_layers: usize, hidden: usize, inter: usize) -> Vec<TensorPlanSpec> {
    let mut specs = Vec::new();
    specs.push(TensorPlanSpec::new(
        "token_embd.weight",
        classify_tensor_role("token_embd.weight", None, n_layers, n_layers),
        128_256,
        hidden,
        1,
        1.0,
    ));
    specs.push(TensorPlanSpec::new(
        "output.weight",
        classify_tensor_role("output.weight", None, n_layers, n_layers),
        128_256,
        hidden,
        1,
        1.0,
    ));
    for l in 0..n_layers {
        for (suffix, rows, cols) in [
            ("attn_q.weight", hidden, hidden),
            ("attn_k.weight", hidden / 4, hidden),
            ("attn_v.weight", hidden / 4, hidden),
            ("attn_output.weight", hidden, hidden),
            ("ffn_gate.weight", inter, hidden),
            ("ffn_up.weight", inter, hidden),
            ("ffn_down.weight", hidden, inter),
        ] {
            let name = format!("blk.{l}.{suffix}");
            specs.push(TensorPlanSpec::new(
                name.clone(),
                classify_tensor_role(&name, Some(l), n_layers, n_layers),
                rows,
                cols,
                1,
                1.0,
            ));
        }
    }
    specs
}

#[test]
fn classify_protects_edge_and_super_weight_layers() {
    assert_eq!(
        classify_tensor_role("blk.0.ffn_gate_inp.weight", Some(0), 32, 0),
        TensorRole::LockedF32
    );
    assert_eq!(
        classify_tensor_role("output.weight", None, 32, 0),
        TensorRole::LmHead
    );
    assert_eq!(
        classify_tensor_role("blk.4.attn_v.weight", Some(4), 32, 0),
        TensorRole::AttnValueOrOutput
    );
    // Layer 0 (edge), layer 6 (multiple of 3), layer 31 (edge) down_proj are SuperWeightDownProj
    assert_eq!(
        classify_tensor_role("blk.0.ffn_down_exps.weight", Some(0), 32, 0),
        TensorRole::SuperWeightDownProj
    );
    assert_eq!(
        classify_tensor_role("blk.6.ffn_down_exps.weight", Some(6), 32, 0),
        TensorRole::SuperWeightDownProj
    );
    // Middle non-multiple-of-3 bulk gate is BulkFfnOrExpert
    assert_eq!(
        classify_tensor_role("blk.10.ffn_gate_exps.weight", Some(10), 32, 0),
        TensorRole::BulkFfnOrExpert
    );
    // DeepSeek V4.1 underscore tensor names must be protected instead of falling through
    for idx_name in [
        "blk.2.indexer_attn_k.weight",
        "blk.2.indexer_attn_q_b.weight",
        "blk.2.indexer_proj.weight",
        "blk.2.attn_comp_wkv.weight",
        "blk.2.attn_comp_wgate.weight",
    ] {
        assert_eq!(
            classify_tensor_role(idx_name, Some(2), 40, 0),
            TensorRole::Indexer,
            "{idx_name}"
        );
    }
    for attn_name in ["blk.0.attn_out_a.0.weight", "blk.0.attn_out_b.weight"] {
        assert_eq!(
            classify_tensor_role(attn_name, Some(0), 40, 0),
            TensorRole::AttnValueOrOutput,
            "{attn_name}"
        );
    }
}

#[test]
fn tight_8gb_vs_16gb_vs_32gb_budget_planner() {
    let specs = synthetic_dense_8b_specs(32, 4096, 14336);

    // 16 GiB Reasoning budget -> fits at ~8-bit (or mixed Q8_0/U_PROG24) with Q8_0 KV
    let plan_16 = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: 16 * GIB,
        reserve_bytes_per_node: Some(2 * GIB),
        scratch_bytes_per_node: Some(GIB),
        kv_bytes_q8_per_node: 2 * GIB,
        kv_bytes_q4h_per_node: GIB,
        workload: WorkloadClass::Reasoning,
        context_len: 32768,
        concurrency: 1,
        overtraining_d_over_n: Some(1800.0),
        fast_interleaved_bytes: None,
        dynamic_hq: false,
        tensors: specs.clone(),
    });
    assert!(plan_16.fits, "16 GiB plan should fit 8B model");
    assert!(plan_16.effective_bpw >= 6.0);
    assert_eq!(plan_16.tensor_dtypes["output.weight"], DType::Q8_0);

    // 8 GiB Knowledge budget at 64K ctx -> Q8_0 KV (4 GiB) doesn't fit 8B, so planner switches KV to Q4_H (~2.125 GiB)
    // while keeping lm_head and attn_v protected.
    let plan_8 = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: 8 * GIB,
        reserve_bytes_per_node: Some(GIB),
        scratch_bytes_per_node: Some(512 * 1024 * 1024),
        kv_bytes_q8_per_node: 4 * GIB,
        kv_bytes_q4h_per_node: 2 * GIB + 128 * 1024 * 1024,
        workload: WorkloadClass::Knowledge,
        context_len: 65536,
        concurrency: 1,
        overtraining_d_over_n: Some(1800.0),
        fast_interleaved_bytes: None,
        dynamic_hq: false,
        tensors: specs.clone(),
    });
    assert!(plan_8.fits, "8 GiB plan should fit 8B model with Q4 KV");
    assert_eq!(plan_8.kv.dtype_name, "q4");
    assert!(plan_8.effective_bpw < 5.0);
    assert!(matches!(
        plan_8.tensor_dtypes["output.weight"],
        DType::Q8_0 | DType::DQ6 | DType::DQ5 | DType::DQ4
    ));
    assert!(matches!(
        plan_8.tensor_dtypes["blk.5.attn_v.weight"],
        DType::Q8_0 | DType::DQ8 | DType::DQ6 | DType::DQ5 | DType::DQ4
    ));
}

#[test]
fn small_model_triggers_4_2_gib_eviction_advisory() {
    let specs = synthetic_dense_8b_specs(16, 2048, 5632);
    let plan = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: 8 * GIB,
        reserve_bytes_per_node: Some(GIB),
        scratch_bytes_per_node: Some(512 * 1024 * 1024),
        kv_bytes_q8_per_node: GIB,
        kv_bytes_q4h_per_node: 512 * 1024 * 1024,
        workload: WorkloadClass::Code,
        context_len: 16384,
        concurrency: 1,
        overtraining_d_over_n: None,
        fast_interleaved_bytes: None,
        dynamic_hq: false,
        tensors: specs,
    });
    assert!(plan.fits);
    assert!(plan.below_4_2_gib_threshold);
    assert!(plan.kv.eviction_preferred);
    assert_eq!(plan.kv.dtype_name, "q8");
}

#[test]
fn flex_mode_budget_flags_fast_zone_spill() {
    let specs = synthetic_dense_8b_specs(32, 4096, 14336);
    let plan = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: 56 * GIB,
        reserve_bytes_per_node: Some(6 * GIB),
        scratch_bytes_per_node: Some(GIB),
        kv_bytes_q8_per_node: 2 * GIB,
        kv_bytes_q4h_per_node: GIB,
        workload: WorkloadClass::Reasoning,
        context_len: 8192,
        concurrency: 1,
        overtraining_d_over_n: None,
        fast_interleaved_bytes: Some(16 * GIB),
        dynamic_hq: false,
        tensors: specs,
    });
    assert!(plan.fits);
    assert!(plan.exceeds_fast_interleaved);
    assert!(plan.advisories.iter().any(|a| a.contains("Flex Mode")));
}

#[test]
fn hard_roof_budget_does_not_subtract_hidden_reserve() {
    let specs = synthetic_dense_8b_specs(32, 4096, 14336);
    let plan = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: 14 * GIB,
        reserve_bytes_per_node: None,
        scratch_bytes_per_node: Some(GIB),
        kv_bytes_q8_per_node: 2 * GIB,
        kv_bytes_q4h_per_node: GIB,
        workload: WorkloadClass::Reasoning,
        context_len: 32768,
        concurrency: 1,
        overtraining_d_over_n: None,
        fast_interleaved_bytes: None,
        dynamic_hq: false,
        tensors: specs,
    });
    assert_eq!(plan.reserve_bytes, 0);
    assert!(plan.fits);
    assert!(plan.total_bytes <= 14 * GIB);
}

#[test]
fn moe_3d_tensors_use_canonical_rowquad_formats() {
    let specs = vec![
        TensorPlanSpec::new(
            "token_embd.weight",
            TensorRole::TokenEmbedding,
            151_936,
            2304,
            1,
            1.0,
        ),
        TensorPlanSpec::new(
            "blk.10.ffn_gate_exps.weight",
            TensorRole::BulkFfnOrExpert,
            1152,
            2304,
            128,
            1.0,
        ),
        TensorPlanSpec::new(
            "blk.10.ffn_up_exps.weight",
            TensorRole::BulkFfnOrExpert,
            1152,
            2304,
            128,
            1.2,
        ),
        TensorPlanSpec::new(
            "blk.10.ffn_down_exps.weight",
            TensorRole::EdgeLayerFfn,
            2304,
            1152,
            128,
            1.0,
        ),
    ];
    // Tight budget that forces compression of one member of the gate/up pair first
    let plan = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: 2 * GIB,
        reserve_bytes_per_node: Some(0),
        scratch_bytes_per_node: Some(256 * 1024 * 1024),
        kv_bytes_q8_per_node: 256 * 1024 * 1024,
        kv_bytes_q4h_per_node: 256 * 1024 * 1024,
        workload: WorkloadClass::General,
        context_len: 32768,
        concurrency: 1,
        overtraining_d_over_n: None,
        fast_interleaved_bytes: None,
        dynamic_hq: false,
        tensors: specs,
    });
    assert_eq!(plan.tensor_dtypes["token_embd.weight"], DType::Q8_0);
    assert_eq!(
        plan.tensor_dtypes["blk.10.ffn_gate_exps.weight"],
        plan.tensor_dtypes["blk.10.ffn_up_exps.weight"]
    );
    for name in [
        "blk.10.ffn_gate_exps.weight",
        "blk.10.ffn_up_exps.weight",
        "blk.10.ffn_down_exps.weight",
    ] {
        assert!(
            matches!(
                plan.tensor_dtypes[name],
                DType::Q8_0 | DType::DQ4 | DType::DQ3 | DType::DQ2
            ),
            "3D MoE tensor {name} assigned unsupported dtype: {:?}",
            plan.tensor_dtypes[name]
        );
    }
}

#[test]
fn budget_planner_never_assigns_two_bit_dense() {
    let specs = synthetic_dense_8b_specs(32, 4096, 14336);
    let plan = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: 2 * GIB,
        reserve_bytes_per_node: Some(256 * 1024 * 1024),
        scratch_bytes_per_node: Some(256 * 1024 * 1024),
        kv_bytes_q8_per_node: 512 * 1024 * 1024,
        kv_bytes_q4h_per_node: 256 * 1024 * 1024,
        workload: WorkloadClass::Knowledge,
        context_len: 8192,
        concurrency: 1,
        overtraining_d_over_n: None,
        fast_interleaved_bytes: None,
        dynamic_hq: false,
        tensors: specs,
    });
    assert!(
        !plan.fits,
        "2 GiB must not falsely claim to fit an 8B model"
    );
    assert!(
        plan.tensor_dtypes
            .values()
            .all(|&dt| !matches!(dt, DType::DQ2 | DType::DQ2_64)),
        "budget planner must never assign 2-bit DQ2* to dense tensors"
    );
}

#[test]
fn expert_mixed_precision_and_scaling_laws_behave_consistently() {
    // Recurrent state transition projections must lock to F32
    assert_eq!(
        classify_tensor_role("blk.3.ssm_dt.weight", Some(3), 48, 0),
        TensorRole::LockedF32
    );
    assert_eq!(
        classify_tensor_role("blk.3.deltanet_gate.weight", Some(3), 48, 0),
        TensorRole::LockedF32
    );

    // Scaling law degradation rises monotonically with D/N and drops with bit-width
    let d_low = estimate_ptq_degradation(3e9, 300e9, 4.25);
    let d_high = estimate_ptq_degradation(3e9, 6000e9, 4.25);
    let d_3bit = estimate_ptq_degradation(3e9, 6000e9, 3.25);
    assert!(d_high > d_low);
    assert!(d_3bit > d_high);

    // Zipfian MoE router distribution (alpha ~ 0.9) across 64 experts
    let probs: Vec<f64> = (1..=64).map(|k| 1.0 / (k as f64).powf(0.9)).collect();
    let rows = 1536usize;
    let cols = 4096usize;
    let uma_budget = 28 * exact_matrix_bytes(rows, cols, DType::DQ4);
    let plan = solve_expert_mixed_precision_plan(
        rows,
        cols,
        &probs,
        uma_budget,
        DType::DQ4,
        DType::DQ3,
        DType::DQ2,
    );
    assert_eq!(plan.entries.len(), 64);
    assert_eq!(plan.entries[0].dtype, DType::DQ4);
    assert_eq!(
        plan.entries[0].storage_tier,
        crate::core::shard::StorageTier::UmaPinned
    );
    assert_eq!(plan.entries[63].dtype, DType::DQ2);
    assert_eq!(
        plan.entries[63].storage_tier,
        crate::core::shard::StorageTier::SsdColdTail
    );
    assert!(plan.router_mass_in_uma >= 0.55);
    assert!(plan.average_bpw >= 2.25 && plan.average_bpw <= 3.60);
}

#[test]
fn budget_planner_uses_rowquad_formats() {
    let dense_specs = synthetic_dense_8b_specs(32, 4096, 14336);
    let plan_dense = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: 7 * GIB,
        reserve_bytes_per_node: Some(GIB),
        scratch_bytes_per_node: Some(512 * 1024 * 1024),
        kv_bytes_q8_per_node: GIB,
        kv_bytes_q4h_per_node: 512 * 1024 * 1024,
        workload: WorkloadClass::General,
        context_len: 8192,
        concurrency: 1,
        overtraining_d_over_n: None,
        fast_interleaved_bytes: None,
        dynamic_hq: false,
        tensors: dense_specs,
    });
    assert!(plan_dense.fits);
    assert_eq!(plan_dense.tensor_dtypes["token_embd.weight"], DType::Q8_0);

    let moe_specs = vec![
        TensorPlanSpec::new(
            "token_embd.weight",
            TensorRole::TokenEmbedding,
            151_936,
            2304,
            1,
            1.0,
        ),
        TensorPlanSpec::new(
            "blk.10.ffn_gate_exps.weight",
            TensorRole::BulkFfnOrExpert,
            1152,
            2304,
            128,
            1.0,
        ),
        TensorPlanSpec::new(
            "blk.10.ffn_up_exps.weight",
            TensorRole::BulkFfnOrExpert,
            1152,
            2304,
            128,
            1.0,
        ),
        TensorPlanSpec::new(
            "blk.10.ffn_down_exps.weight",
            TensorRole::EdgeLayerFfn,
            2304,
            1152,
            128,
            1.0,
        ),
    ];
    let plan_moe = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: 2 * GIB,
        reserve_bytes_per_node: Some(0),
        scratch_bytes_per_node: Some(256 * 1024 * 1024),
        kv_bytes_q8_per_node: 256 * 1024 * 1024,
        kv_bytes_q4h_per_node: 256 * 1024 * 1024,
        workload: WorkloadClass::General,
        context_len: 32768,
        concurrency: 1,
        overtraining_d_over_n: None,
        fast_interleaved_bytes: None,
        dynamic_hq: false,
        tensors: moe_specs,
    });
    assert_eq!(
        plan_moe.tensor_dtypes["blk.10.ffn_gate_exps.weight"],
        plan_moe.tensor_dtypes["blk.10.ffn_up_exps.weight"]
    );
    assert!(matches!(
        plan_moe.tensor_dtypes["blk.10.ffn_down_exps.weight"],
        DType::Q8_0 | DType::DQ4 | DType::DQ3
    ));
}

#[test]
fn rco_enforces_exact_manifold_budget_and_beats_greedy_on_nonconvex_ladder() {
    // Classic knapsack trap: greedy picks A (high ratio for small step) or fails to trade two
    // medium tensors for one much higher-impact jump under a tight non-divisible budget.
    let groups = vec![
        RcoGroup {
            costs: vec![10, 6, 4],
            losses: vec![0.0, 2.0, 10.0],
        },
        RcoGroup {
            costs: vec![10, 6, 4],
            losses: vec![0.0, 2.0, 10.0],
        },
        RcoGroup {
            costs: vec![10, 7, 3],
            losses: vec![0.0, 9.0, 14.0],
        },
        RcoGroup {
            costs: vec![10, 5, 2],
            losses: vec![0.0, 1.8, 3.0],
        },
    ];
    let budget = 25u64;
    let res = solve_rco_allocation(&groups, budget, &RcoConfig::default());
    assert!(res.fits, "RCO result must respect hard budget ceiling");
    assert!(res.total_cost <= budget);
    assert!(
        res.manifold_residual < 1e-4,
        "RCO expected-budget manifold residual too high: {}",
        res.manifold_residual
    );
    // Brute-force optimum over 3^4 = 81 assignments.
    let mut opt_loss = f64::INFINITY;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                for d in 0..3 {
                    let cost = groups[0].costs[a]
                        + groups[1].costs[b]
                        + groups[2].costs[c]
                        + groups[3].costs[d];
                    if cost <= budget {
                        let loss = groups[0].losses[a]
                            + groups[1].losses[b]
                            + groups[2].losses[c]
                            + groups[3].losses[d];
                        if loss < opt_loss {
                            opt_loss = loss;
                        }
                    }
                }
            }
        }
    }
    assert!(
        (res.total_loss - opt_loss).abs() < 1e-9,
        "RCO loss {} != global optimum {}",
        res.total_loss,
        opt_loss
    );
}

#[test]
fn rco_matches_or_beats_greedy_across_dense_and_moe_budgets() {
    let specs = synthetic_dense_8b_specs(32, 4096, 14336);
    for (budget_gib, workload) in [
        (7u64, WorkloadClass::General),
        (10u64, WorkloadClass::Reasoning),
        (14u64, WorkloadClass::Code),
    ] {
        let input = BudgetPlanInput {
            budget_bytes_per_node: budget_gib * GIB,
            reserve_bytes_per_node: Some(GIB),
            scratch_bytes_per_node: Some(512 * 1024 * 1024),
            kv_bytes_q8_per_node: GIB,
            kv_bytes_q4h_per_node: 512 * 1024 * 1024,
            workload,
            context_len: 16384,
            concurrency: 1,
            overtraining_d_over_n: None,
            fast_interleaved_bytes: None,
            dynamic_hq: false,
            tensors: specs.clone(),
        };
        let greedy = solve_budget_quant_plan_with_solver(&input, BudgetAllocationSolver::Greedy);
        let rco = solve_budget_quant_plan_with_solver(&input, BudgetAllocationSolver::Rco);
        assert_eq!(rco.fits, greedy.fits);
        let loss_of = |plan: &BudgetQuantPlan| -> f64 {
            specs
                .iter()
                .map(|s| {
                    let dt = plan.tensor_dtypes[&s.name];
                    classify::role_sensitivity(s.role, workload)
                        * s.sensitivity_boost
                        * s.distortion_for(dt)
                        * s.total_params() as f64
                })
                .sum()
        };
        assert!(
            loss_of(&rco) <= loss_of(&greedy) + 1e-9,
            "RCO loss {} > Greedy loss {} at {budget_gib} GiB",
            loss_of(&rco),
            loss_of(&greedy)
        );
    }
}

#[test]
fn dynamic_hq_role_promotions_and_down_proj_classification() {
    for promoted in [
        "blk.4.ssm_out.weight",
        "blk.4.linear_attn.out_proj.weight",
        "blk.4.attn_gate.weight",
        "blk.4.ple_key.weight",
        "blk.4.ple_value.weight",
        "blk.4.hc_attn_up.weight",
        "blk.4.hc_ffn_down_inject.weight",
        "output_hc_up.weight",
        "output_hc_down.weight",
    ] {
        assert_eq!(
            classify_tensor_role(promoted, Some(4), 32, 0),
            TensorRole::AttnValueOrOutput,
            "expected AttnValueOrOutput for {promoted}"
        );
    }
    // Interior non-multiple-of-3 down_proj is TensorRole::DownProj (sens 3.0)
    assert_eq!(
        classify_tensor_role("blk.10.ffn_down.weight", Some(10), 32, 0),
        TensorRole::DownProj
    );
    assert_eq!(
        classify_tensor_role("blk.10.ffn_down_exps.weight", Some(10), 32, 0),
        TensorRole::DownProj
    );
    // Edge or multiple-of-3 down_proj is SuperWeightDownProj (sens 6.5)
    assert_eq!(
        classify_tensor_role("blk.0.ffn_down.weight", Some(0), 32, 0),
        TensorRole::SuperWeightDownProj
    );
    assert_eq!(
        classify_tensor_role("blk.9.ffn_down.weight", Some(9), 32, 0),
        TensorRole::SuperWeightDownProj
    );
    assert_eq!(
        classify::role_sensitivity(TensorRole::AttnValueOrOutput, WorkloadClass::General),
        10.0
    );
    assert_eq!(
        classify::role_sensitivity(TensorRole::AttnValueOrOutput, WorkloadClass::Reasoning),
        12.0
    );
    assert_eq!(
        classify::role_sensitivity(TensorRole::SuperWeightDownProj, WorkloadClass::General),
        6.5
    );
    assert_eq!(
        classify::role_sensitivity(TensorRole::DownProj, WorkloadClass::General),
        3.0
    );
    assert_eq!(
        classify::role_sensitivity(TensorRole::BulkFfnOrExpert, WorkloadClass::General),
        1.0
    );
}

#[test]
fn dynamic_hq_empirical_kld_objective_and_super_weight_floor_guards() {
    let mut sw_spec = TensorPlanSpec::new(
        "blk.10.ffn_down.weight",
        TensorRole::DownProj,
        4096,
        14336,
        1,
        1.0,
    );
    sw_spec.is_super_weight = true;
    sw_spec.empirical_kld = Some(HashMap::from([
        (
            DType::DQ4,
            TensorKldMetrics {
                kld_mean: 0.04,
                kld_p99: 0.20,
                kld_max: 0.80,
                top1_flip_rate: 0.01,
            },
        ),
        (
            DType::DQ3,
            TensorKldMetrics {
                kld_mean: 0.50,
                kld_p99: 2.00,
                kld_max: 6.00,
                top1_flip_rate: 0.12,
            },
        ),
    ]));
    // Tail-aware empirical KLD (`kld_mean + 0.25*kld_p99 + 0.10*kld_max`) amplifies loss via
    // bounded `kld_gain` and super-weight 4x multiplier while preserving monotonic dist & params.
    let mut low_tail_spec = sw_spec.clone();
    low_tail_spec.is_super_weight = false;
    low_tail_spec.empirical_kld = Some(HashMap::from([(
        DType::DQ4,
        TensorKldMetrics {
            kld_mean: 0.01,
            kld_p99: 0.02,
            kld_max: 0.04,
            top1_flip_rate: 0.001,
        },
    )]));
    let mut high_tail_spec = low_tail_spec.clone();
    high_tail_spec.empirical_kld = Some(HashMap::from([(
        DType::DQ4,
        TensorKldMetrics {
            kld_mean: 0.01,
            kld_p99: 0.08,
            kld_max: 0.30,
            top1_flip_rate: 0.01,
        },
    )]));
    let loss_low_tail =
        solver::spec_weighted_loss(&low_tail_spec, WorkloadClass::General, DType::DQ4);
    let loss_high_tail =
        solver::spec_weighted_loss(&high_tail_spec, WorkloadClass::General, DType::DQ4);
    let loss_sw = solver::spec_weighted_loss(&sw_spec, WorkloadClass::General, DType::DQ4);
    assert!(
        loss_high_tail > loss_low_tail * 2.0,
        "high-Max-KLD tail must amplify weighted loss: high={loss_high_tail}, low={loss_low_tail}"
    );
    assert!(
        loss_sw > loss_high_tail * 3.0,
        "super-weight must strictly outrank non-super-weight: sw={loss_sw}, high={loss_high_tail}"
    );

    // Fallback lifts kld_mult clamp to 64.0 and boosts super-weights 4.0x
    let mut fb_spec = TensorPlanSpec::new(
        "blk.10.ffn_down.weight",
        TensorRole::DownProj,
        256,
        256,
        1,
        1.0,
    );
    fb_spec.layer_kld_sensitivity = 40.0;
    fb_spec.is_super_weight = true;
    let fb_loss = solver::spec_weighted_loss(&fb_spec, WorkloadClass::General, DType::DQ4);
    let mut normal_spec = fb_spec.clone();
    normal_spec.is_super_weight = false;
    normal_spec.layer_kld_sensitivity = 8.0;
    let norm_loss = solver::spec_weighted_loss(&normal_spec, WorkloadClass::General, DType::DQ4);
    // 40.0/8.0 = 5x from lifted clamp * 4x super-weight = 20x
    assert!((fb_loss / norm_loss - 20.0).abs() < 1e-6);

    // DynamicHq floor guard keeps super-weight down_proj & ssm_out >= DQ4 even under tight budget
    let mut specs = synthetic_dense_8b_specs(8, 2048, 5632);
    specs.push(TensorPlanSpec::new(
        "blk.3.ssm_out.weight",
        classify_tensor_role("blk.3.ssm_out.weight", Some(3), 8, 8),
        2048,
        2048,
        1,
        1.0,
    ));
    for s in &mut specs {
        if s.name == "blk.4.ffn_down.weight" {
            s.is_super_weight = true;
        }
    }
    let plan = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: 3 * GIB,
        reserve_bytes_per_node: Some(0),
        scratch_bytes_per_node: Some(256 * 1024 * 1024),
        kv_bytes_q8_per_node: 256 * 1024 * 1024,
        kv_bytes_q4h_per_node: 256 * 1024 * 1024,
        workload: WorkloadClass::General,
        context_len: 4096,
        concurrency: 1,
        overtraining_d_over_n: None,
        fast_interleaved_bytes: None,
        dynamic_hq: true,
        tensors: specs,
    });
    assert!(plan.dynamic_hq);
    assert_eq!(plan.super_weight_count, 1);
    for protected in ["blk.3.ssm_out.weight", "blk.4.ffn_down.weight"] {
        assert!(
            matches!(
                plan.tensor_dtypes[protected],
                DType::Q8_0 | DType::DQ8 | DType::DQ6 | DType::DQ5 | DType::DQ4
            ),
            "DynamicHq must keep {protected} >= DQ4, got {:?}",
            plan.tensor_dtypes[protected]
        );
    }
}

#[test]
fn dynamic_hq_empirical_kld_scales_by_params_preventing_large_ffn_dq3_crush() {
    // Regression test: when a small attention tensor (11M params) and a 10x larger FFN tensor
    // (115M params) have comparable per-row empirical KLD curves, RCO must scale empirical_kld by
    // total_params so delta-loss/delta-bytes ranks by true per-bit KLD rather than crushing the
    // large FFN tensor to DQ3 to upgrade the small tensor from DQ5 to DQ6.
    let kld_curve = || {
        HashMap::from([
            (
                DType::Q8_0,
                TensorKldMetrics {
                    kld_mean: 1e-6,
                    kld_p99: 3e-6,
                    kld_max: 5e-6,
                    top1_flip_rate: 0.0,
                },
            ),
            (
                DType::DQ6,
                TensorKldMetrics {
                    kld_mean: 0.0005,
                    kld_p99: 0.0018,
                    kld_max: 0.0020,
                    top1_flip_rate: 0.0,
                },
            ),
            (
                DType::DQ5,
                TensorKldMetrics {
                    kld_mean: 0.0020,
                    kld_p99: 0.0070,
                    kld_max: 0.0075,
                    top1_flip_rate: 0.0,
                },
            ),
            (
                DType::DQ4,
                TensorKldMetrics {
                    kld_mean: 0.0080,
                    kld_p99: 0.0280,
                    kld_max: 0.0300,
                    top1_flip_rate: 0.005,
                },
            ),
            (
                DType::DQ3X,
                TensorKldMetrics {
                    kld_mean: 0.0270,
                    kld_p99: 0.0960,
                    kld_max: 0.1000,
                    top1_flip_rate: 0.02,
                },
            ),
            (
                DType::DQ3,
                TensorKldMetrics {
                    kld_mean: 0.0300,
                    kld_p99: 0.1050,
                    kld_max: 0.1100,
                    top1_flip_rate: 0.03,
                },
            ),
        ])
    };

    let mut small = TensorPlanSpec::new(
        "blk.5.attn_k.weight",
        TensorRole::AttnQuery,
        2048,
        5376,
        1,
        1.0,
    );
    small.empirical_kld = Some(kld_curve());
    let mut large = TensorPlanSpec::new(
        "blk.5.ffn_up.weight",
        TensorRole::BulkFfnOrExpert,
        21504,
        5376,
        1,
        1.0,
    );
    large.empirical_kld = Some(kld_curve());

    // Budget fits both at DQ4 (~67.3 MiB) plus 256 MiB clamped scratch and 4 MiB headroom.
    let scratch = 256 * 1024 * 1024;
    let both_dq4 = small.bytes_for(DType::DQ4) + large.bytes_for(DType::DQ4);
    let plan = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: scratch + both_dq4 + 4 * 1024 * 1024,
        reserve_bytes_per_node: Some(0),
        scratch_bytes_per_node: Some(scratch),
        kv_bytes_q8_per_node: 0,
        kv_bytes_q4h_per_node: 0,
        workload: WorkloadClass::General,
        context_len: 4096,
        concurrency: 1,
        overtraining_d_over_n: None,
        fast_interleaved_bytes: None,
        dynamic_hq: true,
        tensors: vec![small, large],
    });
    assert!(
        !matches!(
            plan.tensor_dtypes["blk.5.ffn_up.weight"],
            DType::DQ3 | DType::DQ3X
        ),
        "RCO must not crush large FFN tensor to 3-bit to fund small tensor upgrades, got {:?}",
        plan.tensor_dtypes
    );
}

#[test]
fn dynamic_hq_prefers_dq3x_over_dq3_on_dense_models_above_floor() {
    // Use n_dense_lead = 0 (like real dense models in quant/budget.rs) so middle FFN gate/up
    // projections classify as BulkFfnOrExpert rather than SharedExpertOrDenseLead.
    let n_layers = 32usize;
    let hidden = 4096usize;
    let inter = 14336usize;
    let mut specs = Vec::new();
    specs.push(TensorPlanSpec::new(
        "token_embd.weight",
        classify_tensor_role("token_embd.weight", None, n_layers, 0),
        128_256,
        hidden,
        1,
        1.0,
    ));
    specs.push(TensorPlanSpec::new(
        "output.weight",
        classify_tensor_role("output.weight", None, n_layers, 0),
        128_256,
        hidden,
        1,
        1.0,
    ));
    for l in 0..n_layers {
        for (suffix, rows, cols) in [
            ("attn_q.weight", hidden, hidden),
            ("attn_k.weight", hidden / 4, hidden),
            ("attn_v.weight", hidden / 4, hidden),
            ("attn_output.weight", hidden, hidden),
            ("ffn_gate.weight", inter, hidden),
            ("ffn_up.weight", inter, hidden),
            ("ffn_down.weight", hidden, inter),
        ] {
            let name = format!("blk.{l}.{suffix}");
            specs.push(TensorPlanSpec::new(
                name.clone(),
                classify_tensor_role(&name, Some(l), n_layers, 0),
                rows,
                cols,
                1,
                1.0,
            ));
        }
    }

    // ~4.1 bpw budget on an 8B dense model: DynamicHq must prefer outlier-protected DQ3X over raw
    // 3.25-bpw DQ3 on dense bulk FFN layers while fitting cleanly.
    let plan_mid = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: 5 * GIB + 256 * 1024 * 1024,
        reserve_bytes_per_node: Some(0),
        scratch_bytes_per_node: Some(512 * 1024 * 1024),
        kv_bytes_q8_per_node: 512 * 1024 * 1024,
        kv_bytes_q4h_per_node: 256 * 1024 * 1024,
        workload: WorkloadClass::General,
        context_len: 4096,
        concurrency: 1,
        overtraining_d_over_n: None,
        fast_interleaved_bytes: None,
        dynamic_hq: true,
        tensors: specs.clone(),
    });
    assert!(plan_mid.fits, "mid-budget 8B dynamic-hq plan should fit");
    assert!(
        plan_mid.tensor_dtypes.values().any(|&dt| dt == DType::DQ3X),
        "mid-budget 8B dynamic-hq should use DQ3X on bulk FFN, got counts={:?}",
        plan_mid.dtype_param_counts
    );
    assert!(
        plan_mid.tensor_dtypes.values().all(|&dt| dt != DType::DQ3),
        "dense dynamic-hq at >=3.6 bpw should prefer DQ3X over raw DQ3, got counts={:?}",
        plan_mid.dtype_param_counts
    );

    // Ultra-tight < 3.6 bpw budget: fallback must still allow DQ3 on dense bulk FFN so it packs
    // as tightly as possible.
    let plan_tight = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node: 3 * GIB + 800 * 1024 * 1024,
        reserve_bytes_per_node: Some(0),
        scratch_bytes_per_node: Some(256 * 1024 * 1024),
        kv_bytes_q8_per_node: 256 * 1024 * 1024,
        kv_bytes_q4h_per_node: 256 * 1024 * 1024,
        workload: WorkloadClass::General,
        context_len: 4096,
        concurrency: 1,
        overtraining_d_over_n: None,
        fast_interleaved_bytes: None,
        dynamic_hq: true,
        tensors: specs,
    });
    assert!(
        plan_tight
            .tensor_dtypes
            .values()
            .any(|&dt| dt == DType::DQ3),
        "ultra-tight <3.6 bpw dense dynamic-hq budget should fall back to DQ3, got counts={:?}",
        plan_tight.dtype_param_counts
    );
}
