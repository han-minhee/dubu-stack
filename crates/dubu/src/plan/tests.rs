use crate::ledger::BudgetLedger;
use crate::objects::{
    LayoutEncoding, ObjectCatalog, ObjectId, ObjectKey, PlacementUnit, Representation,
};
use crate::topo::{
    ContentionGroup, ContentionGroupId, ContentionKind, ProvenanceTag, rtx5090_ddr5,
    strix_halo_128gb,
};

use crate::plan::bounds::{
    ExpertComputeDecision, PrefillRooflineRegime, PrefixKvDecision, QWEN4_35B_A3B_ACTIVE_PARAMS,
    QWEN4_35B_A3B_WEIGHT_BYTES_20GIB, STRIX_HALO_STREAM_BW_BYTES_PER_SEC,
    STRIX_HALO_WMMA_FLOPS_PER_SEC, active_compute_floor_tok_s, decide_prefix_kv,
    decide_uncached_expert_compute, decode_b1_cpu_vs_gpu_crossover_bw,
    dram_to_compute_crossover_tokens, dram_weight_read_floor_tok_s,
    prefix_kv_load_vs_recompute_crossover_bw, qwen4_35b_a3b_pp512_floors_1node,
    qwen4_35b_a3b_pp512_floors_tp2_200gib, separate_prefill_roofline_floors,
    spurious_uma_copy_penalty_ms,
};
use crate::plan::cost::{ContentionDemand, ObjectiveWeights, waterfill_contention_group};
use crate::plan::solver::PlacementPlanner;
use crate::plan::template::{
    DecodePolicy, MoeMissPolicy, PrefillPolicy, compile_execution_template,
};

#[test]
fn strix_halo_spurious_4gb_copy_is_37_2_ms() {
    let penalty = spurious_uma_copy_penalty_ms(4_000_000_000, 215_000_000_000.0);
    assert!((penalty - 37.21).abs() < 0.2, "got {penalty} ms");
}

#[test]
fn rtx5090_pcie_gen5_crossover_matches_table9() {
    let cross_bw = decode_b1_cpu_vs_gpu_crossover_bw(52.0e9, 1_790.0e9);
    assert!((cross_bw / 1.0e9 - 50.53).abs() < 0.5, "got {cross_bw}");

    // DeepSeek-V3-style expert: P = 3 * 7168 * 2048 = 44,040,192
    let p = 3u64 * 7168 * 2048;
    let q4_bytes = (p as f64 * 0.5625) as u64; // ~24.8 MB
    let bf16_bytes = p * 2; // ~88.1 MB

    // Desktop 2-ch (72 GB/s, 6 TOPS Q4) -> CPU wins through B=32.
    assert!(matches!(
        decide_uncached_expert_compute(1, p, q4_bytes, 72e9, 6e12, 1790e9, 290e12, 52e9, 15.0, 1),
        ExpertComputeDecision::RunOnCpu { est_ms } if (est_ms - 0.344).abs() < 0.01
    ));
    assert!(matches!(
        decide_uncached_expert_compute(32, p, q4_bytes, 72e9, 6e12, 1790e9, 290e12, 52e9, 15.0, 1),
        ExpertComputeDecision::RunOnCpu { est_ms } if (est_ms - 0.470).abs() < 0.01
    ));

    // Desktop 2-ch BF16 (72 GB/s, 1.5 TFLOPS) -> flips to GPU at B=32.
    assert!(matches!(
        decide_uncached_expert_compute(
            16, p, bf16_bytes, 72e9, 1.5e12, 1790e9, 290e12, 52e9, 15.0, 1
        ),
        ExpertComputeDecision::RunOnCpu { .. }
    ));
    assert!(matches!(
        decide_uncached_expert_compute(32, p, bf16_bytes, 72e9, 1.5e12, 1790e9, 290e12, 52e9, 15.0, 1),
        ExpertComputeDecision::StageToGpu { est_ms } if (est_ms - 1.758).abs() < 0.02
    ));

    // Server 12-ch AMX Q4 (380 GB/s, 40 TOPS) -> CPU wins through B=128.
    assert!(matches!(
        decide_uncached_expert_compute(128, p, q4_bytes, 380e9, 40e12, 1790e9, 290e12, 52e9, 15.0, 1),
        ExpertComputeDecision::RunOnCpu { est_ms } if (est_ms - 0.282).abs() < 0.01
    ));
}

#[test]
fn h100_llama70b_prefix_kv_crossover_matches_table10() {
    let cross = prefix_kv_load_vs_recompute_crossover_bw(327_680.0, 70.0e9, 600.0e12);
    assert!((cross / 1.0e9 - 1.404).abs() < 0.05, "got {cross}");
    assert_eq!(
        decide_prefix_kv(327_680.0, 70.0e9, 600.0e12, 52.0e9, false),
        PrefixKvDecision::Load
    );
    assert_eq!(
        decide_prefix_kv(327_680.0, 70.0e9, 600.0e12, 30.0e9, false),
        PrefixKvDecision::Load
    );
    assert_eq!(
        decide_prefix_kv(327_680.0, 70.0e9, 600.0e12, 12.0e9, false),
        PrefixKvDecision::Load
    );
    assert_eq!(
        decide_prefix_kv(327_680.0, 70.0e9, 600.0e12, 0.5e9, false),
        PrefixKvDecision::Recompute
    );
    // TBW saturation overrides load decision.
    assert_eq!(
        decide_prefix_kv(327_680.0, 70.0e9, 600.0e12, 52.0e9, true),
        PrefixKvDecision::Recompute
    );
}

#[test]
fn strix_halo_template_emits_uma_direct_with_zero_spurious_copies() {
    let graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mut ledger = BudgetLedger::new(&graph, false).unwrap();
    let mut catalog = ObjectCatalog::new();
    catalog
        .register(PlacementUnit::new(
            ObjectId(1),
            ObjectKey::DenseProjection {
                layer: 0,
                proj_hash: 1,
                tp_rank: 0,
            },
            Representation {
                format_code: 1,
                layout: LayoutEncoding::RowQuadSoA,
                byte_len: 1 << 30,
                alignment_bytes: 4096,
                compressed: false,
            },
        ))
        .unwrap();
    let planner = PlacementPlanner::new(false);
    let initial = planner
        .plan_initial_placement(&graph, &mut ledger, &catalog, ObjectiveWeights::default())
        .unwrap();
    let tmpl = compile_execution_template(
        1,
        &graph,
        &initial,
        &[],
        MoeMissPolicy {
            run_on_cpu_max_batch: 8,
            max_async_stage_inflight: 4,
            row_group_prefill: true,
        },
        PrefillPolicy::default(),
        DecodePolicy::default(),
        None,
        18.3,
    );
    assert!(tmpl.is_uma_direct());
    assert_eq!(tmpl.spurious_uma_copy_bytes, 0);
    assert!(!tmpl.decode_policy.kv_prefetch_enabled);
    assert!(!tmpl.dense_slots[0].requires_copy);

    let discrete = rtx5090_ddr5(false, ProvenanceTag::VendorSpec);
    let mut d_ledger = BudgetLedger::new(&discrete, false).unwrap();
    let d_init = planner
        .plan_initial_placement(
            &discrete,
            &mut d_ledger,
            &catalog,
            ObjectiveWeights::default(),
        )
        .unwrap();
    let d_tmpl = compile_execution_template(
        1,
        &discrete,
        &d_init,
        &[],
        MoeMissPolicy {
            run_on_cpu_max_batch: 32,
            max_async_stage_inflight: 4,
            row_group_prefill: true,
        },
        PrefillPolicy::default(),
        DecodePolicy::default(),
        None,
        12.0,
    );
    assert!(!d_tmpl.is_uma_direct());
}

#[test]
fn contention_waterfill_protects_decode_and_caps_npu_prefill() {
    let cg = ContentionGroup {
        id: ContentionGroupId(0),
        name: "soc_mem_ctrl".to_owned(),
        kind: ContentionKind::MemController,
        agg_bw_bytes_per_sec: 215.0e9,
        max_power_watts: Some(120.0),
        active_load_ewma: 0.0,
    };
    let allocs = waterfill_contention_group(
        &cg,
        &[
            ContentionDemand {
                stream_id: 1,
                requested_bw_bytes_per_sec: 190.0e9,
                priority_weight: 1.0,
                protected_decode: true,
            },
            ContentionDemand {
                stream_id: 2,
                requested_bw_bytes_per_sec: 100.0e9,
                priority_weight: 1.0,
                protected_decode: false,
            },
        ],
    );
    assert!((allocs[0].granted_bw_bytes_per_sec - 190.0e9).abs() < 1.0);
    assert!((allocs[1].granted_bw_bytes_per_sec - 25.0e9).abs() < 1.0);

    let planner = PlacementPlanner::new(false);
    // Keep concurrent ITL within +15% of 18.3 ms (target 21.045 ms) instead of +87% unthrottled.
    let throttle = planner.plan_npu_prefill_throttle(215.0e9, 18.3, 18.3 * 1.15, 100.0e9);
    assert!(throttle.throttled);
    assert!(throttle.predicted_decode_itl_ms <= 18.3 * 1.15 + 1e-6);
}

#[test]
fn pp512_dram_weight_read_floors_match_reference_targets() {
    let one_node = qwen4_35b_a3b_pp512_floors_1node();
    assert!(
        (one_node.dram_weight_read_floor_tok_s - 5677.0).abs() < 2.0,
        "1-node DRAM floor {}",
        one_node.dram_weight_read_floor_tok_s
    );
    assert_eq!(one_node.regime, PrefillRooflineRegime::DramWeightRead);

    let tp2 = qwen4_35b_a3b_pp512_floors_tp2_200gib();
    assert!(
        (tp2.dram_weight_read_floor_tok_s - 1135.0).abs() < 2.0,
        "2-node 200 GiB DRAM floor {}",
        tp2.dram_weight_read_floor_tok_s
    );
    assert_eq!(tp2.regime, PrefillRooflineRegime::DramWeightRead);

    // The two floors are separated, not collapsed into one ceiling.
    assert_ne!(
        one_node.dram_weight_read_floor_tok_s,
        one_node.active_compute_floor_tok_s
    );
    assert!(one_node.dram_weight_read_floor_tok_s < one_node.active_compute_floor_tok_s);
    assert_eq!(
        one_node.effective_floor_tok_s,
        one_node.dram_weight_read_floor_tok_s
    );
}

#[test]
fn pp512_dram_to_compute_crossover_is_about_2230_tokens() {
    let t_star = dram_to_compute_crossover_tokens(
        QWEN4_35B_A3B_WEIGHT_BYTES_20GIB,
        QWEN4_35B_A3B_ACTIVE_PARAMS,
        STRIX_HALO_STREAM_BW_BYTES_PER_SEC,
        STRIX_HALO_WMMA_FLOPS_PER_SEC,
    );
    assert!(
        (t_star - 2230.0).abs() < 25.0,
        "crossover T* {t_star} outside reference band"
    );

    let below = separate_prefill_roofline_floors(
        2000,
        QWEN4_35B_A3B_WEIGHT_BYTES_20GIB,
        QWEN4_35B_A3B_ACTIVE_PARAMS,
        STRIX_HALO_STREAM_BW_BYTES_PER_SEC,
        STRIX_HALO_WMMA_FLOPS_PER_SEC,
    );
    assert_eq!(below.regime, PrefillRooflineRegime::DramWeightRead);
    assert!(below.dram_weight_read_floor_tok_s < below.active_compute_floor_tok_s);

    let above = separate_prefill_roofline_floors(
        2500,
        QWEN4_35B_A3B_WEIGHT_BYTES_20GIB,
        QWEN4_35B_A3B_ACTIVE_PARAMS,
        STRIX_HALO_STREAM_BW_BYTES_PER_SEC,
        STRIX_HALO_WMMA_FLOPS_PER_SEC,
    );
    assert_eq!(above.regime, PrefillRooflineRegime::ActiveCompute);
    assert!(above.dram_weight_read_floor_tok_s > above.active_compute_floor_tok_s);

    // Exact crossover equality: both floors coincide at T*.
    let weights = 30u64 * (1u64 << 30);
    let params = 2.5e9;
    let bw = 300.0e9;
    let flops = 60.0e12;
    let cross = dram_to_compute_crossover_tokens(weights, params, bw, flops);
    let mem = dram_weight_read_floor_tok_s(cross.ceil() as u64, weights, bw);
    let cmp = active_compute_floor_tok_s(params, flops);
    assert!((mem - cmp).abs() / cmp < 0.001, "mem={mem} cmp={cmp}");
}
