use super::super::*;
use dubu_core::{DType, SHARD_SSD_ALIGN};
use dubu_gguf::GgmlType;
use dubu_kv::KvDType;
use dubu_models::FrontierConfig;
use serde_json::Value;
use std::fs::File;
use std::path::Path;

#[test]
fn budget_recipe_parses_and_plans_dense_model() {
    assert_eq!(QuantRecipe::parse("budget").unwrap(), QuantRecipe::Budget);
    assert_eq!(QuantRecipe::parse("ladder").unwrap(), QuantRecipe::Ladder);
    assert!(QuantRecipe::parse("auto-budget").is_err());
    assert!(QuantRecipe::parse("qwen4-uprog24").is_err());

    let cfg = ModelConfig {
        arch: ModelArch::Llama,
        n_layers: 16,
        hidden_size: 2048,
        intermediate_size: 5632,
        expert_intermediate_size: 0,
        n_heads: 16,
        n_kv_heads: 4,
        head_dim: 128,
        vocab_size: 32000,
        max_context_len: 32768,
        rms_norm_eps: 1e-5,
        rope_theta: 500_000.0,
        rope_neox: false,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts: 0,
        n_experts_used: 0,
        frontier: FrontierConfig::default(),
    };

    let plan = build_model_budget_plan(
        &cfg,
        1,
        8.0,
        WorkloadClass::Reasoning,
        16384,
        1,
        Some(1500.0),
        None,
    )
    .unwrap();
    assert!(plan.fits);
    assert!(
        matches!(
            plan.tensor_dtypes["output.weight"],
            DType::Q8_0 | DType::DQ4
        ),
        "expected high-precision output.weight in budget plan, got {:?}",
        plan.tensor_dtypes["output.weight"]
    );
    assert_eq!(
        QuantRecipe::Inkling2Small4NodeHq.tensor_dtype("output.weight", None),
        DType::Q8_0
    );
    assert!(QuantRecipe::parse("m31-u2").is_err());
    assert!(QuantRecipe::parse("m31-maxctx").is_err());
    assert!(QuantRecipe::parse("inkling2-small-2node-hq").is_err());
    assert!(QuantRecipe::parse("qwen4-q8").is_err());
    let resolved = ResolvedRecipe::Planned {
        plan: Box::new(plan),
    };
    assert_eq!(
        resolved.tensor_dtype("output.weight", None, cfg.n_layers, 0),
        DType::Q8_0
    );
}

#[test]
fn inkling2_small_4node_hq_budget_fits_strix_halo() {
    use dubu_models::config::Inkling2Config;

    let n_layers = 48usize;
    let sw_pattern: Vec<bool> = (0..n_layers).map(|l| l % 6 != 5).collect();
    let cfg = ModelConfig {
        arch: ModelArch::Inkling2,
        n_layers,
        hidden_size: 4608,
        intermediate_size: 2304,
        expert_intermediate_size: 2304,
        n_heads: 48,
        n_kv_heads: 8,
        head_dim: 128,
        vocab_size: 201_024,
        max_context_len: 1_048_576,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_neox: false,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts: 384,
        n_experts_used: 8,
        frontier: FrontierConfig {
            rope_dim: 128,
            final_logit_softcap: 30.0,
            sliding_window: 1024,
            sliding_window_pattern: sw_pattern.clone(),
            shared_intermediate_size: 0,
            expert_gating_sigmoid: true,
            expert_weights_scale: 8.0,
            expert_weights_norm: true,
            has_shared_expert: false,
            ffn_activation: dubu_models::FfnActivation::SiTu,
            inkling2: Inkling2Config {
                attn_res_block_size: 6,
                n_rel: 16,
                rel_extent: 1024,
                q_clip: 22.627_417,
                k_clip: 22.627_417,
                rel_clip: 8.0,
                tau_alpha: 0.1,
                tau_floor: 8192.0,
                shortconv_kernel: 4,
                core_start: 0,
                core_end: 0,
                n_passes: 1,
                situ_beta: 4.0,
                situ_linear_beta: 25.0,
                vocab_unpadded: 200_058,
            },
            ..Default::default()
        },
    };

    let plan = build_model_budget_plan(
        &cfg,
        4,
        110.0,
        WorkloadClass::Reasoning,
        131_072,
        1,
        None,
        None,
    )
    .unwrap();
    assert!(
        plan.fits,
        "budget plan should fit on 110 GiB per node (TP=4)"
    );
    assert!(
        plan.kv.dtype_name.eq_ignore_ascii_case("q8"),
        "expected Q8 KV recommendation, got {}",
        plan.kv.dtype_name
    );
    assert!(
        matches!(
            plan.tensor_dtypes["output.weight"],
            DType::Q8_0 | DType::DQ4
        ),
        "expected high-precision output.weight in budget plan, got {:?}",
        plan.tensor_dtypes["output.weight"]
    );
    assert!(
        plan.tensor_dtypes.values().all(|&dt| dt != DType::DQ2),
        "dense budget plan must not use 2-bit U2_I8"
    );
    assert_eq!(
        QuantRecipe::Inkling2Small4NodeHq.tensor_dtype("output.weight", None),
        DType::Q8_0
    );
    assert_eq!(
        QuantRecipe::Inkling2Small4NodeHq.tensor_dtype("blk.20.ffn_gate_exps.weight", Some(20)),
        DType::DQ4
    );
    assert_eq!(plan.tensor_dtypes["blk.0.attn_k_conv.weight"], DType::F32);
    assert_eq!(
        plan.tensor_dtypes["blk.47.ffn_res_query.weight"],
        DType::F32
    );

    let calc_node_gib = |recipe: QuantRecipe, tp: usize, n_ctx: usize| -> (f64, f64) {
        let h = cfg.hidden_size;
        let vocab_tp = cfg.vocab_size / tp;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ink = &cfg.frontier.inkling2;
        let k_conv = ink.shortconv_kernel;
        let ex_inter = cfg.expert_intermediate_size / tp;

        let mut total =
            est_matrix_bytes(vocab_tp, h, recipe.tensor_dtype("token_embd.weight", None))
                + est_matrix_bytes(vocab_tp, h, recipe.tensor_dtype("output.weight", None))
                + h * 4;
        for (l, &is_swa) in sw_pattern.iter().enumerate().take(cfg.n_layers) {
            total += est_matrix_bytes(
                q_dim / tp,
                h,
                recipe.tensor_dtype("blk.0.attn_q.weight", Some(l)),
            ) + est_matrix_bytes(
                kv_dim / tp,
                h,
                recipe.tensor_dtype("blk.0.attn_k.weight", Some(l)),
            ) * 2
                + est_matrix_bytes(
                    h,
                    q_dim / tp,
                    recipe.tensor_dtype("blk.0.attn_output.weight", Some(l)),
                )
                + est_matrix_bytes(
                    q_dim / tp,
                    h,
                    recipe.tensor_dtype("blk.0.attn_gate.weight", Some(l)),
                )
                + est_matrix_bytes(
                    (cfg.n_heads / tp) * ink.n_rel,
                    h,
                    recipe.tensor_dtype("blk.0.attn_rel.weight", Some(l)),
                )
                + est_matrix_bytes(
                    cfg.n_heads / tp,
                    h,
                    recipe.tensor_dtype("blk.0.attn_sink_proj.weight", Some(l)),
                );
            if !is_swa {
                total += est_matrix_bytes(
                    (cfg.n_kv_heads / tp) * k_conv,
                    h,
                    recipe.tensor_dtype("blk.0.attn_k_conv_proj.weight", Some(l)),
                ) * 2;
                total += h * 4 * 3;
            } else {
                total += h * 4;
            }
            total += (kv_dim / tp) * k_conv * 4 * 2
                + h * k_conv * 4 * 2
                + ink.rel_extent * ink.n_rel * 4
                + h * 4 * (if is_swa { 2 } else { 4 });

            let gu_dt = recipe.tensor_dtype("blk.x.ffn_gate_exps.weight", Some(l));
            let dn_dt = recipe.tensor_dtype("blk.x.ffn_down_exps.weight", Some(l));
            total += cfg.n_experts
                * (est_matrix_bytes(ex_inter, h, gu_dt) * 2 + est_matrix_bytes(h, ex_inter, dn_dt))
                + cfg.n_experts * h * 4
                + cfg.n_experts * 4;
        }
        let n_swa = sw_pattern.iter().filter(|&&b| b).count();
        let n_full = cfg.n_layers - n_swa;
        let kv_tokens = n_swa * n_ctx.min(cfg.frontier.sliding_window) + n_full * n_ctx;
        let kv_row_bytes = (cfg.n_kv_heads / tp) * cfg.head_dim * 2 * 34 / 32;
        let kv_bytes = kv_tokens * kv_row_bytes;
        let gib = 1024.0 * 1024.0 * 1024.0;
        (total as f64 / gib, (total + kv_bytes) as f64 / gib)
    };

    let (hq_w, hq_tot) = calc_node_gib(QuantRecipe::Inkling2Small4NodeHq, 4, 131_072);
    eprintln!(
        "Inkling2 Small 4-node Strix Halo per-node: HQ(weights={hq_w:.2} GiB, 128k total={hq_tot:.2} GiB)"
    );
    assert!(
        hq_tot < 110.0 - 25.0,
        "inkling2-small-4node-hq weights={hq_w:.2} total={hq_tot:.2} GiB must leave >25 GiB headroom on 110 GiB Halo node"
    );
}

#[test]
fn ernie55_flash_2node_hq_budget_fits_strix_halo() {
    use dubu_models::config::Ernie55Config;

    assert_eq!(
        QuantRecipe::parse("ernie55-flash-2node-hq").unwrap(),
        QuantRecipe::Ernie55Flash2NodeHq
    );
    let n_layers = 43usize;
    let mla_layers = [6usize, 13, 20, 27, 34, 41];
    let compress_ratios: Vec<usize> = (0..n_layers)
        .map(|l| if mla_layers.contains(&l) { 0 } else { 128 })
        .collect();
    let sw_pattern: Vec<bool> = compress_ratios.iter().map(|&r| r != 0).collect();

    let cfg = ModelConfig {
        arch: ModelArch::Ernie55,
        n_layers,
        hidden_size: 4096,
        intermediate_size: 12288,
        expert_intermediate_size: 1792,
        n_heads: 64,
        n_kv_heads: 1,
        head_dim: 192,
        vocab_size: 256_000,
        max_context_len: 131_072,
        rms_norm_eps: 1e-6,
        rope_theta: 8_000_000.0,
        rope_neox: false,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts: 192,
        n_experts_used: 8,
        frontier: FrontierConfig {
            n_layer_dense_lead: 1,
            shared_intermediate_size: 1792,
            sliding_window: 512,
            sliding_window_pattern: sw_pattern,
            rope_dim: 64,
            ernie55: Ernie55Config {
                compress_ratios,
                hca_head_dim: 512,
                ..Ernie55Config::default()
            },
            ..FrontierConfig::default()
        },
    };

    let hq = QuantRecipe::Ernie55Flash2NodeHq;
    assert_eq!(
        hq.tensor_dtype("blk.0.ffn_gate.weight", Some(0)),
        DType::Q8_0
    );
    assert_eq!(
        hq.tensor_dtype("blk.1.ffn_gate_exps.weight", Some(1)),
        DType::DQ4
    );
    assert_eq!(
        hq.tensor_dtype("blk.1.ffn_down_exps.weight", Some(1)),
        DType::Q8_0
    );
    assert_eq!(
        hq.tensor_dtype("blk.10.ffn_down_exps.weight", Some(10)),
        DType::DQ4
    );
    assert_eq!(
        hq.tensor_dtype("blk.42.ffn_down_exps.weight", Some(42)),
        DType::Q8_0
    );
    assert_eq!(
        hq.tensor_dtype("blk.6.indexer.attn_q_b.weight", Some(6)),
        DType::Q8_0
    );
    assert_eq!(
        hq.tensor_dtype("blk.0.attn_vha.weight", Some(0)),
        DType::F32
    );

    let plan = build_model_budget_plan(
        &cfg,
        2,
        112.0,
        WorkloadClass::Reasoning,
        131_072,
        1,
        None,
        None,
    )
    .unwrap();
    assert!(
        plan.fits,
        "ERNIE 5.5 Flash 280B-A14B TP=2 must fit 2x128GB Halo: {:?}",
        plan
    );
}
