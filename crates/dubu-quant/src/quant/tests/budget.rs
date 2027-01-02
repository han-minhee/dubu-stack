use super::super::*;
use super::GUARD_TEST_LOCK;
use crate::quant::budget::est_matrix_bytes;
use dubu_core::core::DType;
use dubu_models::models::FrontierConfig;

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
    use dubu_models::models::config::Inkling2Config;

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
            ffn_activation: dubu_models::models::FfnActivation::SiTu,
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
    use dubu_models::models::config::Ernie55Config;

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

#[test]
fn end_to_end_gguf_q2k_iq4xs_gsq_hessian_and_empirical_quantize() {
    use dubu_core::core::{HessianArchive, HessianMatrix, ShardFile};
    use dubu_core::gguf::{GgmlType, GgufValue, GgufWriter};

    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::env::temp_dir().join(format!("dubu_gsq_rco_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let n_layers = 2usize;
    let hidden = 256usize;
    let inter = 256usize;
    let vocab = 64usize;

    let mut gw = GgufWriter::new();
    gw.add_kv("general.architecture", GgufValue::String("llama".into()));
    gw.add_kv("llama.block_count", GgufValue::U32(n_layers as u32));
    gw.add_kv("llama.embedding_length", GgufValue::U32(hidden as u32));
    gw.add_kv("llama.feed_forward_length", GgufValue::U32(inter as u32));
    gw.add_kv("llama.attention.head_count", GgufValue::U32(4));
    gw.add_kv("llama.attention.head_count_kv", GgufValue::U32(2));
    gw.add_kv("llama.context_length", GgufValue::U32(512));
    gw.add_kv("llama.rope.dimension_count", GgufValue::U32(64));
    gw.add_kv(
        "llama.attention.layer_norm_rms_epsilon",
        GgufValue::F32(1e-5),
    );
    let tokens: Vec<GgufValue> = (0..vocab)
        .map(|i| GgufValue::String(format!("t{i}")))
        .collect();
    gw.add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens));

    let f32_bytes = |v: &[f32]| -> Vec<u8> { bytemuck::cast_slice(v).to_vec() };
    let smooth_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| (((i + seed) as f32) * 0.07).sin() * 0.15)
            .collect()
    };
    // Coherent Walsh-Hadamard block plus low-amplitude tail concentrates energy in one rotated
    // coefficient (high FWHT-32 DQ3 quantization error), unlike a single column spike which FWHT
    // spreads uniformly across all 32 entries.
    let spiky_mat = |rows: usize, cols: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let c = i % cols;
                let sign = if c < 16 { 1.0 } else { -1.0 };
                let tail = ((i as f32) * 0.03).cos() * 0.05;
                if c < 32 {
                    sign * 1.0 + tail * 3.0
                } else {
                    tail
                }
            })
            .collect()
    };

    // Pack one Q2_K row block and one IQ4_XS row block to verify GGUF ingest end-to-end.
    let mut q2k_mat = vec![0u8; 4 * 84];
    for r in 0..4 {
        let base = r * 84;
        q2k_mat[base..base + 16].fill(0x13);
        q2k_mat[base + 16..base + 80].fill(0x9A);
        q2k_mat[base + 80..base + 82].copy_from_slice(&half::f16::from_f32(0.05).to_le_bytes());
        q2k_mat[base + 82..base + 84].copy_from_slice(&half::f16::from_f32(0.02).to_le_bytes());
    }
    let mut iq4xs_mat = vec![0u8; 4 * 136];
    for r in 0..4 {
        let base = r * 136;
        iq4xs_mat[base..base + 2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
        iq4xs_mat[base + 2..base + 4].copy_from_slice(&0x5555u16.to_le_bytes());
        iq4xs_mat[base + 4..base + 8].fill(0x88);
        iq4xs_mat[base + 8..base + 136].fill(0x5A);
    }

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        (
            "token_embd.weight".into(),
            vec![hidden, vocab],
            f32_bytes(&smooth_mat(vocab, hidden, 1)),
        ),
        (
            "output.weight".into(),
            vec![hidden, vocab],
            f32_bytes(&smooth_mat(vocab, hidden, 2)),
        ),
        (
            "output_norm.weight".into(),
            vec![hidden],
            f32_bytes(&vec![1.0; hidden]),
        ),
    ];
    for l in 0..n_layers {
        tensors.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![hidden],
            f32_bytes(&vec![1.0; hidden]),
        ));
        tensors.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![hidden],
            f32_bytes(&vec![1.0; hidden]),
        ));
        tensors.push((
            format!("blk.{l}.attn_q.weight"),
            vec![hidden, hidden],
            f32_bytes(&smooth_mat(hidden, hidden, 10 + l)),
        ));
        tensors.push((
            format!("blk.{l}.attn_k.weight"),
            vec![hidden, 128],
            f32_bytes(&smooth_mat(128, hidden, 20 + l)),
        ));
        tensors.push((
            format!("blk.{l}.attn_v.weight"),
            vec![hidden, 128],
            f32_bytes(&smooth_mat(128, hidden, 30 + l)),
        ));
        tensors.push((
            format!("blk.{l}.attn_output.weight"),
            vec![hidden, hidden],
            f32_bytes(&smooth_mat(hidden, hidden, 40 + l)),
        ));
        if l == 0 {
            tensors.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![hidden, inter],
                f32_bytes(&spiky_mat(inter, hidden)),
            ));
            tensors.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![hidden, inter],
                f32_bytes(&smooth_mat(inter, hidden, 50)),
            ));
            // Store 4 rows as Q2_K in an alternate test tensor via dedicated roundtrip below.
            tensors.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![inter, hidden],
                f32_bytes(&smooth_mat(hidden, inter, 60)),
            ));
        } else {
            tensors.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![hidden, inter],
                f32_bytes(&smooth_mat(inter, hidden, 70)),
            ));
            tensors.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![hidden, inter],
                f32_bytes(&smooth_mat(inter, hidden, 80)),
            ));
            tensors.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![inter, hidden],
                f32_bytes(&smooth_mat(hidden, inter, 90)),
            ));
        }
    }
    for (name, shape, data) in &tensors {
        gw.add_tensor(name.clone(), shape.clone(), GgmlType::F32, data);
    }
    let gguf_path = dir.join("model.gguf");
    gw.write_to(&gguf_path).unwrap();

    // Verify empirical distortion measurement ranks spiky gate higher than smooth gate.
    let gguf = dubu_core::gguf::GgufFile::open(&gguf_path).unwrap();
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let measured =
        crate::quant::empirical::measure_gguf_empirical_distortions(&gguf, &cfg, None, 16).unwrap();
    let d_spiky = measured["blk.0.ffn_gate.weight"][&DType::DQ3];
    let d_smooth = measured["blk.1.ffn_gate.weight"][&DType::DQ3];
    assert!(
        d_spiky > d_smooth,
        "empirical profiler should measure higher DQ3 distortion on spiky layer ({d_spiky:.6} vs {d_smooth:.6})"
    );

    // Save a Hessian archive for blk.0.attn_q.weight and a sensitivity JSON override.
    let mut h = HessianMatrix::zeros(hidden);
    let x: Vec<f32> = (0..64 * hidden)
        .map(|i| ((i as f32) * 0.09).sin())
        .collect();
    h.accumulate_activations(&x, 64).unwrap();
    let mut arch = HessianArchive::new();
    arch.insert("blk.0.attn_q.weight", &h, false).unwrap();
    let hes_path = dir.join("h.dubu-hes");
    arch.write_to(&hes_path).unwrap();

    let mut sens = SensitivityProfile::default();
    sens.layer_kld_sensitivity.insert(0, 4.0);
    let sens_path = dir.join("sens.json");
    std::fs::write(&sens_path, serde_json::to_vec(&sens).unwrap()).unwrap();

    // Run full quantize pipeline with --gsq, --empirical, --hessians, and --sensitivity.
    let out_dir = dir.join("out");
    run_quantize(QuantizeOptions {
        input: gguf_path,
        imatrix: None,
        tp: 1,
        recipe: "budget".into(),
        output_dir: out_dir.clone(),
        threads: 1,
        analyze: false,
        budget_gb: Some(1.0),
        workload: "general".into(),
        ctx: Some(64),
        batch: 1,
        d_over_n: None,
        block_ldlq: false,
        e2e_qp: false,
        gsq: true,
        empirical: true,
        hessians: Some(hes_path),
        sensitivity: Some(sens_path),
        lora: None,
    })
    .unwrap();
    let shard = ShardFile::open(out_dir.join("model.dubu")).unwrap();
    assert!(shard.has_tensor("blk.0.attn_q.weight"));
    assert!(shard.has_tensor("blk.0.ffn_gate.weight"));

    // Separate Q2_K & IQ4_XS GGUF ingest -> .dubu roundtrip (4x256 matrices).
    let mut gw2 = GgufWriter::new();
    gw2.add_kv("general.architecture", GgufValue::String("llama".into()));
    gw2.add_kv("llama.block_count", GgufValue::U32(1));
    gw2.add_kv("llama.embedding_length", GgufValue::U32(256));
    gw2.add_kv("llama.feed_forward_length", GgufValue::U32(256));
    gw2.add_kv("llama.attention.head_count", GgufValue::U32(4));
    gw2.add_kv("llama.attention.head_count_kv", GgufValue::U32(2));
    gw2.add_kv("llama.context_length", GgufValue::U32(256));
    gw2.add_kv("llama.rope.dimension_count", GgufValue::U32(64));
    gw2.add_kv(
        "llama.attention.layer_norm_rms_epsilon",
        GgufValue::F32(1e-5),
    );
    gw2.add_kv(
        "tokenizer.ggml.tokens",
        GgufValue::Array((0..4).map(|i| GgufValue::String(format!("t{i}"))).collect()),
    );
    let ones_256 = f32_bytes(&vec![1.0; 256]);
    gw2.add_tensor("token_embd.weight", vec![256, 4], GgmlType::Q2_K, &q2k_mat);
    gw2.add_tensor("output.weight", vec![256, 4], GgmlType::IQ4_XS, &iq4xs_mat);
    gw2.add_tensor("output_norm.weight", vec![256], GgmlType::F32, &ones_256);
    gw2.add_tensor(
        "blk.0.attn_norm.weight",
        vec![256],
        GgmlType::F32,
        &ones_256,
    );
    gw2.add_tensor("blk.0.ffn_norm.weight", vec![256], GgmlType::F32, &ones_256);
    gw2.add_tensor(
        "blk.0.attn_q.weight",
        vec![256, 4],
        GgmlType::Q2_K,
        &q2k_mat,
    );
    gw2.add_tensor(
        "blk.0.attn_k.weight",
        vec![256, 4],
        GgmlType::IQ4_XS,
        &iq4xs_mat,
    );
    gw2.add_tensor(
        "blk.0.attn_v.weight",
        vec![256, 4],
        GgmlType::IQ4_XS,
        &iq4xs_mat,
    );
    gw2.add_tensor(
        "blk.0.attn_output.weight",
        vec![256, 4],
        GgmlType::Q2_K,
        &q2k_mat,
    );
    gw2.add_tensor(
        "blk.0.ffn_gate.weight",
        vec![256, 4],
        GgmlType::Q2_K,
        &q2k_mat,
    );
    gw2.add_tensor(
        "blk.0.ffn_up.weight",
        vec![256, 4],
        GgmlType::IQ4_XS,
        &iq4xs_mat,
    );
    gw2.add_tensor(
        "blk.0.ffn_down.weight",
        vec![256, 4],
        GgmlType::IQ4_XS,
        &iq4xs_mat,
    );
    let gguf2_path = dir.join("q2k_iq4xs.gguf");
    gw2.write_to(&gguf2_path).unwrap();
    let out2 = dir.join("out_q2k_iq4xs");
    run_quantize(QuantizeOptions {
        input: gguf2_path,
        imatrix: None,
        tp: 1,
        recipe: "budget".into(),
        output_dir: out2.clone(),
        threads: 1,
        analyze: false,
        budget_gb: Some(1.0),
        workload: "general".into(),
        ctx: Some(64),
        batch: 1,
        d_over_n: None,
        block_ldlq: false,
        e2e_qp: false,
        gsq: true,
        empirical: false,
        hessians: None,
        sensitivity: None,
        lora: None,
    })
    .unwrap();
    let shard2 = ShardFile::open(out2.join("model.dubu")).unwrap();
    assert!(shard2.has_tensor("blk.0.attn_q.weight"));
    assert!(shard2.has_tensor("blk.0.ffn_up.weight"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dynamic_hq_recipe_auto_detects_super_weights_and_roundtrips() {
    use dubu_core::core::ShardFile;
    use dubu_core::gguf::{GgmlType, GgufValue, GgufWriter};

    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(
        QuantRecipe::parse("dynamic-hq").unwrap(),
        QuantRecipe::DynamicHq
    );

    // Super-weight kurtosis / peak-to-RMS detection
    let (rows, cols) = (8usize, 512usize);
    let smooth: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.13).sin() * 0.05)
        .collect();
    let sw_smooth = analyze_super_weight_stats("blk.5.ffn_down.weight", &smooth, rows, cols, None);
    assert!(!sw_smooth.is_super_weight);

    let mut spiked = smooth.clone();
    // Single huge super-weight entry on ffn_down -> peak/RMS > 18.0
    spiked[0] = 25.0;
    let sw_hit = analyze_super_weight_stats("blk.5.ffn_down.weight", &spiked, rows, cols, None);
    assert!(
        sw_hit.is_super_weight && sw_hit.peak_to_rms >= 18.0,
        "expected super-weight hit, got {sw_hit:?}"
    );

    // SensitivityProfile JSON roundtrip with empirical_kld + super_weight_tensors
    let mut prof = SensitivityProfile::default();
    prof.super_weight_tensors
        .insert("blk.0.ffn_down.weight".to_owned());
    prof.empirical_kld.insert(
        "blk.0.ffn_down.weight".to_owned(),
        std::collections::HashMap::from([(
            DType::DQ4,
            TensorKldMetrics {
                kld_mean: 0.03,
                kld_p99: 0.15,
                kld_max: 0.60,
                top1_flip_rate: 0.01,
            },
        )]),
    );
    let tmp = tempfile::tempdir().unwrap();
    let sens_path = tmp.path().join("sensitivity.json");
    prof.save_json(&sens_path).unwrap();
    let reloaded = SensitivityProfile::load_json(&sens_path).unwrap();
    assert!(reloaded.is_super_weight("blk.0.ffn_down.weight"));
    assert_eq!(
        reloaded.empirical_kld["blk.0.ffn_down.weight"][&DType::DQ4].kld_max,
        0.60
    );

    // End-to-end GGUF quantization with --recipe dynamic-hq
    let hidden = 128usize;
    let inter = 128usize;
    let vocab = 16usize;
    let mut gw = GgufWriter::new();
    gw.add_kv("general.architecture", GgufValue::String("llama".into()));
    gw.add_kv("llama.block_count", GgufValue::U32(1));
    gw.add_kv("llama.embedding_length", GgufValue::U32(hidden as u32));
    gw.add_kv("llama.feed_forward_length", GgufValue::U32(inter as u32));
    gw.add_kv("llama.attention.head_count", GgufValue::U32(4));
    gw.add_kv("llama.attention.head_count_kv", GgufValue::U32(2));
    gw.add_kv("llama.context_length", GgufValue::U32(256));
    gw.add_kv("llama.rope.dimension_count", GgufValue::U32(32));
    gw.add_kv(
        "llama.attention.layer_norm_rms_epsilon",
        GgufValue::F32(1e-5),
    );
    gw.add_kv(
        "tokenizer.ggml.tokens",
        GgufValue::Array(
            (0..vocab)
                .map(|i| GgufValue::String(format!("t{i}")))
                .collect(),
        ),
    );
    let f32_bytes = |v: &[f32]| -> Vec<u8> { bytemuck::cast_slice(v).to_vec() };
    let mat = |r: usize, c: usize, seed: usize| -> Vec<f32> {
        (0..r * c)
            .map(|i| (((i + seed) as f32) * 0.07).sin() * 0.1)
            .collect()
    };
    let ones = f32_bytes(&vec![1.0; hidden]);
    let embd_bytes = f32_bytes(&mat(vocab, hidden, 1));
    let out_bytes = f32_bytes(&mat(vocab, hidden, 2));
    let proj_specs = [
        ("attn_q.weight", hidden, 3),
        ("attn_k.weight", 64, 4),
        ("attn_v.weight", 64, 5),
        ("attn_output.weight", hidden, 6),
        ("ffn_gate.weight", hidden, 7),
        ("ffn_up.weight", hidden, 8),
        ("ffn_down.weight", hidden, 9),
    ];
    let proj_bytes: Vec<Vec<u8>> = proj_specs
        .iter()
        .map(|&(_, rows, s)| f32_bytes(&mat(rows, hidden, s)))
        .collect();
    gw.add_tensor(
        "token_embd.weight",
        vec![hidden, vocab],
        GgmlType::F32,
        &embd_bytes,
    );
    gw.add_tensor(
        "output.weight",
        vec![hidden, vocab],
        GgmlType::F32,
        &out_bytes,
    );
    gw.add_tensor("output_norm.weight", vec![hidden], GgmlType::F32, &ones);
    gw.add_tensor("blk.0.attn_norm.weight", vec![hidden], GgmlType::F32, &ones);
    gw.add_tensor("blk.0.ffn_norm.weight", vec![hidden], GgmlType::F32, &ones);
    for ((suffix, rows, _), bytes) in proj_specs.iter().zip(proj_bytes.iter()) {
        gw.add_tensor(
            format!("blk.0.{suffix}"),
            vec![hidden, *rows],
            GgmlType::F32,
            bytes,
        );
    }
    let gguf_path = tmp.path().join("dynamic_hq_test.gguf");
    gw.write_to(&gguf_path).unwrap();
    let out_dir = tmp.path().join("dynamic_hq_out");
    run_quantize_with_calibration(
        QuantizeOptions {
            input: gguf_path,
            imatrix: None,
            tp: 1,
            recipe: "dynamic-hq".into(),
            output_dir: out_dir.clone(),
            threads: 1,
            analyze: false,
            budget_gb: Some(1.0),
            workload: "reasoning".into(),
            ctx: Some(64),
            batch: 1,
            d_over_n: None,
            block_ldlq: false,
            e2e_qp: false,
            gsq: false,
            empirical: false,
            hessians: None,
            sensitivity: Some(sens_path),
            lora: None,
        },
        None,
    )
    .unwrap();
    let shard = ShardFile::open(out_dir.join("model.dubu")).unwrap();
    assert!(shard.has_tensor("blk.0.ffn_down.weight"));
    assert_eq!(shard.header.recipe, "dynamic-hq");

    // Verify importance conditioning prevents 1e8 pre-norm spikes from causing singular FWHT blocks
    let mut spiky_imp = vec![1.5e-3f32; 64];
    spiky_imp[0] = 2.3e5;
    spiky_imp[1] = 0.0;
    let cond = crate::quant::encode::condition_importance_diag(&spiky_imp);
    assert_eq!(cond.len(), 64);
    assert!((cond[0] - 32.0).abs() < 1e-6, "spike clamped to 32x median");
    assert!((cond[1] - 0.1).abs() < 1e-6, "zero clamped to 0.1x median");
    assert!(
        (cond[2] - 1.0).abs() < 1e-6,
        "median channel normalized to 1.0"
    );
}

#[test]
fn block32_rotated_hessian_quant_beats_diagonal_on_correlated_activations() {
    use crate::quant::calibrate::Block32HessianAccum;
    use crate::quant::encode::{
        active_block32_gsq_cfg, block32_cd_polish_cfg, encode_plane_matrix_with_block32,
    };
    use crate::quant::recipe::QuantContext;
    use dubu_core::core::block_ldlq::{
        quantize_u2_i8_block32_hessian_ldlq, quantize_u3_sliced_block32_hessian_ldlq,
        quantize_uprog24_block32_hessian_ldlq, quantize_uprog45_block32_hessian_ldlq,
        quantize_uprog46_block32_hessian_ldlq, quantize_uspq3_ldlq_block32_hessian_ldlq,
    };
    use dubu_core::core::gsq::{
        quantize_u2_i8_64_gsq_block32_hessian, quantize_u2_i8_gsq_block32_hessian,
        quantize_u3_sliced_gsq_block32_hessian, quantize_uprog24_gsq_block32_hessian,
        quantize_uprog45_gsq_block32_hessian, quantize_uprog46_gsq_block32_hessian,
        quantize_uspq3_ldlq_gsq_block32_hessian,
    };
    use dubu_core::core::{
        GsqConfig, HessianMatrix, dequantize_u2_i8_64_row, dequantize_u2_i8_row,
        dequantize_u3_sliced_row, dequantize_uprog24_row, dequantize_uprog45_row,
        dequantize_uprog46_row, dequantize_uspq3_ldlq_row, quantize_u2_i8_64_gsq,
        quantize_uprog24_block32_diag_ldlq, quantize_uspq3_ldlq_block32_diag_ldlq,
    };

    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (rows, cols) = (16usize, 64usize);
    let n_tok = 128usize;

    // Synthesize strongly correlated activations inside each 32-element block (low-rank latent
    // factors + small isotropic noise) so off-diagonal covariance carries real signal while
    // per-channel diagonal variance is nearly uniform.
    let mut x_rows = vec![0.0f32; n_tok * cols];
    let mut b32_acc = Block32HessianAccum::new(cols);
    let mut h_dense = HessianMatrix::zeros(cols);
    let mut diag_imp = vec![0.0f32; cols];
    for t in 0..n_tok {
        let f0 = ((t as f32) * 0.37).sin();
        let f1 = ((t as f32) * 0.71).cos();
        let f2 = ((t as f32) * 1.13).sin();
        let row = &mut x_rows[t * cols..(t + 1) * cols];
        for c in 0..cols {
            let phase = (c % 32) as f32;
            let corr = if c % 32 < 16 {
                2.5 * f0 + 1.5 * f1
            } else {
                2.5 * f2 - 1.2 * f1
            };
            let noise = 0.08 * (((t * 19 + c * 7) as f32) * 0.29 + phase).sin();
            row[c] = corr + noise;
            diag_imp[c] += row[c] * row[c];
        }
        b32_acc.accumulate_vector_spatial(row);
    }
    h_dense.accumulate_activations(&x_rows, n_tok).unwrap();
    let b32_h = b32_acc.finalize_conditioned();
    let upper = &b32_h.upper_blocks;
    let gsq_cfg = GsqConfig::default();

    let weights: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 13 + 5) as f32) * 0.17).sin() * 0.4 + (((i * 3) as f32) * 0.43).cos() * 0.2)
        .collect();

    // 1. Verify DQ4 with Block32 Hessian BlockLDLQ and GSQ both beat diagonal-only on exact
    //    empirical output Hessian trace distortion tr((W-W_hat) H (W-W_hat)^T).
    let q4_ldlq = quantize_uprog24_block32_hessian_ldlq(&weights, rows, cols, upper, true).unwrap();
    let q4_gsq =
        quantize_uprog24_gsq_block32_hessian(&weights, rows, cols, upper, &gsq_cfg).unwrap();
    let q4_diag =
        quantize_uprog24_block32_diag_ldlq(&weights, rows, cols, Some(&diag_imp), true).unwrap();
    let mut rec_ldlq = vec![0.0f32; rows * cols];
    let mut rec_gsq = vec![0.0f32; rows * cols];
    let mut rec_diag = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_uprog24_row(&q4_ldlq, r, &mut rec_ldlq[r * cols..(r + 1) * cols], false)
            .unwrap();
        dequantize_uprog24_row(&q4_gsq, r, &mut rec_gsq[r * cols..(r + 1) * cols], false).unwrap();
        dequantize_uprog24_row(&q4_diag, r, &mut rec_diag[r * cols..(r + 1) * cols], false)
            .unwrap();
    }
    let loss_q4_ldlq = h_dense.normalized_trace_distortion(&weights, &rec_ldlq, rows);
    let loss_q4_gsq = h_dense.normalized_trace_distortion(&weights, &rec_gsq, rows);
    let loss_q4_diag = h_dense.normalized_trace_distortion(&weights, &rec_diag, rows);
    let cd0_cfg = block32_cd_polish_cfg();
    let q4_cd0 =
        quantize_uprog24_gsq_block32_hessian(&weights, rows, cols, upper, &cd0_cfg).unwrap();
    let mut rec_cd0 = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_uprog24_row(&q4_cd0, r, &mut rec_cd0[r * cols..(r + 1) * cols], false).unwrap();
    }
    let loss_q4_cd0 = h_dense.normalized_trace_distortion(&weights, &rec_cd0, rows);
    assert!(
        loss_q4_ldlq < loss_q4_diag,
        "DQ4 block32_hessian_ldlq must beat diagonal-only on correlated H: ldlq={loss_q4_ldlq:.6} vs diag={loss_q4_diag:.6}"
    );
    assert!(
        loss_q4_cd0 <= loss_q4_ldlq + 1e-6,
        "DQ4 cd0 must match or beat block32_hessian_ldlq: cd0={loss_q4_cd0:.6} vs ldlq={loss_q4_ldlq:.6}"
    );
    assert!(
        loss_q4_gsq <= loss_q4_ldlq + 1e-6,
        "DQ4 gsq_block32_hessian must match or beat block32_hessian_ldlq: gsq={loss_q4_gsq:.6} vs ldlq={loss_q4_ldlq:.6}"
    );

    // 2. Verify outlier-masked DQ3X BlockLDLQ and GSQ both strictly beat diagonal-only.
    let q3x_ldlq =
        quantize_uspq3_ldlq_block32_hessian_ldlq(&weights, rows, cols, upper, true).unwrap();
    let q3x_gsq =
        quantize_uspq3_ldlq_gsq_block32_hessian(&weights, rows, cols, upper, &gsq_cfg).unwrap();
    let q3x_diag =
        quantize_uspq3_ldlq_block32_diag_ldlq(&weights, rows, cols, Some(&diag_imp), true).unwrap();
    let mut rec3x_ldlq = vec![0.0f32; rows * cols];
    let mut rec3x_gsq = vec![0.0f32; rows * cols];
    let mut rec3x_diag = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_uspq3_ldlq_row(&q3x_ldlq, r, &mut rec3x_ldlq[r * cols..(r + 1) * cols]).unwrap();
        dequantize_uspq3_ldlq_row(&q3x_gsq, r, &mut rec3x_gsq[r * cols..(r + 1) * cols]).unwrap();
        dequantize_uspq3_ldlq_row(&q3x_diag, r, &mut rec3x_diag[r * cols..(r + 1) * cols]).unwrap();
    }
    let loss3x_ldlq = h_dense.normalized_trace_distortion(&weights, &rec3x_ldlq, rows);
    let loss3x_gsq = h_dense.normalized_trace_distortion(&weights, &rec3x_gsq, rows);
    let loss3x_diag = h_dense.normalized_trace_distortion(&weights, &rec3x_diag, rows);
    assert!(
        loss3x_ldlq < loss3x_diag && loss3x_gsq < loss3x_diag,
        "DQ3X outlier-masked block32 Hessian must beat diagonal-only: ldlq={loss3x_ldlq:.6}, gsq={loss3x_gsq:.6}, diag={loss3x_diag:.6}"
    );
    assert!(
        loss3x_gsq <= loss3x_ldlq + 1e-6,
        "DQ3X gsq_block32_hessian must match or beat block32_hessian_ldlq: gsq={loss3x_gsq:.6} vs ldlq={loss3x_ldlq:.6}"
    );

    // 3. Verify DQ2_64 block-32 Hessian GSQ beats diagonal-only DQ2_64 GSQ on correlated H.
    let q2_64_b32 =
        quantize_u2_i8_64_gsq_block32_hessian(&weights, rows, cols, upper, &gsq_cfg).unwrap();
    let q2_64_diag =
        quantize_u2_i8_64_gsq(&weights, rows, cols, Some(&diag_imp), &gsq_cfg).unwrap();
    let mut rec2_64_b32 = vec![0.0f32; rows * cols];
    let mut rec2_64_diag = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_u2_i8_64_row(&q2_64_b32, r, &mut rec2_64_b32[r * cols..(r + 1) * cols]).unwrap();
        dequantize_u2_i8_64_row(&q2_64_diag, r, &mut rec2_64_diag[r * cols..(r + 1) * cols])
            .unwrap();
    }
    let loss2_64_b32 = h_dense.normalized_trace_distortion(&weights, &rec2_64_b32, rows);
    let loss2_64_diag = h_dense.normalized_trace_distortion(&weights, &rec2_64_diag, rows);
    assert!(
        loss2_64_b32 < loss2_64_diag,
        "DQ2_64 gsq_block32_hessian must beat diagonal-only: b32={loss2_64_b32:.6} vs diag={loss2_64_diag:.6}"
    );

    // 4. Verify strictly monotonic trace distortion across DQ2..DQ6 for both BlockLDLQ and GSQ.
    let q2_ldlq = quantize_u2_i8_block32_hessian_ldlq(&weights, rows, cols, upper, true).unwrap();
    let q3_ldlq =
        quantize_u3_sliced_block32_hessian_ldlq(&weights, rows, cols, upper, true).unwrap();
    let q5_ldlq = quantize_uprog45_block32_hessian_ldlq(&weights, rows, cols, upper, true).unwrap();
    let q6_ldlq = quantize_uprog46_block32_hessian_ldlq(&weights, rows, cols, upper, true).unwrap();

    let q2_gsq = quantize_u2_i8_gsq_block32_hessian(&weights, rows, cols, upper, &gsq_cfg).unwrap();
    let q3_gsq =
        quantize_u3_sliced_gsq_block32_hessian(&weights, rows, cols, upper, &gsq_cfg).unwrap();
    let q5_gsq =
        quantize_uprog45_gsq_block32_hessian(&weights, rows, cols, upper, &gsq_cfg).unwrap();
    let q6_gsq =
        quantize_uprog46_gsq_block32_hessian(&weights, rows, cols, upper, &gsq_cfg).unwrap();

    let mut rec2 = vec![0.0f32; rows * cols];
    let mut rec3 = vec![0.0f32; rows * cols];
    let mut rec5 = vec![0.0f32; rows * cols];
    let mut rec6 = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_u2_i8_row(&q2_ldlq, r, &mut rec2[r * cols..(r + 1) * cols]).unwrap();
        dequantize_u3_sliced_row(&q3_ldlq, r, &mut rec3[r * cols..(r + 1) * cols], false).unwrap();
        dequantize_uprog45_row(&q5_ldlq, r, &mut rec5[r * cols..(r + 1) * cols], false).unwrap();
        dequantize_uprog46_row(&q6_ldlq, r, &mut rec6[r * cols..(r + 1) * cols], 6).unwrap();
    }
    let l2 = h_dense.normalized_trace_distortion(&weights, &rec2, rows);
    let l3 = h_dense.normalized_trace_distortion(&weights, &rec3, rows);
    let l5 = h_dense.normalized_trace_distortion(&weights, &rec5, rows);
    let l6 = h_dense.normalized_trace_distortion(&weights, &rec6, rows);
    assert!(
        l6 < l5 && l5 < loss_q4_ldlq && loss_q4_ldlq < l3 && l3 < l2,
        "expected strictly monotonic BlockLDLQ trace distortion DQ6 < DQ5 < DQ4 < DQ3 < DQ2, got {l6:.6}, {l5:.6}, {loss_q4_ldlq:.6}, {l3:.6}, {l2:.6}"
    );

    for r in 0..rows {
        dequantize_u2_i8_row(&q2_gsq, r, &mut rec2[r * cols..(r + 1) * cols]).unwrap();
        dequantize_u3_sliced_row(&q3_gsq, r, &mut rec3[r * cols..(r + 1) * cols], false).unwrap();
        dequantize_uprog45_row(&q5_gsq, r, &mut rec5[r * cols..(r + 1) * cols], false).unwrap();
        dequantize_uprog46_row(&q6_gsq, r, &mut rec6[r * cols..(r + 1) * cols], 6).unwrap();
    }
    let g2 = h_dense.normalized_trace_distortion(&weights, &rec2, rows);
    let g3 = h_dense.normalized_trace_distortion(&weights, &rec3, rows);
    let g5 = h_dense.normalized_trace_distortion(&weights, &rec5, rows);
    let g6 = h_dense.normalized_trace_distortion(&weights, &rec6, rows);
    assert!(
        g6 < g5 && g5 < loss_q4_gsq && loss_q4_gsq < g3 && g3 < g2,
        "expected strictly monotonic GSQ trace distortion DQ6 < DQ5 < DQ4 < DQ3 < DQ2, got {g6:.6}, {g5:.6}, {loss_q4_gsq:.6}, {g3:.6}, {g2:.6}"
    );

    // 5. Verify encode_plane_matrix_with_block32 dispatches exact bit-identical planes to
    //    core::gsq::quantize_*_gsq_block32_hessian (fast 4-step sub-4b GSQ + 0-step SIMD CD
    //    polish for DynamicHq DQ4/DQ5/DQ6, full 36-step GSQ for explicit --gsq) and
    //    core::block_ldlq::quantize_*_block32_hessian_ldlq (for non-E2E-QP / non-GSQ BlockLDLQ).
    {
        let qctx_dyn = QuantContext::from_flags(true, true, false, true, None);

        let sub4_cfg = active_block32_gsq_cfg(&qctx_dyn);
        assert_eq!(sub4_cfg.steps, 4);
        let q3x_sub4 =
            quantize_uspq3_ldlq_gsq_block32_hessian(&weights, rows, cols, upper, &sub4_cfg)
                .unwrap();
        let q2_64_sub4 =
            quantize_u2_i8_64_gsq_block32_hessian(&weights, rows, cols, upper, &sub4_cfg).unwrap();

        let (_, p_q3x) = encode_plane_matrix_with_block32(
            &qctx_dyn,
            "test.dq3x",
            &weights,
            rows,
            cols,
            DType::DQ3X,
            Some(&diag_imp),
            None,
            Some(&b32_h),
        )
        .unwrap();
        assert_eq!(
            p_q3x[0].1.as_slice(),
            bytemuck::cast_slice::<u32, u8>(&q3x_sub4.dense.plane_b2)
        );
        assert_eq!(
            p_q3x[3].1.as_slice(),
            bytemuck::cast_slice::<u32, u8>(&q3x_sub4.outliers)
        );

        let (_, p_q2_64) = encode_plane_matrix_with_block32(
            &qctx_dyn,
            "test.dq2_64",
            &weights,
            rows,
            cols,
            DType::DQ2_64,
            Some(&diag_imp),
            None,
            Some(&b32_h),
        )
        .unwrap();
        assert_eq!(
            p_q2_64[0].1.as_slice(),
            bytemuck::cast_slice::<u32, u8>(&q2_64_sub4.plane_b2)
        );

        let (_, p_q4) = encode_plane_matrix_with_block32(
            &qctx_dyn,
            "test.dq4",
            &weights,
            rows,
            cols,
            DType::DQ4,
            Some(&diag_imp),
            None,
            Some(&b32_h),
        )
        .unwrap();
        assert_eq!(
            p_q4[0].1.as_slice(),
            bytemuck::cast_slice::<u32, u8>(&q4_cd0.plane_hi)
        );
        assert_eq!(
            p_q4[1].1.as_slice(),
            bytemuck::cast_slice::<u32, u8>(&q4_cd0.plane_lo)
        );

        let qctx_gsq = QuantContext::from_flags(true, true, true, true, None);
        assert_eq!(active_block32_gsq_cfg(&qctx_gsq).steps, gsq_cfg.steps);
        let (_, p_q4_gsq) = encode_plane_matrix_with_block32(
            &qctx_gsq,
            "test.dq4_gsq",
            &weights,
            rows,
            cols,
            DType::DQ4,
            Some(&diag_imp),
            None,
            Some(&b32_h),
        )
        .unwrap();
        assert_eq!(
            p_q4_gsq[0].1.as_slice(),
            bytemuck::cast_slice::<u32, u8>(&q4_gsq.plane_hi)
        );
        assert_eq!(
            p_q4_gsq[1].1.as_slice(),
            bytemuck::cast_slice::<u32, u8>(&q4_gsq.plane_lo)
        );

        // Non-DynamicHq, non-GSQ BlockLDLQ dispatches DQ3X to outlier-masked block32_hessian_ldlq.
        let qctx_ldlq = QuantContext::from_flags(true, true, false, false, None);
        let (_, p_q3x_ldlq) = encode_plane_matrix_with_block32(
            &qctx_ldlq,
            "test.dq3x_ldlq",
            &weights,
            rows,
            cols,
            DType::DQ3X,
            Some(&diag_imp),
            None,
            Some(&b32_h),
        )
        .unwrap();
        assert_eq!(
            p_q3x_ldlq[0].1.as_slice(),
            bytemuck::cast_slice::<u32, u8>(&q3x_ldlq.dense.plane_b2)
        );
        assert_eq!(
            p_q3x_ldlq[3].1.as_slice(),
            bytemuck::cast_slice::<u32, u8>(&q3x_ldlq.outliers)
        );
    }
}

#[test]
fn dynamic_hq_moe_3d_separate_and_fused_gate_up_with_block32_hessian() {
    use crate::quant::calibrate::{
        Block32HessianAccum, Block32HessianArchive, load_sampled_gguf_weights,
    };
    use dubu_core::core::ShardFile;
    use dubu_core::gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};

    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = tempfile::tempdir().unwrap();
    let hidden = 64usize;
    let ex_inter = 32usize;
    let n_exp = 4usize;
    let vocab = 16usize;

    let mut gw = GgufWriter::new();
    gw.add_kv("general.architecture", GgufValue::String("qwen3moe".into()));
    gw.add_kv("qwen3moe.block_count", GgufValue::U32(2));
    gw.add_kv("qwen3moe.embedding_length", GgufValue::U32(hidden as u32));
    gw.add_kv(
        "qwen3moe.feed_forward_length",
        GgufValue::U32(hidden as u32),
    );
    gw.add_kv(
        "qwen3moe.expert_feed_forward_length",
        GgufValue::U32(ex_inter as u32),
    );
    gw.add_kv("qwen3moe.expert_count", GgufValue::U32(n_exp as u32));
    gw.add_kv("qwen3moe.expert_used_count", GgufValue::U32(2));
    gw.add_kv("qwen3moe.attention.head_count", GgufValue::U32(2));
    gw.add_kv("qwen3moe.attention.head_count_kv", GgufValue::U32(2));
    gw.add_kv("qwen3moe.context_length", GgufValue::U32(256));
    gw.add_kv("qwen3moe.rope.dimension_count", GgufValue::U32(32));
    gw.add_kv(
        "qwen3moe.attention.layer_norm_rms_epsilon",
        GgufValue::F32(1e-5),
    );
    gw.add_kv(
        "tokenizer.ggml.tokens",
        GgufValue::Array(
            (0..vocab)
                .map(|i| GgufValue::String(format!("t{i}")))
                .collect(),
        ),
    );

    let f32_bytes = |v: &[f32]| -> Vec<u8> { bytemuck::cast_slice(v).to_vec() };
    let mat = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i + seed) as f32) * 0.11).sin() * 0.15)
            .collect()
    };
    let ones = f32_bytes(&vec![1.0f32; hidden]);
    let embd = f32_bytes(&mat(vocab * hidden, 1));
    let out = f32_bytes(&mat(vocab * hidden, 2));
    let qkv = f32_bytes(&mat(hidden * hidden, 3));
    let router = f32_bytes(&mat(n_exp * hidden, 4));
    let gate_sep = f32_bytes(&mat(n_exp * ex_inter * hidden, 5));
    let up_sep = f32_bytes(&mat(n_exp * ex_inter * hidden, 6));
    let down_sep = f32_bytes(&mat(n_exp * hidden * ex_inter, 7));
    // Fused gate_up_exps: [cols=hidden, erows=2*ex_inter, n_exp] with distinct per-expert scale.
    let mut fused_vals = mat(n_exp * (2 * ex_inter) * hidden, 8);
    // Tag upper half (up) vs lower half (gate) so split correctness is verified.
    for e in 0..n_exp {
        let base = e * (2 * ex_inter) * hidden;
        for v in &mut fused_vals[base..base + ex_inter * hidden] {
            *v = 0.25;
        }
        for v in &mut fused_vals[base + ex_inter * hidden..base + 2 * ex_inter * hidden] {
            *v = -0.5;
        }
    }
    let gate_up_fused = f32_bytes(&fused_vals);
    let fused_scales = f32_bytes(&[2.0f32, 2.0, 2.0, 2.0]);

    gw.add_tensor(
        "token_embd.weight",
        vec![hidden, vocab],
        GgmlType::F32,
        &embd,
    );
    gw.add_tensor("output.weight", vec![hidden, vocab], GgmlType::F32, &out);
    gw.add_tensor("output_norm.weight", vec![hidden], GgmlType::F32, &ones);
    for l in 0..2usize {
        gw.add_tensor(
            format!("blk.{l}.attn_norm.weight"),
            vec![hidden],
            GgmlType::F32,
            &ones,
        );
        gw.add_tensor(
            format!("blk.{l}.ffn_norm.weight"),
            vec![hidden],
            GgmlType::F32,
            &ones,
        );
        for s in ["attn_q", "attn_k", "attn_v", "attn_output"] {
            gw.add_tensor(
                format!("blk.{l}.{s}.weight"),
                vec![hidden, hidden],
                GgmlType::F32,
                &qkv,
            );
        }
        gw.add_tensor(
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![hidden, n_exp],
            GgmlType::F32,
            &router,
        );
    }
    // Layer 0: separate 3D MoE tensors
    gw.add_tensor(
        "blk.0.ffn_gate_exps.weight",
        vec![hidden, ex_inter, n_exp],
        GgmlType::F32,
        &gate_sep,
    );
    gw.add_tensor(
        "blk.0.ffn_up_exps.weight",
        vec![hidden, ex_inter, n_exp],
        GgmlType::F32,
        &up_sep,
    );
    gw.add_tensor(
        "blk.0.ffn_down_exps.weight",
        vec![ex_inter, hidden, n_exp],
        GgmlType::F32,
        &down_sep,
    );
    // Layer 1: fused 3D ffn_gate_up_exps + per-expert .scale
    gw.add_tensor(
        "blk.1.ffn_gate_up_exps.weight",
        vec![hidden, 2 * ex_inter, n_exp],
        GgmlType::F32,
        &gate_up_fused,
    );
    gw.add_tensor(
        "blk.1.ffn_gate_up_exps.scale",
        vec![n_exp],
        GgmlType::F32,
        &fused_scales,
    );
    gw.add_tensor(
        "blk.1.ffn_down_exps.weight",
        vec![ex_inter, hidden, n_exp],
        GgmlType::F32,
        &down_sep,
    );

    let gguf_path = tmp.path().join("synthetic_moe.gguf");
    gw.write_to(&gguf_path).unwrap();

    // 1. Verify load_sampled_gguf_weights supports both separate 3D and fused split 3D MoE experts.
    let gguf = GgufFile::open(&gguf_path).unwrap();
    let (r0, c0, _) = load_sampled_gguf_weights(&gguf, "blk.0.ffn_gate_exps.weight", 16)
        .expect("separate 3D gate_exps sampled");
    assert_eq!((r0, c0), (16, hidden));
    let (rg, cg, sg) = load_sampled_gguf_weights(&gguf, "blk.1.ffn_gate_exps.weight", 16)
        .expect("fused 3D gate_exps split sampled");
    let (ru, cu, su) = load_sampled_gguf_weights(&gguf, "blk.1.ffn_up_exps.weight", 16)
        .expect("fused 3D up_exps split sampled");
    assert_eq!((rg, cg), (16, hidden));
    assert_eq!((ru, cu), (16, hidden));
    assert!((sg[0] - 0.5).abs() < 1e-5, "scale=2.0 * 0.25 -> 0.5");
    assert!((su[0] + 1.0).abs() < 1e-5, "scale=2.0 * -0.5 -> -1.0");

    // 2. Build DUBUHB32 archive covering both layers' shared ffn_in and quantize with dynamic-hq.
    let mut b32 = Block32HessianArchive::new();
    for l in 0..2usize {
        let mut acc = Block32HessianAccum::new(hidden);
        for t in 0..32usize {
            let x: Vec<f32> = (0..hidden)
                .map(|c| (((t * 7 + c * 3 + l) as f32) * 0.13).sin())
                .collect();
            acc.accumulate_vector_spatial(&x);
        }
        b32.insert(format!("blk.{l}.ffn_in"), acc.finalize_conditioned())
            .unwrap();
    }
    assert!(
        b32.get_for_tensor("blk.1.ffn_gate_up_exps.weight", hidden)
            .is_some()
    );
    let b32_path = tmp.path().join("block32_hessians.dubu-b32");
    b32.write_to(&b32_path).unwrap();

    let out_dir = tmp.path().join("moe_out");
    run_quantize_with_calibration(
        QuantizeOptions {
            input: gguf_path,
            imatrix: None,
            tp: 1,
            recipe: "dynamic-hq".into(),
            output_dir: out_dir.clone(),
            threads: 1,
            analyze: false,
            budget_gb: Some(1.0),
            workload: "general".into(),
            ctx: Some(64),
            batch: 1,
            d_over_n: None,
            block_ldlq: true,
            e2e_qp: true,
            gsq: false,
            empirical: true,
            hessians: Some(b32_path),
            sensitivity: None,
            lora: None,
        },
        None,
    )
    .unwrap();

    let shard = ShardFile::open(out_dir.join("model.dubu")).unwrap();
    for l in 0..2usize {
        for suffix in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            let name = format!("blk.{l}.{suffix}");
            assert!(
                shard.has_tensor(&name),
                "missing quantized MoE tensor {name}"
            );
            let dt = shard.tensor(&name).unwrap().dtype;
            assert!(
                matches!(dt, DType::Q8_0 | DType::DQ4 | DType::DQ3 | DType::DQ2),
                "MoE tensor {name} must stay within kernel-supported MoE ladder, got {dt:?}"
            );
        }
        assert_eq!(
            shard
                .tensor(&format!("blk.{l}.ffn_gate_exps.weight"))
                .unwrap()
                .dtype,
            shard
                .tensor(&format!("blk.{l}.ffn_up_exps.weight"))
                .unwrap()
                .dtype
        );
    }
}

#[test]
fn dq4_budget_sizing_rounds_blocks_up() {
    for &rows in &[1usize, 3, 4, 5] {
        for &cols in &[1usize, 16, 31, 32, 33, 64, 65] {
            let pr = rows.div_ceil(4) * 4;
            let bpr = cols.div_ceil(32);
            let expected = (pr * bpr * 4 + rows.div_ceil(4) * bpr) * 4;
            assert_eq!(est_matrix_bytes(rows, cols, DType::DQ4), expected);
            assert!(est_matrix_bytes(rows, cols, DType::DQ4) > 0);
        }
    }
}

fn ling3_config(shared_intermediate_size: usize) -> ModelConfig {
    use dubu_models::models::config::Ling3Config;
    ModelConfig {
        arch: ModelArch::Ling3,
        n_layers: 1,
        hidden_size: 64,
        intermediate_size: 64,
        expert_intermediate_size: 64,
        n_heads: 8,
        n_kv_heads: 1,
        head_dim: 32,
        vocab_size: 64,
        max_context_len: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_neox: false,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts: 2,
        n_experts_used: 1,
        frontier: FrontierConfig {
            n_layer_dense_lead: 0,
            has_shared_expert: true,
            shared_intermediate_size,
            ling3: Ling3Config {
                kda_num_heads: 8,
                ..Ling3Config::default()
            },
            ..FrontierConfig::default()
        },
    }
}

#[test]
fn ling3_zero_shared_intermediate_omits_phantom_shexp_specs() {
    let zero = ling3_config(0);
    let plan = build_model_budget_plan(&zero, 8, 1024.0, WorkloadClass::General, 64, 1, None, None)
        .unwrap();
    assert!(
        plan.tensor_dtypes.keys().all(|k| !k.contains("_shexp.")),
        "zero shared width must not emit shexp specs: {:?}",
        plan.tensor_dtypes
            .keys()
            .filter(|k| k.contains("shexp"))
            .collect::<Vec<_>>()
    );

    let shared = ling3_config(64);
    let plan = build_model_budget_plan(
        &shared,
        8,
        1024.0,
        WorkloadClass::General,
        64,
        1,
        None,
        None,
    )
    .unwrap();
    for suffix in [
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
    ] {
        assert!(
            plan.tensor_dtypes.contains_key(&format!("blk.0.{suffix}")),
            "expected shared-expert spec blk.0.{suffix}"
        );
    }
}

#[test]
fn deepseek_v41_budget_plan_uses_mla_hc_and_indexer_specs() {
    use dubu_models::models::config::DeepSeekV41Config;
    let cfg = ModelConfig {
        arch: ModelArch::DeepSeekV41,
        n_layers: 2,
        hidden_size: 64,
        intermediate_size: 64,
        expert_intermediate_size: 64,
        n_heads: 4,
        n_kv_heads: 1,
        head_dim: 32,
        vocab_size: 64,
        max_context_len: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_neox: false,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts: 4,
        n_experts_used: 2,
        frontier: FrontierConfig {
            n_layer_dense_lead: 1,
            shared_intermediate_size: 32,
            has_shared_expert: true,
            deepseek41: DeepSeekV41Config {
                hc_mult: 2,
                q_lora_rank: 32,
                kv_lora_rank: 32,
                o_groups: 2,
                o_group_rank: 16,
                csa2_compress_ratios: vec![1, 0],
                csa2_comp_src: vec![-1, -1],
                csa2_indexer_heads: 2,
                csa2_indexer_dim: 16,
                engram_layers: vec![1],
                ..DeepSeekV41Config::default()
            },
            ..FrontierConfig::default()
        },
    };
    let plan = build_model_budget_plan(&cfg, 1, 1024.0, WorkloadClass::General, 64, 1, None, None)
        .unwrap();
    let keys = &plan.tensor_dtypes;
    for name in [
        "blk.0.attn_q_a.weight",
        "blk.0.attn_q_b.weight",
        "blk.0.attn_kv.weight",
        "blk.0.attn_out_a.weight",
        "blk.0.attn_out_b.weight",
        "blk.0.hc_attn_fn.weight",
        "blk.0.hc_ffn_fn.weight",
        "blk.0.attn_comp_wkv.weight",
        "blk.0.attn_comp_wgate.weight",
        "blk.0.indexer_attn_k.weight",
        "blk.0.indexer_attn_q_b.weight",
        "blk.0.indexer_proj.weight",
        "blk.0.ffn_gate.weight",
        "blk.1.engram_kv.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_gate_shexp.weight",
    ] {
        assert!(keys.contains_key(name), "missing DeepSeekV41 spec {name}");
    }
    assert!(!keys.contains_key("blk.0.attn_v.weight"));
    assert!(!keys.contains_key("blk.0.attn_output.weight"));
    assert!(!keys.contains_key("blk.1.attn_comp_wkv.weight"));
}

#[test]
fn quant_context_concurrent_isolation_is_deterministic() {
    use crate::quant::encode::encode_plane_matrix_with_block32;
    use crate::quant::recipe::QuantContext;
    use std::sync::{Arc, Barrier};

    let (rows, cols) = (8usize, 64usize);
    let weights: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 17 + 3) as f32) * 0.21).sin() * 0.5)
        .collect();
    let imp: Vec<f32> = (0..cols).map(|c| 1.0 + (c as f32) * 0.03).collect();

    let ctx_gsq = QuantContext::from_flags(true, true, true, true, None);
    let ctx_rtn = QuantContext::from_flags(false, false, false, false, None);

    let ref_gsq = encode_plane_matrix_with_block32(
        &ctx_gsq,
        "blk.0.attn_q.weight",
        &weights,
        rows,
        cols,
        DType::DQ4,
        Some(&imp),
        None,
        None,
    )
    .unwrap();
    let ref_rtn = encode_plane_matrix_with_block32(
        &ctx_rtn,
        "blk.0.attn_q.weight",
        &weights,
        rows,
        cols,
        DType::DQ4,
        Some(&imp),
        None,
        None,
    )
    .unwrap();
    assert_ne!(
        ref_gsq.1, ref_rtn.1,
        "opposing QuantContext flags must produce distinct quantized planes"
    );

    let barrier = Arc::new(Barrier::new(2));
    let w_a = weights.clone();
    let i_a = imp.clone();
    let b_a = Arc::clone(&barrier);
    let c_a = ctx_gsq.clone();
    let t_gsq = std::thread::spawn(move || {
        b_a.wait();
        (0..3)
            .map(|_| {
                encode_plane_matrix_with_block32(
                    &c_a,
                    "blk.0.attn_q.weight",
                    &w_a,
                    rows,
                    cols,
                    DType::DQ4,
                    Some(&i_a),
                    None,
                    None,
                )
                .unwrap()
            })
            .collect::<Vec<_>>()
    });

    let w_b = weights.clone();
    let i_b = imp.clone();
    let b_b = Arc::clone(&barrier);
    let c_b = ctx_rtn.clone();
    let t_rtn = std::thread::spawn(move || {
        b_b.wait();
        (0..3)
            .map(|_| {
                encode_plane_matrix_with_block32(
                    &c_b,
                    "blk.0.attn_q.weight",
                    &w_b,
                    rows,
                    cols,
                    DType::DQ4,
                    Some(&i_b),
                    None,
                    None,
                )
                .unwrap()
            })
            .collect::<Vec<_>>()
    });

    for out in t_gsq.join().unwrap() {
        assert_eq!(out, ref_gsq, "GSQ thread output drifted under concurrency");
    }
    for out in t_rtn.join().unwrap() {
        assert_eq!(out, ref_rtn, "RTN thread output drifted under concurrency");
    }
}

#[test]
fn unified_inventory_matches_budget_and_report_byte_totals_across_arches() {
    use crate::quant::budget::collect_model_tensor_inventory;
    use crate::quant::budget_report::summarize_inventory_bytes;
    use dubu_models::models::config::{
        DeepSeekV41Config, Ernie55Config, Gemma4Config, Hy4FlashConfig, Inkling2Config,
        Ling3Config, NemoChonkConfig, Qwen4Config,
    };

    let base_cfg = |arch: ModelArch, n_experts: usize| ModelConfig {
        arch,
        n_layers: 2,
        hidden_size: 64,
        intermediate_size: 128,
        expert_intermediate_size: 64,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 16,
        vocab_size: 128,
        max_context_len: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_neox: false,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts,
        n_experts_used: usize::from(n_experts > 0),
        frontier: FrontierConfig {
            n_layer_dense_lead: 1,
            has_shared_expert: true,
            shared_intermediate_size: 32,
            ..FrontierConfig::default()
        },
    };

    let mut qwen4 = base_cfg(ModelArch::Qwen4, 4);
    qwen4.frontier.qwen4 = Qwen4Config {
        hc_mult: 2,
        hc_low_rank: 64,
        ssm_k_heads: 2,
        ssm_v_heads: 4,
        ssm_d_k: 16,
        ssm_d_v: 16,
        ple_layers: vec![1],
        ple_n_heads: 2,
        qsa_indexer_heads: 2,
        qsa_indexer_dim: 16,
        ..Qwen4Config::default()
    };

    let mut nemochonk = base_cfg(ModelArch::NemoChonk, 4);
    nemochonk.frontier.nemochonk = NemoChonkConfig {
        hc_mult: 2,
        ssm_n_heads: 4,
        ssm_d_k: 16,
        ssm_d_v: 16,
        ssm_r_steps: 2,
        ssm_conv_kernel: 4,
        is_gdp: vec![true, false],
        indexer_n_heads: 2,
        indexer_head_dim: 16,
        layer_ffn_len: vec![64, 0],
        layer_expert_ffn_len: vec![0, 64],
        moe_latent_size: 32,
        ..NemoChonkConfig::default()
    };

    let muse = base_cfg(ModelArch::MuseGlimmer, 0);

    let mut ds41 = base_cfg(ModelArch::DeepSeekV41, 4);
    ds41.head_dim = 32;
    ds41.frontier.deepseek41 = DeepSeekV41Config {
        hc_mult: 2,
        q_lora_rank: 32,
        kv_lora_rank: 32,
        o_groups: 2,
        o_group_rank: 16,
        csa2_compress_ratios: vec![1, 0],
        csa2_comp_src: vec![-1, -1],
        csa2_indexer_heads: 2,
        csa2_indexer_dim: 16,
        engram_layers: vec![1],
        ..DeepSeekV41Config::default()
    };

    let mut hy4 = base_cfg(ModelArch::Hy4Flash, 4);
    hy4.frontier.rope_dim = 16;
    hy4.frontier.hy4 = Hy4FlashConfig {
        hc_mult: 2,
        q_lora_rank: 32,
        kv_lora_rank: 32,
        key_length_mla: 32,
        value_length_mla: 16,
        indexer_heads: 2,
        indexer_dim: 16,
        indexer_types: vec![true, false],
        head_counts: vec![4, 4],
        engram_layers: vec![1],
        engram_ple_dim: 32,
        engram_ngram_size: 3,
        engram_heads_per_ngram: 2,
        expert_latent_length: 32,
        ..Hy4FlashConfig::default()
    };

    let mut ling3 = base_cfg(ModelArch::Ling3, 4);
    ling3.frontier.ling3 = Ling3Config {
        kda_num_heads: 4,
        kda_head_dim: 16,
        kda_conv_kernel: 4,
        q_lora_rank: 32,
        kv_lora_rank: 32,
        qk_nope_head_dim: 16,
        qk_rope_head_dim: 16,
        v_head_dim: 16,
        index_n_heads: 2,
        index_head_dim: 16,
        ..Ling3Config::default()
    };

    let mut ernie55 = base_cfg(ModelArch::Ernie55, 4);
    ernie55.frontier.rope_dim = 16;
    ernie55.frontier.ernie55 = Ernie55Config {
        hc_mult: 2,
        q_lora_rank: 32,
        kv_lora_rank: 32,
        mla_qk_head_dim: 32,
        mla_v_head_dim: 16,
        hca_head_dim: 32,
        o_groups: 2,
        o_lora_rank: 16,
        compress_ratios: vec![16, 0],
        indexer_n_heads: 2,
        indexer_head_dim: 16,
        expert_latent_size: 32,
        ..Ernie55Config::default()
    };

    let mut inkling2 = base_cfg(ModelArch::Inkling2, 4);
    inkling2.frontier.sliding_window_pattern = vec![true, false];
    inkling2.frontier.inkling2 = Inkling2Config {
        shortconv_kernel: 4,
        n_rel: 2,
        rel_extent: 8,
        ..Inkling2Config::default()
    };

    let mut gemma4 = base_cfg(ModelArch::Gemma4, 0);
    gemma4.frontier.sliding_window_pattern = vec![true, false];
    gemma4.frontier.gemma4 = Gemma4Config {
        head_dim_swa: 16,
        head_dim_global: 32,
        n_kv_heads_swa: 2,
        n_kv_heads_global: 2,
        n_kv_shared_layers: 1,
        ..Gemma4Config::default()
    };

    let llama = base_cfg(ModelArch::Llama, 0);
    let qwen3 = base_cfg(ModelArch::Qwen3, 0);

    for (label, cfg) in [
        ("Qwen4", qwen4),
        ("NemoChonk", nemochonk),
        ("MuseGlimmer", muse),
        ("DeepSeekV41", ds41),
        ("Hy4Flash", hy4),
        ("Ling3", ling3),
        ("Ernie55", ernie55),
        ("Inkling2", inkling2),
        ("Gemma4", gemma4),
        ("Llama", llama),
        ("Qwen3", qwen3),
    ] {
        let tp = 2usize;
        let inv = collect_model_tensor_inventory(&cfg, tp);
        assert!(
            !inv.tensors.is_empty(),
            "{label}: inventory must not be empty"
        );
        let plan =
            build_model_budget_plan(&cfg, tp, 1024.0, WorkloadClass::General, 64, 1, None, None)
                .unwrap();
        let report = summarize_inventory_bytes(&inv, |e| {
            *plan
                .tensor_dtypes
                .get(&e.name)
                .unwrap_or_else(|| panic!("{label}: missing dtype for {}", e.name))
        });
        assert_eq!(
            report.total_weight_bytes as u64, plan.weights_bytes,
            "{label}: budget.rs and budget_report.rs byte totals must match exactly"
        );
        if cfg.arch == ModelArch::Gemma4 {
            assert!(
                inv.tensors.iter().any(|e| e.name == "blk.0.attn_k.weight"),
                "Gemma4 layer 0 must retain attn_k"
            );
            assert!(
                inv.tensors.iter().all(|e| e.name != "blk.1.attn_k.weight"),
                "Gemma4 shared-KV layer 1 must omit attn_k"
            );
        }
        if cfg.arch == ModelArch::DeepSeekV41 {
            let emb = inv
                .tensors
                .iter()
                .find(|e| e.name == "token_embd.weight")
                .unwrap();
            assert_eq!(
                emb.rows, cfg.vocab_size,
                "DeepSeekV41 token_embd must be replicated across TP ranks"
            );
        }
    }
}

#[test]
fn rowquad_ue5m3_scale_audit_flags_extreme_inputs_without_changing_dtype() {
    use crate::quant::encode::{audit_and_warn_ue5m3_scales, encode_plane_matrix};
    use crate::quant::recipe::QuantContext;

    let (rows, cols) = (4usize, 64usize);
    let mut weights = vec![0.25f32; rows * cols];
    // Block 0 (cols 0..32 of row 0): huge scale > UE5M3_MAX_VAL
    weights[0] = 1.0e8;
    // Block 1 (cols 32..64 of row 0): subnormal tiny non-zero scale < UE5M3_MIN_NORMAL
    for v in &mut weights[32..64] {
        *v = 1.0e-10;
    }
    // Block 2 (cols 0..32 of row 1): non-finite value
    weights[64] = f32::NAN;

    let stats =
        audit_and_warn_ue5m3_scales("blk.0.attn_q.weight", &weights, rows, cols, DType::DQ4)
            .expect("Row-Quad dtype must return UE5M3 audit stats");
    assert_eq!(stats.total_blocks, rows * (cols / 32));
    assert_eq!(stats.clamped_max_count, 1);
    assert_eq!(stats.underflow_zero_count, 1);
    assert_eq!(stats.non_finite_count, 1);

    // Non-Row-Quad dtype skips audit.
    assert!(
        audit_and_warn_ue5m3_scales("blk.0.norm.weight", &weights, rows, cols, DType::F32)
            .is_none()
    );

    // Encoding still succeeds and preserves the caller-requested row layout.
    let ctx = QuantContext::default();
    let (padded, planes) = encode_plane_matrix(
        &ctx,
        "blk.0.attn_q.weight",
        &weights,
        rows,
        cols,
        DType::DQ4,
        None,
        None,
    )
    .unwrap();
    assert_eq!(padded, rows);
    assert_eq!(planes.len(), 3);
}
