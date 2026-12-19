use super::*;
use dubu_models::FrontierConfig;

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
fn inkling2_gguf_run_quantize_tp2_end_to_end_parity() {
    use dubu_dist::{CommBackend, ParallelMode, WireDType, inproc::create_inproc_world};
    use dubu_gguf::GgufWriter;
    use dubu_kernels::{BackendPreference, UmaDevice};
    use dubu_kv::PagedKvCache;
    use dubu_models::{ExecutionScratch, LoadOptions, TransformerModel};
    use std::sync::Arc;

    let h = 64usize;
    let emb_rows = 64usize;
    let vocab_unpadded = 50usize;
    let n_layers = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 32usize;
    let n_rel = 4usize;
    let rel_extent = 5usize;
    let k_conv = 4usize;
    let n_experts = 4usize;
    let e_inter = 128usize;

    let mut seed = 0x5A17_9C21u64;
    fn gen_vec(seed: &mut u64, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let bits = ((*seed >> 40) as f32) / ((1u32 << 24) as f32);
                (bits * 2.0 - 1.0) * scale
            })
            .collect()
    }
    fn gen_norm(seed: &mut u64, len: usize) -> Vec<f32> {
        gen_vec(seed, len, 0.1)
            .into_iter()
            .map(|v| 0.9 + v)
            .collect()
    }

    let mut blobs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let push_vec = |blobs: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: String, v: &[f32]| {
        blobs.push((name, vec![v.len()], bytemuck::cast_slice(v).to_vec()));
    };
    let push_mat = |blobs: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                    name: String,
                    cols: usize,
                    rows: usize,
                    v: &[f32]| {
        blobs.push((name, vec![cols, rows], bytemuck::cast_slice(v).to_vec()));
    };
    let push_3d = |blobs: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                   name: String,
                   cols: usize,
                   rows: usize,
                   slices: usize,
                   v: &[f32]| {
        blobs.push((
            name,
            vec![cols, rows, slices],
            bytemuck::cast_slice(v).to_vec(),
        ));
    };

    let s = &mut seed;
    push_mat(
        &mut blobs,
        "token_embd.weight".into(),
        h,
        emb_rows,
        &gen_vec(s, emb_rows * h, 0.2),
    );
    push_mat(
        &mut blobs,
        "output.weight".into(),
        h,
        emb_rows,
        &gen_vec(s, emb_rows * h, 0.2),
    );
    push_vec(&mut blobs, "token_embd_norm.weight".into(), &gen_norm(s, h));
    push_vec(&mut blobs, "output_norm.weight".into(), &gen_norm(s, h));
    push_vec(
        &mut blobs,
        "output_res_query.weight".into(),
        &gen_vec(s, h, 0.2),
    );

    for l in 0..n_layers {
        let is_swa = l == 0;
        push_mat(
            &mut blobs,
            format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd,
            &gen_vec(s, nh * hd * h, 0.15),
        );
        push_mat(
            &mut blobs,
            format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            &gen_vec(s, nkv * hd * h, 0.15),
        );
        push_mat(
            &mut blobs,
            format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            &gen_vec(s, nkv * hd * h, 0.15),
        );
        push_mat(
            &mut blobs,
            format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &gen_vec(s, h * nh * hd, 0.15),
        );
        push_mat(
            &mut blobs,
            format!("blk.{l}.attn_gate.weight"),
            h,
            nh * hd,
            &gen_vec(s, nh * hd * h, 0.15),
        );
        push_mat(
            &mut blobs,
            format!("blk.{l}.attn_sink_proj.weight"),
            h,
            nh,
            &gen_vec(s, nh * h, 0.15),
        );
        push_mat(
            &mut blobs,
            format!("blk.{l}.attn_rel.weight"),
            h,
            nh * n_rel,
            &gen_vec(s, nh * n_rel * h, 0.15),
        );
        push_vec(
            &mut blobs,
            format!("blk.{l}.attn_rel_bias.weight"),
            &gen_vec(s, n_rel * (rel_extent - 1), 0.15),
        );
        push_vec(
            &mut blobs,
            format!("blk.{l}.attn_k_conv.weight"),
            &gen_vec(s, k_conv * nkv * hd, 0.15),
        );
        push_vec(
            &mut blobs,
            format!("blk.{l}.attn_v_conv.weight"),
            &gen_vec(s, k_conv * nkv * hd, 0.15),
        );
        push_vec(
            &mut blobs,
            format!("blk.{l}.attn_post_conv.weight"),
            &gen_vec(s, k_conv * h, 0.15),
        );
        push_vec(
            &mut blobs,
            format!("blk.{l}.ffn_post_conv.weight"),
            &gen_vec(s, k_conv * h, 0.15),
        );
        if is_swa {
            push_vec(
                &mut blobs,
                format!("blk.{l}.attn_norm.weight"),
                &gen_norm(s, h),
            );
        } else {
            push_vec(
                &mut blobs,
                format!("blk.{l}.attn_q_inp_norm.weight"),
                &gen_norm(s, h),
            );
            push_vec(
                &mut blobs,
                format!("blk.{l}.attn_k_inp_norm.weight"),
                &gen_norm(s, h),
            );
            push_vec(
                &mut blobs,
                format!("blk.{l}.attn_v_inp_norm.weight"),
                &gen_norm(s, h),
            );
            push_mat(
                &mut blobs,
                format!("blk.{l}.attn_k_conv_proj.weight"),
                h,
                nkv * k_conv,
                &gen_vec(s, nkv * k_conv * h, 0.15),
            );
            push_mat(
                &mut blobs,
                format!("blk.{l}.attn_v_conv_proj.weight"),
                h,
                nkv * k_conv,
                &gen_vec(s, nkv * k_conv * h, 0.15),
            );
            push_vec(
                &mut blobs,
                format!("blk.{l}.attn_res_query.weight"),
                &gen_vec(s, 3 * h, 0.2),
            );
        }
        push_vec(
            &mut blobs,
            format!("blk.{l}.ffn_res_query.weight"),
            &gen_vec(s, h, 0.2),
        );
        push_vec(
            &mut blobs,
            format!("blk.{l}.ffn_norm.weight"),
            &gen_norm(s, h),
        );
        push_mat(
            &mut blobs,
            format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            &gen_vec(s, n_experts * h, 0.15),
        );
        push_vec(
            &mut blobs,
            format!("blk.{l}.exp_probs_b.bias"),
            &gen_vec(s, n_experts, 0.05),
        );
        push_3d(
            &mut blobs,
            format!("blk.{l}.ffn_gate_up_exps.weight"),
            h,
            2 * e_inter,
            n_experts,
            &gen_vec(s, n_experts * 2 * e_inter * h, 0.15),
        );
        push_vec(
            &mut blobs,
            format!("blk.{l}.ffn_gate_up_exps.scale"),
            &[0.9, 1.1, 0.85, 1.15],
        );
        push_3d(
            &mut blobs,
            format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            &gen_vec(s, n_experts * h * e_inter, 0.15),
        );
        push_vec(
            &mut blobs,
            format!("blk.{l}.ffn_down_exps.scale"),
            &[1.05, 0.95, 1.1, 0.9],
        );
    }

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "inkling2");
    gw.add_u32("inkling2.block_count", n_layers as u32);
    gw.add_u32("inkling2.embedding_length", h as u32);
    gw.add_u32("inkling2.feed_forward_length", e_inter as u32);
    gw.add_u32("inkling2.expert_feed_forward_length", e_inter as u32);
    gw.add_u32("inkling2.expert_count", n_experts as u32);
    gw.add_u32("inkling2.expert_used_count", 2);
    gw.add_u32("inkling2.attention.head_count", nh as u32);
    gw.add_u32("inkling2.attention.head_count_kv", nkv as u32);
    gw.add_u32("inkling2.attention.key_length", hd as u32);
    gw.add_f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6);
    gw.add_bool_array("inkling2.sliding_window_pattern", &[true, false]);
    gw.add_u32("inkling2.attention.sliding_window", 4);
    gw.add_u32("inkling2.attention.relative_length", n_rel as u32);
    gw.add_u32("inkling2.attention.relative_extent", rel_extent as u32);
    gw.add_u32("inkling2.attn_res.block_size", 2);
    gw.add_u32("inkling2.shortconv.l_cache", k_conv as u32);
    gw.add_f32("inkling2.activation.situ_beta", 4.0);
    gw.add_f32("inkling2.activation.situ_linear_beta", 25.0);
    gw.add_f32("inkling2.expert_gating_scale", 8.0);
    gw.add_u32("inkling2.vocab_size", emb_rows as u32);
    gw.add_u32("inkling2.vocab_size_unpadded", vocab_unpadded as u32);
    gw.add_f32("inkling2.final_logit_softcapping", 30.0);
    for (name, dims, data) in &blobs {
        gw.add_tensor(name, dims.clone(), GgmlType::F32, data);
    }

    let work_dir = std::env::temp_dir().join(format!("inkling2_quant_e2e_{}", std::process::id()));
    let gguf_path = work_dir.join("model.gguf");
    let out_dir = work_dir.join("shards");
    std::fs::create_dir_all(&work_dir).unwrap();
    gw.write_to(&gguf_path).unwrap();

    run_quantize(QuantizeArgs {
        input: gguf_path.clone(),
        imatrix: None,
        tp: 2,
        recipe: "inkling2-small-4node-hq".into(),
        output_dir: out_dir.clone(),
        threads: 0,
        analyze: false,
        budget_gb: None,
        workload: "reasoning".into(),
        ctx: None,
        batch: 1,
        d_over_n: None,
        block_ldlq: false,
        e2e_qp: false,
    })
    .unwrap();

    let dev = UmaDevice::init(BackendPreference::Auto).expect("GPU device required");
    let gguf = GgufFile::open(&gguf_path).unwrap();
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let ref_kv_cfg = ref_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::Q8)
        .unwrap();
    let mut ref_kv = PagedKvCache::new(&dev, ref_kv_cfg).unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scr = ExecutionScratch::new(&dev, &ref_model.config, 8);
    ref_model
        .forward_logits_gpu(&[1, 3, 2, 4, 5], &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    ref_model
        .forward_logits_gpu(&[6], &mut ref_kv, &mut ref_seq, 5, &mut ref_scr)
        .unwrap();
    let ref_logits = ref_model.read_logits(&ref_scr).unwrap()[..vocab_unpadded].to_vec();

    let r0_path = out_dir.join("rank0-of-2.dubu");
    let r1_path = out_dir.join("rank1-of-2.dubu");
    let comms = create_inproc_world(2, WireDType::F32);
    let paths = [&r0_path, &r1_path];
    let results: Vec<(Vec<f32>, u32)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..2)
            .map(|r| {
                let comm: Arc<dyn CommBackend> = comms[r].clone();
                let shard_path = paths[r];
                let dev_r = dev.clone();
                s.spawn(move || {
                    let sh = dubu_core::DubuShardFile::open(shard_path).unwrap();
                    let model = TransformerModel::from_uma_shard_dist(
                        dev_r.clone(),
                        &sh,
                        &LoadOptions::default(),
                        Some((comm, ParallelMode::TensorParallel, None)),
                    )
                    .unwrap();
                    let kv_cfg = model
                        .config
                        .kv_cache_config_dist(&dev_r.profile, 32, KvDType::Q8, model.dist.as_ref())
                        .unwrap();
                    let mut kv = PagedKvCache::new(&dev_r, kv_cfg).unwrap();
                    let mut seq = kv.new_sequence(&dev_r);
                    let mut scr = ExecutionScratch::new(&dev_r, &model.config, 8);
                    model
                        .forward_logits_gpu(&[1, 3, 2, 4, 5], &mut kv, &mut seq, 0, &mut scr)
                        .unwrap();
                    model
                        .forward_logits_gpu(&[6], &mut kv, &mut seq, 5, &mut scr)
                        .unwrap();
                    let logits = model.read_logits(&scr).unwrap()[..vocab_unpadded].to_vec();
                    let top = model.argmax_next_token(&scr).unwrap();
                    (logits, top)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });

    let _ = std::fs::remove_dir_all(&work_dir);

    let max_diff = results[0]
        .0
        .iter()
        .zip(results[1].0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "TP=2 rank0 vs rank1 diff={max_diff}");
    assert_eq!(results[0].1, results[1].1);

    let dot: f32 = ref_logits
        .iter()
        .zip(results[0].0.iter())
        .map(|(&a, &b)| a * b)
        .sum();
    let n1: f32 = ref_logits.iter().map(|&a| a * a).sum::<f32>().sqrt();
    let n2: f32 = results[0].0.iter().map(|&b| b * b).sum::<f32>().sqrt();
    let cos = if n1 > 0.0 && n2 > 0.0 {
        dot / (n1 * n2)
    } else {
        1.0
    };
    assert!(
        cos > 0.96,
        "run_quantize inkling2-small-4node-hq TP=2 vs F32 GGUF cosine {cos} too low"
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

#[test]
fn ernie55_quantize_and_tp2_gpu_parity() {
    use dubu_dist::inproc::create_inproc_world;
    use dubu_dist::{CommBackend, ParallelMode, WireDType};
    use dubu_gguf::GgufWriter;
    use dubu_kernels::{BackendPreference, UmaDevice};
    use dubu_kv::PagedKvCache;
    use dubu_models::{ExecutionScratch, LoadOptions, TransformerModel};
    use std::sync::Arc;

    let n_layers = 3usize;
    let h = 64usize;
    let inter = 64usize;
    let n_heads = 4usize;
    let o_groups = 2usize;
    let o_lora = 32usize;
    let q_lora = 32usize;
    let kv_lora = 64usize;
    let rot_dim = 32usize;
    let mla_qk_nope = 32usize;
    let mla_qk_head = mla_qk_nope + rot_dim;
    let mla_v = 32usize;
    let hca_hd = 64usize;
    let ratio = 4usize;
    let swa = 4usize;
    let hc = 4usize;
    let hc_mix_dim = (2 + hc) * hc;
    let idx_nh = 2usize;
    let idx_dim = 64usize;
    let idx_topk = 4usize;
    let n_exp = 4usize;
    let k_used = 2usize;
    let moe_lat = 64usize;
    let moe_inter = 128usize; // /2 = 64 for U_PROG24 & Q8_0
    let vocab = 64usize; // /2 = 32 for Q8_0

    let mut s = 91827364u64;
    let gen_vec = |st: &mut u64, len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|_| {
                *st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((*st >> 33) as f32) / ((1u64 << 31) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    };
    let gen_norm = |st: &mut u64, len: usize| -> Vec<f32> {
        gen_vec(st, len, 0.15)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect()
    };
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    let mut blobs: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        (
            "token_embd.weight".into(),
            vec![h, vocab],
            f32_bytes(&gen_vec(&mut s, vocab * h, 0.2)),
        ),
        (
            "output_norm.weight".into(),
            vec![h],
            f32_bytes(&gen_norm(&mut s, h)),
        ),
        (
            "output.weight".into(),
            vec![h, vocab],
            f32_bytes(&gen_vec(&mut s, vocab * h, 0.2)),
        ),
        (
            "output_hc_fn.weight".into(),
            vec![hc * h, hc],
            f32_bytes(&gen_vec(&mut s, hc * hc * h, 0.1)),
        ),
        (
            "output_hc_base.weight".into(),
            vec![hc],
            f32_bytes(&gen_vec(&mut s, hc, 0.1)),
        ),
        ("output_hc_scale.weight".into(), vec![1], f32_bytes(&[0.2])),
    ];

    for l in 0..n_layers {
        let p = format!("blk.{l}");
        blobs.push((
            format!("{p}.attn_norm.weight"),
            vec![h],
            f32_bytes(&gen_norm(&mut s, h)),
        ));
        blobs.push((
            format!("{p}.ffn_norm.weight"),
            vec![h],
            f32_bytes(&gen_norm(&mut s, h)),
        ));
        blobs.push((
            format!("{p}.hc_attn_fn.weight"),
            vec![hc * h, hc_mix_dim],
            f32_bytes(&gen_vec(&mut s, hc_mix_dim * hc * h, 0.1)),
        ));
        blobs.push((
            format!("{p}.hc_attn_base.weight"),
            vec![hc_mix_dim],
            f32_bytes(&gen_vec(&mut s, hc_mix_dim, 0.1)),
        ));
        blobs.push((
            format!("{p}.hc_attn_scale.weight"),
            vec![3],
            f32_bytes(&[0.1, 0.1, 0.1]),
        ));
        blobs.push((
            format!("{p}.hc_ffn_fn.weight"),
            vec![hc * h, hc_mix_dim],
            f32_bytes(&gen_vec(&mut s, hc_mix_dim * hc * h, 0.1)),
        ));
        blobs.push((
            format!("{p}.hc_ffn_base.weight"),
            vec![hc_mix_dim],
            f32_bytes(&gen_vec(&mut s, hc_mix_dim, 0.1)),
        ));
        blobs.push((
            format!("{p}.hc_ffn_scale.weight"),
            vec![3],
            f32_bytes(&[0.1, 0.1, 0.1]),
        ));
        blobs.push((
            format!("{p}.attn_sinks.weight"),
            vec![n_heads],
            f32_bytes(&gen_vec(&mut s, n_heads, 0.2)),
        ));
        blobs.push((
            format!("{p}.attn_vha.weight"),
            vec![n_heads, n_heads],
            f32_bytes(&gen_vec(&mut s, n_heads * n_heads, 0.15)),
        ));
        blobs.push((
            format!("{p}.attn_q_a.weight"),
            vec![h, q_lora],
            f32_bytes(&gen_vec(&mut s, q_lora * h, 0.15)),
        ));
        blobs.push((
            format!("{p}.attn_q_a_norm.weight"),
            vec![q_lora],
            f32_bytes(&gen_norm(&mut s, q_lora)),
        ));

        if l < 2 {
            blobs.push((
                format!("{p}.attn_q_b.weight"),
                vec![q_lora, n_heads * hca_hd],
                f32_bytes(&gen_vec(&mut s, n_heads * hca_hd * q_lora, 0.1)),
            ));
            blobs.push((
                format!("{p}.attn_gate.weight"),
                vec![q_lora, o_groups * o_lora],
                f32_bytes(&gen_vec(&mut s, o_groups * o_lora * q_lora, 0.15)),
            ));
            blobs.push((
                format!("{p}.attn_kv.weight"),
                vec![h, hca_hd],
                f32_bytes(&gen_vec(&mut s, hca_hd * h, 0.15)),
            ));
            blobs.push((
                format!("{p}.attn_kv_a_norm.weight"),
                vec![hca_hd],
                f32_bytes(&gen_norm(&mut s, hca_hd)),
            ));
            blobs.push((
                format!("{p}.attn_output_a.weight"),
                vec![(n_heads * hca_hd) / o_groups, o_lora, o_groups],
                f32_bytes(&gen_vec(&mut s, n_heads * hca_hd * o_lora, 0.1)),
            ));
            blobs.push((
                format!("{p}.attn_output_b.weight"),
                vec![o_groups * o_lora, h],
                f32_bytes(&gen_vec(&mut s, h * o_groups * o_lora, 0.1)),
            ));
            blobs.push((
                format!("{p}.attn_compressor_kv.weight"),
                vec![h, hca_hd],
                f32_bytes(&gen_vec(&mut s, hca_hd * h, 0.15)),
            ));
            blobs.push((
                format!("{p}.attn_compressor_gate.weight"),
                vec![h, hca_hd],
                f32_bytes(&gen_vec(&mut s, hca_hd * h, 0.15)),
            ));
            blobs.push((
                format!("{p}.attn_compressor_ape.weight"),
                vec![hca_hd, ratio],
                f32_bytes(&gen_vec(&mut s, ratio * hca_hd, 0.1)),
            ));
            blobs.push((
                format!("{p}.attn_compressor_norm.weight"),
                vec![hca_hd],
                f32_bytes(&gen_norm(&mut s, hca_hd)),
            ));
        } else {
            blobs.push((
                format!("{p}.attn_q_b.weight"),
                vec![q_lora, n_heads * mla_qk_head],
                f32_bytes(&gen_vec(&mut s, n_heads * mla_qk_head * q_lora, 0.1)),
            ));
            blobs.push((
                format!("{p}.attn_gate.weight"),
                vec![q_lora, n_heads * mla_v],
                f32_bytes(&gen_vec(&mut s, n_heads * mla_v * q_lora, 0.15)),
            ));
            blobs.push((
                format!("{p}.attn_kv_a_mqa.weight"),
                vec![h, kv_lora + rot_dim],
                f32_bytes(&gen_vec(&mut s, (kv_lora + rot_dim) * h, 0.15)),
            ));
            blobs.push((
                format!("{p}.attn_kv_a_norm.weight"),
                vec![kv_lora],
                f32_bytes(&gen_norm(&mut s, kv_lora)),
            ));
            blobs.push((
                format!("{p}.attn_k_b.weight"),
                vec![mla_qk_nope, kv_lora, n_heads],
                f32_bytes(&gen_vec(&mut s, n_heads * kv_lora * mla_qk_nope, 0.1)),
            ));
            blobs.push((
                format!("{p}.attn_v_b.weight"),
                vec![kv_lora, mla_v, n_heads],
                f32_bytes(&gen_vec(&mut s, n_heads * mla_v * kv_lora, 0.1)),
            ));
            blobs.push((
                format!("{p}.attn_output.weight"),
                vec![n_heads * mla_v, h],
                f32_bytes(&gen_vec(&mut s, h * n_heads * mla_v, 0.1)),
            ));
            blobs.push((
                format!("{p}.indexer.attn_k.weight"),
                vec![h, idx_dim],
                f32_bytes(&gen_vec(&mut s, idx_dim * h, 0.15)),
            ));
            blobs.push((
                format!("{p}.indexer.k_norm.weight"),
                vec![idx_dim],
                f32_bytes(&gen_norm(&mut s, idx_dim)),
            ));
            blobs.push((
                format!("{p}.indexer.k_norm.bias"),
                vec![idx_dim],
                f32_bytes(&gen_vec(&mut s, idx_dim, 0.1)),
            ));
            blobs.push((
                format!("{p}.indexer.attn_q_b.weight"),
                vec![q_lora, idx_nh * idx_dim],
                f32_bytes(&gen_vec(&mut s, idx_nh * idx_dim * q_lora, 0.1)),
            ));
            blobs.push((
                format!("{p}.indexer.proj.weight"),
                vec![h, idx_nh],
                f32_bytes(&gen_vec(&mut s, idx_nh * h, 0.2)),
            ));
        }

        if l == 0 {
            blobs.push((
                format!("{p}.ffn_gate.weight"),
                vec![h, inter],
                f32_bytes(&gen_vec(&mut s, inter * h, 0.12)),
            ));
            blobs.push((
                format!("{p}.ffn_up.weight"),
                vec![h, inter],
                f32_bytes(&gen_vec(&mut s, inter * h, 0.12)),
            ));
            blobs.push((
                format!("{p}.ffn_down.weight"),
                vec![inter, h],
                f32_bytes(&gen_vec(&mut s, h * inter, 0.12)),
            ));
        } else {
            blobs.push((
                format!("{p}.ffn_gate_inp.weight"),
                vec![h, 2 * n_exp],
                f32_bytes(&gen_vec(&mut s, 2 * n_exp * h, 0.25)),
            ));
            blobs.push((
                format!("{p}.exp_probs_b.bias"),
                vec![n_exp],
                f32_bytes(&gen_vec(&mut s, n_exp, 0.05)),
            ));
            blobs.push((
                format!("{p}.exp_scale.weight"),
                vec![n_exp],
                f32_bytes(&gen_norm(&mut s, n_exp)),
            ));
            blobs.push((
                format!("{p}.ffn_routed_down.weight"),
                vec![h, moe_lat],
                f32_bytes(&gen_vec(&mut s, moe_lat * h, 0.12)),
            ));
            blobs.push((
                format!("{p}.ffn_routed_norm.weight"),
                vec![moe_lat],
                f32_bytes(&gen_norm(&mut s, moe_lat)),
            ));
            blobs.push((
                format!("{p}.ffn_routed_up.weight"),
                vec![moe_lat, h],
                f32_bytes(&gen_vec(&mut s, h * moe_lat, 0.12)),
            ));
            blobs.push((
                format!("{p}.ffn_gate_exps.weight"),
                vec![moe_lat, moe_inter, n_exp],
                f32_bytes(&gen_vec(&mut s, n_exp * moe_inter * moe_lat, 0.1)),
            ));
            blobs.push((
                format!("{p}.ffn_up_exps.weight"),
                vec![moe_lat, moe_inter, n_exp],
                f32_bytes(&gen_vec(&mut s, n_exp * moe_inter * moe_lat, 0.1)),
            ));
            blobs.push((
                format!("{p}.ffn_down_exps.weight"),
                vec![moe_inter, moe_lat, n_exp],
                f32_bytes(&gen_vec(&mut s, n_exp * moe_lat * moe_inter, 0.1)),
            ));
            blobs.push((
                format!("{p}.ffn_gate_shexp.weight"),
                vec![h, moe_inter],
                f32_bytes(&gen_vec(&mut s, moe_inter * h, 0.1)),
            ));
            blobs.push((
                format!("{p}.ffn_up_shexp.weight"),
                vec![h, moe_inter],
                f32_bytes(&gen_vec(&mut s, moe_inter * h, 0.1)),
            ));
            blobs.push((
                format!("{p}.ffn_down_shexp.weight"),
                vec![moe_inter, h],
                f32_bytes(&gen_vec(&mut s, h * moe_inter, 0.1)),
            ));
        }
    }

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "ernie5_5");
    gw.add_u32("ernie5_5.block_count", n_layers as u32);
    gw.add_u32("ernie5_5.embedding_length", h as u32);
    gw.add_u32("ernie5_5.feed_forward_length", inter as u32);
    gw.add_u32("ernie5_5.expert_feed_forward_length", moe_inter as u32);
    gw.add_u32(
        "ernie5_5.expert_shared_feed_forward_length",
        moe_inter as u32,
    );
    gw.add_u32("ernie5_5.expert_latent_length", moe_lat as u32);
    gw.add_u32("ernie5_5.expert_shared_count", 1);
    gw.add_u32("ernie5_5.leading_dense_block_count", 1);
    gw.add_u32("ernie5_5.attention.head_count", n_heads as u32);
    gw.add_u32("ernie5_5.attention.head_count_kv", 1);
    gw.add_u32("ernie5_5.attention.key_length", (kv_lora + rot_dim) as u32);
    gw.add_u32("ernie5_5.attention.value_length", kv_lora as u32);
    gw.add_u32("ernie5_5.attention.key_length_swa", hca_hd as u32);
    gw.add_u32("ernie5_5.attention.key_length_mla", mla_qk_head as u32);
    gw.add_u32("ernie5_5.attention.value_length_mla", mla_v as u32);
    gw.add_u32("ernie5_5.attention.q_lora_rank", q_lora as u32);
    gw.add_u32("ernie5_5.attention.kv_lora_rank", kv_lora as u32);
    gw.add_u32("ernie5_5.attention.output_group_count", o_groups as u32);
    gw.add_u32("ernie5_5.attention.output_lora_rank", o_lora as u32);
    gw.add_u32("ernie5_5.attention.sliding_window", swa as u32);
    gw.add_i32_array(
        "ernie5_5.attention.compress_ratios",
        &[ratio as i32, ratio as i32, 0],
    );
    gw.add_f32("ernie5_5.attention.compress_rope_freq_base", 160_000.0);
    gw.add_u32("ernie5_5.attention.indexer.head_count", idx_nh as u32);
    gw.add_u32("ernie5_5.attention.indexer.key_length", idx_dim as u32);
    gw.add_u32("ernie5_5.attention.indexer.top_k", idx_topk as u32);
    gw.add_u32("ernie5_5.rope.dimension_count", rot_dim as u32);
    gw.add_f32("ernie5_5.rope.freq_base", 8_000_000.0);
    gw.add_f32("ernie5_5.rope.scaling.factor", 4.0);
    gw.add_u32("ernie5_5.rope.scaling.original_context_length", 128);
    gw.add_u32("ernie5_5.hyper_connection.count", hc as u32);
    gw.add_u32("ernie5_5.hyper_connection.sinkhorn_iterations", 10);
    gw.add_f32("ernie5_5.hyper_connection.epsilon", 1e-6);
    gw.add_f32("ernie5_5.activation.situ_beta", 4.0);
    gw.add_f32("ernie5_5.activation.situ_linear_beta", 25.0);
    gw.add_u32("ernie5_5.context_length", 64);
    gw.add_u32("ernie5_5.vocab_size", vocab as u32);
    gw.add_u32("ernie5_5.expert_count", n_exp as u32);
    gw.add_u32("ernie5_5.expert_used_count", k_used as u32);
    gw.add_f32("ernie5_5.attention.layer_norm_rms_epsilon", 1e-6);
    gw.add_f32_array(
        "ernie5_5.logit_multimax",
        &[-2.0, 2.0, -5.0, 5.0, 0.2, -0.1, 0.05, -0.02],
    );
    for (name, dims, data) in &blobs {
        gw.add_tensor(name, dims.clone(), GgmlType::F32, data);
    }

    let work_dir = std::env::temp_dir().join(format!("ernie55_quant_e2e_{}", std::process::id()));
    let gguf_path = work_dir.join("model.gguf");
    let out_dir = work_dir.join("shards");
    std::fs::create_dir_all(&work_dir).unwrap();
    gw.write_to(&gguf_path).unwrap();

    run_quantize(QuantizeArgs {
        input: gguf_path.clone(),
        imatrix: None,
        tp: 2,
        recipe: "ernie55-flash-2node-hq".into(),
        output_dir: out_dir.clone(),
        threads: 0,
        analyze: false,
        budget_gb: None,
        workload: "reasoning".into(),
        ctx: None,
        batch: 1,
        d_over_n: None,
        block_ldlq: false,
        e2e_qp: false,
    })
    .unwrap();

    let dev = UmaDevice::init(BackendPreference::Auto).expect("GPU device required");
    let gguf = GgufFile::open(&gguf_path).unwrap();
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let ref_kv_cfg = ref_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::F16)
        .unwrap();
    let mut ref_kv = PagedKvCache::new(&dev, ref_kv_cfg).unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scr = ExecutionScratch::new(&dev, &ref_model.config, 16);
    ref_model
        .forward_logits_gpu(
            &[1, 3, 2, 4, 5, 7, 9, 11],
            &mut ref_kv,
            &mut ref_seq,
            0,
            &mut ref_scr,
        )
        .unwrap();
    assert_eq!(ref_seq.seq_len, 8);
    let ref_pos = ref_seq.seq_len;
    ref_model
        .forward_logits_gpu(&[6], &mut ref_kv, &mut ref_seq, ref_pos, &mut ref_scr)
        .unwrap();
    assert_eq!(ref_seq.seq_len, 9);
    let ref_logits = ref_model.read_logits(&ref_scr).unwrap()[..vocab].to_vec();

    let r0_path = out_dir.join("rank0-of-2.dubu");
    let r1_path = out_dir.join("rank1-of-2.dubu");
    let comms = create_inproc_world(2, WireDType::F32);
    let paths = [&r0_path, &r1_path];
    let results: Vec<(Vec<f32>, u32)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..2)
            .map(|r| {
                let comm: Arc<dyn CommBackend> = comms[r].clone();
                let shard_path = paths[r];
                let dev_r = dev.clone();
                s.spawn(move || {
                    let sh = dubu_core::DubuShardFile::open(shard_path).unwrap();
                    let model = TransformerModel::from_uma_shard_dist(
                        dev_r.clone(),
                        &sh,
                        &LoadOptions::default(),
                        Some((comm, ParallelMode::TensorParallel, None)),
                    )
                    .unwrap();
                    let kv_cfg = model
                        .config
                        .kv_cache_config_dist(&dev_r.profile, 32, KvDType::F16, model.dist.as_ref())
                        .unwrap();
                    let mut kv = PagedKvCache::new(&dev_r, kv_cfg).unwrap();
                    let mut seq = kv.new_sequence(&dev_r);
                    let mut scr = ExecutionScratch::new(&dev_r, &model.config, 16);
                    model
                        .forward_logits_gpu(
                            &[1, 3, 2, 4, 5, 7, 9, 11],
                            &mut kv,
                            &mut seq,
                            0,
                            &mut scr,
                        )
                        .unwrap();
                    assert_eq!(seq.seq_len, 8);
                    let decode_pos = seq.seq_len;
                    model
                        .forward_logits_gpu(&[6], &mut kv, &mut seq, decode_pos, &mut scr)
                        .unwrap();
                    assert_eq!(seq.seq_len, 9);
                    let logits = model.read_logits(&scr).unwrap()[..vocab].to_vec();
                    let top = model.argmax_next_token(&scr).unwrap();
                    (logits, top)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });

    let _ = std::fs::remove_dir_all(&work_dir);

    let max_diff = results[0]
        .0
        .iter()
        .zip(results[1].0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "ERNIE55 TP=2 rank0 vs rank1 diff={max_diff}"
    );
    assert_eq!(results[0].1, results[1].1);

    let dot: f32 = ref_logits
        .iter()
        .zip(results[0].0.iter())
        .map(|(&a, &b)| a * b)
        .sum();
    let n1: f32 = ref_logits.iter().map(|&a| a * a).sum::<f32>().sqrt();
    let n2: f32 = results[0].0.iter().map(|&b| b * b).sum::<f32>().sqrt();
    let cos = if n1 > 0.0 && n2 > 0.0 {
        dot / (n1 * n2)
    } else {
        1.0
    };
    assert!(
        cos > 0.95,
        "run_quantize ernie55-flash-2node-hq TP=2 vs F32 GGUF cosine {cos} too low"
    );
}

#[test]
fn ernie55_2d_attn_output_a_slices_into_o_groups() {
    use dubu_core::DubuShardFile;
    use dubu_gguf::{GgmlType, GgufWriter};

    // Regression: real Ernie55 GGUFs store blk.{l}.attn_output_a.weight as 2D
    // [hpg * hca_head_dim, o_groups * o_lora_rank]; quantize must split it into
    // blk.{l}.attn_output_a.{g}.weight per TP rank instead of emitting unsplit 2D.
    let o_groups = 4usize;
    let o_lora = 4usize;
    let cols = 32usize;
    let total = o_groups * o_lora * cols;
    let data: Vec<u8> = (0..total)
        .flat_map(|i| ((i % 19) as f32 * 0.05).to_le_bytes())
        .collect();

    let work_dir = std::env::temp_dir().join(format!("ernie55_2d_oa_{}", std::process::id()));
    let gguf_path = work_dir.join("model.gguf");
    let out_dir = work_dir.join("shards");
    std::fs::create_dir_all(&work_dir).unwrap();

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "ernie5_5");
    gw.add_str("general.name", "ernie55-2d-oa-test");
    gw.add_u32("ernie5_5.block_count", 1);
    gw.add_u32("ernie5_5.embedding_length", cols as u32);
    gw.add_u32("ernie5_5.feed_forward_length", cols as u32);
    gw.add_u32("ernie5_5.expert_feed_forward_length", cols as u32);
    gw.add_u32("ernie5_5.attention.head_count", 4);
    gw.add_u32("ernie5_5.attention.head_count_kv", 1);
    gw.add_u32("ernie5_5.attention.key_length", 16);
    gw.add_u32("ernie5_5.attention.value_length", 16);
    gw.add_u32("ernie5_5.attention.key_length_swa", cols as u32);
    gw.add_u32("ernie5_5.attention.key_length_mla", 16);
    gw.add_u32("ernie5_5.attention.value_length_mla", 16);
    gw.add_u32("ernie5_5.attention.q_lora_rank", 16);
    gw.add_u32("ernie5_5.attention.kv_lora_rank", 16);
    gw.add_u32("ernie5_5.attention.output_group_count", o_groups as u32);
    gw.add_u32("ernie5_5.attention.output_lora_rank", o_lora as u32);
    gw.add_u32("ernie5_5.attention.sliding_window", 64);
    gw.add_i32_array("ernie5_5.attention.compress_ratios", &[128]);
    gw.add_u32("ernie5_5.rope.dimension_count", 8);
    gw.add_u32("ernie5_5.hyper_connection.count", 1);
    gw.add_u32("ernie5_5.context_length", 64);
    gw.add_u32("ernie5_5.vocab_size", 32);
    gw.add_u32("ernie5_5.expert_count", 2);
    gw.add_u32("ernie5_5.expert_used_count", 1);
    let emb_data: Vec<u8> = vec![0.01f32; cols * 32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    gw.add_tensor(
        "token_embd.weight",
        vec![cols, 32],
        GgmlType::F32,
        &emb_data,
    );
    gw.add_tensor(
        "blk.0.attn_output_a.weight",
        vec![cols, o_groups * o_lora],
        GgmlType::F32,
        &data,
    );
    gw.write_to(&gguf_path).unwrap();

    run_quantize(QuantizeArgs {
        input: gguf_path,
        imatrix: None,
        tp: 2,
        recipe: "ernie55-flash-2node-hq".into(),
        output_dir: out_dir.clone(),
        threads: 0,
        analyze: false,
        budget_gb: None,
        workload: "reasoning".into(),
        ctx: None,
        batch: 1,
        d_over_n: None,
        block_ldlq: false,
        e2e_qp: false,
    })
    .unwrap();

    for rank in 0..2 {
        let shard = DubuShardFile::open(out_dir.join(format!("rank{rank}-of-2.dubu"))).unwrap();
        assert!(!shard.has_tensor("blk.0.attn_output_a.weight"));
        assert!(shard.has_tensor("blk.0.attn_output_a.0.weight"));
        assert!(shard.has_tensor("blk.0.attn_output_a.1.weight"));
        assert!(!shard.has_tensor("blk.0.attn_output_a.2.weight"));
    }
    let _ = std::fs::remove_dir_all(&work_dir);
}

#[test]
fn deepseek41_hf_quantize_tp2_shard_and_forward_parity() {
    use dubu_core::{DubuShardFile, SsdOffloadConfig, SsdOffloadMode};
    use dubu_dist::{CommBackend, ParallelMode, WireDType, inproc::create_inproc_world};
    use dubu_kernels::{BackendPreference, UmaDevice};
    use dubu_kv::{KvDType, PagedKvCache};
    use dubu_models::{ExecutionScratch, LoadOptions, TransformerModel};
    use std::sync::Arc;

    let h = 64usize;
    let vocab = 64usize;
    let n_layers = 2usize;
    let n_heads = 4usize;
    let hd = 64usize;
    let q_lora = 64usize;
    let kv_lora = 64usize;
    let rot_dim = 32usize;
    let o_groups = 2usize;
    let o_group_rank = 32usize;
    let idx_nh = 2usize;
    let idx_dim = 64usize;
    let n_exp = 4usize;
    let k_used = 2usize;
    let moe_inter = 128usize; // / 2 = 64 -> multiple of 64 for Row-Quad kernels
    let hc = 2usize;
    let eg_rows = 16usize;
    let eg_n_heads = 2usize;
    let eg_cols = 64usize; // n_heads * per_head -> engram.wkv is [(hc+1)*h, eg_n_heads * eg_cols] = [192, 128]

    let mut seed = 42u64;
    let mut next_f = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.25
    };

    let make_fp8_e8m0 = |r: usize, c: usize, rng: &mut dyn FnMut() -> f32| -> (Vec<u8>, Vec<u8>) {
        let sr = r.div_ceil(32);
        let sc = c.div_ceil(32);
        let mut w = vec![0u8; r * c];
        for v in &mut w {
            // small valid F8_E4M3 normal codes: exp=7..8, sign bit
            let f = rng();
            let sign = if f < 0.0 { 0x80u8 } else { 0u8 };
            let mag = ((f.abs() * 16.0) as u8).clamp(1, 7);
            *v = sign | (7 << 3) | mag;
        }
        let s = vec![127u8; sr * sc]; // 2^0 = 1.0
        (w, s)
    };
    let make_mxfp4_e8m0 =
        |r: usize, c: usize, rng: &mut dyn FnMut() -> f32| -> (Vec<u8>, Vec<u8>) {
            let half_c = c / 2;
            let sc = c / 32;
            let mut w = vec![0u8; r * half_c];
            for v in &mut w {
                let lo = ((rng().abs() * 20.0) as u8) & 0x0F;
                let hi = ((rng().abs() * 20.0) as u8) & 0x0F;
                *v = (hi << 4) | lo;
            }
            let s = vec![126u8; r * sc]; // 2^-1 = 0.5
            (w, s)
        };
    let make_bf16 = |n: usize, val_fn: &mut dyn FnMut(usize) -> f32| -> Vec<u8> {
        (0..n)
            .flat_map(|i| half::bf16::from_f32(val_fn(i)).to_le_bytes())
            .collect()
    };
    let make_f32 = |n: usize, val_fn: &mut dyn FnMut(usize) -> f32| -> Vec<u8> {
        (0..n).flat_map(|i| val_fn(i).to_le_bytes()).collect()
    };

    let mut shard0_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut shard1_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();

    let mut push_s0 = |name: String, dtype: &'static str, shape: Vec<usize>, data: Vec<u8>| {
        shard0_tensors.push((name, dtype, shape, data));
    };
    let mut push_s1 = |name: String, dtype: &'static str, shape: Vec<usize>, data: Vec<u8>| {
        shard1_tensors.push((name, dtype, shape, data));
    };

    push_s0(
        "embed.weight".into(),
        "BF16",
        vec![vocab, h],
        make_bf16(vocab * h, &mut |_| next_f()),
    );
    push_s0(
        "head.weight".into(),
        "BF16",
        vec![vocab, h],
        make_bf16(vocab * h, &mut |_| next_f()),
    );
    push_s0(
        "norm.weight".into(),
        "BF16",
        vec![h],
        make_bf16(h, &mut |_| 1.0 + next_f() * 0.1),
    );

    for l in 0..n_layers {
        let lp = format!("layers.{l}");
        push_s0(
            format!("{lp}.attn_norm.weight"),
            "BF16",
            vec![h],
            make_bf16(h, &mut |_| 1.0 + next_f() * 0.1),
        );
        push_s0(
            format!("{lp}.ffn_norm.weight"),
            "BF16",
            vec![h],
            make_bf16(h, &mut |_| 1.0 + next_f() * 0.1),
        );
        push_s0(
            format!("{lp}.attn.attn_sink"),
            "F32",
            vec![n_heads],
            make_f32(n_heads, &mut |_| next_f()),
        );
        push_s0(
            format!("{lp}.attn.q_norm.weight"),
            "BF16",
            vec![q_lora],
            make_bf16(q_lora, &mut |_| 1.0 + next_f() * 0.1),
        );
        push_s0(
            format!("{lp}.attn.kv_norm.weight"),
            "BF16",
            vec![hd],
            make_bf16(hd, &mut |_| 1.0 + next_f() * 0.1),
        );

        for (sub, r, c) in [
            ("attn.wq_a", q_lora, h),
            ("attn.wq_b", n_heads * hd, q_lora),
            ("attn.wkv", hd, h),
            (
                "attn.wo_a",
                o_groups * o_group_rank,
                (n_heads / o_groups) * hd,
            ),
            ("attn.wo_b", h, o_groups * o_group_rank),
        ] {
            let (w, s) = make_fp8_e8m0(r, c, &mut next_f);
            push_s0(format!("{lp}.{sub}.weight"), "F8_E4M3", vec![r, c], w);
            push_s0(
                format!("{lp}.{sub}.scale"),
                "F8_E8M0",
                vec![r.div_ceil(32), c.div_ceil(32)],
                s,
            );
        }

        if l == 1 {
            for (sub, r, c) in [
                ("attn.compressor.wkv", hd, h),
                ("attn.compressor.wgate", hd, h),
                ("attn.indexer.wk", idx_dim, hd),
            ] {
                push_s0(
                    format!("{lp}.{sub}.weight"),
                    "BF16",
                    vec![r, c],
                    make_bf16(r * c, &mut |_| next_f()),
                );
            }
            push_s0(
                format!("{lp}.attn.compressor.norm.weight"),
                "BF16",
                vec![hd],
                make_bf16(hd, &mut |_| 1.0),
            );
            push_s0(
                format!("{lp}.attn.indexer.k_norm.weight"),
                "BF16",
                vec![idx_dim],
                make_bf16(idx_dim, &mut |_| 1.0),
            );
            let (iqw, iqs) = make_fp8_e8m0(idx_nh * idx_dim, q_lora, &mut next_f);
            push_s0(
                format!("{lp}.attn.indexer.wq_b.weight"),
                "F8_E4M3",
                vec![idx_nh * idx_dim, q_lora],
                iqw,
            );
            push_s0(
                format!("{lp}.attn.indexer.wq_b.scale"),
                "F8_E8M0",
                vec![(idx_nh * idx_dim).div_ceil(32), q_lora.div_ceil(32)],
                iqs,
            );
            push_s0(
                format!("{lp}.attn.indexer.weights_proj.weight"),
                "BF16",
                vec![idx_nh, h],
                make_bf16(idx_nh * h, &mut |_| next_f()),
            );

            let egw_s = vec![127u8; eg_rows * (eg_cols / 32)];
            let (egw, _) = make_fp8_e8m0(eg_rows, eg_cols, &mut next_f);
            push_s1(
                format!("{lp}.engram.embed.weight"),
                "F8_E4M3",
                vec![eg_rows, eg_cols],
                egw,
            );
            push_s1(
                format!("{lp}.engram.embed.scale"),
                "F8_E8M0",
                vec![eg_rows, eg_cols / 32],
                egw_s,
            );
            let (wkv_w, wkv_s) = make_fp8_e8m0((hc + 1) * h, eg_n_heads * eg_cols, &mut next_f);
            push_s1(
                format!("{lp}.engram.wkv.weight"),
                "F8_E4M3",
                vec![(hc + 1) * h, eg_n_heads * eg_cols],
                wkv_w,
            );
            push_s1(
                format!("{lp}.engram.wkv.scale"),
                "F8_E8M0",
                vec![
                    ((hc + 1) * h).div_ceil(32),
                    (eg_n_heads * eg_cols).div_ceil(32),
                ],
                wkv_s,
            );
            push_s1(
                format!("{lp}.engram.q_weight"),
                "BF16",
                vec![hc, h],
                make_bf16(hc * h, &mut |_| 0.5 + next_f()),
            );
            push_s1(
                format!("{lp}.engram.k_weight"),
                "BF16",
                vec![hc, h],
                make_bf16(hc * h, &mut |_| 0.5 + next_f()),
            );
        }

        let hc_rows = (2 + hc) * hc;
        for pfx in ["hc_attn", "hc_ffn"] {
            push_s0(
                format!("{lp}.{pfx}_fn"),
                "F32",
                vec![hc_rows, hc * h],
                make_f32(hc_rows * hc * h, &mut |_| next_f()),
            );
            push_s0(
                format!("{lp}.{pfx}_base"),
                "F32",
                vec![hc_rows],
                make_f32(hc_rows, &mut |_| next_f()),
            );
            push_s0(
                format!("{lp}.{pfx}_scale"),
                "F32",
                vec![3],
                make_f32(3, &mut |_| 0.1),
            );
        }

        push_s0(
            format!("{lp}.ffn.gate.weight"),
            "BF16",
            vec![n_exp, h],
            make_bf16(n_exp * h, &mut |_| next_f()),
        );
        push_s0(
            format!("{lp}.ffn.gate.bias"),
            "F32",
            vec![n_exp],
            make_f32(n_exp, &mut |_| next_f() * 0.1),
        );
        for (sub, r, c) in [
            ("ffn.shared_experts.w1", moe_inter, h),
            ("ffn.shared_experts.w3", moe_inter, h),
            ("ffn.shared_experts.w2", h, moe_inter),
        ] {
            let (w, s) = make_fp8_e8m0(r, c, &mut next_f);
            push_s0(format!("{lp}.{sub}.weight"), "F8_E4M3", vec![r, c], w);
            push_s0(
                format!("{lp}.{sub}.scale"),
                "F8_E8M0",
                vec![r.div_ceil(32), c.div_ceil(32)],
                s,
            );
        }
        for e in 0..n_exp {
            for (wname, r, c) in [
                ("w1", moe_inter, h),
                ("w3", moe_inter, h),
                ("w2", h, moe_inter),
            ] {
                let (w, s) = make_mxfp4_e8m0(r, c, &mut next_f);
                push_s0(
                    format!("{lp}.ffn.experts.{e}.{wname}.weight"),
                    "I8",
                    vec![r, c / 2],
                    w,
                );
                push_s0(
                    format!("{lp}.ffn.experts.{e}.{wname}.scale"),
                    "F8_E8M0",
                    vec![r, c / 32],
                    s,
                );
            }
        }
    }

    let mut weight_map = serde_json::Map::new();
    weight_map.insert(
        "vision.blocks.0.attn.wo.weight".into(),
        Value::String("model-00001-of-00002.safetensors".into()),
    );
    weight_map.insert(
        "mtp.0.norm.weight".into(),
        Value::String("model-00001-of-00002.safetensors".into()),
    );
    for (name, _, _, _) in &shard0_tensors {
        weight_map.insert(
            name.clone(),
            Value::String("model-00001-of-00002.safetensors".into()),
        );
    }
    for (name, _, _, _) in &shard1_tensors {
        weight_map.insert(
            name.clone(),
            Value::String("model-00002-of-00002.safetensors".into()),
        );
    }

    let write_safetensors =
        |path: &Path, items: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>| {
            let mut off = 0usize;
            let mut hdr = serde_json::Map::new();
            for (name, dtype, shape, data) in &items {
                let end = off + data.len();
                hdr.insert(
                    name.clone(),
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [off, end],
                    }),
                );
                off = end;
            }
            let hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
            let mut f = File::create(path).unwrap();
            f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
                .unwrap();
            f.write_all(&hdr_bytes).unwrap();
            for (_, _, _, data) in &items {
                f.write_all(data).unwrap();
            }
        };

    let work_dir = std::env::temp_dir().join(format!("dsv41_quant_e2e_{}", std::process::id()));
    let hf_dir = work_dir.join("hf");
    let tp1_dir = work_dir.join("tp1");
    let tp2_dir = work_dir.join("tp2");
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&hf_dir).unwrap();

    write_safetensors(
        &hf_dir.join("model-00001-of-00002.safetensors"),
        shard0_tensors,
    );
    write_safetensors(
        &hf_dir.join("model-00002-of-00002.safetensors"),
        shard1_tensors,
    );
    std::fs::write(
        hf_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();
    std::fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "hidden_size": h,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": 1,
            "head_dim": hd,
            "q_lora_rank": q_lora,
            "kv_lora_rank": kv_lora,
            "o_groups": o_groups,
            "o_lora_rank": o_group_rank,
            "qk_rope_head_dim": rot_dim,
            "vocab_size": vocab,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "compress_rope_theta": 160000.0,
            "n_routed_experts": n_exp,
            "num_experts_per_tok": k_used,
            "moe_intermediate_size": moe_inter,
            "n_shared_experts": 1,
            "routed_scaling_factor": 1.5,
            "norm_topk_prob": true,
            "scoring_func": "sqrtsoftplus",
            "swiglu_limit": 10.0,
            "hc_mult": hc,
            "compress_ratios": [0, 4],
            "kv_source_layer_ids": [1],
            "index_source_layer_ids": [1],
            "index_n_heads": idx_nh,
            "index_head_dim": idx_dim,
            "index_topk": 4,
            "candidate_block_size": 2,
            "candidate_topk_blocks": 2,
            "sliding_window": 32,
            "engram_layer_ids": [1],
            "engram_max_ngram_size": 3,
            "engram_n_heads": 1,
            "engram_num_embeddings": [eg_rows],
            "engram_vocab_size": 8
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        hf_dir.join("engram_meta.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "multipliers": [[13, 29, 47]],
            "vocab_sizes": [[8, 8]],
            "offsets": [[0, 8]],
            "token_map": (0..vocab as i32).collect::<Vec<_>>()
        }))
        .unwrap(),
    )
    .unwrap();

    for (tp, out) in [(1usize, &tp1_dir), (2usize, &tp2_dir)] {
        run_quantize(QuantizeArgs {
            input: hf_dir.clone(),
            imatrix: None,
            tp,
            recipe: "deepseek41-2node-hq".into(),
            output_dir: out.clone(),
            threads: 0,
            analyze: false,
            budget_gb: None,
            workload: "reasoning".into(),
            ctx: None,
            batch: 1,
            d_over_n: None,
            block_ldlq: false,
            e2e_qp: false,
        })
        .unwrap();
    }

    let r0_tp1 = DubuShardFile::open(tp1_dir.join("model.dubu")).unwrap();
    assert!(!r0_tp1.has_tensor("vision.blocks.0.attn.wo.weight"));
    assert!(!r0_tp1.has_tensor("mtp.0.norm.weight"));
    assert!(tp1_dir.join("engram.dubu").is_file());
    assert!(tp2_dir.join("engram.dubu").is_file());

    let dev = UmaDevice::init(BackendPreference::Auto).expect("GPU device required");
    let load_opts_ssd = LoadOptions {
        ssd_offload: SsdOffloadConfig {
            mode: SsdOffloadMode::ForceSsd,
            ..Default::default()
        },
        ..Default::default()
    };
    let load_opts_mmap = LoadOptions {
        ssd_offload: SsdOffloadConfig {
            mode: SsdOffloadMode::HostMmap,
            ..Default::default()
        },
        ..Default::default()
    };

    let tp1_model =
        TransformerModel::from_uma_shard_dist(dev.clone(), &r0_tp1, &load_opts_ssd, None).unwrap();
    let tp1_kv_cfg = tp1_model
        .config
        .kv_cache_config_dist(&dev.profile, 32, KvDType::F16, None)
        .unwrap();
    let mut kv1 = PagedKvCache::new(&dev, tp1_kv_cfg).unwrap();
    let mut seq1 = kv1.new_sequence(&dev);
    let mut scr1 = ExecutionScratch::new(&dev, &tp1_model.config, 16);
    tp1_model
        .forward_logits_gpu(
            &[1, 3, 2, 4, 5, 7, 9, 11],
            &mut kv1,
            &mut seq1,
            0,
            &mut scr1,
        )
        .unwrap();
    tp1_model
        .forward_logits_gpu(&[6], &mut kv1, &mut seq1, 8, &mut scr1)
        .unwrap();
    let logits1 = tp1_model.read_logits(&scr1).unwrap()[..vocab].to_vec();
    assert!(
        logits1.iter().all(|v| v.is_finite()),
        "TP1 logits contain NaN/Inf"
    );

    let p0 = tp2_dir.join("rank0-of-2.dubu");
    let p1 = tp2_dir.join("rank1-of-2.dubu");
    let comms = create_inproc_world(2, WireDType::F32);
    let paths = [&p0, &p1];
    let results: Vec<Vec<f32>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..2)
            .map(|r| {
                let comm: Arc<dyn CommBackend> = comms[r].clone();
                let shard_path = paths[r];
                let dev_r = dev.clone();
                let opts_r = load_opts_mmap.clone();
                s.spawn(move || {
                    let sh = DubuShardFile::open(shard_path).unwrap();
                    let model = TransformerModel::from_uma_shard_dist(
                        dev_r.clone(),
                        &sh,
                        &opts_r,
                        Some((comm, ParallelMode::TensorParallel, None)),
                    )
                    .unwrap();
                    let kv_cfg = model
                        .config
                        .kv_cache_config_dist(&dev_r.profile, 32, KvDType::F16, model.dist.as_ref())
                        .unwrap();
                    let mut kv = PagedKvCache::new(&dev_r, kv_cfg).unwrap();
                    let mut seq = kv.new_sequence(&dev_r);
                    let mut scr = ExecutionScratch::new(&dev_r, &model.config, 16);
                    model
                        .forward_logits_gpu(
                            &[1, 3, 2, 4, 5, 7, 9, 11],
                            &mut kv,
                            &mut seq,
                            0,
                            &mut scr,
                        )
                        .unwrap();
                    assert_eq!(seq.seq_len, 8);
                    let decode_pos = seq.seq_len;
                    model
                        .forward_logits_gpu(&[6], &mut kv, &mut seq, decode_pos, &mut scr)
                        .unwrap();
                    assert_eq!(seq.seq_len, 9);
                    model.read_logits(&scr).unwrap()[..vocab].to_vec()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let logits2 = &results[0];
    assert!(
        logits2.iter().all(|v| v.is_finite()),
        "TP2 logits contain NaN/Inf"
    );
    let max_diff = logits1
        .iter()
        .zip(logits2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let dot: f64 = logits1
        .iter()
        .zip(logits2.iter())
        .map(|(&a, &b)| a as f64 * b as f64)
        .sum();
    let n1: f64 = logits1
        .iter()
        .map(|&a| (a as f64) * (a as f64))
        .sum::<f64>()
        .sqrt();
    let n2: f64 = logits2
        .iter()
        .map(|&b| (b as f64) * (b as f64))
        .sum::<f64>()
        .sqrt();
    let cos = dot / (n1 * n2).max(1e-12);
    let _ = std::fs::remove_dir_all(&work_dir);
    assert!(
        max_diff < 1e-2 && cos > 0.999,
        "DeepSeekV41 HF TP1 vs TP2 parity failed: max_diff={max_diff}, cos={cos}"
    );
}

#[test]
fn write_streaming_host_2d_shards_axis1_for_bf16_and_q8_0() {
    use dubu_core::DubuShardFile;
    use dubu_gguf::GgufWriter;
    use half::bf16;

    let rows = 4usize;
    let cols = 64usize; // divisible by 32 and TP=2
    let vals: Vec<f32> = (0..(rows * cols))
        .map(|i| ((i % 29) as f32 - 14.0) * 0.125)
        .collect();
    let bf_bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let f32_bytes: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();

    let work_dir = std::env::temp_dir().join(format!(
        "stream_axis1_test_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&work_dir).unwrap();
    let gguf_path = work_dir.join("in.gguf");
    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "llama");
    gw.add_tensor(
        "blk.0.attn_output.weight",
        vec![cols, rows],
        GgmlType::BF16,
        &bf_bytes,
    );
    gw.add_tensor(
        "blk.0.ffn_down.weight",
        vec![cols, rows],
        GgmlType::F32,
        &f32_bytes,
    );
    gw.write_to(&gguf_path).unwrap();

    let gguf = GgufFile::open(&gguf_path).unwrap();
    let shard_paths = [work_dir.join("r0.dubu"), work_dir.join("r1.dubu")];
    let mut writers: Vec<DubuShardWriter> = shard_paths
        .iter()
        .enumerate()
        .map(|(r, p)| {
            DubuShardWriter::create(p, "llama", r, 2, "tp", "budget", serde_json::json!({}))
                .unwrap()
        })
        .collect();

    write_streaming_host_2d(
        &mut writers,
        &gguf,
        "blk.0.attn_output.weight",
        rows,
        cols,
        DType::BF16,
        Some(1),
    )
    .unwrap();
    write_streaming_host_2d(
        &mut writers,
        &gguf,
        "blk.0.ffn_down.weight",
        rows,
        cols,
        DType::Q8_0,
        Some(1),
    )
    .unwrap();
    for w in writers {
        w.finish().unwrap();
    }

    let sc = cols / 2;
    let (qs_u32, sc_u32) = dubu_core::repack::q8_0_row_strides(sc, false);
    for (rank, p) in shard_paths.iter().enumerate() {
        let sf = DubuShardFile::open(p).unwrap();

        let bf_entry = sf.tensor("blk.0.attn_output.weight").unwrap();
        assert_eq!(bf_entry.dtype, DType::BF16);
        assert_eq!(bf_entry.shape, vec![rows, sc]);
        assert_eq!(bf_entry.shard_axis, Some(1));
        let bf_data = sf.plane_bytes(bf_entry, "data").unwrap();
        assert_eq!(bf_data.len(), rows * sc * 2);
        for r in 0..rows {
            for c in 0..sc {
                let got =
                    bf16::from_le_bytes([bf_data[(r * sc + c) * 2], bf_data[(r * sc + c) * 2 + 1]])
                        .to_f32();
                let exp = bf16::from_f32(vals[r * cols + rank * sc + c]).to_f32();
                assert_eq!(got, exp, "BF16 axis=1 mismatch at rank={rank} ({r},{c})");
            }
        }

        let q8_entry = sf.tensor("blk.0.ffn_down.weight").unwrap();
        assert_eq!(q8_entry.dtype, DType::Q8_0);
        assert_eq!(q8_entry.shape, vec![rows, sc]);
        assert_eq!(q8_entry.shard_axis, Some(1));
        let qs_b = sf.plane_bytes(q8_entry, "qs").unwrap();
        let sc_b = sf.plane_bytes(q8_entry, "scales").unwrap();
        for r in 0..rows {
            for c in 0..sc {
                let blk = c / 32;
                let off_in_blk = c % 32;
                let s_off = r * sc_u32 * 4 + blk * 2;
                let d = half::f16::from_le_bytes([sc_b[s_off], sc_b[s_off + 1]]).to_f32();
                let q = qs_b[r * qs_u32 * 4 + blk * 32 + off_in_blk] as i8;
                let got = d * q as f32;
                let exp = vals[r * cols + rank * sc + c];
                assert!(
                    (got - exp).abs() < 0.05,
                    "Q8_0 axis=1 mismatch at rank={rank} ({r},{c}): {got} vs {exp}"
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&work_dir);
}

#[test]
fn gemma4_budget_block_ldlq_shard_parity() {
    use dubu_core::DubuShardFile;
    use dubu_gguf::{GgmlType, GgufWriter};
    use dubu_kernels::{BackendPreference, UmaDevice};
    use dubu_kv::{KvDType, PagedKvCache};
    use dubu_models::{ExecutionScratch, LoadOptions, TransformerModel};

    let mut s = 0x9988_7766_5544_3322u64;
    let gen_vec = |seed: &mut u64, len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((*seed >> 33) as f32) / (u32::MAX as f32) - 0.5;
                u * 2.0 * scale
            })
            .collect()
    };
    let gen_norm = |seed: &mut u64, len: usize| -> Vec<f32> {
        gen_vec(seed, len, 0.1)
            .into_iter()
            .map(|v| 0.9 + v)
            .collect()
    };

    let vocab = 32usize;
    let h = 64usize;
    let dense_inter = 64usize;
    let n_layers = 4usize;
    let nh = 4usize;
    let nkv_swa = 2usize;
    let nkv_glob = 2usize;
    let hd_swa = 16usize;
    let hd_glob = 32usize;
    let rot_glob = 16usize;

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "gemma4");
    gw.add_u32("gemma4.block_count", n_layers as u32);
    gw.add_u32("gemma4.embedding_length", h as u32);
    gw.add_u32("gemma4.feed_forward_length", dense_inter as u32);
    gw.add_u32("gemma4.attention.head_count", nh as u32);
    gw.add_u32("gemma4.attention.head_count_kv", nkv_swa as u32);
    gw.add_u32("gemma4.attention.head_count_kv_global", nkv_glob as u32);
    gw.add_u32("gemma4.attention.key_length", hd_glob as u32);
    gw.add_u32("gemma4.attention.key_length_swa", hd_swa as u32);
    gw.add_u32("gemma4.rope.dimension_count", rot_glob as u32);
    gw.add_f32("gemma4.rope.freq_base", 1_000_000.0);
    gw.add_f32("gemma4.rope.freq_base_swa", 10_000.0);
    gw.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6);
    gw.add_f32("gemma4.attention.scale", 1.0);
    gw.add_f32("gemma4.final_logit_softcapping", 30.0);
    gw.add_bool_array(
        "gemma4.attention.sliding_window_pattern",
        &[true, false, true, false],
    );
    gw.add_u32("gemma4.attention.sliding_window", 4);
    gw.add_u32("gemma4.attention.shared_kv_layers", 0);

    let mut blobs: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            "token_embd.weight".into(),
            vec![h, vocab],
            gen_vec(&mut s, vocab * h, 0.2),
        ),
        ("output_norm.weight".into(), vec![h], gen_norm(&mut s, h)),
        (
            "rope_freqs.weight".into(),
            vec![rot_glob / 2],
            vec![1.0f32; rot_glob / 2],
        ),
    ];
    for l in 0..n_layers {
        let is_swa = l % 2 == 0;
        let hd = if is_swa { hd_swa } else { hd_glob };
        let nkv = if is_swa { nkv_swa } else { nkv_glob };
        blobs.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![h],
            gen_norm(&mut s, h),
        ));
        blobs.push((
            format!("blk.{l}.attn_q.weight"),
            vec![h, nh * hd],
            gen_vec(&mut s, nh * hd * h, 0.15),
        ));
        blobs.push((
            format!("blk.{l}.attn_k.weight"),
            vec![h, nkv * hd],
            gen_vec(&mut s, nkv * hd * h, 0.15),
        ));
        if is_swa {
            blobs.push((
                format!("blk.{l}.attn_v.weight"),
                vec![h, nkv * hd],
                gen_vec(&mut s, nkv * hd * h, 0.15),
            ));
        }
        blobs.push((
            format!("blk.{l}.attn_q_norm.weight"),
            vec![hd],
            gen_norm(&mut s, hd),
        ));
        blobs.push((
            format!("blk.{l}.attn_k_norm.weight"),
            vec![hd],
            gen_norm(&mut s, hd),
        ));
        blobs.push((
            format!("blk.{l}.attn_output.weight"),
            vec![nh * hd, h],
            gen_vec(&mut s, h * nh * hd, 0.15),
        ));
        blobs.push((
            format!("blk.{l}.attn_post_norm.weight"),
            vec![h],
            gen_norm(&mut s, h),
        ));
        blobs.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![h],
            gen_norm(&mut s, h),
        ));
        blobs.push((
            format!("blk.{l}.ffn_gate.weight"),
            vec![h, dense_inter],
            gen_vec(&mut s, dense_inter * h, 0.15),
        ));
        blobs.push((
            format!("blk.{l}.ffn_up.weight"),
            vec![h, dense_inter],
            gen_vec(&mut s, dense_inter * h, 0.15),
        ));
        blobs.push((
            format!("blk.{l}.ffn_down.weight"),
            vec![dense_inter, h],
            gen_vec(&mut s, h * dense_inter, 0.15),
        ));
        blobs.push((
            format!("blk.{l}.ffn_post_norm.weight"),
            vec![h],
            gen_norm(&mut s, h),
        ));
    }
    for (name, dims, data) in &blobs {
        gw.add_tensor(
            name,
            dims.clone(),
            GgmlType::F32,
            bytemuck::cast_slice(data),
        );
    }

    let work_dir = std::env::temp_dir().join(format!("gemma4_uma_parity_{}", std::process::id()));
    let gguf_path = work_dir.join("gemma4.gguf");
    let out_dir = work_dir.join("shards");
    std::fs::create_dir_all(&work_dir).unwrap();
    gw.write_to(&gguf_path).unwrap();

    run_quantize(QuantizeArgs {
        input: gguf_path.clone(),
        imatrix: None,
        tp: 1,
        recipe: "budget".into(),
        output_dir: out_dir.clone(),
        threads: 0,
        analyze: false,
        budget_gb: Some(20.0),
        workload: "general".into(),
        ctx: Some(64),
        batch: 1,
        d_over_n: None,
        block_ldlq: true,
        e2e_qp: true,
    })
    .unwrap();

    let dev = UmaDevice::init(BackendPreference::Auto).expect("GPU device required");
    let gguf = GgufFile::open(&gguf_path).unwrap();
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let ref_kv_cfg = ref_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::F16)
        .unwrap();
    let mut ref_kv = PagedKvCache::new(&dev, ref_kv_cfg).unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scr = ExecutionScratch::new(&dev, &ref_model.config, 8);
    ref_model
        .forward_logits_gpu(&[1, 3, 5, 7], &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    let ref_logits = ref_model.read_logits(&ref_scr).unwrap()[..vocab].to_vec();

    let sh = DubuShardFile::open(out_dir.join("model.dubu")).unwrap();
    let sh_model =
        TransformerModel::from_uma_shard_dist(dev.clone(), &sh, &LoadOptions::default(), None)
            .unwrap();
    let sh_kv_cfg = sh_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::F16)
        .unwrap();
    let mut sh_kv = PagedKvCache::new(&dev, sh_kv_cfg).unwrap();
    let mut sh_seq = sh_kv.new_sequence(&dev);
    let mut sh_scr = ExecutionScratch::new(&dev, &sh_model.config, 8);
    sh_model
        .forward_logits_gpu(&[1, 3, 5, 7], &mut sh_kv, &mut sh_seq, 0, &mut sh_scr)
        .unwrap();
    let sh_logits = sh_model.read_logits(&sh_scr).unwrap()[..vocab].to_vec();
    assert!(sh_logits.iter().all(|v| v.is_finite()));

    let mut dot = 0.0f64;
    let mut nr = 0.0f64;
    let mut ns = 0.0f64;
    for (a, b) in ref_logits.iter().zip(sh_logits.iter()) {
        dot += (*a as f64) * (*b as f64);
        nr += (*a as f64) * (*a as f64);
        ns += (*b as f64) * (*b as f64);
    }
    let cos = dot / (nr.sqrt() * ns.sqrt()).max(1e-12);
    assert!(
        cos > 0.99,
        "Gemma4 budget shard cosine {cos:.5} too low vs F32 GGUF"
    );
    let _ = std::fs::remove_dir_all(&work_dir);
}

#[test]
fn moe_u3_sliced_shard_forward_parity() {
    use dubu_core::DubuShardFile;
    use dubu_gguf::{GgmlType, GgufWriter};
    use dubu_kernels::{BackendPreference, UmaDevice};
    use dubu_kv::{KvDType, PagedKvCache};
    use dubu_models::{ExecutionScratch, LoadOptions, TransformerModel};

    let mut s = 0xA1B2_C3D4_E5F6_0718u64;
    let gen_vec = |seed: &mut u64, len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((*seed >> 33) as f32) / (u32::MAX as f32) - 0.5;
                u * 2.0 * scale
            })
            .collect()
    };
    let gen_norm = |seed: &mut u64, len: usize| -> Vec<f32> {
        gen_vec(seed, len, 0.1)
            .into_iter()
            .map(|v| 0.9 + v)
            .collect()
    };

    let vocab = 32usize;
    let h = 64usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 16usize;
    let n_layers = 2usize;
    let n_exp = 4usize;
    let k_used = 2usize;
    let moe_inter = 64usize;

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "minimax-m3");
    gw.add_u32("minimax-m3.block_count", n_layers as u32);
    gw.add_u32("minimax-m3.embedding_length", h as u32);
    gw.add_u32("minimax-m3.feed_forward_length", moe_inter as u32);
    gw.add_u32("minimax-m3.expert_feed_forward_length", moe_inter as u32);
    gw.add_u32("minimax-m3.expert_shared_feed_forward_length", 0);
    gw.add_u32("minimax-m3.leading_dense_block_count", 0);
    gw.add_u32("minimax-m3.attention.head_count", nh as u32);
    gw.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    gw.add_u32("minimax-m3.attention.key_length", hd as u32);
    gw.add_u32("minimax-m3.rope.dimension_count", hd as u32);
    gw.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    gw.add_u32("minimax-m3.context_length", 64);
    gw.add_u32("minimax-m3.vocab_size", vocab as u32);
    gw.add_u32("minimax-m3.expert_count", n_exp as u32);
    gw.add_u32("minimax-m3.expert_used_count", k_used as u32);
    gw.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);

    let mut blobs: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            "token_embd.weight".into(),
            vec![h, vocab],
            gen_vec(&mut s, vocab * h, 0.2),
        ),
        (
            "output.weight".into(),
            vec![h, vocab],
            gen_vec(&mut s, vocab * h, 0.2),
        ),
        ("output_norm.weight".into(), vec![h], gen_norm(&mut s, h)),
    ];
    for l in 0..n_layers {
        let p = format!("blk.{l}");
        blobs.push((
            format!("{p}.attn_norm.weight"),
            vec![h],
            gen_norm(&mut s, h),
        ));
        blobs.push((
            format!("{p}.attn_q.weight"),
            vec![h, nh * hd],
            gen_vec(&mut s, nh * hd * h, 0.12),
        ));
        blobs.push((
            format!("{p}.attn_k.weight"),
            vec![h, nkv * hd],
            gen_vec(&mut s, nkv * hd * h, 0.12),
        ));
        blobs.push((
            format!("{p}.attn_v.weight"),
            vec![h, nkv * hd],
            gen_vec(&mut s, nkv * hd * h, 0.12),
        ));
        blobs.push((
            format!("{p}.attn_output.weight"),
            vec![nh * hd, h],
            gen_vec(&mut s, h * nh * hd, 0.12),
        ));
        blobs.push((
            format!("{p}.attn_q_norm.weight"),
            vec![hd],
            gen_norm(&mut s, hd),
        ));
        blobs.push((
            format!("{p}.attn_k_norm.weight"),
            vec![hd],
            gen_norm(&mut s, hd),
        ));
        blobs.push((format!("{p}.ffn_norm.weight"), vec![h], gen_norm(&mut s, h)));
        blobs.push((
            format!("{p}.ffn_gate_inp.weight"),
            vec![h, n_exp],
            gen_vec(&mut s, n_exp * h, 0.2),
        ));
        blobs.push((
            format!("{p}.ffn_gate_exps.weight"),
            vec![h, moe_inter, n_exp],
            gen_vec(&mut s, n_exp * moe_inter * h, 0.1),
        ));
        blobs.push((
            format!("{p}.ffn_up_exps.weight"),
            vec![h, moe_inter, n_exp],
            gen_vec(&mut s, n_exp * moe_inter * h, 0.1),
        ));
        blobs.push((
            format!("{p}.ffn_down_exps.weight"),
            vec![moe_inter, h, n_exp],
            gen_vec(&mut s, n_exp * h * moe_inter, 0.1),
        ));
    }
    for (name, dims, data) in &blobs {
        gw.add_tensor(
            name,
            dims.clone(),
            GgmlType::F32,
            bytemuck::cast_slice(data),
        );
    }

    let work_dir = std::env::temp_dir().join(format!("moe_uma_parity_{}", std::process::id()));
    let gguf_path = work_dir.join("moe.gguf");
    let out_dir = work_dir.join("shards");
    std::fs::create_dir_all(&work_dir).unwrap();
    gw.write_to(&gguf_path).unwrap();

    // Static ladder quantizes ffn_gate_exps/ffn_up_exps -> U3_SLICED and ffn_down_exps -> U_PROG24.
    run_quantize(QuantizeArgs {
        input: gguf_path.clone(),
        imatrix: None,
        tp: 1,
        recipe: "ladder".into(),
        output_dir: out_dir.clone(),
        threads: 0,
        analyze: false,
        budget_gb: None,
        workload: "general".into(),
        ctx: Some(64),
        batch: 1,
        d_over_n: None,
        block_ldlq: true,
        e2e_qp: true,
    })
    .unwrap();

    let sh = DubuShardFile::open(out_dir.join("model.dubu")).unwrap();
    assert_eq!(
        sh.tensor("blk.0.ffn_gate_exps.weight").unwrap().dtype,
        DType::DQ3
    );
    assert_eq!(
        sh.tensor("blk.0.ffn_down_exps.weight").unwrap().dtype,
        DType::DQ4
    );

    let dev = UmaDevice::init(BackendPreference::Auto).expect("GPU device required");
    let gguf = GgufFile::open(&gguf_path).unwrap();
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let ref_kv_cfg = ref_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::F16)
        .unwrap();
    let mut ref_kv = PagedKvCache::new(&dev, ref_kv_cfg).unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scr = ExecutionScratch::new(&dev, &ref_model.config, 8);
    ref_model
        .forward_logits_gpu(&[1, 3, 2, 4], &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    let ref_logits = ref_model.read_logits(&ref_scr).unwrap()[..vocab].to_vec();

    let sh_model =
        TransformerModel::from_uma_shard_dist(dev.clone(), &sh, &LoadOptions::default(), None)
            .unwrap();
    let sh_kv_cfg = sh_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::F16)
        .unwrap();
    let mut sh_kv = PagedKvCache::new(&dev, sh_kv_cfg).unwrap();
    let mut sh_seq = sh_kv.new_sequence(&dev);
    let mut sh_scr = ExecutionScratch::new(&dev, &sh_model.config, 8);
    sh_model
        .forward_logits_gpu(&[1, 3, 2, 4], &mut sh_kv, &mut sh_seq, 0, &mut sh_scr)
        .unwrap();
    let sh_logits = sh_model.read_logits(&sh_scr).unwrap()[..vocab].to_vec();
    assert!(sh_logits.iter().all(|v| v.is_finite()));

    let mut dot = 0.0f64;
    let mut nr = 0.0f64;
    let mut ns = 0.0f64;
    for (a, b) in ref_logits.iter().zip(sh_logits.iter()) {
        dot += (*a as f64) * (*b as f64);
        nr += (*a as f64) * (*a as f64);
        ns += (*b as f64) * (*b as f64);
    }
    let cos = dot / (nr.sqrt() * ns.sqrt()).max(1e-12);
    assert!(
        cos > 0.90,
        "MoE U3_SLICED+U_PROG24 shard cosine {cos:.5} too low vs F32 GGUF"
    );
    let _ = std::fs::remove_dir_all(&work_dir);
}

#[test]
fn hy4_flash_quantize_and_tp2_gpu_parity() {
    use dubu_core::DubuShardFile;
    use dubu_dist::inproc::create_inproc_world;
    use dubu_dist::{CommBackend, ParallelMode, WireDType};
    use dubu_gguf::{GgmlType, GgufWriter};
    use dubu_kernels::{BackendPreference, UmaDevice};
    use dubu_kv::{KvDType, PagedKvCache};
    use dubu_models::{ExecutionScratch, LoadOptions, TransformerModel};
    use std::sync::Arc;

    let mut s = 0x5152_6364_7576_8788u64;
    let mut gen_vec = |len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((s >> 33) as f32) / (u32::MAX as f32) - 0.5;
                u * 2.0 * scale
            })
            .collect()
    };
    let gen_norm = |rng_fn: &mut dyn FnMut(usize, f32) -> Vec<f32>, len: usize| -> Vec<f32> {
        rng_fn(len, 0.08).into_iter().map(|v| 1.0 + v).collect()
    };

    let h = 64usize;
    let vocab = 32usize;
    let n_layers = 3usize;
    let head_counts = [4u32, 8, 4];
    let swa_pattern = [false, true, false];
    let idx_types = [true, false, true];
    let q_lora = 64usize;
    let kv_lora = 64usize;
    let rdim = 32usize;
    let key_mla = 96usize;
    let qk_nope = key_mla - rdim;
    let v_mla = 64usize;
    let abs_dim = kv_lora + rdim;
    let hc = 4usize;
    let idx_h = 2usize;
    let idx_d = 64usize;
    let kpool = 4usize;
    let top_k = 8usize;
    let dense_inter = 64usize;
    let latent = 128usize;
    let d_ff_exp = 128usize;
    let n_exp = 4usize;
    let k_used = 2usize;
    let shexp_inter = 64usize;
    let p_heads_per_ngram = 4usize;
    let p_ngram = 3usize;
    let p_cols = (p_ngram - 1) * p_heads_per_ngram;
    let p_dim = 32usize;
    let p_vocab = 64usize;

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "hy_v4_flash");
    gw.add_u32("hy_v4_flash.block_count", n_layers as u32);
    gw.add_u32("hy_v4_flash.context_length", 128);
    gw.add_u32("hy_v4_flash.embedding_length", h as u32);
    gw.add_u32("hy_v4_flash.feed_forward_length", dense_inter as u32);
    gw.add_u32("hy_v4_flash.leading_dense_block_count", 1);
    gw.add_u32_array("hy_v4_flash.attention.head_count", &head_counts);
    gw.add_u32("hy_v4_flash.attention.head_count_kv", 1);
    gw.add_u32("hy_v4_flash.attention.q_lora_rank", q_lora as u32);
    gw.add_u32("hy_v4_flash.attention.kv_lora_rank", kv_lora as u32);
    gw.add_u32("hy_v4_flash.attention.key_length", abs_dim as u32);
    gw.add_u32("hy_v4_flash.attention.value_length", kv_lora as u32);
    gw.add_u32("hy_v4_flash.attention.key_length_mla", key_mla as u32);
    gw.add_u32("hy_v4_flash.attention.value_length_mla", v_mla as u32);
    gw.add_u32("hy_v4_flash.rope.dimension_count", rdim as u32);
    gw.add_f32("hy_v4_flash.rope.freq_base", 1_000_000.0);
    gw.add_f32("hy_v4_flash.rope.freq_base_swa", 10_000.0);
    gw.add_f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-6);
    gw.add_u32("hy_v4_flash.attention.sliding_window", 4);
    gw.add_bool_array("hy_v4_flash.attention.sliding_window_pattern", &swa_pattern);
    gw.add_u32("hy_v4_flash.attention.indexer.head_count", idx_h as u32);
    gw.add_u32("hy_v4_flash.attention.indexer.key_length", idx_d as u32);
    gw.add_u32("hy_v4_flash.attention.indexer.top_k", top_k as u32);
    gw.add_u32("hy_v4_flash.attention.indexer.kpool", kpool as u32);
    gw.add_bool("hy_v4_flash.attention.indexer.kpool_select_tail", true);
    gw.add_bool_array("hy_v4_flash.attention.indexer.types", &idx_types);
    gw.add_u32("hy_v4_flash.hyper_connection.count", hc as u32);
    gw.add_f32("hy_v4_flash.hyper_connection.epsilon", 1e-6);
    gw.add_f32("hy_v4_flash.hyper_connection.magnitude", 2.0);
    gw.add_u32("hy_v4_flash.expert_count", n_exp as u32);
    gw.add_u32("hy_v4_flash.expert_used_count", k_used as u32);
    gw.add_u32("hy_v4_flash.expert_feed_forward_length", d_ff_exp as u32);
    gw.add_u32("hy_v4_flash.expert_latent_length", latent as u32);
    gw.add_u32("hy_v4_flash.expert_shared_count", 1);
    gw.add_u32(
        "hy_v4_flash.expert_shared_feed_forward_length",
        shexp_inter as u32,
    );
    gw.add_f32("hy_v4_flash.expert_weights_scale", 2.0);
    gw.add_bool("hy_v4_flash.expert_weights_norm", true);
    gw.add_u32("hy_v4_flash.expert_gating_func", 2);
    gw.add_f32("hy_v4_flash.swiglu_clamp_exp", 0.5);
    gw.add_u32_array("hy_v4_flash.ple.layers", &[0]);
    gw.add_u32("hy_v4_flash.ple.ngram_size", p_ngram as u32);
    gw.add_u32("hy_v4_flash.ple.heads_per_ngram", p_heads_per_ngram as u32);
    gw.add_u32("hy_v4_flash.embedding_length_per_layer_input", p_dim as u32);
    gw.add_u32("hy_v4_flash.engram.pad_token_id", (vocab - 1) as u32);
    let tmap: Vec<i32> = (0..vocab as i32).collect();
    gw.add_i32_array("hy_v4_flash.engram.token_map", &tmap);
    gw.add_u64_array("hy_v4_flash.ple.layer_multipliers", &[13, 97, 193]);
    gw.add_u64_array(
        "hy_v4_flash.ple.head_offsets",
        &[0, 8, 16, 24, 32, 40, 48, 56],
    );
    gw.add_u64_array("hy_v4_flash.ple.head_vocab_sizes", &[8; 8]);

    let mut blobs: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
    let mut push_f32 = |name: String, dims: Vec<usize>, data: Vec<f32>| {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        blobs.push((name, dims, GgmlType::F32, bytes));
    };

    push_f32(
        "token_embd.weight".into(),
        vec![h, vocab],
        gen_vec(vocab * h, 0.08),
    );
    push_f32(
        "output.weight".into(),
        vec![h, vocab],
        gen_vec(vocab * h, 0.10),
    );
    push_f32(
        "output_norm.weight".into(),
        vec![h],
        gen_norm(&mut gen_vec, h),
    );
    push_f32(
        "output_hc_fn.weight".into(),
        vec![hc * h, hc],
        gen_vec(hc * hc * h, 0.04),
    );
    push_f32("output_hc_base.weight".into(), vec![hc], gen_vec(hc, 0.05));
    push_f32("output_hc_scale.weight".into(), vec![1], vec![0.5]);
    push_f32(
        "per_layer_token_embd.weight".into(),
        vec![p_dim, p_vocab],
        gen_vec(p_vocab * p_dim, 0.05),
    );

    for (l, &nh_u) in head_counts.iter().enumerate() {
        let nh = nh_u as usize;
        let pfx = format!("blk.{l}");
        push_f32(
            format!("{pfx}.hc_attn_fn.weight"),
            vec![hc * h, 2 * hc],
            gen_vec(2 * hc * hc * h, 0.04),
        );
        push_f32(
            format!("{pfx}.hc_attn_base.weight"),
            vec![2 * hc],
            gen_vec(2 * hc, 0.05),
        );
        push_f32(
            format!("{pfx}.hc_attn_scale.weight"),
            vec![2],
            vec![0.5, 0.5],
        );
        push_f32(
            format!("{pfx}.hc_ffn_fn.weight"),
            vec![hc * h, 2 * hc],
            gen_vec(2 * hc * hc * h, 0.04),
        );
        push_f32(
            format!("{pfx}.hc_ffn_base.weight"),
            vec![2 * hc],
            gen_vec(2 * hc, 0.05),
        );
        push_f32(
            format!("{pfx}.hc_ffn_scale.weight"),
            vec![2],
            vec![0.5, 0.5],
        );

        if l == 0 {
            push_f32(
                format!("{pfx}.engram_kv.weight"),
                vec![p_cols * p_dim, (hc + 1) * h],
                gen_vec((hc + 1) * h * p_cols * p_dim, 0.04),
            );
            push_f32(
                format!("{pfx}.engram_kv_b.weight"),
                vec![(hc + 1) * h],
                gen_vec((hc + 1) * h, 0.03),
            );
            push_f32(
                format!("{pfx}.engram_gate.weight"),
                vec![hc * h],
                gen_vec(hc * h, 0.05),
            );
            push_f32(
                format!("{pfx}.engram_lookup_norm.weight"),
                vec![p_cols * p_dim],
                gen_norm(&mut gen_vec, p_cols * p_dim),
            );
            push_f32(
                format!("{pfx}.engram_pre_gamma.weight"),
                vec![h],
                gen_norm(&mut gen_vec, h),
            );
            push_f32(
                format!("{pfx}.engram_hc_scale.weight"),
                vec![hc * h],
                gen_vec(hc * h, 0.04),
            );
        }

        push_f32(
            format!("{pfx}.attn_norm.weight"),
            vec![h],
            gen_norm(&mut gen_vec, h),
        );
        push_f32(
            format!("{pfx}.attn_sinks.weight"),
            vec![nh],
            gen_vec(nh, 0.1),
        );
        push_f32(
            format!("{pfx}.attn_q_a.weight"),
            vec![h, q_lora],
            gen_vec(q_lora * h, 0.05),
        );
        push_f32(
            format!("{pfx}.attn_q_a_norm.weight"),
            vec![q_lora],
            gen_norm(&mut gen_vec, q_lora),
        );
        push_f32(
            format!("{pfx}.attn_q_b.weight"),
            vec![q_lora, nh * key_mla],
            gen_vec(nh * key_mla * q_lora, 0.05),
        );
        push_f32(
            format!("{pfx}.attn_kv_a_mqa.weight"),
            vec![h, abs_dim],
            gen_vec(abs_dim * h, 0.05),
        );
        push_f32(
            format!("{pfx}.attn_kv_a_norm.weight"),
            vec![kv_lora],
            gen_norm(&mut gen_vec, kv_lora),
        );
        push_f32(
            format!("{pfx}.attn_k_b.weight"),
            vec![qk_nope, kv_lora, nh],
            gen_vec(nh * kv_lora * qk_nope, 0.05),
        );
        push_f32(
            format!("{pfx}.attn_v_b.weight"),
            vec![kv_lora, v_mla, nh],
            gen_vec(nh * v_mla * kv_lora, 0.05),
        );
        push_f32(
            format!("{pfx}.attn_output.weight"),
            vec![nh * v_mla, h],
            gen_vec(h * nh * v_mla, 0.05),
        );
        push_f32(
            format!("{pfx}.attn_gate.weight"),
            vec![h, nh * v_mla],
            gen_vec(nh * v_mla * h, 0.05),
        );
        push_f32(
            format!("{pfx}.post_attention_norm.weight"),
            vec![h],
            gen_norm(&mut gen_vec, h),
        );

        if idx_types[l] {
            push_f32(
                format!("{pfx}.indexer.attn_k.weight"),
                vec![h, idx_d],
                gen_vec(idx_d * h, 0.05),
            );
            push_f32(
                format!("{pfx}.indexer.k_norm.weight"),
                vec![idx_d],
                gen_norm(&mut gen_vec, idx_d),
            );
            push_f32(
                format!("{pfx}.indexer_compressor_value.weight"),
                vec![idx_d, idx_d],
                gen_vec(idx_d * idx_d, 0.05),
            );
            push_f32(
                format!("{pfx}.indexer_compressor_gate.weight"),
                vec![idx_d, idx_d],
                gen_vec(idx_d * idx_d, 0.05),
            );
            push_f32(
                format!("{pfx}.indexer_compressor_ape.weight"),
                vec![kpool * idx_d],
                gen_vec(kpool * idx_d, 0.05),
            );
            push_f32(
                format!("{pfx}.indexer_compressor_norm.weight"),
                vec![idx_d],
                gen_norm(&mut gen_vec, idx_d),
            );
            push_f32(
                format!("{pfx}.indexer.attn_q_b.weight"),
                vec![q_lora, idx_h * idx_d],
                gen_vec(idx_h * idx_d * q_lora, 0.05),
            );
            push_f32(
                format!("{pfx}.indexer.proj.weight"),
                vec![h, idx_h],
                gen_vec(idx_h * h, 0.05),
            );
        }

        push_f32(
            format!("{pfx}.ffn_norm.weight"),
            vec![h],
            gen_norm(&mut gen_vec, h),
        );
        push_f32(
            format!("{pfx}.post_ffw_norm.weight"),
            vec![h],
            gen_norm(&mut gen_vec, h),
        );
        if l == 0 {
            push_f32(
                format!("{pfx}.ffn_gate.weight"),
                vec![h, dense_inter],
                gen_vec(dense_inter * h, 0.05),
            );
            push_f32(
                format!("{pfx}.ffn_up.weight"),
                vec![h, dense_inter],
                gen_vec(dense_inter * h, 0.05),
            );
            push_f32(
                format!("{pfx}.ffn_down.weight"),
                vec![dense_inter, h],
                gen_vec(h * dense_inter, 0.05),
            );
        } else {
            push_f32(
                format!("{pfx}.ffn_gate_inp.weight"),
                vec![h, n_exp],
                gen_vec(n_exp * h, 0.1),
            );
            push_f32(
                format!("{pfx}.exp_probs_b.bias"),
                vec![n_exp],
                vec![0.30, 0.10, -0.10, -0.30],
            );
            push_f32(
                format!("{pfx}.ffn_routed_down.weight"),
                vec![h, latent],
                gen_vec(latent * h, 0.04),
            );
            push_f32(
                format!("{pfx}.ffn_routed_up.weight"),
                vec![latent, h],
                gen_vec(h * latent, 0.04),
            );
            push_f32(
                format!("{pfx}.ffn_gate_exps.weight"),
                vec![latent, d_ff_exp, n_exp],
                gen_vec(n_exp * d_ff_exp * latent, 0.08),
            );
            push_f32(
                format!("{pfx}.ffn_up_exps.weight"),
                vec![latent, d_ff_exp, n_exp],
                gen_vec(n_exp * d_ff_exp * latent, 0.08),
            );
            push_f32(
                format!("{pfx}.ffn_down_exps.weight"),
                vec![d_ff_exp, latent, n_exp],
                gen_vec(n_exp * latent * d_ff_exp, 0.05),
            );
            push_f32(
                format!("{pfx}.ffn_gate_shexp.weight"),
                vec![h, shexp_inter],
                gen_vec(shexp_inter * h, 0.04),
            );
            push_f32(
                format!("{pfx}.ffn_up_shexp.weight"),
                vec![h, shexp_inter],
                gen_vec(shexp_inter * h, 0.04),
            );
            push_f32(
                format!("{pfx}.ffn_down_shexp.weight"),
                vec![shexp_inter, h],
                gen_vec(h * shexp_inter, 0.04),
            );
        }
    }

    let work_dir =
        std::env::temp_dir().join(format!("hy4_flash_uma_tp2_e2e_{}", std::process::id()));
    let gguf_path = work_dir.join("hy4.gguf");
    let out_dir = work_dir.join("shards");
    std::fs::create_dir_all(&work_dir).unwrap();
    for (name, _dims, gtype, bytes) in &mut blobs {
        if name.ends_with("_exps.weight") {
            let floats: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            *bytes = dubu_core::quant::quantize_q8_0_row(&floats).unwrap();
            *gtype = GgmlType::Q8_0;
        }
    }
    for (name, dims, gtype, bytes) in &blobs {
        gw.add_tensor(name, dims.clone(), *gtype, bytes);
    }
    gw.write_to(&gguf_path).unwrap();

    run_quantize(QuantizeArgs {
        input: gguf_path.clone(),
        imatrix: None,
        tp: 2,
        recipe: "budget".into(),
        output_dir: out_dir.clone(),
        threads: 0,
        analyze: false,
        budget_gb: None,
        workload: "general".into(),
        ctx: Some(64),
        batch: 1,
        d_over_n: None,
        block_ldlq: true,
        e2e_qp: true,
    })
    .unwrap();

    let sh0 = DubuShardFile::open(out_dir.join("rank0-of-2.dubu")).unwrap();
    let sh1 = DubuShardFile::open(out_dir.join("rank1-of-2.dubu")).unwrap();
    assert_eq!(
        sh0.tensor("blk.0.attn_k_b.weight").unwrap().dtype,
        DType::Q8_0
    );
    assert!(matches!(
        sh0.tensor("blk.1.ffn_gate_exps.weight").unwrap().dtype,
        DType::DQ3 | DType::DQ2 | DType::DQ4 | DType::Q8_0
    ));

    let dev = UmaDevice::init(BackendPreference::Auto).expect("GPU device required");
    let gguf = GgufFile::open(&gguf_path).unwrap();
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let ref_kv_cfg = ref_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::F16)
        .unwrap();
    let mut ref_kv = PagedKvCache::new(&dev, ref_kv_cfg).unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scr = ExecutionScratch::new(&dev, &ref_model.config, 8);
    let prompt = [1u32, 5, 2, 9];
    ref_model
        .forward_logits_gpu(&prompt, &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    let ref_logits = ref_model.read_logits(&ref_scr).unwrap()[..vocab].to_vec();

    let comms = create_inproc_world(2, WireDType::F32);
    let mut rank_logits: Vec<Vec<f32>> = Vec::with_capacity(2);
    let load_opts = LoadOptions::default();
    std::thread::scope(|sc| {
        let handles: Vec<_> = (0..2)
            .zip([&sh0, &sh1])
            .map(|(r, sh)| {
                let comm: Arc<dyn CommBackend> = comms[r].clone();
                let dev = dev.clone();
                let load_opts = &load_opts;
                sc.spawn(move || {
                    let m = TransformerModel::from_uma_shard_dist(
                        dev.clone(),
                        sh,
                        load_opts,
                        Some((comm, ParallelMode::TensorParallel, None)),
                    )
                    .unwrap();
                    let kv_cfg = m
                        .config
                        .kv_cache_config_dist(&dev.profile, 32, KvDType::F16, m.dist.as_ref())
                        .unwrap();
                    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
                    let mut seq = kv.new_sequence(&dev);
                    let mut scr = ExecutionScratch::new(&dev, &m.config, 8);
                    m.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
                        .unwrap();
                    m.read_logits(&scr).unwrap()[..vocab].to_vec()
                })
            })
            .collect();
        for h_t in handles {
            rank_logits.push(h_t.join().unwrap());
        }
    });

    let max_diff = rank_logits[0]
        .iter()
        .zip(&rank_logits[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "HY4Flash TP=2 rank0 vs rank1 diff={max_diff}"
    );
    let mut dot = 0.0f64;
    let mut nr = 0.0f64;
    let mut ns = 0.0f64;
    for (a, b) in ref_logits.iter().zip(&rank_logits[0]) {
        dot += (*a as f64) * (*b as f64);
        nr += (*a as f64) * (*a as f64);
        ns += (*b as f64) * (*b as f64);
    }
    let cos = dot / (nr.sqrt() * ns.sqrt()).max(1e-12);
    assert!(
        cos > 0.90,
        "HY4Flash budget TP=2 vs F32 GGUF cosine {cos:.5} too low"
    );
    let _ = std::fs::remove_dir_all(&work_dir);
}

#[test]
fn minimax_m3_mixed_precision_e2e_qp_and_coalesced_ssd_tier_parity() {
    let _ldlq_guard = BlockLdlqGuard::enter(true);
    let _e2e_guard = E2eQpGuard::enter(true);
    // Synthetic MiniMax-M3.1-Flash expert mixed-precision (4.25 / 3.25 / 2.25 bpw) + E2E-QP
    // + 4 KiB coalesced `(gate+up+down)` SSD cold-tail tier roundtrip.
    let rows = 64usize;
    let cols = 64usize;
    let w: Vec<f32> = (0..(rows * cols))
        .map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) * 0.015)
        .collect();
    let imp: Vec<f32> = (0..cols).map(|c| 1.0 + (c as f32) * 0.05).collect();

    let (p4, planes4) = encode_plane_matrix(&w, rows, cols, DType::DQ4, Some(&imp)).unwrap();
    let (p3, planes3) = encode_plane_matrix(&w, rows, cols, DType::DQ3, Some(&imp)).unwrap();
    let (p2, planes2) = encode_plane_matrix(&w, rows, cols, DType::DQ2, Some(&imp)).unwrap();
    assert_eq!(p4, rows);
    assert_eq!(p3, rows);
    assert_eq!(p2, rows);

    let probs = vec![0.40, 0.25, 0.15, 0.08, 0.05, 0.03, 0.025, 0.015];
    let one_hot_bytes = exact_matrix_bytes(rows, cols, DType::DQ4) as u64;
    let one_mid_bytes = exact_matrix_bytes(rows, cols, DType::DQ3) as u64;
    let budget = one_hot_bytes * 2 + one_mid_bytes * 2;
    let plan = dubu_core::solve_expert_mixed_precision_plan(
        rows,
        cols,
        &probs,
        budget,
        DType::DQ4,
        DType::DQ3,
        DType::DQ2,
    );
    assert!(plan.entries.iter().any(|e| e.dtype == DType::DQ4));
    assert!(plan.entries.iter().any(|e| e.dtype == DType::DQ2));

    let mut coalesced = Vec::new();
    for (_, bytes) in &planes2 {
        coalesced.extend_from_slice(bytes);
    }
    let dir =
        std::env::temp_dir().join(format!("dubu_cli_minimax_ssd_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let shard_path = dir.join("model.dubu");
    let mut sw = DubuShardWriter::create(
        &shard_path,
        "minimax-m3",
        0,
        1,
        "tp",
        "budget",
        serde_json::json!({}),
    )
    .unwrap();
    for (_, bytes) in &planes4 {
        assert!(!bytes.is_empty());
    }
    for (_, bytes) in &planes3 {
        assert!(!bytes.is_empty());
    }
    let written = write_coalesced_cold_expert_clusters(
        &mut sw,
        0,
        &[(7usize, DType::DQ2, rows, cols, coalesced.clone())],
    )
    .unwrap();
    assert_eq!(written, 1);
    sw.finish().unwrap();

    let sf = dubu_core::DubuShardFile::open(&shard_path).unwrap();
    let entry = sf.tensor("blk.0.ffn_exps.7").unwrap();
    assert_eq!(entry.storage_tier, StorageTier::SsdColdTail);
    assert_eq!(entry.planes[0].offset % SHARD_SSD_ALIGN as u64, 0);
    let mut rt = dubu_models::ColdExpertSsdRuntime::open_from_shard(
        &sf,
        &dubu_core::SsdOffloadConfig::default(),
    )
    .unwrap();
    let fetched = rt.fetch_cluster(0).unwrap();
    assert_eq!(&*fetched, &coalesced);

    drop(rt);
    drop(sf);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nemochonk_budget_quantize_parity() {
    use dubu_core::DubuShardFile;
    use dubu_gguf::{GgmlType, GgufWriter};
    use dubu_kernels::{BackendPreference, UmaDevice};
    use dubu_kv::{KvDType, PagedKvCache};
    use dubu_models::{ExecutionScratch, LoadOptions, TransformerModel};

    let mut seed = 0x5150_95B0u64;
    let mut next_u64 = || -> u64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    let mut gen_vec = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| (((next_u64() >> 32) as u32 % 1000) as f32 / 500.0 - 1.0) * scale)
            .collect()
    };
    let gen_norm = |g: &mut dyn FnMut(usize, f32) -> Vec<f32>, n: usize| -> Vec<f32> {
        g(n, 0.25).into_iter().map(|v| 1.0 + v).collect()
    };

    let n_layers = 3usize;
    let h = 64usize;
    let dense_inter = 64usize;
    let n_heads = 4usize;
    let head_dim = 64usize;
    let ssm_nh = 4usize;
    let ssm_dk = 128usize;
    let ssm_dv = 64usize;
    let ssm_r = 3usize;
    let conv_k = 4usize;
    let hc = 3usize;
    let idx_h = 2usize;
    let idx_d = 32usize;
    let idx_topk = 4usize;
    let n_exp = 8usize;
    let k_used = 2usize;
    let latent = 128usize;
    let d_ff_exp = 128usize;
    let vocab = 32usize;

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "nemochonk");
    gw.add_str("general.name", "nemochonk-v3-synthetic");
    gw.add_u32("nemochonk.block_count", n_layers as u32);
    gw.add_u32("nemochonk.embedding_length", h as u32);
    gw.add_u32_array("nemochonk.feed_forward_length", &[dense_inter as u32, 0, 0]);
    gw.add_u32_array(
        "nemochonk.expert_feed_forward_length",
        &[0, 0, d_ff_exp as u32],
    );
    gw.add_u32("nemochonk.moe_latent_size", latent as u32);
    gw.add_u32("nemochonk.expert_shared_count", 1);
    gw.add_u32("nemochonk.expert_count", n_exp as u32);
    gw.add_u32("nemochonk.expert_used_count", k_used as u32);
    gw.add_u32("nemochonk.expert_gating_func", 2);
    gw.add_f32("nemochonk.expert_weights_scale", 3.16);
    gw.add_bool("nemochonk.expert_weights_norm", true);
    gw.add_str("nemochonk.router_bias_space", "score");
    gw.add_u32("nemochonk.attention.head_count", n_heads as u32);
    gw.add_u32_array("nemochonk.attention.head_count_kv", &[0, 0, 1]);
    gw.add_u32("nemochonk.attention.key_length", head_dim as u32);
    gw.add_u32("nemochonk.attention.value_length", head_dim as u32);
    gw.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    gw.add_f32("nemochonk.attention.layer_norm_epsilon", 1e-6);
    gw.add_u32("nemochonk.attention.indexer.head_count", idx_h as u32);
    gw.add_u32("nemochonk.attention.indexer.key_length", idx_d as u32);
    gw.add_u32("nemochonk.attention.indexer.top_k", idx_topk as u32);
    gw.add_u32("nemochonk.ssm.conv_kernel", conv_k as u32);
    gw.add_u32("nemochonk.ssm.state_size", ssm_dk as u32);
    gw.add_u32("nemochonk.ssm.group_count", ssm_nh as u32);
    gw.add_u32("nemochonk.ssm.time_step_rank", ssm_nh as u32);
    gw.add_u32("nemochonk.ssm.inner_size", (ssm_nh * ssm_dv) as u32);
    gw.add_f32("nemochonk.ssm.decay_min", -2.0);
    gw.add_u32("nemochonk.hyper_connection.count", hc as u32);
    gw.add_u32("nemochonk.context_length", 64);

    let mut blobs: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
    let mut mxfp4_blobs: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
    let mut push_f32 = |name: String, dims: Vec<usize>, data: Vec<f32>| {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        blobs.push((name, dims, GgmlType::F32, bytes));
    };

    push_f32(
        "token_embd.weight".into(),
        vec![h, vocab],
        gen_vec(vocab * h, 0.12),
    );
    push_f32(
        "output_norm.weight".into(),
        vec![h],
        gen_norm(&mut gen_vec, h),
    );
    push_f32(
        "output.weight".into(),
        vec![h, vocab],
        gen_vec(vocab * h, 0.12),
    );
    push_f32(
        "hc_head_read.weight".into(),
        vec![hc],
        vec![0.4, 0.35, 0.25],
    );

    for l in 0..n_layers {
        let pfx = format!("blk.{l}");
        push_f32(
            format!("{pfx}.attn_norm.weight"),
            vec![h],
            gen_norm(&mut gen_vec, h),
        );
        push_f32(
            format!("{pfx}.hc_attn_read.weight"),
            vec![hc],
            vec![0.5, 0.3, 0.2],
        );
        push_f32(
            format!("{pfx}.hc_attn_write.weight"),
            vec![hc],
            vec![0.6, 0.2, 0.2],
        );
        push_f32(
            format!("{pfx}.hc_attn_mix.weight"),
            vec![hc, hc],
            gen_vec(hc * hc, 0.2),
        );
        if l < 2 {
            let d_tot = ssm_nh * ssm_dk;
            let v_tot = ssm_nh * ssm_dv;
            let channels = ssm_nh * (ssm_dk + ssm_r * (ssm_dk + ssm_dv));
            push_f32(
                format!("{pfx}.attn_q.weight"),
                vec![h, d_tot],
                gen_vec(d_tot * h, 0.1),
            );
            push_f32(
                format!("{pfx}.attn_k.weight"),
                vec![h, ssm_r * d_tot],
                gen_vec(ssm_r * d_tot * h, 0.1),
            );
            push_f32(
                format!("{pfx}.attn_v.weight"),
                vec![h, ssm_r * v_tot],
                gen_vec(ssm_r * v_tot * h, 0.1),
            );
            push_f32(
                format!("{pfx}.attn_gate.weight"),
                vec![h, v_tot],
                gen_vec(v_tot * h, 0.1),
            );
            push_f32(
                format!("{pfx}.attn_output.weight"),
                vec![v_tot, h],
                gen_vec(h * v_tot, 0.1),
            );
            push_f32(
                format!("{pfx}.ssm_conv1d.weight"),
                vec![conv_k, channels],
                gen_vec(channels * conv_k, 0.12),
            );
            push_f32(
                format!("{pfx}.ssm_alpha.weight"),
                vec![h, ssm_nh],
                gen_vec(ssm_nh * h, 0.12),
            );
            push_f32(
                format!("{pfx}.ssm_beta.weight"),
                vec![h, ssm_r * ssm_nh],
                gen_vec(ssm_r * ssm_nh * h, 0.12),
            );
            push_f32(
                format!("{pfx}.ssm_a.weight"),
                vec![ssm_nh],
                (0..ssm_nh).map(|i| -0.4 - i as f32 * 0.1).collect(),
            );
            push_f32(
                format!("{pfx}.ssm_dt.bias"),
                vec![ssm_nh],
                gen_vec(ssm_nh, 0.15),
            );
            push_f32(
                format!("{pfx}.ssm_norm.weight"),
                vec![v_tot],
                gen_norm(&mut gen_vec, v_tot),
            );
        } else {
            push_f32(
                format!("{pfx}.attn_q.weight"),
                vec![h, n_heads * head_dim],
                gen_vec(n_heads * head_dim * h, 0.12),
            );
            push_f32(
                format!("{pfx}.attn_k.weight"),
                vec![h, head_dim],
                gen_vec(head_dim * h, 0.12),
            );
            push_f32(
                format!("{pfx}.attn_v.weight"),
                vec![h, head_dim],
                gen_vec(head_dim * h, 0.12),
            );
            push_f32(
                format!("{pfx}.attn_output.weight"),
                vec![n_heads * head_dim, h],
                gen_vec(h * n_heads * head_dim, 0.12),
            );
            push_f32(
                format!("{pfx}.indexer.q_norm.weight"),
                vec![h],
                gen_norm(&mut gen_vec, h),
            );
            push_f32(
                format!("{pfx}.indexer.q_norm.bias"),
                vec![h],
                gen_vec(h, 0.05),
            );
            push_f32(
                format!("{pfx}.indexer.k_norm.weight"),
                vec![idx_d],
                gen_norm(&mut gen_vec, idx_d),
            );
            push_f32(
                format!("{pfx}.indexer.k_norm.bias"),
                vec![idx_d],
                gen_vec(idx_d, 0.05),
            );
            push_f32(
                format!("{pfx}.indexer.attn_q_b.weight"),
                vec![h, idx_h * idx_d],
                gen_vec(idx_h * idx_d * h, 0.12),
            );
            push_f32(
                format!("{pfx}.indexer.attn_k.weight"),
                vec![h, idx_d],
                gen_vec(idx_d * h, 0.12),
            );
            push_f32(
                format!("{pfx}.indexer.proj.weight"),
                vec![h, idx_h],
                gen_vec(idx_h * h, 0.12),
            );
        }
        if l == 0 {
            push_f32(
                format!("{pfx}.ffn_norm.weight"),
                vec![h],
                gen_norm(&mut gen_vec, h),
            );
            push_f32(
                format!("{pfx}.hc_ffn_read.weight"),
                vec![hc],
                vec![0.3, 0.4, 0.3],
            );
            push_f32(
                format!("{pfx}.hc_ffn_write.weight"),
                vec![hc],
                vec![0.2, 0.5, 0.3],
            );
            push_f32(
                format!("{pfx}.hc_ffn_mix.weight"),
                vec![hc, hc],
                gen_vec(hc * hc, 0.2),
            );
            push_f32(
                format!("{pfx}.ffn_up.weight"),
                vec![h, dense_inter],
                gen_vec(dense_inter * h, 0.12),
            );
            push_f32(
                format!("{pfx}.ffn_down.weight"),
                vec![dense_inter, h],
                gen_vec(h * dense_inter, 0.12),
            );
        } else if l == 2 {
            push_f32(
                format!("{pfx}.ffn_norm.weight"),
                vec![h],
                gen_norm(&mut gen_vec, h),
            );
            push_f32(
                format!("{pfx}.hc_ffn_read.weight"),
                vec![hc],
                vec![0.3, 0.4, 0.3],
            );
            push_f32(
                format!("{pfx}.hc_ffn_write.weight"),
                vec![hc],
                vec![0.2, 0.5, 0.3],
            );
            push_f32(
                format!("{pfx}.hc_ffn_mix.weight"),
                vec![hc, hc],
                gen_vec(hc * hc, 0.2),
            );
            push_f32(
                format!("{pfx}.hc_moe_read.weight"),
                vec![hc],
                vec![0.45, 0.35, 0.2],
            );
            push_f32(
                format!("{pfx}.ffn_pre_exp_norm.weight"),
                vec![h],
                gen_norm(&mut gen_vec, h),
            );
            push_f32(
                format!("{pfx}.ffn_gate_inp.weight"),
                vec![h, n_exp],
                gen_vec(n_exp * h, 0.15),
            );
            push_f32(
                format!("{pfx}.exp_probs_b.bias"),
                vec![n_exp],
                gen_vec(n_exp, 0.08),
            );
            push_f32(
                format!("{pfx}.ffn_latent_down.weight"),
                vec![h, latent],
                gen_vec(latent * h, 0.12),
            );
            push_f32(
                format!("{pfx}.ffn_latent_up.weight"),
                vec![latent, h],
                gen_vec(h * latent, 0.12),
            );
            push_f32(
                format!("{pfx}.ffn_routed_norm.weight"),
                vec![latent],
                gen_norm(&mut gen_vec, latent),
            );
            push_f32(
                format!("{pfx}.ffn_up_shexp.weight"),
                vec![h, d_ff_exp],
                gen_vec(d_ff_exp * h, 0.12),
            );
            push_f32(
                format!("{pfx}.ffn_down_shexp.weight"),
                vec![d_ff_exp, h],
                gen_vec(h * d_ff_exp, 0.12),
            );
            let mut mxfp4_seed = 0x5150_95B0u64 ^ (l as u64 + 0x9E37_79B9);
            let mxfp4_raw = |cols: usize, rows: usize, st: &mut u64| -> Vec<u8> {
                let bpr = cols / 32;
                let mut out = Vec::with_capacity(n_exp * rows * bpr * 17);
                for _ in 0..n_exp * rows * bpr {
                    *st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    out.push(119u8 + ((*st % 3) as u8));
                    for _ in 0..16 {
                        *st = st
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        out.push(((*st >> 32) & 0xFF) as u8);
                    }
                }
                out
            };
            let up_bytes = mxfp4_raw(latent, d_ff_exp, &mut mxfp4_seed);
            let down_bytes = mxfp4_raw(d_ff_exp, latent, &mut mxfp4_seed);
            mxfp4_blobs.push((
                format!("{pfx}.ffn_up_exps.weight"),
                vec![latent, d_ff_exp, n_exp],
                GgmlType::MXFP4,
                up_bytes,
            ));
            mxfp4_blobs.push((
                format!("{pfx}.ffn_down_exps.weight"),
                vec![d_ff_exp, latent, n_exp],
                GgmlType::MXFP4,
                down_bytes,
            ));
        }
    }
    blobs.extend(mxfp4_blobs);

    let work_dir = std::env::temp_dir().join(format!("nemochonk_v3_e2e_{}", std::process::id()));
    let gguf_path = work_dir.join("nemochonk.gguf");
    let out_dir = work_dir.join("shards");
    std::fs::create_dir_all(&work_dir).unwrap();
    for (name, dims, gtype, bytes) in &blobs {
        gw.add_tensor(name, dims.clone(), *gtype, bytes);
    }
    gw.write_to(&gguf_path).unwrap();

    run_quantize(QuantizeArgs {
        input: gguf_path.clone(),
        imatrix: None,
        tp: 1,
        recipe: "budget".into(),
        output_dir: out_dir.clone(),
        threads: 0,
        analyze: false,
        budget_gb: None,
        workload: "general".into(),
        ctx: Some(64),
        batch: 1,
        d_over_n: None,
        block_ldlq: true,
        e2e_qp: false,
    })
    .unwrap();

    let sh0 = DubuShardFile::open(out_dir.join("model.dubu")).unwrap();
    assert!(matches!(
        sh0.tensor("blk.2.ffn_up_exps.weight").unwrap().dtype,
        DType::DQ3 | DType::DQ2 | DType::DQ4 | DType::Q8_0
    ));

    let dev = UmaDevice::init(BackendPreference::Auto).expect("GPU device required");
    let gguf = GgufFile::open(&gguf_path).unwrap();
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let ref_kv_cfg = ref_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::Q8)
        .unwrap();
    let mut ref_kv = PagedKvCache::new(&dev, ref_kv_cfg).unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scr = ExecutionScratch::new(&dev, &ref_model.config, 8);

    let prompt = [1u32, 3, 5, 7, 11, 13];
    ref_model
        .forward_logits_gpu(&prompt, &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    let ref_logits = ref_model.read_logits(&ref_scr).unwrap()[..vocab].to_vec();

    let sh_model =
        TransformerModel::from_uma_shard_dist(dev.clone(), &sh0, &LoadOptions::default(), None)
            .unwrap();
    let sh_kv_cfg = sh_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::Q8)
        .unwrap();
    let mut sh_kv = PagedKvCache::new(&dev, sh_kv_cfg).unwrap();
    let mut sh_seq = sh_kv.new_sequence(&dev);
    let mut sh_scr = ExecutionScratch::new(&dev, &sh_model.config, 8);
    sh_model
        .forward_logits_gpu(&prompt, &mut sh_kv, &mut sh_seq, 0, &mut sh_scr)
        .unwrap();
    let sh_logits = sh_model.read_logits(&sh_scr).unwrap()[..vocab].to_vec();

    assert!(sh_logits.iter().all(|v| v.is_finite()));
    let mut dot = 0.0f64;
    let mut nr = 0.0f64;
    let mut ns = 0.0f64;
    for (a, b) in ref_logits.iter().zip(&sh_logits) {
        dot += (*a as f64) * (*b as f64);
        nr += (*a as f64) * (*a as f64);
        ns += (*b as f64) * (*b as f64);
    }
    let cos = dot / (nr.sqrt() * ns.sqrt()).max(1e-12);
    assert!(
        cos > 0.90,
        "NemoChonk budget shard vs MXFP4 GGUF cosine {cos:.5} too low"
    );
    let _ = std::fs::remove_dir_all(&work_dir);
}

#[test]
fn muse_glimmer_budget_quantize_and_reload_roundtrip() {
    use dubu_core::DubuShardFile;
    use dubu_gguf::GgufWriter;
    use dubu_kernels::{BackendPreference, UmaDevice};
    use dubu_kv::PagedKvCache;
    use dubu_models::{ExecutionScratch, LoadOptions, TransformerModel};

    let n_layers = 4usize;
    let h = 256usize;
    let inter = 512usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let vocab = 64usize;

    let mut seed = 0x51a0_1530_u64;
    let gen_bytes = |s: &mut u64, n: usize, base: f32, scale: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = base + (((*s >> 33) as f32) / (u32::MAX as f32 / 2.0) - 0.5) * scale;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let mut gen_vec = |n: usize, scale: f32| gen_bytes(&mut seed, n, 0.0, scale);
    let mut norm_seed = 0x51a0_9999_u64;
    let mut gen_norm = |n: usize, base: f32| gen_bytes(&mut norm_seed, n, base, 0.1);

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "muse-glimmer");
    gw.add_u32("muse-glimmer.block_count", n_layers as u32);
    gw.add_u32("muse-glimmer.embedding_length", h as u32);
    gw.add_u32("muse-glimmer.feed_forward_length", inter as u32);
    gw.add_u32("muse-glimmer.attention.head_count", nh as u32);
    gw.add_u32("muse-glimmer.attention.head_count_kv", nkv as u32);
    gw.add_u32("muse-glimmer.attention.key_length", hd as u32);
    gw.add_u32("muse-glimmer.context_length", 128);
    gw.add_u32("muse-glimmer.attention.sliding_window", 4);
    gw.add_bool_array(
        "muse-glimmer.attention.sliding_window_pattern",
        &[true, true, true, false],
    );
    gw.add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
    gw.add_f32("muse-glimmer.rope.freq_base", 500_000.0);
    gw.add_f32("muse-glimmer.logit_scale", 0.19611613);
    gw.add_f32("muse-glimmer.final_logit_softcapping", 20.0);

    let mut blobs: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
    blobs.push((
        "token_embd.weight".into(),
        vec![h, vocab],
        GgmlType::F32,
        gen_vec(vocab * h, 0.2),
    ));
    blobs.push((
        "output_norm.weight".into(),
        vec![h],
        GgmlType::F32,
        gen_norm(h, 1.0),
    ));
    blobs.push((
        "output.weight".into(),
        vec![h, vocab],
        GgmlType::F32,
        gen_vec(vocab * h, 0.15),
    ));
    for l in 0..n_layers {
        let pfx = format!("blk.{l}");
        blobs.push((
            format!("{pfx}.attn_norm.weight"),
            vec![h],
            GgmlType::F32,
            gen_norm(h, 1.0),
        ));
        blobs.push((
            format!("{pfx}.attn_post_norm.weight"),
            vec![h],
            GgmlType::F32,
            gen_norm(h, 1.0),
        ));
        blobs.push((
            format!("{pfx}.attn_q_norm.weight"),
            vec![hd],
            GgmlType::F32,
            gen_norm(hd, 3.87),
        ));
        blobs.push((
            format!("{pfx}.attn_k_norm.weight"),
            vec![hd],
            GgmlType::F32,
            gen_norm(hd, 1.0),
        ));
        blobs.push((
            format!("{pfx}.attn_q.weight"),
            vec![h, q_dim],
            GgmlType::F32,
            gen_vec(q_dim * h, 0.12),
        ));
        blobs.push((
            format!("{pfx}.attn_k.weight"),
            vec![h, kv_dim],
            GgmlType::F32,
            gen_vec(kv_dim * h, 0.12),
        ));
        blobs.push((
            format!("{pfx}.attn_v.weight"),
            vec![h, kv_dim],
            GgmlType::F32,
            gen_vec(kv_dim * h, 0.12),
        ));
        blobs.push((
            format!("{pfx}.attn_gate.weight"),
            vec![h, q_dim],
            GgmlType::F32,
            gen_vec(q_dim * h, 0.12),
        ));
        blobs.push((
            format!("{pfx}.attn_output.weight"),
            vec![q_dim, h],
            GgmlType::F32,
            gen_vec(h * q_dim, 0.12),
        ));
        blobs.push((
            format!("{pfx}.ffn_norm.weight"),
            vec![h],
            GgmlType::F32,
            gen_norm(h, 1.0),
        ));
        blobs.push((
            format!("{pfx}.ffn_post_norm.weight"),
            vec![h],
            GgmlType::F32,
            gen_norm(h, 1.0),
        ));
        blobs.push((
            format!("{pfx}.ffn_gate.weight"),
            vec![h, inter],
            GgmlType::F32,
            gen_vec(inter * h, 0.1),
        ));
        blobs.push((
            format!("{pfx}.ffn_up.weight"),
            vec![h, inter],
            GgmlType::F32,
            gen_vec(inter * h, 0.1),
        ));
        blobs.push((
            format!("{pfx}.ffn_down.weight"),
            vec![inter, h],
            GgmlType::F32,
            gen_vec(h * inter, 0.1),
        ));
    }

    let work_dir = std::env::temp_dir().join(format!("muse_glimmer_v3_e2e_{}", std::process::id()));
    let gguf_path = work_dir.join("muse-glimmer.gguf");
    let out_dir = work_dir.join("shards");
    std::fs::create_dir_all(&work_dir).unwrap();
    for (name, dims, gtype, bytes) in &blobs {
        gw.add_tensor(name, dims.clone(), *gtype, bytes);
    }
    gw.write_to(&gguf_path).unwrap();

    run_quantize(QuantizeArgs {
        input: gguf_path.clone(),
        imatrix: None,
        tp: 1,
        recipe: "budget".into(),
        output_dir: out_dir.clone(),
        threads: 0,
        analyze: false,
        budget_gb: None,
        workload: "general".into(),
        ctx: Some(64),
        batch: 1,
        d_over_n: None,
        block_ldlq: true,
        e2e_qp: false,
    })
    .unwrap();

    let sh0 = DubuShardFile::open(out_dir.join("model.dubu")).unwrap();
    assert!(sh0.tensor("blk.0.attn_gate.weight").is_ok());
    assert!(sh0.tensor("blk.3.attn_post_norm.weight").is_ok());

    let dev = UmaDevice::init(BackendPreference::Auto).expect("GPU device required");
    let gguf = GgufFile::open(&gguf_path).unwrap();
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let ref_kv_cfg = ref_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::Q8)
        .unwrap();
    let mut ref_kv = PagedKvCache::new(&dev, ref_kv_cfg).unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scr = ExecutionScratch::new(&dev, &ref_model.config, 8);

    let prompt = [1u32, 3, 5, 7, 11, 13];
    ref_model
        .forward_logits_gpu(&prompt, &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    let ref_logits = ref_model.read_logits(&ref_scr).unwrap()[..vocab].to_vec();

    let sh_model =
        TransformerModel::from_uma_shard_dist(dev.clone(), &sh0, &LoadOptions::default(), None)
            .unwrap();
    let sh_kv_cfg = sh_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::Q8)
        .unwrap();
    let mut sh_kv = PagedKvCache::new(&dev, sh_kv_cfg).unwrap();
    let mut sh_seq = sh_kv.new_sequence(&dev);
    let mut sh_scr = ExecutionScratch::new(&dev, &sh_model.config, 8);
    sh_model
        .forward_logits_gpu(&prompt, &mut sh_kv, &mut sh_seq, 0, &mut sh_scr)
        .unwrap();
    let sh_logits = sh_model.read_logits(&sh_scr).unwrap()[..vocab].to_vec();

    assert!(sh_logits.iter().all(|v| v.is_finite()));
    let mut dot = 0.0f64;
    let mut nr = 0.0f64;
    let mut ns = 0.0f64;
    for (a, b) in ref_logits.iter().zip(&sh_logits) {
        dot += (*a as f64) * (*b as f64);
        nr += (*a as f64) * (*a as f64);
        ns += (*b as f64) * (*b as f64);
    }
    let cos = dot / (nr.sqrt() * ns.sqrt()).max(1e-12);
    assert!(
        cos > 0.90,
        "MuseGlimmer budget shard vs GGUF cosine {cos:.5} too low"
    );
    let _ = std::fs::remove_dir_all(&work_dir);
}
