use super::super::super::*;
use super::super::GUARD_TEST_LOCK;
use dubu_core::core::DType;
use dubu_kv::kv::KvDType;
use serde_json::Value;
use std::fs::File;
use std::io::Write;

#[test]
fn fp8_block_dequant_non_multiple_of_128_rows() {
    let rows = 576usize;
    let cols = 256usize;
    let s_rows = 5usize; // ceil(576 / 128)
    let s_cols = 2usize; // ceil(256 / 128)
    // FP8 E4M3 byte 0x38 == 1.0f32
    let w_bytes = vec![0x38u8; rows * cols];
    let mut scales = vec![0.0f32; s_rows * s_cols];
    for sr in 0..s_rows {
        for sc in 0..s_cols {
            scales[sr * s_cols + sc] = (sr as f32 + 1.0) * (sc as f32 + 1.0);
        }
    }
    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    let w_meta = StTensorMeta {
        dtype: "F8_E4M3".into(),
        shape: vec![rows, cols],
        start: 0,
        end: w_bytes.len(),
    };
    let s_meta = StTensorMeta {
        dtype: "F32".into(),
        shape: vec![s_rows, s_cols],
        start: 0,
        end: s_bytes.len(),
    };
    let (r, c, out) =
        dequant_linear_bytes("test.kv_a", &w_meta, &w_bytes, Some(&(s_meta, s_bytes))).unwrap();
    assert_eq!((r, c), (rows, cols));
    for &(row, expected_sr) in &[
        (0usize, 0usize),
        (127, 0),
        (128, 1),
        (255, 1),
        (511, 3),
        (512, 4),
        (575, 4),
    ] {
        let v0 = out[row * cols];
        let v1 = out[row * cols + 128];
        let exp0 = (expected_sr + 1) as f32;
        let exp1 = (expected_sr + 1) as f32 * 2.0;
        assert!(
            (v0 - exp0).abs() < 1e-6,
            "row={row} col=0 got={v0} exp={exp0}"
        );
        assert!(
            (v1 - exp1).abs() < 1e-6,
            "row={row} col=128 got={v1} exp={exp1}"
        );
    }
}

#[test]
fn ling3_quantize_and_tp2_gpu_parity() {
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use dubu_core::core::ShardFile;
    use dubu_dist::dist::inproc::create_inproc_world;
    use dubu_dist::dist::{CommBackend, ParallelMode, WireDType};
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_kv::kv::PagedKvCache;
    use dubu_models::models::{ExecutionScratch, LoadOptions, TransformerModel};
    use std::sync::Arc;

    let n_layers = 3usize;
    let h = 64usize;
    let vocab = 64usize;
    let n_heads = 2usize;
    let kda_d = 32usize;
    let kda_ch = n_heads * kda_d;
    let kda_ck = 4usize;
    let q_lora = 32usize;
    let kv_lora = 64usize;
    let qk_nope = 32usize;
    let rope_dim = 32usize;
    let key_mla = qk_nope + rope_dim;
    let v_dim = 32usize;
    let abs_dim = kv_lora + rope_dim;
    let idx_nh = 2usize;
    let idx_dim = 32usize;
    let ratio = 2usize;
    let dense_inter = 64usize;
    let n_exp = 4usize;
    let k_used = 2usize;
    let exp_inter = 64usize;
    let shexp_inter = 64usize;

    let mut s = 0x51A7_9921u64;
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
    struct StBuf {
        header: serde_json::Map<String, Value>,
        weight_map: serde_json::Map<String, Value>,
        data: Vec<u8>,
    }
    impl StBuf {
        fn raw(&mut self, name: &str, dtype: &str, shape: Vec<usize>, bytes: &[u8]) {
            let start = self.data.len();
            self.data.extend_from_slice(bytes);
            let end = self.data.len();
            self.header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
            self.weight_map.insert(
                name.to_owned(),
                serde_json::json!("model-00001-of-00001.safetensors"),
            );
        }
        fn bf16(&mut self, name: &str, shape: Vec<usize>, vals: &[f32]) {
            let bytes: Vec<u8> = vals
                .iter()
                .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                .collect();
            self.raw(name, "BF16", shape, &bytes);
        }
        fn f32(&mut self, name: &str, shape: Vec<usize>, vals: &[f32]) {
            let bytes: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();
            self.raw(name, "F32", shape, &bytes);
        }
        fn fp8_lin(&mut self, base: &str, rows: usize, cols: usize, vals: &[f32]) {
            let s_rows = rows.div_ceil(128);
            let s_cols = cols.div_ceil(128);
            let mut scales = vec![0.0f32; s_rows * s_cols];
            let mut q = vec![0u8; rows * cols];
            for sr in 0..s_rows {
                for sc in 0..s_cols {
                    let mut mx = 0.0f32;
                    for r in (sr * 128)..((sr + 1) * 128).min(rows) {
                        for c in (sc * 128)..((sc + 1) * 128).min(cols) {
                            mx = mx.max(vals[r * cols + c].abs());
                        }
                    }
                    let d = (mx / 448.0).max(1e-6);
                    scales[sr * s_cols + sc] = d;
                    for r in (sr * 128)..((sr + 1) * 128).min(rows) {
                        for c in (sc * 128)..((sc + 1) * 128).min(cols) {
                            q[r * cols + c] = {
                                let x = vals[r * cols + c] / d;
                                let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
                                let ax = x.abs();
                                if ax < 0.01 {
                                    sign
                                } else {
                                    let mut best_b = 0u8;
                                    let mut best_err = f32::INFINITY;
                                    for b in 1u8..127u8 {
                                        let err = (fp8_e4m3fn_to_f32(b) - ax).abs();
                                        if err < best_err {
                                            best_err = err;
                                            best_b = b;
                                        }
                                    }
                                    sign | best_b
                                }
                            };
                        }
                    }
                }
            }
            self.raw(&format!("{base}.weight"), "F8_E4M3", vec![rows, cols], &q);
            let s_bytes: Vec<u8> = scales.iter().flat_map(|&v| v.to_le_bytes()).collect();
            self.raw(
                &format!("{base}.weight_scale_inv"),
                "F32",
                vec![s_rows, s_cols],
                &s_bytes,
            );
        }
    }
    let mut stb = StBuf {
        header: serde_json::Map::new(),
        weight_map: serde_json::Map::new(),
        data: Vec::new(),
    };
    // Ignored vision tower tensors to ensure quantizer skips them cleanly.
    stb.bf16(
        "model.visual.patch_embed.weight",
        vec![4, 4],
        &gen_vec(&mut s, 16, 0.1),
    );
    stb.bf16("linear_proj.weight", vec![4, 4], &gen_vec(&mut s, 16, 0.1));

    stb.bf16(
        "model.word_embeddings.weight",
        vec![vocab, h],
        &gen_vec(&mut s, vocab * h, 0.15),
    );
    stb.bf16(
        "lm_head.weight",
        vec![vocab, h],
        &gen_vec(&mut s, vocab * h, 0.15),
    );
    stb.bf16("model.norm.weight", vec![h], &gen_norm(&mut s, h));

    for l in 0..n_layers {
        let lp = format!("model.layers.{l}");
        stb.bf16(
            &format!("{lp}.input_layernorm.weight"),
            vec![h],
            &gen_norm(&mut s, h),
        );
        stb.bf16(
            &format!("{lp}.post_attention_layernorm.weight"),
            vec![h],
            &gen_norm(&mut s, h),
        );
        if l < 2 {
            for p in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] {
                stb.fp8_lin(
                    &format!("{lp}.attention.{p}"),
                    kda_ch,
                    h,
                    &gen_vec(&mut s, kda_ch * h, 0.12),
                );
            }
            stb.fp8_lin(
                &format!("{lp}.attention.o_proj"),
                h,
                kda_ch,
                &gen_vec(&mut s, h * kda_ch, 0.12),
            );
            stb.bf16(
                &format!("{lp}.attention.b_proj.weight"),
                vec![n_heads, h],
                &gen_vec(&mut s, n_heads * h, 0.12),
            );
            for p in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                stb.bf16(
                    &format!("{lp}.attention.{p}.weight"),
                    vec![kda_ch, 1, kda_ck],
                    &gen_vec(&mut s, kda_ch * kda_ck, 0.2),
                );
            }
            stb.f32(
                &format!("{lp}.attention.A_log"),
                vec![n_heads],
                &gen_vec(&mut s, n_heads, 0.3),
            );
            stb.f32(
                &format!("{lp}.attention.dt_bias"),
                vec![kda_ch],
                &gen_vec(&mut s, kda_ch, 0.2),
            );
            stb.bf16(
                &format!("{lp}.attention.o_norm.weight"),
                vec![kda_d],
                &gen_norm(&mut s, kda_d),
            );
        } else {
            stb.fp8_lin(
                &format!("{lp}.attention.q_a_proj"),
                q_lora,
                h,
                &gen_vec(&mut s, q_lora * h, 0.12),
            );
            stb.bf16(
                &format!("{lp}.attention.q_a_layernorm.weight"),
                vec![q_lora],
                &gen_norm(&mut s, q_lora),
            );
            stb.fp8_lin(
                &format!("{lp}.attention.q_b_proj"),
                n_heads * key_mla,
                q_lora,
                &gen_vec(&mut s, n_heads * key_mla * q_lora, 0.12),
            );
            stb.fp8_lin(
                &format!("{lp}.attention.kv_a_proj_with_mqa"),
                abs_dim,
                h,
                &gen_vec(&mut s, abs_dim * h, 0.12),
            );
            stb.bf16(
                &format!("{lp}.attention.kv_a_layernorm.weight"),
                vec![kv_lora],
                &gen_norm(&mut s, kv_lora),
            );
            stb.bf16(
                &format!("{lp}.attention.w_kc"),
                vec![n_heads, qk_nope, kv_lora],
                &gen_vec(&mut s, n_heads * qk_nope * kv_lora, 0.12),
            );
            stb.bf16(
                &format!("{lp}.attention.w_vc"),
                vec![n_heads, kv_lora, v_dim],
                &gen_vec(&mut s, n_heads * kv_lora * v_dim, 0.12),
            );
            stb.bf16(
                &format!("{lp}.attention.g_proj.weight"),
                vec![n_heads, h],
                &gen_vec(&mut s, n_heads * h, 0.12),
            );
            stb.fp8_lin(
                &format!("{lp}.attention.dense"),
                h,
                n_heads * v_dim,
                &gen_vec(&mut s, h * n_heads * v_dim, 0.12),
            );
            stb.bf16(
                &format!("{lp}.attention.indexer.wq_b.weight"),
                vec![idx_nh * idx_dim, q_lora],
                &gen_vec(&mut s, idx_nh * idx_dim * q_lora, 0.12),
            );
            stb.bf16(
                &format!("{lp}.attention.indexer.wk.weight"),
                vec![idx_dim, h],
                &gen_vec(&mut s, idx_dim * h, 0.12),
            );
            stb.bf16(
                &format!("{lp}.attention.indexer.wk_gate.weight"),
                vec![idx_dim, h],
                &gen_vec(&mut s, idx_dim * h, 0.12),
            );
            stb.bf16(
                &format!("{lp}.attention.indexer.wk_gate_ape"),
                vec![ratio, idx_dim],
                &gen_vec(&mut s, ratio * idx_dim, 0.1),
            );
            stb.bf16(
                &format!("{lp}.attention.indexer.weights_proj.weight"),
                vec![idx_nh, h],
                &gen_vec(&mut s, idx_nh * h, 0.12),
            );
            stb.bf16(
                &format!("{lp}.attention.indexer.k_norm.weight"),
                vec![idx_dim],
                &gen_norm(&mut s, idx_dim),
            );
            stb.bf16(
                &format!("{lp}.attention.indexer.k_norm.bias"),
                vec![idx_dim],
                &gen_vec(&mut s, idx_dim, 0.05),
            );
        }

        if l == 0 {
            stb.fp8_lin(
                &format!("{lp}.mlp.gate_proj"),
                dense_inter,
                h,
                &gen_vec(&mut s, dense_inter * h, 0.12),
            );
            stb.fp8_lin(
                &format!("{lp}.mlp.up_proj"),
                dense_inter,
                h,
                &gen_vec(&mut s, dense_inter * h, 0.12),
            );
            stb.fp8_lin(
                &format!("{lp}.mlp.down_proj"),
                h,
                dense_inter,
                &gen_vec(&mut s, h * dense_inter, 0.12),
            );
        } else {
            stb.bf16(
                &format!("{lp}.mlp.gate.weight"),
                vec![n_exp, h],
                &gen_vec(&mut s, n_exp * h, 0.4),
            );
            stb.f32(
                &format!("{lp}.mlp.gate.expert_bias"),
                vec![n_exp],
                &gen_vec(&mut s, n_exp, 0.2),
            );
            stb.fp8_lin(
                &format!("{lp}.mlp.shared_experts.gate_proj"),
                shexp_inter,
                h,
                &gen_vec(&mut s, shexp_inter * h, 0.15),
            );
            stb.fp8_lin(
                &format!("{lp}.mlp.shared_experts.up_proj"),
                shexp_inter,
                h,
                &gen_vec(&mut s, shexp_inter * h, 0.15),
            );
            stb.fp8_lin(
                &format!("{lp}.mlp.shared_experts.down_proj"),
                h,
                shexp_inter,
                &gen_vec(&mut s, h * shexp_inter, 0.15),
            );
            for e in 0..n_exp {
                stb.fp8_lin(
                    &format!("{lp}.mlp.experts.{e}.gate_proj"),
                    exp_inter,
                    h,
                    &gen_vec(&mut s, exp_inter * h, 0.15),
                );
                stb.fp8_lin(
                    &format!("{lp}.mlp.experts.{e}.up_proj"),
                    exp_inter,
                    h,
                    &gen_vec(&mut s, exp_inter * h, 0.15),
                );
                stb.fp8_lin(
                    &format!("{lp}.mlp.experts.{e}.down_proj"),
                    h,
                    exp_inter,
                    &gen_vec(&mut s, h * exp_inter, 0.15),
                );
            }
        }
    }

    let work_dir = std::env::temp_dir().join(format!(
        "dubu_ling3_quant_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let hf_dir = work_dir.join("hf");
    let tp1_dir = work_dir.join("tp1");
    let tp2_dir = work_dir.join("tp2");
    std::fs::create_dir_all(&hf_dir).unwrap();
    std::fs::create_dir_all(&tp1_dir).unwrap();
    std::fs::create_dir_all(&tp2_dir).unwrap();

    let mut text_cfg = serde_json::Map::new();
    let cfg_entries: &[(&str, serde_json::Value)] = &[
        ("num_hidden_layers", serde_json::json!(n_layers)),
        ("hidden_size", serde_json::json!(h)),
        ("intermediate_size", serde_json::json!(dense_inter)),
        ("first_k_dense_replace", serde_json::json!(1)),
        ("max_position_embeddings", serde_json::json!(256)),
        ("moe_intermediate_size", serde_json::json!(exp_inter)),
        (
            "moe_shared_expert_intermediate_size",
            serde_json::json!(shexp_inter),
        ),
        ("num_shared_experts", serde_json::json!(1)),
        ("num_experts", serde_json::json!(n_exp)),
        ("num_experts_per_tok", serde_json::json!(k_used)),
        ("num_attention_heads", serde_json::json!(n_heads)),
        ("num_key_value_heads", serde_json::json!(n_heads)),
        ("q_lora_rank", serde_json::json!(q_lora)),
        ("kv_lora_rank", serde_json::json!(kv_lora)),
        ("qk_nope_head_dim", serde_json::json!(qk_nope)),
        ("qk_rope_head_dim", serde_json::json!(rope_dim)),
        ("v_head_dim", serde_json::json!(v_dim)),
        ("head_dim", serde_json::json!(kda_d)),
        ("vocab_size", serde_json::json!(vocab)),
        ("rms_norm_eps", serde_json::json!(1e-6)),
        ("rope_theta", serde_json::json!(10000.0)),
        ("layer_group_size", serde_json::json!([1, 1, 0])),
        ("short_conv_kernel_size", serde_json::json!(kda_ck)),
        ("kda_safe_gate", serde_json::json!(true)),
        ("kda_lower_bound", serde_json::json!(-5.0)),
        ("no_kda_lora", serde_json::json!(true)),
        ("routed_scaling_factor", serde_json::json!(2.5)),
        ("norm_topk_prob", serde_json::json!(true)),
        ("n_group", serde_json::json!(2)),
        ("topk_group", serde_json::json!(1)),
        (
            "expert_swiglu_limit_list",
            serde_json::json!([0.0, 10.0, 10.0]),
        ),
        (
            "share_expert_swiglu_limit_list",
            serde_json::json!([0.0, 10.0, 10.0]),
        ),
        ("index_n_heads", serde_json::json!(idx_nh)),
        ("index_head_dim", serde_json::json!(idx_dim)),
        ("index_topk", serde_json::json!(4)),
        ("index_compress_ratio", serde_json::json!(ratio)),
        ("index_weighted_pooling", serde_json::json!(true)),
        ("index_k_norm_eps", serde_json::json!(1e-6)),
        ("indexer_rope_interleave", serde_json::json!(true)),
    ];
    for (k, v) in cfg_entries {
        text_cfg.insert((*k).to_owned(), v.clone());
    }
    let cfg_json = serde_json::json!({
        "model_type": "bailing_moe_v3_vl",
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "tie_word_embeddings": false,
        "text_config": serde_json::Value::Object(text_cfg),
    });
    std::fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).unwrap(),
    )
    .unwrap();
    let hdr_bytes = serde_json::to_vec(&Value::Object(stb.header)).unwrap();
    let mut sf = File::create(hf_dir.join("model-00001-of-00001.safetensors")).unwrap();
    sf.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
        .unwrap();
    sf.write_all(&hdr_bytes).unwrap();
    sf.write_all(&stb.data).unwrap();
    std::fs::write(
        hf_dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({ "weight_map": stb.weight_map })).unwrap(),
    )
    .unwrap();

    for (tp, out_dir) in [(1usize, &tp1_dir), (2usize, &tp2_dir)] {
        run_quantize(QuantizeOptions {
            input: hf_dir.clone(),
            imatrix: None,
            tp,
            recipe: "budget".into(),
            output_dir: out_dir.clone(),
            threads: 0,
            analyze: false,
            budget_gb: Some(1.0),
            workload: "general".into(),
            ctx: Some(64),
            batch: 1,
            d_over_n: None,
            block_ldlq: false,
            e2e_qp: false,
            gsq: false,
            empirical: false,
            hessians: None,
            sensitivity: None,
            lora: None,
        })
        .unwrap();
    }

    let sh_tp1 = ShardFile::open(tp1_dir.join("model.dubu")).unwrap();
    assert_eq!(
        sh_tp1.tensor("blk.2.attn_k_b.weight").unwrap().dtype,
        DType::Q8_0
    );
    assert_eq!(
        sh_tp1.tensor("blk.2.attn_v_b.weight").unwrap().dtype,
        DType::Q8_0
    );
    assert_eq!(
        sh_tp1.tensor("blk.0.attn_b.weight").unwrap().dtype,
        DType::F32
    );
    assert_eq!(
        sh_tp1.tensor("blk.1.ffn_gate_inp.bias").unwrap().dtype,
        DType::F32
    );
    assert_eq!(
        sh_tp1.tensor("blk.2.attn_gate.weight").unwrap().dtype,
        DType::F32
    );
    assert!(!sh_tp1.has_tensor("model.visual.patch_embed.weight"));

    let sh_tp2_0 = ShardFile::open(tp2_dir.join("rank0-of-2.dubu")).unwrap();
    let sh_tp2_1 = ShardFile::open(tp2_dir.join("rank1-of-2.dubu")).unwrap();
    assert_eq!(
        sh_tp2_0.tensor("blk.1.ffn_gate_exps.weight").unwrap().shape,
        vec![n_exp, exp_inter / 2, h]
    );
    assert_eq!(
        sh_tp2_1.tensor("blk.1.ffn_down_exps.weight").unwrap().shape,
        vec![n_exp, h, exp_inter / 2]
    );
    assert_eq!(
        sh_tp2_0.tensor("blk.2.attn_k_b.weight").unwrap().shape,
        vec![(n_heads / 2) * kv_lora, qk_nope]
    );

    // TP=1 vs TP=2 GPU parity on prefill + decode (including sparse CSA path at total=6).
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let ref_model =
        TransformerModel::from_uma_shard_dist(dev.clone(), &sh_tp1, &LoadOptions::default(), None)
            .unwrap();
    let mut ref_kv = PagedKvCache::new(
        &dev,
        ref_model
            .config
            .kv_cache_config_dist(&dev.profile, 64, KvDType::F16, None)
            .unwrap(),
    )
    .unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scr = ExecutionScratch::new(&dev, &ref_model.config, 16);
    let prompt = [1u32, 3, 5, 2, 4];
    let dec_tok = 7u32;
    ref_kv
        .ensure_capacity(&dev, &mut ref_seq, prompt.len() + 4)
        .unwrap();
    ref_model
        .forward_logits_gpu(&prompt, &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    let ref_pre = ref_model.read_logits(&ref_scr).unwrap()[..vocab].to_vec();
    ref_model
        .forward_logits_gpu(
            &[dec_tok],
            &mut ref_kv,
            &mut ref_seq,
            prompt.len(),
            &mut ref_scr,
        )
        .unwrap();
    let ref_dec = ref_model.read_logits(&ref_scr).unwrap()[..vocab].to_vec();

    for wire in [WireDType::F32, WireDType::Bf16] {
        let tol = if wire == WireDType::F32 { 2e-2 } else { 5e-2 };
        let comms = create_inproc_world(2, wire);
        let shards = [&sh_tp2_0, &sh_tp2_1];
        let results = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..2)
                .map(|r| {
                    let comm: Arc<dyn CommBackend> = comms[r].clone();
                    let d = dev.clone();
                    let sh = shards[r];
                    sc.spawn(move || {
                        let m = TransformerModel::from_uma_shard_dist(
                            d.clone(),
                            sh,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::TensorParallel, None)),
                        )
                        .unwrap();
                        let mut kv = PagedKvCache::new(
                            &d,
                            m.config
                                .kv_cache_config_dist(&d.profile, 64, KvDType::F16, m.dist.as_ref())
                                .unwrap(),
                        )
                        .unwrap();
                        let mut seq = kv.new_sequence(&d);
                        let mut scr = ExecutionScratch::new(&d, &m.config, 16);
                        kv.ensure_capacity(&d, &mut seq, prompt.len() + 4).unwrap();
                        m.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let pre = m.read_logits(&scr).unwrap()[..vocab].to_vec();
                        m.forward_logits_gpu(&[dec_tok], &mut kv, &mut seq, prompt.len(), &mut scr)
                            .unwrap();
                        let dec = m.read_logits(&scr).unwrap()[..vocab].to_vec();
                        (pre, dec)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        for (rank, (pre, dec)) in results.iter().enumerate() {
            let mp = pre
                .iter()
                .zip(&ref_pre)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let md = dec
                .iter()
                .zip(&ref_dec)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                mp < tol,
                "ling3 tp2 {wire:?} rank{rank} prefill max diff {mp}"
            );
            assert!(
                md < tol,
                "ling3 tp2 {wire:?} rank{rank} decode max diff {md}"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&work_dir);
}
