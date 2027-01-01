use super::super::super::*;
use super::super::GUARD_TEST_LOCK;
use dubu_core::core::DType;

#[test]
fn nemochonk_budget_quantize_parity() {
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use dubu_core::core::ShardFile;
    use dubu_core::gguf::{GgmlType, GgufWriter};
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_kv::kv::{KvDType, PagedKvCache};
    use dubu_models::models::{ExecutionScratch, LoadOptions, TransformerModel};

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

    run_quantize(QuantizeOptions {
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
        gsq: false,
        empirical: false,
        hessians: None,
        sensitivity: None,
        lora: None,
    })
    .unwrap();

    let sh0 = ShardFile::open(out_dir.join("model.dubu")).unwrap();
    assert!(matches!(
        sh0.tensor("blk.2.ffn_up_exps.weight").unwrap().dtype,
        DType::DQ3 | DType::DQ2 | DType::DQ4 | DType::Q8_0
    ));

    let dev = Device::init(BackendPreference::Auto).expect("GPU device required");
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
