use super::super::super::*;
use super::super::GUARD_TEST_LOCK;

#[test]
fn nemochonk_budget_quantize_tp2_parity() {
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use dubu_core::core::ShardFile;
    use dubu_core::gguf::{GgmlType, GgufWriter};
    use dubu_dist::dist::inproc::create_inproc_world;
    use dubu_dist::dist::{CommBackend, ParallelMode, WireDType};
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_kv::kv::{KvDType, PagedKvCache};
    use dubu_models::models::{ExecutionScratch, LoadOptions, TransformerModel};
    use std::sync::Arc;

    let mut seed = 0x5150_422Bu64;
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
    let dense_inter = 128usize;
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
    let vocab = 64usize;

    let mut gw = GgufWriter::new();
    gw.add_str("general.architecture", "nemochonk");
    gw.add_str("general.name", "nemochonk-flash-tp2-synthetic");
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
    gw.add_str("nemochonk.router_bias_space", "logit");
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
    gw.add_f32("nemochonk.ssm.decay_min", -20.0);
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
                (0..ssm_nh).map(|i| -0.4 - i as f32 * 0.2).collect(),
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
                gen_vec(n_exp, 0.2),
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
            let mut mxfp4_seed = 0x5150_422Bu64 ^ (l as u64 + 0x9E37_79B9);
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
            mxfp4_blobs.push((
                format!("{pfx}.ffn_up_exps.weight"),
                vec![latent, d_ff_exp, n_exp],
                GgmlType::MXFP4,
                mxfp4_raw(latent, d_ff_exp, &mut mxfp4_seed),
            ));
            mxfp4_blobs.push((
                format!("{pfx}.ffn_down_exps.weight"),
                vec![d_ff_exp, latent, n_exp],
                GgmlType::MXFP4,
                mxfp4_raw(d_ff_exp, latent, &mut mxfp4_seed),
            ));
        }
    }
    blobs.extend(mxfp4_blobs);

    let work_dir =
        std::env::temp_dir().join(format!("nemochonk_flash_tp2_e2e_{}", std::process::id()));
    let gguf_path = work_dir.join("nemochonk_flash.gguf");
    let out_dir = work_dir.join("shards");
    std::fs::create_dir_all(&work_dir).unwrap();
    for (name, dims, gtype, bytes) in &blobs {
        gw.add_tensor(name, dims.clone(), *gtype, bytes);
    }
    gw.write_to(&gguf_path).unwrap();

    run_quantize(QuantizeOptions {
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
        gsq: false,
        empirical: false,
        hessians: None,
        sensitivity: None,
        lora: None,
    })
    .unwrap();

    let sh0 = ShardFile::open(out_dir.join("rank0-of-2.dubu")).unwrap();
    let sh1 = ShardFile::open(out_dir.join("rank1-of-2.dubu")).unwrap();
    let h_local = ssm_nh / 2;
    let conv_local_len = h_local * (ssm_dk + ssm_r * (ssm_dk + ssm_dv)) * conv_k;
    for sh in [&sh0, &sh1] {
        assert_eq!(
            sh.tensor("token_embd.weight").unwrap().shape,
            vec![vocab / 2, h]
        );
        assert_eq!(
            sh.tensor("output.weight").unwrap().shape,
            vec![vocab / 2, h]
        );
        assert_eq!(
            sh.tensor("blk.0.ssm_a.weight").unwrap().shape,
            vec![h_local]
        );
        assert_eq!(sh.tensor("blk.0.ssm_dt.bias").unwrap().shape, vec![h_local]);
        assert_eq!(
            sh.tensor("blk.0.ssm_norm.weight").unwrap().shape,
            vec![h_local * ssm_dv]
        );
        assert_eq!(
            sh.tensor("blk.0.ssm_conv1d.weight").unwrap().shape,
            vec![conv_local_len]
        );
        assert_eq!(
            sh.tensor("blk.0.attn_k.weight").unwrap().shape,
            vec![ssm_r * h_local * ssm_dk, h]
        );
        assert_eq!(
            sh.tensor("blk.0.attn_v.weight").unwrap().shape,
            vec![ssm_r * h_local * ssm_dv, h]
        );
        assert_eq!(
            sh.tensor("blk.0.ssm_beta.weight").unwrap().shape,
            vec![ssm_r * h_local, h]
        );
        assert_eq!(
            sh.tensor("blk.2.attn_k.weight").unwrap().shape,
            vec![head_dim, h]
        );
        assert_eq!(
            sh.tensor("blk.2.attn_v.weight").unwrap().shape,
            vec![head_dim, h]
        );
        assert_eq!(
            sh.tensor("blk.2.ffn_up_exps.weight").unwrap().shape,
            vec![n_exp, d_ff_exp / 2, latent]
        );
        assert_eq!(
            sh.tensor("blk.2.ffn_down_exps.weight").unwrap().shape,
            vec![n_exp, latent, d_ff_exp / 2]
        );
    }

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
    let decode_toks = [4u32, 9u32];
    let mut ref_outputs = Vec::with_capacity(1 + decode_toks.len());
    ref_model
        .forward_logits_gpu(&prompt, &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    ref_outputs.push(ref_model.read_logits(&ref_scr).unwrap()[..vocab].to_vec());
    for (step, &tok) in decode_toks.iter().enumerate() {
        ref_model
            .forward_logits_gpu(
                &[tok],
                &mut ref_kv,
                &mut ref_seq,
                prompt.len() + step,
                &mut ref_scr,
            )
            .unwrap();
        ref_outputs.push(ref_model.read_logits(&ref_scr).unwrap()[..vocab].to_vec());
    }

    let comms = create_inproc_world(2, WireDType::F32);
    let mut rank_outputs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(2);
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
                        .kv_cache_config_dist(&dev.profile, 32, KvDType::Q8, m.dist.as_ref())
                        .unwrap();
                    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
                    let mut seq = kv.new_sequence(&dev);
                    let mut scr = ExecutionScratch::new(&dev, &m.config, 8);
                    let mut outs = Vec::with_capacity(1 + decode_toks.len());
                    m.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
                        .unwrap();
                    outs.push(m.read_logits(&scr).unwrap()[..vocab].to_vec());
                    for (step, &tok) in decode_toks.iter().enumerate() {
                        m.forward_logits_gpu(
                            &[tok],
                            &mut kv,
                            &mut seq,
                            prompt.len() + step,
                            &mut scr,
                        )
                        .unwrap();
                        outs.push(m.read_logits(&scr).unwrap()[..vocab].to_vec());
                    }
                    outs
                })
            })
            .collect();
        for handle in handles {
            rank_outputs.push(handle.join().unwrap());
        }
    });

    for (i, ref_vec) in ref_outputs.iter().enumerate() {
        let r0 = &rank_outputs[0][i];
        let r1 = &rank_outputs[1][i];
        let max_diff = r0
            .iter()
            .zip(r1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "NemoChonk Flash TP=2 step {i} rank0 vs rank1 diff={max_diff}"
        );
        let mut dot = 0.0f64;
        let mut nr = 0.0f64;
        let mut ns = 0.0f64;
        for (a, b) in ref_vec.iter().zip(r0) {
            dot += (*a as f64) * (*b as f64);
            nr += (*a as f64) * (*a as f64);
            ns += (*b as f64) * (*b as f64);
        }
        let cos = dot / (nr.sqrt() * ns.sqrt()).max(1e-12);
        assert!(
            cos > 0.90,
            "NemoChonk Flash budget TP=2 vs MXFP4 GGUF step {i} cosine {cos:.5} too low"
        );
    }
    let _ = std::fs::remove_dir_all(&work_dir);
}

#[test]
fn nemochonk_flash_422b_budget_plan_fits_profiles() {
    use dubu_models::models::config::NemoChonkConfig;
    use dubu_models::models::{FrontierConfig, ModelArch, ModelConfig};

    let n_layers = 52usize;
    let mqa_layers = [3usize, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48];
    let dense_layers = [0usize, 1, 50, 51];
    let no_ffn_layers = [2usize, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47];
    let is_gdp: Vec<bool> = (0..n_layers).map(|l| !mqa_layers.contains(&l)).collect();
    let layer_ffn_len: Vec<usize> = (0..n_layers)
        .map(|l| if dense_layers.contains(&l) { 22_528 } else { 0 })
        .collect();
    let layer_expert_ffn_len: Vec<usize> = (0..n_layers)
        .map(|l| {
            if dense_layers.contains(&l) || no_ffn_layers.contains(&l) {
                0
            } else {
                7_168
            }
        })
        .collect();

    let cfg = ModelConfig {
        arch: ModelArch::NemoChonk,
        n_layers,
        hidden_size: 5_632,
        intermediate_size: 22_528,
        expert_intermediate_size: 7_168,
        n_heads: 32,
        n_kv_heads: 1,
        head_dim: 256,
        vocab_size: 262_144,
        max_context_len: 1_048_576,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        rope_neox: false,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts: 512,
        n_experts_used: 10,
        frontier: FrontierConfig {
            expert_weights_scale: 3.16,
            expert_weights_norm: true,
            nemochonk: NemoChonkConfig {
                hc_mult: 3,
                is_gdp,
                layer_ffn_len,
                layer_expert_ffn_len,
                ssm_conv_kernel: 4,
                ssm_d_k: 128,
                ssm_n_heads: 40,
                ssm_d_v: 64,
                ssm_r_steps: 3,
                ssm_decay_min: -20.0,
                moe_latent_size: 1_536,
                router_scale: 3.16,
                router_norm: true,
                router_bias_on_logits: true,
                relu_sqr_limit: 16.0,
                indexer_n_heads: 8,
                indexer_head_dim: 128,
                indexer_top_k: 2_048,
                layer_norm_eps: 1e-6,
                mtp_layers: 0,
            },
            ..Default::default()
        },
    };

    for (label, tp, budget_gb) in [
        ("200gb-2node", 2usize, 100.0f64),
        ("180gb", 1, 180.0),
        ("400gb-4node", 4, 100.0),
        ("480gb", 1, 480.0),
    ] {
        let plan = build_model_budget_plan(
            &cfg,
            tp,
            budget_gb,
            WorkloadClass::General,
            32_768,
            1,
            None,
            None,
        )
        .unwrap();
        assert!(
            plan.fits,
            "{label} (tp={tp}, budget_gb={budget_gb}) failed to fit: weights_bytes={}, kv_bytes={}, scratch_bytes={}",
            plan.weights_bytes, plan.kv.bytes_per_node, plan.scratch_bytes
        );
        assert_eq!(
            plan.kv.dtype_name, "q8",
            "{label} expected q8 KV cache, got {}",
            plan.kv.dtype_name
        );
    }
}
