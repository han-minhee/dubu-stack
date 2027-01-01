use super::super::super::*;
use super::super::GUARD_TEST_LOCK;
use dubu_core::core::DType;

#[test]
fn hy4_flash_quantize_and_tp2_gpu_parity() {
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use dubu_core::gguf::{GgmlType, GgufWriter};
    use dubu_dist::dist::inproc::create_inproc_world;
    use dubu_dist::dist::{CommBackend, ParallelMode, WireDType};
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_kv::kv::{KvDType, PagedKvCache};
    use dubu_models::models::{ExecutionScratch, LoadOptions, TransformerModel};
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
            *bytes = dubu_core::core::quant::quantize_q8_0_row(&floats).unwrap();
            *gtype = GgmlType::Q8_0;
        }
    }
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

    use dubu_core::core::ShardFile;
    let sh0 = ShardFile::open(out_dir.join("rank0-of-2.dubu")).unwrap();
    let sh1 = ShardFile::open(out_dir.join("rank1-of-2.dubu")).unwrap();
    assert_eq!(
        sh0.tensor("blk.0.attn_k_b.weight").unwrap().dtype,
        DType::Q8_0
    );
    assert!(matches!(
        sh0.tensor("blk.1.ffn_gate_exps.weight").unwrap().dtype,
        DType::DQ3 | DType::DQ2 | DType::DQ4 | DType::Q8_0
    ));

    let dev = Device::init(BackendPreference::Auto).expect("GPU device required");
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
