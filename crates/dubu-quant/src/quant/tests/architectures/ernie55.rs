use super::super::super::*;
use super::super::GUARD_TEST_LOCK;
use dubu_core::gguf::GgmlType;
use dubu_kv::kv::KvDType;

#[test]
fn ernie55_quantize_and_tp2_gpu_parity() {
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use dubu_core::gguf::GgufWriter;
    use dubu_dist::dist::inproc::create_inproc_world;
    use dubu_dist::dist::{CommBackend, ParallelMode, WireDType};
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_kv::kv::PagedKvCache;
    use dubu_models::models::{ExecutionScratch, LoadOptions, TransformerModel};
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

    run_quantize(QuantizeOptions {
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
        gsq: false,
        empirical: false,
        hessians: None,
        sensitivity: None,
        lora: None,
    })
    .unwrap();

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
                    let sh = dubu_core::core::ShardFile::open(shard_path).unwrap();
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
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use dubu_core::core::ShardFile;
    use dubu_core::gguf::{GgmlType, GgufWriter};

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

    run_quantize(QuantizeOptions {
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
        gsq: false,
        empirical: false,
        hessians: None,
        sensitivity: None,
        lora: None,
    })
    .unwrap();

    for rank in 0..2 {
        let shard = ShardFile::open(out_dir.join(format!("rank{rank}-of-2.dubu"))).unwrap();
        assert!(!shard.has_tensor("blk.0.attn_output_a.weight"));
        assert!(shard.has_tensor("blk.0.attn_output_a.0.weight"));
        assert!(shard.has_tensor("blk.0.attn_output_a.1.weight"));
        assert!(!shard.has_tensor("blk.0.attn_output_a.2.weight"));
    }
    let _ = std::fs::remove_dir_all(&work_dir);
}
