use super::super::*;
use crate::core::DType;
use crate::gguf::GgmlType;
use crate::kv::KvDType;
use serde_json::Value;
use std::fs::File;
use std::io::Write;
use std::path::Path;

#[test]
fn ernie55_quantize_and_tp2_gpu_parity() {
    use crate::dist::inproc::create_inproc_world;
    use crate::dist::{CommBackend, ParallelMode, WireDType};
    use crate::gguf::GgufWriter;
    use crate::kernels::{BackendPreference, Device};
    use crate::kv::PagedKvCache;
    use crate::models::{ExecutionScratch, LoadOptions, TransformerModel};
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
                    let sh = crate::core::ShardFile::open(shard_path).unwrap();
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
    use crate::core::ShardFile;
    use crate::gguf::{GgmlType, GgufWriter};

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

#[test]
fn deepseek41_hf_quantize_tp2_shard_and_forward_parity() {
    use crate::core::{ShardFile, SsdOffloadConfig, SsdOffloadMode};
    use crate::dist::{CommBackend, ParallelMode, WireDType, inproc::create_inproc_world};
    use crate::kernels::{BackendPreference, Device};
    use crate::kv::{KvDType, PagedKvCache};
    use crate::models::{ExecutionScratch, LoadOptions, TransformerModel};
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
        run_quantize(QuantizeOptions {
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
            gsq: false,
            empirical: false,
            hessians: None,
            sensitivity: None,
            lora: None,
        })
        .unwrap();
    }

    let r0_tp1 = ShardFile::open(tp1_dir.join("model.dubu")).unwrap();
    assert!(!r0_tp1.has_tensor("vision.blocks.0.attn.wo.weight"));
    assert!(!r0_tp1.has_tensor("mtp.0.norm.weight"));
    assert!(tp1_dir.join("engram.dubu").is_file());
    assert!(tp2_dir.join("engram.dubu").is_file());

    let dev = Device::init(BackendPreference::Auto).expect("GPU device required");
    let load_opts_ssd = LoadOptions {
        ssd_offload: SsdOffloadConfig {
            mode: SsdOffloadMode::Always,
            ..Default::default()
        },
        ..Default::default()
    };
    let load_opts_mmap = LoadOptions {
        ssd_offload: SsdOffloadConfig {
            mode: SsdOffloadMode::Off,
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
                    let sh = ShardFile::open(shard_path).unwrap();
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
fn hy4_flash_quantize_and_tp2_gpu_parity() {
    use crate::dist::inproc::create_inproc_world;
    use crate::dist::{CommBackend, ParallelMode, WireDType};
    use crate::gguf::{GgmlType, GgufWriter};
    use crate::kernels::{BackendPreference, Device};
    use crate::kv::{KvDType, PagedKvCache};
    use crate::models::{ExecutionScratch, LoadOptions, TransformerModel};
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
            *bytes = crate::core::quant::quantize_q8_0_row(&floats).unwrap();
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

    use crate::core::ShardFile;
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

#[test]
fn hy4_1_flash_hf_int4_quantize_tp1_tp2_and_engram_sidecar() {
    use crate::core::ShardFile;

    let h = 64usize;
    let vocab = 64usize;
    let n_layers = 2usize;
    let sparse_nh = 4usize;
    let swa_nh = 8usize;
    let hc = 4usize;
    let q_lora = 32usize;
    let kv_lora = 128usize; // divisible by 128 for INT4 group scale and 32 for Q8_0
    let qk_nope = 64usize; // divisible by 32 for Q8_0 attn_k_b
    let rope_dim = 32usize;
    let v_mla = 64usize;
    let idx_h = 2usize;
    let idx_d = 64usize;
    let kpool = 4usize;
    let dense_inter = 64usize;
    let latent = 128usize;
    let d_ff_exp = 128usize;
    let n_exp = 2usize;
    let k_used = 1usize;
    let shexp_inter = 64usize;
    let eg_ngram = 3usize;
    let eg_heads = 2usize;
    let eg_cols = (eg_ngram - 1) * eg_heads; // 4
    let eg_dim = 32usize; // divisible by 32 -> Q8_0 engram.dubu
    let eg_rows = 16usize;

    let make_bf16 = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect()
    };
    let make_f32 =
        |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|&v| v.to_le_bytes()).collect() };
    // 0x38 in F8_E4M3 is +1.0 (sign=0, exp=7, mant=0).
    let make_fp8_const = |r: usize, c: usize, code: u8, scale: f32| -> (Vec<u8>, Vec<u8>) {
        let sr = r.div_ceil(128);
        let sc = c.div_ceil(128);
        (vec![code; r * c], make_bf16(&vec![scale; sr * sc]))
    };
    // Pack symmetric uint4 nibbles (n - 8) into little-endian I32 (8 nibbles per I32).
    let pack_int4 = |r: usize,
                     c: usize,
                     nibble_fn: &dyn Fn(usize, usize) -> u8,
                     scale: f32|
     -> (Vec<u8>, Vec<u8>) {
        assert!(c.is_multiple_of(8));
        let packed_c = c / 8;
        let mut p_bytes = Vec::with_capacity(r * packed_c * 4);
        for row in 0..r {
            for pc in 0..packed_c {
                let mut word = 0u32;
                for lane in 0..8 {
                    let nib = nibble_fn(row, pc * 8 + lane) & 0x0f;
                    word |= (nib as u32) << (lane * 4);
                }
                p_bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
        let s_cols = c.div_ceil(128);
        let s_bytes = make_bf16(&vec![scale; r * s_cols]);
        (p_bytes, s_bytes)
    };
    let write_safetensors = |path: &Path, items: &[(String, &'static str, Vec<usize>, Vec<u8>)]| {
        let mut off = 0usize;
        let mut hdr = serde_json::Map::new();
        for (name, dtype, shape, data) in items {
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
        for (_, _, _, data) in items {
            f.write_all(data).unwrap();
        }
    };

    let build_hf_dir = |dir: &Path, use_int4_experts: bool| {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push = |name: String, dt: &'static str, shape: Vec<usize>, data: Vec<u8>| {
            tensors.push((name, dt, shape, data));
        };

        // Ignored multimodal + drafter tensors
        push(
            "vit.blocks.0.attn.qkv.weight".into(),
            "BF16",
            vec![4, 4],
            make_bf16(&[0.1; 16]),
        );
        push(
            "model.dfly_layers.0.norm.weight".into(),
            "BF16",
            vec![4],
            make_bf16(&[1.0; 4]),
        );

        push(
            "model.embed_tokens.weight".into(),
            "BF16",
            vec![vocab, h],
            make_bf16(&vec![0.05; vocab * h]),
        );
        push(
            "lm_head.weight".into(),
            "BF16",
            vec![vocab, h],
            make_bf16(&vec![0.05; vocab * h]),
        );
        push(
            "model.norm.weight".into(),
            "BF16",
            vec![h],
            make_bf16(&vec![1.25; h]),
        );
        push(
            "model.hc_head.hc_head_fn".into(),
            "F32",
            vec![hc * h, hc],
            make_f32(&vec![0.02; hc * h * hc]),
        );
        push(
            "model.hc_head.hc_head_base".into(),
            "F32",
            vec![hc],
            make_f32(&vec![0.1; hc]),
        );
        push(
            "model.hc_head.hc_head_scale".into(),
            "F32",
            vec![1],
            make_f32(&[0.5]),
        );

        for l in 0..n_layers {
            let lp = format!("model.layers.{l}");
            let nh = if l == 0 { sparse_nh } else { swa_nh };
            for sub in ["hc_attn_layer.hc_pre", "hc_mlp_layer.hc_pre"] {
                push(
                    format!("{lp}.{sub}.hc_fn"),
                    "F32",
                    vec![hc * h, 2 * hc],
                    make_f32(&vec![0.01; hc * h * 2 * hc]),
                );
                push(
                    format!("{lp}.{sub}.hc_base"),
                    "F32",
                    vec![2 * hc],
                    make_f32(&vec![0.1; 2 * hc]),
                );
                push(
                    format!("{lp}.{sub}.hc_scale"),
                    "F32",
                    vec![2],
                    make_f32(&[0.5, 0.5]),
                );
            }
            // Norm centered at 1.5 to verify NO Gemma +1.0 offset is applied.
            push(
                format!("{lp}.input_layernorm.weight"),
                "BF16",
                vec![h],
                make_bf16(&vec![1.5; h]),
            );
            push(
                format!("{lp}.post_attention_layernorm.weight"),
                "BF16",
                vec![h],
                make_bf16(&vec![1.5; h]),
            );
            push(
                format!("{lp}.self_attn.learnable_sink_param"),
                "F32",
                vec![nh],
                make_f32(&vec![0.2; nh]),
            );
            push(
                format!("{lp}.self_attn.q_a_layernorm.weight"),
                "BF16",
                vec![q_lora],
                make_bf16(&vec![1.0; q_lora]),
            );
            push(
                format!("{lp}.self_attn.kv_a_layernorm.weight"),
                "BF16",
                vec![kv_lora],
                make_bf16(&vec![0.5; kv_lora]),
            );
            push(
                format!("{lp}.self_attn.post_proj_norm.weight"),
                "BF16",
                vec![h],
                make_bf16(&vec![1.0; h]),
            );

            if l == 0 {
                // Layer 0 uses BF16 attention + distinct kv_b_proj to test transpose vs non-transpose.
                push(
                    format!("{lp}.self_attn.q_a_proj.weight"),
                    "BF16",
                    vec![q_lora, h],
                    make_bf16(&vec![0.02; q_lora * h]),
                );
                push(
                    format!("{lp}.self_attn.q_b_proj.weight"),
                    "BF16",
                    vec![nh * (qk_nope + rope_dim), q_lora],
                    make_bf16(&vec![0.02; nh * (qk_nope + rope_dim) * q_lora]),
                );
                push(
                    format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"),
                    "BF16",
                    vec![kv_lora + rope_dim, h],
                    make_bf16(&vec![0.02; (kv_lora + rope_dim) * h]),
                );
                push(
                    format!("{lp}.self_attn.o_proj.weight"),
                    "BF16",
                    vec![h, nh * v_mla],
                    make_bf16(&vec![0.02; h * nh * v_mla]),
                );
                push(
                    format!("{lp}.self_attn.linear_gate.weight"),
                    "BF16",
                    vec![nh * v_mla, h],
                    make_bf16(&vec![0.02; nh * v_mla * h]),
                );
                let mut kvb = vec![0.0f32; nh * (qk_nope + v_mla) * kv_lora];
                for hd in 0..nh {
                    for j in 0..qk_nope {
                        for k in 0..kv_lora {
                            kvb[(hd * (qk_nope + v_mla) + j) * kv_lora + k] =
                                if j == 1 && k == 2 { 0.5 } else { 0.0 };
                        }
                    }
                    for j in 0..v_mla {
                        for k in 0..kv_lora {
                            kvb[(hd * (qk_nope + v_mla) + qk_nope + j) * kv_lora + k] =
                                if j == 3 && k == 4 { 0.25 } else { 0.0 };
                        }
                    }
                }
                push(
                    format!("{lp}.self_attn.kv_b_proj.weight"),
                    "BF16",
                    vec![nh * (qk_nope + v_mla), kv_lora],
                    make_bf16(&kvb),
                );

                // Compressed indexer (sparse layer 0)
                let ip = format!("{lp}.self_attn.compressed_indexer");
                push(
                    format!("{ip}.token_key_projection.weight"),
                    "BF16",
                    vec![idx_d, h],
                    make_bf16(&vec![0.02; idx_d * h]),
                );
                push(
                    format!("{ip}.key_value_projection.weight"),
                    "BF16",
                    vec![idx_d, idx_d],
                    make_bf16(&vec![0.02; idx_d * idx_d]),
                );
                push(
                    format!("{ip}.key_gate_projection.weight"),
                    "BF16",
                    vec![idx_d, idx_d],
                    make_bf16(&vec![0.02; idx_d * idx_d]),
                );
                push(
                    format!("{ip}.query_projection.weight"),
                    "BF16",
                    vec![idx_h * idx_d, q_lora],
                    make_bf16(&vec![0.02; idx_h * idx_d * q_lora]),
                );
                push(
                    format!("{ip}.head_weight_projection.weight"),
                    "BF16",
                    vec![idx_h, h],
                    make_bf16(&vec![0.02; idx_h * h]),
                );
                push(
                    format!("{ip}.token_key_norm.weight"),
                    "BF16",
                    vec![idx_d],
                    make_bf16(&vec![1.0; idx_d]),
                );
                push(
                    format!("{ip}.key_norm.weight"),
                    "BF16",
                    vec![idx_d],
                    make_bf16(&vec![1.0; idx_d]),
                );
                push(
                    format!("{ip}.intra_group_ape"),
                    "F32",
                    vec![kpool, idx_d],
                    make_f32(&vec![0.01; kpool * idx_d]),
                );

                // Dense lead FFN
                push(
                    format!("{lp}.mlp.gate_proj.weight"),
                    "BF16",
                    vec![dense_inter, h],
                    make_bf16(&vec![0.02; dense_inter * h]),
                );
                push(
                    format!("{lp}.mlp.up_proj.weight"),
                    "BF16",
                    vec![dense_inter, h],
                    make_bf16(&vec![0.02; dense_inter * h]),
                );
                push(
                    format!("{lp}.mlp.down_proj.weight"),
                    "BF16",
                    vec![h, dense_inter],
                    make_bf16(&vec![0.02; h * dense_inter]),
                );
                push(
                    format!("{lp}.mlp.post_fc2_norm.weight"),
                    "BF16",
                    vec![h],
                    make_bf16(&vec![1.0; h]),
                );
            } else {
                // Layer 1 uses FP8 F8_E4M3 + BF16 block-128 weight_scale for attention projections.
                for (sub, r, c) in [
                    ("self_attn.q_a_proj", q_lora, h),
                    ("self_attn.q_b_proj", nh * (qk_nope + rope_dim), q_lora),
                    ("self_attn.kv_a_proj_with_mqa", kv_lora + rope_dim, h),
                    ("self_attn.kv_b_proj", nh * (qk_nope + v_mla), kv_lora),
                    ("self_attn.o_proj", h, nh * v_mla),
                    ("self_attn.linear_gate", nh * v_mla, h),
                ] {
                    // code=0x38 (1.0), scale=0.5 -> analytical value 0.5
                    let (w, s) = make_fp8_const(r, c, 0x38, 0.5);
                    push(format!("{lp}.{sub}.weight"), "F8_E4M3", vec![r, c], w);
                    push(
                        format!("{lp}.{sub}.weight_scale"),
                        "BF16",
                        vec![r.div_ceil(128), c.div_ceil(128)],
                        s,
                    );
                }

                // Engram on layer 1 (1-based layer_id = 2)
                let eg_in = eg_cols * eg_dim;
                for s in 0..hc {
                    push(
                        format!("{lp}.engram_layer.key_projs.{s}.weight"),
                        "BF16",
                        vec![h, eg_in],
                        make_bf16(&vec![0.01; h * eg_in]),
                    );
                    push(
                        format!("{lp}.engram_layer.key_projs.{s}.bias"),
                        "F32",
                        vec![h],
                        make_f32(&vec![0.0; h]),
                    );
                    push(
                        format!("{lp}.engram_layer.norm_query.{s}.weight"),
                        "BF16",
                        vec![h],
                        make_bf16(&vec![2.0; h]),
                    );
                    push(
                        format!("{lp}.engram_layer.norm_key.{s}.weight"),
                        "BF16",
                        vec![h],
                        make_bf16(&vec![0.25; h]),
                    );
                    push(
                        format!("{lp}.engram_layer.unified_per_hc_scales.{s}"),
                        "F32",
                        vec![h],
                        make_f32(&vec![0.5; h]),
                    );
                }
                push(
                    format!("{lp}.engram_layer.value_proj.weight"),
                    "BF16",
                    vec![h, eg_in],
                    make_bf16(&vec![0.01; h * eg_in]),
                );
                push(
                    format!("{lp}.engram_layer.value_proj.bias"),
                    "F32",
                    vec![h],
                    make_f32(&vec![0.0; h]),
                );
                for c in 0..eg_cols {
                    push(
                        format!("{lp}.engram_layer.lookup_per_head_norms.{c}.weight"),
                        "BF16",
                        vec![eg_dim],
                        make_bf16(&vec![1.0; eg_dim]),
                    );
                }
                push(
                    format!("{lp}.engram_layer.unified_pre_gamma"),
                    "F32",
                    vec![h],
                    make_f32(&vec![1.0; h]),
                );
                let lt: Vec<i32> = (0..vocab as i32).map(|i| i % 8).collect();
                push(
                    format!("{lp}.engram_layer.lookup_table"),
                    "I32",
                    vec![vocab],
                    lt.iter().flat_map(|v| v.to_le_bytes()).collect(),
                );
                push(
                    format!("{lp}.engram_layer.multi_head_embedding.embedding.weight"),
                    "BF16",
                    vec![eg_rows, eg_dim],
                    make_bf16(&vec![0.25; eg_rows * eg_dim]),
                );

                // LatentMoE router + shared + routed experts
                push(
                    format!("{lp}.mlp.gate.weight"),
                    "F32",
                    vec![n_exp, h],
                    make_f32(&vec![0.02; n_exp * h]),
                );
                push(
                    format!("{lp}.mlp.gate.e_score_correction_bias"),
                    "F32",
                    vec![n_exp],
                    make_f32(&[0.1, -0.1]),
                );
                push(
                    format!("{lp}.mlp.routed_expert_down_proj.weight"),
                    "BF16",
                    vec![latent, h],
                    make_bf16(&vec![0.02; latent * h]),
                );
                push(
                    format!("{lp}.mlp.routed_expert_up_proj.weight"),
                    "BF16",
                    vec![h, latent],
                    make_bf16(&vec![0.02; h * latent]),
                );
                push(
                    format!("{lp}.mlp.shared_experts.gate_proj.weight"),
                    "BF16",
                    vec![shexp_inter, h],
                    make_bf16(&vec![0.02; shexp_inter * h]),
                );
                push(
                    format!("{lp}.mlp.shared_experts.up_proj.weight"),
                    "BF16",
                    vec![shexp_inter, h],
                    make_bf16(&vec![0.02; shexp_inter * h]),
                );
                push(
                    format!("{lp}.mlp.shared_experts.down_proj.weight"),
                    "BF16",
                    vec![h, shexp_inter],
                    make_bf16(&vec![0.02; h * shexp_inter]),
                );
                push(
                    format!("{lp}.mlp.combine_output_norm.weight"),
                    "BF16",
                    vec![h],
                    make_bf16(&vec![1.0; h]),
                );

                if use_int4_experts {
                    // gate_up: nibble 9 -> +1, scale 0.25 -> +0.25; down: nibble 6 -> -2, scale 0.25 -> -0.5
                    let (gu_p, gu_s) = pack_int4(n_exp * 2 * d_ff_exp, latent, &|_, _| 9, 0.25);
                    push(
                        format!("{lp}.mlp.experts.gate_up_proj_packed"),
                        "I32",
                        vec![n_exp, 2 * d_ff_exp, latent / 8],
                        gu_p,
                    );
                    push(
                        format!("{lp}.mlp.experts.gate_up_proj_scale"),
                        "BF16",
                        vec![n_exp, 2 * d_ff_exp, latent / 128],
                        gu_s,
                    );
                    let (dn_p, dn_s) = pack_int4(n_exp * latent, d_ff_exp, &|_, _| 6, 0.25);
                    push(
                        format!("{lp}.mlp.experts.down_proj_packed"),
                        "I32",
                        vec![n_exp, latent, d_ff_exp / 8],
                        dn_p,
                    );
                    push(
                        format!("{lp}.mlp.experts.down_proj_scale"),
                        "BF16",
                        vec![n_exp, latent, d_ff_exp / 128],
                        dn_s,
                    );
                } else {
                    push(
                        format!("{lp}.mlp.experts.gate_up_proj"),
                        "BF16",
                        vec![n_exp, 2 * d_ff_exp, latent],
                        make_bf16(&vec![0.25; n_exp * 2 * d_ff_exp * latent]),
                    );
                    push(
                        format!("{lp}.mlp.experts.down_proj"),
                        "BF16",
                        vec![n_exp, latent, d_ff_exp],
                        make_bf16(&vec![-0.5; n_exp * latent * d_ff_exp]),
                    );
                }
            }
        }

        let mut wm = serde_json::Map::new();
        for (name, _, _, _) in &tensors {
            wm.insert(
                name.clone(),
                Value::String("model-00001-of-00001.safetensors".into()),
            );
        }
        write_safetensors(&dir.join("model-00001-of-00001.safetensors"), &tensors);
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&serde_json::json!({ "weight_map": wm })).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "architectures": ["HYV4FlashForConditionalGeneration"],
                "model_type": "hy_v4_flash",
                "text_config": {
                    "num_hidden_layers": n_layers,
                    "hidden_size": h,
                    "intermediate_size": dense_inter,
                    "moe_intermediate_size": d_ff_exp,
                    "routed_expert_hidden_size": latent,
                    "num_attention_heads": sparse_nh,
                    "swa_num_attention_heads": swa_nh,
                    "q_lora_rank": q_lora,
                    "kv_lora_rank": kv_lora,
                    "qk_nope_head_dim": qk_nope,
                    "qk_rope_head_dim": rope_dim,
                    "v_head_dim": v_mla,
                    "vocab_size": vocab,
                    "rms_norm_eps": 1e-5,
                    "hc_mult": hc,
                    "swa_pattern": [0, 1],
                    "mlp_layer_types": ["dense", "moe"],
                    "n_routed_experts": n_exp,
                    "num_experts_per_tok": k_used,
                    "n_shared_experts": 1,
                    "index_n_heads": idx_h,
                    "index_head_dim": idx_d,
                    "index_topk": 4,
                    "compressed_indexer_compress_ratio": kpool,
                    "sliding_window": 16,
                    "rope_parameters": {
                        "deepseek_sparse_attention": { "rope_theta": 10000000.0 },
                        "sliding_attention": { "rope_theta": 10000.0 }
                    },
                    "engram_layer_ids": [2],
                    "engram_max_ngram_size": eg_ngram,
                    "engram_n_head_per_ngram": eg_heads,
                    "engram_n_embed_per_ngram": eg_heads * eg_dim,
                    "engram_pad_id": vocab - 1,
                    "engram_seed": 0,
                    "engram_layer_head_vocab_sizes": {
                        "2": [[4, 4], [4, 4]]
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
    };

    let work_dir = std::env::temp_dir().join(format!(
        "hy4_1_flash_hf_quant_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let hf_int4 = work_dir.join("hf_int4");
    let hf_bf16 = work_dir.join("hf_bf16");
    let tp1_dir = work_dir.join("tp1");
    let tp2_dir = work_dir.join("tp2");
    let bf16_dir = work_dir.join("bf16_tp1");

    build_hf_dir(&hf_int4, true);
    build_hf_dir(&hf_bf16, false);

    // Direct analytical verification of INT4 unpack + FP8 BF16-scale dequant.
    {
        let (p_bytes, s_bytes) = pack_int4(2, 128, &|r, _| if r == 0 { 9 } else { 6 }, 0.25);
        let unpacked =
            encode::unpack_int4_i32_matrix(&p_bytes, 2, 16, "BF16", &s_bytes, 1).unwrap();
        assert!((unpacked[0] - 0.25).abs() < 1e-6);
        assert!((unpacked[128] - (-0.5)).abs() < 1e-6);

        let (fp8_w, fp8_s) = make_fp8_const(4, 128, 0x38, 0.5);
        let w_meta = StTensorMeta {
            dtype: "F8_E4M3".into(),
            shape: vec![4, 128],
            start: 0,
            end: fp8_w.len(),
        };
        let s_meta = StTensorMeta {
            dtype: "BF16".into(),
            shape: vec![1, 1],
            start: 0,
            end: fp8_s.len(),
        };
        let (_, _, deq) =
            encode::dequant_linear_bytes("t", &w_meta, &fp8_w, Some(&(s_meta, fp8_s))).unwrap();
        assert!((deq[0] - 0.5).abs() < 1e-6);
        assert!((deq[deq.len() - 1] - 0.5).abs() < 1e-6);
    }

    for (input, tp, out) in [
        (&hf_int4, 1usize, &tp1_dir),
        (&hf_int4, 2usize, &tp2_dir),
        (&hf_bf16, 1usize, &bf16_dir),
    ] {
        run_quantize(QuantizeOptions {
            input: input.clone(),
            imatrix: None,
            tp,
            recipe: "budget".into(),
            output_dir: out.clone(),
            threads: 0,
            analyze: false,
            budget_gb: None,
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
    let eg_tp1 = ShardFile::open(tp1_dir.join("engram.dubu")).unwrap();
    let sh_tp2_0 = ShardFile::open(tp2_dir.join("rank0-of-2.dubu")).unwrap();
    let sh_tp2_1 = ShardFile::open(tp2_dir.join("rank1-of-2.dubu")).unwrap();
    assert!(tp2_dir.join("engram.dubu").is_file());

    // Excluded vision + DFly tensors
    assert!(!sh_tp1.has_tensor("vit.blocks.0.attn.qkv.weight"));
    assert!(!sh_tp1.has_tensor("model.dfly_layers.0.norm.weight"));

    // Engram sidecar check
    let eg_meta = eg_tp1.tensor("per_layer_token_embd.weight").unwrap();
    assert_eq!(eg_meta.dtype, DType::Q8_0);
    assert_eq!(eg_meta.shape, vec![eg_rows, eg_dim]);
    assert!(eg_meta.planes.iter().any(|p| p.plane_name == "data"));

    // F32 locks
    for name in [
        "output_hc_fn.weight",
        "blk.0.hc_attn_fn.weight",
        "blk.0.hc_ffn_fn.weight",
        "blk.0.indexer_compressor_value.weight",
        "blk.0.indexer_compressor_gate.weight",
        "blk.1.engram_gate.weight",
    ] {
        assert_eq!(sh_tp1.tensor(name).unwrap().dtype, DType::F32, "{name}");
    }

    // Q8_0 attn_k_b / attn_v_b
    for name in [
        "blk.0.attn_k_b.weight",
        "blk.0.attn_v_b.weight",
        "blk.1.attn_k_b.weight",
        "blk.1.attn_v_b.weight",
    ] {
        assert_eq!(sh_tp1.tensor(name).unwrap().dtype, DType::Q8_0, "{name}");
    }

    // TP=2 sharding check
    assert_eq!(
        sh_tp2_0.tensor("blk.0.attn_sinks.weight").unwrap().shape,
        vec![sparse_nh / 2]
    );
    assert_eq!(
        sh_tp2_1.tensor("blk.1.attn_sinks.weight").unwrap().shape,
        vec![swa_nh / 2]
    );
    assert_eq!(
        sh_tp2_0.tensor("blk.1.ffn_gate_exps.weight").unwrap().shape,
        vec![n_exp, d_ff_exp / 2, latent]
    );
    assert_eq!(
        sh_tp2_0.tensor("blk.1.ffn_down_exps.weight").unwrap().shape,
        vec![n_exp, latent, d_ff_exp / 2]
    );

    // Verify NO Gemma +1.0 norm offset (input_layernorm was 1.5)
    let an_bytes = sh_tp1
        .plane_bytes(sh_tp1.tensor("blk.0.attn_norm.weight").unwrap(), "data")
        .unwrap();
    let an_vals: &[f32] = bytemuck::cast_slice(an_bytes);
    assert!((an_vals[0] - 1.5).abs() < 1e-3, "got {}", an_vals[0]);

    // Verify engram_gate = norm_query * norm_key = 2.0 * 0.25 = 0.5
    let gate_bytes = sh_tp1
        .plane_bytes(sh_tp1.tensor("blk.1.engram_gate.weight").unwrap(), "data")
        .unwrap();
    let gate_vals: &[f32] = bytemuck::cast_slice(gate_bytes);
    assert!((gate_vals[0] - 0.5).abs() < 1e-6, "got {}", gate_vals[0]);

    // Verify attn_k_b transposed ([k=2, j=1] = 0.5) and attn_v_b non-transposed ([j=3, k=4] = 0.25)
    let read_q8_elem = |sh: &ShardFile, name: &str, cols: usize, row: usize, col: usize| -> f32 {
        let entry = sh.tensor(name).unwrap();
        let qs = sh.plane_bytes(entry, "qs").unwrap();
        let sc = sh.plane_bytes(entry, "scales").unwrap();
        let sc_stride = (cols / 32).div_ceil(2) * 4;
        let q = qs[row * cols + col] as i8 as f32;
        let b = col / 32;
        let d = half::f16::from_le_bytes([
            sc[row * sc_stride + b * 2],
            sc[row * sc_stride + b * 2 + 1],
        ])
        .to_f32();
        q * d
    };
    let kb_2_1 = read_q8_elem(&sh_tp1, "blk.0.attn_k_b.weight", qk_nope, 2, 1);
    assert!((kb_2_1 - 0.5).abs() < 0.02, "attn_k_b[2,1]={kb_2_1}");
    let kb_1_2 = read_q8_elem(&sh_tp1, "blk.0.attn_k_b.weight", qk_nope, 1, 2);
    assert!(kb_1_2.abs() < 1e-4, "attn_k_b[1,2]={kb_1_2} (should be 0)");
    let vb_3_4 = read_q8_elem(&sh_tp1, "blk.0.attn_v_b.weight", kv_lora, 3, 4);
    assert!((vb_3_4 - 0.25).abs() < 0.02, "attn_v_b[3,4]={vb_3_4}");
    let vb_4_3 = read_q8_elem(&sh_tp1, "blk.0.attn_v_b.weight", kv_lora, 4, 3);
    assert!(vb_4_3.abs() < 1e-4, "attn_v_b[4,3]={vb_4_3} (should be 0)");

    // Verify BF16 3D expert variant quantized cleanly with identical tensor names & shapes
    let sh_bf16 = ShardFile::open(bf16_dir.join("model.dubu")).unwrap();
    assert_eq!(
        sh_bf16.tensor("blk.1.ffn_gate_exps.weight").unwrap().shape,
        sh_tp1.tensor("blk.1.ffn_gate_exps.weight").unwrap().shape
    );
    assert_eq!(
        sh_bf16.tensor("blk.1.ffn_down_exps.weight").unwrap().shape,
        sh_tp1.tensor("blk.1.ffn_down_exps.weight").unwrap().shape
    );

    let _ = std::fs::remove_dir_all(&work_dir);
}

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
    use crate::core::ShardFile;
    use crate::dist::inproc::create_inproc_world;
    use crate::dist::{CommBackend, ParallelMode, WireDType};
    use crate::kernels::{BackendPreference, Device};
    use crate::kv::PagedKvCache;
    use crate::models::{ExecutionScratch, LoadOptions, TransformerModel};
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
