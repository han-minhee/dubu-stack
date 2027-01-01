use super::super::super::*;
use super::super::GUARD_TEST_LOCK;
use dubu_core::gguf::GgmlType;
use dubu_kv::kv::KvDType;

#[test]
fn inkling2_gguf_run_quantize_tp2_end_to_end_parity() {
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use dubu_core::gguf::GgufWriter;
    use dubu_dist::dist::{CommBackend, ParallelMode, WireDType, inproc::create_inproc_world};
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_kv::kv::PagedKvCache;
    use dubu_models::models::{ExecutionScratch, LoadOptions, TransformerModel};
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

    run_quantize(QuantizeOptions {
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
