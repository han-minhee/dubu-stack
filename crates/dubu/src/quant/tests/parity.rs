use super::super::*;
use crate::core::{DType, SHARD_SSD_ALIGN};
use crate::core::{StorageTier, exact_matrix_bytes};
use crate::gguf::GgmlType;
use crate::kv::KvDType;

#[test]
fn inkling2_gguf_run_quantize_tp2_end_to_end_parity() {
    use crate::dist::{CommBackend, ParallelMode, WireDType, inproc::create_inproc_world};
    use crate::gguf::GgufWriter;
    use crate::kernels::{BackendPreference, Device};
    use crate::kv::PagedKvCache;
    use crate::models::{ExecutionScratch, LoadOptions, TransformerModel};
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
fn write_streaming_host_2d_shards_axis1_for_bf16_and_q8_0() {
    use crate::core::ShardFile;
    use crate::gguf::GgufWriter;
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
    let ple = "per_layer_token_embd.weight";
    let ple_data = crate::core::quantize_q8_0_row(&vals).unwrap();
    gw.add_tensor(ple, vec![cols, rows], GgmlType::Q8_0, &ple_data);
    gw.write_to(&gguf_path).unwrap();

    let gguf = GgufFile::open(&gguf_path).unwrap();
    let shard_paths = [work_dir.join("r0.dubu"), work_dir.join("r1.dubu")];
    let mut writers: Vec<ShardWriter> = shard_paths
        .iter()
        .enumerate()
        .map(|(r, p)| {
            ShardWriter::create(p, "llama", r, 2, "tp", "budget", serde_json::json!({})).unwrap()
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
        None,
        None,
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
        None,
        None,
    )
    .unwrap();
    write_streaming_host_2d(
        &mut writers,
        &gguf,
        ple,
        rows,
        cols,
        DType::Q8_0,
        None,
        None,
        None,
    )
    .unwrap();
    for w in writers {
        w.finish().unwrap();
    }

    let sc = cols / 2;
    let (qs_u32, sc_u32) = crate::core::repack::q8_0_row_strides(sc, false);
    for (rank, p) in shard_paths.iter().enumerate() {
        let sf = ShardFile::open(p).unwrap();

        let table = sf.tensor(ple).unwrap();
        assert_eq!(table.dtype, DType::Q8_0);
        assert_eq!(table.shape, vec![rows, cols]);
        assert_eq!(sf.plane_bytes(table, "data").unwrap(), ple_data);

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
    use crate::core::ShardFile;
    use crate::gguf::{GgmlType, GgufWriter};
    use crate::kernels::{BackendPreference, Device};
    use crate::kv::{KvDType, PagedKvCache};
    use crate::models::{ExecutionScratch, LoadOptions, TransformerModel};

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

    run_quantize(QuantizeOptions {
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
    let mut ref_scr = ExecutionScratch::new(&dev, &ref_model.config, 8);
    ref_model
        .forward_logits_gpu(&[1, 3, 5, 7], &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    let ref_logits = ref_model.read_logits(&ref_scr).unwrap()[..vocab].to_vec();

    let sh = ShardFile::open(out_dir.join("model.dubu")).unwrap();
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
    use crate::core::ShardFile;
    use crate::gguf::{GgmlType, GgufWriter};
    use crate::kernels::{BackendPreference, Device};
    use crate::kv::{KvDType, PagedKvCache};
    use crate::models::{ExecutionScratch, LoadOptions, TransformerModel};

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
    run_quantize(QuantizeOptions {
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
        gsq: false,
        empirical: false,
        hessians: None,
        sensitivity: None,
        lora: None,
    })
    .unwrap();

    let sh = ShardFile::open(out_dir.join("model.dubu")).unwrap();
    assert_eq!(
        sh.tensor("blk.0.ffn_gate_exps.weight").unwrap().dtype,
        DType::DQ3
    );
    assert_eq!(
        sh.tensor("blk.0.ffn_down_exps.weight").unwrap().dtype,
        DType::DQ4
    );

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

    let (p4, planes4) = encode_plane_matrix(&w, rows, cols, DType::DQ4, Some(&imp), None).unwrap();
    let (p3, planes3) = encode_plane_matrix(&w, rows, cols, DType::DQ3, Some(&imp), None).unwrap();
    let (p2, planes2) = encode_plane_matrix(&w, rows, cols, DType::DQ2, Some(&imp), None).unwrap();
    assert_eq!(p4, rows);
    assert_eq!(p3, rows);
    assert_eq!(p2, rows);

    let probs = vec![0.40, 0.25, 0.15, 0.08, 0.05, 0.03, 0.025, 0.015];
    let one_hot_bytes = exact_matrix_bytes(rows, cols, DType::DQ4);
    let one_mid_bytes = exact_matrix_bytes(rows, cols, DType::DQ3);
    let budget = one_hot_bytes * 2 + one_mid_bytes * 2;
    let plan = crate::core::solve_expert_mixed_precision_plan(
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
    let mut sw = ShardWriter::create(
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

    let sf = crate::core::ShardFile::open(&shard_path).unwrap();
    let entry = sf.tensor("blk.0.ffn_exps.7").unwrap();
    assert_eq!(entry.storage_tier, StorageTier::SsdColdTail);
    assert_eq!(entry.planes[0].offset % SHARD_SSD_ALIGN as u64, 0);
    let mut rt = crate::models::ColdExpertSsdRuntime::open_from_shard(
        &sf,
        &crate::core::SsdOffloadConfig::default(),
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
    use crate::core::ShardFile;
    use crate::gguf::{GgmlType, GgufWriter};
    use crate::kernels::{BackendPreference, Device};
    use crate::kv::{KvDType, PagedKvCache};
    use crate::models::{ExecutionScratch, LoadOptions, TransformerModel};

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

#[test]
fn nemochonk_budget_quantize_tp2_parity() {
    use crate::core::ShardFile;
    use crate::dist::inproc::create_inproc_world;
    use crate::dist::{CommBackend, ParallelMode, WireDType};
    use crate::gguf::{GgmlType, GgufWriter};
    use crate::kernels::{BackendPreference, Device};
    use crate::kv::{KvDType, PagedKvCache};
    use crate::models::{ExecutionScratch, LoadOptions, TransformerModel};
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
    use crate::models::config::NemoChonkConfig;
    use crate::models::{FrontierConfig, ModelArch, ModelConfig};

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

#[test]
fn muse_glimmer_budget_quantize_and_reload_roundtrip() {
    use crate::core::ShardFile;
    use crate::gguf::GgufWriter;
    use crate::kernels::{BackendPreference, Device};
    use crate::kv::PagedKvCache;
    use crate::models::{ExecutionScratch, LoadOptions, TransformerModel};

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
    assert!(sh0.tensor("blk.0.attn_gate.weight").is_ok());
    assert!(sh0.tensor("blk.3.attn_post_norm.weight").is_ok());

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
        "MuseGlimmer budget shard vs GGUF cosine {cos:.5} too low"
    );
    let _ = std::fs::remove_dir_all(&work_dir);
}
