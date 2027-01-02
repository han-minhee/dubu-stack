use super::super::super::*;
use super::super::GUARD_TEST_LOCK;
use dubu_core::core::DType;
use dubu_core::gguf::GgmlType;

#[test]
fn write_streaming_host_2d_shards_axis1_for_bf16_and_q8_0() {
    use dubu_core::core::ShardFile;
    use dubu_core::gguf::GgufWriter;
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
    let ple_data = dubu_core::core::quantize_q8_0_row(&vals).unwrap();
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

    let qctx = QuantContext::default();
    write_streaming_host_2d(
        &qctx,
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
        &qctx,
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
        &qctx,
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
    let (qs_u32, sc_u32) = dubu_core::core::repack::q8_0_row_strides(sc, false);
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
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use dubu_core::core::ShardFile;
    use dubu_core::gguf::{GgmlType, GgufWriter};
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_kv::kv::{KvDType, PagedKvCache};
    use dubu_models::models::{ExecutionScratch, LoadOptions, TransformerModel};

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
