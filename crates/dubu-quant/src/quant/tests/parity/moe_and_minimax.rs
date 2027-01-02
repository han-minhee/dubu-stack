use super::super::super::*;
use super::super::GUARD_TEST_LOCK;
use dubu_core::core::{DType, SHARD_SSD_ALIGN, StorageTier, exact_matrix_bytes};

#[test]
fn moe_u3_sliced_shard_forward_parity() {
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use dubu_core::core::ShardFile;
    use dubu_core::gguf::{GgmlType, GgufWriter};
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_kv::kv::{KvDType, PagedKvCache};
    use dubu_models::models::{ExecutionScratch, LoadOptions, TransformerModel};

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
    let qctx = QuantContext::from_flags(true, true, false, false, None);
    // Synthetic MiniMax-M3.1-Flash expert mixed-precision (4.25 / 3.25 / 2.25 bpw) + E2E-QP
    // + 4 KiB coalesced `(gate+up+down)` SSD cold-tail tier roundtrip.
    let rows = 64usize;
    let cols = 64usize;
    let w: Vec<f32> = (0..(rows * cols))
        .map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) * 0.015)
        .collect();
    let imp: Vec<f32> = (0..cols).map(|c| 1.0 + (c as f32) * 0.05).collect();

    let (p4, planes4) = encode_plane_matrix(
        &qctx,
        "test.dq4",
        &w,
        rows,
        cols,
        DType::DQ4,
        Some(&imp),
        None,
    )
    .unwrap();
    let (p3, planes3) = encode_plane_matrix(
        &qctx,
        "test.dq3",
        &w,
        rows,
        cols,
        DType::DQ3,
        Some(&imp),
        None,
    )
    .unwrap();
    let (p2, planes2) = encode_plane_matrix(
        &qctx,
        "test.dq2",
        &w,
        rows,
        cols,
        DType::DQ2,
        Some(&imp),
        None,
    )
    .unwrap();
    assert_eq!(p4, rows);
    assert_eq!(p3, rows);
    assert_eq!(p2, rows);

    let probs = vec![0.40, 0.25, 0.15, 0.08, 0.05, 0.03, 0.025, 0.015];
    let one_hot_bytes = exact_matrix_bytes(rows, cols, DType::DQ4);
    let one_mid_bytes = exact_matrix_bytes(rows, cols, DType::DQ3);
    let budget = one_hot_bytes * 2 + one_mid_bytes * 2;
    let plan = dubu_core::core::solve_expert_mixed_precision_plan(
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

    let sf = dubu_core::core::ShardFile::open(&shard_path).unwrap();
    let entry = sf.tensor("blk.0.ffn_exps.7").unwrap();
    assert_eq!(entry.storage_tier, StorageTier::SsdColdTail);
    assert_eq!(entry.planes[0].offset % SHARD_SSD_ALIGN as u64, 0);
    let mut rt = dubu_models::models::ColdExpertSsdRuntime::open_from_shard(
        &sf,
        &dubu_core::core::SsdOffloadConfig::default(),
    )
    .unwrap();
    let fetched = rt.fetch_cluster(0).unwrap();
    assert_eq!(&*fetched, &coalesced);

    drop(rt);
    drop(sf);
    let _ = std::fs::remove_dir_all(&dir);
}
