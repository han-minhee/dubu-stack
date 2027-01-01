use super::super::super::*;
use super::super::GUARD_TEST_LOCK;
use dubu_core::gguf::GgmlType;
use dubu_kv::kv::KvDType;

#[test]
fn muse_glimmer_budget_quantize_and_reload_roundtrip() {
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use dubu_core::core::ShardFile;
    use dubu_core::gguf::GgufWriter;
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_kv::kv::PagedKvCache;
    use dubu_models::models::{ExecutionScratch, LoadOptions, TransformerModel};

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
