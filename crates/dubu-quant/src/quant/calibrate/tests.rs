use super::*;
use dubu_core::gguf::ImatrixFile;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_calib_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("dubu_calib_{tag}_{}_{}", std::process::id(), nanos));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn imatrix_gguf_roundtrip_dense_and_moe() {
    let dir = temp_calib_dir("imatrix");
    let path = dir.join("imatrix.gguf");

    let mut accums = BTreeMap::new();
    let mut dense = ImatrixAccum::new(64, 1);
    let x: Vec<f32> = (0..64).map(|i| (i as f32 + 1.0) * 0.1).collect();
    dense.add_dense(&x);
    dense.add_dense(&x);
    accums.insert("blk.0.ffn_down".to_owned(), dense);

    let mut moe = ImatrixAccum::new(64, 4);
    moe.add_expert(1, 0.75, &x);
    moe.add_expert(3, 0.25, &x);
    accums.insert("blk.0.ffn_gate_exps".to_owned(), moe);

    write_imatrix_gguf(&path, &accums).unwrap();
    let loaded = ImatrixFile::load(&path).unwrap();
    assert_eq!(loaded.len(), 2);

    let imp_dense = loaded
        .row_importance("blk.0.ffn_down.weight", 64, None)
        .unwrap();
    assert_eq!(imp_dense.len(), 64);

    // Verify extreme 10^8 diagonal outlier is clamped to [0.05 * median, 64.0 * median].
    let mut spike_acc = ImatrixAccum::new(64, 1);
    let mut spiky = vec![1.0f32; 64];
    spiky[0] = 1e4; // in_sum2[0] = 1e8 vs median = 1.0
    spiky[1] = 1e-4; // in_sum2[1] = 1e-8 vs median = 1.0
    spike_acc.add_dense(&spiky);
    let mut spike_map = BTreeMap::new();
    spike_map.insert("blk.10.attn_k".to_owned(), spike_acc);
    let spike_path = dir.join("imatrix_spike.gguf");
    write_imatrix_gguf(&spike_path, &spike_map).unwrap();
    let spike_loaded = ImatrixFile::load(&spike_path).unwrap();
    let imp_spike = spike_loaded
        .row_importance("blk.10.attn_k.weight", 64, None)
        .unwrap();
    let max_v = imp_spike.iter().copied().fold(0.0f32, f32::max);
    let min_v = imp_spike.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(max_v <= 64.01, "outlier not clamped: max={max_v}");
    assert!(min_v >= 0.049, "floor not applied: min={min_v}");

    // Verify RMSNorm normalizes raw residual sink spikes cleanly.
    let mut raw_res = vec![0.1f32; 64];
    raw_res[0] = 500.0;
    let norm_w = vec![0.5f32; 64];
    let normed = apply_rms_norm(&raw_res, Some(&norm_w), 1e-6);
    assert!(
        normed[0].abs() < 5.0,
        "RMSNorm failed to bound spike: {}",
        normed[0]
    );

    let imp_e1 = loaded.row_importance("blk.0.ffn_gate_exps.weight", 64, Some(1));
    assert!(imp_e1.is_some());
    let imp_e3 = loaded.row_importance("blk.0.ffn_gate_exps.weight", 64, Some(3));
    assert!(imp_e3.is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn perturbed_kld_metrics_monotonic_and_scale_consistent() {
    let logits_a = vec![5.0f32, 3.2, 1.0, 0.1, -1.5, -3.0, 2.0, -0.5];
    let logits_b = vec![4.2f32, 4.0, 1.5, 0.0, -2.0, -2.5, 0.8, 0.2];
    let anchors = vec![
        build_ref_anchor(&logits_a, 8),
        build_ref_anchor(&logits_b, 8),
    ];

    // Build synthetic LM head rows + 100x scaled GeGLU module_io vs unit-scale layer_hidden.
    let hidden = 32usize;
    let mut lm_rows = HashMap::new();
    for tok in 0..8usize {
        let row: Vec<f32> = (0..hidden)
            .map(|c| (((tok * 7 + c * 3) as f32) * 0.13).sin())
            .collect();
        lm_rows.insert(tok, row);
    }
    let h0: Vec<f32> = (0..hidden).map(|c| ((c as f32) * 0.21).cos()).collect();
    let h1: Vec<f32> = (0..hidden).map(|c| ((c as f32) * 0.17).sin()).collect();
    let huge_y0: Vec<f32> = h0.iter().map(|&v| v * 100.0).collect();
    let huge_y1: Vec<f32> = h1.iter().map(|&v| v * 100.0).collect();

    let mod_io = vec![(huge_y0.clone(), huge_y0), (huge_y1.clone(), huge_y1)];
    let lay_h = vec![h0, h1];

    let dirs_mod =
        build_tensor_probe_directions(&anchors, Some(&lm_rows), Some(&mod_io), None, hidden);
    let dirs_lay =
        build_tensor_probe_directions(&anchors, Some(&lm_rows), None, Some(&lay_h), hidden);

    // 1. Scale consistency: 100x larger GeGLU module_io must match layer_hidden KLD identically.
    let m_mod = compute_perturbed_kld_metrics(&anchors, &dirs_mod, 0.01, 0.2);
    let m_lay = compute_perturbed_kld_metrics(&anchors, &dirs_lay, 0.01, 0.2);
    assert!(
        (m_mod.kld_mean - m_lay.kld_mean).abs() < 1e-9,
        "module_io vs layer_hidden scale mismatch: {} vs {}",
        m_mod.kld_mean,
        m_lay.kld_mean
    );

    // 2. Zero distortion -> zero KLD.
    let m_zero = compute_perturbed_kld_metrics(&anchors, &dirs_mod, 0.0, 0.2);
    assert_eq!(m_zero.kld_mean, 0.0);
    assert_eq!(m_zero.kld_max, 0.0);
    assert_eq!(m_zero.top1_flip_rate, 0.0);

    // 3. Strict monotonicity across the entire quantization ladder with LM-head projection.
    let dists = [0.0005, 0.0018, 0.0045, 0.011, 0.022, 0.036, 0.095];
    let mut prev = TensorKldMetrics::default();
    for d in dists {
        let cur = compute_perturbed_kld_metrics(&anchors, &dirs_mod, d, 0.2);
        assert!(
            cur.kld_mean >= prev.kld_mean,
            "non-monotonic kld_mean at {d}"
        );
        assert!(cur.kld_p99 >= prev.kld_p99, "non-monotonic kld_p99 at {d}");
        assert!(cur.kld_max >= prev.kld_max, "non-monotonic kld_max at {d}");
        assert!(cur.kld_max >= cur.kld_p99 && cur.kld_p99 >= cur.kld_mean);
        prev = cur;
    }
    assert!(prev.kld_mean > 0.0);

    // 4. Super-weight name gating only includes output-side projections, never attn_q/k/v or ffn_gate/up.
    assert!(is_super_weight_candidate_name("blk.1.ffn_down.weight"));
    assert!(is_super_weight_candidate_name("blk.1.attn_output.weight"));
    assert!(is_super_weight_candidate_name("blk.1.ssm_out.weight"));
    assert!(!is_super_weight_candidate_name("blk.1.attn_q.weight"));
    assert!(!is_super_weight_candidate_name("blk.1.attn_k.weight"));
    assert!(!is_super_weight_candidate_name("blk.1.ffn_up.weight"));
    assert!(!is_super_weight_candidate_name("blk.1.ffn_gate.weight"));
}

#[test]
fn auto_calibration_end_to_end_on_synthetic_model() {
    let dir = temp_calib_dir("e2e");
    let model_path = dir.join("synthetic.gguf");
    let out_dir = dir.join("calib-out");

    // Build a tiny deterministic MiniMax synthetic GGUF via test_support (h=32, hd=32 for block-32 FWHT).
    dubu_core::gguf::test_support::write_synthetic_minimax_gguf(
        &model_path,
        32,
        32,
        1,
        32,
        0.0,
        true,
    );

    let dev = Device::init(BackendPreference::Cpu)
        .or_else(|_| Device::init(BackendPreference::Auto))
        .unwrap();
    let engine = Arc::new(
        Engine::load(
            dev,
            &model_path,
            EngineConfig {
                max_context_len: 64,
                kv_dtype: KvDType::F16,
                kv_dtype_explicit: true,
                ..EngineConfig::default()
            },
        )
        .unwrap(),
    );
    let nat = NativeEngineTarget::new(
        engine,
        "synthetic-calib",
        model_path.clone(),
        true,
        "None",
        1,
        None,
        false,
    )
    .unwrap();

    let opts = CalibrationOptions {
        model_path,
        out_dir: out_dir.clone(),
        chunks: 2,
        custom_corpora: Vec::new(),
        workload: WorkloadClass::Reasoning,
        collect_hessians: true,
    };
    let artifacts = run_auto_calibration_with_target(&nat, &opts).unwrap();

    assert!(artifacts.sensitivity_path.is_file());
    let reloaded_sens = SensitivityProfile::load_json(&artifacts.sensitivity_path).unwrap();
    assert!(!reloaded_sens.layer_kld_sensitivity.is_empty());
    assert!(!reloaded_sens.tensor_kld_sensitivity.is_empty());
    assert!(!reloaded_sens.empirical_kld.is_empty());

    let im_path = artifacts
        .imatrix_path
        .as_ref()
        .expect("imatrix.gguf written");
    assert!(im_path.is_file());
    let reloaded_im = ImatrixFile::load(im_path).unwrap();
    assert!(!reloaded_im.is_empty());

    // Multi-token KV-reused capture must accumulate strictly more than n_chunks (=2) samples.
    let im_gguf = GgufFile::open(im_path).unwrap();
    let mut max_count = 0.0f32;
    for name in im_gguf.tensors.keys() {
        if name.ends_with(".counts")
            && let Ok(raw) = im_gguf.tensor_bytes(name)
            && raw.len() >= 4
        {
            let c = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            max_count = max_count.max(c);
        }
    }
    assert!(
        max_count > opts.chunks as f32,
        "expected multi-token counts > chunks ({}), got {max_count}",
        opts.chunks
    );

    let b32_path = artifacts
        .block32_hessian_path
        .as_ref()
        .expect("block32_hessians.dubu-b32 written");
    assert!(b32_path.is_file());
    assert!(Block32HessianArchive::has_magic(b32_path));
    let reloaded_b32 = Block32HessianArchive::load(b32_path).unwrap();
    assert!(!reloaded_b32.is_empty());
    assert!(
        reloaded_b32
            .get_for_tensor("blk.0.attn_q.weight", 32)
            .is_some(),
        "shared attn_in block-32 Hessian lookup should resolve attn_q.weight"
    );
    assert!(
        reloaded_b32
            .get_for_tensor("blk.0.ffn_gate.weight", 32)
            .is_some(),
        "shared ffn_in block-32 Hessian lookup should resolve ffn_gate.weight"
    );

    if let Some(ref hes_path) = artifacts.hessian_path {
        assert!(hes_path.is_file());
        let reloaded_hes = HessianArchive::load(hes_path).unwrap();
        assert!(!reloaded_hes.is_empty());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn block32_hessian_archive_roundtrip_conditioning_and_ram_bound() {
    let dir = temp_calib_dir("b32");
    let path = dir.join("block32_hessians.dubu-b32");

    // Verify O(cols) RAM at cols = 21504 (Gemma 4 31B ffn_down width): < 2 MiB serialized!
    let cols_wide = 21504usize;
    let mut acc_wide = Block32HessianAccum::new(cols_wide);
    let x_wide: Vec<f32> = (0..cols_wide).map(|i| ((i as f32) * 0.03).sin()).collect();
    acc_wide.accumulate_vector_spatial(&x_wide);
    let h_wide = acc_wide.finalize_conditioned();
    assert_eq!(h_wide.cols, cols_wide);
    assert!(
        h_wide.byte_len() < 2 * 1024 * 1024,
        "block-32 Hessian for cols=21504 must stay < 2 MiB, got {} bytes",
        h_wide.byte_len()
    );

    // Verify SPD conditioning & archive roundtrip with extreme outlier spike.
    let mut acc = Block32HessianAccum::new(64);
    for t in 0..48usize {
        let mut x = vec![0.0f32; 64];
        for (c, v) in x.iter_mut().enumerate() {
            *v = (((t * 13 + c * 7) as f32) * 0.11).sin();
        }
        x[0] *= 500.0; // extreme outlier channel
        acc.accumulate_vector_spatial(&x);
    }
    let h_cond = acc.finalize_conditioned();
    let blk0 = h_cond.expand_block_f32(0);
    for i in 0..32 {
        let d = blk0[i * 32 + i];
        assert!(
            (0.11..=32.05).contains(&d),
            "conditioned diagonal[{i}]={d} out of [0.11, 32.05]"
        );
        for j in 0..32 {
            assert!((blk0[i * 32 + j] - blk0[j * 32 + i]).abs() < 1e-6);
        }
    }

    let mut archive = Block32HessianArchive::new();
    archive.insert("blk.2.attn_in".to_owned(), h_cond).unwrap();
    archive.write_to(&path).unwrap();
    assert!(Block32HessianArchive::has_magic(&path));

    let loaded = Block32HessianArchive::load(&path).unwrap();
    assert_eq!(loaded.len(), 1);
    let q_h = loaded
        .get_for_tensor("blk.2.attn_q.weight", 64)
        .expect("attn_q resolves shared attn_in");
    let sliced = q_h.slice_col_blocks(32, 32).expect("col slice works");
    assert_eq!(sliced.cols, 32);
    assert_eq!(sliced.upper_blocks.len(), BLOCK32_UPPER_ELEMS);

    // Verify persistent super-weight filtering ignores single-token spikes and caps count.
    let mut peaks: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    // Single rare spike out of 10 tokens (median = 8.0 < 36.0) -> must NOT be flagged.
    peaks.insert(
        "blk.10.attn_output.weight".to_owned(),
        vec![7.0, 8.0, 8.0, 9.0, 8.0, 7.5, 8.2, 8.1, 7.9, 120.0],
    );
    // Persistent super-weights across tokens -> ranked and capped to top 2.
    peaks.insert("blk.1.ffn_down.weight".to_owned(), vec![58.0, 62.0, 60.0]);
    peaks.insert("blk.2.ffn_down.weight".to_owned(), vec![44.0, 48.0, 46.0]);
    peaks.insert(
        "blk.3.attn_output.weight".to_owned(),
        vec![39.0, 41.0, 40.0],
    );
    let selected =
        select_persistent_super_weights(&peaks, SUPER_WEIGHT_MODULE_OUT_MEDIAN_PEAK_THRESHOLD, 2);
    assert_eq!(selected.len(), 2);
    assert!(selected.contains("blk.1.ffn_down.weight"));
    assert!(selected.contains("blk.2.ffn_down.weight"));
    assert!(!selected.contains("blk.10.attn_output.weight"));
    assert!(!selected.contains("blk.3.attn_output.weight"));

    let _ = std::fs::remove_dir_all(&dir);
}
