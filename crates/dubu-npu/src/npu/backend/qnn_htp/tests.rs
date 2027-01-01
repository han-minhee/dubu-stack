use super::*;
use dubu_core::core::{quantize_q4_0_row, quantize_q8_0_row, repack_q4_0, repack_q8_0};

#[test]
fn qnn_audit_sha256_fips_180_4_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    // Incremental update path must match one-shot hashing.
    let mut h = Sha256::new();
    h.update(b"ab");
    h.update(b"c");
    assert_eq!(h.finalize_hex(), sha256_hex(b"abc"));
    // f32 hash uses little-endian IEEE-754 bit patterns.
    let vals = [1.0f32, -2.5f32, 0.0f32];
    let mut bytes = Vec::new();
    for v in vals {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    assert_eq!(sha256_f32_hex(&vals), sha256_hex(&bytes));
}

#[test]
fn qnn_audit_20_identical_runs_pass_and_bit_flip_fails_exactly() {
    let (m, n) = (4usize, 16usize);
    let baseline: Vec<f32> = (0..m * n)
        .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.0125)
        .collect();

    let report = run_determinism_audit(20, m, n, |_iter| Ok(baseline.clone()))
        .expect("identical audit runs");
    assert!(report.passed);
    assert_eq!(report.unique_hashes, 1);
    assert_eq!(report.unique_logit_hashes, 1);
    assert_eq!(report.max_abs_diff, 0.0);
    assert_eq!(report.records.len(), 20);
    assert!(
        report
            .records
            .iter()
            .all(|r| r.output_sha256 == report.baseline_sha256)
    );

    // Single-ULP flip on iteration 7 must fail with exact iteration, index, max_abs_diff,
    // and unique_hashes=2.
    let flip_index = 37usize;
    let flipped = f32::from_bits(baseline[flip_index].to_bits() ^ 1);
    let mut flip_expected = baseline.clone();
    flip_expected[flip_index] = flipped;
    let failed = run_determinism_audit(20, m, n, |iter| {
        if iter == 7 {
            Ok(flip_expected.clone())
        } else {
            Ok(baseline.clone())
        }
    })
    .expect("bit-flip audit runs");
    assert!(!failed.passed);
    assert_eq!(failed.unique_hashes, 2);
    let diff = failed.first_mismatch.as_ref().expect("first mismatch");
    assert_eq!(diff.iteration, 7);
    assert_eq!(diff.element_index, flip_index);
    assert_eq!(diff.byte_offset, flip_index * 4);
    assert_eq!(diff.expected_bits, baseline[flip_index].to_bits());
    assert_eq!(diff.actual_bits, flipped.to_bits());
    let expected_ulp = (flipped - baseline[flip_index]).abs();
    assert!(failed.max_abs_diff >= expected_ulp * 0.5);
    assert!(failed.max_abs_diff <= expected_ulp * 1.5);
    assert!(failed.max_abs_diff > 0.0);
    let details = failed.failure_details();
    assert!(details.contains("iteration=7"));
    assert!(details.contains("first_diff_index=37"));
}

#[test]
fn qnn_audit_vtcm_budget_and_npu_mode_parsing() {
    let b4 = QnnVtcmBudget::resolve(Some("81"), 0, Some(4));
    assert_eq!(b4.resolved_vtcm_mb, 4);
    assert_eq!(b4.source, QnnVtcmSource::ReportedEnv);
    assert_eq!(b4.direct_weight_budget_bytes, 2 * 1024 * 1024);
    assert_eq!(b4.tile_k, 512);
    assert_eq!(b4.tile_n, 512);

    let b8 = QnnVtcmBudget::resolve(Some("81"), 0, None);
    assert_eq!(b8.resolved_vtcm_mb, 8);
    assert_eq!(b8.source, QnnVtcmSource::ArchDefault);
    assert_eq!(b8.direct_weight_budget_bytes, 4 * 1024 * 1024);
    assert_eq!(b8.tile_k, 1024);
    assert_eq!(b8.tile_n, 1024);

    let b16 = QnnVtcmBudget::resolve(Some("81"), 0, Some(16));
    assert_eq!(b16.resolved_vtcm_mb, 16);
    assert_eq!(b16.direct_weight_budget_bytes, 8 * 1024 * 1024);
    assert_eq!(b16.tile_k, 1024);

    let requested = QnnVtcmBudget::resolve(Some("81"), 6, Some(16));
    assert_eq!(requested.resolved_vtcm_mb, 6);
    assert_eq!(requested.source, QnnVtcmSource::Requested);
    assert_eq!(requested.direct_weight_budget_bytes, 3 * 1024 * 1024);

    let fallback = QnnVtcmBudget::resolve(None, 0, None);
    assert_eq!(fallback.resolved_vtcm_mb, QNN_VTCM_FALLBACK_MB);
    assert_eq!(fallback.source, QnnVtcmSource::Fallback);

    assert_eq!(zero_spill_weight_budget_bytes_for_vtcm_mb(2), 1024 * 1024);
    assert_eq!(qnn_tile_dim_for_weight_budget(1024 * 1024), 512);
    assert_eq!(arch_default_vtcm_mb(Some("81")), Some(8));
    assert_eq!(arch_default_vtcm_mb(None), None);

    assert_eq!(parse_npu_mode_for_audit(None), Ok(None));
    assert_eq!(
        parse_npu_mode_for_audit(Some("Prefill")),
        Ok(Some("prefill".to_owned()))
    );
    assert!(parse_npu_mode_for_audit(Some("off")).is_err());
    assert!(parse_npu_mode_for_audit(Some("bogus")).is_err());
    assert_eq!(audit_npu_mode_label(&None), "unset");
}

#[test]
fn qnn_bucket_selection_and_packing() {
    assert_eq!(select_static_bucket(1), Some(1));
    assert_eq!(select_static_bucket(64), Some(64));
    assert_eq!(select_static_bucket(100), Some(128));
    assert_eq!(select_static_bucket(512), Some(512));
    assert_eq!(select_static_bucket(1024), None);

    // Path-based architecture classification works across platforms.
    assert_eq!(
        detect_htp_arch(std::path::Path::new(
            "qcnspmcdm8480.inf_arm64/HTP/QnnHtp.dll"
        )),
        Some("81")
    );
    assert_eq!(
        detect_htp_arch(std::path::Path::new("qnn_v73/QnnHtp.dll")),
        Some("73")
    );

    let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.125).collect();
    let raw_q8 = quantize_q8_0_row(&src).unwrap();
    let rep_q8 = repack_q8_0(&raw_q8, 1, 64).unwrap();
    let packed_w8 = pack_q8_0_for_qnn(
        &rep_q8.qs,
        &rep_q8.scales,
        1,
        64,
        16,
        rep_q8.scales_per_row_u32,
    )
    .unwrap();
    assert_eq!(packed_w8.weights_i8.len(), 64);
    assert_eq!(packed_w8.block_scales_f32.len(), 2);

    let raw_q4 = quantize_q4_0_row(&src).unwrap();
    let rep_q4 = repack_q4_0(&raw_q4, 1, 64).unwrap();
    let packed_w4 =
        pack_q4_0_for_qnn(&rep_q4.qs, &rep_q4.scales, 1, 64, rep_q4.scales_per_row_u32).unwrap();
    assert_eq!(packed_w4.nibbles_u8.len(), 32);
    assert_eq!(packed_w4.block_scales_f32.len(), 2);
}

#[cfg(target_os = "windows")]
#[test]
fn live_windows_qnn_htp_provider_and_fp16_gemm_parity() {
    use crate::npu::backend::GemmExecutor;
    let require_hw = std::env::var("DUBU_REQUIRE_GPU_TESTS").as_deref() == Ok("1");
    let Some(cap) = crate::npu::probe::probe_all_npus()
        .into_iter()
        .find(|c| c.available && c.vendor == dubu_core::core::NpuVendor::QualcommHexagon)
    else {
        assert!(
            !require_hw,
            "DUBU_REQUIRE_GPU_TESTS=1 but no Qualcomm Hexagon NPU was probed"
        );
        return;
    };
    let qnn_path = cap.runtime_path.as_ref().expect("QnnHtp.dll path");
    let info = query_qnn_provider_info(qnn_path).expect("query_qnn_provider_info");
    assert_eq!(info.backend_id, 6);
    assert_eq!(info.provider_name, "HTP_QTI_AISW");
    assert_eq!(info.core_api_version.0, 2);

    let cache_dir = std::env::temp_dir().join("dubu_qnn_ort_unit_test_v81");
    let _ = std::fs::remove_dir_all(&cache_dir);
    let exec = windows_ort_qnn::OrtQnnHtpExecutor::try_new(qnn_path, Some(cache_dir.clone()))
        .expect("OrtQnnHtpExecutor::try_new");

    // 1. Small direct asymmetric matrix [48 x 64 x 96] to validate bucket padding & context cache.
    let (m, k, n) = (48usize, 64usize, 96usize);
    let x_f32: Vec<f32> = (0..m * k)
        .map(|i| (((i * 7) % 29) as f32 - 14.0) * 0.03)
        .collect();
    let w_kn_f32: Vec<f32> = (0..k * n)
        .map(|i| (((i * 11) % 31) as f32 - 15.0) * 0.025)
        .collect();
    let w_kn_f16: Vec<u16> = w_kn_f32
        .iter()
        .map(|&v| dubu_core::core::f32_to_f16_bits(v))
        .collect();

    let got = exec
        .gemm_f32_with_f16_weights(&x_f32, &w_kn_f16, m, k, n)
        .expect("Hexagon HTP FP16 GEMM");
    assert_eq!(got.len(), m * n);

    let mut max_err = 0.0f32;
    for row in 0..m {
        for col in 0..n {
            let expected: f64 = (0..k)
                .map(|kk| (x_f32[row * k + kk] as f64) * (w_kn_f32[kk * n + col] as f64))
                .sum();
            let diff = (got[row * n + col] - expected as f32).abs();
            if diff > max_err {
                max_err = diff;
            }
        }
    }
    assert!(max_err < 1e-2, "Hexagon HTP FP16 GEMM max_err={max_err}");
    let ptag = match crate::npu::backend::active_npu_power_profile() {
        dubu_core::core::NpuPowerProfile::Eco => "eco",
        dubu_core::core::NpuPowerProfile::MaxEfficiency => "maxeff",
        dubu_core::core::NpuPowerProfile::MaxPerf => "maxperf",
        dubu_core::core::NpuPowerProfile::Balanced => "balanced",
    };
    assert!(
        cache_dir
            .join(format!("qnn_mm_{ptag}_m64_k64_n96.onnx"))
            .is_file()
    );

    // 2. Large VTCM-tiled Dual-HMX matrix [64 x 2048 x 2560]: exercises K_TILE=1024,
    //    paired DualMatMul (1024+1024), AND odd trailing N-tile (512)!
    let (tm, tk, tn) = (64usize, 2048usize, 2560usize);
    let tx_f32: Vec<f32> = (0..tm * tk)
        .map(|i| (((i * 13 + 3) % 23) as f32 - 11.0) * 0.01)
        .collect();
    let tw_f32: Vec<f32> = (0..tk * tn)
        .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.008)
        .collect();
    let tw_f16: Vec<u16> = tw_f32
        .iter()
        .map(|&v| dubu_core::core::f32_to_f16_bits(v))
        .collect();
    let t_got = exec
        .gemm_f32_with_f16_weights(&tx_f32, &tw_f16, tm, tk, tn)
        .expect("Hexagon HTP VTCM Dual-HMX tiled GEMM");
    let t_got_cached = exec
        .gemm_f32_with_f16_weights(&tx_f32, &tw_f16, tm, tk, tn)
        .expect("Hexagon HTP VTCM Dual-HMX cached-weight GEMM");
    assert_eq!(t_got, t_got_cached);
    let mut tiled_max_err = 0.0f32;
    for row in [0usize, 17, 63] {
        for col in [0usize, 511, 1024, 2047, 2559] {
            let expected: f64 = (0..tk)
                .map(|kk| (tx_f32[row * tk + kk] as f64) * (tw_f32[kk * tn + col] as f64))
                .sum();
            let diff = (t_got[row * tn + col] - expected as f32).abs();
            if diff > tiled_max_err {
                tiled_max_err = diff;
            }
        }
    }
    assert!(
        tiled_max_err < 1e-2,
        "Hexagon HTP VTCM Dual-HMX tiled GEMM max_err={tiled_max_err}"
    );
    assert!(
        cache_dir
            .join(format!("qnn_dual_{ptag}_m64_k1024_n1024.onnx"))
            .is_file()
    );
    assert!(
        cache_dir
            .join(format!("qnn_mm_{ptag}_m64_k1024_n1024.onnx"))
            .is_file()
    );

    // 3. Large VTCM-tiled DualMatMul [64 x 1536 x 1536] parity vs f64 ref.
    let (dm, dk, dn) = (64usize, 1536usize, 1536usize);
    let dx_f32: Vec<f32> = (0..dm * dk)
        .map(|i| (((i * 7 + 1) % 19) as f32 - 9.0) * 0.01)
        .collect();
    let dw0_f32: Vec<f32> = (0..dk * dn)
        .map(|i| (((i * 11 + 2) % 23) as f32 - 11.0) * 0.008)
        .collect();
    let dw1_f32: Vec<f32> = (0..dk * dn)
        .map(|i| (((i * 19 + 7) % 27) as f32 - 13.0) * 0.008)
        .collect();
    let dw0_f16: Vec<u16> = dw0_f32
        .iter()
        .map(|&v| dubu_core::core::f32_to_f16_bits(v))
        .collect();
    let dw1_f16: Vec<u16> = dw1_f32
        .iter()
        .map(|&v| dubu_core::core::f32_to_f16_bits(v))
        .collect();
    let (dy0, dy1) = exec
        .gemm_dual_f32_with_f16_weights(&dx_f32, &dw0_f16, &dw1_f16, dm, dk, dn)
        .expect("Hexagon HTP VTCM DualMatMul");
    let mut dual_max_err = 0.0f32;
    for row in [0usize, 31, 63] {
        for col in [0usize, 512, 1024, 1535] {
            let e0: f64 = (0..dk)
                .map(|kk| (dx_f32[row * dk + kk] as f64) * (dw0_f32[kk * dn + col] as f64))
                .sum();
            let e1: f64 = (0..dk)
                .map(|kk| (dx_f32[row * dk + kk] as f64) * (dw1_f32[kk * dn + col] as f64))
                .sum();
            dual_max_err = dual_max_err
                .max((dy0[row * dn + col] - e0 as f32).abs())
                .max((dy1[row * dn + col] - e1 as f32).abs());
        }
    }
    assert!(
        dual_max_err < 1e-2,
        "Hexagon HTP VTCM DualMatMul max_err={dual_max_err}"
    );

    eprintln!(
        "[qnn-htp-v81] device='{}' arch={:?} qnn={}.{}.{} shm={} direct_err={max_err:.5} tiled_err={tiled_max_err:.5} dual_err={dual_max_err:.5}",
        cap.device_name,
        exec.htp_arch(),
        info.core_api_version.0,
        info.core_api_version.1,
        info.core_api_version.2,
        exec.has_shared_memory_allocator(),
    );

    // 4. Reload persistent context cache cleanly on a fresh executor.
    let exec2 = windows_ort_qnn::OrtQnnHtpExecutor::try_new(qnn_path, Some(cache_dir.clone()))
        .expect("reload executor");
    let got2 = exec2
        .gemm_f32_with_f16_weights(&x_f32, &w_kn_f16, m, k, n)
        .expect("cached QNN ctx reload");
    assert_eq!(got, got2);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[cfg(target_os = "windows")]
#[test]
fn live_windows_qnn_htp_w8a16_determinism_audit_20x() {
    use crate::npu::backend::GemmExecutor;

    let require_hw = std::env::var("DUBU_REQUIRE_GPU_TESTS").as_deref() == Ok("1");
    let audit_mode = match resolve_audit_npu_mode_from_env() {
        Ok(mode) => mode,
        Err(err) => {
            assert!(!require_hw, "{err}");
            eprintln!("[qnn-htp-audit] skipped: {err}");
            return;
        }
    };
    let Some(cap) = crate::npu::probe::probe_all_npus()
        .into_iter()
        .find(|c| c.available && c.vendor == dubu_core::core::NpuVendor::QualcommHexagon)
    else {
        assert!(
            !require_hw,
            "DUBU_REQUIRE_GPU_TESTS=1 but no Qualcomm Hexagon NPU was probed"
        );
        return;
    };
    let qnn_path = cap.runtime_path.as_ref().expect("QnnHtp.dll path");
    let cache_dir = std::env::temp_dir().join(format!("dubu_qnn_audit_20x_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let exec = windows_ort_qnn::OrtQnnHtpExecutor::try_new(qnn_path, Some(cache_dir.clone()))
        .expect("OrtQnnHtpExecutor::try_new");

    let budget = exec.vtcm_budget();
    let arch = exec.htp_arch().unwrap_or("unknown").to_owned();
    let shm = exec.has_shared_memory_allocator();
    let tier = exec.htp_session_tier();
    let mode_label = audit_npu_mode_label(&audit_mode);

    // W8A16: INT8 weights + FP16 block scales dequantized to FP16, FP16 activations.
    let (m, k, n, bs) = (64usize, 2048usize, 2560usize, 64usize);
    let fixture = build_w8a16_fixture(m, k, n, bs).expect("W8A16 fixture");

    let report = run_determinism_audit(20, m, n, |_iter| {
        exec.gemm_f32_with_q8_weights(
            &fixture.x_f32,
            &fixture.w_q8,
            &fixture.w_scales_f16,
            m,
            k,
            n,
            bs,
        )
    })
    .expect("20x W8A16 determinism audit execution");

    for rec in &report.records {
        eprintln!(
            "[qnn-htp-audit-iter] iter={} sha256={} logit_sha256={} max_abs_diff={:.8e}",
            rec.iteration, rec.output_sha256, rec.logit_sha256, rec.max_abs_diff_vs_baseline
        );
    }
    eprintln!(
        "{}",
        report.telemetry_line(budget.resolved_vtcm_mb, &arch, shm, mode_label)
    );
    eprintln!(
        "[qnn-htp-audit-env] tier={tier} vtcm_source={} vtcm_mb={} weight_budget_bytes={} tile={}x{} device='{}' shape=[{m}x{k}x{n}] bs={bs}",
        budget.source_label(),
        budget.resolved_vtcm_mb,
        budget.direct_weight_budget_bytes,
        budget.tile_k,
        budget.tile_n,
        cap.device_name,
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
    if !report.passed {
        panic!("\n{}", report.failure_details());
    }
    assert_eq!(report.unique_hashes, 1, "output hashes not identical");
    assert_eq!(report.unique_logit_hashes, 1, "logit hashes not identical");
    assert_eq!(report.max_abs_diff, 0.0, "max_abs_diff must be zero");
}
