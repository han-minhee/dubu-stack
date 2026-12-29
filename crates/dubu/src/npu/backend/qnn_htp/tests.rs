use super::*;
use crate::core::{quantize_q4_0_row, quantize_q8_0_row, repack_q4_0, repack_q8_0};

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
        .find(|c| c.available && c.vendor == crate::core::NpuVendor::QualcommHexagon)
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
        .map(|&v| crate::core::f32_to_f16_bits(v))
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
    assert!(cache_dir.join("qnn_mm_m64_k64_n96.onnx").is_file());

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
        .map(|&v| crate::core::f32_to_f16_bits(v))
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
    assert!(cache_dir.join("qnn_dual_m64_k1024_n1024.onnx").is_file());
    assert!(cache_dir.join("qnn_mm_m64_k1024_n1024.onnx").is_file());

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
        .map(|&v| crate::core::f32_to_f16_bits(v))
        .collect();
    let dw1_f16: Vec<u16> = dw1_f32
        .iter()
        .map(|&v| crate::core::f32_to_f16_bits(v))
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
