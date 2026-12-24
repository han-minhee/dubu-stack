use super::*;
use crate::core::{quantize_q4_0_row, quantize_q8_0_row, repack_q4_0, repack_q8_0};

#[test]
fn qnn_bucket_selection_and_packing() {
    assert_eq!(select_static_bucket(1), Some(1));
    assert_eq!(select_static_bucket(64), Some(64));
    assert_eq!(select_static_bucket(100), Some(128));
    assert_eq!(select_static_bucket(512), None);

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
    let Some(cap) = crate::npu::probe::probe_all_npus()
        .into_iter()
        .find(|c| c.available && c.vendor == crate::core::NpuVendor::QualcommHexagon)
    else {
        return;
    };
    let qnn_path = cap.runtime_path.as_ref().expect("QnnHtp.dll path");
    let info = query_qnn_provider_info(qnn_path).expect("query_qnn_provider_info");
    assert_eq!(info.backend_id, 6);
    assert_eq!(info.provider_name, "HTP_QTI_AISW");
    assert_eq!(info.core_api_version.0, 2);

    let cache_dir = std::env::temp_dir().join("dubu_qnn_ort_unit_test");
    let _ = std::fs::remove_dir_all(&cache_dir);
    let exec = windows_ort_qnn::OrtQnnHtpExecutor::try_new(qnn_path, Some(cache_dir.clone()))
        .expect("OrtQnnHtpExecutor::try_new");

    // Asymmetric non-square matrix [48 x 64 x 96] to validate bucket padding & transpose convention.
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
            let expected: f32 = (0..k)
                .map(|kk| x_f32[row * k + kk] * w_kn_f32[kk * n + col])
                .sum();
            let diff = (got[row * n + col] - expected).abs();
            if diff > max_err {
                max_err = diff;
            }
        }
    }
    assert!(max_err < 1e-2, "Hexagon HTP FP16 GEMM max_err={max_err}");

    // Verify persistent context cache was created on disk and reloads cleanly on a fresh executor.
    assert!(cache_dir.join("qnn_mm_m64_k64_n96.onnx").is_file());
    let exec2 = windows_ort_qnn::OrtQnnHtpExecutor::try_new(qnn_path, Some(cache_dir.clone()))
        .expect("reload executor");
    let got2 = exec2
        .gemm_f32_with_f16_weights(&x_f32, &w_kn_f16, m, k, n)
        .expect("cached QNN ctx reload");
    assert_eq!(got, got2);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
