use super::*;
use dubu_core::core::{
    f16_bits_to_f32, f32_to_f16_bits, quantize_q4_0_row, quantize_q8_0_row, repack_q4_0,
    repack_q8_0,
};

#[test]
fn intel_npu_buckets_usm_alignment_and_packing() {
    assert_eq!(select_intel_bucket(1), Some(1));
    assert_eq!(select_intel_bucket(24), Some(32));
    assert_eq!(select_intel_bucket(128), Some(128));
    assert_eq!(select_intel_bucket(300), None);

    assert_eq!(intel_usm_aligned_bytes(1), 64);
    assert_eq!(intel_usm_aligned_bytes(64), 64);
    assert_eq!(intel_usm_aligned_bytes(65), 128);

    let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.1).collect();
    let raw_q8 = quantize_q8_0_row(&src).unwrap();
    let rep_q8 = repack_q8_0(&raw_q8, 1, 64).unwrap();
    let packed_w8 = pack_q8_0_for_intel_npu(
        &rep_q8.qs,
        &rep_q8.scales,
        1,
        64,
        16,
        rep_q8.scales_per_row_u32,
    )
    .unwrap();
    assert_eq!(packed_w8.weights_i8.len(), 64);
    assert_eq!(packed_w8.block_scales_f16.len(), 2);
    assert_eq!(packed_w8.block_scales_f32.len(), 2);

    let raw_q4 = quantize_q4_0_row(&src).unwrap();
    let rep_q4 = repack_q4_0(&raw_q4, 1, 64).unwrap();
    let packed_w4 =
        pack_q4_0_for_intel_npu(&rep_q4.qs, &rep_q4.scales, 1, 64, rep_q4.scales_per_row_u32)
            .unwrap();
    assert_eq!(packed_w4.nibbles_u8.len(), 32);
    assert_eq!(packed_w4.block_scales_f16.len(), 2);
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
#[test]
fn intel_openvino_npu_live_f16_single_dual_tiled_and_cache_parity() {
    use crate::npu::backend::GemmExecutor;
    use crate::npu::cache::ArtifactCache;

    let require_live = std::env::var("DUBU_REQUIRE_NPU_TESTS")
        .or_else(|_| std::env::var("DUBU_REQUIRE_GPU_TESTS"))
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

    let tmp = tempfile::tempdir().unwrap();
    let exec = match IntelOpenVinoNpuExecutor::try_new(
        None,
        Some("test-intel-ov-npu".to_owned()),
        Some(tmp.path().to_path_buf()),
    ) {
        Ok(e) => e,
        Err(err) => {
            assert!(
                !require_live,
                "Intel OpenVINO NPU required by DUBU_REQUIRE_GPU_TESTS/DUBU_REQUIRE_NPU_TESTS but failed: {err}"
            );
            eprintln!("[intel-npu-parity] skipped (no live Intel OpenVINO NPU on host: {err})");
            return;
        }
    };

    let info = exec.device_info();
    eprintln!(
        "[intel-npu-parity] device=\"{}\" driver={:?} mem_bytes={:?} usm={} backend={}",
        info.full_device_name,
        info.driver_version,
        info.total_mem_bytes,
        info.has_remote_context_usm,
        exec.name()
    );

    let ref_matmul_f64 =
        |x_f32: &[f32], w_kn_f16: &[u16], m: usize, k: usize, n: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f64;
                    for p in 0..k {
                        let xv = f16_bits_to_f32(f32_to_f16_bits(x_f32[i * k + p])) as f64;
                        let wv = f16_bits_to_f32(w_kn_f16[p * n + j]) as f64;
                        acc += xv * wv;
                    }
                    out[i * n + j] = acc as f32;
                }
            }
            out
        };

    // 1. Single FP16 MatMul [64, 512] x [512, 512]
    let (m, k, n) = (64usize, 512usize, 512usize);
    let x: Vec<f32> = (0..m * k)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.025)
        .collect();
    let w0: Vec<u16> = (0..k * n)
        .map(|i| f32_to_f16_bits((((i * 13 + 5) % 31) as f32 - 15.0) * 0.02))
        .collect();
    let w1: Vec<u16> = (0..k * n)
        .map(|i| f32_to_f16_bits((((i * 19 + 7) % 27) as f32 - 13.0) * 0.02))
        .collect();

    let y0 = exec.gemm_f32_with_f16_weights(&x, &w0, m, k, n).unwrap();
    let ref0 = ref_matmul_f64(&x, &w0, m, k, n);
    let err_single = y0
        .iter()
        .zip(ref0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err_single < 1e-2,
        "single FP16 MatMul max_abs_err={err_single:.5} >= 1e-2"
    );

    // 2. Dual FP16 MatMul [64, 512] x ([512, 512], [512, 512])
    let (dy0, dy1) = exec
        .gemm_dual_f32_with_f16_weights(&x, &w0, &w1, m, k, n)
        .unwrap();
    let ref1 = ref_matmul_f64(&x, &w1, m, k, n);
    let err_dual0 = dy0
        .iter()
        .zip(ref0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let err_dual1 = dy1
        .iter()
        .zip(ref1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err_dual0 < 1e-2 && err_dual1 < 1e-2,
        "dual FP16 MatMul max_abs_err=({err_dual0:.5}, {err_dual1:.5}) >= 1e-2"
    );

    // 3. M-chunked MatMul (M=300 > 256)
    let m_big = 300usize;
    let x_big: Vec<f32> = (0..m_big * 128)
        .map(|i| (((i * 11 + 1) % 23) as f32 - 11.0) * 0.03)
        .collect();
    let w_big: Vec<u16> = (0..128 * 128)
        .map(|i| f32_to_f16_bits((((i * 7 + 3) % 19) as f32 - 9.0) * 0.03))
        .collect();
    let y_big = exec
        .gemm_f32_with_f16_weights(&x_big, &w_big, m_big, 128, 128)
        .unwrap();
    let ref_big = ref_matmul_f64(&x_big, &w_big, m_big, 128, 128);
    let err_big = y_big
        .iter()
        .zip(ref_big.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err_big < 1e-2,
        "M=300 tiled FP16 MatMul max_abs_err={err_big:.5} >= 1e-2"
    );

    // 4. Warm ArtifactCache reload (.dubu-npu persisted & re-imported via ov_core_import_model)
    let cache = ArtifactCache::new(tmp.path());
    assert!(
        cache.total_bytes() > 0,
        "expected compiled Intel NPU blob persisted in ArtifactCache"
    );
    let exec2 = IntelOpenVinoNpuExecutor::try_new(
        None,
        Some("test-intel-ov-npu".to_owned()),
        Some(tmp.path().to_path_buf()),
    )
    .unwrap();
    let y0_warm = exec2.gemm_f32_with_f16_weights(&x, &w0, m, k, n).unwrap();
    let err_warm = y0_warm
        .iter()
        .zip(ref0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err_warm < 1e-2,
        "warm cached FP16 MatMul max_abs_err={err_warm:.5} >= 1e-2"
    );

    eprintln!(
        "[intel-npu-parity] PASS single={err_single:.5} dual=({err_dual0:.5},{err_dual1:.5}) tiled_m300={err_big:.5} warm_cache={err_warm:.5} cache_bytes={}",
        cache.total_bytes()
    );
}

#[test]
fn intel_scratch_buffers_reuse_capacity() {
    let mut scratch = IntelScratchBuffers::default();
    let x_ptr = scratch.ensure_x_f16(1024).as_ptr();
    let xp_ptr = scratch.ensure_x_padded(2048).as_ptr();
    let y_ptr = scratch.ensure_y_f16(512).as_ptr();
    assert_eq!(scratch.x_f16.capacity(), 1024);
    assert_eq!(scratch.x_padded.capacity(), 2048);
    assert_eq!(scratch.y_f16.capacity(), 512);

    // Smaller requests must reuse the exact same backing allocations without reallocating.
    assert_eq!(scratch.ensure_x_f16(256).as_ptr(), x_ptr);
    assert_eq!(scratch.ensure_x_padded(512).as_ptr(), xp_ptr);
    assert_eq!(scratch.ensure_y_f16(128).as_ptr(), y_ptr);
    assert_eq!(scratch.x_f16.len(), 1024);
    assert_eq!(scratch.ensure_x_f16(256).len(), 256);
}

#[test]
fn intel_quant_env_var_and_q4_q8_dequant_fallback_parity() {
    assert!(quant_graphs_enabled_from_val(None));
    assert!(quant_graphs_enabled_from_val(Some("1")));
    assert!(!quant_graphs_enabled_from_val(Some("0")));

    let (m, k, n, bs) = (4usize, 64usize, 8usize, 32usize);
    let k_blocks = k.div_ceil(bs);
    let block_bytes = (bs * 4).div_ceil(8);
    let x: Vec<f32> = (0..m * k)
        .map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.04)
        .collect();

    // Q4_0 W4A16 unpack vs FP16 dequant fallback parity.
    let mut w_q4_packed = vec![0u8; n * k_blocks * block_bytes];
    let mut w_q4_scales = vec![0u16; n * k_blocks];
    let mut w4_ref = vec![0.0f64; k * n];
    for r in 0..n {
        for b in 0..k_blocks {
            let s_bits = f32_to_f16_bits(0.025 + ((r + b * 3) % 5) as f32 * 0.005);
            let s_f32 = f16_bits_to_f32(s_bits);
            w_q4_scales[r * k_blocks + b] = s_bits;
            for i in 0..bs {
                let q_u4 = ((r * 7 + b * 5 + i * 3) % 16) as u8;
                let idx = (r * k_blocks + b) * block_bytes + (i / 2);
                if i % 2 == 0 {
                    w_q4_packed[idx] |= q_u4;
                } else {
                    w_q4_packed[idx] |= q_u4 << 4;
                }
                w4_ref[(b * bs + i) * n + r] = (s_f32 * ((q_u4 as i32 - 8) as f32)) as f64;
            }
        }
    }
    let (wq_i8, ws_kn) = unpack_q4_to_w4a16_kn(&w_q4_packed, &w_q4_scales, k, n, bs).unwrap();
    let w4_f16 = dequant_q4_packed_to_f16_kn(&w_q4_packed, &w_q4_scales, k, n, bs).unwrap();
    for c in 0..k {
        for r in 0..n {
            let d_w4 = f16_bits_to_f32(ws_kn[(c / bs) * n + r]) * wq_i8[c * n + r] as f32;
            let d_f16 = f16_bits_to_f32(w4_f16[c * n + r]);
            assert!(
                (d_w4 - d_f16).abs() < 1e-3,
                "W4A16 vs FP16 fallback mismatch at ({c},{r}): {d_w4} vs {d_f16}"
            );
        }
    }

    // Q8_0 dequant fallback + W8A8 packing math parity.
    let mut w_q8 = vec![0i8; n * k];
    let mut w_q8_scales = vec![0u16; n * k_blocks];
    let mut w8_ref = vec![0.0f64; k * n];
    for r in 0..n {
        for b in 0..k_blocks {
            let s_bits = f32_to_f16_bits(0.015 + ((r * 3 + b) % 5) as f32 * 0.004);
            let s_f32 = f16_bits_to_f32(s_bits);
            w_q8_scales[r * k_blocks + b] = s_bits;
            for i in 0..bs {
                let q = (((r * 13 + b * 17 + i * 5) % 127) as i32 - 63) as i8;
                w_q8[r * k + b * bs + i] = q;
                w8_ref[(b * bs + i) * n + r] = (s_f32 * q as f32) as f64;
            }
        }
    }
    let w8_f16 = dequant_q8_to_f16_kn(&w_q8, &w_q8_scales, k, n, bs).unwrap();
    let (x_q, x_s) = quantize_activations_per_row_i8(&x, m, 32, k);
    let (w_q_kn, w_s_n) = pack_w8_weights_per_channel_kn(&w_q8, &w_q8_scales, k, n, bs).unwrap();

    for i in 0..m {
        let sx = f16_bits_to_f32(x_s[i]) as f64;
        for j in 0..n {
            let sw = f16_bits_to_f32(w_s_n[j]) as f64;
            let mut acc_ref = 0.0f64;
            let mut acc_f16 = 0.0f64;
            let mut acc_w8 = 0.0f64;
            for c in 0..k {
                acc_ref += x[i * k + c] as f64 * w8_ref[c * n + j];
                acc_f16 += x[i * k + c] as f64 * f16_bits_to_f32(w8_f16[c * n + j]) as f64;
                acc_w8 += (x_q[i * k + c] as f64 * sx) * (w_q_kn[c * n + j] as f64 * sw);
            }
            assert!(
                (acc_ref - acc_f16).abs() < 2e-3,
                "Q8 FP16 fallback mismatch at ({i},{j}): ref={acc_ref} got={acc_f16}"
            );
            assert!(
                (acc_ref - acc_w8).abs() < 0.15,
                "Q8 W8A8 mismatch at ({i},{j}): ref={acc_ref} got={acc_w8}"
            );
        }
    }
    assert!(x_s[m..].iter().all(|&s| s == 0));
}

fn assert_axis_plan(dim: usize, slices: &[IntelSlice], canonical: bool, max_allowed: usize) {
    assert!(!slices.is_empty(), "dim {dim} had no slices");
    let mut cursor = 0usize;
    for s in slices {
        assert_eq!(s.offset, cursor, "gap/overlap at dim {dim}: {slices:?}");
        assert!(s.len > 0, "empty slice at dim {dim}");
        assert!(s.len <= s.static_dim, "slice len > static_dim at dim {dim}");
        assert!(
            s.static_dim <= max_allowed,
            "tile {} exceeds {max_allowed} at dim {dim}",
            s.static_dim
        );
        assert!(s.len <= INTEL_STATIC_TILE_LARGE.max(INTEL_LEGACY_TILE_DIM));
        if canonical {
            assert!(
                s.static_dim == INTEL_STATIC_TILE_SMALL || s.static_dim == INTEL_STATIC_TILE_LARGE,
                "non-canonical static_dim {} at dim {dim}",
                s.static_dim
            );
        }
        cursor += s.len;
    }
    assert_eq!(cursor, dim, "incomplete coverage at dim {dim}: {slices:?}");
}

#[test]
fn intel_kn_tile_planner_covers_all_dims_with_canonical_static_slices() {
    let dims = [
        512usize, 2048, 3072, 4096, 5000, 5376, 6144, 8192, 9728, 12288, 14336,
    ];
    for dim in dims {
        for mode in [
            IntelTileMode::Auto,
            IntelTileMode::Static2048,
            IntelTileMode::Static4096,
        ] {
            let slices = plan_intel_dim_tiles(dim, mode);
            assert_axis_plan(dim, &slices, true, INTEL_STATIC_TILE_LARGE);
            let distinct: std::collections::BTreeSet<usize> =
                slices.iter().map(|s| s.static_dim).collect();
            assert!(
                distinct.len() <= 2,
                "mode {mode:?} dim {dim} has too many static shapes: {distinct:?}"
            );
        }
        let legacy = plan_intel_dim_tiles(dim, IntelTileMode::Legacy5376);
        assert_axis_plan(dim, &legacy, false, INTEL_LEGACY_TILE_DIM);
    }

    // Spot-check auto decomposition:
    // 5376 -> 4096 + 1280(pad 2048), 6144 -> 4096 + 2048, 8192 -> 2 x 4096.
    let p5376 = plan_intel_kn_tiles_with_mode(5376, 5376, IntelTileMode::Auto);
    assert_eq!(p5376.k_slices.len(), 2);
    assert_eq!((p5376.k_slices[0].offset, p5376.k_slices[0].len), (0, 4096));
    assert_eq!(
        (p5376.k_slices[1].offset, p5376.k_slices[1].len),
        (4096, 1280)
    );
    assert_eq!(p5376.k_slices[1].static_dim, 2048);
    assert!(!p5376.is_identity_single());

    let p6144 = plan_intel_kn_tiles_with_mode(6144, 6144, IntelTileMode::Auto);
    assert_eq!(p6144.k_slices.len(), 2);
    assert_eq!(
        p6144.k_slices[1],
        IntelSlice {
            offset: 4096,
            len: 2048,
            static_dim: 2048
        }
    );

    let p8192 = plan_intel_kn_tiles_with_mode(8192, 8192, IntelTileMode::Auto);
    assert_eq!(p8192.k_slices.len(), 2);
    assert!(
        p8192
            .k_slices
            .iter()
            .all(|s| s.static_dim == 4096 && s.len == 4096)
    );

    let p9728 = plan_intel_kn_tiles_with_mode(9728, 9728, IntelTileMode::Auto);
    assert_eq!(p9728.k_slices.len(), 3);
    assert_eq!(p9728.k_slices[2].len, 1536);
    assert_eq!(p9728.k_slices[2].static_dim, 2048);

    let p14336 = plan_intel_kn_tiles_with_mode(14336, 14336, IntelTileMode::Auto);
    assert_eq!(p14336.k_slices.len(), 4);
    assert_eq!(
        p14336.k_slices[3],
        IntelSlice {
            offset: 12288,
            len: 2048,
            static_dim: 2048
        }
    );
    assert!(p14336.total_tiles() <= 16);

    // Default `plan_intel_kn_tiles` must match the active default mode (auto in clean env).
    let active = plan_intel_kn_tiles(5376, 9728);
    let expected = plan_intel_kn_tiles_with_mode(5376, 9728, active.mode);
    assert_eq!(active, expected);
}

#[test]
fn intel_tile_mode_env_parsing_and_wrapper_overhead_stats() {
    assert_eq!(intel_tile_mode_from_val(None), IntelTileMode::Legacy5376);
    assert_eq!(
        intel_tile_mode_from_val(Some("")),
        IntelTileMode::Legacy5376
    );
    assert_eq!(intel_tile_mode_from_val(Some("auto")), IntelTileMode::Auto);
    assert_eq!(
        intel_tile_mode_from_val(Some("2048")),
        IntelTileMode::Static2048
    );
    assert_eq!(
        intel_tile_mode_from_val(Some("4096")),
        IntelTileMode::Static4096
    );
    assert_eq!(
        intel_tile_mode_from_val(Some("legacy5376")),
        IntelTileMode::Legacy5376
    );
    assert_eq!(
        intel_tile_mode_from_val(Some(" LEGACY5376 ")),
        IntelTileMode::Legacy5376
    );
    assert_eq!(
        intel_tile_mode_from_val(Some("bogus")),
        IntelTileMode::Legacy5376
    );

    let mut stats = OvWrapperOverheadStats::default();
    stats.record_tile(100, 1_000, 50);
    stats.record_tile(200, 2_000, 150);
    assert_eq!(stats.calls, 2);
    assert_eq!(stats.tiles, 2);
    assert_eq!(stats.pack_ns, 300);
    assert_eq!(stats.infer_ns, 3_000);
    assert_eq!(stats.unpack_ns, 200);
    assert_eq!(stats.wrapper_ns(), 500);
    assert_eq!(stats.total_ns(), 3_500);
    assert!((stats.wrapper_fraction() - 500.0 / 3500.0).abs() < 1e-9);
    stats.add_pack_ns(50);
    stats.add_unpack_ns(25);
    assert_eq!(stats.pack_ns, 350);
    assert_eq!(stats.unpack_ns, 225);
    let line = stats.telemetry_line();
    assert!(line.contains("[dubu-npu-profile] intel_npu wrapper"));
    assert!(line.contains("calls=2"));
    assert!(line.contains("tiles=2"));
    assert!(line.contains("pack_us="));
    assert!(line.contains("infer_us="));
    assert!(line.contains("unpack_us="));
}

#[test]
fn intel_tile_scratch_buffers_reuse_without_reallocation() {
    let mut scratch = IntelScratchBuffers::default();
    let x_ptr = scratch.ensure_x_tile_f16(4096).as_ptr();
    let w_ptr = scratch.ensure_w_tile_f16(2048).as_ptr();
    assert_eq!(scratch.ensure_x_tile_f16(1024).as_ptr(), x_ptr);
    assert_eq!(scratch.ensure_w_tile_f16(512).as_ptr(), w_ptr);
    assert_eq!(scratch.x_tile_f16.len(), 4096);
    assert_eq!(scratch.w_tile_f16.len(), 2048);
}
