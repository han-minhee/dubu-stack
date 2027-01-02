use super::*;

#[test]
fn iosurface_stride_and_buckets() {
    assert_eq!(ane_aligned_stride(1, 2), 64);
    assert_eq!(ane_aligned_stride(32, 2), 64);
    assert_eq!(ane_aligned_stride(33, 2), 128);
    assert_eq!(ane_aligned_stride(2048, 2), 4096);
    assert_eq!(select_ane_bucket(1), Some(1));
    assert_eq!(select_ane_bucket(40), Some(64));
    assert_eq!(select_ane_bucket(128), Some(128));
    assert_eq!(select_ane_bucket(256), None);
}

#[test]
fn coreml_mil_fp16_matmul_proto_is_deterministic_and_well_formed() {
    let m1 = build_coreml_fp16_matmul_model(64, 128, 256);
    let m2 = build_coreml_fp16_matmul_model(64, 128, 256);
    assert_eq!(m1, m2);
    // specificationVersion = 7 (field 1 varint = 0x08 0x07)
    assert_eq!(&m1[0..2], &[0x08, 0x07]);
    assert!(m1.windows(b"matmul".len()).any(|w| w == b"matmul"));
    assert!(m1.windows(b"CoreML6".len()).any(|w| w == b"CoreML6"));

    let dual = build_coreml_fp16_dual_matmul_model(64, 128, 256);
    assert!(dual.len() > m1.len());
    assert_eq!(&dual[0..2], &[0x08, 0x07]);
    assert!(dual.windows(b"W1".len()).any(|w| w == b"W1"));
    assert!(dual.windows(b"Y1".len()).any(|w| w == b"Y1"));
}

#[test]
fn tile_ranges_balances_large_llm_dims() {
    assert_eq!(ane_tile_ranges(4096, ANE_MAX_SURFACE_DIM), vec![(0, 4096)]);
    assert_eq!(
        ane_tile_ranges(21504, ANE_MAX_SURFACE_DIM),
        vec![(0, 10752), (10752, 10752)]
    );
    assert_eq!(
        ane_tile_ranges(17000, ANE_MAX_SURFACE_DIM),
        vec![(0, 8500), (8500, 8500)]
    );
    assert_eq!(
        ane_tile_ranges(17001, ANE_MAX_SURFACE_DIM),
        vec![(0, 8501), (8501, 8500)]
    );
    // Long prompts (e.g. M=490) must split into balanced <= ANE_MAX_M_TILE (256) chunks.
    let m490 = ane_tile_ranges(490, ANE_MAX_M_TILE);
    assert_eq!(m490, vec![(0, 245), (245, 245)]);
    assert!(m490.iter().all(|&(_, len)| len <= ANE_MAX_M_TILE));
}

#[test]
fn surface_slot_ffi_layout_and_scratch_reuse() {
    assert_eq!(
        core::mem::size_of::<AneSurfaceSlot>(),
        core::mem::size_of::<i32>()
    );
    assert_eq!(AneSurfaceSlot::X as i32, 0);
    assert_eq!(AneSurfaceSlot::W0 as i32, 1);
    assert_eq!(AneSurfaceSlot::Y0 as i32, 2);
    assert_eq!(AneSurfaceSlot::W1 as i32, 3);
    assert_eq!(AneSurfaceSlot::Y1 as i32, 4);

    let src_u16: Vec<u16> = (0..24).collect();
    let mut scratch = AneConversionScratch::default();
    AneConversionScratch::copy_tile_into(&mut scratch.w0_f16, &src_u16, 6, 1, 2, 2, 3);
    assert_eq!(scratch.w0_f16, vec![8, 9, 10, 14, 15, 16]);
    let ptr_u16 = scratch.w0_f16.as_ptr();
    let cap_u16 = scratch.w0_f16.capacity();

    // Smaller/equal tile reuses the existing allocation without reallocating.
    AneConversionScratch::copy_tile_into(&mut scratch.w0_f16, &src_u16, 6, 0, 2, 1, 2);
    assert_eq!(scratch.w0_f16, vec![1, 2, 7, 8]);
    assert_eq!(scratch.w0_f16.as_ptr(), ptr_u16);
    assert_eq!(scratch.w0_f16.capacity(), cap_u16);

    AneConversionScratch::resize_zeroed(&mut scratch.dequant_w_f16, 128);
    let deq_ptr = scratch.dequant_w_f16.as_ptr();
    let deq_cap = scratch.dequant_w_f16.capacity();
    assert!(scratch.dequant_w_f16.iter().all(|&v| v == 0));
    AneConversionScratch::resize_zeroed(&mut scratch.dequant_w_f16, 64);
    assert_eq!(scratch.dequant_w_f16.len(), 64);
    assert_eq!(scratch.dequant_w_f16.as_ptr(), deq_ptr);
    assert_eq!(scratch.dequant_w_f16.capacity(), deq_cap);

    AneConversionScratch::resize_zeroed(&mut scratch.y0_f32, 32);
    let y0_ptr = scratch.y0_f32.as_ptr();
    AneConversionScratch::resize_zeroed(&mut scratch.y0_f32, 16);
    assert_eq!(scratch.y0_f32.as_ptr(), y0_ptr);
}

#[cfg(target_os = "macos")]
#[test]
fn live_apple_ane_coreml_matmul_and_dual_parity() {
    use super::macos_coreml::AppleAneCoreMlExecutor;
    use crate::npu::backend::GemmExecutor;
    use half::f16;

    let tmp = tempfile::tempdir().unwrap();
    let exec = AppleAneCoreMlExecutor::try_new("test-ane", Some(tmp.path().to_path_buf()))
        .expect("init AppleAneCoreMlExecutor");

    // Test 32-aligned (64x256x192), non-32-aligned (17x50x37), and ANE-dispatched LLM shape
    // (64x1024x1024) + N>16384 and K>16384 tiled shapes.
    for &(m, k, n) in &[(64usize, 256usize, 192usize), (17, 50, 37)] {
        let x_f32: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.025)
            .collect();
        let w0_f16: Vec<u16> = (0..k * n)
            .map(|i| f16::from_f32((((i * 13 + 5) % 31) as f32 - 15.0) * 0.02).to_bits())
            .collect();
        let w1_f16: Vec<u16> = (0..k * n)
            .map(|i| f16::from_f32((((i * 19 + 7) % 27) as f32 - 13.0) * 0.02).to_bits())
            .collect();
        let x_f16: Vec<u16> = x_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();

        let mut ref0 = vec![0.0f64; m * n];
        let mut ref1 = vec![0.0f64; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut s0 = 0.0f64;
                let mut s1 = 0.0f64;
                for kk in 0..k {
                    let xv = f16::from_bits(x_f16[row * k + kk]).to_f32() as f64;
                    s0 += xv * (f16::from_bits(w0_f16[kk * n + col]).to_f32() as f64);
                    s1 += xv * (f16::from_bits(w1_f16[kk * n + col]).to_f32() as f64);
                }
                ref0[row * n + col] = s0;
                ref1[row * n + col] = s1;
            }
        }

        let y_f16 = exec
            .gemm_f16(&x_f16, &w0_f16, m, k, n)
            .expect("ANE gemm_f16");
        let err_f16 = y_f16
            .iter()
            .zip(ref0.iter())
            .map(|(&g, &r)| (f16::from_bits(g).to_f32() as f64 - r).abs())
            .fold(0.0f64, f64::max);
        assert!(
            err_f16 < 1e-2,
            "ANE gemm_f16 [{m}x{k}x{n}] max_abs_err={err_f16:.6} >= 1e-2"
        );

        let y_f32 = exec
            .gemm_f32_with_f16_weights(&x_f32, &w0_f16, m, k, n)
            .expect("ANE gemm_f32_with_f16_weights");
        let err_f32 = y_f32
            .iter()
            .zip(ref0.iter())
            .map(|(&g, &r)| (g as f64 - r).abs())
            .fold(0.0f64, f64::max);
        assert!(
            err_f32 < 1e-2,
            "ANE gemm_f32_with_f16_weights [{m}x{k}x{n}] max_abs_err={err_f32:.6} >= 1e-2"
        );

        let (dy0, dy1) = exec
            .gemm_dual_f32_with_f16_weights(&x_f32, &w0_f16, &w1_f16, m, k, n)
            .expect("ANE gemm_dual_f32_with_f16_weights");
        let err_d0 = dy0
            .iter()
            .zip(ref0.iter())
            .map(|(&g, &r)| (g as f64 - r).abs())
            .fold(0.0f64, f64::max);
        let err_d1 = dy1
            .iter()
            .zip(ref1.iter())
            .map(|(&g, &r)| (g as f64 - r).abs())
            .fold(0.0f64, f64::max);
        assert!(
            err_d0 < 1e-2 && err_d1 < 1e-2,
            "ANE dual [{m}x{k}x{n}] err_d0={err_d0:.6} err_d1={err_d1:.6}"
        );
    }

    // Verify real LLM projection shape dispatches to MLNeuralEngineComputeDevice via MLComputePlan.
    {
        let (m, k, n) = (128usize, 2560usize, 1024usize);
        let x_f32: Vec<f32> = (0..m * k)
            .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.01)
            .collect();
        let w_f16: Vec<u16> = (0..k * n)
            .map(|i| f16::from_f32((((i * 7 + 3) % 19) as f32 - 9.0) * 0.01).to_bits())
            .collect();
        let y_f32 = exec
            .gemm_f32_with_f16_weights(&x_f32, &w_f16, m, k, n)
            .expect("ANE LLM shape gemm");
        // Spot-check 32 rows x 16 cols vs CPU f64 reference.
        let mut max_err = 0.0f64;
        for r in (0..m).step_by(4) {
            for c in (0..n).step_by(64) {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    let xv = f16::from_f32(x_f32[r * k + kk]).to_f32() as f64;
                    let wv = f16::from_bits(w_f16[kk * n + c]).to_f32() as f64;
                    acc += xv * wv;
                }
                max_err = max_err.max((y_f32[r * n + c] as f64 - acc).abs());
            }
        }
        assert!(max_err < 1e-2, "ANE [{m}x{k}x{n}] max_err={max_err:.6}");
        let dev_desc = exec
            .preferred_compute_device(m, k, n, false)
            .expect("preferred_compute_device");
        println!(
            "[apple-ane-parity] shape=[{m}x{k}x{n}] preferred_device={dev_desc} max_err={max_err:.6}"
        );
        #[cfg(target_arch = "aarch64")]
        assert!(
            dev_desc.contains("MLNeuralEngineComputeDevice"),
            "expected MLNeuralEngineComputeDevice for [{m}x{k}x{n}], got {dev_desc}"
        );
    }

    // Verify N > 16384 and K > 16384 balanced IOSurface tiling parity (e.g. Gemma-4-31B 21504).
    for &(m, k, n) in &[(16usize, 64usize, 17000usize), (16, 17000, 64)] {
        let x_f32: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13 + 7) % 17) as f32 - 8.0) * 0.005)
            .collect();
        let w_f16: Vec<u16> = (0..k * n)
            .map(|i| f16::from_f32((((i * 5 + 1) % 15) as f32 - 7.0) * 0.005).to_bits())
            .collect();
        let y_f32 = exec
            .gemm_f32_with_f16_weights(&x_f32, &w_f16, m, k, n)
            .expect("ANE tiled >16384 gemm");
        let mut max_err = 0.0f64;
        for r in 0..m {
            for c in (0..n).step_by((n / 32).max(1)) {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    let xv = f16::from_f32(x_f32[r * k + kk]).to_f32() as f64;
                    let wv = f16::from_bits(w_f16[kk * n + c]).to_f32() as f64;
                    acc += xv * wv;
                }
                max_err = max_err.max((y_f32[r * n + c] as f64 - acc).abs());
            }
        }
        println!("[apple-ane-tiled] shape=[{m}x{k}x{n}] max_err={max_err:.6}");
        assert!(
            max_err < 1e-2,
            "ANE tiled [{m}x{k}x{n}] max_err={max_err:.6} >= 1e-2"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn live_apple_ane_concurrent_gpu_npu_branch_split() {
    use super::macos_coreml::AppleAneCoreMlExecutor;
    use crate::npu::{ArtifactCache, NpuSession, probe_npu};
    use dubu_core::core::{NpuCalibration, NpuMode, NpuOffloadConfig};
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_models::models::npu_bridge::linear_pair_gpu_npu;
    use dubu_models::models::scratch::WeightMatrix;
    use std::sync::Arc;

    let dev = Device::init(BackendPreference::Auto).expect("init Metal device");
    let tmp = tempfile::tempdir().unwrap();
    let exec = AppleAneCoreMlExecutor::try_new("test-ane-split", Some(tmp.path().to_path_buf()))
        .expect("init AppleAneCoreMlExecutor");
    let cap = probe_npu();
    assert!(cap.available && cap.supports_raw_gemm);

    let cfg = NpuOffloadConfig {
        mode: NpuMode::Hybrid,
        prefill_min_batch: 32,
        parallel_split: true,
        min_speedup_ratio: 1.0,
        ..NpuOffloadConfig::default()
    };
    let cal = NpuCalibration {
        hardware_fingerprint: cap.fingerprint.clone(),
        gpu_prefill_gflops: 1500.0,
        npu_prefill_gflops: 2800.0,
        handoff_overhead_us: 150.0,
        recommended_prefill_min_batch: 32,
        ..NpuCalibration::default()
    };
    let cache = ArtifactCache::new(tmp.path());
    let session = NpuSession::from_parts(cap, cfg, cal, cache, Some(Arc::new(exec)));

    // Shape chosen so batch*rows*cols >= 128*2048*2048/4 -> wait: Hybrid parallel split
    // requires mac_work >= 128 * 2048 * 2048 = 536_870_912: 128 * 2048 * 2048 satisfies it!
    let (batch, rows, cols) = (128usize, 2048usize, 2048usize);
    let w1: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 13) % 41) as f32 - 20.0) * 0.005)
        .collect();
    let w2: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 17) % 37) as f32 - 18.0) * 0.005)
        .collect();
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| (((i * 7) % 31) as f32 - 15.0) * 0.005)
        .collect();

    let wa = WeightMatrix::F32 {
        buf: dev.create_f32(&w1),
        rows,
        cols,
    };
    let wb = WeightMatrix::F32 {
        buf: dev.create_f32(&w2),
        rows,
        cols,
    };
    let x_buf = dev.create_f32(&x);
    let partial = dev.empty_f32(batch * cols.max(rows) * 4);
    let ref_a = dev.empty_f32(batch * rows);
    let ref_b = dev.empty_f32(batch * rows);
    wa.linear(&dev, &x_buf, &ref_a, &partial, batch);
    wb.linear(&dev, &x_buf, &ref_b, &partial, batch);

    let out_a = dev.empty_f32(batch * rows);
    let out_b = dev.empty_f32(batch * rows);
    linear_pair_gpu_npu(
        &dev,
        Some(&session),
        &wa,
        &wb,
        &x_buf,
        &out_a,
        &out_b,
        &partial,
        batch,
        false,
    );

    let ga = dev.read_f32(&ref_a).unwrap();
    let gb = dev.read_f32(&ref_b).unwrap();
    let ca = dev.read_f32(&out_a).unwrap();
    let cb = dev.read_f32(&out_b).unwrap();
    let err_a = ga
        .iter()
        .zip(ca.iter())
        .map(|(u, v)| (u - v).abs())
        .fold(0.0f32, f32::max);
    let err_b = gb
        .iter()
        .zip(cb.iter())
        .map(|(u, v)| (u - v).abs())
        .fold(0.0f32, f32::max);
    let st = session.stats();
    println!(
        "[apple-ane-concurrent-split] shape=[{batch}x{cols}x{rows}] gemm_ops={} concurrent={} fallbacks={} err_a={err_a:.6} err_b={err_b:.6}",
        st.gemm_ops_offloaded, st.concurrent_branch_ops, st.fallback_count
    );
    assert!(
        st.gemm_ops_offloaded >= 1,
        "expected gemm_ops_offloaded >= 1"
    );
    assert!(
        st.concurrent_branch_ops >= 1,
        "expected concurrent_branch_ops >= 1"
    );
    assert_eq!(st.fallback_count, 0, "expected zero fallbacks");
    assert!(err_a < 1e-2 && err_b < 1e-2, "err_a={err_a} err_b={err_b}");
}
