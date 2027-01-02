use super::*;
use dubu_core::core::{DType, NpuCalibration, NpuMode, NpuOffloadConfig, NpuPowerProfile};

#[test]
fn tiled_dequant_q4_and_q8_match_naive_reference_bit_exact() {
    use dubu_core::core::{f16_bits_to_f32, f32_to_f16_bits};
    let (rows, cols, bs) = (37usize, 70usize, 32usize);
    let n_blocks = cols.div_ceil(bs);
    let block_bytes = (bs * 4).div_ceil(8);
    let scales: Vec<u16> = (0..rows * n_blocks)
        .map(|i| f32_to_f16_bits(((i % 13) as f32 + 1.0) * 0.03125))
        .collect();
    let q8: Vec<i8> = (0..rows * cols).map(|i| ((i * 37) % 251) as i8).collect();
    let got_q8 = dequant_q8_to_f16_kn_tiled(&q8, &scales, cols, rows, bs);
    for c in 0..cols {
        let blk = c / bs;
        for r in 0..rows {
            let d = f16_bits_to_f32(scales[r * n_blocks + blk]);
            let want = f32_to_f16_bits(d * (q8[r * cols + c] as f32));
            assert_eq!(got_q8[c * rows + r], want, "q8 mismatch at ({c},{r})");
        }
    }
    let q4: Vec<u8> = (0..rows * n_blocks * block_bytes)
        .map(|i| ((i * 53 + 17) & 0xff) as u8)
        .collect();
    let got_q4 = dequant_q4_packed_to_f16_kn_tiled(&q4, &scales, cols, rows, bs);
    for c in 0..cols {
        let blk = c / bs;
        let within = c % bs;
        let byte_idx = within / 2;
        let hi = (within & 1) == 1;
        for r in 0..rows {
            let d = f16_bits_to_f32(scales[r * n_blocks + blk]);
            let byte = q4[(r * n_blocks + blk) * block_bytes + byte_idx];
            let nib = if hi { byte >> 4 } else { byte & 0x0F };
            let want = f32_to_f16_bits(d * ((nib as i32 - 8) as f32));
            assert_eq!(got_q4[c * rows + r], want, "q4 mismatch at ({c},{r})");
        }
    }
}

#[test]
fn should_skip_warmup_calibration_when_cached_or_off() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cfg = NpuOffloadConfig {
        mode: NpuMode::Prefill,
        cache_dir: Some(tmp.path().to_path_buf()),
        ..Default::default()
    };
    let session = NpuSession::with_reference_executor(cfg);
    let cal_path = tmp.path().join("npu-calibration.json");
    let pre = NpuCalibration {
        hardware_fingerprint: session.capability.fingerprint.clone(),
        gpu_prefill_gflops: 1234.0,
        npu_prefill_gflops: 5678.0,
        handoff_overhead_us: 12.0,
        recommended_prefill_min_batch: 64,
        ..NpuCalibration::default()
    };
    pre.save_to_file(&cal_path).expect("save pre-cached cal");
    assert!(session.should_skip_warmup_calibration());

    let off_session = NpuSession::with_reference_executor(NpuOffloadConfig {
        mode: NpuMode::Off,
        cache_dir: Some(tmp.path().to_path_buf()),
        ..Default::default()
    });
    assert!(off_session.should_skip_warmup_calibration());
}

#[test]
fn shared_backend_helpers_cover_profile_tiles_and_guard() {
    assert_eq!(balanced_tile_ranges(0, 4096), vec![]);
    assert_eq!(balanced_tile_ranges(4096, 4096), vec![(0, 4096)]);
    assert_eq!(
        balanced_tile_ranges(5376, 4096),
        vec![(0, 2688), (2688, 2688)]
    );
    assert_eq!(
        balanced_tile_ranges(21504, 16384),
        vec![(0, 10752), (10752, 10752)]
    );
    assert!(is_numerical_guard_error("XDNA2 bfp16ebs8 guard: clipped"));
    assert!(is_numerical_guard_error("outlier guard triggered"));
    assert!(!is_numerical_guard_error("device lost"));
    assert!(!qnn_htp_shape_allowed(128, 9728, 2560));
    assert!(!qnn_htp_shape_allowed(128, 2560, 9728));
    assert!(qnn_htp_shape_allowed(256, 4096, 4096));
    assert!(qnn_htp_shape_allowed(256, 5376, 5376));
    assert!(qnn_htp_shape_allowed(128, 2048, 2048));
    let prev = active_npu_power_profile();
    set_active_npu_power_profile(NpuPowerProfile::MaxPerf);
    assert_eq!(active_power_profile_tag(), "maxperf");
    set_active_npu_power_profile(NpuPowerProfile::Eco);
    assert_eq!(active_power_profile_tag(), "eco");
    set_active_npu_power_profile(prev);
    let prev_ram = max_npu_ram_bytes_hint() as u64;
    set_max_npu_ram_bytes_hint(1024);
    assert_eq!(max_npu_ram_bytes_hint(), 128 * 1024 * 1024);
    set_max_npu_ram_bytes_hint(prev_ram);
}

#[test]
fn compute_m_split_weights_slices_and_respects_alignment() {
    let mut session = NpuSession::with_reference_executor(NpuOffloadConfig {
        mode: NpuMode::Prefill,
        parallel_split: true,
        prefill_min_batch: 16,
        ..Default::default()
    });
    session.mutate_calibration(|c| {
        c.gpu_prefill_gflops = 4000.0;
        c.npu_prefill_gflops = 4000.0;
        c.handoff_overhead_us = 0.0;
    });
    let split = session.compute_m_split(DType::Q8_0, 256, 4096, 4096);
    assert_eq!(split, Some((128, 128)));

    session.mutate_calibration(|c| {
        c.gpu_prefill_gflops = 9000.0;
        c.npu_prefill_gflops = 3000.0;
    });
    let (mg, mn) = session
        .compute_m_split(DType::Q8_0, 256, 4096, 4096)
        .expect("25/75 split");
    assert_eq!(mg + mn, 256);
    assert!(mg > mn);

    // Disabled when parallel_split is false or batch is 1.
    assert_eq!(session.compute_m_split(DType::Q8_0, 1, 4096, 4096), None);
    session.config.parallel_split = false;
    assert_eq!(session.compute_m_split(DType::Q8_0, 256, 4096, 4096), None);
}

#[test]
fn compute_m_split_respects_contention_eta() {
    let session = NpuSession::with_reference_executor(NpuOffloadConfig {
        mode: NpuMode::Hybrid,
        parallel_split: true,
        prefill_min_batch: 64,
        ..Default::default()
    });
    // Low measured overlap efficiency (e.g. ROCm+XDNA2 eta=0.35) must not split.
    session.mutate_calibration(|c| {
        c.gpu_prefill_gflops = 11_652.0;
        c.npu_prefill_gflops = 10_985.0;
        c.handoff_overhead_us = 20.0;
        c.recommended_prefill_min_batch = 128;
        c.concurrent_contention_eta = 0.35;
    });
    assert_eq!(session.compute_m_split(DType::F16, 512, 4096, 4096), None);

    // High overlap efficiency keeps concurrent split active.
    session.mutate_calibration(|c| {
        c.concurrent_contention_eta = 0.85;
    });
    let (mg, mn) = session
        .compute_m_split(DType::F16, 512, 4096, 4096)
        .expect("high-eta overlap should split");
    assert_eq!(mg + mn, 512);
    assert!(mg > 0 && mn > 0);
}
