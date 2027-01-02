use super::*;
use crate::npu::error::NpuError;

#[test]
fn parses_valid_xclbin_header_and_rejects_bad_magic() {
    let mut buf = vec![0u8; 512];
    buf[0..8].copy_from_slice(XCLBIN_MAGIC);
    buf[328..336].copy_from_slice(&(512u64).to_le_bytes());
    buf[344..352].copy_from_slice(&(12345u64).to_le_bytes());
    buf[448..452].copy_from_slice(&(4u32).to_le_bytes());

    let parsed = parse_xclbin_header(&buf).unwrap();
    assert_eq!(parsed.length, 512);
    assert_eq!(parsed.num_sections, 4);
    assert_eq!(parsed.feature_rom_time_stamp, 12345);

    buf[0] = b'Z';
    assert!(matches!(
        parse_xclbin_header(&buf),
        Err(NpuError::CompileFailed(_))
    ));
}

#[test]
fn amdxdna_ioctl_encoding_and_uapi_sizes_match_kernel_header() {
    assert_eq!(drm_iowr(AMDXDNA_CREATE_HWCTX_NR, 24), 0xC018_6440);
    assert_eq!(
        core::mem::size_of::<AmdXdnaGetInfo>(),
        16,
        "amdxdna_drm_get_info size"
    );
    assert_eq!(
        core::mem::size_of::<AmdXdnaAieMetadata>(),
        64,
        "amdxdna_drm_query_aie_metadata size"
    );
    assert_eq!(
        core::mem::size_of::<AmdXdnaClockMetadata>(),
        48,
        "amdxdna_drm_query_clock_metadata size"
    );
    assert_eq!(
        core::mem::size_of::<AmdXdnaFirmwareVersion>(),
        16,
        "amdxdna_drm_query_firmware_version size"
    );
    assert_eq!(
        core::mem::size_of::<AmdXdnaResourceInfo>(),
        40,
        "amdxdna_drm_get_resource_info size"
    );
    assert_eq!(
        core::mem::size_of::<AmdXdnaCreateBo>(),
        32,
        "amdxdna_drm_create_bo size"
    );
    assert_eq!(
        core::mem::size_of::<AmdXdnaGetBoInfo>(),
        48,
        "amdxdna_drm_get_bo_info size"
    );
    assert_eq!(
        core::mem::size_of::<AmdXdnaWaitCmd>(),
        16,
        "amdxdna_drm_wait_cmd size"
    );
    assert_eq!(
        drm_iow(AMDXDNA_WAIT_CMD_NR, core::mem::size_of::<AmdXdnaWaitCmd>()),
        0x4010_6449
    );
}

#[test]
fn bfp16ebs8_codec_and_tx_sizes_match_fastflowlm() {
    let mut vals = [0u16; 8];
    for (i, slot) in vals.iter_mut().enumerate() {
        *slot = f32_to_bf16_rne(((i as f32) - 3.5) * 0.25);
    }
    let mut blk = [0u8; 9];
    encode_bfp16_block(&mut blk, &vals);
    let dec = decode_bfp16_block(&blk);
    for i in 0..8 {
        let err = (dec[i] - bf16_to_f32(vals[i])).abs();
        assert!(err < 0.02, "bfp16ebs8 lane {i} err={err}");
    }

    // Exact byte/op counts verified against live ROCm/FastFlowLM seq_gen.hpp on gpu02:
    let s1 = gen_bfp16_gemm_seq(1, 8, 1, 1024).unwrap();
    assert_eq!(s1[0], 0x0604_0100);
    assert_eq!(s1[1], 0x0000_0108);
    assert_eq!(s1[2], 612);
    assert_eq!(s1.len() * 4, 15_632);

    let s2 = gen_bfp16_gemm_seq(4, 8, 4, 4096).unwrap();
    assert_eq!(s2[2], 1232);
    assert_eq!(s2.len() * 4, 33_296);

    // Stream mode (K > 3072): 4096 = 32 * 128
    let s3 = gen_bfp16_gemm_seq(1, 32, 1, 1024).unwrap();
    assert!(s3[2] > 0 && s3.len() * 4 == s3[3] as usize);
}

#[test]
fn bfp16ebs8_outlier_guard_checks_non_finite_and_block_clipping() {
    assert!(check_bfp16_activation_range(&[]).is_ok());

    let normal: Vec<f32> = (0..1024)
        .map(|i| ((i as f32) * 0.017).sin() * 0.5)
        .collect();
    assert!(check_bfp16_activation_range(&normal).is_ok());

    let mut bad_nan = normal.clone();
    bad_nan[7] = f32::NAN;
    assert!(check_bfp16_activation_range(&bad_nan).is_err());

    let mut bad_inf = normal.clone();
    bad_inf[15] = f32::INFINITY;
    assert!(check_bfp16_activation_range(&bad_inf).is_err());

    // Heavy outlier clipping (>2% of nonzero lanes below block_max/128) triggers GPU fallback.
    let mut clipped = vec![0.1f32; 64];
    for i in (0..64).step_by(8) {
        clipped[i] = 512.0;
    }
    assert!(check_bfp16_activation_range(&clipped).is_err());

    // Isolated outlier affecting <2% of lanes still passes.
    let mut sparse = vec![1.0f32; 512];
    sparse[0] = 512.0;
    assert!(check_bfp16_activation_range(&sparse).is_ok());
}

#[test]
fn mapped_bo_and_outlier_stats_cache_invariants() {
    // dma-buf mapping is reusable across same or smaller sizes and invalidated on grow or null dptr.
    assert!(mapped_bo_is_valid_for(
        0x1000,
        4096,
        MappedBoKind::DmaBuf,
        0,
        0x2000,
        1024
    ));
    assert!(mapped_bo_is_valid_for(
        0x1000,
        4096,
        MappedBoKind::DmaBuf,
        0,
        0x2000,
        4096
    ));
    assert!(!mapped_bo_is_valid_for(
        0x1000,
        4096,
        MappedBoKind::DmaBuf,
        0,
        0x2000,
        8192
    ));
    assert!(!mapped_bo_is_valid_for(
        0,
        4096,
        MappedBoKind::DmaBuf,
        0,
        0x2000,
        1024
    ));
    assert!(!mapped_bo_is_valid_for(
        0x1000,
        4096,
        MappedBoKind::DmaBuf,
        0,
        0x2000,
        0
    ));

    // host_register mapping additionally requires the exact same host pointer.
    assert!(mapped_bo_is_valid_for(
        0x1000,
        4096,
        MappedBoKind::HostRegister,
        0x2000,
        0x2000,
        4096
    ));
    assert!(!mapped_bo_is_valid_for(
        0x1000,
        4096,
        MappedBoKind::HostRegister,
        0x2000,
        0x3000,
        4096
    ));

    // hip_pinned_stage mapping requires a non-null staging host pointer and ignores XRT BO host pointer.
    assert!(mapped_bo_is_valid_for(
        0x1000,
        4096,
        MappedBoKind::PinnedHipStage,
        0x4000,
        0x2000,
        4096
    ));
    assert!(mapped_bo_is_valid_for(
        0x1000,
        4096,
        MappedBoKind::PinnedHipStage,
        0x4000,
        0x3000,
        2048
    ));
    assert!(!mapped_bo_is_valid_for(
        0x1000,
        4096,
        MappedBoKind::PinnedHipStage,
        0,
        0x2000,
        1024
    ));
    assert!(!mapped_bo_is_valid_for(
        0x1000,
        4096,
        MappedBoKind::PinnedHipStage,
        0x4000,
        0x2000,
        8192
    ));
    assert!(!mapped_bo_is_valid_for(
        0,
        4096,
        MappedBoKind::PinnedHipStage,
        0x4000,
        0x2000,
        1024
    ));

    // Persistent outlier-stats buffer is 16 bytes and matches BFP16_MAX_CLIPPED_RATIO.
    assert_eq!(core::mem::size_of::<[u32; 4]>(), 16);
    assert!(core::mem::align_of::<[u32; 4]>() >= 4);
    assert!(!outlier_stats_rejected([0, 0, 0, 0]));
    assert!(!outlier_stats_rejected([1, 100, 0, 0]));
    assert!(outlier_stats_rejected([3, 100, 0, 0]));
    assert!(outlier_stats_rejected([0, 100, 1, 0]));
}

#[test]
fn multi_chunk_tiling_arithmetic_and_bounds() {
    let collect_chunks = |batch: usize, max_chunk_rows: usize| -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut m0 = 0usize;
        while m0 < batch {
            let cm = (batch - m0).min(max_chunk_rows);
            out.push((m0, cm));
            m0 += cm;
        }
        out
    };

    // batch=256, cols=4096 -> k_pad=4096, max_chunk_rows=2048; with cap 64 -> 4 chunks of 64.
    let kp_4096 = bfp16_k_pad(4096);
    assert_eq!(kp_4096, 4096);
    let max_4096 = bfp16_max_chunk_rows(kp_4096);
    assert_eq!(max_4096, 2048);
    assert_eq!(bfp16_chunk_m_pad(256, max_4096), 256);
    assert_eq!(
        collect_chunks(256, 64),
        vec![(0, 64), (64, 64), (128, 64), (192, 64)]
    );

    // batch=140, cols=5376 -> k_pad=5632, max_chunk_rows=1280, single rounded chunk of 256.
    let kp_5376 = bfp16_k_pad(5376);
    assert_eq!(kp_5376, 5632);
    let max_5376 = bfp16_max_chunk_rows(kp_5376);
    assert_eq!(max_5376, 1280);
    let pad_140 = bfp16_chunk_m_pad(140, max_5376);
    assert_eq!(pad_140, 256);
    let chunks_140 = collect_chunks(140, max_5376);
    assert_eq!(chunks_140, vec![(0, 140)]);
    assert!(chunks_140.iter().all(|&(_, cm)| cm <= max_5376));

    // Multi-chunk streamed shape: batch=2048, cols=5376 -> [0..1280], [1280..2048].
    let pad_2048 = bfp16_chunk_m_pad(2048, max_5376);
    assert_eq!(pad_2048, 1280);
    let chunks_2048 = collect_chunks(2048, max_5376);
    assert_eq!(chunks_2048, vec![(0, 1280), (1280, 768)]);
    assert_eq!(chunks_2048.iter().map(|&(_, cm)| cm).sum::<usize>(), 2048);
    for &(_, cm) in &chunks_2048 {
        let cm_pad = cm.div_ceil(BFP16_ROUND_ROWS) * BFP16_ROUND_ROWS;
        assert!(cm <= max_5376);
        assert!(cm_pad <= pad_2048);
    }

    // Multi-chunk hybrid shape: batch=16384, cols=1024 -> max_chunk_rows=7936 -> 3 chunks.
    let kp_1024 = bfp16_k_pad(1024);
    let max_1024 = bfp16_max_chunk_rows(kp_1024);
    assert_eq!(max_1024, BFP16_MAX_ROUNDS * BFP16_ROUND_ROWS);
    let pad_16384 = bfp16_chunk_m_pad(16384, max_1024);
    let chunks_16384 = collect_chunks(16384, max_1024);
    assert_eq!(chunks_16384, vec![(0, 7936), (7936, 7936), (15872, 512)]);
    for &(_, cm) in &chunks_16384 {
        let cm_pad = cm.div_ceil(BFP16_ROUND_ROWS) * BFP16_ROUND_ROWS;
        assert!(cm_pad <= pad_16384);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn amd_xdna2_live_xrt_gemm_and_hip_overlap_when_staged() {
    use crate::npu::backend::GemmExecutor;
    if std::env::var_os("DUBU_XDNA_XCLBIN_DIR").is_none()
        && std::env::var_os("DUBU_REQUIRE_GPU_TESTS").is_none()
    {
        return;
    }
    let Some(exec) = linux_xrt::AmdXrtGemmExecutor::try_new_default() else {
        if std::env::var_os("DUBU_REQUIRE_XDNA_TESTS").is_some() {
            panic!("DUBU_REQUIRE_XDNA_TESTS=1 but AmdXrtGemmExecutor failed to initialize");
        }
        return;
    };

    // 1. Verify live /dev/accel/accel0 telemetry + dma-buf export
    let xdna_dev =
        linux_xdna::AmdXdnaDevice::open(std::path::Path::new("/dev/accel/accel0")).unwrap();
    let sum = xdna_dev.query_summary().unwrap();
    let dmabuf_fd = exec.test_export_dmabuf(4096).unwrap();
    assert!(dmabuf_fd >= 0);
    unsafe { libc::close(dmabuf_fd) };
    eprintln!(
        "AMD XDNA2 LIVE: {}x{} AIE{}.{} FW={}.{}.{}.{} max_clk={}MHz max_tops={} dmabuf_fd=OK xclbin={}",
        sum.aie_cols,
        sum.aie_core_rows,
        sum.aie_version.0,
        sum.aie_version.1,
        sum.firmware_version.0,
        sum.firmware_version.1,
        sum.firmware_version.2,
        sum.firmware_version.3,
        sum.npu_clk_max_mhz,
        sum.npu_tops_max,
        exec.xclbin_path().display()
    );

    // 2. End-to-end GemmExecutor::gemm_f32_with_f16_weights parity vs FP64 reference
    // covering hybrid (kc<=12), single-panel (12<kc<=24), stream (kc>24), nb>1, non-aligned m/k/n,
    // and cached-W reuse without Y zero-fill.
    for (m, k, n) in [
        (22usize, 1024usize, 1024usize),
        (22, 1024, 2048),
        (22, 2048, 1024),
        (22, 4096, 1024),
        (22, 5376, 2048),
        (64, 5376, 5376),
        (256, 1024, 1024),
    ] {
        let x_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let w_kn_f16: Vec<u16> = (0..k * n)
            .map(|i| half::f16::from_f32(((i as f32) * 0.013).cos() * 0.25).to_bits())
            .collect();
        let y_npu = exec
            .gemm_f32_with_f16_weights(&x_f32, &w_kn_f16, m, k, n)
            .unwrap();
        assert_eq!(y_npu.len(), m * n);
        assert!(y_npu.iter().all(|v| v.is_finite()));
        let mut max_err = 0.0f64;
        let mut max_abs_y = 0.0f64;
        let m_chk = m.min(8);
        let n_chk = [0usize, 1, 17, 127, 128, 1023, 1024, 1025, n - 1];
        for mi in 0..m_chk {
            for &ni in &n_chk {
                if ni >= n {
                    continue;
                }
                let mut acc = 0.0f64;
                for ki in 0..k {
                    acc += (x_f32[mi * k + ki] as f64)
                        * (half::f16::from_bits(w_kn_f16[ki * n + ni]).to_f32() as f64);
                }
                max_abs_y = max_abs_y.max(acc.abs());
                let d = (y_npu[mi * n + ni] as f64 - acc).abs();
                if d > max_err {
                    max_err = d;
                }
            }
        }
        let tol = 0.25 + 0.05 * max_abs_y;
        eprintln!(
            "AMD XDNA2 parity [{m}x{k}x{n}]: max_err_vs_f64={max_err:.6} max_abs_y={max_abs_y:.4} tol={tol:.4}"
        );
        // Also run a second call hitting the cached-W BO path with different X.
        let x2: Vec<f32> = x_f32.iter().map(|v| -0.5 * v).collect();
        let y2 = exec
            .gemm_f32_with_f16_weights(&x2, &w_kn_f16, m, k, n)
            .unwrap();
        let mut max_cache_err = 0.0f64;
        for mi in 0..m_chk {
            for &ni in &n_chk {
                if ni >= n {
                    continue;
                }
                let d = (y2[mi * n + ni] + 0.5 * y_npu[mi * n + ni]).abs() as f64;
                if d > max_cache_err {
                    max_cache_err = d;
                }
            }
        }
        eprintln!("AMD XDNA2 cache-hit [{m}x{k}x{n}]: max_diff_neg_half={max_cache_err:.6}");
        assert!(
            max_err < tol,
            "XDNA2 GEMM [{m}x{k}x{n}] max_err_vs_f64={max_err} >= tol={tol}"
        );
        assert!(
            max_cache_err < 0.05,
            "XDNA2 cached-W [{m}x{k}x{n}] max_diff_neg_half={max_cache_err}"
        );
    }

    // 3. Raw pre-packed steady-state TFLOPS across 3 canonical shapes
    for (mp, kp, np) in [(256, 1024, 1024), (1024, 1024, 4096), (4096, 1024, 4096)] {
        let (us, tf) = exec.bench_prepacked_bfp16(mp, kp, np, 20).unwrap();
        eprintln!("AMD XDNA2 prepacked [{mp}x{kp}x{np}]: med={us:.1} us ({tf:.2} TFLOPS)");
    }

    // 4. Concurrent GPU (ROCm HIP) || NPU (XDNA 2) overlap benchmark
    #[cfg(feature = "hip")]
    if let Some(dev) = dubu_models::models::diffusion::gpu_ops::try_test_device() {
        let (gm, gk, gn) = (1024usize, 1024usize, 4096usize);
        let gx = dev.create_f32(&vec![0.1f32; gm * gk]);
        let gw = dev.create_f32(&vec![0.05f32; gn * gk]);
        let gy = dev.empty_f32(gm * gn);
        // Warmup GPU
        dubu_kernels::kernels::gemm::gemm_f32(&dev, &gw, &gx, &gy, gm, gn, gk);
        let _ = cubecl::future::block_on(dev.client.sync());

        let t_gpu = std::time::Instant::now();
        for _ in 0..4 {
            dubu_kernels::kernels::gemm::gemm_f32(&dev, &gw, &gx, &gy, gm, gn, gk);
        }
        let _ = cubecl::future::block_on(dev.client.sync());
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

        let (npu_us, _) = exec.bench_prepacked_bfp16(4096, 1024, 4096, 8).unwrap();
        let npu_ms = npu_us * 8.0 / 1e3;

        let t_par = std::time::Instant::now();
        let par_res = std::thread::scope(|s| {
            let n_handle = s.spawn(|| exec.bench_prepacked_bfp16(4096, 1024, 4096, 8));
            for _ in 0..4 {
                dubu_kernels::kernels::gemm::gemm_f32(&dev, &gw, &gx, &gy, gm, gn, gk);
            }
            let _ = cubecl::future::block_on(dev.client.sync());
            n_handle.join().unwrap()
        });
        let wall_ms = t_par.elapsed().as_secs_f64() * 1e3;
        par_res.unwrap();
        let overlap_saved_ms = (gpu_ms + npu_ms - wall_ms).max(0.0);
        let seq_ms = gpu_ms + npu_ms;
        eprintln!(
            "CONCURRENT HIP || XDNA2: gpu_only={gpu_ms:.2}ms npu_only={npu_ms:.2}ms seq={seq_ms:.2}ms parallel_wall={wall_ms:.2}ms saved={overlap_saved_ms:.2}ms ({:.2}x)",
            seq_ms / wall_ms.max(1e-6)
        );
    }
}

#[test]
fn pack_x_bfp16_with_stats_matches_base_packer_and_sanitizes_nonfinite() {
    let (m, k) = (17usize, 133usize);
    let m_pad = m.div_ceil(BFP16_ROUND_ROWS) * BFP16_ROUND_ROWS;
    let k_pad = bfp16_k_pad(k);
    let bytes = bfp16_x_bytes(m_pad, k_pad);

    let mut x = vec![0.0f32; m * k];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (((i * 37 + 11) % 251) as f32 - 125.0) * 0.015;
    }
    let mut ref_buf = vec![0u8; bytes];
    let mut got_buf = vec![0u8; bytes];
    let mut stats = [0u32; 4];
    pack_x_bfp16_from_f32(&mut ref_buf, &x, m, k, m_pad, k_pad);
    pack_x_bfp16_from_f32_with_stats(&mut got_buf, &x, m, k, m_pad, k_pad, Some(&mut stats));
    assert_eq!(got_buf, ref_buf);
    assert!(stats[1] > 0);
    assert_eq!(stats[2], 0);
    assert!(!outlier_stats_rejected(stats));

    x[0] = f32::NAN;
    x[129] = f32::INFINITY;
    let mut nf_stats = [0u32; 4];
    pack_x_bfp16_from_f32_with_stats(&mut got_buf, &x, m, k, m_pad, k_pad, Some(&mut nf_stats));
    assert_eq!(nf_stats[2], 2);
    assert!(outlier_stats_rejected(nf_stats));
}
