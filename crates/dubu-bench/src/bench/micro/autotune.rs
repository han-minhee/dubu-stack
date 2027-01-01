//! Fast self-calibration autotune suite (`<= 5s`) emitting a schema v3
//! `HardwareCalibration` record and analytically synthesized `UnknownHwPlanHints`.

use std::time::{Duration, Instant};

use anyhow::Result;
use half::f16;
use rayon::prelude::*;

use dubu_core::core::{
    DType, HardwareCalibration, NpuMode, NpuOffloadConfig, TileHints, f16_bits_to_f32,
    quantize_q4_0_row, quantize_q8_0_row,
};
use dubu_kernels::kernels::Device;
use dubu_models::models::WeightMatrix;
use dubu_npu::npu::NpuSession;

const AUTOTUNE_N: usize = 2048;
const AUTOTUNE_K: usize = 2048;
const AUTOTUNE_BATCHES: &[usize] = &[64, 128, 256];
const STREAM_BYTES: usize = 64 * 1024 * 1024;
const NPU_TIME_BUDGET: Duration = Duration::from_millis(1500);

fn detect_cpu_isa() -> &'static str {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "avx512f";
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return "avx2+fma+f16c";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "avx2";
        }
        "portable"
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            "neon+dotprod"
        } else {
            "neon"
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "portable"
    }
}

fn build_test_inputs(m: usize, k: usize) -> Vec<f32> {
    (0..m * k)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.025)
        .collect()
}

fn build_test_f16_weights(rows: usize, cols: usize) -> (Vec<u16>, Vec<u32>) {
    let mut w_kn = vec![0u16; cols * rows];
    let mut w_nk_u32 = vec![0u32; rows * (cols / 2)];
    for r in 0..rows {
        for c in 0..cols {
            let v = (((r * 13 + c * 7 + 5) % 31) as f32 - 15.0) * 0.02;
            let bits = f16::from_f32(v).to_bits();
            w_kn[c * rows + r] = bits;
            let word_idx = r * (cols / 2) + (c / 2);
            if c % 2 == 0 {
                w_nk_u32[word_idx] |= bits as u32;
            } else {
                w_nk_u32[word_idx] |= (bits as u32) << 16;
            }
        }
    }
    (w_kn, w_nk_u32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_avx2(w: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = w.len().min(x.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: loop bounds guarantee 8 valid f32 elements in both slices.
        unsafe {
            let wv = _mm256_loadu_ps(w.as_ptr().add(i));
            let xv = _mm256_loadu_ps(x.as_ptr().add(i));
            acc = _mm256_fmadd_ps(wv, xv, acc);
        }
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    // SAFETY: `tmp` has space for 8 f32 values.
    unsafe {
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    }
    let mut sum = tmp.iter().sum::<f32>();
    while i < n {
        sum += w[i] * x[i];
        i += 1;
    }
    sum
}

fn dot_f32_row(w: &[f32], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        // SAFETY: feature flags verified immediately above.
        return unsafe { dot_f32_avx2(w, x) };
    }
    w.iter().zip(x.iter()).map(|(a, b)| a * b).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_raw_avx2(raw: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let block_bytes = 34usize;
    let blocks = (raw.len() / block_bytes).min(x.len() / 32);
    let mut total = 0.0f32;
    for b in 0..blocks {
        let base = b * block_bytes;
        let d_bits = u16::from_le_bytes([raw[base], raw[base + 1]]);
        let scale = f16_bits_to_f32(d_bits);
        let qs = &raw[base + 2..base + 34];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut acc = _mm256_setzero_ps();
        for c in 0..4 {
            // SAFETY: `qs` holds 32 i8 bytes and `xb` holds 32 f32 values.
            unsafe {
                let q8 = _mm_loadl_epi64(qs.as_ptr().add(c * 8) as *const __m128i);
                let q32 = _mm256_cvtepi8_epi32(q8);
                let qf = _mm256_cvtepi32_ps(q32);
                let xv = _mm256_loadu_ps(xb.as_ptr().add(c * 8));
                acc = _mm256_fmadd_ps(qf, xv, acc);
            }
        }
        let mut tmp = [0.0f32; 8];
        unsafe {
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        }
        total += scale * tmp.iter().sum::<f32>();
    }
    total
}

fn dot_q8_0_raw_row(raw: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        // SAFETY: feature flags verified immediately above.
        return unsafe { dot_q8_0_raw_avx2(raw, x) };
    }
    let block_bytes = 34usize;
    let blocks = (raw.len() / block_bytes).min(x.len() / 32);
    let mut total = 0.0f32;
    for b in 0..blocks {
        let base = b * block_bytes;
        let scale = f16_bits_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let qs = &raw[base + 2..base + 34];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut sum = 0.0f32;
        for i in 0..32 {
            sum += (qs[i] as i8 as f32) * xb[i];
        }
        total += scale * sum;
    }
    total
}

fn dot_q4_0_raw_row(raw: &[u8], x: &[f32]) -> f32 {
    let block_bytes = 18usize;
    let blocks = (raw.len() / block_bytes).min(x.len() / 32);
    let mut total = 0.0f32;
    for b in 0..blocks {
        let base = b * block_bytes;
        let scale = f16_bits_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let qs = &raw[base + 2..base + 18];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut sum = 0.0f32;
        for i in 0..16 {
            let byte = qs[i];
            let lo = (byte & 0x0F) as f32 - 8.0;
            let hi = (byte >> 4) as f32 - 8.0;
            sum += lo * xb[i] + hi * xb[i + 16];
        }
        total += scale * sum;
    }
    total
}

struct CpuBenchResult {
    isa: &'static str,
    threads: usize,
    stream_gbs: f64,
    q8_dot_gbs: f64,
    q4_dot_gbs: f64,
}

fn bench_cpu_bandwidth() -> Result<CpuBenchResult> {
    let isa = detect_cpu_isa();
    let threads = rayon::current_num_threads().max(1);
    let rows = 1024usize;
    let cols = 2048usize;

    let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.023).cos()).collect();
    let w_row_f32: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.017).sin()).collect();
    let mut w_f32 = Vec::with_capacity(rows * cols);
    for _ in 0..rows {
        w_f32.extend_from_slice(&w_row_f32);
    }

    // Warmup + timed F32 STREAM-like dot bandwidth.
    let mut sink: f32 = w_f32
        .par_chunks_exact(cols)
        .map(|row| dot_f32_row(row, &x))
        .sum();
    let t_f32 = Instant::now();
    let mut f32_iters = 0usize;
    while f32_iters < 4 && t_f32.elapsed() < Duration::from_millis(200) {
        sink += w_f32
            .par_chunks_exact(cols)
            .map(|row| dot_f32_row(row, &x))
            .sum::<f32>();
        f32_iters += 1;
    }
    let f32_s = t_f32.elapsed().as_secs_f64().max(1e-9);
    let f32_bytes = (rows * cols * 4 * f32_iters.max(1)) as f64;
    let stream_gbs = (f32_bytes / f32_s) / 1e9;

    // Q8_0 SIMD dot bandwidth.
    let q8_row = quantize_q8_0_row(&w_row_f32)?;
    let q8_row_bytes = q8_row.len();
    let mut w_q8 = Vec::with_capacity(rows * q8_row_bytes);
    for _ in 0..rows {
        w_q8.extend_from_slice(&q8_row);
    }
    sink += w_q8
        .par_chunks_exact(q8_row_bytes)
        .map(|row| dot_q8_0_raw_row(row, &x))
        .sum::<f32>();
    let t_q8 = Instant::now();
    let mut q8_iters = 0usize;
    while q8_iters < 6 && t_q8.elapsed() < Duration::from_millis(200) {
        sink += w_q8
            .par_chunks_exact(q8_row_bytes)
            .map(|row| dot_q8_0_raw_row(row, &x))
            .sum::<f32>();
        q8_iters += 1;
    }
    let q8_s = t_q8.elapsed().as_secs_f64().max(1e-9);
    let q8_dot_gbs = ((rows * q8_row_bytes * q8_iters.max(1)) as f64 / q8_s) / 1e9;

    // Q4_0 dot bandwidth.
    let q4_row = quantize_q4_0_row(&w_row_f32)?;
    let q4_row_bytes = q4_row.len();
    let mut w_q4 = Vec::with_capacity(rows * q4_row_bytes);
    for _ in 0..rows {
        w_q4.extend_from_slice(&q4_row);
    }
    sink += w_q4
        .par_chunks_exact(q4_row_bytes)
        .map(|row| dot_q4_0_raw_row(row, &x))
        .sum::<f32>();
    let t_q4 = Instant::now();
    let mut q4_iters = 0usize;
    while q4_iters < 6 && t_q4.elapsed() < Duration::from_millis(150) {
        sink += w_q4
            .par_chunks_exact(q4_row_bytes)
            .map(|row| dot_q4_0_raw_row(row, &x))
            .sum::<f32>();
        q4_iters += 1;
    }
    let q4_s = t_q4.elapsed().as_secs_f64().max(1e-9);
    let q4_dot_gbs = ((rows * q4_row_bytes * q4_iters.max(1)) as f64 / q4_s) / 1e9;

    std::hint::black_box(sink);
    Ok(CpuBenchResult {
        isa,
        threads,
        stream_gbs,
        q8_dot_gbs,
        q4_dot_gbs,
    })
}

/// Fast empirical self-calibration suite (`<= 5s`).
///
/// Measures GPU STREAM bandwidth + FP16 GEMM throughput (`M=64,128,256`, `N=K=2048`),
/// CPU ISA + live `F32`/`Q8_0`/`Q4_0` dot bandwidth, and optional active NPU/plugin
/// isolated + concurrent throughput, handoff overhead, and contention factor `eta`.
pub fn run_hardware_autotune(
    dev: &Device,
    save: bool,
    npu_cfg: &NpuOffloadConfig,
) -> Result<HardwareCalibration> {
    let t_suite = Instant::now();
    let peak_bw = dev.profile.estimated_bandwidth_gbs.max(1e-6);
    let peak_tf = dev.profile.estimated_tflops_fp16.max(1e-6);

    println!(
        "=== DUBU Hardware Autotune (schema v{}) ===",
        HardwareCalibration::CURRENT_SCHEMA_VERSION
    );
    println!(
        "  Adapter          : {} ({}, fingerprint={})",
        dev.profile.name, dev.profile.backend_name, dev.fingerprint
    );

    // 1. GPU STREAM Read/Copy GB/s (64 MiB exceeds typical LLC/MALL while staying fast).
    let stream_len = STREAM_BYTES / 4;
    let g_src = dev.empty_f32(stream_len);
    let g_dst = dev.empty_f32(stream_len);
    let g_red = dev.empty_f32(262_144);

    dubu_kernels::kernels::stream_read_vec4(dev, &g_src, &g_red, stream_len);
    dev.sync()?;
    let t_r = Instant::now();
    let read_iters = 3usize;
    for _ in 0..read_iters {
        dubu_kernels::kernels::stream_read_vec4(dev, &g_src, &g_red, stream_len);
    }
    dev.sync()?;
    let read_s = t_r.elapsed().as_secs_f64().max(1e-9) / read_iters as f64;
    let stream_read_gbs = (STREAM_BYTES as f64 / read_s) / 1e9;

    dubu_kernels::kernels::stream_copy_vec4(dev, &g_src, &g_dst, stream_len);
    dev.sync()?;
    let t_c = Instant::now();
    let copy_iters = 3usize;
    for _ in 0..copy_iters {
        dubu_kernels::kernels::stream_copy_vec4(dev, &g_src, &g_dst, stream_len);
    }
    dev.sync()?;
    let copy_s = t_c.elapsed().as_secs_f64().max(1e-9) / copy_iters as f64;
    let stream_copy_gbs = ((STREAM_BYTES * 2) as f64 / copy_s) / 1e9;

    println!(
        "  GPU STREAM 64MiB : read={stream_read_gbs:6.1} GB/s ({:5.1}% roofline) | copy={stream_copy_gbs:6.1} GB/s ({:5.1}% roofline)",
        (stream_read_gbs / peak_bw) * 100.0,
        (stream_copy_gbs / peak_bw) * 100.0,
    );

    // 2. GPU FP16 GEMM sweep at M=64, 128, 256 (N=2048, K=2048).
    let (w_kn, w_nk_u32) = build_test_f16_weights(AUTOTUNE_N, AUTOTUNE_K);
    let w_gpu = WeightMatrix::F16Packed {
        buf: dev.create_u32(&w_nk_u32),
        rows: AUTOTUNE_N,
        cols: AUTOTUNE_K,
    };
    let partial = dev.empty_f32(128 * 1024);

    let mut best_gpu_tflops = 0.0f64;
    let mut gpu_128_tflops = 0.0f64;
    for &m in AUTOTUNE_BATCHES {
        let flops = 2.0 * (m as f64) * (AUTOTUNE_N as f64) * (AUTOTUNE_K as f64);
        let x_h = build_test_inputs(m, AUTOTUNE_K);
        let x_gpu = dev.create_f32(&x_h);
        let out_gpu = dev.empty_f32(m * AUTOTUNE_N);

        w_gpu.linear(dev, &x_gpu, &out_gpu, &partial, m);
        dev.sync()?;
        let t0 = Instant::now();
        let mut iters = 0usize;
        while iters < 3 && (iters == 0 || t0.elapsed() < Duration::from_millis(350)) {
            w_gpu.linear(dev, &x_gpu, &out_gpu, &partial, m);
            dev.sync()?;
            iters += 1;
        }
        let avg_s = t0.elapsed().as_secs_f64().max(1e-9) / iters as f64;
        let tf = (flops / avg_s) / 1e12;
        best_gpu_tflops = best_gpu_tflops.max(tf);
        if m == 128 {
            gpu_128_tflops = tf;
        }
        println!(
            "  GPU FP16 M={m:<3}   : {tf:6.2} TFLOPS ({:5.1}% roofline, {iters} iters)",
            (tf / peak_tf) * 100.0,
        );
    }

    // 3. CPU ISA + live F32 / Q8_0 / Q4_0 dot bandwidth.
    let cpu = bench_cpu_bandwidth()?;
    println!(
        "  CPU SIMD ({:<13}) | threads={:<3} | F32={:5.1} GB/s | Q8_0={:5.1} GB/s | Q4_0={:5.1} GB/s",
        cpu.isa, cpu.threads, cpu.stream_gbs, cpu.q8_dot_gbs, cpu.q4_dot_gbs
    );

    // 4. Optional active NPU/plugin isolated + concurrent GPU||NPU measurement.
    let existing = HardwareCalibration::load_cached(&dev.fingerprint);
    let mem_topo = dubu_core::core::MemoryTopology::detect();
    let plan = dev.compute_plan(mem_topo.total_reported_bytes.max(16 << 30));
    let mut cal = HardwareCalibration {
        schema_version: HardwareCalibration::CURRENT_SCHEMA_VERSION,
        fingerprint: dev.fingerprint.clone(),
        adapter_name: dev.profile.name.clone(),
        measured_stream_read_gbs: stream_read_gbs,
        measured_stream_copy_gbs: stream_copy_gbs,
        dense_gemv_max_batch: Some(dev.profile.dense_gemv_max_batch),
        q4k_ksplit: Some(dev.profile.q4k_ksplit),
        kv_row_pad_bytes: Some(dev.profile.kv_row_pad_bytes),
        measured_tflops_fp16: Some(best_gpu_tflops),
        measured_tflops_int8: existing
            .as_ref()
            .and_then(|c| c.measured_tflops_int8)
            .or(dev.profile.calibrated_tflops_int8),
        tile_hints: Some(TileHints {
            gemv_rpp: existing
                .as_ref()
                .and_then(|c| c.tile_hints.as_ref())
                .and_then(|h| h.gemv_rpp),
            gemv_wpg: existing
                .as_ref()
                .and_then(|c| c.tile_hints.as_ref())
                .and_then(|h| h.gemv_wpg),
            gemm_tile_bk: Some(plan.tile_bk),
            prefill_max_batch: Some(plan.max_safe_prefill_batch),
        }),
        rdma_link: existing.as_ref().and_then(|c| c.rdma_link.clone()),
        ..HardwareCalibration::default()
    };
    cal.set_cpu_metrics(
        cpu.isa,
        cpu.threads,
        cpu.stream_gbs,
        cpu.q8_dot_gbs,
        cpu.q4_dot_gbs,
    );
    cal.push_tier_metrics(
        "host-ram",
        "dram",
        cpu.stream_gbs,
        cpu.stream_gbs * 0.85,
        0.1,
    );

    let mut bench_npu_cfg = npu_cfg.clone();
    bench_npu_cfg.mode = NpuMode::Prefill;
    bench_npu_cfg.prefill_min_batch = 16;
    let session = NpuSession::init_for_device(&dev.profile, bench_npu_cfg);
    if session.capability.available && session.supports_f16_gemm() {
        let t_npu = Instant::now();
        let m = 128usize;
        let flops = 2.0 * (m as f64) * (AUTOTUNE_N as f64) * (AUTOTUNE_K as f64);
        let x_h = build_test_inputs(m, AUTOTUNE_K);
        let warm = session.try_gemm_f32_with_f16_weights(
            DType::F16,
            &x_h,
            &w_kn,
            m,
            AUTOTUNE_N,
            AUTOTUNE_K,
        );
        if warm.is_some() && t_npu.elapsed() < NPU_TIME_BUDGET {
            let before = session.stats();
            let t_iso = Instant::now();
            let mut iso_iters = 0usize;
            while iso_iters < 3 && t_npu.elapsed() < NPU_TIME_BUDGET {
                if session
                    .try_gemm_f32_with_f16_weights(
                        DType::F16,
                        &x_h,
                        &w_kn,
                        m,
                        AUTOTUNE_N,
                        AUTOTUNE_K,
                    )
                    .is_some()
                {
                    iso_iters += 1;
                } else {
                    break;
                }
            }
            if iso_iters > 0 {
                let iso_s = t_iso.elapsed().as_secs_f64().max(1e-9) / iso_iters as f64;
                let npu_tf = (flops / iso_s) / 1e12;
                let after = session.stats();
                let d_handoff =
                    after.handoff_us.saturating_sub(before.handoff_us) as f64 / iso_iters as f64;
                let dispatch_us = if d_handoff > 0.0 {
                    d_handoff
                } else {
                    session.calibration_snapshot().handoff_overhead_us
                };

                // Concurrent GPU || NPU pass when within budget.
                let mut eta = 1.0f64;
                if t_npu.elapsed() < NPU_TIME_BUDGET {
                    let x_gpu = dev.create_f32(&x_h);
                    let out_gpu = dev.empty_f32(m * AUTOTUNE_N);
                    let t_conc = Instant::now();
                    std::thread::scope(|s| {
                        let h = s.spawn(|| {
                            session.try_gemm_f32_with_f16_weights(
                                DType::F16,
                                &x_h,
                                &w_kn,
                                m,
                                AUTOTUNE_N,
                                AUTOTUNE_K,
                            )
                        });
                        w_gpu.linear(dev, &x_gpu, &out_gpu, &partial, m);
                        let _ = dev.sync();
                        let _ = h.join();
                    });
                    let conc_s = t_conc.elapsed().as_secs_f64().max(1e-9);
                    let conc_tf = ((2.0 * flops) / conc_s) / 1e12;
                    let denom = (gpu_128_tflops + npu_tf).max(1e-9);
                    eta = (conc_tf / denom).clamp(0.0, 1.5);
                }

                let mb =
                    ((m * AUTOTUNE_K + AUTOTUNE_K * AUTOTUNE_N) * 2) as f64 / (1024.0 * 1024.0);
                let handoff_us_per_mb = if mb > 0.0 { dispatch_us / mb } else { 0.0 };
                let zero_copy =
                    session.capability.zero_copy != dubu_core::core::NpuZeroCopyKind::None;
                cal.push_accelerator_metrics(
                    session.capability.device_name.clone(),
                    session.capability.vendor.as_str(),
                    npu_tf,
                    session.capability.estimated_tops,
                    dispatch_us,
                    handoff_us_per_mb,
                    eta,
                    zero_copy,
                );
                println!(
                    "  Accel ({:<10}): iso={npu_tf:5.2} TF/s | est={:5.1} TOPS | handoff={dispatch_us:5.1} us | eta={eta:.2} | zero_copy={zero_copy}",
                    session.capability.vendor.as_str(),
                    session.capability.estimated_tops,
                );
            }
        }
    } else if session.capability.available {
        println!(
            "  Accel ({:<10}): detected ({}) without FP16 GEMM executor",
            session.capability.vendor.as_str(),
            session.capability.device_name
        );
    }

    let hints = cal.synthesize_unknown_plan_hints();
    println!(
        "  Synthesized hints: ridge={:.1} FLOP/B | gemv_max_b={} | prefill_max_b={} | cpu_moe_xover={:.1} GB/s | hetero_prefill={}",
        hints.ridge_point_flops_per_byte,
        hints.recommended_gemv_max_batch,
        hints.recommended_prefill_max_batch,
        hints.cpu_moe_crossover_bw_gbs,
        hints.prefer_hetero_prefill,
    );
    println!(
        "  Elapsed          : {:.2} s",
        t_suite.elapsed().as_secs_f64()
    );

    if save {
        let path = cal.save_cached()?;
        println!(
            "Saved hardware calibration (v{}) to {}",
            cal.schema_version,
            path.display()
        );
    }

    Ok(cal)
}
