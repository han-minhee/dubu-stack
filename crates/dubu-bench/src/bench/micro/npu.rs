use std::time::Instant;

use anyhow::Result;
use dubu_core::core::{DType, DubuConfig, EnergyMeter, NpuCalibration, NpuCapability, NpuMode};
use dubu_kernels::kernels::Device;
use dubu_models::models::WeightMatrix;
use dubu_npu::npu::{ArtifactCache, NpuSession, probe_npu};
use half::f16;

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

macro_rules! diag {
    ($to_stderr:expr, $($arg:tt)*) => {
        if $to_stderr {
            eprintln!($($arg)*);
        } else {
            println!($($arg)*);
        }
    };
}

#[cfg(target_os = "linux")]
fn probe_amd_xdna_live(to_stderr: bool) {
    use dubu_npu::npu::backend::amd_xdna::{AMDXDNA_BO_SHARE, linux_xdna::AmdXdnaDevice};
    use std::os::fd::{FromRawFd, OwnedFd};
    use std::path::Path;

    let dev_path = Path::new("/dev/accel/accel0");
    if !dev_path.exists() {
        diag!(
            to_stderr,
            "amdxdna UAPI     : /dev/accel/accel0 not present"
        );
        return;
    }
    match AmdXdnaDevice::open(dev_path) {
        Ok(xdna) => {
            match xdna.query_summary() {
                Ok(s) => {
                    diag!(
                        to_stderr,
                        "amdxdna UAPI     : AIE v{}.{} | {} cols x {} core rows | FW {}.{}.{}.{} | {} MHz max ({} MP-NPU MHz) | {} TOPS | max_tasks={}",
                        s.aie_version.0,
                        s.aie_version.1,
                        s.aie_cols,
                        s.aie_core_rows,
                        s.firmware_version.0,
                        s.firmware_version.1,
                        s.firmware_version.2,
                        s.firmware_version.3,
                        s.npu_clk_max_mhz,
                        s.mp_npu_clock_mhz,
                        s.npu_tops_max,
                        s.npu_task_max,
                    );
                }
                Err(e) => diag!(to_stderr, "amdxdna query    : failed ({e})"),
            }
            match xdna.create_bo(4096, AMDXDNA_BO_SHARE, 0) {
                Ok((handle, _map_off, xdna_addr)) => {
                    let dmabuf_msg = match xdna.export_dmabuf(handle) {
                        Ok(fd) => {
                            // SAFETY: `export_dmabuf` returns a newly created owned dma-buf fd.
                            let owned = unsafe { OwnedFd::from_raw_fd(fd) };
                            drop(owned);
                            "dma-buf export OK".to_owned()
                        }
                        Err(e) => format!("dma-buf export err: {e}"),
                    };
                    let _ = xdna.close_bo(handle);
                    diag!(
                        to_stderr,
                        "amdxdna BO test  : create_bo(4KiB, SHMEM) handle={handle} xdna_addr=0x{xdna_addr:x} -> {dmabuf_msg}"
                    );
                }
                Err(e) => diag!(to_stderr, "amdxdna BO test  : failed ({e})"),
            }
        }
        Err(e) => diag!(to_stderr, "amdxdna UAPI     : open failed ({e})"),
    }
}

#[cfg(not(target_os = "linux"))]
fn probe_amd_xdna_live(_to_stderr: bool) {}

macro_rules! say {
    ($quiet:expr, $($arg:tt)*) => {
        if !$quiet {
            println!($($arg)*);
        }
    };
}

pub fn run_npu_bench(
    dev: &Device,
    stack: &DubuConfig,
    npu_probe: &NpuCapability,
    save_calibration: bool,
    iters: usize,
) -> Result<()> {
    let _ = run_npu_bench_with_json(dev, stack, npu_probe, save_calibration, iters, false)?;
    Ok(())
}

pub(super) fn run_npu_bench_with_json(
    dev: &Device,
    stack: &DubuConfig,
    npu_probe: &NpuCapability,
    save_calibration: bool,
    iters: usize,
    json: bool,
) -> Result<serde_json::Value> {
    let probed = if npu_probe.available {
        npu_probe.clone()
    } else {
        probe_npu()
    };

    let mut bench_cfg = stack.npu.clone();
    bench_cfg.mode = NpuMode::Prefill;
    bench_cfg.prefill_min_batch = 16;
    let session = NpuSession::init_for_device(&dev.profile, bench_cfg.clone());
    let stats = session.stats();

    say!(json, "=== DUBU NPU + GPU Hybrid Microbenchmark ===");
    say!(
        json,
        "  GPU adapter      : {} ({}, cmma_f16={}, bandwidth={:.1} GB/s)",
        dev.profile.name,
        dev.profile.backend_name,
        dev.supports_cmma_f16_f32,
        dev.profile.effective_bandwidth_gbs(),
    );
    say!(
        json,
        "  NPU probe        : available={} vendor={:?} backend={:?} device=\"{}\" arch={} tops={:.1} zero_copy={:?}",
        probed.available,
        probed.vendor,
        probed.backend,
        probed.device_name,
        probed.arch_id,
        probed.estimated_tops,
        probed.zero_copy,
    );
    if let Some(ref rt) = probed.runtime_path {
        say!(json, "  NPU runtime path : {}", rt.display());
    }
    if let Some(ref reason) = probed.unavailable_reason {
        say!(json, "  NPU note         : {reason}");
    }
    say!(
        json,
        "  NPU session      : executor={} f16_gemm={} backend={} cal_gpu={:.1} GFLOP/s cal_npu={:.1} GFLOP/s profile={}",
        session.has_gemm_executor(),
        session.supports_f16_gemm(),
        stats.backend,
        session.calibration_snapshot().gpu_prefill_gflops,
        session.calibration_snapshot().npu_prefill_gflops,
        session.effective_power_profile().as_str(),
    );
    probe_amd_xdna_live(json);

    let n_iters = iters.clamp(3, 10);

    // 1. Numerical parity gate (GPU vs NPU on [64, 1024] x [1024, 1024]).
    if session.supports_f16_gemm() {
        let (pm, pn, pk) = (64usize, 1024usize, 1024usize);
        let x_h = build_test_inputs(pm, pk);
        let (w_kn, w_nk_u32) = build_test_f16_weights(pn, pk);
        let x_gpu = dev.create_f32(&x_h);
        let out_gpu = dev.empty_f32(pm * pn);
        let partial = dev.empty_f32(64 * 1024);
        let w_gpu = WeightMatrix::F16Packed {
            buf: dev.create_u32(&w_nk_u32),
            rows: pn,
            cols: pk,
        };
        w_gpu.linear(dev, &x_gpu, &out_gpu, &partial, pm);
        dev.sync()?;
        let gpu_ref = dev.read_f32(&out_gpu)?;

        if let Some(npu_out) =
            session.try_gemm_f32_with_f16_weights(DType::F16, &x_h, &w_kn, pm, pn, pk)
        {
            let max_abs_err = gpu_ref
                .iter()
                .zip(npu_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            say!(
                json,
                "  Parity check     : [64,1024]x[1024,1024] max_abs_err={max_abs_err:.5} ({})",
                if max_abs_err < 1e-2 { "PASS" } else { "WARN" }
            );
            anyhow::ensure!(
                max_abs_err < 1e-2,
                "GPU vs NPU FP16 GEMM numerical parity failed: max_abs_err={max_abs_err:.5} >= 1e-2"
            );
        } else {
            say!(
                json,
                "  Parity check     : NPU executor declined parity test"
            );
        }
    }

    // 2. GEMM sweep: GPU-only vs NPU-only vs Concurrent GPU||NPU across prefill sizes.
    say!(
        json,
        "\n{:<16} | {:>11} | {:>11} | {:>14} | {:>8} | {:>10} | {:>18}",
        "Shape (MxNxK)",
        "GPU (TF/s)",
        "NPU (TF/s)",
        "GPU||NPU(TF/s)",
        "Speedup",
        "Contention",
        "Power (G/N/C W)"
    );
    say!(json, "{}", "-".repeat(104));

    let init_cal = session.calibration_snapshot();
    let mut cal_gpu_128_gflops = init_cal.gpu_prefill_gflops;
    let mut cal_npu_128_gflops = init_cal.npu_prefill_gflops;
    let mut cal_gpu_watts = init_cal.gpu_avg_watts;
    let mut cal_npu_watts = init_cal.npu_avg_watts;
    let mut cal_conc_watts = init_cal.concurrent_avg_watts;
    let mut cal_eta = init_cal.concurrent_contention_eta;
    let mut rec_min_batch: Option<usize> = None;
    let mut json_rows: Vec<serde_json::Value> = Vec::new();

    for &(n, k) in &[(4096usize, 4096usize), (5376usize, 5376usize)] {
        let (w_kn, w_nk_u32) = build_test_f16_weights(n, k);
        let w_gpu_a = WeightMatrix::F16Packed {
            buf: dev.create_u32(&w_nk_u32),
            rows: n,
            cols: k,
        };
        let w_gpu_b = WeightMatrix::F16Packed {
            buf: dev.create_u32(&w_nk_u32),
            rows: n,
            cols: k,
        };
        let partial = dev.empty_f32(128 * 1024);

        for &m in &[32usize, 64, 128, 256] {
            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let x_h = build_test_inputs(m, k);
            let x_gpu = dev.create_f32(&x_h);
            let out_gpu_a = dev.empty_f32(m * n);

            // Warmup GPU
            w_gpu_a.linear(dev, &x_gpu, &out_gpu_a, &partial, m);
            dev.sync()?;
            let g_meter = EnergyMeter::start();
            let t_g0 = Instant::now();
            for _ in 0..n_iters {
                w_gpu_a.linear(dev, &x_gpu, &out_gpu_a, &partial, m);
                dev.sync()?;
            }
            let gpu_s = t_g0.elapsed().as_secs_f64() / n_iters as f64;
            let g_energy = g_meter.finish();
            let gpu_w = g_energy.avg_watts;
            let gpu_tflops = (flops / gpu_s.max(1e-9)) / 1e12;

            let (npu_tflops, conc_tflops, speedup, contention, npu_w, conc_w) = if session
                .supports_f16_gemm()
            {
                // Warmup NPU (compiles/reloads QNN context cache and ramps HTP burst clocks).
                let mut warm = None;
                for _ in 0..3 {
                    warm = session.try_gemm_f32_with_f16_weights(DType::F16, &x_h, &w_kn, m, n, k);
                    if warm.is_none() {
                        break;
                    }
                }
                if warm.is_some() {
                    let n_meter = EnergyMeter::start();
                    let t_n0 = Instant::now();
                    for _ in 0..n_iters {
                        let _ =
                            session.try_gemm_f32_with_f16_weights(DType::F16, &x_h, &w_kn, m, n, k);
                    }
                    let npu_s = t_n0.elapsed().as_secs_f64() / n_iters as f64;
                    let n_energy = n_meter.finish();
                    let n_tf = (flops / npu_s.max(1e-9)) / 1e12;

                    // Concurrent GPU (Branch A) || NPU (Branch B): 2 * flops total work.
                    let out_gpu_b = dev.empty_f32(m * n);
                    w_gpu_b.linear(dev, &x_gpu, &out_gpu_b, &partial, m);
                    dev.sync()?;

                    let c_meter = EnergyMeter::start();
                    let t_c0 = Instant::now();
                    for _ in 0..n_iters {
                        std::thread::scope(|s| {
                            let h = s.spawn(|| {
                                session.try_gemm_f32_with_f16_weights(
                                    DType::F16,
                                    &x_h,
                                    &w_kn,
                                    m,
                                    n,
                                    k,
                                )
                            });
                            w_gpu_b.linear(dev, &x_gpu, &out_gpu_b, &partial, m);
                            let _ = dev.sync();
                            let _ = h.join();
                        });
                    }
                    let conc_s = t_c0.elapsed().as_secs_f64() / n_iters as f64;
                    let c_energy = c_meter.finish();
                    let c_tf = ((2.0 * flops) / conc_s.max(1e-9)) / 1e12;
                    let spd = n_tf / gpu_tflops.max(1e-6);
                    let sum_isolated = gpu_tflops + n_tf;
                    let cont = c_tf / sum_isolated.max(1e-6);

                    if n == 4096 && k == 4096 {
                        if (n_tf > gpu_tflops * 1.05 || c_tf > gpu_tflops * 1.10)
                            && rec_min_batch.is_none()
                        {
                            rec_min_batch = Some(m);
                        }
                        if m == 128 {
                            cal_gpu_128_gflops = gpu_tflops * 1000.0;
                            cal_npu_128_gflops = n_tf * 1000.0;
                            if g_energy.elapsed_s >= 0.25
                                && let Some(w) = gpu_w
                            {
                                cal_gpu_watts = w;
                            }
                            if n_energy.elapsed_s >= 0.25
                                && let Some(w) = n_energy.avg_watts
                            {
                                cal_npu_watts = w;
                            }
                            if c_energy.elapsed_s >= 0.25
                                && let Some(w) = c_energy.avg_watts
                            {
                                cal_conc_watts = w;
                            }
                            cal_eta = cont.clamp(0.35, 1.0);
                        }
                    }
                    (
                        n_tf,
                        c_tf,
                        spd,
                        cont,
                        n_energy.avg_watts,
                        c_energy.avg_watts,
                    )
                } else {
                    (0.0, gpu_tflops, 0.0, 1.0, None, None)
                }
            } else {
                (0.0, gpu_tflops, 0.0, 1.0, None, None)
            };

            let fmt_w = |w: Option<f64>| w.map_or_else(|| "-".to_owned(), |v| format!("{v:.0}"));
            let label = format!("{m}x{n}x{k}");
            json_rows.push(serde_json::json!({
                "shape": label,
                "m": m,
                "n": n,
                "k": k,
                "gpu_tflops": gpu_tflops,
                "npu_tflops": (npu_tflops > 0.0).then_some(npu_tflops),
                "concurrent_tflops": (npu_tflops > 0.0).then_some(conc_tflops),
                "speedup": (npu_tflops > 0.0).then_some(speedup),
                "contention": (npu_tflops > 0.0).then_some(contention),
                "gpu_watts": gpu_w,
                "npu_watts": npu_w,
                "concurrent_watts": conc_w,
            }));
            if npu_tflops > 0.0 {
                let p_str = format!("{}/{}/{}", fmt_w(gpu_w), fmt_w(npu_w), fmt_w(conc_w));
                say!(
                    json,
                    "{label:<16} | {:>11.3} | {:>11.3} | {:>14.3} | {:>7.2}x | {:>9.2}x | {:>18}",
                    gpu_tflops,
                    npu_tflops,
                    conc_tflops,
                    speedup,
                    contention,
                    p_str,
                );
            } else {
                let p_str = format!("{}/-/-", fmt_w(gpu_w));
                say!(
                    json,
                    "{label:<16} | {:>11.3} | {:>11} | {:>14} | {:>8} | {:>10} | {:>18}",
                    gpu_tflops,
                    "n/a",
                    "n/a",
                    "n/a",
                    "n/a",
                    p_str,
                );
            }
        }
    }

    // 3. Zero-copy GPU-buffer fast-path probe (e.g. AMD XDNA 2 dma-buf / hipHostRegister / PinnedHipStage + HIPRTC pack).
    if session.supports_f16_gemm() && probed.zero_copy != dubu_core::core::NpuZeroCopyKind::None {
        let partial_zc = dev.empty_f32(128 * 1024);
        for &(zm, zn, zk) in &[
            (64usize, 4096usize, 4096usize),
            (256, 4096, 4096),
            (256, 5376, 5376),
        ] {
            let z_flops = 2.0 * (zm as f64) * (zn as f64) * (zk as f64);
            let x_h = build_test_inputs(zm, zk);
            let (w_kn, w_nk_u32) = build_test_f16_weights(zn, zk);
            let x_gpu = dev.create_f32(&x_h);
            let out_gpu = dev.empty_f32(zm * zn);
            let _ = dev.sync();
            let before = session.stats();
            let warm = session.try_gemm_gpu_buffers(dev, &x_gpu, &out_gpu, &w_kn, zm, zn, zk);
            if warm == Some(true) {
                let t_zc0 = Instant::now();
                let mut ran_iters = 0usize;
                for _ in 0..n_iters {
                    if session.try_gemm_gpu_buffers(dev, &x_gpu, &out_gpu, &w_kn, zm, zn, zk)
                        == Some(true)
                    {
                        ran_iters += 1;
                    }
                }
                let zc_s = t_zc0.elapsed().as_secs_f64() / ran_iters.max(1) as f64;
                let zc_tf = (z_flops / zc_s.max(1e-9)) / 1e12;
                let after = session.stats();
                let d_ops = after.zero_copy_ops.saturating_sub(before.zero_copy_ops);
                let d_pack = after.pack_us.saturating_sub(before.pack_us);
                let d_handoff = after.handoff_us.saturating_sub(before.handoff_us);
                let d_exec = after.exec_us.saturating_sub(before.exec_us);
                let d_unpack = after.unpack_us.saturating_sub(before.unpack_us);
                say!(
                    json,
                    "Zero-copy GPU->NPU: [{zm}x{zn}x{zk}] {zc_tf:.3} TF/s ({:.2} ms/op) | ops={d_ops} avg_us: pack={} handoff={} exec={} unpack={}",
                    zc_s * 1000.0,
                    d_pack / d_ops.max(1),
                    d_handoff / d_ops.max(1),
                    d_exec / d_ops.max(1),
                    d_unpack / d_ops.max(1),
                );

                // Measure concurrent GPU || ZeroCopy-NPU on [256x5376x5376] (2x flops total).
                if zm == 256 && zn == 5376 && zk == 5376 {
                    let w_gpu_conc = WeightMatrix::F16Packed {
                        buf: dev.create_u32(&w_nk_u32),
                        rows: zn,
                        cols: zk,
                    };
                    let out_gpu_conc = dev.empty_f32(zm * zn);
                    w_gpu_conc.linear(dev, &x_gpu, &out_gpu_conc, &partial_zc, zm);
                    let _ = dev.sync();
                    let t_c0 = Instant::now();
                    for _ in 0..n_iters {
                        std::thread::scope(|s| {
                            let h = s.spawn(|| {
                                session
                                    .try_gemm_gpu_buffers(dev, &x_gpu, &out_gpu, &w_kn, zm, zn, zk)
                            });
                            w_gpu_conc.linear(dev, &x_gpu, &out_gpu_conc, &partial_zc, zm);
                            let _ = dev.sync();
                            let _ = h.join();
                        });
                    }
                    let conc_s = t_c0.elapsed().as_secs_f64() / n_iters as f64;
                    let conc_tf = ((2.0 * z_flops) / conc_s.max(1e-9)) / 1e12;
                    say!(
                        json,
                        "GPU||ZeroCopy-NPU : [{zm}x{zn}x{zk}] {conc_tf:.3} TF/s ({:.2} ms/pair)",
                        conc_s * 1000.0,
                    );
                    if zc_tf * 1000.0 > cal_npu_128_gflops {
                        cal_npu_128_gflops = zc_tf * 1000.0;
                        let zc_denom = (cal_gpu_128_gflops / 1000.0) + zc_tf;
                        if zc_denom > 1e-6 {
                            cal_eta = (conc_tf / zc_denom).clamp(0.35, 1.0);
                        }
                    }
                }
            } else {
                say!(
                    json,
                    "Zero-copy GPU->NPU: [{zm}x{zn}x{zk}] unavailable on this backend (result={warm:?})"
                );
            }
        }
    }

    let final_stats = session.stats();
    say!(
        json,
        "\nNPU stage stats  : zero_copy_ops={} quant_ops={} fused_ffn_ops={} cpu_moe_ops={} | pack_us={} handoff_us={} exec_us={} unpack_us={}",
        final_stats.zero_copy_ops,
        final_stats.quant_ops,
        final_stats.fused_ffn_ops,
        final_stats.cpu_moe_ops,
        final_stats.pack_us,
        final_stats.handoff_us,
        final_stats.exec_us,
        final_stats.unpack_us,
    );

    let mut cal_path_out: Option<String> = None;
    if save_calibration {
        let cache_dir = stack
            .npu
            .cache_dir
            .clone()
            .unwrap_or_else(ArtifactCache::default_cache_dir);
        let cal_path = cache_dir.join("npu-calibration.json");
        let cal = NpuCalibration {
            hardware_fingerprint: probed.fingerprint.clone(),
            gpu_prefill_gflops: cal_gpu_128_gflops,
            npu_prefill_gflops: cal_npu_128_gflops,
            handoff_overhead_us: init_cal.handoff_overhead_us,
            recommended_prefill_min_batch: rec_min_batch.unwrap_or(stack.npu.prefill_min_batch),
            gpu_avg_watts: cal_gpu_watts,
            npu_avg_watts: cal_npu_watts,
            concurrent_avg_watts: cal_conc_watts,
            package_tdp_watts: init_cal.package_tdp_watts,
            concurrent_contention_eta: cal_eta,
        };
        cal.save_to_file(&cal_path)?;
        cal_path_out = Some(cal_path.display().to_string());
        say!(
            json,
            "\nSaved NPU calibration to {} (gpu={:.1} GFLOP/s/{:.1}W, npu={:.1} GFLOP/s/{:.1}W, eta={:.2}, min_batch={})",
            cal_path.display(),
            cal.gpu_prefill_gflops,
            cal.gpu_avg_watts,
            cal.npu_prefill_gflops,
            cal.npu_avg_watts,
            cal.concurrent_contention_eta,
            cal.recommended_prefill_min_batch,
        );
    }

    Ok(serde_json::json!({
        "available": probed.available,
        "vendor": format!("{:?}", probed.vendor),
        "backend": format!("{:?}", probed.backend),
        "device_name": probed.device_name,
        "arch_id": probed.arch_id,
        "estimated_tops": probed.estimated_tops,
        "zero_copy": format!("{:?}", probed.zero_copy),
        "profile": session.effective_power_profile().as_str(),
        "f16_gemm": session.supports_f16_gemm(),
        "rows": json_rows,
        "stage_stats": {
            "zero_copy_ops": final_stats.zero_copy_ops,
            "quant_ops": final_stats.quant_ops,
            "fused_ffn_ops": final_stats.fused_ffn_ops,
            "cpu_moe_ops": final_stats.cpu_moe_ops,
            "pack_us": final_stats.pack_us,
            "handoff_us": final_stats.handoff_us,
            "exec_us": final_stats.exec_us,
            "unpack_us": final_stats.unpack_us,
        },
        "calibration_path": cal_path_out,
    }))
}
