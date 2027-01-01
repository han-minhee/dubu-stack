use crate::kernels::backend::{BackendPreference, Device};
use crate::kernels::{metal, quant};

#[test]
fn gpu_metal_iter4_cmma8_4sg_peak_and_uprog24_scalar_parity() {
    use std::sync::atomic::Ordering;

    let require_gpu = std::env::var("DUBU_REQUIRE_GPU_TESTS")
        .ok()
        .as_deref()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        assert!(
            !require_gpu,
            "DUBU_REQUIRE_GPU_TESTS=1 but Device::init failed"
        );
        return;
    };
    if dev.profile.backend_name != "metal-native" || !dev.supports_cmma8_f16_f32 {
        assert!(
            !require_gpu,
            "DUBU_REQUIRE_GPU_TESTS=1 expected metal-native cmma8, got {} (cmma8={})",
            dev.profile.backend_name, dev.supports_cmma8_f16_f32
        );
        return;
    }
    println!(
        "[metal-iter4-parity] device={} backend={} plane_dim={} cmma8={}",
        dev.profile.name,
        dev.profile.backend_name,
        dev.profile.plane_dim,
        dev.supports_cmma8_f16_f32
    );

    // Non-64-aligned rows & batch exercise partial boundary tiles across all 3 64x64 variants.
    let rows = 196usize;
    let cols = 256usize;
    let batch = 132usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 31 + 7) % 199) as f32 - 99.0) * 0.004)
        .collect();
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| (((i * 17 + 11) % 173) as f32 - 86.0) * 0.006)
        .collect();
    let gx = dev.create_f32(&x);
    let gx_rot = dev.empty_f32(batch * cols);
    quant::fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);

    // 1. DQ4 (U_PROG24): 4sg 10KiB & 4sg DB 19KiB vs 8sg 20KiB reference.
    {
        let p4 = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
        let ghi = dev.create_u32(&p4.plane_hi);
        let glo = dev.create_u32(&p4.plane_lo);
        let gsc = dev.create_u32(&p4.scales);
        let out_ref = dev.empty_f32(batch * rows);
        let out_var = dev.empty_f32(batch * rows);

        metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(1, Ordering::Relaxed);
        metal::launch_uprog24_cmma8_64x64_bk64(
            &dev, &ghi, &glo, &gsc, &gx_rot, &out_ref, batch, rows, cols,
        );
        let exp = dev.read_f32(&out_ref).unwrap();

        for var in [2u32, 3u32] {
            metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(var, Ordering::Relaxed);
            metal::launch_uprog24_cmma8_64x64_bk64(
                &dev, &ghi, &glo, &gsc, &gx_rot, &out_var, batch, rows, cols,
            );
            let got = dev.read_f32(&out_var).unwrap();
            let diff = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 5e-3, "metal uprog24 64x64 variant={var} diff={diff}");
        }
        metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(0, Ordering::Relaxed);
    }

    // 2. Row-Quad DQ3 (fmt_id=1), DQ5 (fmt_id=3), DQ6 (fmt_id=4): 4sg 10KiB & 4sg DB 19KiB vs 8sg.
    let p3 = dubu_core::core::quantize_u3_sliced(&w, rows, cols).unwrap();
    let p5 = dubu_core::core::quantize_uprog45(&w, rows, cols).unwrap();
    let p6 = dubu_core::core::quantize_uprog46(&w, rows, cols).unwrap();
    let cases = [
        (
            "DQ3",
            1u32,
            dev.create_u32(&p3.plane_b2),
            dev.create_u32(&p3.plane_b1),
            dev.create_u32(&p3.scales),
        ),
        (
            "DQ5",
            3u32,
            dev.create_u32(&p5.plane_b4),
            dev.create_u32(&p5.plane_b1),
            dev.create_u32(&p5.scales),
        ),
        (
            "DQ6",
            4u32,
            dev.create_u32(&p6.plane_b4),
            dev.create_u32(&p6.plane_b2),
            dev.create_u32(&p6.scales),
        ),
    ];
    let out_ref = dev.empty_f32(batch * rows);
    let out_var = dev.empty_f32(batch * rows);
    for (name, fmt_id, pa, pb, sc) in &cases {
        metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(1, Ordering::Relaxed);
        metal::launch_rq_cmma8_64x64_bk64(
            &dev, pa, pb, sc, &gx_rot, &out_ref, batch, rows, cols, *fmt_id,
        );
        let exp = dev.read_f32(&out_ref).unwrap();

        for var in [2u32, 3u32] {
            metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(var, Ordering::Relaxed);
            metal::launch_rq_cmma8_64x64_bk64(
                &dev, pa, pb, sc, &gx_rot, &out_var, batch, rows, cols, *fmt_id,
            );
            let got = dev.read_f32(&out_var).unwrap();
            let diff = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 5e-3,
                "metal rq {name} 64x64 variant={var} diff={diff}"
            );
        }
    }
    metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(0, Ordering::Relaxed);
}

#[test]
#[ignore = "live Apple Silicon Iter-4 cmma8 4sg 10KiB / DB 19KiB vs 8sg 20KiB + DQ4 scalar decode A/B; run with --ignored --nocapture --test-threads=1"]
fn bench_metal_iter4_cmma8_peak_ab() {
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || !dev.supports_cmma8_f16_f32 {
        return;
    }

    fn time_min_med_ms(dev: &Device, iters: usize, mut f: impl FnMut()) -> (f64, f64) {
        for _ in 0..4 {
            f();
        }
        dev.sync().unwrap();
        let mut samples = Vec::with_capacity(9);
        for _ in 0..9 {
            let t0 = Instant::now();
            for _ in 0..iters {
                f();
            }
            dev.sync().unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64));
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        (samples[0], samples[samples.len() / 2])
    }

    println!(
        "\n=== Apple Silicon Iter-4 cmma8 4sg 10KiB (3 TG/core) vs DB 19KiB vs 8sg 20KiB A/B ({}, {:.1} GB/s peak) ===",
        dev.profile.name, dev.profile.estimated_bandwidth_gbs
    );

    // Warm DVFS clocks.
    {
        let w_x = dev.create_f32(&vec![0.05f32; 4096]);
        let w_o = dev.empty_f32(4096);
        let w_hi = dev.create_u32(&vec![0x5A5Au32; 4096 * (4096 / 32) * 2]);
        let w_lo = dev.create_u32(&vec![0x3C3Cu32; 4096 * (4096 / 32) * 2]);
        let w_sc = dev.create_u32(&vec![0xA0A0_A0A0u32; 4096 * (4096 / 32)]);
        for _ in 0..24 {
            let _ = metal::try_gemv_uprog24_metal_u4_f4(
                &dev, &w_hi, &w_lo, &w_sc, &w_x, &w_o, 4096, 4096,
            );
        }
        dev.sync().unwrap();
    }

    let batch = 128usize;
    for &(label, rows, cols) in &[
        ("4096x4096", 4096usize, 4096usize),
        ("gemma4_o_5376x8192", 5376, 8192),
        ("mlp_14336x4096", 14336, 4096),
    ] {
        let rq = rows / 4;
        let bpr = cols / 32;
        let gxb = dev.create_f32(&vec![0.05f32; batch * cols]);
        let goutb = dev.empty_f32(batch * rows);
        let gsc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let flops = 2.0 * (batch as f64) * (rows as f64) * (cols as f64);

        // DQ4 (U_PROG24)
        let ghi = dev.create_u32(&vec![0x5A5Au32; rows * bpr * 2]);
        let glo = dev.create_u32(&vec![0x3C3Cu32; rows * bpr * 2]);
        metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(1, Ordering::Relaxed);
        let (min_8, med_8) = time_min_med_ms(&dev, 4, || {
            metal::launch_uprog24_cmma8_64x64_bk64(
                &dev, &ghi, &glo, &gsc, &gxb, &goutb, batch, rows, cols,
            );
        });
        metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(2, Ordering::Relaxed);
        let (min_4, med_4) = time_min_med_ms(&dev, 4, || {
            metal::launch_uprog24_cmma8_64x64_bk64(
                &dev, &ghi, &glo, &gsc, &gxb, &goutb, batch, rows, cols,
            );
        });
        metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(3, Ordering::Relaxed);
        let (min_db, med_db) = time_min_med_ms(&dev, 4, || {
            metal::launch_uprog24_cmma8_64x64_bk64(
                &dev, &ghi, &glo, &gsc, &gxb, &goutb, batch, rows, cols,
            );
        });
        metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(0, Ordering::Relaxed);
        println!(
            "cmma8 DQ4 {label:<18} B={batch} | 8sg 20K: {min_8:.3}/{med_8:.3} ms ({:.2} TFLOPS) | 4sg_bk32 10K: {min_4:.3}/{med_4:.3} ms ({:.2} TFLOPS, {:.2}x) | 4sg_bk64 19K: {min_db:.3}/{med_db:.3} ms ({:.2} TFLOPS, {:.2}x)",
            flops / (min_8 * 1e9),
            flops / (min_4 * 1e9),
            min_8 / min_4,
            flops / (min_db * 1e9),
            min_8 / min_db,
        );

        // Row-Quad DQ3 / DQ5 / DQ6
        let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let gb4 = dev.create_u32(&vec![0x1234_5678u32; rq * bpr * 16]);
        for (name, fmt_id, pa, pb) in [
            ("DQ3", 1u32, &gb2, &gb1),
            ("DQ5", 3u32, &gb4, &gb1),
            ("DQ6", 4u32, &gb4, &gb2),
        ] {
            metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(1, Ordering::Relaxed);
            let (min_8, med_8) = time_min_med_ms(&dev, 4, || {
                metal::launch_rq_cmma8_64x64_bk64(
                    &dev, pa, pb, &gsc, &gxb, &goutb, batch, rows, cols, fmt_id,
                );
            });
            metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(2, Ordering::Relaxed);
            let (min_4, med_4) = time_min_med_ms(&dev, 4, || {
                metal::launch_rq_cmma8_64x64_bk64(
                    &dev, pa, pb, &gsc, &gxb, &goutb, batch, rows, cols, fmt_id,
                );
            });
            metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(3, Ordering::Relaxed);
            let (min_db, med_db) = time_min_med_ms(&dev, 4, || {
                metal::launch_rq_cmma8_64x64_bk64(
                    &dev, pa, pb, &gsc, &gxb, &goutb, batch, rows, cols, fmt_id,
                );
            });
            metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(0, Ordering::Relaxed);
            println!(
                "cmma8 {name} {label:<18} B={batch} | 8sg 20K: {min_8:.3}/{med_8:.3} ms ({:.2} TFLOPS) | 4sg_bk32 10K: {min_4:.3}/{med_4:.3} ms ({:.2} TFLOPS, {:.2}x) | 4sg_bk64 19K: {min_db:.3}/{med_db:.3} ms ({:.2} TFLOPS, {:.2}x)",
                flops / (min_8 * 1e9),
                flops / (min_4 * 1e9),
                min_8 / min_4,
                flops / (min_db * 1e9),
                min_8 / min_db,
            );
        }

        // DQ4 scalar-accumulator B=1 decode GEMV bandwidth check.
        let gx1 = dev.create_f32(&vec![0.05f32; cols]);
        let gout1 = dev.empty_f32(rows);
        let bytes4 = (rows * bpr * 16 + rq * bpr * 4) as f64;
        let (min_d4, med_d4) = time_min_med_ms(&dev, 12, || {
            assert!(metal::try_gemv_uprog24_metal_u4_f4(
                &dev, &ghi, &glo, &gsc, &gx1, &gout1, rows, cols,
            ));
        });
        println!(
            "Decode DQ4 scalar {label:<18} | min: {min_d4:.3} ms ({:.1} GB/s) | med: {med_d4:.3} ms ({:.1} GB/s)",
            bytes4 / (min_d4 * 1e6),
            bytes4 / (med_d4 * 1e6),
        );
    }
}
