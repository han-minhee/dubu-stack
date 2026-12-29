use crate::core::profile::DeviceProfile;
use crate::kernels::backend::{BackendPreference, Device};
use crate::kernels::metal::policy::{
    METAL_MAX_THREADGROUP_BYTES, MetalConcurrentPolicy, MetalHardwareTier, MetalPrefillTile,
    MetalTileOverride, metal_gemv_cdim_for_tier, select_metal_prefill_tile,
};
use crate::kernels::{metal, norm, quant};

#[test]
fn metal_concurrent_policy_guards_24gib_uma_and_allows_small_or_ultra() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let m4_24g = DeviceProfile::for_apple_silicon("Apple M4", "metal-native", 32, 32768, true);
    // 20 GB dense model on 24 GiB M4 (17.2 / 20.4 GiB = 84%): MUST remain strictly serial.
    let big_m4 = MetalConcurrentPolicy::evaluate(&m4_24g, false, 17 * GIB, 20 * GIB, 32);
    assert!(!big_m4.allow_concurrent_dispatch);
    assert_eq!(big_m4.periodic_sync_stride, 4);
    assert!(big_m4.working_set_pct > 65);

    // Small 4B model on 24 GiB M4 (2.7 / 20.4 GiB = 13%): safe for small-grid concurrent dispatch.
    let small_m4 = MetalConcurrentPolicy::evaluate(&m4_24g, false, 3 * GIB, 20 * GIB, 32);
    assert!(small_m4.allow_concurrent_dispatch);
    assert_eq!(small_m4.periodic_sync_stride, 4);

    // Large grid on small model still stays serial to avoid encoder overhead.
    let huge_grid = MetalConcurrentPolicy::evaluate(&m4_24g, false, 3 * GIB, 20 * GIB, 256);
    assert!(!huge_grid.allow_concurrent_dispatch);

    // M4 Ultra (512 GiB UMA, 64 MiB SLC): 100 GiB model is ~22% UMA -> safe, stride=8.
    let m4_ultra =
        DeviceProfile::for_apple_silicon("Apple M4 Ultra", "metal-native", 32, 32768, true);
    assert_eq!(
        MetalHardwareTier::from_profile(&m4_ultra, false),
        MetalHardwareTier::Ultra
    );
    let ultra_dec = MetalConcurrentPolicy::evaluate(&m4_ultra, false, 100 * GIB, 450 * GIB, 128);
    assert!(ultra_dec.allow_concurrent_dispatch);
    assert_eq!(ultra_dec.periodic_sync_stride, 8);

    // M5 / M6+ Metal 4 Neural Accelerators (strictly gated on M5+, NOT M4!).
    let m5_max = DeviceProfile::for_apple_silicon("Apple M5 Max", "metal-native", 32, 32768, true);
    assert_eq!(
        MetalHardwareTier::from_profile(&m5_max, true),
        MetalHardwareTier::Metal4Neural { is_ultra: false }
    );
    let m6_ultra =
        DeviceProfile::for_apple_silicon("Apple M6 Ultra", "metal-native", 32, 32768, true);
    assert_eq!(
        MetalHardwareTier::from_profile(&m6_ultra, true),
        MetalHardwareTier::Metal4Neural { is_ultra: true }
    );
}

#[test]
fn metal_prefill_tile_selection_respects_32kib_ultra_slc_and_metal4() {
    for tile in [
        MetalPrefillTile::Metal4CooperativeTensor16x16,
        MetalPrefillTile::Cmma8_64x8,
        MetalPrefillTile::Cmma8_64x16,
        MetalPrefillTile::Cmma8_64x32_4sgBk64,
        MetalPrefillTile::Cmma8_64x64_8sgBk64,
        MetalPrefillTile::Cmma8_64x32_8sgBk32,
        MetalPrefillTile::Cmma8_64x64_8sgBk32,
    ] {
        assert!(
            tile.threadgroup_bytes() <= METAL_MAX_THREADGROUP_BYTES,
            "tile {tile:?} exceeds 32 KiB Apple threadgroup limit ({} B)",
            tile.threadgroup_bytes()
        );
    }

    // M4 Base at batch=32 stays on 64x32 4sg BK=64; at batch=128 rows=4096 promotes to 64x64 BK=64.
    assert_eq!(
        select_metal_prefill_tile(
            32,
            4096,
            4096,
            true,
            32768,
            false,
            MetalHardwareTier::BaseProMax,
            MetalTileOverride::Auto,
        ),
        MetalPrefillTile::Cmma8_64x32_4sgBk64
    );
    assert_eq!(
        select_metal_prefill_tile(
            128,
            4096,
            4096,
            true,
            32768,
            false,
            MetalHardwareTier::BaseProMax,
            MetalTileOverride::Auto,
        ),
        MetalPrefillTile::Cmma8_64x64_8sgBk64
    );
    // BaseProMax large-K 30B/31B MLP (cols=6144 > 4096) promotes to 64x64_4sg_bk32 (10.0 KiB,
    // 3 TGs/core, 2.83–2.98 TFLOPS) at batch >= 64 when grid >= 120 tiles (e.g. 21504x5376 M=64
    // or 12288x6144 M=128), while smaller M=64 grids (4096x4096 = 64 tiles, 1024x5376 = 16 tiles)
    // stay on 64x32_4sg_bk64 to keep all cores busy.
    assert_eq!(
        select_metal_prefill_tile(
            128,
            12288,
            6144,
            true,
            32768,
            false,
            MetalHardwareTier::BaseProMax,
            MetalTileOverride::Auto,
        ),
        MetalPrefillTile::Cmma8_64x64_8sgBk64
    );
    assert_eq!(
        select_metal_prefill_tile(
            64,
            21504,
            5376,
            true,
            32768,
            false,
            MetalHardwareTier::BaseProMax,
            MetalTileOverride::Auto,
        ),
        MetalPrefillTile::Cmma8_64x64_8sgBk64
    );
    assert_eq!(
        select_metal_prefill_tile(
            64,
            4096,
            4096,
            true,
            32768,
            false,
            MetalHardwareTier::BaseProMax,
            MetalTileOverride::Auto,
        ),
        MetalPrefillTile::Cmma8_64x32_4sgBk64
    );

    // M4 Ultra (60-80 cores): batch=64 rows=4096 has only 64 tiles (<160) -> keeps 64x32 4sg (128 tiles);
    // batch=256 rows=4096 has 256 tiles (>=160) -> promotes to 64x64 BK=64 to halve weight reads!
    assert_eq!(
        select_metal_prefill_tile(
            64,
            4096,
            4096,
            true,
            32768,
            false,
            MetalHardwareTier::Ultra,
            MetalTileOverride::Auto,
        ),
        MetalPrefillTile::Cmma8_64x32_4sgBk64
    );
    assert_eq!(
        select_metal_prefill_tile(
            256,
            4096,
            4096,
            true,
            32768,
            false,
            MetalHardwareTier::Ultra,
            MetalTileOverride::Auto,
        ),
        MetalPrefillTile::Cmma8_64x64_8sgBk64
    );

    // Future M5/M6+ Metal 4 exposing 16x16 cooperative_tensor takes Metal4CooperativeTensor16x16
    // for batch >= 9 and cleanly falls back to Cmma8_64x8 for 5 <= batch <= 8.
    assert_eq!(
        select_metal_prefill_tile(
            64,
            4096,
            4096,
            true,
            32768,
            true,
            MetalHardwareTier::Metal4Neural { is_ultra: false },
            MetalTileOverride::Auto,
        ),
        MetalPrefillTile::Metal4CooperativeTensor16x16
    );
    assert_eq!(
        select_metal_prefill_tile(
            8,
            4096,
            4096,
            true,
            32768,
            true,
            MetalHardwareTier::Metal4Neural { is_ultra: false },
            MetalTileOverride::Auto,
        ),
        MetalPrefillTile::Cmma8_64x8
    );
}

#[test]
fn metal_gemv_cdim_scales_across_m4_max_ultra_and_m6() {
    assert_eq!(metal_gemv_cdim_for_tier(1024, 120.0, 16 << 20, None), 128);
    assert_eq!(metal_gemv_cdim_for_tier(4096, 120.0, 16 << 20, None), 256);
    assert_eq!(metal_gemv_cdim_for_tier(4096, 546.0, 32 << 20, None), 128);
    assert_eq!(metal_gemv_cdim_for_tier(8192, 1092.0, 64 << 20, None), 128);
    assert_eq!(metal_gemv_cdim_for_tier(16384, 1200.0, 64 << 20, None), 256);
    assert_eq!(
        metal_gemv_cdim_for_tier(8192, 1092.0, 64 << 20, Some(256)),
        256
    );
}

#[test]
fn metal_cmma8_64x64_4sg_shmem_within_32kib() {
    assert_eq!(metal::METAL_CMMA8_64X64_BK32_4SG_SHMEM_BYTES, 10_240);
    assert_eq!(metal::METAL_CMMA8_64X64_BK64_4SG_SHMEM_BYTES, 19_456);
    assert_eq!(metal::METAL_CMMA8_64X16_BK32_4SG_SHMEM_BYTES, 6_784);
    assert_eq!(metal::METAL_CMMA8_64X8_BK32_4SG_SHMEM_BYTES, 6_208);
    const {
        assert!(metal::METAL_CMMA8_64X64_BK32_4SG_SHMEM_BYTES * 3 <= METAL_MAX_THREADGROUP_BYTES);
        assert!(metal::METAL_CMMA8_64X64_BK64_4SG_SHMEM_BYTES <= METAL_MAX_THREADGROUP_BYTES);
        assert!(metal::METAL_CMMA8_64X16_BK32_4SG_SHMEM_BYTES * 4 <= METAL_MAX_THREADGROUP_BYTES);
        assert!(metal::METAL_CMMA8_64X8_BK32_4SG_SHMEM_BYTES * 5 <= METAL_MAX_THREADGROUP_BYTES);
    }
}

#[test]
fn gpu_metal_iter5_batched_decode_and_long_prefill_parity() {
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
        "[metal-iter5-parity] device={} backend={} plane_dim={} cmma8={}",
        dev.profile.name,
        dev.profile.backend_name,
        dev.profile.plane_dim,
        dev.supports_cmma8_f16_f32
    );

    // Non-64-aligned rows (196) and cols=256 exercise boundary masking across all paths.
    let rows = 196usize;
    let cols = 256usize;
    let max_batch = 260usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 31 + 7) % 199) as f32 - 99.0) * 0.004)
        .collect();
    let x_all: Vec<f32> = (0..max_batch * cols)
        .map(|i| (((i * 17 + 11) % 173) as f32 - 86.0) * 0.006)
        .collect();
    let p4 = crate::core::quantize_uprog24(&w, rows, cols).unwrap();
    let p3 = crate::core::quantize_u3_sliced(&w, rows, cols).unwrap();
    let p3x = crate::core::quantize_uspq3_ldlq(&w, rows, cols).unwrap();
    let p5 = crate::core::quantize_uprog45(&w, rows, cols).unwrap();
    let p6 = crate::core::quantize_uprog46(&w, rows, cols).unwrap();

    let ghi4 = dev.create_u32(&p4.plane_hi);
    let glo4 = dev.create_u32(&p4.plane_lo);
    let gsc4 = dev.create_u32(&p4.scales);
    let gb2_3 = dev.create_u32(&p3.plane_b2);
    let gb1_3 = dev.create_u32(&p3.plane_b1);
    let gsc3 = dev.create_u32(&p3.scales);
    let gb2_3x = dev.create_u32(&p3x.dense.plane_b2);
    let gb1_3x = dev.create_u32(&p3x.dense.plane_b1);
    let gsc3x = dev.create_u32(&p3x.dense.scales);
    let gol3x = dev.create_u32(&p3x.outliers);
    let gb4_5 = dev.create_u32(&p5.plane_b4);
    let gb1_5 = dev.create_u32(&p5.plane_b1);
    let gsc5 = dev.create_u32(&p5.scales);
    let gb4_6 = dev.create_u32(&p6.plane_b4);
    let gb2_6 = dev.create_u32(&p6.plane_b2);
    let gsc6 = dev.create_u32(&p6.scales);

    // 1. Batched decode parity across B = 2, 3, 4, 5, 8, 9, 13, 16 (scalar modes 1 & 3 + 4sg cmma16 mode 2).
    for &batch in &[2usize, 3, 4, 5, 8, 9, 13, 16] {
        let gx = dev.create_f32(&x_all[..batch * cols]);
        let gx_rot = dev.empty_f32(batch * cols);
        quant::fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);
        let out_ref = dev.empty_f32(batch * rows);
        let out_got = dev.empty_f32(batch * rows);

        // DQ4 (U_PROG24)
        metal::batched_gemv::TEST_BYPASS_METAL_BATCHED_DECODE.store(true, Ordering::Relaxed);
        quant::gemm_uprog24_full(
            &dev, &ghi4, &glo4, &gsc4, &gx_rot, &out_ref, batch, rows, cols,
        );
        metal::batched_gemv::TEST_BYPASS_METAL_BATCHED_DECODE.store(false, Ordering::Relaxed);
        let exp = dev.read_f32(&out_ref).unwrap();
        for mode in [1u32, 2u32] {
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(mode, Ordering::Relaxed);
            quant::gemm_uprog24_full(
                &dev, &ghi4, &glo4, &gsc4, &gx_rot, &out_got, batch, rows, cols,
            );
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(0, Ordering::Relaxed);
            let got = dev.read_f32(&out_got).unwrap();
            let diff = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 5e-3,
                "metal batched DQ4 batch={batch} mode={mode} diff={diff}"
            );
        }

        // DQ3 / DQ5 / DQ6
        for (name, fmt_id) in [("DQ3", 1u32), ("DQ5", 3u32), ("DQ6", 4u32)] {
            metal::batched_gemv::TEST_BYPASS_METAL_BATCHED_DECODE.store(true, Ordering::Relaxed);
            match fmt_id {
                1 => quant::gemm_u3_sliced(
                    &dev, &gb2_3, &gb1_3, &gsc3, &gx_rot, &out_ref, batch, rows, cols,
                ),
                3 => quant::gemm_uprog45(
                    &dev, &gb4_5, &gb1_5, &gsc5, &gx_rot, &out_ref, batch, rows, cols,
                ),
                _ => quant::gemm_uprog46(
                    &dev, &gb4_6, &gb2_6, &gsc6, &gx_rot, &out_ref, batch, rows, cols,
                ),
            }
            metal::batched_gemv::TEST_BYPASS_METAL_BATCHED_DECODE.store(false, Ordering::Relaxed);
            let exp = dev.read_f32(&out_ref).unwrap();
            for mode in [1u32, 2u32] {
                metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(mode, Ordering::Relaxed);
                match fmt_id {
                    1 => quant::gemm_u3_sliced(
                        &dev, &gb2_3, &gb1_3, &gsc3, &gx_rot, &out_got, batch, rows, cols,
                    ),
                    3 => quant::gemm_uprog45(
                        &dev, &gb4_5, &gb1_5, &gsc5, &gx_rot, &out_got, batch, rows, cols,
                    ),
                    _ => quant::gemm_uprog46(
                        &dev, &gb4_6, &gb2_6, &gsc6, &gx_rot, &out_got, batch, rows, cols,
                    ),
                }
                metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(0, Ordering::Relaxed);
                let got = dev.read_f32(&out_got).unwrap();
                let diff = got
                    .iter()
                    .zip(exp.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff < 5e-3,
                    "metal batched {name} batch={batch} mode={mode} diff={diff}"
                );
            }
        }

        // Fused 1-launch DQ3X (U_SPQ3_LDLQ)
        metal::batched_gemv::TEST_BYPASS_METAL_BATCHED_DECODE.store(true, Ordering::Relaxed);
        quant::gemm_uspq3_ldlq(
            &dev, &gb2_3x, &gb1_3x, &gsc3x, &gol3x, &gx_rot, &out_ref, batch, rows, cols,
        );
        metal::batched_gemv::TEST_BYPASS_METAL_BATCHED_DECODE.store(false, Ordering::Relaxed);
        let exp = dev.read_f32(&out_ref).unwrap();
        for mode in [0u32, 1u32, 2u32] {
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(mode, Ordering::Relaxed);
            quant::gemm_uspq3_ldlq(
                &dev, &gb2_3x, &gb1_3x, &gsc3x, &gol3x, &gx_rot, &out_got, batch, rows, cols,
            );
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(0, Ordering::Relaxed);
            let got = dev.read_f32(&out_got).unwrap();
            let diff = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 5e-3,
                "metal batched DQ3X batch={batch} mode={mode} diff={diff}"
            );
        }
    }

    // 2. Long prefill parity on non-64-aligned batch=260, rows=196 via 64x64_4sg_bk32 10K.
    {
        let batch = max_batch;
        let gx = dev.create_f32(&x_all);
        let gx_rot = dev.empty_f32(batch * cols);
        quant::fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);
        let out_ref = dev.empty_f32(batch * rows);
        let out_new = dev.empty_f32(batch * rows);

        metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(1, Ordering::Relaxed);
        metal::launch_uprog24_cmma8_64x64_bk64(
            &dev, &ghi4, &glo4, &gsc4, &gx_rot, &out_ref, batch, rows, cols,
        );
        metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(2, Ordering::Relaxed);
        metal::launch_uprog24_cmma8_64x64_bk64(
            &dev, &ghi4, &glo4, &gsc4, &gx_rot, &out_new, batch, rows, cols,
        );
        metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(0, Ordering::Relaxed);
        let diff4 = dev
            .read_f32(&out_new)
            .unwrap()
            .iter()
            .zip(dev.read_f32(&out_ref).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff4 < 5e-3, "metal DQ4 M=260 64x64_4sg_bk32 diff={diff4}");

        for (name, fmt_id, pa, pb, sc) in [
            ("DQ3", 1u32, &gb2_3, &gb1_3, &gsc3),
            ("DQ5", 3u32, &gb4_5, &gb1_5, &gsc5),
            ("DQ6", 4u32, &gb4_6, &gb2_6, &gsc6),
        ] {
            metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(1, Ordering::Relaxed);
            metal::launch_rq_cmma8_64x64_bk64(
                &dev, pa, pb, sc, &gx_rot, &out_ref, batch, rows, cols, fmt_id,
            );
            metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(2, Ordering::Relaxed);
            metal::launch_rq_cmma8_64x64_bk64(
                &dev, pa, pb, sc, &gx_rot, &out_new, batch, rows, cols, fmt_id,
            );
            metal::cmma8_prefill::TEST_CMMA_64X64_VARIANT.store(0, Ordering::Relaxed);
            let diff = dev
                .read_f32(&out_new)
                .unwrap()
                .iter()
                .zip(dev.read_f32(&out_ref).unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 5e-3, "metal {name} M=260 64x64_4sg_bk32 diff={diff}");
        }
    }
}

#[test]
#[ignore = "live Apple Silicon Iter-5 batched decode (B=1..16) + long prefill (M=64..512) A/B; run with --ignored --nocapture --test-threads=1"]
fn bench_metal_iter5_batched_decode_and_long_prefill_ab() {
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || !dev.supports_cmma8_f16_f32 {
        return;
    }

    fn time_min_med_ms(dev: &Device, iters: usize, mut f: impl FnMut()) -> (f64, f64) {
        for _ in 0..3 {
            f();
        }
        dev.sync().unwrap();
        let mut samples = Vec::with_capacity(7);
        for _ in 0..7 {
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
        "\n=== Apple Silicon Iter-5 Batched Decode (B=1,2,4,8,16) + Long Prefill (M=64,128,256,512) A/B ({}, {:.1} GB/s) ===",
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

    // PART 1: Batched Decode (B = 1, 2, 4, 8, 16) on 4096x4096 and gemma4_o_5376x8192.
    println!("\n--- PART 1: Batched Decode (B=1,2,4,8,16) ---");
    for &(label, rows, cols) in &[
        ("4096x4096", 4096usize, 4096usize),
        ("gemma4_o_5376x8192", 5376, 8192),
    ] {
        let rq = rows / 4;
        let bpr = cols / 32;
        let ghi = dev.create_u32(&vec![0x5A5Au32; rows * bpr * 2]);
        let glo = dev.create_u32(&vec![0x3C3Cu32; rows * bpr * 2]);
        let gsc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let gb4 = dev.create_u32(&vec![0x1234_5678u32; rq * bpr * 16]);
        let gol = dev.create_u32(&vec![0x3F80_0001u32; rows * 16]);

        let gx1 = dev.create_f32(&vec![0.05f32; cols]);
        let go1 = dev.empty_f32(rows);
        let (b1_dq4, _) = time_min_med_ms(&dev, 10, || {
            quant::gemm_uprog24_full(&dev, &ghi, &glo, &gsc, &gx1, &go1, 1, rows, cols);
        });
        let (b1_dq3x, _) = time_min_med_ms(&dev, 10, || {
            quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &gol, &gx1, &go1, rows, cols);
        });
        let (b1_dq5, _) = time_min_med_ms(&dev, 10, || {
            quant::gemv_uprog45(&dev, &gb4, &gb1, &gsc, &gx1, &go1, rows, cols, false);
        });
        println!(
            "B=1 baseline {label:<18} | DQ4: {b1_dq4:.3} ms | DQ3X: {b1_dq3x:.3} ms | DQ5: {b1_dq5:.3} ms"
        );

        for &batch in &[2usize, 4, 8, 16] {
            let gxb = dev.create_f32(&vec![0.05f32; batch * cols]);
            let gob = dev.empty_f32(batch * rows);
            let bytes4 = (rows * bpr * 16 + rq * bpr * 4) as f64;
            let bytes3x = ((rq * bpr * 13 + rows * 16) * 4) as f64;
            let bytes5 = (rq * bpr * 21 * 4) as f64;

            // DQ4
            metal::batched_gemv::TEST_BYPASS_METAL_BATCHED_DECODE.store(true, Ordering::Relaxed);
            let (leg4, _) = time_min_med_ms(&dev, 6, || {
                quant::gemm_uprog24_full(&dev, &ghi, &glo, &gsc, &gxb, &gob, batch, rows, cols);
            });
            metal::batched_gemv::TEST_BYPASS_METAL_BATCHED_DECODE.store(false, Ordering::Relaxed);
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(1, Ordering::Relaxed);
            let (sc4, _) = time_min_med_ms(&dev, 6, || {
                quant::gemm_uprog24_full(&dev, &ghi, &glo, &gsc, &gxb, &gob, batch, rows, cols);
            });
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(2, Ordering::Relaxed);
            let (cm4, _) = time_min_med_ms(&dev, 6, || {
                quant::gemm_uprog24_full(&dev, &ghi, &glo, &gsc, &gxb, &gob, batch, rows, cols);
            });
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(0, Ordering::Relaxed);
            let best4 = sc4.min(cm4);
            println!(
                "DQ4  {label:<18} B={batch:<2} | leg: {leg4:.3} ms | reg_sc: {sc4:.3} ms | 4sg_cmma: {cm4:.3} ms | best: {best4:.3} ms ({:.2}x vs leg, {:.1} GB/s w, {:.2}x tok/s vs B=1)",
                leg4 / best4,
                bytes4 / (best4 * 1e6),
                (batch as f64) * b1_dq4 / best4
            );

            // DQ3X (fused 1-launch vs legacy 2-launch)
            metal::batched_gemv::TEST_BYPASS_METAL_BATCHED_DECODE.store(true, Ordering::Relaxed);
            let (leg3x, _) = time_min_med_ms(&dev, 6, || {
                quant::gemm_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &gol, &gxb, &gob, batch, rows, cols);
            });
            metal::batched_gemv::TEST_BYPASS_METAL_BATCHED_DECODE.store(false, Ordering::Relaxed);
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(1, Ordering::Relaxed);
            let (sc3x, _) = time_min_med_ms(&dev, 6, || {
                quant::gemm_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &gol, &gxb, &gob, batch, rows, cols);
            });
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(2, Ordering::Relaxed);
            let (cm3x, _) = time_min_med_ms(&dev, 6, || {
                quant::gemm_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &gol, &gxb, &gob, batch, rows, cols);
            });
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(0, Ordering::Relaxed);
            let best3x = sc3x.min(cm3x);
            println!(
                "DQ3X {label:<18} B={batch:<2} | leg: {leg3x:.3} ms | fused_sc:   {sc3x:.3} ms | cmma16+ol:  {cm3x:.3} ms | best: {best3x:.3} ms ({:.2}x vs leg, {:.1} GB/s w, {:.2}x tok/s vs B=1)",
                leg3x / best3x,
                bytes3x / (best3x * 1e6),
                (batch as f64) * b1_dq3x / best3x
            );

            // DQ5
            metal::batched_gemv::TEST_BYPASS_METAL_BATCHED_DECODE.store(true, Ordering::Relaxed);
            let (leg5, _) = time_min_med_ms(&dev, 6, || {
                quant::gemm_uprog45(&dev, &gb4, &gb1, &gsc, &gxb, &gob, batch, rows, cols);
            });
            metal::batched_gemv::TEST_BYPASS_METAL_BATCHED_DECODE.store(false, Ordering::Relaxed);
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(1, Ordering::Relaxed);
            let (sc5, _) = time_min_med_ms(&dev, 6, || {
                quant::gemm_uprog45(&dev, &gb4, &gb1, &gsc, &gxb, &gob, batch, rows, cols);
            });
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(2, Ordering::Relaxed);
            let (cm5, _) = time_min_med_ms(&dev, 6, || {
                quant::gemm_uprog45(&dev, &gb4, &gb1, &gsc, &gxb, &gob, batch, rows, cols);
            });
            metal::batched_gemv::TEST_BATCHED_DECODE_MODE.store(0, Ordering::Relaxed);
            let best5 = sc5.min(cm5);
            println!(
                "DQ5  {label:<18} B={batch:<2} | leg: {leg5:.3} ms | scalar(b8): {sc5:.3} ms | cmma16:     {cm5:.3} ms | best: {best5:.3} ms ({:.2}x vs leg, {:.1} GB/s w, {:.2}x tok/s vs B=1)",
                leg5 / best5,
                bytes5 / (best5 * 1e6),
                (batch as f64) * b1_dq5 / best5
            );
        }
    }

    // PART 2: Long Prefill (M = 64, 128, 256, 512) — old 64x32_4sg_bk64 vs unlocked 64x64_4sg_bk32 10K.
    println!("\n--- PART 2: Long Prefill (M=64,128,256,512) ---");
    for &(label, rows, cols) in &[
        ("4096x4096", 4096usize, 4096usize),
        ("gemma4_o_5376x8192", 5376, 8192),
        ("gemma4_mlp_21504x5376", 21504, 5376),
    ] {
        let rq = rows / 4;
        let bpr = cols / 32;
        let ghi = dev.create_u32(&vec![0x5A5Au32; rows * bpr * 2]);
        let glo = dev.create_u32(&vec![0x3C3Cu32; rows * bpr * 2]);
        let gsc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let gb4 = dev.create_u32(&vec![0x1234_5678u32; rq * bpr * 16]);

        for &batch in &[64usize, 128, 256, 512] {
            let gxb = dev.create_f32(&vec![0.05f32; batch * cols]);
            let gob = dev.empty_f32(batch * rows);
            let flops = 2.0 * (batch as f64) * (rows as f64) * (cols as f64);

            // Row-Quad DQ3 & DQ5: old policy 64x32_4sg_bk64 (TEST_BYPASS_RQ_64X64=true) vs unlocked 64x64_4sg_bk32 10K.
            for (name, fmt_id) in [("DQ3", 1u32), ("DQ5", 3u32)] {
                metal::cmma8_prefill::TEST_BYPASS_RQ_64X64.store(true, Ordering::Relaxed);
                let (m32, _) = time_min_med_ms(&dev, 3, || match fmt_id {
                    1 => {
                        quant::gemm_u3_sliced(&dev, &gb2, &gb1, &gsc, &gxb, &gob, batch, rows, cols)
                    }
                    _ => quant::gemm_uprog45(&dev, &gb4, &gb1, &gsc, &gxb, &gob, batch, rows, cols),
                });
                metal::cmma8_prefill::TEST_BYPASS_RQ_64X64.store(false, Ordering::Relaxed);
                let (m64, _) = time_min_med_ms(&dev, 3, || match fmt_id {
                    1 => {
                        quant::gemm_u3_sliced(&dev, &gb2, &gb1, &gsc, &gxb, &gob, batch, rows, cols)
                    }
                    _ => quant::gemm_uprog45(&dev, &gb4, &gb1, &gsc, &gxb, &gob, batch, rows, cols),
                });
                println!(
                    "Prefill {name} {label:<21} M={batch:<3} | old_64x32: {m32:.3} ms ({:.2} TF) | new_64x64_10K: {m64:.3} ms ({:.2} TF, {:.2}x)",
                    flops / (m32 * 1e9),
                    flops / (m64 * 1e9),
                    m32 / m64,
                );
            }

            // DQ4: unlocked 64x64_4sg_bk32 10K (default)
            let (m64_4, _) = time_min_med_ms(&dev, 3, || {
                quant::gemm_uprog24_full(&dev, &ghi, &glo, &gsc, &gxb, &gob, batch, rows, cols);
            });
            println!(
                "Prefill DQ4 {label:<21} M={batch:<3} | new_64x64_10K: {m64_4:.3} ms ({:.2} TF)",
                flops / (m64_4 * 1e9),
            );
        }
    }
}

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
        let p4 = crate::core::quantize_uprog24(&w, rows, cols).unwrap();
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
    let p3 = crate::core::quantize_u3_sliced(&w, rows, cols).unwrap();
    let p5 = crate::core::quantize_uprog45(&w, rows, cols).unwrap();
    let p6 = crate::core::quantize_uprog46(&w, rows, cols).unwrap();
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

#[test]
fn gpu_metal_uprog24_rowpair_u4_f4_and_64x64_bk64_parity() {
    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || !dev.supports_cmma8_f16_f32 {
        return;
    }

    let rows = 192usize;
    let cols = 256usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.017).sin() * 0.35)
        .collect();
    let packed = crate::core::quantize_uprog24(&w, rows, cols).unwrap();
    let ghi = dev.create_u32(&packed.plane_hi);
    let glo = dev.create_u32(&packed.plane_lo);
    let gsc = dev.create_u32(&packed.scales);

    // 1. Decode B=1 uint4/float4 dual-row GEMV parity vs CPU dequant reference.
    let x1: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.029).cos() * 0.6)
        .collect();
    let gx1 = dev.create_f32(&x1);
    let gx1_rot = dev.empty_f32(cols);
    quant::fwht_rows_block32(&dev, &gx1, &gx1_rot, cols);
    let got_buf = dev.empty_f32(rows);
    assert!(metal::try_gemv_uprog24_metal_u4_f4(
        &dev, &ghi, &glo, &gsc, &gx1_rot, &got_buf, rows, cols,
    ));
    let got = dev.read_f32(&got_buf).unwrap();

    // Reference via standard gemm_uprog24_full batch=16 row 0.
    let mut x16 = vec![0.0f32; 16 * cols];
    x16[..cols].copy_from_slice(&x1);
    let gx16 = dev.create_f32(&x16);
    let gx16_rot = dev.empty_f32(16 * cols);
    quant::fwht_rows_block32(&dev, &gx16, &gx16_rot, 16 * cols);
    let ref16_buf = dev.empty_f32(16 * rows);
    quant::gemm_uprog24_full(
        &dev, &ghi, &glo, &gsc, &gx16_rot, &ref16_buf, 16, rows, cols,
    );
    let ref16 = dev.read_f32(&ref16_buf).unwrap();
    let gemv_diff = got
        .iter()
        .zip(ref16[..rows].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        gemv_diff < 5e-3,
        "metal uprog24 u4_f4 GEMV diff={gemv_diff}"
    );

    // 2. Prefill 64x64x64 BK=64 parity vs 64x32 / standard dispatch at batch=96.
    let batch = 96usize;
    let xb: Vec<f32> = (0..batch * cols)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    let gxb = dev.create_f32(&xb);
    let gxb_rot = dev.empty_f32(batch * cols);
    quant::fwht_rows_block32(&dev, &gxb, &gxb_rot, batch * cols);
    let out_64 = dev.empty_f32(batch * rows);
    let out_ref = dev.empty_f32(batch * rows);
    metal::launch_uprog24_cmma8_64x64_bk64(
        &dev, &ghi, &glo, &gsc, &gxb_rot, &out_64, batch, rows, cols,
    );
    // Compare token 0..16 against 64x16 reference.
    quant::gemm_uprog24_full(&dev, &ghi, &glo, &gsc, &gxb_rot, &out_ref, 16, rows, cols);
    let got_64 = dev.read_f32(&out_64).unwrap();
    let got_ref = dev.read_f32(&out_ref).unwrap();
    let gemm_diff = got_64[..16 * rows]
        .iter()
        .zip(got_ref[..16 * rows].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        gemm_diff < 5e-3,
        "metal uprog24 cmma8 64x64 BK=64 diff={gemm_diff}"
    );
}

#[test]
fn gpu_metal_fused_rms_norm_vec4_and_q8_1_parity() {
    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    let eps = 1e-5f32;
    for &(rows, cols) in &[(1usize, 256usize), (1, 5376), (4, 4096), (2, 10240)] {
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.013).sin() * 1.2)
            .collect();
        let delta: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.019).cos() * 0.4)
            .collect();
        let w: Vec<f32> = (0..cols)
            .map(|i| 0.8 + 0.3 * ((i as f32) * 0.023).sin())
            .collect();

        // 1. RMSNorm vec4 parity vs CPU f64 reference
        let gx = dev.create_f32(&x);
        let gw = dev.create_f32(&w);
        let gout = dev.empty_f32(rows * cols);
        assert!(metal::metal_rms_norm_vec4(
            &dev, &gx, &gw, &gout, rows, cols, eps
        ));
        let got = dev.read_f32(&gout).unwrap();
        let mut max_diff = 0.0f32;
        for r in 0..rows {
            let slice = &x[r * cols..(r + 1) * cols];
            let ss: f64 = slice.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = 1.0 / (ss / (cols as f64) + eps as f64).sqrt();
            for c in 0..cols {
                let exp = ((slice[c] as f64) * inv * (w[c] as f64)) as f32;
                max_diff = max_diff.max((got[r * cols + c] - exp).abs());
            }
        }
        assert!(
            max_diff < 1e-4,
            "metal_rms_norm_vec4 rows={rows} cols={cols} diff={max_diff}"
        );

        // 2. Fused Add + RMSNorm vec4 parity vs CPU reference
        let gres = dev.create_f32(&x);
        let gdel = dev.create_f32(&delta);
        let gnorm = dev.empty_f32(rows * cols);
        assert!(metal::metal_fused_add_rms_norm_vec4(
            &dev, &gres, &gdel, &gw, &gnorm, rows, cols, eps
        ));
        let got_res = dev.read_f32(&gres).unwrap();
        let got_norm = dev.read_f32(&gnorm).unwrap();
        let mut res_diff = 0.0f32;
        let mut norm_diff = 0.0f32;
        for r in 0..rows {
            let mut updated = vec![0.0f32; cols];
            let mut ss = 0.0f64;
            for c in 0..cols {
                let u = x[r * cols + c] + delta[r * cols + c];
                updated[c] = u;
                res_diff = res_diff.max((got_res[r * cols + c] - u).abs());
                ss += (u as f64) * (u as f64);
            }
            let inv = 1.0 / (ss / (cols as f64) + eps as f64).sqrt();
            for c in 0..cols {
                let exp = ((updated[c] as f64) * inv * (w[c] as f64)) as f32;
                norm_diff = norm_diff.max((got_norm[r * cols + c] - exp).abs());
            }
        }
        assert!(
            res_diff < 1e-5 && norm_diff < 1e-4,
            "metal_fused_add_rms_norm_vec4 rows={rows} cols={cols} res_diff={res_diff} norm_diff={norm_diff}"
        );

        // 3. Fused RMSNorm + Q8_1 parity vs separate rms_norm + quantize_f32_to_q8_1
        let gqs = dev.empty_u32(rows * (cols / 4));
        let gsc = dev.empty_f32(rows * (cols / 32));
        assert!(metal::metal_rms_norm_q8_1_vec4(
            &dev, &gx, &gw, &gqs, &gsc, rows, cols, eps
        ));
        let got_qs = dev.read_u32(&gqs).unwrap();
        let got_sc = dev.read_f32(&gsc).unwrap();

        let ref_norm = dev.empty_f32(rows * cols);
        let ref_qs = dev.empty_u32(rows * (cols / 4));
        let ref_sc = dev.empty_f32(rows * (cols / 32));
        norm::rms_norm(&dev, &gx, &gw, &ref_norm, rows, cols, eps);
        crate::kernels::gemv::quantize_f32_to_q8_1(&dev, &ref_norm, &ref_qs, &ref_sc, rows, cols);
        let exp_qs = dev.read_u32(&ref_qs).unwrap();
        let exp_sc = dev.read_f32(&ref_sc).unwrap();

        let sc_diff = got_sc
            .iter()
            .zip(exp_sc.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(sc_diff < 1e-5, "metal_rms_norm_q8_1 scale diff={sc_diff}");
        let mut q_max_err = 0i32;
        for (&a, &b) in got_qs.iter().zip(exp_qs.iter()) {
            for s in [0u32, 8, 16, 24] {
                let qa = ((a >> s) as i8) as i32;
                let qb = ((b >> s) as i8) as i32;
                q_max_err = q_max_err.max((qa - qb).abs());
            }
        }
        assert!(
            q_max_err <= 1,
            "metal_rms_norm_q8_1 rows={rows} cols={cols} q_max_err={q_max_err}"
        );
    }
}

#[test]
fn gpu_metal_q4k_and_q6k_rowpair_gemv_parity() {
    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    let rows = 64usize;
    let cols = 512usize;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.031).sin() * 0.5)
        .collect();
    let gx = dev.create_f32(&x);

    // 1. Q4_K SoA compact (148 B) & legacy (160 B) dual-row parity vs standard gemv_q4k_soa.
    let n_sb = cols / 256;
    let mut raw_q4k = vec![0u8; rows * n_sb * 144];
    for r in 0..rows {
        for sb in 0..n_sb {
            let off = (r * n_sb + sb) * 144;
            let d = half::f16::from_f32(0.05 + 0.01 * ((r + sb) % 5) as f32).to_bits();
            let dmin = half::f16::from_f32(0.02 + 0.005 * (r % 3) as f32).to_bits();
            raw_q4k[off..off + 2].copy_from_slice(&d.to_le_bytes());
            raw_q4k[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
            for s in 0..12 {
                raw_q4k[off + 4 + s] = ((r * 7 + sb * 3 + s * 5) & 0x3F) as u8;
            }
            for q in 0..128 {
                raw_q4k[off + 16 + q] = ((r * 13 + sb * 17 + q * 3) & 0xFF) as u8;
            }
        }
    }
    let p_leg = crate::core::repack_q4_k_legacy(&raw_q4k, rows, cols).unwrap();
    let p_cmp = crate::core::repack_q4_k_compact(&raw_q4k, rows, cols).unwrap();
    for (compact, repacked) in [(false, &p_leg), (true, &p_cmp)] {
        let gqs = dev.create_u32(&repacked.qs);
        let gsm = dev.create_u32(&repacked.scales_mins);
        let gout = dev.empty_f32(rows);
        let gref = dev.empty_f32(rows);
        assert!(metal::try_gemv_q4k_metal_rowpair(
            &dev, &gqs, &gsm, &gx, &gout, rows, cols, compact
        ));
        crate::kernels::gemv::gemv_q4k_soa(&dev, &gqs, &gsm, &gx, &gref, None, rows, cols, 1, 1);
        let got = dev.read_f32(&gout).unwrap();
        let exp = dev.read_f32(&gref).unwrap();
        let diff = got
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 2e-3,
            "metal q4k rowpair compact={compact} diff={diff}"
        );
    }

    // 2. Q6_K SoA dual-row parity vs CPU dequant reference.
    let mut raw_q6k = vec![0u8; rows * n_sb * 210];
    for r in 0..rows {
        for sb in 0..n_sb {
            let off = (r * n_sb + sb) * 210;
            for i in 0..128 {
                raw_q6k[off + i] = ((r * 11 + sb * 7 + i * 5) & 0xFF) as u8;
            }
            for i in 0..64 {
                raw_q6k[off + 128 + i] = ((r * 3 + sb * 13 + i * 9) & 0xFF) as u8;
            }
            for i in 0..16 {
                raw_q6k[off + 192 + i] = ((((r + sb + i) % 15) as i8) - 7) as u8;
            }
            let d = half::f16::from_f32(0.04 + 0.005 * ((r + sb) % 4) as f32).to_bits();
            raw_q6k[off + 208..off + 210].copy_from_slice(&d.to_le_bytes());
        }
    }
    let p6 = crate::core::repack_q6_k(&raw_q6k, rows, cols).unwrap();
    let compact6 = crate::kernels::q4k_scales::q6k_soa_is_compact(p6.scales.len(), rows, cols);
    let gql = dev.create_u32(&p6.ql);
    let gqh = dev.create_u32(&p6.qh);
    let gsc = dev.create_u32(&p6.scales);
    let gout = dev.empty_f32(rows);
    assert!(metal::try_gemv_q6k_metal_rowpair(
        &dev, &gql, &gqh, &gsc, &gx, &gout, rows, cols, compact6
    ));
    let got = dev.read_f32(&gout).unwrap();
    let mut exp = vec![0.0f32; rows];
    let row_bytes = n_sb * 210;
    let mut deq = vec![0.0f32; cols];
    for r in 0..rows {
        crate::core::dequantize_q6_k_row(&raw_q6k[r * row_bytes..(r + 1) * row_bytes], &mut deq)
            .unwrap();
        let sum: f64 = deq
            .iter()
            .zip(x.iter())
            .map(|(&w, &xv)| (w as f64) * (xv as f64))
            .sum();
        exp[r] = sum as f32;
    }
    let diff = got
        .iter()
        .zip(exp.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff < 5e-3,
        "metal q6k rowpair compact={compact6} diff={diff}"
    );
}

#[test]
#[ignore = "live Apple Silicon Metal kernel A/B microbenchmark; run with --ignored --nocapture --test-threads=1"]
fn bench_metal_peak_kernels_ab() {
    use std::time::Instant;

    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    fn time_ms(dev: &Device, iters: usize, mut f: impl FnMut()) -> f64 {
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
        samples[samples.len() / 2]
    }

    println!(
        "\n=== Apple Silicon Metal Peak Kernel A/B ({}, {:.1} GB/s peak) ===",
        dev.profile.name, dev.profile.estimated_bandwidth_gbs
    );

    // 1. U_PROG24 B=1 GEMV (legacy u32 vs new uint4/float4 dual-row) + Prefill cmma8 (64x32 4sg BK=64 vs 64x64 8sg BK=64)
    for &(rows, cols) in &[(4096usize, 4096usize), (12288, 6144)] {
        let blocks = rows * (cols / 32);
        let ghi = dev.create_u32(&vec![0x5A5Au32; blocks * 2]);
        let glo = dev.create_u32(&vec![0x3C3Cu32; blocks * 2]);
        let gsc = dev.create_u32(&vec![0x3C00_3C00u32; blocks]);
        let gx1 = dev.create_f32(&vec![0.05f32; cols]);
        let gout1 = dev.empty_f32(rows);
        let bytes_uprog = (blocks * 20) as f64;

        let ms_new = time_ms(&dev, 10, || {
            let ok = metal::try_gemv_uprog24_metal_u4_f4(
                &dev, &ghi, &glo, &gsc, &gx1, &gout1, rows, cols,
            );
            assert!(ok);
        });
        let ms_leg = time_ms(&dev, 10, || {
            // Run with DUBU_METAL_UPROG_U4=0 to compare against Wave 1 uint2 kernel.
            quant::gemv_uprog24_full(&dev, &ghi, &glo, &gsc, &gx1, &gout1, rows, cols);
        });
        println!(
            "UPROG24 B=1 [{rows}x{cols}] | legacy: {ms_leg:.3} ms ({:.1} GB/s) | u4_f4_rowpair: {ms_new:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes_uprog / (ms_leg * 1e6),
            bytes_uprog / (ms_new * 1e6),
            ms_leg / ms_new
        );

        for &batch in &[64usize, 128usize] {
            let gxb = dev.create_f32(&vec![0.05f32; batch * cols]);
            let goutb = dev.empty_f32(batch * rows);
            let flops = 2.0 * (batch as f64) * (rows as f64) * (cols as f64);

            let ms_64x32 = time_ms(&dev, 4, || {
                // Run with DUBU_METAL_CMMA_TILE=64x32_bk64 to compare against Wave 1 4sg BK=64.
                quant::gemm_uprog24_full(&dev, &ghi, &glo, &gsc, &gxb, &goutb, batch, rows, cols);
            });
            let ms_64x64 = time_ms(&dev, 4, || {
                metal::launch_uprog24_cmma8_64x64_bk64(
                    &dev, &ghi, &glo, &gsc, &gxb, &goutb, batch, rows, cols,
                );
            });
            println!(
                "UPROG24 Prefill [{rows}x{cols}] B={batch} | 64x32_4sg_bk64: {ms_64x32:.3} ms ({:.2} TFLOPS) | 64x64_8sg_bk64: {ms_64x64:.3} ms ({:.2} TFLOPS) | speedup: {:.2}x",
                flops / (ms_64x32 * 1e9),
                flops / (ms_64x64 * 1e9),
                ms_64x32 / ms_64x64
            );
        }
    }

    // 2. Q6_K & Q4_K B=1 GEMV A/B (compact SoA)
    for &(rows, cols) in &[(4096usize, 4096usize), (14336, 4096)] {
        let n_sb = cols / 256;
        let gx = dev.create_f32(&vec![0.05f32; cols]);
        let gout = dev.empty_f32(rows);

        // Q6_K compact SoA
        let gql = dev.create_u32(&vec![0x1234_5678u32; rows * n_sb * 32]);
        let gqh = dev.create_u32(&vec![0x5555_AAAAu32; rows * n_sb * 16]);
        let gsc6 = dev.create_u32(&vec![0x3C00_0101u32; rows * n_sb * 5]);
        let bytes_q6k = (rows * n_sb * (32 + 16 + 5) * 4) as f64;
        let ms_q6_rpp2 = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_q6k_metal_rowpair(
                &dev, &gql, &gqh, &gsc6, &gx, &gout, rows, cols, true
            ));
        });
        let ms_q6_rpp1 = time_ms(&dev, 10, || {
            // Run with DUBU_METAL_Q6K_RPP=1 to compare against Wave 1 rpp=1 kernel.
            crate::kernels::gemv::gemv_q6k_soa(&dev, &gql, &gqh, &gsc6, &gx, &gout, rows, cols, 1);
        });
        println!(
            "Q6_K B=1 [{rows}x{cols}] | rpp1: {ms_q6_rpp1:.3} ms ({:.1} GB/s) | rowpair_rpp2: {ms_q6_rpp2:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes_q6k / (ms_q6_rpp1 * 1e6),
            bytes_q6k / (ms_q6_rpp2 * 1e6),
            ms_q6_rpp1 / ms_q6_rpp2
        );

        // Q4_K compact SoA
        let gqs = dev.create_u32(&vec![0x1234_5678u32; rows * n_sb * 32]);
        let gsm = dev.create_u32(&vec![0x3C00_0101u32; rows * n_sb * 5]);
        let bytes_q4k = (rows * n_sb * (32 + 5) * 4) as f64;
        let ms_q4_soa = time_ms(&dev, 10, || {
            crate::kernels::gemv::gemv_q4k_soa(
                &dev, &gqs, &gsm, &gx, &gout, None, rows, cols, 1, 1,
            );
        });
        let ms_q4_rp = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_q4k_metal_rowpair(
                &dev, &gqs, &gsm, &gx, &gout, rows, cols, true
            ));
        });
        println!(
            "Q4_K B=1 [{rows}x{cols}] | soa_default: {ms_q4_soa:.3} ms ({:.1} GB/s) | metal_rowpair: {ms_q4_rp:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes_q4k / (ms_q4_soa * 1e6),
            bytes_q4k / (ms_q4_rp * 1e6),
            ms_q4_soa / ms_q4_rp
        );
    }

    // 3. Fused RMSNorm & RMSNorm+Q8_1 micro-ops
    for &(rows, cols) in &[(1usize, 4096usize), (64, 4096), (1, 5376)] {
        let gx = dev.create_f32(&vec![0.5f32; rows * cols]);
        let gdel = dev.create_f32(&vec![0.1f32; rows * cols]);
        let gw = dev.create_f32(&vec![1.0f32; cols]);
        let gout = dev.empty_f32(rows * cols);
        let gqs = dev.empty_u32(rows * (cols / 4));
        let gsc = dev.empty_f32(rows * (cols / 32));
        let ms_rms = time_ms(&dev, 30, || {
            assert!(metal::metal_rms_norm_vec4(
                &dev, &gx, &gw, &gout, rows, cols, 1e-5
            ));
        });
        let ms_add_rms = time_ms(&dev, 30, || {
            assert!(metal::metal_fused_add_rms_norm_vec4(
                &dev, &gx, &gdel, &gw, &gout, rows, cols, 1e-5
            ));
        });
        let ms_rms_q8 = time_ms(&dev, 30, || {
            assert!(metal::metal_rms_norm_q8_1_vec4(
                &dev, &gx, &gw, &gqs, &gsc, rows, cols, 1e-5
            ));
        });
        let ms_sep_q8 = time_ms(&dev, 30, || {
            assert!(metal::metal_rms_norm_vec4(
                &dev, &gx, &gw, &gout, rows, cols, 1e-5
            ));
            crate::kernels::gemv::quantize_f32_to_q8_1(&dev, &gout, &gqs, &gsc, rows, cols);
        });
        println!(
            "Norm [{rows}x{cols}] | rms_vec4: {:.1} us | add_rms_vec4: {:.1} us | sep rms+q8_1: {:.1} us | fused rms_q8_1: {:.1} us ({:.2}x)",
            ms_rms * 1000.0,
            ms_add_rms * 1000.0,
            ms_sep_q8 * 1000.0,
            ms_rms_q8 * 1000.0,
            ms_sep_q8 / ms_rms_q8
        );
    }
}

#[test]
fn metal_kv_rot_prefill_cmma8_shmem_within_32kib_and_gqa_grouping() {
    for (label, bytes) in [
        ("hd128", metal::METAL_KV_ROT_PREFILL_CMMA8_SHMEM_BYTES),
        ("hd256", metal::METAL_KV_ROT_PREFILL_CMMA8_HD256_SHMEM_BYTES),
        ("hd512", metal::METAL_KV_ROT_PREFILL_CMMA8_HD512_SHMEM_BYTES),
    ] {
        assert!(
            bytes <= METAL_MAX_THREADGROUP_BYTES,
            "KV rotated cmma8 prefill {label} shmem ({bytes} B) exceeds 32 KiB Apple limit",
        );
    }
    assert_eq!(metal::select_metal_kv_gqa_group(128, 8), 4);
    assert_eq!(metal::select_metal_kv_gqa_group(128, 2), 2);
    assert_eq!(metal::select_metal_kv_gqa_group(128, 1), 1);
    assert_eq!(metal::select_metal_kv_gqa_group(256, 4), 4);
    assert_eq!(metal::select_metal_kv_gqa_group(256, 2), 2);
    assert_eq!(metal::select_metal_kv_gqa_group(512, 8), 4);
    assert_eq!(metal::select_metal_kv_gqa_group(512, 2), 2);
    assert_eq!(metal::select_metal_kv_gqa_group(512, 1), 1);
}

#[test]
fn gpu_metal_dq3_dq3x_dq5_dq6_gemv_parity() {
    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    // Non-multiple-of-4 rows exercises tail-row masking across row-quad and row-pair paths.
    let rows = 130usize;
    let cols = 256usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let base = ((i as f32) * 0.019).sin() * 0.35;
            if i % 53 == 7 { base * 8.0 } else { base }
        })
        .collect();
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.031).cos() * 0.55)
        .collect();
    let gx = dev.create_f32(&x);
    let gx_rot = dev.empty_f32(cols);
    quant::fwht_rows_block32(&dev, &gx, &gx_rot, cols);

    let p3 = crate::core::quantize_u3_sliced(&w, rows, cols).unwrap();
    let gb2 = dev.create_u32(&p3.plane_b2);
    let gb1 = dev.create_u32(&p3.plane_b1);
    let gsc3 = dev.create_u32(&p3.scales);
    let p3x = crate::core::quantize_uspq3_ldlq(&w, rows, cols).unwrap();
    let gb2x = dev.create_u32(&p3x.dense.plane_b2);
    let gb1x = dev.create_u32(&p3x.dense.plane_b1);
    let gsc3x = dev.create_u32(&p3x.dense.scales);
    let goutl = dev.create_u32(&p3x.outliers);
    let p5 = crate::core::quantize_uprog45(&w, rows, cols).unwrap();
    let g5b4 = dev.create_u32(&p5.plane_b4);
    let g5b1 = dev.create_u32(&p5.plane_b1);
    let g5sc = dev.create_u32(&p5.scales);
    let p6 = crate::core::quantize_uprog46(&w, rows, cols).unwrap();
    let g6b4 = dev.create_u32(&p6.plane_b4);
    let g6b2 = dev.create_u32(&p6.plane_b2);
    let g6sc = dev.create_u32(&p6.scales);

    let mut deq_row = vec![0.0f32; cols];
    for &rpp in &[2u32, 4u32] {
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(rpp, std::sync::atomic::Ordering::Relaxed);

        // 1. DQ3 (U3_SLICED) full 3-bit & 2-bit prefix parity vs CPU dequant reference.
        for &prefix_2bit in &[false, true] {
            let gout = dev.empty_f32(rows);
            assert!(metal::try_gemv_u3_sliced_metal(
                &dev,
                &gb2,
                &gb1,
                &gsc3,
                &gx_rot,
                &gout,
                rows,
                cols,
                prefix_2bit,
            ));
            let got = dev.read_f32(&gout).unwrap();
            let mut max_diff = 0.0f32;
            for (r, &g) in got.iter().enumerate().take(rows) {
                crate::core::dequantize_u3_sliced_row(&p3, r, &mut deq_row, prefix_2bit).unwrap();
                let exp: f64 = deq_row
                    .iter()
                    .zip(x.iter())
                    .map(|(&wv, &xv)| (wv as f64) * (xv as f64))
                    .sum();
                max_diff = max_diff.max((g - exp as f32).abs());
            }
            assert!(
                max_diff < 5e-3,
                "metal DQ3 (rpp={rpp}, prefix_2bit={prefix_2bit}) max_diff={max_diff}"
            );
        }

        // 2. DQ3X (U_SPQ3_LDLQ) fused outlier kernel parity vs CPU dequant reference.
        let gout3x = dev.empty_f32(rows);
        assert!(metal::try_gemv_uspq3_ldlq_metal(
            &dev, &gb2x, &gb1x, &gsc3x, &goutl, &gx_rot, &gout3x, rows, cols,
        ));
        let got3x = dev.read_f32(&gout3x).unwrap();
        let mut max_diff3x = 0.0f32;
        for (r, &g) in got3x.iter().enumerate().take(rows) {
            crate::core::dequantize_uspq3_ldlq_row(&p3x, r, &mut deq_row).unwrap();
            let exp: f64 = deq_row
                .iter()
                .zip(x.iter())
                .map(|(&wv, &xv)| (wv as f64) * (xv as f64))
                .sum();
            max_diff3x = max_diff3x.max((g - exp as f32).abs());
        }
        assert!(
            max_diff3x < 5e-3,
            "metal DQ3X fused (rpp={rpp}) max_diff={max_diff3x}"
        );

        // 3. DQ5 (U_PROG45) full 5-bit & 4-bit prefix parity vs CPU dequant reference.
        for &prefix_4bit in &[false, true] {
            let gout = dev.empty_f32(rows);
            assert!(metal::try_gemv_uprog45_metal(
                &dev,
                &g5b4,
                &g5b1,
                &g5sc,
                &gx_rot,
                &gout,
                rows,
                cols,
                prefix_4bit,
            ));
            let got = dev.read_f32(&gout).unwrap();
            let mut max_diff = 0.0f32;
            for (r, &g) in got.iter().enumerate().take(rows) {
                crate::core::dequantize_uprog45_row(&p5, r, &mut deq_row, prefix_4bit).unwrap();
                let exp: f64 = deq_row
                    .iter()
                    .zip(x.iter())
                    .map(|(&wv, &xv)| (wv as f64) * (xv as f64))
                    .sum();
                max_diff = max_diff.max((g - exp as f32).abs());
            }
            assert!(
                max_diff < 5e-3,
                "metal DQ5 (rpp={rpp}, prefix_4bit={prefix_4bit}) max_diff={max_diff}"
            );
        }

        // 4. DQ6 (U_PROG46) 4/5/6-bit prefix parity vs CPU dequant reference.
        for &pb in &[4u8, 5, 6] {
            let gout = dev.empty_f32(rows);
            assert!(metal::try_gemv_uprog46_metal(
                &dev, &g6b4, &g6b2, &g6sc, &gx_rot, &gout, rows, cols, pb,
            ));
            let got = dev.read_f32(&gout).unwrap();
            let mut max_diff = 0.0f32;
            for (r, &g) in got.iter().enumerate().take(rows) {
                crate::core::dequantize_uprog46_row(&p6, r, &mut deq_row, pb).unwrap();
                let exp: f64 = deq_row
                    .iter()
                    .zip(x.iter())
                    .map(|(&wv, &xv)| (wv as f64) * (xv as f64))
                    .sum();
                max_diff = max_diff.max((g - exp as f32).abs());
            }
            assert!(
                max_diff < 5e-3,
                "metal DQ6 (rpp={rpp}, pb={pb}) max_diff={max_diff}"
            );
        }
    }
    metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn gpu_metal_kv_rot_decode_and_prefill_parity() {
    use crate::kernels::rope;
    use crate::kv::KvDType;

    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    let block_size = 16usize;
    let seq_len = 80usize;
    let n_blocks = seq_len.div_ceil(block_size);
    let block_table: Vec<u32> = (0..n_blocks as u32).rev().collect();
    let g_bt = dev.create_u32(&block_table);

    for &(head_dim, n_heads, n_kv_heads) in &[(128usize, 8usize, 2usize), (256, 8, 4), (512, 8, 1)]
    {
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let k_raw: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.023).sin() * 0.6)
            .collect();
        let v_raw: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.017).cos() * 0.5)
            .collect();
        let q_raw: Vec<f32> = (0..seq_len * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.4)
            .collect();
        let g_k_all = dev.create_f32(&k_raw);
        let g_v_all = dev.create_f32(&v_raw);
        let sinks_host: Vec<f32> = (0..n_heads).map(|h| -1.5 + 0.4 * (h as f32)).collect();
        let g_sinks = dev.create_f32(&sinks_host);

        for (dtype, v_bits) in [(KvDType::Q4, 4u32), (KvDType::K4V3, 3), (KvDType::K4V2, 2)] {
            let k_stride = dtype.min_words_per_head(head_dim);
            let v_stride = dtype.v_min_words_per_head(head_dim);
            let g_k_cache = dev.empty_u32(n_blocks * block_size * n_kv_heads * k_stride);
            let g_v_cache = dev.empty_u32(n_blocks * block_size * n_kv_heads * v_stride);

            // Populate rotated paged KV cache with the production writer kernel.
            let g_q_rot_all = dev.create_f32(&q_raw);
            rope::fused_rope_fwht_kv_asym_write_ex(
                &dev,
                &g_q_rot_all,
                &g_k_all,
                &g_v_all,
                None,
                None,
                &g_bt,
                &g_k_cache,
                &g_v_cache,
                0,
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                k_stride,
                v_stride,
                1e-6,
                rope::RopeConfig::standard(head_dim, 10000.0, true),
                v_bits,
            );

            // Extract last token's rotated query for decode B=1 parity checks.
            let q1_host =
                &dev.read_f32(&g_q_rot_all).unwrap()[(seq_len - 1) * n_heads * head_dim..];
            let g_q1 = dev.create_f32(q1_host);

            for &window_size in &[0usize, 48usize] {
                let sink_opt = if v_bits == 4 { Some(&g_sinks) } else { None };
                let n_splits = 4usize;
                let g_po = dev.empty_f32(n_heads * n_splits * head_dim);
                let g_pm = dev.empty_f32(n_heads * n_splits * 2);
                let g_out_split = dev.empty_f32(n_heads * head_dim);
                let g_out_direct = dev.empty_f32(n_heads * head_dim);
                let g_out_ref = dev.empty_f32(n_heads * head_dim);

                let split_used_metal = metal::try_flash_attention_kv_rot_metal_decode(
                    &dev,
                    &g_q1,
                    &g_bt,
                    &g_k_cache,
                    &g_v_cache,
                    Some(&g_po),
                    Some(&g_pm),
                    &g_out_split,
                    1,
                    seq_len - 1,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    block_size,
                    k_stride,
                    v_stride,
                    scale,
                    n_splits,
                    window_size,
                    sink_opt,
                    v_bits,
                );
                if head_dim == 128 && v_bits == 4 {
                    assert!(!split_used_metal);
                    quant::flash_attention_kv_q4h_ex(
                        &dev,
                        &g_q1,
                        &g_bt,
                        &g_k_cache,
                        &g_v_cache,
                        &g_out_split,
                        Some(&g_po),
                        Some(&g_pm),
                        1,
                        seq_len - 1,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        k_stride,
                        scale,
                        window_size,
                        sink_opt,
                    );
                } else {
                    assert!(split_used_metal);
                }
                assert!(metal::try_flash_attention_kv_rot_metal_decode(
                    &dev,
                    &g_q1,
                    &g_bt,
                    &g_k_cache,
                    &g_v_cache,
                    None,
                    None,
                    &g_out_direct,
                    1,
                    seq_len - 1,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    block_size,
                    k_stride,
                    v_stride,
                    scale,
                    1,
                    window_size,
                    sink_opt,
                    v_bits,
                ));

                // Reference via legacy scalar/reference kernel (call direct scalar kernel for v_bits=4/3/2).
                let got_split = dev.read_f32(&g_out_split).unwrap();
                let got_direct = dev.read_f32(&g_out_direct).unwrap();
                let direct_vs_split = got_split
                    .iter()
                    .zip(got_direct.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    direct_vs_split < 1e-4,
                    "metal kv_rot direct vs split mismatch (hd={head_dim}, v_bits={v_bits}, win={window_size}): {direct_vs_split}"
                );

                // Compare against legacy reference path through the production dispatch entrypoint.
                use std::sync::atomic::Ordering;
                metal::kv_attn::TEST_BYPASS_KV_ATTN.store(true, Ordering::Relaxed);
                match v_bits {
                    4 => quant::flash_attention_kv_q4h_ex(
                        &dev,
                        &g_q1,
                        &g_bt,
                        &g_k_cache,
                        &g_v_cache,
                        &g_out_ref,
                        None,
                        None,
                        1,
                        seq_len - 1,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        k_stride,
                        scale,
                        window_size,
                        sink_opt,
                    ),
                    3 => quant::flash_attention_kv_k4v3h_ex(
                        &dev,
                        &g_q1,
                        &g_bt,
                        &g_k_cache,
                        &g_v_cache,
                        &g_out_ref,
                        Some(&g_po),
                        Some(&g_pm),
                        1,
                        seq_len - 1,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        k_stride,
                        v_stride,
                        scale,
                        window_size,
                    ),
                    _ => quant::flash_attention_kv_k4v2h_ex(
                        &dev,
                        &g_q1,
                        &g_bt,
                        &g_k_cache,
                        &g_v_cache,
                        &g_out_ref,
                        Some(&g_po),
                        Some(&g_pm),
                        1,
                        seq_len - 1,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        k_stride,
                        v_stride,
                        scale,
                        window_size,
                    ),
                }
                metal::kv_attn::TEST_BYPASS_KV_ATTN.store(false, Ordering::Relaxed);
                let got_ref = dev.read_f32(&g_out_ref).unwrap();
                let diff_ref = got_split
                    .iter()
                    .zip(got_ref.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff_ref < 5e-4,
                    "metal kv_rot decode vs scalar ref mismatch (hd={head_dim}, v_bits={v_bits}, win={window_size}): {diff_ref}"
                );
            }

            // Prefill cmma8 (8x8x8) parity vs direct register-only decode across batch=48 for hd=128/256/512.
            if dev.supports_cmma8_f16_f32 {
                let batch = 48usize;
                let g_q_pre = dev
                    .create_f32(&dev.read_f32(&g_q_rot_all).unwrap()[..batch * n_heads * head_dim]);
                for &window_size in &[0usize, 24usize] {
                    let sink_opt = if v_bits == 4 { Some(&g_sinks) } else { None };
                    let g_out_cmma = dev.empty_f32(batch * n_heads * head_dim);
                    let g_out_ref = dev.empty_f32(batch * n_heads * head_dim);
                    assert!(metal::try_flash_attention_kv_rot_metal_prefill(
                        &dev,
                        &g_q_pre,
                        &g_bt,
                        &g_k_cache,
                        &g_v_cache,
                        &g_out_cmma,
                        batch,
                        0,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        k_stride,
                        v_stride,
                        scale,
                        window_size,
                        sink_opt,
                        v_bits,
                    ));
                    assert!(metal::try_flash_attention_kv_rot_metal_decode(
                        &dev,
                        &g_q_pre,
                        &g_bt,
                        &g_k_cache,
                        &g_v_cache,
                        None,
                        None,
                        &g_out_ref,
                        batch,
                        0,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        k_stride,
                        v_stride,
                        scale,
                        1,
                        window_size,
                        sink_opt,
                        v_bits,
                    ));
                    let got_c = dev.read_f32(&g_out_cmma).unwrap();
                    let got_r = dev.read_f32(&g_out_ref).unwrap();
                    let diff_pre = got_c
                        .iter()
                        .zip(got_r.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        diff_pre < 5e-3,
                        "metal kv_rot cmma8 prefill mismatch (hd={head_dim}, v_bits={v_bits}, win={window_size}): {diff_pre}"
                    );
                }
            }
        }
    }
}

#[test]
fn gpu_metal_fused_gate_up_act_and_rq_cmma8_64x64_parity() {
    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    fn ref_act(g: f32, u: f32, act: metal::MetalMlpAct) -> f32 {
        match act {
            metal::MetalMlpAct::SwiGlu => (g / (1.0f32 + (-g).exp())) * u,
            metal::MetalMlpAct::GeGlu => {
                let inner = 0.797_884_6_f32 * g * (1.0f32 + 0.044715f32 * g * g);
                0.5f32 * g * (1.0f32 + inner.tanh()) * u
            }
        }
    }

    // 1. Fused single-launch gate + up + SwiGLU / GeGLU parity across DQ3X, DQ4, DQ5, DQ6.
    let rows = 130usize;
    let cols = 256usize;
    let wg: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let b = ((i as f32) * 0.017).sin() * 0.35;
            if i % 47 == 5 { b * 7.0 } else { b }
        })
        .collect();
    let wu: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let b = ((i as f32) * 0.023).cos() * 0.35;
            if i % 59 == 11 { b * 6.5 } else { b }
        })
        .collect();
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.031).sin() * 0.5)
        .collect();
    let gx = dev.create_f32(&x);
    let gx_rot = dev.empty_f32(cols);
    quant::fwht_rows_block32(&dev, &gx, &gx_rot, cols);

    let g4 = crate::core::quantize_uprog24(&wg, rows, cols).unwrap();
    let u4 = crate::core::quantize_uprog24(&wu, rows, cols).unwrap();
    let g4_hi = dev.create_u32(&g4.plane_hi);
    let g4_lo = dev.create_u32(&g4.plane_lo);
    let g4_sc = dev.create_u32(&g4.scales);
    let u4_hi = dev.create_u32(&u4.plane_hi);
    let u4_lo = dev.create_u32(&u4.plane_lo);
    let u4_sc = dev.create_u32(&u4.scales);

    let g3x = crate::core::quantize_uspq3_ldlq(&wg, rows, cols).unwrap();
    let u3x = crate::core::quantize_uspq3_ldlq(&wu, rows, cols).unwrap();
    let g3x_b2 = dev.create_u32(&g3x.dense.plane_b2);
    let g3x_b1 = dev.create_u32(&g3x.dense.plane_b1);
    let g3x_sc = dev.create_u32(&g3x.dense.scales);
    let g3x_ol = dev.create_u32(&g3x.outliers);
    let u3x_b2 = dev.create_u32(&u3x.dense.plane_b2);
    let u3x_b1 = dev.create_u32(&u3x.dense.plane_b1);
    let u3x_sc = dev.create_u32(&u3x.dense.scales);
    let u3x_ol = dev.create_u32(&u3x.outliers);

    let g5 = crate::core::quantize_uprog45(&wg, rows, cols).unwrap();
    let u5 = crate::core::quantize_uprog45(&wu, rows, cols).unwrap();
    let g5_b4 = dev.create_u32(&g5.plane_b4);
    let g5_b1 = dev.create_u32(&g5.plane_b1);
    let g5_sc = dev.create_u32(&g5.scales);
    let u5_b4 = dev.create_u32(&u5.plane_b4);
    let u5_b1 = dev.create_u32(&u5.plane_b1);
    let u5_sc = dev.create_u32(&u5.scales);

    let g6 = crate::core::quantize_uprog46(&wg, rows, cols).unwrap();
    let u6 = crate::core::quantize_uprog46(&wu, rows, cols).unwrap();
    let g6_b4 = dev.create_u32(&g6.plane_b4);
    let g6_b2 = dev.create_u32(&g6.plane_b2);
    let g6_sc = dev.create_u32(&g6.scales);
    let u6_b4 = dev.create_u32(&u6.plane_b4);
    let u6_b2 = dev.create_u32(&u6.plane_b2);
    let u6_sc = dev.create_u32(&u6.scales);

    let gout_g = dev.empty_f32(rows);
    let gout_u = dev.empty_f32(rows);
    let gout_f = dev.empty_f32(rows);

    for &act in &[metal::MetalMlpAct::SwiGlu, metal::MetalMlpAct::GeGlu] {
        // DQ4 fused vs unfused
        quant::gemv_uprog24_full(&dev, &g4_hi, &g4_lo, &g4_sc, &gx_rot, &gout_g, rows, cols);
        quant::gemv_uprog24_full(&dev, &u4_hi, &u4_lo, &u4_sc, &gx_rot, &gout_u, rows, cols);
        assert!(metal::try_gemv_uprog24_gate_up_act_metal(
            &dev, &g4_hi, &g4_lo, &g4_sc, &u4_hi, &u4_lo, &u4_sc, &gx_rot, &gout_f, rows, cols,
            act,
        ));
        let rg = dev.read_f32(&gout_g).unwrap();
        let ru = dev.read_f32(&gout_u).unwrap();
        let got = dev.read_f32(&gout_f).unwrap();
        let diff = (0..rows)
            .map(|r| (got[r] - ref_act(rg[r], ru[r], act)).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 5e-4, "metal DQ4 fused gate+up {act:?} diff={diff}");

        // DQ3X fused vs unfused
        quant::gemv_uspq3_ldlq(
            &dev, &g3x_b2, &g3x_b1, &g3x_sc, &g3x_ol, &gx_rot, &gout_g, rows, cols,
        );
        quant::gemv_uspq3_ldlq(
            &dev, &u3x_b2, &u3x_b1, &u3x_sc, &u3x_ol, &gx_rot, &gout_u, rows, cols,
        );
        assert!(metal::try_gemv_uspq3_gate_up_act_metal(
            &dev, &g3x_b2, &g3x_b1, &g3x_sc, &g3x_ol, &u3x_b2, &u3x_b1, &u3x_sc, &u3x_ol, &gx_rot,
            &gout_f, rows, cols, act,
        ));
        let rg = dev.read_f32(&gout_g).unwrap();
        let ru = dev.read_f32(&gout_u).unwrap();
        let got = dev.read_f32(&gout_f).unwrap();
        let diff = (0..rows)
            .map(|r| (got[r] - ref_act(rg[r], ru[r], act)).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 5e-4, "metal DQ3X fused gate+up {act:?} diff={diff}");

        // DQ5 fused vs unfused
        quant::gemv_uprog45(
            &dev, &g5_b4, &g5_b1, &g5_sc, &gx_rot, &gout_g, rows, cols, false,
        );
        quant::gemv_uprog45(
            &dev, &u5_b4, &u5_b1, &u5_sc, &gx_rot, &gout_u, rows, cols, false,
        );
        assert!(metal::try_gemv_uprog45_gate_up_act_metal(
            &dev, &g5_b4, &g5_b1, &g5_sc, &u5_b4, &u5_b1, &u5_sc, &gx_rot, &gout_f, rows, cols,
            act,
        ));
        let rg = dev.read_f32(&gout_g).unwrap();
        let ru = dev.read_f32(&gout_u).unwrap();
        let got = dev.read_f32(&gout_f).unwrap();
        let diff = (0..rows)
            .map(|r| (got[r] - ref_act(rg[r], ru[r], act)).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 5e-4, "metal DQ5 fused gate+up {act:?} diff={diff}");

        // DQ6 fused vs unfused
        quant::gemv_uprog46(
            &dev, &g6_b4, &g6_b2, &g6_sc, &gx_rot, &gout_g, rows, cols, 6,
        );
        quant::gemv_uprog46(
            &dev, &u6_b4, &u6_b2, &u6_sc, &gx_rot, &gout_u, rows, cols, 6,
        );
        assert!(metal::try_gemv_uprog46_gate_up_act_metal(
            &dev, &g6_b4, &g6_b2, &g6_sc, &u6_b4, &u6_b2, &u6_sc, &gx_rot, &gout_f, rows, cols,
            act,
        ));
        let rg = dev.read_f32(&gout_g).unwrap();
        let ru = dev.read_f32(&gout_u).unwrap();
        let got = dev.read_f32(&gout_f).unwrap();
        let diff = (0..rows)
            .map(|r| (got[r] - ref_act(rg[r], ru[r], act)).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 5e-4, "metal DQ6 fused gate+up {act:?} diff={diff}");
    }

    // 2. Row-Quad cmma8 64x64x64 BK=64 parity vs standard 64x16/64x32 dispatch for DQ3, DQ5, DQ6.
    if dev.supports_cmma8_f16_f32 {
        let batch = 96usize;
        let xb: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.013).sin() * 0.45)
            .collect();
        let gxb = dev.create_f32(&xb);
        let gxb_rot = dev.empty_f32(batch * cols);
        quant::fwht_rows_block32(&dev, &gxb, &gxb_rot, batch * cols);
        let out_64 = dev.empty_f32(batch * rows);
        let out_ref = dev.empty_f32(16 * rows);

        // DQ3 (fmt_id = 1)
        metal::launch_rq_cmma8_64x64_bk64(
            &dev, &g3x_b2, &g3x_b1, &g3x_sc, &gxb_rot, &out_64, batch, rows, cols, 1,
        );
        quant::gemm_u3_sliced(
            &dev, &g3x_b2, &g3x_b1, &g3x_sc, &gxb_rot, &out_ref, 16, rows, cols,
        );
        let got = dev.read_f32(&out_64).unwrap();
        let exp = dev.read_f32(&out_ref).unwrap();
        let diff3 = got[..16 * rows]
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff3 < 5e-3, "metal rq cmma8 64x64 DQ3 diff={diff3}");

        // DQ5 (fmt_id = 3)
        metal::launch_rq_cmma8_64x64_bk64(
            &dev, &g5_b4, &g5_b1, &g5_sc, &gxb_rot, &out_64, batch, rows, cols, 3,
        );
        quant::gemm_uprog45(
            &dev, &g5_b4, &g5_b1, &g5_sc, &gxb_rot, &out_ref, 16, rows, cols,
        );
        let got = dev.read_f32(&out_64).unwrap();
        let exp = dev.read_f32(&out_ref).unwrap();
        let diff5 = got[..16 * rows]
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff5 < 5e-3, "metal rq cmma8 64x64 DQ5 diff={diff5}");

        // DQ6 (fmt_id = 4)
        metal::launch_rq_cmma8_64x64_bk64(
            &dev, &g6_b4, &g6_b2, &g6_sc, &gxb_rot, &out_64, batch, rows, cols, 4,
        );
        quant::gemm_uprog46(
            &dev, &g6_b4, &g6_b2, &g6_sc, &gxb_rot, &out_ref, 16, rows, cols,
        );
        let got = dev.read_f32(&out_64).unwrap();
        let exp = dev.read_f32(&out_ref).unwrap();
        let diff6 = got[..16 * rows]
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff6 < 5e-3, "metal rq cmma8 64x64 DQ6 diff={diff6}");
    }
}

#[test]
fn gpu_metal_iter3_fused_norm_fwht_rope_argmax_q4k_parity() {
    use crate::kernels::{activation, norm, rope, sampling};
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
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        assert!(
            !require_gpu,
            "DUBU_REQUIRE_GPU_TESTS=1 expected metal-native Wave32, got {} (plane_dim={})",
            dev.profile.backend_name, dev.profile.plane_dim
        );
        return;
    }
    println!(
        "[metal-iter3-parity] device={} backend={} plane_dim={}",
        dev.profile.name, dev.profile.backend_name, dev.profile.plane_dim
    );

    // 1. metal_fused_add_rms_norm_fwht_vec4 (do_add = true and false) vs legacy scalar shuffle.
    for &(rows, cols) in &[(1usize, 256usize), (4, 2048), (2, 5376), (1, 8192)] {
        let res_init: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 31 + 7) % 199) as f32 - 99.0) * 0.015)
            .collect();
        let delta: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17 + 13) % 151) as f32 - 75.0) * 0.012)
            .collect();
        let weight: Vec<f32> = (0..cols)
            .map(|i| 0.7 + (((i * 23 + 3) % 97) as f32) * 0.008)
            .collect();
        let eps = 1e-6f32;

        for do_add in [true, false] {
            let g_res_ref = dev.create_f32(&res_init);
            let g_res_new = dev.create_f32(&res_init);
            let g_delta = dev.create_f32(&delta);
            let g_w = dev.create_f32(&weight);
            let g_norm_ref = dev.empty_f32(rows * cols);
            let g_fwht_ref = dev.empty_f32(rows * cols);
            let g_norm_new = dev.empty_f32(rows * cols);
            let g_fwht_new = dev.empty_f32(rows * cols);

            metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(true, Ordering::Relaxed);
            if do_add {
                norm::fused_add_rms_norm_fwht(
                    &dev,
                    &g_res_ref,
                    &g_delta,
                    &g_w,
                    &g_norm_ref,
                    &g_fwht_ref,
                    rows,
                    cols,
                    eps,
                );
            } else {
                norm::rms_norm_fwht(
                    &dev,
                    &g_res_ref,
                    &g_w,
                    &g_norm_ref,
                    &g_fwht_ref,
                    rows,
                    cols,
                    eps,
                );
            }
            metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(false, Ordering::Relaxed);
            assert!(metal::metal_fused_add_rms_norm_fwht_vec4(
                &dev,
                &g_res_new,
                &g_delta,
                &g_w,
                &g_norm_new,
                &g_fwht_new,
                rows,
                cols,
                eps,
                do_add,
            ));

            let r_diff = dev
                .read_f32(&g_res_new)
                .unwrap()
                .iter()
                .zip(dev.read_f32(&g_res_ref).unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let n_diff = dev
                .read_f32(&g_norm_new)
                .unwrap()
                .iter()
                .zip(dev.read_f32(&g_norm_ref).unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let f_diff = dev
                .read_f32(&g_fwht_new)
                .unwrap()
                .iter()
                .zip(dev.read_f32(&g_fwht_ref).unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                r_diff < 1e-5 && n_diff < 1e-4 && f_diff < 2e-4,
                "metal_fused_add_rms_norm_fwht_vec4 do_add={do_add} rows={rows} cols={cols} r={r_diff} n={n_diff} f={f_diff}"
            );
        }
    }

    // 2. metal_rms_norm_rope_inplace (0 B shmem Wave32) across hd=64/128/256/512, neox/interleaved,
    //    full/partial rot_dim, forward/inverse, custom_freqs, and batched positions.
    for &(hd, rot_dim, neox, inverse, use_custom, batched) in &[
        (64usize, 64usize, true, false, false, false),
        (128, 128, true, false, false, false),
        (128, 64, true, true, true, false),
        (256, 256, true, false, false, true),
        (256, 128, false, false, false, false),
        (512, 512, true, false, true, true),
    ] {
        let batch = 3usize;
        let nh = 8usize;
        let buf_init: Vec<f32> = (0..batch * nh * hd)
            .map(|i| (((i * 29 + 11) % 193) as f32 - 96.0) * 0.017)
            .collect();
        let norm_w: Vec<f32> = (0..hd)
            .map(|i| 0.8 + (((i * 19 + 5) % 83) as f32) * 0.006)
            .collect();
        let custom_f: Vec<f32> = (0..rot_dim / 2)
            .map(|i| {
                if i % 11 == 0 {
                    1.0e25
                } else {
                    1.0 + (i as f32) * 0.05
                }
            })
            .collect();
        let positions = vec![7u32, 41u32, 513u32];

        let g_ref = dev.create_f32(&buf_init);
        let g_new = dev.create_f32(&buf_init);
        let g_nw = dev.create_f32(&norm_w);
        let g_cf = dev.create_f32(&custom_f);
        let g_pos = dev.create_u32(&positions);
        let rcfg = rope::RopeConfig {
            rot_dim,
            rope_offset: 0,
            theta: 1_000_000.0,
            neox,
            inverse,
            custom_freqs: if use_custom { Some(&g_cf) } else { None },
            v_rms_norm: false,
            tie_k_v: false,
            write_kv: false,
        };

        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(true, Ordering::Relaxed);
        if batched {
            rope::rms_norm_rope_inplace_batched(
                &dev, &g_ref, &g_nw, &g_pos, batch, nh, hd, 1e-6, rcfg,
            );
        } else {
            rope::rms_norm_rope_inplace(&dev, &g_ref, &g_nw, 19, batch, nh, hd, 1e-6, rcfg);
        }
        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(false, Ordering::Relaxed);
        assert!(metal::metal_rms_norm_rope_inplace(
            &dev,
            &g_new,
            &g_nw,
            if batched { Some(&g_pos) } else { None },
            19,
            batch,
            nh,
            hd,
            1e-6,
            rcfg,
        ));

        let diff = dev
            .read_f32(&g_new)
            .unwrap()
            .iter()
            .zip(dev.read_f32(&g_ref).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 1e-4,
            "metal_rms_norm_rope_inplace hd={hd} rot={rot_dim} neox={neox} inv={inverse} custom={use_custom} batched={batched} diff={diff}"
        );
    }

    // 3. metal_argmax_f32_vec4 vs exact CPU argmax across vocab=4096, 151936, 262144.
    for &(batch, len, pair) in &[
        (1usize, 4096usize, false),
        (1, 151936, false),
        (2, 262144, true),
    ] {
        let mut logits = vec![-5.0f32; batch * len];
        let mut expected_idx = Vec::with_capacity(batch);
        for b in 0..batch {
            let peak = (b * 7919 + len / 3 + 17) % len;
            for j in 0..len {
                logits[b * len + j] = (((j * 13 + b * 7) % 101) as f32 - 50.0) * 0.05;
            }
            logits[b * len + peak] = 17.25 + (b as f32);
            expected_idx.push(peak as u32);
        }
        let g_logits = dev.create_f32(&logits);
        let g_s1v = dev.empty_f32(batch * 256);
        let g_s1i = dev.empty_u32(batch * 256);
        let g_out = dev.empty_u32(if pair { batch * 2 } else { batch });

        assert!(metal::metal_argmax_f32_vec4(
            &dev, &g_logits, &g_s1v, &g_s1i, &g_out, batch, len, pair,
        ));
        let got = dev.read_u32(&g_out).unwrap();
        for b in 0..batch {
            if pair {
                let got_val = f32::from_bits(got[b * 2]);
                let got_idx = got[b * 2 + 1];
                assert_eq!(
                    got_idx, expected_idx[b],
                    "metal_argmax pair idx b={b} len={len}"
                );
                assert!(
                    (got_val - (17.25 + b as f32)).abs() < 1e-6,
                    "metal_argmax pair val b={b} got={got_val}"
                );
            } else {
                assert_eq!(got[b], expected_idx[b], "metal_argmax idx b={b} len={len}");
            }
        }
        // Also verify sampling::argmax_f32_batch_with_scratch dispatches cleanly.
        if !pair {
            let g_out2 = dev.empty_u32(batch);
            sampling::argmax_f32_batch_with_scratch(
                &dev, &g_logits, &g_s1v, &g_s1i, &g_out2, batch, len,
            );
            assert_eq!(dev.read_u32(&g_out2).unwrap(), expected_idx);
        }
    }

    // 4. try_gemv_q4k_gate_up_act_metal (both compact 148 B and legacy 160 B, SwiGlu & GeGlu).
    {
        let rows = 64usize;
        let cols = 512usize;
        let blocks = rows * (cols / 256);
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.015)
            .collect();
        let g_qs_h: Vec<u32> = (0..blocks * 32)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA55A_3C3C)
            .collect();
        let u_qs_h: Vec<u32> = (0..blocks * 32)
            .map(|i| (i as u32).wrapping_mul(0x85EB_CA6B) ^ 0x5AA5_C3C3)
            .collect();
        let g_x = dev.create_f32(&x);
        let g_qs = dev.create_u32(&g_qs_h);
        let u_qs = dev.create_u32(&u_qs_h);
        let out_g = dev.empty_f32(rows);
        let out_u = dev.empty_f32(rows);
        let out_ref = dev.empty_f32(rows);
        let out_fused = dev.empty_f32(rows);

        for (compact, act) in [
            (true, metal::MetalMlpAct::SwiGlu),
            (false, metal::MetalMlpAct::GeGlu),
        ] {
            let sm_words = if compact { blocks * 5 } else { blocks * 8 };
            let sm_g_h: Vec<u32> = if compact {
                (0..sm_words)
                    .map(|i| {
                        if i % 5 == 0 {
                            0x3000_3200u32 // small normal f16 d/dmin
                        } else {
                            0x1524_0912u32
                        }
                    })
                    .collect()
            } else {
                vec![0x2C00_3000u32; sm_words]
            };
            let sm_u_h: Vec<u32> = if compact {
                (0..sm_words)
                    .map(|i| {
                        if i % 5 == 0 {
                            0x3100_3300u32
                        } else {
                            0x2114_130Au32
                        }
                    })
                    .collect()
            } else {
                vec![0x2D00_3100u32; sm_words]
            };
            let g_sm = dev.create_u32(&sm_g_h);
            let u_sm = dev.create_u32(&sm_u_h);

            assert!(metal::try_gemv_q4k_metal_rowpair(
                &dev, &g_qs, &g_sm, &g_x, &out_g, rows, cols, compact,
            ));
            assert!(metal::try_gemv_q4k_metal_rowpair(
                &dev, &u_qs, &u_sm, &g_x, &out_u, rows, cols, compact,
            ));
            match act {
                metal::MetalMlpAct::SwiGlu => {
                    activation::fused_swiglu(&dev, &out_g, &out_u, &out_ref, rows);
                }
                metal::MetalMlpAct::GeGlu => {
                    activation::fused_geglu(&dev, &out_g, &out_u, &out_ref, rows);
                }
            }
            assert!(metal::try_gemv_q4k_gate_up_act_metal(
                &dev, &g_qs, &g_sm, &u_qs, &u_sm, &g_x, &out_fused, rows, cols, compact, act,
            ));
            let diff = dev
                .read_f32(&out_fused)
                .unwrap()
                .iter()
                .zip(dev.read_f32(&out_ref).unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 1e-3,
                "try_gemv_q4k_gate_up_act_metal compact={compact} act={act:?} diff={diff}"
            );
        }
    }

    // 5. Verify BOTH rpp=2 and rpp=4 branchless-outlier DQ3X fused MLP match unfused reference.
    {
        let rows = 64usize;
        let cols = 512usize;
        let rq = rows / 4;
        let bpr = cols / 32;
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 17 + 3) % 89) as f32 - 44.0) * 0.015)
            .collect();
        let gx = dev.create_f32(&x);
        let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let gsc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let gol = dev.create_u32(
            &(0..rows * 16)
                .map(|i| 0x3E80_0000u32 | ((i * 29) % cols) as u32)
                .collect::<Vec<_>>(),
        );
        let ub2 = dev.create_u32(&vec![0x5555_AAAAu32; rq * bpr * 8]);
        let ub1 = dev.create_u32(&vec![0xCCCC_3333u32; rq * bpr * 4]);
        let usc = dev.create_u32(&vec![0x9898_9898u32; rq * bpr]);
        let uol = dev.create_u32(
            &(0..rows * 16)
                .map(|i| 0xBE00_0000u32 | ((i * 37 + 5) % cols) as u32)
                .collect::<Vec<_>>(),
        );
        let out_g = dev.empty_f32(rows);
        let out_u = dev.empty_f32(rows);
        let out_ref = dev.empty_f32(rows);
        let out_fused = dev.empty_f32(rows);
        quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &gol, &gx, &out_g, rows, cols);
        quant::gemv_uspq3_ldlq(&dev, &ub2, &ub1, &usc, &uol, &gx, &out_u, rows, cols);
        activation::fused_geglu(&dev, &out_g, &out_u, &out_ref, rows);
        let exp = dev.read_f32(&out_ref).unwrap();

        for rpp in [2u32, 4u32] {
            metal::gemv::TEST_DQ3X_FUSED_RPP.store(rpp, Ordering::Relaxed);
            assert!(metal::try_gemv_uspq3_gate_up_act_metal(
                &dev,
                &gb2,
                &gb1,
                &gsc,
                &gol,
                &ub2,
                &ub1,
                &usc,
                &uol,
                &gx,
                &out_fused,
                rows,
                cols,
                metal::MetalMlpAct::GeGlu,
            ));
            metal::gemv::TEST_DQ3X_FUSED_RPP.store(0, Ordering::Relaxed);
            let diff = dev
                .read_f32(&out_fused)
                .unwrap()
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-3, "DQ3X fused MLP rpp={rpp} diff={diff}");
        }
    }
}

#[test]
#[ignore = "live Apple Silicon Iter-3 DQ3X peak + fused norm/FWHT + 0-shmem RoPE + argmax + Q4K fused MLP A/B; run with --ignored --nocapture --test-threads=1"]
fn bench_metal_iter3_e2e_micro_ab() {
    use crate::kernels::{activation, norm, rope, sampling};
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    fn time_ms(dev: &Device, iters: usize, mut f: impl FnMut()) -> f64 {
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
        samples[samples.len() / 2]
    }

    println!(
        "\n=== Apple Silicon Iter-3 DQ3X Peak + Fused Norm/FWHT + 0-Shmem RoPE + Argmax + Q4K MLP A/B ({}, {:.1} GB/s peak) ===",
        dev.profile.name, dev.profile.estimated_bandwidth_gbs
    );

    // Warm DVFS clocks.
    {
        let w_x = dev.create_f32(&vec![0.05f32; 4096]);
        let w_o = dev.empty_f32(4096);
        let w_hi = dev.create_u32(&vec![0x5A5Au32; 4096 * (4096 / 32) * 2]);
        let w_lo = dev.create_u32(&vec![0x3C3Cu32; 4096 * (4096 / 32) * 2]);
        let w_sc = dev.create_u32(&vec![0xA0A0_A0A0u32; 4096 * (4096 / 32)]);
        for _ in 0..32 {
            let _ = metal::try_gemv_uprog24_metal_u4_f4(
                &dev, &w_hi, &w_lo, &w_sc, &w_x, &w_o, 4096, 4096,
            );
        }
        dev.sync().unwrap();
    }

    // 1. DQ3X fused MLP: unfused 3-launch vs fused rpp=2 (branchless) vs fused rpp=4 (uint4).
    for &(rows, cols) in &[(14336usize, 4096usize), (12288, 6144)] {
        let rq = rows / 4;
        let bpr = cols / 32;
        let gx = dev.create_f32(&vec![0.05f32; cols]);
        let gout_g = dev.empty_f32(rows);
        let gout_u = dev.empty_f32(rows);
        let gout_f = dev.empty_f32(rows);
        let gsc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let gol = dev.create_u32(&vec![0x3F80_0001u32; rows * 16]);
        let usc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let ub1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let ub2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let uol = dev.create_u32(&vec![0x3F80_0001u32; rows * 16]);
        let bytes3x = (2 * (rq * bpr * 13 + rows * 16) * 4) as f64;

        let ms_unfused = time_ms(&dev, 10, || {
            quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &gol, &gx, &gout_g, rows, cols);
            quant::gemv_uspq3_ldlq(&dev, &ub2, &ub1, &usc, &uol, &gx, &gout_u, rows, cols);
            activation::fused_geglu(&dev, &gout_g, &gout_u, &gout_f, rows);
        });
        metal::gemv::TEST_DQ3X_FUSED_RPP.store(2, Ordering::Relaxed);
        let ms_r2 = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_uspq3_gate_up_act_metal(
                &dev,
                &gb2,
                &gb1,
                &gsc,
                &gol,
                &ub2,
                &ub1,
                &usc,
                &uol,
                &gx,
                &gout_f,
                rows,
                cols,
                metal::MetalMlpAct::GeGlu,
            ));
        });
        metal::gemv::TEST_DQ3X_FUSED_RPP.store(4, Ordering::Relaxed);
        let ms_r4 = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_uspq3_gate_up_act_metal(
                &dev,
                &gb2,
                &gb1,
                &gsc,
                &gol,
                &ub2,
                &ub1,
                &usc,
                &uol,
                &gx,
                &gout_f,
                rows,
                cols,
                metal::MetalMlpAct::GeGlu,
            ));
        });
        metal::gemv::TEST_DQ3X_FUSED_RPP.store(0, Ordering::Relaxed);
        println!(
            "DQ3X Fused MLP [{rows}x{cols}] | unfused: {ms_unfused:.3} ms ({:.1} GB/s) | rpp2: {ms_r2:.3} ms ({:.1} GB/s, {:.2}x) | rpp4 uint4: {ms_r4:.3} ms ({:.1} GB/s, {:.2}x)",
            bytes3x / (ms_unfused * 1e6),
            bytes3x / (ms_r2 * 1e6),
            ms_unfused / ms_r2,
            bytes3x / (ms_r4 * 1e6),
            ms_unfused / ms_r4,
        );
    }

    // 2. Q4_K compact (148 B) single-launch fused MLP vs unfused 3-launch.
    for &(rows, cols) in &[(9728usize, 2560usize), (14336, 4096)] {
        let blocks = rows * (cols / 256);
        let gx = dev.create_f32(&vec![0.05f32; cols]);
        let g_qs = dev.create_u32(&vec![0x5A5A_3C3Cu32; blocks * 32]);
        let g_sm = dev.create_u32(&vec![0x3000_3200u32; blocks * 5]);
        let u_qs = dev.create_u32(&vec![0x3C3C_5A5Au32; blocks * 32]);
        let u_sm = dev.create_u32(&vec![0x3100_3300u32; blocks * 5]);
        let out_g = dev.empty_f32(rows);
        let out_u = dev.empty_f32(rows);
        let out_f = dev.empty_f32(rows);
        let bytes = (2 * blocks * 148) as f64;
        let ms_unfused = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_q4k_metal_rowpair(
                &dev, &g_qs, &g_sm, &gx, &out_g, rows, cols, true,
            ));
            assert!(metal::try_gemv_q4k_metal_rowpair(
                &dev, &u_qs, &u_sm, &gx, &out_u, rows, cols, true,
            ));
            activation::fused_swiglu(&dev, &out_g, &out_u, &out_f, rows);
        });
        let ms_fused = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_q4k_gate_up_act_metal(
                &dev,
                &g_qs,
                &g_sm,
                &u_qs,
                &u_sm,
                &gx,
                &out_f,
                rows,
                cols,
                true,
                metal::MetalMlpAct::SwiGlu,
            ));
        });
        println!(
            "Q4K Compact MLP [{rows}x{cols}] | unfused 3-launch: {ms_unfused:.3} ms ({:.1} GB/s) | metal fused 1-launch: {ms_fused:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes / (ms_unfused * 1e6),
            bytes / (ms_fused * 1e6),
            ms_unfused / ms_fused,
        );
    }

    // 3. Fused Residual Add + RMSNorm + FWHT-32 (legacy scalar vs metal float4).
    for &(rows, cols) in &[(1usize, 5376usize), (128, 4096), (128, 5376)] {
        let g_res = dev.create_f32(&vec![0.05f32; rows * cols]);
        let g_delta = dev.create_f32(&vec![0.02f32; rows * cols]);
        let g_w = dev.create_f32(&vec![1.0f32; cols]);
        let g_norm = dev.empty_f32(rows * cols);
        let g_fwht = dev.empty_f32(rows * cols);

        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(true, Ordering::Relaxed);
        let ms_leg = time_ms(&dev, 20, || {
            norm::fused_add_rms_norm_fwht(
                &dev, &g_res, &g_delta, &g_w, &g_norm, &g_fwht, rows, cols, 1e-6,
            );
        });
        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(false, Ordering::Relaxed);
        let ms_new = time_ms(&dev, 20, || {
            norm::fused_add_rms_norm_fwht(
                &dev, &g_res, &g_delta, &g_w, &g_norm, &g_fwht, rows, cols, 1e-6,
            );
        });
        println!(
            "Add+RMSNorm+FWHT [{rows}x{cols}] | legacy scalar: {ms_leg:.4} ms | metal float4: {ms_new:.4} ms | speedup: {:.2}x",
            ms_leg / ms_new
        );
    }

    // 4. QK-RMSNorm + RoPE in-place (legacy shmem vs metal 0-shmem Wave32).
    for &(batch, nh, hd) in &[
        (1usize, 32usize, 256usize),
        (128, 32, 128),
        (128, 32, 256),
        (128, 32, 512),
    ] {
        let g_buf = dev.create_f32(&vec![0.05f32; batch * nh * hd]);
        let g_nw = dev.create_f32(&vec![1.0f32; hd]);
        let rcfg = rope::RopeConfig::standard(hd, 1_000_000.0, true);

        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(true, Ordering::Relaxed);
        let ms_leg = time_ms(&dev, 20, || {
            rope::rms_norm_rope_inplace(&dev, &g_buf, &g_nw, 128, batch, nh, hd, 1e-6, rcfg);
        });
        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(false, Ordering::Relaxed);
        let ms_new = time_ms(&dev, 20, || {
            rope::rms_norm_rope_inplace(&dev, &g_buf, &g_nw, 128, batch, nh, hd, 1e-6, rcfg);
        });
        println!(
            "QK-RMSNorm+RoPE B={batch:<3} nh={nh} hd={hd} | legacy shmem: {ms_leg:.4} ms | metal 0-shmem: {ms_new:.4} ms | speedup: {:.2}x",
            ms_leg / ms_new
        );
    }

    // 5. LM Head Argmax (legacy scalar vs metal float4 Wave32).
    for &vocab in &[151936usize, 262144usize] {
        let g_logits = dev.create_f32(&vec![0.05f32; vocab]);
        let g_s1v = dev.empty_f32(256);
        let g_s1i = dev.empty_u32(256);
        let g_out = dev.empty_u32(1);

        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(true, Ordering::Relaxed);
        let ms_leg = time_ms(&dev, 25, || {
            sampling::argmax_f32_batch_with_scratch(
                &dev, &g_logits, &g_s1v, &g_s1i, &g_out, 1, vocab,
            );
        });
        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(false, Ordering::Relaxed);
        let ms_new = time_ms(&dev, 25, || {
            sampling::argmax_f32_batch_with_scratch(
                &dev, &g_logits, &g_s1v, &g_s1i, &g_out, 1, vocab,
            );
        });
        println!(
            "LM Head Argmax vocab={vocab} | legacy scalar: {ms_leg:.4} ms | metal float4: {ms_new:.4} ms | speedup: {:.2}x",
            ms_leg / ms_new
        );
    }
}

#[test]
#[ignore = "live Apple Silicon Iter-2 cmma8 hd=128/256/512 KV prefill + fused MLP + RQ 64x64 A/B; run with --ignored --nocapture --test-threads=1"]
fn bench_metal_iter2_prefill_and_fused_mlp_ab() {
    use crate::kv::KvDType;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    fn time_ms(dev: &Device, iters: usize, mut f: impl FnMut()) -> f64 {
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
        samples[samples.len() / 2]
    }

    println!(
        "\n=== Apple Silicon Iter-2 KV cmma8 Prefill (hd=128/256/512) + Fused MLP + RQ 64x64 A/B ({}, {:.1} GB/s peak) ===",
        dev.profile.name, dev.profile.estimated_bandwidth_gbs
    );

    // Ramp GPU DVFS clock out of idle P-state.
    {
        let w_x = dev.create_f32(&vec![0.05f32; 4096]);
        let w_o = dev.empty_f32(4096);
        let w_hi = dev.create_u32(&vec![0x5A5Au32; 4096 * (4096 / 32) * 2]);
        let w_lo = dev.create_u32(&vec![0x3C3Cu32; 4096 * (4096 / 32) * 2]);
        let w_sc = dev.create_u32(&vec![0x3C00_3C00u32; 4096 * (4096 / 32)]);
        for _ in 0..32 {
            let _ = metal::try_gemv_uprog24_metal_u4_f4(
                &dev, &w_hi, &w_lo, &w_sc, &w_x, &w_o, 4096, 4096,
            );
        }
        dev.sync().unwrap();
    }

    // 1. cmma8 Rotated KV Prefill (B=128) across hd=128, hd=256 (Gemma 4 SWA), hd=512 (Gemma 4 Global).
    if dev.supports_cmma8_f16_f32 {
        let batch = 128usize;
        let bs = 16usize;
        let g_bt = dev.create_u32(&(0..(batch / bs) as u32).collect::<Vec<_>>());
        for &(label, hd, nh, nkv) in &[
            ("hd128_gqa4", 128usize, 32usize, 8usize),
            ("gemma4_swa_hd256", 256, 32, 16),
            ("gemma4_glb_hd512", 512, 32, 4),
        ] {
            let scale = 1.0f32 / (hd as f32).sqrt();
            let g_q = dev.create_f32(&vec![0.05f32; batch * nh * hd]);
            let g_out = dev.empty_f32(batch * nh * hd);
            let g_po = dev.empty_f32(batch * nh * hd);
            let g_pm = dev.empty_f32(batch * nh * 2);

            for (dtype, v_bits) in [(KvDType::Q4, 4u32), (KvDType::K4V3, 3), (KvDType::K4V2, 2)] {
                let ks = dtype.min_words_per_head(hd);
                let vs = dtype.v_min_words_per_head(hd);
                let g_k = dev.create_u32(&vec![0x3C3C_3C3Cu32; batch * nkv * ks]);
                let g_v = dev.create_u32(&vec![0x5A5A_5A5Au32; batch * nkv * vs]);

                metal::kv_attn::TEST_BYPASS_KV_ATTN.store(true, Ordering::Relaxed);
                let ms_leg = time_ms(&dev, 6, || match v_bits {
                    4 => quant::flash_attention_kv_q4h_ex(
                        &dev, &g_q, &g_bt, &g_k, &g_v, &g_out, None, None, batch, 0, nh, nkv, hd,
                        bs, ks, scale, 0, None,
                    ),
                    3 => quant::flash_attention_kv_k4v3h_ex(
                        &dev,
                        &g_q,
                        &g_bt,
                        &g_k,
                        &g_v,
                        &g_out,
                        Some(&g_po),
                        Some(&g_pm),
                        batch,
                        0,
                        nh,
                        nkv,
                        hd,
                        bs,
                        ks,
                        vs,
                        scale,
                        0,
                    ),
                    _ => quant::flash_attention_kv_k4v2h_ex(
                        &dev,
                        &g_q,
                        &g_bt,
                        &g_k,
                        &g_v,
                        &g_out,
                        Some(&g_po),
                        Some(&g_pm),
                        batch,
                        0,
                        nh,
                        nkv,
                        hd,
                        bs,
                        ks,
                        vs,
                        scale,
                        0,
                    ),
                });
                metal::kv_attn::TEST_BYPASS_KV_ATTN.store(false, Ordering::Relaxed);
                let ms_cmma = time_ms(&dev, 6, || {
                    assert!(metal::try_flash_attention_kv_rot_metal_prefill(
                        &dev, &g_q, &g_bt, &g_k, &g_v, &g_out, batch, 0, nh, nkv, hd, bs, ks, vs,
                        scale, 0, None, v_bits,
                    ));
                });
                println!(
                    "KV Prefill B={batch} {label:<18} {:<4} | legacy scalar: {ms_leg:.3} ms | metal cmma8: {ms_cmma:.3} ms | speedup: {:.2}x",
                    dtype.name(),
                    ms_leg / ms_cmma
                );
            }
        }
    }

    // 2. Fused single-launch gate + up + SwiGLU/GeGLU vs unfused 3/5-launch decode GEMV.
    for &(rows, cols) in &[(14336usize, 4096usize), (12288, 6144)] {
        let rq = rows.div_ceil(4);
        let bpr = cols / 32;
        let blocks = rows * bpr;
        let gx = dev.create_f32(&vec![0.05f32; cols]);
        let gout_g = dev.empty_f32(rows);
        let gout_u = dev.empty_f32(rows);
        let gout_f = dev.empty_f32(rows);

        // DQ4 (U_PROG24)
        let ghi = dev.create_u32(&vec![0x5A5Au32; blocks * 2]);
        let glo = dev.create_u32(&vec![0x3C3Cu32; blocks * 2]);
        let gsc4 = dev.create_u32(&vec![0x3C00_3C00u32; blocks]);
        let uhi = dev.create_u32(&vec![0x5A5Au32; blocks * 2]);
        let ulo = dev.create_u32(&vec![0x3C3Cu32; blocks * 2]);
        let usc4 = dev.create_u32(&vec![0x3C00_3C00u32; blocks]);
        let bytes4 = (2 * blocks * 20) as f64;
        let ms_unfused4 = time_ms(&dev, 10, || {
            quant::gemv_uprog24_full(&dev, &ghi, &glo, &gsc4, &gx, &gout_g, rows, cols);
            quant::gemv_uprog24_full(&dev, &uhi, &ulo, &usc4, &gx, &gout_u, rows, cols);
            crate::kernels::activation::fused_swiglu(&dev, &gout_g, &gout_u, &gout_f, rows);
        });
        let ms_fused4 = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_uprog24_gate_up_act_metal(
                &dev,
                &ghi,
                &glo,
                &gsc4,
                &uhi,
                &ulo,
                &usc4,
                &gx,
                &gout_f,
                rows,
                cols,
                metal::MetalMlpAct::SwiGlu,
            ));
        });
        println!(
            "Fused MLP DQ4  [{rows}x{cols}] | unfused 3-launch: {ms_unfused4:.3} ms ({:.1} GB/s) | fused 1-launch: {ms_fused4:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes4 / (ms_unfused4 * 1e6),
            bytes4 / (ms_fused4 * 1e6),
            ms_unfused4 / ms_fused4
        );

        // DQ3X (U_SPQ3_LDLQ) — use realistic normal UE5M3 scale 0xA0 (0.0625), not 0x3C (2^-17 subnormal).
        let gsc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let gol = dev.create_u32(&vec![0x3F80_0001u32; rows * 16]);
        let usc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let ub1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let ub2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let uol = dev.create_u32(&vec![0x3F80_0001u32; rows * 16]);
        let bytes3x = (2 * (rq * bpr * 13 + rows * 16) * 4) as f64;
        let ms_unfused3x = time_ms(&dev, 10, || {
            quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &gol, &gx, &gout_g, rows, cols);
            quant::gemv_uspq3_ldlq(&dev, &ub2, &ub1, &usc, &uol, &gx, &gout_u, rows, cols);
            crate::kernels::activation::fused_geglu(&dev, &gout_g, &gout_u, &gout_f, rows);
        });
        let ms_fused3x = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_uspq3_gate_up_act_metal(
                &dev,
                &gb2,
                &gb1,
                &gsc,
                &gol,
                &ub2,
                &ub1,
                &usc,
                &uol,
                &gx,
                &gout_f,
                rows,
                cols,
                metal::MetalMlpAct::GeGlu,
            ));
        });
        println!(
            "Fused MLP DQ3X [{rows}x{cols}] | unfused 3-launch: {ms_unfused3x:.3} ms ({:.1} GB/s) | fused 1-launch: {ms_fused3x:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes3x / (ms_unfused3x * 1e6),
            bytes3x / (ms_fused3x * 1e6),
            ms_unfused3x / ms_fused3x
        );

        // DQ5 (U_PROG45) & DQ6 (U_PROG46)
        let gb4 = dev.create_u32(&vec![0x1234_5678u32; rq * bpr * 16]);
        let ub4 = dev.create_u32(&vec![0x1234_5678u32; rq * bpr * 16]);
        let bytes5 = (2 * rq * bpr * 21 * 4) as f64;
        let ms_unfused5 = time_ms(&dev, 10, || {
            quant::gemv_uprog45(&dev, &gb4, &gb1, &gsc, &gx, &gout_g, rows, cols, false);
            quant::gemv_uprog45(&dev, &ub4, &ub1, &usc, &gx, &gout_u, rows, cols, false);
            crate::kernels::activation::fused_geglu(&dev, &gout_g, &gout_u, &gout_f, rows);
        });
        let ms_fused5 = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_uprog45_gate_up_act_metal(
                &dev,
                &gb4,
                &gb1,
                &gsc,
                &ub4,
                &ub1,
                &usc,
                &gx,
                &gout_f,
                rows,
                cols,
                metal::MetalMlpAct::GeGlu,
            ));
        });
        println!(
            "Fused MLP DQ5  [{rows}x{cols}] | unfused 3-launch: {ms_unfused5:.3} ms ({:.1} GB/s) | fused 1-launch: {ms_fused5:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes5 / (ms_unfused5 * 1e6),
            bytes5 / (ms_fused5 * 1e6),
            ms_unfused5 / ms_fused5
        );

        let bytes6 = (2 * rq * bpr * 25 * 4) as f64;
        let ms_unfused6 = time_ms(&dev, 10, || {
            quant::gemv_uprog46(&dev, &gb4, &gb2, &gsc, &gx, &gout_g, rows, cols, 6);
            quant::gemv_uprog46(&dev, &ub4, &ub2, &usc, &gx, &gout_u, rows, cols, 6);
            crate::kernels::activation::fused_swiglu(&dev, &gout_g, &gout_u, &gout_f, rows);
        });
        let ms_fused6 = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_uprog46_gate_up_act_metal(
                &dev,
                &gb4,
                &gb2,
                &gsc,
                &ub4,
                &ub2,
                &usc,
                &gx,
                &gout_f,
                rows,
                cols,
                metal::MetalMlpAct::SwiGlu,
            ));
        });
        println!(
            "Fused MLP DQ6  [{rows}x{cols}] | unfused 3-launch: {ms_unfused6:.3} ms ({:.1} GB/s) | fused 1-launch: {ms_fused6:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes6 / (ms_unfused6 * 1e6),
            bytes6 / (ms_fused6 * 1e6),
            ms_unfused6 / ms_fused6
        );
    }

    // 3. Row-Quad cmma8 64x64x64 BK=64 vs 64x32 4sg BK=64 prefill GEMM at B=128.
    if dev.supports_cmma8_f16_f32 {
        for &(rows, cols) in &[(4096usize, 4096usize), (14336, 4096)] {
            let batch = 128usize;
            let rq = rows / 4;
            let bpr = cols / 32;
            let gxb = dev.create_f32(&vec![0.05f32; batch * cols]);
            let goutb = dev.empty_f32(batch * rows);
            // Realistic normal UE5M3 scale 0xA0 (0.0625) so FP16 cmma8 tiles stay normal (not denormal).
            let gsc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
            let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
            let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
            let gb4 = dev.create_u32(&vec![0x1234_5678u32; rq * bpr * 16]);
            let flops = 2.0 * (batch as f64) * (rows as f64) * (cols as f64);

            for (name, fmt_id) in [("DQ3", 1u32), ("DQ5", 3u32), ("DQ6", 4u32)] {
                metal::cmma8_prefill::TEST_BYPASS_RQ_64X64.store(true, Ordering::Relaxed);
                let ms_32 = time_ms(&dev, 6, || match fmt_id {
                    1 => quant::gemm_u3_sliced(
                        &dev, &gb2, &gb1, &gsc, &gxb, &goutb, batch, rows, cols,
                    ),
                    3 => {
                        quant::gemm_uprog45(&dev, &gb4, &gb1, &gsc, &gxb, &goutb, batch, rows, cols)
                    }
                    _ => {
                        quant::gemm_uprog46(&dev, &gb4, &gb2, &gsc, &gxb, &goutb, batch, rows, cols)
                    }
                });
                metal::cmma8_prefill::TEST_BYPASS_RQ_64X64.store(false, Ordering::Relaxed);
                let ms_64 = time_ms(&dev, 6, || match fmt_id {
                    1 => quant::gemm_u3_sliced(
                        &dev, &gb2, &gb1, &gsc, &gxb, &goutb, batch, rows, cols,
                    ),
                    3 => {
                        quant::gemm_uprog45(&dev, &gb4, &gb1, &gsc, &gxb, &goutb, batch, rows, cols)
                    }
                    _ => {
                        quant::gemm_uprog46(&dev, &gb4, &gb2, &gsc, &gxb, &goutb, batch, rows, cols)
                    }
                });
                println!(
                    "RQ Prefill {name} [{rows}x{cols}] B={batch} | 64x32_4sg_bk64: {ms_32:.3} ms ({:.2} TFLOPS) | 64x64_8sg_bk64: {ms_64:.3} ms ({:.2} TFLOPS) | speedup: {:.2}x",
                    flops / (ms_32 * 1e9),
                    flops / (ms_64 * 1e9),
                    ms_32 / ms_64,
                );
            }
        }
    }
}

#[test]
#[ignore = "live Apple Silicon Metal DQ + rotated KV A/B microbenchmark; run with --ignored --nocapture --test-threads=1"]
fn bench_metal_dq_and_kv_kernels_ab() {
    use crate::kv::KvDType;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    fn time_ms(dev: &Device, iters: usize, mut f: impl FnMut()) -> f64 {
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
        samples[samples.len() / 2]
    }

    println!(
        "\n=== Apple Silicon Metal DQ3/DQ3X/DQ5/DQ6 + Rotated KV A/B ({}, {:.1} GB/s peak) ===",
        dev.profile.name, dev.profile.estimated_bandwidth_gbs
    );

    // Ramp Apple Silicon GPU DVFS clock out of idle P-state before timing the first shape.
    {
        let w_x = dev.create_f32(&vec![0.05f32; 4096]);
        let w_o = dev.empty_f32(4096);
        let w_hi = dev.create_u32(&vec![0x5A5Au32; 4096 * (4096 / 32) * 2]);
        let w_lo = dev.create_u32(&vec![0x3C3Cu32; 4096 * (4096 / 32) * 2]);
        let w_sc = dev.create_u32(&vec![0x3C00_3C00u32; 4096 * (4096 / 32)]);
        for _ in 0..32 {
            let _ = metal::try_gemv_uprog24_metal_u4_f4(
                &dev, &w_hi, &w_lo, &w_sc, &w_x, &w_o, 4096, 4096,
            );
        }
        dev.sync().unwrap();
    }

    // 1. DQ3, DQ3X (fused vs 2-launch), DQ5, DQ6 GEMV A/B across realistic LLM shapes (legacy vs rpp4 vs rpp2).
    for &(rows, cols) in &[(4096usize, 4096usize), (14336, 4096), (12288, 6144)] {
        let rq = rows.div_ceil(4);
        let bpr = cols / 32;
        let gx = dev.create_f32(&vec![0.05f32; cols]);
        let gout = dev.empty_f32(rows);
        let gsc = dev.create_u32(&vec![0x3C3C_3C3Cu32; rq * bpr]);
        let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let gb4 = dev.create_u32(&vec![0x1234_5678u32; rq * bpr * 16]);
        let goutl = dev.create_u32(&vec![0x3F80_0001u32; rows * 16]);

        // DQ3X: legacy 2-launch vs metal fused rpp4 vs metal fused rpp2
        let bytes_dq3x = ((rq * bpr * (8 + 4 + 1) + rows * 16) * 4) as f64;
        metal::gemv::TEST_BYPASS_DQ_GEMV.store(true, Ordering::Relaxed);
        let ms_dq3x_leg = time_ms(&dev, 10, || {
            quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &goutl, &gx, &gout, rows, cols);
        });
        metal::gemv::TEST_BYPASS_DQ_GEMV.store(false, Ordering::Relaxed);
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(4, Ordering::Relaxed);
        let ms_dq3x_r4 = time_ms(&dev, 10, || {
            quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &goutl, &gx, &gout, rows, cols);
        });
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(2, Ordering::Relaxed);
        let ms_dq3x_r2 = time_ms(&dev, 10, || {
            quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &goutl, &gx, &gout, rows, cols);
        });
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(0, Ordering::Relaxed);
        println!(
            "DQ3X [{rows}x{cols}] | legacy 2-launch: {ms_dq3x_leg:.3} ms ({:.1} GB/s) | fused rpp4: {ms_dq3x_r4:.3} ms ({:.1} GB/s, {:.2}x) | fused rpp2: {ms_dq3x_r2:.3} ms ({:.1} GB/s, {:.2}x)",
            bytes_dq3x / (ms_dq3x_leg * 1e6),
            bytes_dq3x / (ms_dq3x_r4 * 1e6),
            ms_dq3x_leg / ms_dq3x_r4,
            bytes_dq3x / (ms_dq3x_r2 * 1e6),
            ms_dq3x_leg / ms_dq3x_r2,
        );

        // DQ5 (U_PROG45)
        let bytes_dq5 = (rq * bpr * (16 + 4 + 1) * 4) as f64;
        metal::gemv::TEST_BYPASS_DQ_GEMV.store(true, Ordering::Relaxed);
        let ms_dq5_leg = time_ms(&dev, 10, || {
            quant::gemv_uprog45(&dev, &gb4, &gb1, &gsc, &gx, &gout, rows, cols, false);
        });
        metal::gemv::TEST_BYPASS_DQ_GEMV.store(false, Ordering::Relaxed);
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(4, Ordering::Relaxed);
        let ms_dq5_r4 = time_ms(&dev, 10, || {
            quant::gemv_uprog45(&dev, &gb4, &gb1, &gsc, &gx, &gout, rows, cols, false);
        });
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(2, Ordering::Relaxed);
        let ms_dq5_r2 = time_ms(&dev, 10, || {
            quant::gemv_uprog45(&dev, &gb4, &gb1, &gsc, &gx, &gout, rows, cols, false);
        });
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(0, Ordering::Relaxed);
        println!(
            "DQ5  [{rows}x{cols}] | legacy rowpair:  {ms_dq5_leg:.3} ms ({:.1} GB/s) | vec4 rpp4:  {ms_dq5_r4:.3} ms ({:.1} GB/s, {:.2}x) | vec4 rpp2:  {ms_dq5_r2:.3} ms ({:.1} GB/s, {:.2}x)",
            bytes_dq5 / (ms_dq5_leg * 1e6),
            bytes_dq5 / (ms_dq5_r4 * 1e6),
            ms_dq5_leg / ms_dq5_r4,
            bytes_dq5 / (ms_dq5_r2 * 1e6),
            ms_dq5_leg / ms_dq5_r2,
        );

        // DQ6 (U_PROG46)
        let bytes_dq6 = (rq * bpr * (16 + 8 + 1) * 4) as f64;
        metal::gemv::TEST_BYPASS_DQ_GEMV.store(true, Ordering::Relaxed);
        let ms_dq6_leg = time_ms(&dev, 10, || {
            quant::gemv_uprog46(&dev, &gb4, &gb2, &gsc, &gx, &gout, rows, cols, 6);
        });
        metal::gemv::TEST_BYPASS_DQ_GEMV.store(false, Ordering::Relaxed);
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(4, Ordering::Relaxed);
        let ms_dq6_r4 = time_ms(&dev, 10, || {
            quant::gemv_uprog46(&dev, &gb4, &gb2, &gsc, &gx, &gout, rows, cols, 6);
        });
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(2, Ordering::Relaxed);
        let ms_dq6_r2 = time_ms(&dev, 10, || {
            quant::gemv_uprog46(&dev, &gb4, &gb2, &gsc, &gx, &gout, rows, cols, 6);
        });
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(0, Ordering::Relaxed);
        println!(
            "DQ6  [{rows}x{cols}] | legacy rowpair:  {ms_dq6_leg:.3} ms ({:.1} GB/s) | vec4 rpp4:  {ms_dq6_r4:.3} ms ({:.1} GB/s, {:.2}x) | vec4 rpp2:  {ms_dq6_r2:.3} ms ({:.1} GB/s, {:.2}x)",
            bytes_dq6 / (ms_dq6_leg * 1e6),
            bytes_dq6 / (ms_dq6_r4 * 1e6),
            ms_dq6_leg / ms_dq6_r4,
            bytes_dq6 / (ms_dq6_r2 * 1e6),
            ms_dq6_leg / ms_dq6_r2,
        );
    }

    // 2. Rotated KV Decode Attention (ctx=2048, n_splits=16) across Llama/Qwen (hd=128) & Gemma 4 31B (hd=256/512).
    let ctx = 2048usize;
    let bs = 16usize;
    let n_blk = ctx / bs;
    let g_bt = dev.create_u32(&(0..n_blk as u32).collect::<Vec<_>>());
    let n_splits = 16usize;

    for &(label, hd, nh, nkv) in &[
        ("hd128_gqa4", 128usize, 32usize, 8usize),
        ("gemma4_swa_hd256_gqa2", 256, 32, 16),
        ("gemma4_glb_hd512_gqa8", 512, 32, 4),
    ] {
        let scale = 1.0f32 / (hd as f32).sqrt();
        let g_q = dev.create_f32(&vec![0.05f32; nh * hd]);
        let g_out = dev.empty_f32(nh * hd);
        let g_po = dev.empty_f32(nh * n_splits * hd);
        let g_pm = dev.empty_f32(nh * n_splits * 2);

        for (dtype, v_bits) in [(KvDType::Q4, 4u32), (KvDType::K4V3, 3), (KvDType::K4V2, 2)] {
            let ks = dtype.min_words_per_head(hd);
            let vs = dtype.v_min_words_per_head(hd);
            let g_k = dev.create_u32(&vec![0x3C3C_3C3Cu32; ctx * nkv * ks]);
            let g_v = dev.create_u32(&vec![0x5A5A_5A5Au32; ctx * nkv * vs]);
            let kv_bytes = (ctx * nkv * (ks + vs) * 4) as f64;

            metal::kv_attn::TEST_BYPASS_KV_ATTN.store(true, Ordering::Relaxed);
            let ms_leg = time_ms(&dev, 12, || match v_bits {
                4 => quant::flash_attention_kv_q4h_split(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_po,
                    &g_pm,
                    &g_out,
                    1,
                    ctx - 1,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    scale,
                    n_splits,
                ),
                3 => quant::flash_attention_kv_k4v3h_split(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_po,
                    &g_pm,
                    &g_out,
                    1,
                    ctx - 1,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    n_splits,
                ),
                _ => quant::flash_attention_kv_k4v2h_split(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_po,
                    &g_pm,
                    &g_out,
                    1,
                    ctx - 1,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    n_splits,
                ),
            });
            metal::kv_attn::TEST_BYPASS_KV_ATTN.store(false, Ordering::Relaxed);
            let ms_new = time_ms(&dev, 12, || match v_bits {
                4 => quant::flash_attention_kv_q4h_split(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_po,
                    &g_pm,
                    &g_out,
                    1,
                    ctx - 1,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    scale,
                    n_splits,
                ),
                3 => quant::flash_attention_kv_k4v3h_split(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_po,
                    &g_pm,
                    &g_out,
                    1,
                    ctx - 1,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    n_splits,
                ),
                _ => quant::flash_attention_kv_k4v2h_split(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_po,
                    &g_pm,
                    &g_out,
                    1,
                    ctx - 1,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    n_splits,
                ),
            });
            let mut extra = String::new();
            if hd == 512 {
                metal::kv_attn::TEST_KV_GQA_OVERRIDE.store(2, Ordering::Relaxed);
                let ms_g2 = time_ms(&dev, 12, || match v_bits {
                    4 => quant::flash_attention_kv_q4h_split(
                        &dev,
                        &g_q,
                        &g_bt,
                        &g_k,
                        &g_v,
                        &g_po,
                        &g_pm,
                        &g_out,
                        1,
                        ctx - 1,
                        nh,
                        nkv,
                        hd,
                        bs,
                        ks,
                        scale,
                        n_splits,
                    ),
                    3 => quant::flash_attention_kv_k4v3h_split(
                        &dev,
                        &g_q,
                        &g_bt,
                        &g_k,
                        &g_v,
                        &g_po,
                        &g_pm,
                        &g_out,
                        1,
                        ctx - 1,
                        nh,
                        nkv,
                        hd,
                        bs,
                        ks,
                        vs,
                        scale,
                        n_splits,
                    ),
                    _ => quant::flash_attention_kv_k4v2h_split(
                        &dev,
                        &g_q,
                        &g_bt,
                        &g_k,
                        &g_v,
                        &g_po,
                        &g_pm,
                        &g_out,
                        1,
                        ctx - 1,
                        nh,
                        nkv,
                        hd,
                        bs,
                        ks,
                        vs,
                        scale,
                        n_splits,
                    ),
                });
                metal::kv_attn::TEST_KV_GQA_OVERRIDE.store(0, Ordering::Relaxed);
                extra = format!(
                    " | gqa2: {ms_g2:.3} ms ({:.1} GB/s, {:.2}x)",
                    kv_bytes / (ms_g2 * 1e6),
                    ms_leg / ms_g2
                );
            }
            println!(
                "KV Decode {label:<22} {:<4} ctx={ctx} | legacy: {ms_leg:.3} ms ({:.1} GB/s) | metal_gqa: {ms_new:.3} ms ({:.1} GB/s) | speedup: {:.2}x{extra}",
                dtype.name(),
                kv_bytes / (ms_leg * 1e6),
                kv_bytes / (ms_new * 1e6),
                ms_leg / ms_new
            );
        }
    }

    // 3. Rotated KV Prefill Attention (batch=128, hd=128, nh=32, nkv=8): cmma8 vs scalar fallback!
    if dev.supports_cmma8_f16_f32 {
        let batch = 128usize;
        let hd = 128usize;
        let nh = 32usize;
        let nkv = 8usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let g_q = dev.create_f32(&vec![0.05f32; batch * nh * hd]);
        let g_out = dev.empty_f32(batch * nh * hd);
        let g_po = dev.empty_f32(batch * nh * hd);
        let g_pm = dev.empty_f32(batch * nh * 2);

        for (dtype, v_bits) in [(KvDType::Q4, 4u32), (KvDType::K4V3, 3), (KvDType::K4V2, 2)] {
            let ks = dtype.min_words_per_head(hd);
            let vs = dtype.v_min_words_per_head(hd);
            let g_k = dev.create_u32(&vec![0x3C3C_3C3Cu32; batch * nkv * ks]);
            let g_v = dev.create_u32(&vec![0x5A5A_5A5Au32; batch * nkv * vs]);

            metal::kv_attn::TEST_BYPASS_KV_ATTN.store(true, Ordering::Relaxed);
            let ms_leg = time_ms(&dev, 8, || match v_bits {
                4 => quant::flash_attention_kv_q4h_ex(
                    &dev, &g_q, &g_bt, &g_k, &g_v, &g_out, None, None, batch, 0, nh, nkv, hd, bs,
                    ks, scale, 0, None,
                ),
                3 => quant::flash_attention_kv_k4v3h_ex(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_out,
                    Some(&g_po),
                    Some(&g_pm),
                    batch,
                    0,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    0,
                ),
                _ => quant::flash_attention_kv_k4v2h_ex(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_out,
                    Some(&g_po),
                    Some(&g_pm),
                    batch,
                    0,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    0,
                ),
            });
            metal::kv_attn::TEST_BYPASS_KV_ATTN.store(false, Ordering::Relaxed);
            let ms_cmma = time_ms(&dev, 8, || match v_bits {
                4 => quant::flash_attention_kv_q4h_ex(
                    &dev, &g_q, &g_bt, &g_k, &g_v, &g_out, None, None, batch, 0, nh, nkv, hd, bs,
                    ks, scale, 0, None,
                ),
                3 => quant::flash_attention_kv_k4v3h_ex(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_out,
                    Some(&g_po),
                    Some(&g_pm),
                    batch,
                    0,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    0,
                ),
                _ => quant::flash_attention_kv_k4v2h_ex(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_out,
                    Some(&g_po),
                    Some(&g_pm),
                    batch,
                    0,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    0,
                ),
            });
            println!(
                "KV Prefill B={batch} hd=128 {:<4} | legacy scalar: {ms_leg:.3} ms | metal cmma8: {ms_cmma:.3} ms | speedup: {:.2}x",
                dtype.name(),
                ms_leg / ms_cmma
            );
        }
    }
}
