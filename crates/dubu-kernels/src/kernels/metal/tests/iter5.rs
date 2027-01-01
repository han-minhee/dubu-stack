use crate::kernels::backend::{BackendPreference, Device};
use crate::kernels::metal::policy::{
    METAL_MAX_THREADGROUP_BYTES, MetalConcurrentPolicy, MetalHardwareTier, MetalPrefillTile,
    MetalTileOverride, metal_gemv_cdim_for_tier, select_metal_prefill_tile,
};
use crate::kernels::{metal, quant};
use dubu_core::core::profile::DeviceProfile;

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
    let p4 = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
    let p3 = dubu_core::core::quantize_u3_sliced(&w, rows, cols).unwrap();
    let p3x = dubu_core::core::quantize_uspq3_ldlq(&w, rows, cols).unwrap();
    let p5 = dubu_core::core::quantize_uprog45(&w, rows, cols).unwrap();
    let p6 = dubu_core::core::quantize_uprog46(&w, rows, cols).unwrap();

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
