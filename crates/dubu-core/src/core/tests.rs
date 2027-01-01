use super::*;

#[test]
fn profile_detection_targets() {
    let halo = DeviceProfile::detect(
        "AMD Radeon 8060S Graphics (gfx1151)",
        "hip",
        64,
        65536,
        true,
        true,
    );
    assert_eq!(halo.family, TargetFamily::AmdRdnaUma);
    assert_eq!(halo.q4k_ksplit, 1);
    assert_eq!(halo.kv_row_pad_bytes, 32);

    let m4 = DeviceProfile::detect("Apple M4", "metal", 32, 32768, true, true);
    assert_eq!(m4.family, TargetFamily::AppleSilicon);
    assert_eq!(m4.plane_dim, 32);

    let adreno = DeviceProfile::detect(
        "Qualcomm(R) Adreno(TM) X2-90 GPU",
        "vulkan",
        64,
        32768,
        true,
        true,
    );
    assert_eq!(adreno.family, TargetFamily::QualcommAdreno);
    assert_eq!(adreno.plane_dim, 64);
}

#[test]
fn q4k_repack_matches_direct_dequant() {
    let rows = 4;
    let cols = 512;
    let mut src = Vec::with_capacity(rows * cols);
    for i in 0..(rows * cols) {
        src.push(((i as f32) * 0.0137).sin() * 2.5 - 0.3);
    }
    let mut raw = Vec::new();
    for r in 0..rows {
        raw.extend_from_slice(&quantize_q4_k_row(&src[r * cols..(r + 1) * cols]).unwrap());
    }
    let repacked = repack_q4_k(&raw, rows, cols).unwrap();

    let mut direct_row = vec![0.0f32; cols];
    let mut soa_row = vec![0.0f32; cols];
    let row_bytes = DType::Q4_K.row_bytes(cols).unwrap();
    for r in 0..rows {
        dequantize_q4_k_row(&raw[r * row_bytes..(r + 1) * row_bytes], &mut direct_row).unwrap();
        dequantize_repacked_q4_k_row(&repacked, r, &mut soa_row).unwrap();
        for c in 0..cols {
            let err = (direct_row[c] - soa_row[c]).abs();
            assert!(
                err < 5e-3,
                "row {r} col {c}: direct={} soa={}",
                direct_row[c],
                soa_row[c]
            );
        }
    }
}

#[test]
fn q4k_compact_repack_matches_direct_dequant_and_size() {
    let rows = 4;
    let cols = 512;
    let mut src = Vec::with_capacity(rows * cols);
    for i in 0..(rows * cols) {
        src.push(((i as f32) * 0.0137).sin() * 2.5 - 0.3);
    }
    let mut raw = Vec::new();
    for r in 0..rows {
        raw.extend_from_slice(&quantize_q4_k_row(&src[r * cols..(r + 1) * cols]).unwrap());
    }
    let legacy = repack_q4_k_legacy(&raw, rows, cols).unwrap();
    let compact = repack_q4_k_compact(&raw, rows, cols).unwrap();
    let blocks = rows * (cols / 256);
    assert_eq!(legacy.scales_mins.len(), blocks * 8);
    assert_eq!(compact.scales_mins.len(), blocks * 5);
    assert_eq!(legacy.qs, compact.qs);
    assert_eq!(
        (compact.qs.len() + compact.scales_mins.len()) * 4,
        blocks * crate::core::Q4K_COMPACT_BYTES_PER_BLOCK
    );

    let mut direct_row = vec![0.0f32; cols];
    let mut compact_row = vec![0.0f32; cols];
    let mut legacy_row = vec![0.0f32; cols];
    let row_bytes = DType::Q4_K.row_bytes(cols).unwrap();
    for r in 0..rows {
        dequantize_q4_k_row(&raw[r * row_bytes..(r + 1) * row_bytes], &mut direct_row).unwrap();
        dequantize_repacked_q4_k_row(&compact, r, &mut compact_row).unwrap();
        dequantize_repacked_q4_k_row(&legacy, r, &mut legacy_row).unwrap();
        for c in 0..cols {
            let err = (direct_row[c] - compact_row[c]).abs();
            assert!(
                err < 5e-3,
                "compact row {r} col {c}: direct={} compact={}",
                direct_row[c],
                compact_row[c]
            );
            // Compact keeps f32 (d*sc) instead of the legacy f16-rounded product.
            let diff = (compact_row[c] - legacy_row[c]).abs();
            assert!(
                diff < 5e-3,
                "compact-vs-legacy row {r} col {c}: legacy={} compact={}",
                legacy_row[c],
                compact_row[c]
            );
        }
    }
}

#[test]
fn q5k_and_q6k_repack_match_direct_dequant() {
    let rows = 3usize;
    let cols = 512usize;
    let sb_count = rows * (cols / 256);

    let mut raw_q5k = Vec::with_capacity(sb_count * 176);
    for sb in 0..sb_count {
        raw_q5k.extend_from_slice(&f32_to_f16_bits(0.008 + (sb as f32) * 0.001).to_le_bytes());
        raw_q5k.extend_from_slice(&f32_to_f16_bits(0.005 + (sb as f32) * 0.001).to_le_bytes());
        for i in 0..12 {
            raw_q5k.push(((sb * 7 + i * 13) % 251) as u8);
        }
        for i in 0..32 {
            raw_q5k.push(((sb * 17 + i * 29) & 0xFF) as u8);
        }
        for i in 0..128 {
            raw_q5k.push(((sb * 31 + i * 11) & 0xFF) as u8);
        }
    }
    let rep5 = repack_q5_k(&raw_q5k, rows, cols).unwrap();
    let rb5 = DType::Q5_K.row_bytes(cols).unwrap();
    let mut dir5 = vec![0.0f32; cols];
    let mut soa5 = vec![0.0f32; cols];
    for r in 0..rows {
        dequantize_q5_k_row(&raw_q5k[r * rb5..(r + 1) * rb5], &mut dir5).unwrap();
        dequantize_repacked_q5_k_row(&rep5, r, &mut soa5).unwrap();
        for c in 0..cols {
            let err = (dir5[c] - soa5[c]).abs();
            assert!(err < 5e-3, "q5_k r={r} c={c} err={err}");
        }
    }

    let mut raw_q6k = Vec::with_capacity(sb_count * 210);
    for sb in 0..sb_count {
        for i in 0..128 {
            raw_q6k.push(((sb * 19 + i * 37) & 0xFF) as u8);
        }
        for i in 0..64 {
            raw_q6k.push(((sb * 23 + i * 41) & 0xFF) as u8);
        }
        for i in 0..16 {
            raw_q6k.push(((((sb * 5 + i * 3) % 63) as i8) - 31) as u8);
        }
        raw_q6k.extend_from_slice(&f32_to_f16_bits(0.012 + (sb as f32) * 0.002).to_le_bytes());
    }
    let rep6 = repack_q6_k(&raw_q6k, rows, cols).unwrap();
    let rb6 = DType::Q6_K.row_bytes(cols).unwrap();
    let mut dir6 = vec![0.0f32; cols];
    let mut soa6 = vec![0.0f32; cols];
    for r in 0..rows {
        dequantize_q6_k_row(&raw_q6k[r * rb6..(r + 1) * rb6], &mut dir6).unwrap();
        dequantize_repacked_q6_k_row(&rep6, r, &mut soa6).unwrap();
        for c in 0..cols {
            let err = (dir6[c] - soa6[c]).abs();
            let tol = 2e-3 * dir6[c].abs() + 2e-3;
            assert!(err <= tol, "q6_k r={r} c={c} err={err} tol={tol}");
        }
    }
}

#[test]
fn q4_0_and_q8_0_roundtrip() {
    let data: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.07).cos() * 1.8).collect();
    let q8 = quantize_q8_0_row(&data).unwrap();
    let mut out8 = vec![0.0f32; 128];
    dequantize_q8_0_row(&q8, &mut out8).unwrap();
    for (a, b) in data.iter().zip(out8.iter()) {
        assert!((a - b).abs() < 0.03, "q8 mismatch {a} vs {b}");
    }
    let rep8 = repack_q8_0(&q8, 1, 128).unwrap();
    assert_eq!(rep8.qs.len(), 32);
    assert_eq!(rep8.scales.len(), 2);

    let q4 = quantize_q4_0_row(&data).unwrap();
    let mut out4 = vec![0.0f32; 128];
    dequantize_q4_0_row(&q4, &mut out4).unwrap();
    let rep4 = repack_q4_0(&q4, 1, 128).unwrap();
    assert_eq!(rep4.qs.len(), 16);
    assert_eq!(rep4.scales.len(), 2);

    let data256: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.051).sin() * 1.4).collect();
    let q5 = quantize_q5_0_row(&data256).unwrap();
    let mut out5 = vec![0.0f32; 256];
    dequantize_q5_0_row(&q5, &mut out5).unwrap();
    for (a, b) in data256.iter().zip(out5.iter()) {
        assert!((a - b).abs() < 0.12, "q5_0 mismatch {a} vs {b}");
    }

    let q6 = quantize_q6_k_row(&data256).unwrap();
    let mut out6 = vec![0.0f32; 256];
    dequantize_q6_k_row(&q6, &mut out6).unwrap();
    for (a, b) in data256.iter().zip(out6.iter()) {
        assert!((a - b).abs() < 0.05, "q6_k mismatch {a} vs {b}");
    }
}

#[test]
fn nvfp4_mxfp4_q3k_q5k_dequantize_exact() {
    // NVFP4: exp=7, man=0 -> 1.0 * 0.5 = 0.5 per KVALUES_FP4
    let mut nv = [0u8; 36];
    let ue4m3_one = 7u8 << 3; // raw=1.0, d=0.5
    nv[..4].fill(ue4m3_one);
    nv[4] = 0x12; // lo=2 (+2*0.5=1.0), hi=1 (+1*0.5=0.5)
    nv[5] = 0x9A; // lo=0xA (-2*0.5=-1.0), hi=9 (-1*0.5=-0.5)
    let mut out_nv = [0.0f32; 64];
    dequantize_row(DType::NVFP4, &nv, &mut out_nv).unwrap();
    assert!((out_nv[0] - 1.0).abs() < 1e-6);
    assert!((out_nv[8] - 0.5).abs() < 1e-6);
    assert!((out_nv[1] + 1.0).abs() < 1e-6);
    assert!((out_nv[9] + 0.5).abs() < 1e-6);

    // MXFP4: e=127 => E8M0=1.0 => d=0.5
    let mut mx = [0u8; 17];
    mx[0] = 127;
    mx[1] = 0xB3; // lo=3 (+3*0.5=1.5), hi=0xB (-3*0.5=-1.5)
    let mut out_mx = [0.0f32; 32];
    dequantize_row(DType::MXFP4, &mx, &mut out_mx).unwrap();
    assert!((out_mx[0] - 1.5).abs() < 1e-6);
    assert!((out_mx[16] + 1.5).abs() < 1e-6);

    // Q3_K: 1 block with d=1.0, scale=33 (+1), hmask=all 1s, q=1 => value=1.0
    let mut q3 = [0u8; 110];
    q3[..32].fill(0xFF);
    q3[32..96].fill(0x55); // every 2-bit pair = 1
    // Set all 16 6-bit scales to 33 (0x21): low 4 bits = 1, high 2 bits = 2
    q3[96..104].fill(0x11);
    q3[104..108].fill(0xAA);
    q3[108..110].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
    let mut out_q3 = [0.0f32; 256];
    dequantize_row(DType::Q3_K, &q3, &mut out_q3).unwrap();
    for &v in &out_q3 {
        assert!((v - 1.0).abs() < 1e-5, "q3_k expected 1.0, got {v}");
    }

    // Q5_K: 1 block with d=1.0, dmin=0.0, all scales=1, qh=all 0xFF, qs=0x22 => 2 + 16 = 18.0
    let mut q5 = [0u8; 176];
    q5[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
    q5[4..8].fill(1); // scales 0..3 = 1
    q5[12..16].fill(1); // low 4 bits of scales 4..7 = 1, mins 4..7 high=0
    q5[16..48].fill(0xFF); // qh bit always set (+16)
    q5[48..176].fill(0x22); // lo=2, hi=2
    let mut out_q5 = [0.0f32; 256];
    dequantize_row(DType::Q5_K, &q5, &mut out_q5).unwrap();
    for &v in &out_q5 {
        assert!((v - 18.0).abs() < 1e-5, "q5_k expected 18.0, got {v}");
    }

    // Q5_0: 1 block with d=1.0, qh=0x0001_0001 (elems 0 and 16 high bit set), qs[0]=0x23 (lo=3, hi=2)
    // elem 0 => (3 | 16) - 16 = 3.0; elem 1 => 0 - 16 = -16.0; elem 16 => (2 | 16) - 16 = 2.0
    assert_eq!(DType::Q5_0.block_size(), 32);
    assert_eq!(DType::Q5_0.block_bytes(), 22);
    let mut q5_0 = [0u8; 22];
    q5_0[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
    q5_0[2..6].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    q5_0[6] = 0x23;
    let mut out_q5_0 = [0.0f32; 32];
    dequantize_row(DType::Q5_0, &q5_0, &mut out_q5_0).unwrap();
    assert!((out_q5_0[0] - 3.0).abs() < 1e-5);
    assert!((out_q5_0[1] - (-16.0)).abs() < 1e-5);
    assert!((out_q5_0[16] - 2.0).abs() < 1e-5);

    // Q5_1: 1 block with d=2.0, m=-1.5, qh=0x0001_0001, qs[0]=0x23 (lo=3, hi=2)
    // elem 0 => (3 | 16)*2 - 1.5 = 36.5; elem 1 => 0*2 - 1.5 = -1.5; elem 16 => (2 | 16)*2 - 1.5 = 34.5
    assert_eq!(DType::Q5_1.block_size(), 32);
    assert_eq!(DType::Q5_1.block_bytes(), 24);
    let mut q5_1 = [0u8; 24];
    q5_1[0..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
    q5_1[2..4].copy_from_slice(&half::f16::from_f32(-1.5).to_le_bytes());
    q5_1[4..8].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    q5_1[8] = 0x23;
    let mut out_q5_1 = [0.0f32; 32];
    dequantize_row(DType::Q5_1, &q5_1, &mut out_q5_1).unwrap();
    assert!((out_q5_1[0] - 36.5).abs() < 1e-5);
    assert!((out_q5_1[1] - (-1.5)).abs() < 1e-5);
    assert!((out_q5_1[16] - 34.5).abs() < 1e-5);

    // Q2_K: 1 block (84B) with d=2.0, dmin=1.0, scales[0]=0x12 (sc=2, m=1 -> dl=4, ml=1),
    // scales[1]=0x23 (sc=3, m=2 -> dl=6, ml=2), qs[0]=0b10_01_11_00 (shift0=0, shift2=3, shift4=1, shift6=2),
    // qs[16]=0b00_10_01_11.
    assert_eq!(DType::Q2_K.block_size(), 256);
    assert_eq!(DType::Q2_K.block_bytes(), 84);
    assert_eq!(DType::from_u32(30).unwrap(), DType::Q2_K);
    let mut q2_k = [0u8; 84];
    q2_k[0] = 0x12; // sub-block 0 (elems 0..16): dl=4, ml=1
    q2_k[1] = 0x23; // sub-block 1 (elems 16..32): dl=6, ml=2
    q2_k[2] = 0x01; // sub-block 2 (elems 32..48): dl=2, ml=0
    q2_k[16] = 0b10_01_11_00; // elem 0 => 0, elem 32 => 3
    q2_k[32] = 0b00_10_01_11; // elem 16 => 3
    q2_k[80..82].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
    q2_k[82..84].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
    let mut out_q2k = [0.0f32; 256];
    dequantize_row(DType::Q2_K, &q2_k, &mut out_q2k).unwrap();
    assert!((out_q2k[0] - (-1.0)).abs() < 1e-5, "q2_k[0]={}", out_q2k[0]);
    assert!(
        (out_q2k[16] - (6.0 * 3.0 - 2.0)).abs() < 1e-5,
        "q2_k[16]={}",
        out_q2k[16]
    );
    assert!(
        (out_q2k[32] - (2.0 * 3.0)).abs() < 1e-5,
        "q2_k[32]={}",
        out_q2k[32]
    );

    // IQ4_XS: 1 block (136B) with d=0.5, sub-block 0 ls=34 (lo=2, hi=2 => dl=1.0),
    // sub-block 1 ls=31 (lo=15, hi=1 => dl=-0.5), qs[0]=0xF0 (lo=0 => -127, hi=15 => 113).
    assert_eq!(DType::IQ4_XS.block_size(), 256);
    assert_eq!(DType::IQ4_XS.block_bytes(), 136);
    assert_eq!(DType::from_u32(31).unwrap(), DType::IQ4_XS);
    let mut iq4_xs = [0u8; 136];
    iq4_xs[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
    // scales_h bits [1:0]=2 (sub 0 hi), [3:2]=1 (sub 1 hi)
    let scales_h: u16 = 2 | (1 << 2);
    iq4_xs[2..4].copy_from_slice(&scales_h.to_le_bytes());
    // scales_l[0]: sub 0 lo=2, sub 1 lo=15
    iq4_xs[4] = 2 | (15 << 4);
    iq4_xs[8] = 0xF0;
    iq4_xs[24] = 0x78; // sub 1: lo=8 => 1, hi=7 => -10
    let mut out_iq4xs = [0.0f32; 256];
    dequantize_row(DType::IQ4_XS, &iq4_xs, &mut out_iq4xs).unwrap();
    assert!(
        (out_iq4xs[0] - (-127.0)).abs() < 1e-5,
        "iq4_xs[0]={}",
        out_iq4xs[0]
    );
    assert!(
        (out_iq4xs[16] - 113.0).abs() < 1e-5,
        "iq4_xs[16]={}",
        out_iq4xs[16]
    );
    assert!(
        (out_iq4xs[32] - (-0.5)).abs() < 1e-5,
        "iq4_xs[32]={}",
        out_iq4xs[32]
    );
    assert!(
        (out_iq4xs[48] - 5.0).abs() < 1e-5,
        "iq4_xs[48]={}",
        out_iq4xs[48]
    );
}

#[test]
fn dubu_shard_roundtrip() {
    let dir = std::env::temp_dir();
    let path = dir.join("dubu_core_test_shard.dubu");
    let meta = serde_json::json!({"max_position_embeddings": 1048576});
    let mut writer =
        ShardWriter::create(&path, "minimax-m3", 0, 2, "tp", "m31-maxctx", meta).unwrap();
    let w: Vec<f32> = (0..256).map(|i| (i as f32 * 0.03).sin()).collect();
    let rep = quantize_u3_sliced(&w, 4, 64).unwrap();
    writer
        .add_tensor(
            "blk.3.ffn_gate_exps.weight",
            DType::DQ3,
            vec![4, 64],
            rep.padded_rows,
            Some(0),
            &[
                ("plane_b2", bytemuck::cast_slice(&rep.plane_b2)),
                ("plane_b1", bytemuck::cast_slice(&rep.plane_b1)),
                ("scales", bytemuck::cast_slice(&rep.scales)),
            ],
        )
        .unwrap();
    writer.finish().unwrap();

    assert!(ShardFile::is_shard_file(&path));
    let reader = ShardFile::open(&path).unwrap();
    assert_eq!(reader.header.arch, "minimax-m3");
    assert_eq!(reader.header.rank, 0);
    assert_eq!(reader.header.world_size, 2);
    let entry = reader.tensor("blk.3.ffn_gate_exps.weight").unwrap();
    assert_eq!(entry.dtype, DType::DQ3);
    assert_eq!(entry.shard_axis, Some(0));
    assert_eq!(
        reader.plane_u32_vec(entry, "plane_b2").unwrap(),
        rep.plane_b2
    );
    assert_eq!(
        reader.plane_u32_vec(entry, "plane_b1").unwrap(),
        rep.plane_b1
    );
    assert_eq!(reader.plane_u32_vec(entry, "scales").unwrap(), rep.scales);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn f8_e4m3_dequantize_exact() {
    let bytes = [0x00u8, 0x38, 0x7e, 0xfe, 0x01, 0x7f];
    let mut out = [0.0f32; 6];
    dequantize_row(DType::F8_E4M3, &bytes, &mut out).unwrap();
    assert_eq!(out[0], 0.0);
    assert_eq!(out[1], 1.0);
    assert_eq!(out[2], 448.0);
    assert_eq!(out[3], -448.0);
    assert!((out[4] - (1.0f32 / 512.0f32)).abs() < 1e-8);
    assert!(out[5].is_nan());
}

#[test]
fn profile_detection_comprehensive_device_matrix() {
    let gorgon = DeviceProfile::detect(
        "AMD Radeon 8060S Graphics (Gorgon Halo gfx1152)",
        "rocm-hip",
        32,
        65536,
        true,
        true,
    );
    assert_eq!(gorgon.family, TargetFamily::AmdRdnaUma);
    assert!(gorgon.unified_memory);
    assert!(gorgon.estimated_bandwidth_gbs >= 300.0);
    assert!(gorgon.estimated_tflops_fp16 >= 60.0);
    assert_eq!(gorgon.last_level_cache_bytes, 32 * 1024 * 1024);
    assert!(gorgon.is_high_throughput_gpu());

    let m5_ultra = DeviceProfile::detect("Apple M5 Ultra", "metal-native", 32, 32768, true, true);
    assert_eq!(m5_ultra.family, TargetFamily::AppleSilicon);
    assert!(m5_ultra.unified_memory);
    assert!((m5_ultra.estimated_bandwidth_gbs - 1200.0).abs() < 1e-6);
    assert!(m5_ultra.estimated_tflops_fp16 >= 200.0);
    assert_eq!(m5_ultra.preferred_gemv_cube_dim(4096), 128);

    let tesla_m4 = DeviceProfile::detect("NVIDIA Tesla M4", "wgpu-vulkan", 32, 49152, true, true);
    assert_eq!(tesla_m4.family, TargetFamily::NvidiaGpu);
    assert!(!tesla_m4.unified_memory);

    let gb10 = DeviceProfile::detect("NVIDIA GB10", "cuda", 32, 49152, true, true);
    assert_eq!(gb10.family, TargetFamily::NvidiaGpu);
    assert!(gb10.unified_memory);
    assert!((gb10.estimated_bandwidth_gbs - 273.0).abs() < 1e-6);
    assert!(gb10.estimated_tflops_fp16 >= 200.0);

    let intel_lnl = DeviceProfile::detect(
        "Intel(R) Arc(TM) 140V GPU (Lunar Lake)",
        "wgpu-vulkan",
        16,
        32768,
        true,
        true,
    );
    assert_eq!(intel_lnl.family, TargetFamily::IntelGpu);
    assert!(intel_lnl.unified_memory);
    assert_eq!(intel_lnl.plane_dim, 16);

    let intel_ptl = DeviceProfile::detect(
        "Intel(R) Arc(TM) Graphics (Panther Lake)",
        "wgpu-vulkan",
        16,
        65536,
        true,
        true,
    );
    assert_eq!(intel_ptl.family, TargetFamily::IntelGpu);
    assert!(intel_ptl.unified_memory);
    assert_eq!(intel_ptl.last_level_cache_bytes, 16 * 1024 * 1024);
    assert_eq!(
        intel_ptl.safe_max_prefill_batch(46 * 1024 * 1024 * 1024, true),
        512
    );
    assert_eq!(
        intel_ptl.safe_max_prefill_batch(24 * 1024 * 1024 * 1024, true),
        128
    );
    let intel_no_cmma = DeviceProfile::detect(
        "Intel(R) UHD Graphics",
        "wgpu-vulkan",
        16,
        32768,
        false,
        true,
    );
    assert_eq!(
        intel_no_cmma.safe_max_prefill_batch(46 * 1024 * 1024 * 1024, false),
        128
    );

    let adreno_x2 = DeviceProfile::detect(
        "Qualcomm(R) Adreno(TM) X2-90 GPU",
        "wgpu",
        64,
        32768,
        false,
        true,
    );
    assert_eq!(adreno_x2.family, TargetFamily::QualcommAdreno);
    assert_eq!(adreno_x2.last_level_cache_bytes, 21 * 1024 * 1024);

    let intel_b580 = DeviceProfile::detect(
        "Intel(R) Arc(TM) B580 Graphics",
        "wgpu-vulkan",
        16,
        32768,
        true,
        true,
    );
    assert_eq!(intel_b580.family, TargetFamily::IntelGpu);
    assert!(!intel_b580.unified_memory);
    assert_eq!(intel_b580.last_level_cache_bytes, 18 * 1024 * 1024);

    let rdna4 = DeviceProfile::detect("AMD Radeon RX 9070 XT", "rocm-hip", 32, 65536, true, true);
    assert_eq!(rdna4.family, TargetFamily::AmdDiscrete);
    assert!(!rdna4.unified_memory);

    let mali = DeviceProfile::detect("ARM Immortalis-G720", "wgpu-vulkan", 16, 32768, false, true);
    assert_eq!(mali.family, TargetFamily::ArmMali);
    assert!(mali.unified_memory);

    let cpu = DeviceProfile::detect("CPU", "cpu", 1, 16384, false, false);
    assert_eq!(cpu.family, TargetFamily::Cpu);
    assert!(!cpu.unified_memory);
}

#[test]
fn memory_budget_and_stack_tiers_64g_192g_512g() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let gorgon = DeviceProfile::detect(
        "AMD Gorgon Halo (gfx1152)",
        "rocm-hip",
        32,
        65536,
        true,
        true,
    );
    let no_npu = NpuCapability::unavailable("none");

    let cfg_64 = DubuConfig::for_hardware(&gorgon, &no_npu, 64 * GIB, 16);
    assert_eq!(cfg_64.engine.ctx, 12288);
    assert_eq!(cfg_64.engine.max_batch, 1024);

    let cfg_192 = DubuConfig::for_hardware(&gorgon, &no_npu, 192 * GIB, 16);
    assert_eq!(cfg_192.engine.ctx, 32768);
    assert_eq!(cfg_192.engine.max_batch, 2048);
    assert_eq!(cfg_192.server.max_loaded_models, 6);

    let m5_ultra = DeviceProfile::detect("Apple M5 Ultra", "metal-native", 32, 32768, true, true);
    let b_512 = MemoryBudget::for_system(512 * GIB);
    assert!(b_512.allocatable_bytes() >= 496 * GIB);
    let cfg_512 = DubuConfig::for_hardware(&m5_ultra, &no_npu, 512 * GIB, 32);
    assert_eq!(cfg_512.engine.ctx, 32768);
    assert_eq!(cfg_512.engine.max_batch, 2048);
}

#[test]
fn hardware_calibration_roundtrip_and_apply() {
    let dir = std::env::temp_dir().join("dubu_hw_cal_test");
    let path = dir.join(format!(
        "{}.json",
        HardwareCalibration::sanitized_fingerprint("spirv/test:123")
    ));
    let cal = HardwareCalibration {
        schema_version: HardwareCalibration::CURRENT_SCHEMA_VERSION,
        fingerprint: "spirv/test:123".into(),
        adapter_name: "Test GPU".into(),
        measured_stream_read_gbs: 295.5,
        measured_stream_copy_gbs: 280.1,
        dense_gemv_max_batch: Some(12),
        q4k_ksplit: Some(2),
        kv_row_pad_bytes: Some(128),
        ..HardwareCalibration::default()
    };
    cal.save_to_path(&path).unwrap();
    let loaded = HardwareCalibration::load_from_path(&path).unwrap();
    assert_eq!(loaded, cal);

    let mut prof = DeviceProfile::detect("Test GPU", "wgpu", 32, 32768, false, true);
    prof.apply_calibration(&loaded);
    assert!((prof.estimated_bandwidth_gbs - 295.5).abs() < 1e-6);
    assert_eq!(prof.dense_gemv_max_batch, 12);
    assert_eq!(prof.q4k_ksplit, 2);
    assert_eq!(prof.kv_row_pad_bytes, 128);
    let _ = std::fs::remove_dir_all(&dir);
}
