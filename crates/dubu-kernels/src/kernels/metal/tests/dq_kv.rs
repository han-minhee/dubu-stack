use crate::kernels::backend::{BackendPreference, Device};
use crate::kernels::metal::policy::METAL_MAX_THREADGROUP_BYTES;
use crate::kernels::{metal, quant};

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

    let p3 = dubu_core::core::quantize_u3_sliced(&w, rows, cols).unwrap();
    let gb2 = dev.create_u32(&p3.plane_b2);
    let gb1 = dev.create_u32(&p3.plane_b1);
    let gsc3 = dev.create_u32(&p3.scales);
    let p3x = dubu_core::core::quantize_uspq3_ldlq(&w, rows, cols).unwrap();
    let gb2x = dev.create_u32(&p3x.dense.plane_b2);
    let gb1x = dev.create_u32(&p3x.dense.plane_b1);
    let gsc3x = dev.create_u32(&p3x.dense.scales);
    let goutl = dev.create_u32(&p3x.outliers);
    let p5 = dubu_core::core::quantize_uprog45(&w, rows, cols).unwrap();
    let g5b4 = dev.create_u32(&p5.plane_b4);
    let g5b1 = dev.create_u32(&p5.plane_b1);
    let g5sc = dev.create_u32(&p5.scales);
    let p6 = dubu_core::core::quantize_uprog46(&w, rows, cols).unwrap();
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
                dubu_core::core::dequantize_u3_sliced_row(&p3, r, &mut deq_row, prefix_2bit)
                    .unwrap();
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
            dubu_core::core::dequantize_uspq3_ldlq_row(&p3x, r, &mut deq_row).unwrap();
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
                dubu_core::core::dequantize_uprog45_row(&p5, r, &mut deq_row, prefix_4bit).unwrap();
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
                dubu_core::core::dequantize_uprog46_row(&p6, r, &mut deq_row, pb).unwrap();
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
    use dubu_core::core::KvDType;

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
