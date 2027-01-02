use super::*;

#[test]
fn bf16_and_ue5m3_roundtrips() {
    for &v in &[
        0.0f32, 0.0001, 0.0025, 0.037, 0.5, 1.0, 2.345, 128.5, 2500.0,
    ] {
        let bf = bf16_bits_to_f32(f32_to_bf16_bits(v));
        if v == 0.0 {
            assert_eq!(bf, 0.0);
        } else {
            assert!((bf - v).abs() / v < 0.01, "bf16 err for {v}: {bf}");
        }

        let ue = ue5m3_to_f32(f32_to_ue5m3(v));
        if v == 0.0 {
            assert_eq!(ue, 0.0);
        } else {
            assert!((ue - v).abs() / v < 0.13, "ue5m3 err for {v}: {ue}");
        }
    }
}

#[test]
fn fwht_is_orthogonal_and_self_inverse() {
    let x: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.37).sin() * 2.1).collect();
    let w: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.19).cos() * 1.4).collect();
    let dot_orig: f32 = x.iter().zip(w.iter()).map(|(a, b)| a * b).sum();

    let mut hx = x.clone();
    let mut hw = w.clone();
    fwht_block32_inplace(&mut hx);
    fwht_block32_inplace(&mut hw);
    let dot_rot: f32 = hx.iter().zip(hw.iter()).map(|(a, b)| a * b).sum();
    assert!((dot_orig - dot_rot).abs() < 1e-4, "{dot_orig} vs {dot_rot}");

    fwht_block32_inplace(&mut hx);
    for (a, b) in x.iter().zip(hx.iter()) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
}

#[test]
fn uprog24_and_kv_q4_h_roundtrip_and_imatrix() {
    let rows = 8;
    let cols = 256;
    let mut w = Vec::with_capacity(rows * cols);
    for i in 0..(rows * cols) {
        let base = ((i as f32) * 0.0173).sin() * 0.04 + ((i as f32) * 0.041).cos() * 0.02;
        // Inject occasional outliers
        w.push(if i % 97 == 11 { base * 10.0 } else { base });
    }
    let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.031).sin()).collect();

    let check_fmt = |name: &str, rec: &[f32], min_cos: f64| {
        let m = evaluate_quant_quality(&w, rec, &x, rows, cols);
        assert!(
            m.output_cosine_sim >= min_cos,
            "{name} cos={} < {min_cos} (sqnr={:.2} dB)",
            m.output_cosine_sim,
            m.weight_sqnr_db
        );
    };
    let mut rec = vec![0.0f32; rows * cols];
    let up = quantize_uprog24(&w, rows, cols).unwrap();
    for r in 0..rows {
        dequantize_uprog24_row(&up, r, &mut rec[r * cols..(r + 1) * cols], false).unwrap();
    }
    check_fmt("uprog24_full", &rec, 0.985);
    for r in 0..rows {
        dequantize_uprog24_row(&up, r, &mut rec[r * cols..(r + 1) * cols], true).unwrap();
    }
    check_fmt("uprog24_draft", &rec, 0.90);

    let mut w_imp = vec![0.0f32; rows * cols];
    let mut imp_up = vec![1.0f32; cols];
    for r in 0..rows {
        for c in 0..cols {
            let spike = if c == 3 { 8.0 } else { 0.05 };
            w_imp[r * cols + c] = spike * (((r * 13 + c * 7) % 19) as f32 - 9.0) * 0.12;
        }
    }
    imp_up[3] = 1000.0;
    let up_unw = quantize_uprog24_with_imatrix(&w_imp, rows, cols, None).unwrap();
    let up_im = quantize_uprog24_with_imatrix(&w_imp, rows, cols, Some(&imp_up)).unwrap();
    let im_mse = |q: &RepackedUProg24| -> f32 {
        let mut sum = 0.0f32;
        let mut row_rec = vec![0.0f32; cols];
        for r in 0..rows {
            dequantize_uprog24_row(q, r, &mut row_rec, false).unwrap();
            for c in 0..cols {
                let d = row_rec[c] - w_imp[r * cols + c];
                sum += imp_up[c] * d * d;
            }
        }
        sum
    };
    assert!(
        im_mse(&up_im) <= im_mse(&up_unw),
        "imatrix-aware uprog24 MSE ({}) should be <= uniform ({})",
        im_mse(&up_im),
        im_mse(&up_unw)
    );

    // KV Q4_H test on 128-dim head
    let kv_src: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.11).sin() * 1.5).collect();
    let kv_q = quantize_kv_q4_h_row(&kv_src).unwrap();
    assert_eq!(kv_q.len(), 17);
    let mut kv_rec = vec![0.0f32; 128];
    dequantize_kv_q4_h_row(&kv_q, &mut kv_rec).unwrap();
    let dot_ref: f32 = kv_src.iter().map(|v| v * v).sum();
    let dot_err: f32 = kv_src
        .iter()
        .zip(kv_rec.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    assert!(dot_err / dot_ref < 0.02);
}

#[test]
fn fwht_imatrix_coordinate_descent_reduces_weighted_mse() {
    let rows = 4;
    let cols = 64;
    let mut w = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let v = (((r * 29 + c * 17) % 37) as f32 - 18.0) * 0.04;
            w[r * cols + c] = if c % 16 == 3 { v * 4.0 } else { v };
        }
    }
    let mut imp = vec![1.0f32; cols];
    imp[3] = 2500.0;
    imp[35] = 2500.0;

    let weighted_mse = |rec: &[f32]| -> f64 {
        let mut sum = 0.0f64;
        for r in 0..rows {
            for c in 0..cols {
                let d = (rec[r * cols + c] - w[r * cols + c]) as f64;
                sum += (imp[c] as f64) * d * d;
            }
        }
        sum
    };

    // U_PROG24
    let up_unw = quantize_uprog24_with_imatrix(&w, rows, cols, None).unwrap();
    let up_im = quantize_uprog24_with_imatrix(&w, rows, cols, Some(&imp)).unwrap();
    let mut rec_unw = vec![0.0f32; rows * cols];
    let mut rec_im = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_uprog24_row(&up_unw, r, &mut rec_unw[r * cols..(r + 1) * cols], false).unwrap();
        dequantize_uprog24_row(&up_im, r, &mut rec_im[r * cols..(r + 1) * cols], false).unwrap();
    }
    assert!(
        weighted_mse(&rec_im) < weighted_mse(&rec_unw),
        "uprog24 imatrix MSE {} >= unw {}",
        weighted_mse(&rec_im),
        weighted_mse(&rec_unw)
    );
}

#[test]
fn canonical_ladder_roundtrips_and_prefix_consistency() {
    let rows = 8usize;
    let cols = 256usize;
    let mut w = Vec::with_capacity(rows * cols);
    for i in 0..(rows * cols) {
        let base = ((i as f32) * 0.0173).sin() * 0.04 + ((i as f32) * 0.041).cos() * 0.02;
        w.push(if i % 97 == 11 { base * 10.0 } else { base });
    }
    let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.031).sin()).collect();
    let mut rec = vec![0.0f32; rows * cols];

    // U2_I8 (2.25 bpw) & U2_I8_64 (2.125 bpw)
    let u2 = quantize_u2_i8(&w, rows, cols).unwrap();
    assert!((u2.bits_per_weight() - 2.25).abs() < 1e-6);
    for r in 0..rows {
        dequantize_u2_i8_row(&u2, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
    }
    let m_u2 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
    assert!(
        m_u2.output_cosine_sim >= 0.90,
        "u2_i8 cos={}",
        m_u2.output_cosine_sim
    );

    let u2_64 = quantize_u2_i8_64(&w, rows, cols).unwrap();
    assert!((u2_64.bits_per_weight() - 2.125).abs() < 1e-6);
    for r in 0..rows {
        dequantize_u2_i8_64_row(&u2_64, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
    }
    let m_u2_64 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
    assert!(
        m_u2_64.output_cosine_sim >= 0.89,
        "u2_i8_64 cos={}",
        m_u2_64.output_cosine_sim
    );

    // U3_SLICED (3.25 bpw full & 2-bit prefix)
    let u3 = quantize_u3_sliced(&w, rows, cols).unwrap();
    assert!((u3.bits_per_weight() - 3.25).abs() < 1e-6);
    for r in 0..rows {
        dequantize_u3_sliced_row(&u3, r, &mut rec[r * cols..(r + 1) * cols], false).unwrap();
    }
    let m_u3 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
    assert!(
        m_u3.output_cosine_sim >= 0.97,
        "u3_sliced full cos={}",
        m_u3.output_cosine_sim
    );
    for r in 0..rows {
        dequantize_u3_sliced_row(&u3, r, &mut rec[r * cols..(r + 1) * cols], true).unwrap();
    }
    let m_u3_p2 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
    assert!(
        m_u3_p2.output_cosine_sim >= 0.88,
        "u3_sliced 2b prefix cos={}",
        m_u3_p2.output_cosine_sim
    );

    // U_SPQ3_LDLQ
    let spq = quantize_uspq3_ldlq(&w, rows, cols).unwrap();
    for r in 0..rows {
        dequantize_uspq3_ldlq_row(&spq, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
    }
    let m_spq = evaluate_quant_quality(&w, &rec, &x, rows, cols);
    assert!(
        m_spq.weight_sqnr_db > m_u3.weight_sqnr_db,
        "uspq3_ldlq SQNR {} <= u3_sliced {}",
        m_spq.weight_sqnr_db,
        m_u3.weight_sqnr_db
    );

    // U_RES24 (4.50 bpw full & 2.25 bpw draft)
    let res24 = quantize_ures24(&w, rows, cols).unwrap();
    assert!((res24.full_bits_per_weight() - 4.50).abs() < 1e-6);
    assert!((res24.draft_bits_per_weight() - 2.25).abs() < 1e-6);
    for r in 0..rows {
        dequantize_ures24_row(&res24, r, &mut rec[r * cols..(r + 1) * cols], true).unwrap();
    }
    let m_res_d = evaluate_quant_quality(&w, &rec, &x, rows, cols);
    assert!(m_res_d.output_cosine_sim >= 0.90);
    for r in 0..rows {
        dequantize_ures24_row(&res24, r, &mut rec[r * cols..(r + 1) * cols], false).unwrap();
    }
    let m_res_f = evaluate_quant_quality(&w, &rec, &x, rows, cols);
    assert!(
        m_res_f.weight_sqnr_db >= 19.0,
        "ures24 full SQNR {}",
        m_res_f.weight_sqnr_db
    );

    // U_PROG45 (5.25 bpw full & 4-bit prefix)
    let p45 = quantize_uprog45(&w, rows, cols).unwrap();
    assert!((p45.bits_per_weight() - 5.25).abs() < 1e-6);
    for r in 0..rows {
        dequantize_uprog45_row(&p45, r, &mut rec[r * cols..(r + 1) * cols], true).unwrap();
    }
    let m_p45_4 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
    assert!(
        m_p45_4.output_cosine_sim >= 0.995,
        "uprog45 4b cos {}",
        m_p45_4.output_cosine_sim
    );
    for r in 0..rows {
        dequantize_uprog45_row(&p45, r, &mut rec[r * cols..(r + 1) * cols], false).unwrap();
    }
    let m_p45_5 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
    assert!(
        m_p45_5.output_cosine_sim >= 0.998,
        "uprog45 5b cos {}",
        m_p45_5.output_cosine_sim
    );
    assert!(m_p45_5.weight_sqnr_db > m_p45_4.weight_sqnr_db + 5.0);

    // U_PROG46 (6.25 bpw -> 4b, 5b, 6b views)
    let p46 = quantize_uprog46(&w, rows, cols).unwrap();
    assert!((p46.bits_per_weight() - 6.25).abs() < 1e-6);
    let mut prev_sqnr = 0.0f64;
    for (bits, min_cos) in [(4u8, 0.995), (5u8, 0.998), (6u8, 0.999)] {
        for r in 0..rows {
            dequantize_uprog46_row(&p46, r, &mut rec[r * cols..(r + 1) * cols], bits).unwrap();
        }
        let m = evaluate_quant_quality(&w, &rec, &x, rows, cols);
        assert!(
            m.output_cosine_sim >= min_cos,
            "uprog46 {bits}b cos {} < {min_cos}",
            m.output_cosine_sim
        );
        assert!(
            m.weight_sqnr_db > prev_sqnr,
            "uprog46 {bits}b SQNR non-monotonic"
        );
        prev_sqnr = m.weight_sqnr_db;
    }

    // Verify Gaussian SQNR ladder matches theoretical bounds on normal weights
    let mut rng = 0x517CC1B727220A95u64;
    let mut next_u01 = || -> f32 {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 40) as f32) + 0.5) / 16_777_216.0f32
    };
    let mut wg = vec![0.0f32; rows * cols];
    for chunk in wg.as_chunks_mut::<2>().0 {
        let u1 = next_u01().clamp(1e-6, 1.0 - 1e-6);
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt() * 0.02;
        let th = std::f32::consts::TAU * u2;
        chunk[0] = r * th.cos();
        chunk[1] = r * th.sin();
    }
    let g45 = quantize_uprog45(&wg, rows, cols).unwrap();
    for r in 0..rows {
        dequantize_uprog45_row(&g45, r, &mut rec[r * cols..(r + 1) * cols], false).unwrap();
    }
    let mg45 = evaluate_quant_quality(&wg, &rec, &x, rows, cols);
    assert!(
        mg45.weight_sqnr_db >= 25.0,
        "gaussian uprog45 SQNR {}",
        mg45.weight_sqnr_db
    );

    let g46 = quantize_uprog46(&wg, rows, cols).unwrap();
    for r in 0..rows {
        dequantize_uprog46_row(&g46, r, &mut rec[r * cols..(r + 1) * cols], 6).unwrap();
    }
    let mg46 = evaluate_quant_quality(&wg, &rec, &x, rows, cols);
    assert!(
        mg46.weight_sqnr_db >= 31.0,
        "gaussian uprog46 SQNR {}",
        mg46.weight_sqnr_db
    );

    // U8_H (8.25 bpw) on Gaussian & outlier weights
    let g8h = quantize_u8_h(&wg, rows, cols).unwrap();
    for r in 0..rows {
        dequantize_u8_h_row(&g8h, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
    }
    let mg8 = evaluate_quant_quality(&wg, &rec, &x, rows, cols);
    assert!(
        mg8.weight_sqnr_db >= 39.0,
        "gaussian u8_h SQNR {}",
        mg8.weight_sqnr_db
    );

    let u8h = quantize_u8_h(&w, rows, cols).unwrap();
    assert!((u8h.bits_per_weight() - 8.25).abs() < 1e-6);
    for r in 0..rows {
        dequantize_u8_h_row(&u8h, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
    }
    let m_u8 = evaluate_quant_quality(&w, &rec, &x, rows, cols);
    assert!(
        m_u8.weight_sqnr_db >= 34.0,
        "u8_h SQNR {}",
        m_u8.weight_sqnr_db
    );
    assert!(
        m_u8.output_cosine_sim >= 0.9998,
        "u8_h cos {}",
        m_u8.output_cosine_sim
    );

    // KV_Q3_H and KV_Q2_H on realistic pseudo-normal 128-dim KV activations
    let kv_src = &wg[..128];
    let kv3 = quantize_kv_q3_h_row(kv_src).unwrap();
    assert_eq!(kv3.len(), 13);
    let mut kv3_rec = vec![0.0f32; 128];
    dequantize_kv_q3_h_row(&kv3, &mut kv3_rec).unwrap();
    let ref_e: f32 = kv_src.iter().map(|v| v * v).sum();
    let err3: f32 = kv_src
        .iter()
        .zip(kv3_rec.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    assert!(err3 / ref_e < 0.05, "kv_q3_h rel err {}", err3 / ref_e);

    let kv2 = quantize_kv_q2_h_row(kv_src).unwrap();
    assert_eq!(kv2.len(), 9);
    let mut kv2_rec = vec![0.0f32; 128];
    dequantize_kv_q2_h_row(&kv2, &mut kv2_rec).unwrap();
    let err2: f32 = kv_src
        .iter()
        .zip(kv2_rec.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    assert!(err2 / ref_e < 0.16, "kv_q2_h rel err {}", err2 / ref_e);
}

#[test]
fn ue5m3_checked_and_range_audit_detect_boundaries() {
    assert_eq!(UE5M3_MIN_NORMAL, 2.0f32.powi(-16));
    assert_eq!(UE5M3_MAX_VAL, 30720.0);

    // Zero and normal values.
    assert_eq!(f32_to_ue5m3_checked(0.0), (0, Ue5m3Clamp::InRange));
    assert_eq!(
        f32_to_ue5m3_checked(1.0),
        (f32_to_ue5m3(1.0), Ue5m3Clamp::InRange)
    );
    assert_eq!(
        f32_to_ue5m3_checked(UE5M3_MAX_VAL),
        (0xFF, Ue5m3Clamp::InRange)
    );

    // Underflow, max clamp, and non-finite inputs.
    assert_eq!(f32_to_ue5m3_checked(1e-7), (0, Ue5m3Clamp::UnderflowZero));
    assert_eq!(
        f32_to_ue5m3_checked(50_000.0),
        (0xFF, Ue5m3Clamp::ClampedMax)
    );
    assert_eq!(f32_to_ue5m3_checked(f32::NAN), (0, Ue5m3Clamp::NonFinite));
    assert_eq!(
        f32_to_ue5m3_checked(f32::INFINITY),
        (0, Ue5m3Clamp::NonFinite)
    );
    assert_eq!(
        f32_to_ue5m3_checked(f32::NEG_INFINITY),
        (0, Ue5m3Clamp::NonFinite)
    );

    // Matrix audit across 4 blocks of 32: normal, underflow, clamped max, non-finite.
    let mut w = vec![0.0f32; 4 * 32];
    w[0] = 2.5;
    w[32] = 1e-7;
    w[64] = 50_000.0;
    w[96] = f32::NAN;
    let stats = audit_rowquad_ue5m3_scales(&w, 1, 128, 32);
    assert_eq!(stats.total_blocks, 4);
    assert_eq!(stats.underflow_zero_count, 1);
    assert_eq!(stats.clamped_max_count, 1);
    assert_eq!(stats.non_finite_count, 1);
    assert!((stats.min_nonzero_scale - 1e-7).abs() < 1e-12);
    assert_eq!(stats.max_scale, 50_000.0);
}
