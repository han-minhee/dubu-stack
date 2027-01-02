use super::*;
use crate::core::rowquad::{
    dequantize_u2_i8_row, dequantize_u3_sliced_row, quantize_u2_i8_with_imatrix,
    quantize_u3_sliced_with_imatrix,
};

#[test]
fn block_ldlq_beats_diagonal_imatrix_on_correlated_hessian() {
    let rows = 8;
    let cols = 128;
    let n_tokens = 256;

    // Build correlated activations: strong cross-block & intra-block feature correlation
    let mut x = vec![0.0f32; n_tokens * cols];
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_n = || -> f32 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 40) as f32) / 16_777_216.0f32) - 0.5
    };
    for t in 0..n_tokens {
        let f0 = next_n() * 4.0;
        let f1 = next_n() * 4.0;
        for c in 0..cols {
            let corr = if c % 4 == 0 {
                f0
            } else if c % 4 == 1 {
                0.92 * f0 + 0.1 * f1
            } else {
                0.5 * f1 + next_n() * 0.4
            };
            x[t * cols + c] = corr;
        }
    }

    let mut h = HessianMatrix::zeros(cols);
    h.accumulate_activations(&x, n_tokens).unwrap();
    let h_rot = h.rotate_fwht32().unwrap();
    let diag: Vec<f32> = (0..cols)
        .map(|c| (h.data[c * cols + c] / h.token_count) as f32)
        .collect();

    let mut w = vec![0.0f32; rows * cols];
    for (i, w_slot) in w.iter_mut().enumerate().take(rows * cols) {
        *w_slot = ((i as f32) * 0.13).sin() * 0.25 + ((i as f32) * 0.07).cos() * 0.12;
    }

    // Compare U2_I8 (2.25 bpw) & U3_SLICED (3.25 bpw): BlockLDLQ vs diagonal imatrix
    let h_norm = h.normalized();
    let q2_diag = quantize_u2_i8_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
    let q2_ldlq = quantize_u2_i8_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
    let mut rec_diag = vec![0.0f32; rows * cols];
    let mut rec_ldlq = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_u2_i8_row(&q2_diag, r, &mut rec_diag[r * cols..(r + 1) * cols]).unwrap();
        dequantize_u2_i8_row(&q2_ldlq, r, &mut rec_ldlq[r * cols..(r + 1) * cols]).unwrap();
    }
    let d2_diag = h_norm.normalized_trace_distortion(&w, &rec_diag, rows);
    let d2_ldlq = h_norm.normalized_trace_distortion(&w, &rec_ldlq, rows);
    assert!(
        d2_ldlq < d2_diag,
        "U2_I8 BlockLDLQ distortion ({d2_ldlq:.6}) must be < diagonal imatrix ({d2_diag:.6})"
    );

    let q3_diag = quantize_u3_sliced_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
    let q3_ldlq = quantize_u3_sliced_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
    for r in 0..rows {
        dequantize_u3_sliced_row(&q3_diag, r, &mut rec_diag[r * cols..(r + 1) * cols], false)
            .unwrap();
        dequantize_u3_sliced_row(&q3_ldlq, r, &mut rec_ldlq[r * cols..(r + 1) * cols], false)
            .unwrap();
    }
    let d3_diag = h_norm.normalized_trace_distortion(&w, &rec_diag, rows);
    let d3_ldlq = h_norm.normalized_trace_distortion(&w, &rec_ldlq, rows);
    assert!(
        d3_ldlq < d3_diag,
        "U3_SLICED BlockLDLQ distortion ({d3_ldlq:.6}) must be < diagonal imatrix ({d3_diag:.6})"
    );
}

#[test]
fn rare_cold_moe_expert_hessian_damping_handles_rank_deficiency() {
    let cols = 64;
    let mut mean_h = HessianMatrix::zeros(cols);
    let x_mean = vec![1.0f32; 200 * cols];
    mean_h.accumulate_activations(&x_mean, 200).unwrap();

    // Cold expert saw only 3 tokens -> rank 3 < 64
    let mut cold_h = HessianMatrix::zeros(cols);
    let mut x_cold = vec![0.0f32; 3 * cols];
    for t in 0..3 {
        x_cold[t * cols + t] = 5.0;
    }
    cold_h.accumulate_activations(&x_cold, 3).unwrap();
    let damped = cold_h.damp_moe_expert(Some(&mean_h), 0.05);
    let rot = damped.rotate_fwht32().unwrap();
    let ldl = rot.factor_upper_ldl().unwrap();
    assert!(ldl.d.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(ldl.u.iter().all(|v| v.is_finite()));
}

#[test]
fn fast_block32_diag_ldlq_matches_full_diagonal_hessian() {
    let rows = 8;
    let cols = 128;
    let mut w = vec![0.0f32; rows * cols];
    for (i, slot) in w.iter_mut().enumerate() {
        *slot = ((i as f32) * 0.19).sin() * 0.3 + ((i as f32) * 0.07).cos() * 0.1;
    }
    let diag: Vec<f32> = (0..cols).map(|c| 1.0 + ((c % 32) as f32) * 0.25).collect();
    let h_rot = HessianMatrix::from_diagonal(&diag, 64.0)
        .rotate_fwht32()
        .unwrap();

    let full = quantize_u3_sliced_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
    let fast = quantize_u3_sliced_block32_diag_ldlq(&w, rows, cols, Some(&diag), true).unwrap();
    let h_diag = HessianMatrix::from_diagonal(&diag, 64.0).normalized();
    let mut rec_full = vec![0.0f32; rows * cols];
    let mut rec_fast = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_u3_sliced_row(&full, r, &mut rec_full[r * cols..(r + 1) * cols], false).unwrap();
        dequantize_u3_sliced_row(&fast, r, &mut rec_fast[r * cols..(r + 1) * cols], false).unwrap();
    }
    let d_full = h_diag.normalized_trace_distortion(&w, &rec_full, rows);
    let d_fast = h_diag.normalized_trace_distortion(&w, &rec_fast, rows);
    assert!(
        (d_full - d_fast).abs() < 1e-3,
        "fast block32 diag LDLQ distortion {d_fast:.6} drifted from full diagonal {d_full:.6}"
    );
}

#[test]
fn hessian_archive_roundtrip_and_auto_rotation() {
    let cols = 64;
    let mut h = HessianMatrix::zeros(cols);
    let mut x = vec![0.0f32; 48 * cols];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i as f32) * 0.17).sin() + if i % 7 == 0 { 1.5 } else { 0.0 };
    }
    h.accumulate_activations(&x, 48).unwrap();
    let expected_rot = h.rotate_fwht32().unwrap();

    let mut archive = HessianArchive::new();
    archive.insert("blk.0.attn_q.weight", &h, false).unwrap();
    archive
        .insert("blk.0.attn_k.weight", &expected_rot, true)
        .unwrap();

    let tmp = std::env::temp_dir().join(format!(
        "dubu_hess_arch_test_{}.dubu-hes",
        std::process::id()
    ));
    archive.write_to(&tmp).unwrap();
    let loaded = HessianArchive::load(&tmp).unwrap();
    let _ = std::fs::remove_file(&tmp);

    assert_eq!(loaded.len(), 2);
    assert!(
        loaded
            .get_rotated("blk.9.missing.weight", cols)
            .unwrap()
            .is_none()
    );

    let got_from_unrot = loaded
        .get_rotated("blk.0.attn_q.weight", cols)
        .unwrap()
        .unwrap();
    let got_from_rot = loaded
        .get_rotated("blk.0.attn_k.weight", cols)
        .unwrap()
        .unwrap();
    assert!((got_from_unrot.token_count - 48.0).abs() < 1e-6);
    assert!((got_from_rot.token_count - 48.0).abs() < 1e-6);
    let max_err_unrot = expected_rot
        .data
        .iter()
        .zip(got_from_unrot.data.iter())
        .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()));
    let max_err_rot = expected_rot
        .data
        .iter()
        .zip(got_from_rot.data.iter())
        .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()));
    assert!(max_err_unrot < 1e-4, "max_err_unrot={max_err_unrot}");
    assert!(max_err_rot < 1e-4, "max_err_rot={max_err_rot}");
}

#[test]
fn hessian_archive_load_rejects_truncated_and_bad_offset() {
    let base = std::env::temp_dir().join(format!("dubu_hess_arch_trunc_{}", std::process::id()));
    let short_path = base.with_extension("short.dubu-hes");
    std::fs::write(&short_path, b"DUBUHES1\x00\x00\x00\x00").unwrap();
    let short_err = HessianArchive::load(&short_path).unwrap_err();
    let _ = std::fs::remove_file(&short_path);
    assert!(matches!(short_err, CoreError::CacheError(_)));

    let oob_path = base.with_extension("oob.dubu-hes");
    let mut oob = Vec::from(*HESSIAN_ARCHIVE_MAGIC);
    oob.extend_from_slice(&999u64.to_le_bytes());
    std::fs::write(&oob_path, &oob).unwrap();
    let oob_err = HessianArchive::load(&oob_path).unwrap_err();
    let _ = std::fs::remove_file(&oob_path);
    assert!(matches!(oob_err, CoreError::CacheError(_)));

    let trunc_hdr_path = base.with_extension("hdr.dubu-hes");
    let mut trunc_hdr = Vec::from(*HESSIAN_ARCHIVE_MAGIC);
    trunc_hdr.extend_from_slice(&16u64.to_le_bytes());
    trunc_hdr.extend_from_slice(br#"{"version":1"#);
    std::fs::write(&trunc_hdr_path, &trunc_hdr).unwrap();
    let trunc_hdr_err = HessianArchive::load(&trunc_hdr_path).unwrap_err();
    let _ = std::fs::remove_file(&trunc_hdr_path);
    assert!(matches!(trunc_hdr_err, CoreError::CacheError(_)));
}

#[test]
fn diag_fwht32_loss_and_grad_matches_dense_rotated_hessian() {
    let diag: Vec<f32> = (0..64)
        .map(|c| {
            if c % 32 == 3 {
                75.0
            } else if c % 7 == 0 {
                11.5
            } else {
                1.0 + (c as f32) * 0.05
            }
        })
        .collect();
    let blocks = block32_diag_blocks(&diag);
    assert_eq!(blocks.len(), 2);

    for (b, db) in blocks.iter().enumerate() {
        let mut e64 = [0.0f64; 32];
        let mut e32 = [0.0f32; 32];
        for i in 0..32 {
            let v = (((b * 32 + i) as f32) * 0.37).sin() * 0.8;
            e64[i] = v as f64;
            e32[i] = v;
        }
        // Dense reference: r_ref = h_blk * e, loss_ref = e^T r_ref
        let mut r_ref = [0.0f64; 32];
        let mut loss_ref = 0.0f64;
        for i in 0..32 {
            let mut sum = 0.0f64;
            for j in 0..32 {
                sum += db.h_blk[i * 32 + j] * e64[j];
            }
            r_ref[i] = sum;
            loss_ref += e64[i] * sum;
        }
        let mut r_fast = [0.0f64; 32];
        let loss_fast = diag_block32_loss_and_grad_f64(&e64, &db.d_scaled_f64, &mut r_fast);
        assert!(
            (loss_fast - loss_ref).abs() <= 1e-11 * loss_ref.abs().max(1.0),
            "f64 diag FWHT loss mismatch: fast={loss_fast} ref={loss_ref}"
        );
        for i in 0..32 {
            assert!(
                (r_fast[i] - r_ref[i]).abs() <= 1e-11 * r_ref[i].abs().max(1.0),
                "f64 diag FWHT grad[{i}] mismatch: fast={} ref={}",
                r_fast[i],
                r_ref[i]
            );
        }
        let loss_f32 = diag_block32_loss_only_f32(&e32, &db.d_scaled_f32) as f64;
        assert!(
            (loss_f32 - loss_ref).abs() <= 1e-5 * loss_ref.abs().max(1.0),
            "f32 diag FWHT loss mismatch: fast={loss_f32} ref={loss_ref}"
        );
    }
}

#[test]
fn e2e_qp_incremental_h_err_is_monotonic() {
    let cols = 128usize;
    let n_tok = 192usize;
    let mut x = vec![0.0f32; n_tok * cols];
    for t in 0..n_tok {
        let f = ((t as f32) * 0.23).sin() * 2.0;
        for c in 0..cols {
            x[t * cols + c] = if c % 3 == 0 {
                f
            } else {
                0.7 * f + (((t * cols + c) as f32) * 0.11).cos() * 0.5
            };
        }
    }
    let mut h = HessianMatrix::zeros(cols);
    h.accumulate_activations(&x, n_tok).unwrap();
    let h_rot = h.rotate_fwht32().unwrap();
    let w: Vec<f32> = (0..cols)
        .map(|c| ((c as f32) * 0.17).sin() * 0.35)
        .collect();
    let (sc_no_qp, q_no_qp) =
        block_ldlq_quantize_fwht_codes(&w, 1, cols, &h_rot, 3.5, 7, 0.586, false).unwrap();
    let mut w_rot = w.clone();
    for b in 0..(cols / 32) {
        fwht_block32_inplace(&mut w_rot[b * 32..(b + 1) * 32]);
    }
    let eval_row = |sc: &[u8]| -> f64 {
        let mut e = vec![0.0f64; cols];
        for (b, &sb) in sc.iter().enumerate() {
            let s = ue5m3_to_f32(sb) as f64;
            for k in 0..32 {
                let c = b * 32 + k;
                e[c] = (w_rot[c] as f64) - (q_no_qp[c] as f64 - 3.5) * s;
            }
        }
        let mut loss = 0.0f64;
        for i in 0..cols {
            let row = &h_rot.data[i * cols..(i + 1) * cols];
            let mut he = 0.0f64;
            for j in 0..cols {
                he += row[j] * e[j];
            }
            loss += e[i] * he;
        }
        loss
    };
    let before = eval_row(&sc_no_qp);
    let mut sc_qp = sc_no_qp.clone();
    refine_row_ue5m3_scales_e2e_qp(&w_rot, &h_rot.data, cols, 3.5, &q_no_qp, &mut sc_qp);
    let after = eval_row(&sc_qp);
    assert!(
        after <= before + 1e-12,
        "E2E-QP scale polish regressed loss: after={after} > before={before}"
    );
}

#[test]
fn simd_kernels_match_scalar_reference() {
    let mut x32 = [0.0f32; 32];
    let mut x64 = [0.0f64; 32];
    let mut d32 = [0.0f32; 32];
    let mut d64 = [0.0f64; 32];
    for i in 0..32 {
        let v = ((i as f32) * 0.41).sin() * 1.3 - 0.2;
        x32[i] = v;
        x64[i] = v as f64;
        let d = (1.0 + ((i % 7) as f32) * 3.5) / 32.0;
        d32[i] = d;
        d64[i] = d as f64;
    }
    let mut s32 = x32;
    let mut f32_simd = x32;
    fwht32_unscaled_f32_scalar(&mut s32);
    fwht32_unscaled_f32(&mut f32_simd);
    for i in 0..32 {
        assert!(
            (s32[i] - f32_simd[i]).abs() < 1e-5,
            "fwht32 f32 mismatch at {i}: scalar={} simd={}",
            s32[i],
            f32_simd[i]
        );
    }

    let mut s64 = x64;
    let mut f64_simd = x64;
    fwht32_unscaled_f64_scalar(&mut s64);
    fwht32_unscaled_f64(&mut f64_simd);
    for i in 0..32 {
        assert!(
            (s64[i] - f64_simd[i]).abs() < 1e-12,
            "fwht32 f64 mismatch at {i}: scalar={} simd={}",
            s64[i],
            f64_simd[i]
        );
    }

    let mut h64 = [0.0f64; 1024];
    for i in 0..32 {
        for j in i..32 {
            let v = (((i * 13 + j * 7) as f64) * 0.19).cos() * 0.5 + if i == j { 4.0 } else { 0.0 };
            h64[i * 32 + j] = v;
            h64[j * 32 + i] = v;
        }
    }
    let mut mv_ref = [0.0f64; 32];
    let mut quad_ref = 0.0f64;
    for i in 0..32 {
        let mut sum = 0.0f64;
        for j in 0..32 {
            sum += h64[i * 32 + j] * x64[j];
        }
        mv_ref[i] = sum;
        quad_ref += x64[i] * sum;
    }
    let mut mv_simd = [0.0f64; 32];
    dense_block32_matvec_f64(&h64, &x64, &mut mv_simd);
    for i in 0..32 {
        assert!(
            (mv_ref[i] - mv_simd[i]).abs() < 1e-12,
            "dense matvec mismatch at {i}"
        );
    }
    let quad_simd = dense_block32_quad_loss_f64(&h64, &x64);
    assert!((quad_ref - quad_simd).abs() < 1e-11);

    let mut r_ref = x64;
    let mut r_simd = x64;
    for i in 0..32 {
        r_ref[i] += h64[3 * 32 + i] * 0.37;
    }
    rank1_update32_f64(&mut r_simd, &h64[3 * 32..4 * 32], 0.37);
    for i in 0..32 {
        assert!((r_ref[i] - r_simd[i]).abs() < 1e-12);
    }

    let mut dst_ref = vec![0.25f64; 37];
    let mut dst_simd = dst_ref.clone();
    let rows_a: Vec<Vec<f64>> = (0..4)
        .map(|k| {
            (0..37)
                .map(|j| ((k * 37 + j) as f64 * 0.13).sin())
                .collect()
        })
        .collect();
    for i in 0..37 {
        dst_ref[i] +=
            0.3 * rows_a[0][i] - 0.7 * rows_a[1][i] + 1.1 * rows_a[2][i] - 0.2 * rows_a[3][i];
    }
    axpy4_f64(
        &mut dst_simd,
        0.3,
        &rows_a[0],
        -0.7,
        &rows_a[1],
        1.1,
        &rows_a[2],
        -0.2,
        &rows_a[3],
    );
    for i in 0..37 {
        assert!((dst_ref[i] - dst_simd[i]).abs() < 1e-12);
    }
}

#[test]
fn block32_hessian_ldlq_beats_diagonal_on_correlated_blocks() {
    use crate::core::rowquad::{
        dequantize_uprog24_row, dequantize_uprog45_row, dequantize_uprog46_row,
        dequantize_uspq3_ldlq_row,
    };
    let rows = 16usize;
    let cols = 128usize;
    let n_tokens = 256usize;
    let mut x = vec![0.0f32; n_tokens * cols];
    let mut state = 0x55AA_33CC_1122_7788u64;
    let mut next_n = || -> f32 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 40) as f32) / 16_777_216.0f32) - 0.5
    };
    for t in 0..n_tokens {
        for b in 0..(cols / 32) {
            let f0 = next_n() * 4.0;
            let f1 = next_n() * 3.0;
            for k in 0..32 {
                let c = b * 32 + k;
                x[t * cols + c] = if k % 3 == 0 {
                    f0
                } else if k % 3 == 1 {
                    0.93 * f0 + 0.12 * f1
                } else {
                    0.4 * f1 + next_n() * 0.35
                };
            }
        }
    }
    let mut h = HessianMatrix::zeros(cols);
    h.accumulate_activations(&x, n_tokens).unwrap();
    let h_norm = h.normalized();
    let h_rot = h.rotate_fwht32().unwrap();
    let diag: Vec<f32> = (0..cols)
        .map(|c| (h.data[c * cols + c] / h.token_count) as f32)
        .collect();

    let bpr = cols / 32;
    let mut upper_blocks = Vec::with_capacity(bpr * BLOCK32_UPPER_ELEMS);
    for b in 0..bpr {
        let c0 = b * 32;
        for i in 0..32 {
            for j in i..32 {
                upper_blocks.push((h_rot.data[(c0 + i) * cols + c0 + j] / h.token_count) as f32);
            }
        }
    }
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.17).sin() * 0.3 + ((i as f32) * 0.05).cos() * 0.15)
        .collect();
    let mut rec_d = vec![0.0f32; rows * cols];
    let mut rec_b = vec![0.0f32; rows * cols];

    macro_rules! check_b32 {
        ($label:expr, $diag_q:expr, $b32_q:expr, $deq:expr) => {{
            let qd = $diag_q.unwrap();
            let qb = $b32_q.unwrap();
            for r in 0..rows {
                $deq(&qd, r, &mut rec_d[r * cols..(r + 1) * cols]).unwrap();
                $deq(&qb, r, &mut rec_b[r * cols..(r + 1) * cols]).unwrap();
            }
            let dd = h_norm.normalized_trace_distortion(&w, &rec_d, rows);
            let db = h_norm.normalized_trace_distortion(&w, &rec_b, rows);
            assert!(
                db < dd,
                "{} block32-H LDLQ {db:.6} must beat diag LDLQ {dd:.6}",
                $label
            );
        }};
    }

    check_b32!(
        "DQ2",
        quantize_u2_i8_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        quantize_u2_i8_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
        dequantize_u2_i8_row
    );
    check_b32!(
        "DQ3",
        quantize_u3_sliced_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        quantize_u3_sliced_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
        |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
    );
    check_b32!(
        "DQ3X",
        quantize_uspq3_ldlq_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        quantize_uspq3_ldlq_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
        dequantize_uspq3_ldlq_row
    );
    check_b32!(
        "DQ4",
        quantize_uprog24_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        quantize_uprog24_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
        |q, r, o| dequantize_uprog24_row(q, r, o, false)
    );
    check_b32!(
        "DQ5",
        quantize_uprog45_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        quantize_uprog45_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
        |q, r, o| dequantize_uprog45_row(q, r, o, false)
    );
    check_b32!(
        "DQ6",
        quantize_uprog46_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        quantize_uprog46_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
        |q, r, o| dequantize_uprog46_row(q, r, o, 6)
    );
}
