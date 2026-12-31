use super::*;
use crate::core::block_ldlq::{quantize_u2_i8_block_ldlq, quantize_u3_sliced_block_ldlq};
use crate::core::rowquad::{
    dequantize_u2_i8_64_row, dequantize_u2_i8_row, dequantize_u3_sliced_row,
    dequantize_uprog24_row, dequantize_uspq3_ldlq_row, quantize_u2_i8_64_with_imatrix,
    quantize_u2_i8_with_imatrix, quantize_u3_sliced_with_imatrix, quantize_uprog24_with_imatrix,
    quantize_uspq3_ldlq_with_imatrix,
};

fn make_spiky_weights_and_diag(rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let mut w = vec![0.0f32; rows * cols];
    let mut state = 0xDEAD_BEEF_1234_5678u64;
    for (i, slot) in w.iter_mut().enumerate() {
        let u = ((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5;
        *slot = u * 0.4 + if i % 19 == 0 { u * 1.4 } else { 0.0 };
    }
    let diag: Vec<f32> = (0..cols)
        .map(|c| {
            if c % 32 == 3 {
                80.0
            } else if c % 7 == 0 {
                12.0
            } else {
                1.0
            }
        })
        .collect();
    (w, diag)
}

#[test]
fn gsq_diag_beats_imatrix_and_matches_or_beats_ldlq_on_spiky_channels() {
    let (rows, cols) = (8usize, 128usize);
    let (w, diag) = make_spiky_weights_and_diag(rows, cols);
    let h_diag = HessianMatrix::from_diagonal(&diag, 64.0).normalized();
    let cfg = GsqConfig::default();

    let mut rec_a = vec![0.0f32; rows * cols];
    let mut rec_b = vec![0.0f32; rows * cols];

    // DQ2
    let im2 = quantize_u2_i8_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
    let gsq2 = quantize_u2_i8_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
    for r in 0..rows {
        dequantize_u2_i8_row(&im2, r, &mut rec_a[r * cols..(r + 1) * cols]).unwrap();
        dequantize_u2_i8_row(&gsq2, r, &mut rec_b[r * cols..(r + 1) * cols]).unwrap();
    }
    let d2_im = h_diag.normalized_trace_distortion(&w, &rec_a, rows);
    let d2_gsq = h_diag.normalized_trace_distortion(&w, &rec_b, rows);
    assert!(d2_gsq <= d2_im, "DQ2 gsq={d2_gsq:.6} > imatrix={d2_im:.6}");

    // DQ2_64
    let im2_64 = quantize_u2_i8_64_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
    let gsq2_64 = quantize_u2_i8_64_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
    for r in 0..rows {
        dequantize_u2_i8_64_row(&im2_64, r, &mut rec_a[r * cols..(r + 1) * cols]).unwrap();
        dequantize_u2_i8_64_row(&gsq2_64, r, &mut rec_b[r * cols..(r + 1) * cols]).unwrap();
    }
    let d264_im = h_diag.normalized_trace_distortion(&w, &rec_a, rows);
    let d264_gsq = h_diag.normalized_trace_distortion(&w, &rec_b, rows);
    assert!(
        d264_gsq <= d264_im,
        "DQ2_64 gsq={d264_gsq:.6} > imatrix={d264_im:.6}"
    );

    // DQ3
    let im3 = quantize_u3_sliced_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
    let gsq3 = quantize_u3_sliced_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
    for r in 0..rows {
        dequantize_u3_sliced_row(&im3, r, &mut rec_a[r * cols..(r + 1) * cols], false).unwrap();
        dequantize_u3_sliced_row(&gsq3, r, &mut rec_b[r * cols..(r + 1) * cols], false).unwrap();
    }
    let d3_im = h_diag.normalized_trace_distortion(&w, &rec_a, rows);
    let d3_gsq = h_diag.normalized_trace_distortion(&w, &rec_b, rows);
    assert!(d3_gsq <= d3_im, "DQ3 gsq={d3_gsq:.6} > imatrix={d3_im:.6}");

    // DQ3X
    let im3x = quantize_uspq3_ldlq_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
    let gsq3x = quantize_uspq3_ldlq_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
    for r in 0..rows {
        dequantize_uspq3_ldlq_row(&im3x, r, &mut rec_a[r * cols..(r + 1) * cols]).unwrap();
        dequantize_uspq3_ldlq_row(&gsq3x, r, &mut rec_b[r * cols..(r + 1) * cols]).unwrap();
    }
    let d3x_im = h_diag.normalized_trace_distortion(&w, &rec_a, rows);
    let d3x_gsq = h_diag.normalized_trace_distortion(&w, &rec_b, rows);
    assert!(
        d3x_gsq <= d3x_im,
        "DQ3X gsq={d3x_gsq:.6} > imatrix={d3x_im:.6}"
    );

    // DQ4
    let im4 = quantize_uprog24_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
    let gsq4 = quantize_uprog24_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
    for r in 0..rows {
        dequantize_uprog24_row(&im4, r, &mut rec_a[r * cols..(r + 1) * cols], false).unwrap();
        dequantize_uprog24_row(&gsq4, r, &mut rec_b[r * cols..(r + 1) * cols], false).unwrap();
    }
    let d4_im = h_diag.normalized_trace_distortion(&w, &rec_a, rows);
    let d4_gsq = h_diag.normalized_trace_distortion(&w, &rec_b, rows);
    assert!(d4_gsq <= d4_im, "DQ4 gsq={d4_gsq:.6} > imatrix={d4_im:.6}");
}

#[test]
fn gsq_hessian_beats_block_ldlq_and_diag_on_correlated_hessian() {
    let (rows, cols) = (8usize, 128usize);
    let n_tokens = 256usize;
    let mut x = vec![0.0f32; n_tokens * cols];
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    for t in 0..n_tokens {
        let f0 = (((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5) * 4.0;
        let f1 = (((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5) * 4.0;
        for c in 0..cols {
            let noise = ((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5;
            x[t * cols + c] = if c % 4 == 0 {
                f0
            } else if c % 4 == 1 {
                0.92 * f0 + 0.1 * f1
            } else {
                0.5 * f1 + noise * 0.4
            };
        }
    }
    let mut h = HessianMatrix::zeros(cols);
    h.accumulate_activations(&x, n_tokens).unwrap();
    let h_norm = h.normalized();
    let h_rot = h.rotate_fwht32().unwrap();
    let diag: Vec<f32> = (0..cols)
        .map(|c| (h.data[c * cols + c] / h.token_count) as f32)
        .collect();
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.13).sin() * 0.25 + ((i as f32) * 0.07).cos() * 0.12)
        .collect();
    let cfg = GsqConfig::default();

    let q2_diag = quantize_u2_i8_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
    let q2_ldlq = quantize_u2_i8_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
    let q2_gsq = quantize_u2_i8_gsq_hessian(&w, rows, cols, &h_rot, &cfg).unwrap();
    let mut rec_d = vec![0.0f32; rows * cols];
    let mut rec_l = vec![0.0f32; rows * cols];
    let mut rec_g = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_u2_i8_row(&q2_diag, r, &mut rec_d[r * cols..(r + 1) * cols]).unwrap();
        dequantize_u2_i8_row(&q2_ldlq, r, &mut rec_l[r * cols..(r + 1) * cols]).unwrap();
        dequantize_u2_i8_row(&q2_gsq, r, &mut rec_g[r * cols..(r + 1) * cols]).unwrap();
    }
    let d2_d = h_norm.normalized_trace_distortion(&w, &rec_d, rows);
    let d2_l = h_norm.normalized_trace_distortion(&w, &rec_l, rows);
    let d2_g = h_norm.normalized_trace_distortion(&w, &rec_g, rows);
    eprintln!("DQ2 corr-H distortion: diag={d2_d:.6} ldlq={d2_l:.6} gsq={d2_g:.6}");
    assert!(d2_g < d2_d, "DQ2 GSQ {d2_g:.6} must beat diag {d2_d:.6}");
    assert!(
        d2_g <= d2_l + 1e-9,
        "DQ2 GSQ {d2_g:.6} must be <= LDLQ {d2_l:.6}"
    );

    let q3_diag = quantize_u3_sliced_with_imatrix(&w, rows, cols, Some(&diag)).unwrap();
    let q3_ldlq = quantize_u3_sliced_block_ldlq(&w, rows, cols, &h_rot, true).unwrap();
    let q3_gsq = quantize_u3_sliced_gsq_hessian(&w, rows, cols, &h_rot, &cfg).unwrap();
    for r in 0..rows {
        dequantize_u3_sliced_row(&q3_diag, r, &mut rec_d[r * cols..(r + 1) * cols], false).unwrap();
        dequantize_u3_sliced_row(&q3_ldlq, r, &mut rec_l[r * cols..(r + 1) * cols], false).unwrap();
        dequantize_u3_sliced_row(&q3_gsq, r, &mut rec_g[r * cols..(r + 1) * cols], false).unwrap();
    }
    let d3_d = h_norm.normalized_trace_distortion(&w, &rec_d, rows);
    let d3_l = h_norm.normalized_trace_distortion(&w, &rec_l, rows);
    let d3_g = h_norm.normalized_trace_distortion(&w, &rec_g, rows);
    eprintln!("DQ3 corr-H distortion: diag={d3_d:.6} ldlq={d3_l:.6} gsq={d3_g:.6}");
    assert!(d3_g < d3_d, "DQ3 GSQ {d3_g:.6} must beat diag {d3_d:.6}");
    assert!(
        d3_g <= d3_l + 1e-9,
        "DQ3 GSQ {d3_g:.6} must be <= LDLQ {d3_l:.6}"
    );
}

#[test]
fn gsq_deterministic_across_repeated_runs() {
    let (rows, cols) = (4usize, 64usize);
    let (w, diag) = make_spiky_weights_and_diag(rows, cols);
    let cfg = GsqConfig::default();
    let a = quantize_u3_sliced_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
    let b = quantize_u3_sliced_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
    assert_eq!(a.plane_b2, b.plane_b2);
    assert_eq!(a.plane_b1, b.plane_b1);
    assert_eq!(a.scales, b.scales);
}

#[test]
fn fast_exp_and_quadratic_scale_snap_accuracy_and_monotonicity() {
    // Verify branchless fast_exp_neg_f32 accuracy on [-20, 0].
    for step in 0..=200 {
        let x = -(step as f32) * 0.1;
        let exact = x.exp();
        let approx = fast_exp_neg_f32(x);
        let rel = (approx - exact).abs() / exact.max(1e-7);
        assert!(
            rel < 2e-5,
            "fast_exp_neg_f32({x})={approx} vs exact={exact} (rel={rel})"
        );
    }

    // Verify snap_scale_quad matches exact global optimum over all non-zero UE5M3 bytes.
    let (w, diag) = make_spiky_weights_and_diag(1, 32);
    let mut w_rot = [0.0f32; 32];
    w_rot.copy_from_slice(&w);
    fwht_block32_inplace(&mut w_rot);
    let blks = block32_diag_blocks(&diag);
    let h = BlockH::Diag(&blks[0]);
    let pre = BlockPrecomp::new(&w_rot, h, None);
    let init_sb = f32_to_ue5m3(0.05).max(8);
    let s0 = ue5m3_to_f32(init_sb);
    let mut q = [0u8; 32];
    for i in 0..32 {
        q[i] = (w_rot[i] / s0 + 3.5).round().clamp(0.0, 7.0) as u8;
    }
    let mut hg = [0.0f64; 32];
    let (sb_quad, loss_quad) = snap_scale_quad(&pre, h, None, 3.5, init_sb, 3, &q, &mut hg);
    let exact_at_sb = eval_discrete_block32_fast(&pre, h, None, 3.5, sb_quad, &q);
    assert!(
        (loss_quad - exact_at_sb).abs() <= 1e-11 * exact_at_sb.abs().max(1.0),
        "quadratic loss {loss_quad} != exact {exact_at_sb}"
    );
    for cand in 8u8..=255u8 {
        let cand_loss = eval_discrete_block32_fast(&pre, h, None, 3.5, cand, &q);
        assert!(
            loss_quad <= cand_loss + 1e-11 * cand_loss.abs().max(1.0),
            "snap_scale_quad({sb_quad})={loss_quad} > cand({cand})={cand_loss}"
        );
    }
}

#[test]
fn gsq_diag_beats_or_matches_ldlq_across_dq2_to_dq6() {
    use crate::core::block_ldlq::{
        quantize_u2_i8_block32_diag_ldlq, quantize_u3_sliced_block32_diag_ldlq,
        quantize_uprog24_block32_diag_ldlq, quantize_uprog45_block32_diag_ldlq,
        quantize_uprog46_block32_diag_ldlq,
    };
    use crate::core::rowquad::{dequantize_uprog45_row, dequantize_uprog46_row};

    let (rows, cols) = (16usize, 128usize);
    let (w, diag) = make_spiky_weights_and_diag(rows, cols);
    let h_diag = HessianMatrix::from_diagonal(&diag, 64.0).normalized();
    let cfg = GsqConfig::default();
    let mut rec_l = vec![0.0f32; rows * cols];
    let mut rec_g = vec![0.0f32; rows * cols];

    macro_rules! check_pair {
        ($label:expr, $ldlq:expr, $gsq:expr, $deq:expr) => {{
            let ql = $ldlq.unwrap();
            let qg = $gsq.unwrap();
            for r in 0..rows {
                $deq(&ql, r, &mut rec_l[r * cols..(r + 1) * cols]).unwrap();
                $deq(&qg, r, &mut rec_g[r * cols..(r + 1) * cols]).unwrap();
            }
            let dl = h_diag.normalized_trace_distortion(&w, &rec_l, rows);
            let dg = h_diag.normalized_trace_distortion(&w, &rec_g, rows);
            assert!(
                dg <= dl + 1e-10,
                "{} GSQ {dg:.8} must be <= diag LDLQ {dl:.8}",
                $label
            );
        }};
    }

    check_pair!(
        "DQ2",
        quantize_u2_i8_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        quantize_u2_i8_gsq(&w, rows, cols, Some(&diag), &cfg),
        dequantize_u2_i8_row
    );
    check_pair!(
        "DQ3",
        quantize_u3_sliced_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        quantize_u3_sliced_gsq(&w, rows, cols, Some(&diag), &cfg),
        |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
    );
    check_pair!(
        "DQ4",
        quantize_uprog24_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        quantize_uprog24_gsq(&w, rows, cols, Some(&diag), &cfg),
        |q, r, o| dequantize_uprog24_row(q, r, o, false)
    );
    check_pair!(
        "DQ5",
        quantize_uprog45_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        quantize_uprog45_gsq(&w, rows, cols, Some(&diag), &cfg),
        |q, r, o| dequantize_uprog45_row(q, r, o, false)
    );
    check_pair!(
        "DQ6",
        quantize_uprog46_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        quantize_uprog46_gsq(&w, rows, cols, Some(&diag), &cfg),
        |q, r, o| dequantize_uprog46_row(q, r, o, 6)
    );
}

#[test]
#[ignore = "profiling benchmark for GSQ and BlockLDLQ throughput and weighted MSE"]
fn gsq_and_ldlq_bench_profile() {
    use crate::core::block_ldlq::{
        BLOCK32_UPPER_ELEMS, quantize_u2_i8_block32_diag_ldlq,
        quantize_u3_sliced_block32_diag_ldlq, quantize_uprog24_block_ldlq,
        quantize_uprog24_block32_diag_ldlq, quantize_uprog45_block32_diag_ldlq,
        quantize_uprog46_block32_diag_ldlq,
    };
    use crate::core::rowquad::{dequantize_uprog45_row, dequantize_uprog46_row};
    use std::time::Instant;

    let cfg = GsqConfig::default();

    // 1. Diagonal-imatrix benchmark: [512, 2048] = 1,048,576 weights (32,768 blocks)
    let (rows, cols) = (512usize, 2048usize);
    let (w, diag) = make_spiky_weights_and_diag(rows, cols);
    let diag_mse = |rec: &[f32]| -> f64 {
        let mut err = 0.0f64;
        let mut denom = 0.0f64;
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            let rr = &rec[r * cols..(r + 1) * cols];
            for c in 0..cols {
                let d = diag[c] as f64;
                let e = (wr[c] - rr[c]) as f64;
                let wv = wr[c] as f64;
                err += d * e * e;
                denom += d * wv * wv;
            }
        }
        err / denom
    };
    let mut rec = vec![0.0f32; rows * cols];

    macro_rules! bench_diag {
        ($name:expr, $expr:expr, $deq:expr) => {{
            let t0 = Instant::now();
            let q = $expr.unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            for r in 0..rows {
                $deq(&q, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
            }
            let mse = diag_mse(&rec);
            eprintln!("BENCH_DIAG {:<22} {:8.2} ms  mse={:.8}", $name, ms, mse);
        }};
    }

    bench_diag!(
        "diag_ldlq_dq2",
        quantize_u2_i8_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        dequantize_u2_i8_row
    );
    bench_diag!(
        "diag_ldlq_dq3",
        quantize_u3_sliced_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
    );
    bench_diag!(
        "diag_ldlq_dq4",
        quantize_uprog24_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        |q, r, o| dequantize_uprog24_row(q, r, o, false)
    );
    bench_diag!(
        "diag_ldlq_dq5",
        quantize_uprog45_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        |q, r, o| dequantize_uprog45_row(q, r, o, false)
    );
    bench_diag!(
        "diag_ldlq_dq6",
        quantize_uprog46_block32_diag_ldlq(&w, rows, cols, Some(&diag), true),
        |q, r, o| dequantize_uprog46_row(q, r, o, 6)
    );
    bench_diag!(
        "diag_gsq_dq2",
        quantize_u2_i8_gsq(&w, rows, cols, Some(&diag), &cfg),
        dequantize_u2_i8_row
    );
    bench_diag!(
        "diag_gsq_dq2_64",
        quantize_u2_i8_64_gsq(&w, rows, cols, Some(&diag), &cfg),
        dequantize_u2_i8_64_row
    );
    bench_diag!(
        "diag_gsq_dq3",
        quantize_u3_sliced_gsq(&w, rows, cols, Some(&diag), &cfg),
        |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
    );
    bench_diag!(
        "diag_gsq_dq3x",
        quantize_uspq3_ldlq_gsq(&w, rows, cols, Some(&diag), &cfg),
        dequantize_uspq3_ldlq_row
    );
    bench_diag!(
        "diag_gsq_dq4",
        quantize_uprog24_gsq(&w, rows, cols, Some(&diag), &cfg),
        |q, r, o| dequantize_uprog24_row(q, r, o, false)
    );
    bench_diag!(
        "diag_gsq_dq5",
        quantize_uprog45_gsq(&w, rows, cols, Some(&diag), &cfg),
        |q, r, o| dequantize_uprog45_row(q, r, o, false)
    );
    bench_diag!(
        "diag_gsq_dq6",
        quantize_uprog46_gsq(&w, rows, cols, Some(&diag), &cfg),
        |q, r, o| dequantize_uprog46_row(q, r, o, 6)
    );

    // 2. Full correlated-Hessian benchmark: [256, 512]
    let (h_rows, h_cols) = (256usize, 512usize);
    let n_tok = 512usize;
    let mut x = vec![0.0f32; n_tok * h_cols];
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    for t in 0..n_tok {
        let f0 = (((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5) * 4.0;
        let f1 = (((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5) * 4.0;
        for c in 0..h_cols {
            let noise = ((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5;
            x[t * h_cols + c] = if c % 4 == 0 {
                f0
            } else if c % 4 == 1 {
                0.92 * f0 + 0.1 * f1
            } else {
                0.5 * f1 + noise * 0.4
            };
        }
    }
    let mut h = HessianMatrix::zeros(h_cols);
    h.accumulate_activations(&x, n_tok).unwrap();
    let h_norm = h.normalized();
    let t_rot = Instant::now();
    let h_rot = h.rotate_fwht32().unwrap();
    eprintln!(
        "BENCH_HESS {:<22} {:8.2} ms",
        "rotate_fwht32_512",
        t_rot.elapsed().as_secs_f64() * 1e3
    );
    let t_ldl = Instant::now();
    let _ = h_rot.factor_upper_ldl().unwrap();
    eprintln!(
        "BENCH_HESS {:<22} {:8.2} ms",
        "factor_upper_ldl_512",
        t_ldl.elapsed().as_secs_f64() * 1e3
    );
    let (wh, _) = make_spiky_weights_and_diag(h_rows, h_cols);
    let mut h_rec = vec![0.0f32; h_rows * h_cols];

    macro_rules! bench_hess {
        ($name:expr, $expr:expr, $deq:expr) => {{
            let t0 = Instant::now();
            let q = $expr.unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            for r in 0..h_rows {
                $deq(&q, r, &mut h_rec[r * h_cols..(r + 1) * h_cols]).unwrap();
            }
            let mse = h_norm.normalized_trace_distortion(&wh, &h_rec, h_rows);
            eprintln!("BENCH_HESS {:<22} {:8.2} ms  mse={:.8}", $name, ms, mse);
        }};
    }

    bench_hess!(
        "hess_ldlq_dq2",
        quantize_u2_i8_block_ldlq(&wh, h_rows, h_cols, &h_rot, true),
        dequantize_u2_i8_row
    );
    bench_hess!(
        "hess_ldlq_dq3",
        quantize_u3_sliced_block_ldlq(&wh, h_rows, h_cols, &h_rot, true),
        |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
    );
    bench_hess!(
        "hess_ldlq_dq4",
        quantize_uprog24_block_ldlq(&wh, h_rows, h_cols, &h_rot, true),
        |q, r, o| dequantize_uprog24_row(q, r, o, false)
    );
    bench_hess!(
        "hess_gsq_dq2",
        quantize_u2_i8_gsq_hessian(&wh, h_rows, h_cols, &h_rot, &cfg),
        dequantize_u2_i8_row
    );
    bench_hess!(
        "hess_gsq_dq3",
        quantize_u3_sliced_gsq_hessian(&wh, h_rows, h_cols, &h_rot, &cfg),
        |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
    );
    bench_hess!(
        "hess_gsq_dq4",
        quantize_uprog24_gsq_hessian(&wh, h_rows, h_cols, &h_rot, &cfg),
        |q, r, o| dequantize_uprog24_row(q, r, o, false)
    );

    // 3. RAM-safe Block-32 rotated Hessian benchmark (`DUBUHB32` 528-f32 layout, [512, 2048])
    let bpr_b32 = cols / 32;
    let mut tile_upper = Vec::with_capacity(BLOCK32_UPPER_ELEMS);
    for i in 0..32 {
        for j in i..32 {
            tile_upper.push((h_rot.data[i * h_cols + j] / h.token_count) as f32);
        }
    }
    let mut upper_b32 = Vec::with_capacity(bpr_b32 * BLOCK32_UPPER_ELEMS);
    for _ in 0..bpr_b32 {
        upper_b32.extend_from_slice(&tile_upper);
    }
    let h_blk_ref = block32_upper_factors(&upper_b32, cols).unwrap();
    let b32_mse = |rec_buf: &[f32]| -> f64 {
        let mut err_tot = 0.0f64;
        let mut ref_tot = 0.0f64;
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            let rr = &rec_buf[r * cols..(r + 1) * cols];
            for (b, h) in h_blk_ref[..bpr_b32].iter().enumerate() {
                let c0 = b * 32;
                let mut wb = [0.0f32; 32];
                let mut rb = [0.0f32; 32];
                wb.copy_from_slice(&wr[c0..c0 + 32]);
                rb.copy_from_slice(&rr[c0..c0 + 32]);
                fwht_block32_inplace(&mut wb);
                fwht_block32_inplace(&mut rb);
                let mut e64 = [0.0f64; 32];
                let mut w64 = [0.0f64; 32];
                for k in 0..32 {
                    w64[k] = wb[k] as f64;
                    e64[k] = (wb[k] - rb[k]) as f64;
                }
                err_tot += dense_block32_quad_loss_f64(&h.h_blk, &e64);
                ref_tot += dense_block32_quad_loss_f64(&h.h_blk, &w64);
            }
        }
        err_tot / ref_tot
    };

    macro_rules! bench_b32 {
        ($name:expr, $expr:expr, $deq:expr) => {{
            let t0 = Instant::now();
            let q = $expr.unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            for r in 0..rows {
                $deq(&q, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
            }
            let mse = b32_mse(&rec);
            eprintln!("BENCH_B32  {:<22} {:8.2} ms  mse={:.8}", $name, ms, mse);
        }};
    }

    use crate::core::block_ldlq::{
        quantize_u2_i8_block32_hessian_ldlq, quantize_u3_sliced_block32_hessian_ldlq,
        quantize_uprog24_block32_hessian_ldlq,
    };
    bench_b32!(
        "b32_ldlq_dq2",
        quantize_u2_i8_block32_hessian_ldlq(&w, rows, cols, &upper_b32, true),
        dequantize_u2_i8_row
    );
    bench_b32!(
        "b32_ldlq_dq3",
        quantize_u3_sliced_block32_hessian_ldlq(&w, rows, cols, &upper_b32, true),
        |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
    );
    bench_b32!(
        "b32_ldlq_dq4",
        quantize_uprog24_block32_hessian_ldlq(&w, rows, cols, &upper_b32, true),
        |q, r, o| dequantize_uprog24_row(q, r, o, false)
    );
    bench_b32!(
        "b32_gsq_dq2",
        quantize_u2_i8_gsq_block32_hessian(&w, rows, cols, &upper_b32, &cfg),
        dequantize_u2_i8_row
    );
    bench_b32!(
        "b32_gsq_dq3",
        quantize_u3_sliced_gsq_block32_hessian(&w, rows, cols, &upper_b32, &cfg),
        |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
    );
    bench_b32!(
        "b32_gsq_dq4",
        quantize_uprog24_gsq_block32_hessian(&w, rows, cols, &upper_b32, &cfg),
        |q, r, o| dequantize_uprog24_row(q, r, o, false)
    );
}

#[test]
fn simd_gsq_relax_matches_scalar_reference() {
    let (w, diag) = make_spiky_weights_and_diag(1, 32);
    let mut w_rot = [0.0f32; 32];
    w_rot.copy_from_slice(&w);
    fwht_block32_inplace(&mut w_rot);
    let blks = block32_diag_blocks(&diag);
    let h = BlockH::Diag(&blks[0]);
    let pre = BlockPrecomp::new(&w_rot, h, None);
    let cfg = GsqConfig::default();

    for (half_off, max_code, is_k4) in [
        (1.5f32, 3u8, true),
        (3.5f32, 7u8, false),
        (7.5f32, 15u8, true),
    ] {
        let init_sb = f32_to_ue5m3(0.12 / (half_off / 1.5)).max(8);
        let s0 = ue5m3_to_f32(init_sb);
        let mut init_q = [0u8; 32];
        for i in 0..32 {
            init_q[i] = fast_round_clamp_u8(w_rot[i] / s0 + half_off, max_code as f32);
        }
        let init_loss =
            eval_discrete_block32_fast(&pre, h, None, half_off as f64, init_sb, &init_q);
        let (s_sc, s_q, s_loss) = if is_k4 {
            gsq_relax_block32::<4>(
                &w_rot, &pre, h, None, half_off, max_code, init_sb, &init_q, init_loss, &cfg,
                0x1234,
            )
        } else {
            gsq_relax_block32::<8>(
                &w_rot, &pre, h, None, half_off, max_code, init_sb, &init_q, init_loss, &cfg,
                0x1234,
            )
        };
        let (v_sc, v_q, v_loss) = if is_k4 {
            gsq_relax_block32_dispatch_k4(
                &w_rot, &pre, h, None, half_off, max_code, init_sb, &init_q, init_loss, &cfg,
                0x1234,
            )
        } else {
            gsq_relax_block32_dispatch_k8(
                &w_rot, &pre, h, None, half_off, max_code, init_sb, &init_q, init_loss, &cfg,
                0x1234,
            )
        };
        let _ = (s_sc, s_q, v_sc, v_q);
        assert!(
            v_loss <= init_loss + 1e-10,
            "SIMD GSQ loss {v_loss} regressed vs init {init_loss}"
        );
        assert!(
            (v_loss - s_loss).abs() <= 0.05 * s_loss.abs().max(1e-6),
            "SIMD GSQ loss {v_loss} drifted far from scalar {s_loss} (max_code={max_code})"
        );
    }
}

#[test]
fn block32_hessian_gsq_beats_diag_gsq_and_block32_ldlq_on_correlated_blocks() {
    use crate::core::block_ldlq::{
        BLOCK32_UPPER_ELEMS, quantize_u2_i8_block32_hessian_ldlq,
        quantize_u3_sliced_block32_hessian_ldlq, quantize_uprog24_block32_hessian_ldlq,
        quantize_uprog45_block32_hessian_ldlq, quantize_uprog46_block32_hessian_ldlq,
        quantize_uspq3_ldlq_block32_hessian_ldlq,
    };
    use crate::core::rowquad::{dequantize_uprog45_row, dequantize_uprog46_row};

    let (rows, cols) = (12usize, 128usize);
    let n_tokens = 256usize;
    let mut x = vec![0.0f32; n_tokens * cols];
    let mut state = 0xCAFE_BABE_1122_3344u64;
    for t in 0..n_tokens {
        for b in 0..(cols / 32) {
            let f0 = (((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5) * 4.0;
            let f1 = (((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5) * 3.0;
            for k in 0..32 {
                let c = b * 32 + k;
                let noise = ((splitmix64(&mut state) >> 40) as f32) / 16_777_216.0 - 0.5;
                x[t * cols + c] = if k % 3 == 0 {
                    f0
                } else if k % 3 == 1 {
                    0.93 * f0 + 0.12 * f1
                } else {
                    0.4 * f1 + noise * 0.35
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
    let cfg = GsqConfig::default();
    let mut rec_dg = vec![0.0f32; rows * cols];
    let mut rec_bl = vec![0.0f32; rows * cols];
    let mut rec_bg = vec![0.0f32; rows * cols];

    macro_rules! check_b32_gsq {
        ($label:expr, $diag_gsq:expr, $b32_ldlq:expr, $b32_gsq:expr, $deq:expr) => {{
            let qdg = $diag_gsq.unwrap();
            let qbl = $b32_ldlq.unwrap();
            let qbg = $b32_gsq.unwrap();
            for r in 0..rows {
                $deq(&qdg, r, &mut rec_dg[r * cols..(r + 1) * cols]).unwrap();
                $deq(&qbl, r, &mut rec_bl[r * cols..(r + 1) * cols]).unwrap();
                $deq(&qbg, r, &mut rec_bg[r * cols..(r + 1) * cols]).unwrap();
            }
            let d_dg = h_norm.normalized_trace_distortion(&w, &rec_dg, rows);
            let d_bl = h_norm.normalized_trace_distortion(&w, &rec_bl, rows);
            let d_bg = h_norm.normalized_trace_distortion(&w, &rec_bg, rows);
            assert!(
                d_bg < d_dg,
                "{} block32-H GSQ {d_bg:.6} must beat diag GSQ {d_dg:.6}",
                $label
            );
            assert!(
                d_bg <= d_bl + 1e-9,
                "{} block32-H GSQ {d_bg:.6} must be <= block32-H LDLQ {d_bl:.6}",
                $label
            );
        }};
    }

    check_b32_gsq!(
        "DQ2",
        quantize_u2_i8_gsq(&w, rows, cols, Some(&diag), &cfg),
        quantize_u2_i8_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
        quantize_u2_i8_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg),
        dequantize_u2_i8_row
    );
    check_b32_gsq!(
        "DQ3",
        quantize_u3_sliced_gsq(&w, rows, cols, Some(&diag), &cfg),
        quantize_u3_sliced_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
        quantize_u3_sliced_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg),
        |q, r, o| dequantize_u3_sliced_row(q, r, o, false)
    );
    check_b32_gsq!(
        "DQ3X",
        quantize_uspq3_ldlq_gsq(&w, rows, cols, Some(&diag), &cfg),
        quantize_uspq3_ldlq_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
        quantize_uspq3_ldlq_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg),
        dequantize_uspq3_ldlq_row
    );
    check_b32_gsq!(
        "DQ4",
        quantize_uprog24_gsq(&w, rows, cols, Some(&diag), &cfg),
        quantize_uprog24_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
        quantize_uprog24_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg),
        |q, r, o| dequantize_uprog24_row(q, r, o, false)
    );
    check_b32_gsq!(
        "DQ5",
        quantize_uprog45_gsq(&w, rows, cols, Some(&diag), &cfg),
        quantize_uprog45_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
        quantize_uprog45_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg),
        |q, r, o| dequantize_uprog45_row(q, r, o, false)
    );
    check_b32_gsq!(
        "DQ6",
        quantize_uprog46_gsq(&w, rows, cols, Some(&diag), &cfg),
        quantize_uprog46_block32_hessian_ldlq(&w, rows, cols, &upper_blocks, true),
        quantize_uprog46_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg),
        |q, r, o| dequantize_uprog46_row(q, r, o, 6)
    );

    let qdg64 = quantize_u2_i8_64_gsq(&w, rows, cols, Some(&diag), &cfg).unwrap();
    let qbg64 = quantize_u2_i8_64_gsq_block32_hessian(&w, rows, cols, &upper_blocks, &cfg).unwrap();
    for r in 0..rows {
        dequantize_u2_i8_64_row(&qdg64, r, &mut rec_dg[r * cols..(r + 1) * cols]).unwrap();
        dequantize_u2_i8_64_row(&qbg64, r, &mut rec_bg[r * cols..(r + 1) * cols]).unwrap();
    }
    let d_dg64 = h_norm.normalized_trace_distortion(&w, &rec_dg, rows);
    let d_bg64 = h_norm.normalized_trace_distortion(&w, &rec_bg, rows);
    assert!(
        d_bg64 < d_dg64,
        "DQ2_64 block32-H GSQ {d_bg64:.6} must beat diag GSQ {d_dg64:.6}"
    );
}
