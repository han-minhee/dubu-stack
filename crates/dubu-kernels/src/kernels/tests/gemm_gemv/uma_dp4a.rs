use super::super::common::*;
use crate::kernels::*;
use cubecl::prelude::*;
use dubu_core::core::{DType, dequantize_row, quantize_q8_0_row};

#[test]
fn gpu_roofline_b5_8_gemv_and_uprog24_parity() {
    let dev = test_device();
    let rows = 128usize;
    let cols = 256usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 23 + 5) % 89) as f32 - 44.0) * 0.012)
        .collect();

    // 1. Q8_0 x Q8_1 B=5, 8 (gemv_q8_0_q8_1_b5_8_kernel)
    if dev.supports_f16 {
        let mut raw = Vec::new();
        let mut w_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let rb = quantize_q8_0_row(&w[r * cols..(r + 1) * cols]).unwrap();
            dequantize_row(DType::Q8_0, &rb, &mut w_deq[r * cols..(r + 1) * cols]).unwrap();
            raw.extend_from_slice(&rb);
        }
        let rep = dubu_core::core::repack_q8_0_bytes(&raw, rows, cols, true).unwrap();
        let g_qs = dev.create_u32_from_vec_u8(rep.qs);
        let g_sc = dev.create_u32_from_vec_u8(rep.scales);
        for &batch in &[5usize, 8] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.029).sin() * 0.5)
                .collect();
            let gx = dev.create_f32(&x);
            let gx_qs = dev.empty_u32((batch * cols / 4).max(4));
            let gx_sc = dev.empty_f32((batch * cols / 32).max(1));
            let gout = dev.empty_f32(batch * rows);
            gemv::quantize_f32_to_q8_1(&dev, &gx, &gx_qs, &gx_sc, batch, cols);
            gemv::gemv_q8_0_q8_1_small_batch(
                &dev,
                &g_qs,
                &g_sc,
                &gx_qs,
                &gx_sc,
                &gout,
                rows,
                cols,
                rep.qs_row_stride_u32 as usize,
                rep.scales_per_row_u32 as usize,
                batch,
            );
            let got = dev.read_f32(&gout).unwrap();
            let exp = dubu_core::core::cpu_matvec_f32(&w_deq, &x, rows, cols, batch);
            let diff = max_abs_diff(&got, &exp);
            assert!(diff < 0.08, "Q8_0xQ8_1 B={batch} diff={diff}");
        }
    }

    // 2. U_PROG24 B=5, 8
    {
        let up = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
        let mut rec = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_uprog24_row(
                &up,
                r,
                &mut rec[r * cols..(r + 1) * cols],
                false,
            )
            .unwrap();
        }
        let g_hi = dev.create_u32(&up.plane_hi);
        let g_lo = dev.create_u32(&up.plane_lo);
        let g_sc = dev.create_u32(&up.scales);
        for &batch in &[5usize, 8] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.037).cos() * 0.6)
                .collect();
            let mut x_rot = x.clone();
            dubu_core::core::fwht_blocks32(&mut x_rot).unwrap();
            let gx = dev.create_f32(&x_rot);
            let gout = dev.empty_f32(batch * rows);
            quant::gemv_uprog24_batched_b2_8(
                &dev, &g_hi, &g_lo, &g_sc, &gx, &gout, rows, cols, batch,
            );
            let got = dev.read_f32(&gout).unwrap();
            let exp = dubu_core::core::cpu_matvec_f32(&rec, &x, rows, cols, batch);
            let diff = max_abs_diff(&got, &exp);
            assert!(diff < 1e-2, "uprog24 B={batch} diff={diff}");
        }
    }
}

#[cube(launch_unchecked)]
fn cmma8_smoke_kernel(a: &[f32], b: &[f32], out: &mut [f32]) {
    use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};

    let tid = UNIT_POS_X as usize;
    let mut sh_a = Shared::<[half::f16]>::new_slice(64usize);
    let mut sh_b = Shared::<[half::f16]>::new_slice(64usize);
    let mut sh_c = Shared::<[f32]>::new_slice(64usize);

    let mut i = tid;
    while i < 64usize {
        sh_a[i] = half::f16::cast_from(a[i]);
        sh_b[i] = half::f16::cast_from(b[i]);
        i += CUBE_DIM_X as usize;
    }
    sync_cube();

    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<half::f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<half::f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    cmma::load(&mut a_mat, sh_a.slice(0usize, 64usize), 8u32);
    cmma::load(&mut b_mat, sh_b.slice(0usize, 64usize), 8u32);
    cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
    cmma::store(
        sh_c.slice_mut(0usize, 64usize),
        &c_mat,
        8u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    let mut j = tid;
    while j < 64usize {
        out[j] = sh_c[j];
        j += CUBE_DIM_X as usize;
    }
}

#[test]
fn gpu_metal_cmma8_f16_f32_smoke() {
    let dev = test_device();
    if !dev.supports_cmma8_f16_f32 || dev.profile.plane_dim != 32 {
        return;
    }
    // RowMajor A[8,8] * ColMajor B[8,8] (= B_weights[N=8, K=8]^T)
    let a: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
    let b: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.19).cos() * 0.5).collect();
    let ga = dev.create_f32(&a);
    let gb = dev.create_f32(&b);
    let gout = dev.empty_f32(64);
    unsafe {
        cmma8_smoke_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(32),
            ga.as_arg(),
            gb.as_arg(),
            gout.as_arg(),
        );
    }
    dev.record_launch();
    let got = dev.read_f32(&gout).unwrap();
    let exp = dubu_core::core::cpu_matvec_f32(&b, &a, 8, 8, 8);
    let diff = max_abs_diff(&got, &exp);
    assert!(diff < 1e-2, "cmma8 smoke diff={diff}");
}

#[test]
fn uma_gemv_and_dp4a_all_formats_parity() {
    let dev = test_device();
    let (rows, cols) = (16usize, 128usize);
    let mut w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 43 + 7) % 101) as f32 - 50.0) * 0.018)
        .collect();
    // Inject an outlier per row to exercise U_SPQ3_LDLQ sparse BF16 rescue.
    for r in 0..rows {
        w[r * cols + (r * 7) % cols] = if r % 2 == 0 { 2.75 } else { -2.75 };
    }
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 17 + 3) % 47) as f32 - 23.0) * 0.025)
        .collect();
    let mut x_rot = x.clone();
    dubu_core::core::fwht_blocks32(&mut x_rot).unwrap();
    let g_xr = dev.create_f32(&x_rot);
    let g_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
    let g_xsc = dev.empty_f32(cols / 32);
    let g_xsm = dev.empty_u32(cols / 32);
    quant::fwht_rows_block32_q8_1_blocksum(&dev, &dev.create_f32(&x), &g_qs, &g_xsc, &g_xsm, cols);

    let matvec_cpu = |deq_row: &mut dyn FnMut(usize, &mut [f32])| -> Vec<f32> {
        let mut out = vec![0.0f32; rows];
        let mut buf = vec![0.0f32; cols];
        for (r, out_slot) in out.iter_mut().enumerate().take(rows) {
            deq_row(r, &mut buf);
            *out_slot = buf.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        }
        out
    };

    // U2_I8
    let u2 = dubu_core::core::quantize_u2_i8(&w, rows, cols).unwrap();
    let g_u2_b2 = dev.create_u32(&u2.plane_b2);
    let g_u2_sc = dev.create_u32(&u2.scales);
    let g_out = dev.empty_f32(rows);
    quant::gemv_u2_i8(&dev, &g_u2_b2, &g_u2_sc, &g_xr, &g_out, rows, cols);
    let cpu_u2 =
        matvec_cpu(&mut |r, dst| dubu_core::core::dequantize_u2_i8_row(&u2, r, dst).unwrap());
    let gpu_u2 = dev.read_f32(&g_out).unwrap();
    assert!(max_abs_diff(&gpu_u2, &cpu_u2) < 2e-2);
    quant::gemv_u2_i8_q8_1_dp4a(
        &dev, &g_u2_b2, &g_u2_sc, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols, false,
    );
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2) < 0.12);

    // U2_I8_64
    let u2_64 = dubu_core::core::quantize_u2_i8_64(&w, rows, cols).unwrap();
    let g_u2_64_b2 = dev.create_u32(&u2_64.plane_b2);
    let g_u2_64_sc = dev.create_u32(&u2_64.scales);
    quant::gemv_u2_i8_64(&dev, &g_u2_64_b2, &g_u2_64_sc, &g_xr, &g_out, rows, cols);
    let cpu_u2_64 =
        matvec_cpu(&mut |r, dst| dubu_core::core::dequantize_u2_i8_64_row(&u2_64, r, dst).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2_64) < 2e-2);
    quant::gemv_u2_i8_q8_1_dp4a(
        &dev,
        &g_u2_64_b2,
        &g_u2_64_sc,
        &g_qs,
        &g_xsc,
        &g_xsm,
        &g_out,
        rows,
        cols,
        true,
    );
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2_64) < 0.12);

    // U3_SLICED (2b prefix + 3b full)
    let u3 = dubu_core::core::quantize_u3_sliced(&w, rows, cols).unwrap();
    let g_u3_b2 = dev.create_u32(&u3.plane_b2);
    let g_u3_b1 = dev.create_u32(&u3.plane_b1);
    let g_u3_sc = dev.create_u32(&u3.scales);
    for prefix_2b in [true, false] {
        quant::gemv_u3_sliced(
            &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_xr, &g_out, rows, cols, prefix_2b,
        );
        let cpu_u3 = matvec_cpu(&mut |r, dst| {
            dubu_core::core::dequantize_u3_sliced_row(&u3, r, dst, prefix_2b).unwrap()
        });
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u3) < 2e-2);
        quant::gemv_u3_sliced_q8_1_dp4a(
            &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols,
            prefix_2b,
        );
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u3) < 0.15);
    }

    // U_SPQ3_LDLQ
    let spq = dubu_core::core::quantize_uspq3_ldlq(&w, rows, cols).unwrap();
    let g_spq_b2 = dev.create_u32(&spq.dense.plane_b2);
    let g_spq_b1 = dev.create_u32(&spq.dense.plane_b1);
    let g_spq_sc = dev.create_u32(&spq.dense.scales);
    let g_spq_out = dev.create_u32(&spq.outliers);
    quant::gemv_uspq3_ldlq(
        &dev, &g_spq_b2, &g_spq_b1, &g_spq_sc, &g_spq_out, &g_xr, &g_out, rows, cols,
    );
    let cpu_spq =
        matvec_cpu(&mut |r, dst| dubu_core::core::dequantize_uspq3_ldlq_row(&spq, r, dst).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_spq) < 2e-2);
    quant::gemv_uspq3_ldlq_q8_1_dp4a(
        &dev, &g_spq_b2, &g_spq_b1, &g_spq_sc, &g_spq_out, &g_qs, &g_xsc, &g_xsm, &g_out, rows,
        cols,
    );
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_spq) < 0.18);

    // U_RES24 (draft + full)
    let r24 = dubu_core::core::quantize_ures24(&w, rows, cols).unwrap();
    let g_r24_pb = dev.create_u32(&r24.plane_base);
    let g_r24_sb = dev.create_u32(&r24.scales_base);
    let g_r24_pr = dev.create_u32(&r24.plane_res);
    let g_r24_sr = dev.create_u32(&r24.scales_res);
    quant::gemv_ures24_draft(&dev, &g_r24_pb, &g_r24_sb, &g_xr, &g_out, rows, cols);
    let cpu_r24_d = matvec_cpu(&mut |r, dst| {
        dubu_core::core::dequantize_ures24_row(&r24, r, dst, true).unwrap()
    });
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_r24_d) < 2e-2);
    quant::gemv_ures24(
        &dev, &g_r24_pb, &g_r24_sb, &g_r24_pr, &g_r24_sr, &g_xr, &g_out, rows, cols,
    );
    let cpu_r24_f = matvec_cpu(&mut |r, dst| {
        dubu_core::core::dequantize_ures24_row(&r24, r, dst, false).unwrap()
    });
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_r24_f) < 2e-2);
    quant::gemv_ures24_q8_1_dp4a(
        &dev, &g_r24_pb, &g_r24_sb, &g_r24_pr, &g_r24_sr, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols,
    );
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_r24_f) < 0.25);

    // U_PROG45 (4b + 5b)
    let p45 = dubu_core::core::quantize_uprog45(&w, rows, cols).unwrap();
    let g_45_b4 = dev.create_u32(&p45.plane_b4);
    let g_45_b1 = dev.create_u32(&p45.plane_b1);
    let g_45_sc = dev.create_u32(&p45.scales);
    for p4 in [true, false] {
        quant::gemv_uprog45(
            &dev, &g_45_b4, &g_45_b1, &g_45_sc, &g_xr, &g_out, rows, cols, p4,
        );
        let cpu_45 = matvec_cpu(&mut |r, dst| {
            dubu_core::core::dequantize_uprog45_row(&p45, r, dst, p4).unwrap()
        });
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_45) < 2e-2);
        quant::gemv_uprog45_q8_1_dp4a(
            &dev, &g_45_b4, &g_45_b1, &g_45_sc, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols, p4,
        );
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_45) < 0.25);
    }

    // U_PROG46 (4b / 5b / 6b)
    let p46 = dubu_core::core::quantize_uprog46(&w, rows, cols).unwrap();
    let g_46_b4 = dev.create_u32(&p46.plane_b4);
    let g_46_b2 = dev.create_u32(&p46.plane_b2);
    let g_46_sc = dev.create_u32(&p46.scales);
    for pb in [4u8, 5, 6] {
        quant::gemv_uprog46(
            &dev, &g_46_b4, &g_46_b2, &g_46_sc, &g_xr, &g_out, rows, cols, pb,
        );
        let cpu_46 = matvec_cpu(&mut |r, dst| {
            dubu_core::core::dequantize_uprog46_row(&p46, r, dst, pb).unwrap()
        });
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_46) < 2e-2);
        quant::gemv_uprog46_q8_1_dp4a(
            &dev, &g_46_b4, &g_46_b2, &g_46_sc, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols, pb,
        );
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_46) < 0.25);
    }

    // U8_H
    let u8h = dubu_core::core::quantize_u8_h(&w, rows, cols).unwrap();
    let g_u8_qs = dev.create_u32(&u8h.qs);
    let g_u8_sc = dev.create_u32(&u8h.scales);
    quant::gemv_u8_h(&dev, &g_u8_qs, &g_u8_sc, &g_xr, &g_out, rows, cols);
    let cpu_u8 =
        matvec_cpu(&mut |r, dst| dubu_core::core::dequantize_u8_h_row(&u8h, r, dst).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u8) < 2e-2);
    quant::gemv_u8_h_q8_1_dp4a(&dev, &g_u8_qs, &g_u8_sc, &g_qs, &g_xsc, &g_out, rows, cols);
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u8) < 0.25);
}

#[test]
fn uma_prefill_gemm_all_formats_parity() {
    let dev = test_device();
    let (batch, rows, cols) = (32usize, 32usize, 128usize);
    let mut w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 31 + 11) % 83) as f32 - 41.0) * 0.02)
        .collect();
    for r in 0..rows {
        w[r * cols + (r * 3) % cols] = if r % 2 == 0 { 2.5 } else { -2.5 };
    }
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| (((i * 23 + 9) % 59) as f32 - 29.0) * 0.022)
        .collect();
    let mut x_rot = x.clone();
    dubu_core::core::fwht_blocks32(&mut x_rot).unwrap();
    let g_xr = dev.create_f32(&x_rot);
    let g_out = dev.empty_f32(batch * rows);

    let matmul_cpu = |deq_row: &mut dyn FnMut(usize, &mut [f32])| -> Vec<f32> {
        let mut w_full = vec![0.0f32; rows * cols];
        for r in 0..rows {
            deq_row(r, &mut w_full[r * cols..(r + 1) * cols]);
        }
        let mut out = vec![0.0f32; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                out[b * rows + r] = w_full[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x[b * cols..(b + 1) * cols].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }
        out
    };

    let u2 = dubu_core::core::quantize_u2_i8(&w, rows, cols).unwrap();
    quant::gemm_u2_i8(
        &dev,
        &dev.create_u32(&u2.plane_b2),
        &dev.create_u32(&u2.scales),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_u2 = matmul_cpu(&mut |r, d| dubu_core::core::dequantize_u2_i8_row(&u2, r, d).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_u2) < 5e-2);

    let u2_64 = dubu_core::core::quantize_u2_i8_64(&w, rows, cols).unwrap();
    quant::gemm_u2_i8_64(
        &dev,
        &dev.create_u32(&u2_64.plane_b2),
        &dev.create_u32(&u2_64.scales),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_u2_64 =
        matmul_cpu(&mut |r, d| dubu_core::core::dequantize_u2_i8_64_row(&u2_64, r, d).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_u2_64) < 5e-2);

    let u3 = dubu_core::core::quantize_u3_sliced(&w, rows, cols).unwrap();
    quant::gemm_u3_sliced(
        &dev,
        &dev.create_u32(&u3.plane_b2),
        &dev.create_u32(&u3.plane_b1),
        &dev.create_u32(&u3.scales),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_u3 = matmul_cpu(&mut |r, d| {
        dubu_core::core::dequantize_u3_sliced_row(&u3, r, d, false).unwrap()
    });
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_u3) < 5e-2);

    let spq = dubu_core::core::quantize_uspq3_ldlq(&w, rows, cols).unwrap();
    quant::gemm_uspq3_ldlq(
        &dev,
        &dev.create_u32(&spq.dense.plane_b2),
        &dev.create_u32(&spq.dense.plane_b1),
        &dev.create_u32(&spq.dense.scales),
        &dev.create_u32(&spq.outliers),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_spq =
        matmul_cpu(&mut |r, d| dubu_core::core::dequantize_uspq3_ldlq_row(&spq, r, d).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_spq) < 5e-2);

    let r24 = dubu_core::core::quantize_ures24(&w, rows, cols).unwrap();
    quant::gemm_ures24(
        &dev,
        &dev.create_u32(&r24.plane_base),
        &dev.create_u32(&r24.scales_base),
        &dev.create_u32(&r24.plane_res),
        &dev.create_u32(&r24.scales_res),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_r24 =
        matmul_cpu(&mut |r, d| dubu_core::core::dequantize_ures24_row(&r24, r, d, false).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_r24) < 5e-2);

    let p45 = dubu_core::core::quantize_uprog45(&w, rows, cols).unwrap();
    quant::gemm_uprog45(
        &dev,
        &dev.create_u32(&p45.plane_b4),
        &dev.create_u32(&p45.plane_b1),
        &dev.create_u32(&p45.scales),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_p45 =
        matmul_cpu(&mut |r, d| dubu_core::core::dequantize_uprog45_row(&p45, r, d, false).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_p45) < 5e-2);

    let p46 = dubu_core::core::quantize_uprog46(&w, rows, cols).unwrap();
    quant::gemm_uprog46(
        &dev,
        &dev.create_u32(&p46.plane_b4),
        &dev.create_u32(&p46.plane_b2),
        &dev.create_u32(&p46.scales),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_p46 =
        matmul_cpu(&mut |r, d| dubu_core::core::dequantize_uprog46_row(&p46, r, d, 6).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_p46) < 5e-2);

    let u8h = dubu_core::core::quantize_u8_h(&w, rows, cols).unwrap();
    quant::gemm_u8_h(
        &dev,
        &dev.create_u32(&u8h.qs),
        &dev.create_u32(&u8h.scales),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_u8h = matmul_cpu(&mut |r, d| dubu_core::core::dequantize_u8_h_row(&u8h, r, d).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_u8h) < 5e-2);
}

#[test]
fn gemv_uprog24_uprog45_multiwave_small_rows_parity() {
    let dev = test_device();
    for &(rows, cols) in &[
        (24usize, 2048usize),
        (260usize, 2048usize),
        (72usize, 3072usize),
    ] {
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37 + 13) % 89) as f32 - 44.0) * 0.015)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 29 + 7) % 67) as f32 - 33.0) * 0.025)
            .collect();
        let gx = dev.create_f32(&x);
        let g_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
        let g_sc = dev.empty_f32(cols / 32);
        let g_sm = dev.empty_u32(cols / 32);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &gx, &g_qs, &g_sc, &g_sm, cols);

        let g_mw = dev.empty_f32(rows);
        let g_rp = dev.empty_f32(rows);

        let q24 = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
        let g24_hi = dev.create_u32(&q24.plane_hi);
        let g24_lo = dev.create_u32(&q24.plane_lo);
        let g24_sc = dev.create_u32(&q24.scales);
        quant::gemv_uprog24_full_q8_1_blocksum_dp4a(
            &dev, &g24_hi, &g24_lo, &g24_sc, &g_qs, &g_sc, &g_sm, &g_mw, rows, cols,
        );
        quant::gemv_uprog24_full_q8_1_blocksum_dp4a_rp_only(
            &dev, &g24_hi, &g24_lo, &g24_sc, &g_qs, &g_sc, &g_sm, &g_rp, rows, cols,
        );
        let d24 = max_abs_diff(&dev.read_f32(&g_mw).unwrap(), &dev.read_f32(&g_rp).unwrap());
        assert!(d24 < 1e-4, "uprog24 mw vs rp ({rows}x{cols}) diff={d24}");

        let q45 = dubu_core::core::quantize_uprog45(&w, rows, cols).unwrap();
        let g45_b4 = dev.create_u32(&q45.plane_b4);
        let g45_b1 = dev.create_u32(&q45.plane_b1);
        let g45_sc = dev.create_u32(&q45.scales);
        quant::gemv_uprog45_q8_1_dp4a(
            &dev, &g45_b4, &g45_b1, &g45_sc, &g_qs, &g_sc, &g_sm, &g_mw, rows, cols, false,
        );
        quant::gemv_uprog45_q8_1_dp4a_rp_only(
            &dev, &g45_b4, &g45_b1, &g45_sc, &g_qs, &g_sc, &g_sm, &g_rp, rows, cols, false,
        );
        let d45 = max_abs_diff(&dev.read_f32(&g_mw).unwrap(), &dev.read_f32(&g_rp).unwrap());
        assert!(d45 < 1e-4, "uprog45 mw vs rp ({rows}x{cols}) diff={d45}");
    }
}

#[test]
fn gemv_uprog24_offset_parity() {
    let dev = test_device();
    let (n_groups, g_in, g_rank) = (4usize, 128usize, 64usize);
    let total_in = n_groups * g_in;
    let total_out = n_groups * g_rank;
    let x: Vec<f32> = (0..total_in)
        .map(|i| (((i * 23 + 9) % 71) as f32 - 35.0) * 0.03)
        .collect();
    let gx = dev.create_f32(&x);
    let g_qs = dev.empty_u32((total_in / 4).next_multiple_of(4));
    let g_sc = dev.empty_f32(total_in / 32);
    let g_sm = dev.empty_u32(total_in / 32);
    quant::fwht_rows_block32_q8_1_blocksum(&dev, &gx, &g_qs, &g_sc, &g_sm, total_in);

    let g_out_off = dev.empty_f32(total_out);
    let mut ref_all = Vec::with_capacity(total_out);
    for g in 0..n_groups {
        let w: Vec<f32> = (0..g_rank * g_in)
            .map(|i| (((i + g * 19) * 31 % 67) as f32 - 33.0) * 0.02)
            .collect();
        let q = dubu_core::core::quantize_uprog24(&w, g_rank, g_in).unwrap();
        let ghi = dev.create_u32(&q.plane_hi);
        let glo = dev.create_u32(&q.plane_lo);
        let gsc = dev.create_u32(&q.scales);

        quant::gemv_uprog24_full_q8_1_blocksum_dp4a_offset(
            &dev,
            &ghi,
            &glo,
            &gsc,
            &g_qs,
            &g_sc,
            &g_sm,
            &g_out_off,
            g_rank,
            g_in,
            g * (g_in / 32),
            g * g_rank,
        );

        let gx_sl = dev.create_f32(&x[g * g_in..(g + 1) * g_in]);
        let qs_sl = dev.empty_u32((g_in / 4).next_multiple_of(4));
        let sc_sl = dev.empty_f32(g_in / 32);
        let sm_sl = dev.empty_u32(g_in / 32);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &gx_sl, &qs_sl, &sc_sl, &sm_sl, g_in);
        let g_out_sl = dev.empty_f32(g_rank);
        quant::gemv_uprog24_full_q8_1_blocksum_dp4a_rp_only(
            &dev, &ghi, &glo, &gsc, &qs_sl, &sc_sl, &sm_sl, &g_out_sl, g_rank, g_in,
        );
        ref_all.extend_from_slice(&dev.read_f32(&g_out_sl).unwrap());
    }
    let got = dev.read_f32(&g_out_off).unwrap();
    let d = max_abs_diff(&got, &ref_all);
    assert!(d < 1e-5, "gemv_uprog24_offset_parity diff={d}");
}
