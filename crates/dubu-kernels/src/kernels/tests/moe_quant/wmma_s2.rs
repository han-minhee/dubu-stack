use super::super::common::*;
use crate::kernels::*;

#[test]
fn uma_wmma_k64_and_rq_grouped_moe_wmma_parity() {
    let dev = test_device();
    if !dev.supports_cmma_f16_f32 || dev.profile.plane_dim != 32 || dev.plane_size_min < 32 {
        return;
    }

    // 1. UMA WMMA 64x64x64 (wgs_64 >= 64) and 32x32x64 (wgs_64 < 64) parity across formats.
    for &(batch, rows, cols) in &[(64usize, 512usize, 256usize), (37usize, 192usize, 128usize)] {
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17 + 3) % 59) as f32 - 29.0) * 0.015)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 23 + 7) % 43) as f32 - 21.0) * 0.02)
            .collect();
        let mut x_rot = x.clone();
        dubu_core::core::fwht_blocks32(&mut x_rot).unwrap();
        let g_x = dev.create_f32(&x_rot);
        let g_out = dev.empty_f32(batch * rows);
        let cpu_ref = |w_deq: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; batch * rows];
            for t in 0..batch {
                for r in 0..rows {
                    let s: f32 = x[t * cols..(t + 1) * cols]
                        .iter()
                        .zip(&w_deq[r * cols..(r + 1) * cols])
                        .map(|(a, b)| a * b)
                        .sum();
                    out[t * rows + r] = s;
                }
            }
            out
        };

        // U2_I8
        let q2 = dubu_core::core::quantize_u2_i8(&w, rows, cols).unwrap();
        let mut w2 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_u2_i8_row(&q2, r, &mut w2[r * cols..(r + 1) * cols])
                .unwrap();
        }
        let g_b2 = dev.create_u32(&q2.plane_b2);
        let g_sc = dev.create_u32(&q2.scales);
        quant::gemm_u2_i8(&dev, &g_b2, &g_sc, &g_x, &g_out, batch, rows, cols);
        let got = dev.read_f32(&g_out).unwrap();
        let diff = max_abs_diff(&got, &cpu_ref(&w2));
        assert!(
            diff < 2e-2,
            "u2_i8 wmma ({batch}x{rows}x{cols}) diff={diff}"
        );

        // U3_SLICED
        let q3 = dubu_core::core::quantize_u3_sliced(&w, rows, cols).unwrap();
        let mut w3 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_u3_sliced_row(
                &q3,
                r,
                &mut w3[r * cols..(r + 1) * cols],
                false,
            )
            .unwrap();
        }
        let g_b2 = dev.create_u32(&q3.plane_b2);
        let g_b1 = dev.create_u32(&q3.plane_b1);
        let g_sc = dev.create_u32(&q3.scales);
        quant::gemm_u3_sliced(&dev, &g_b2, &g_b1, &g_sc, &g_x, &g_out, batch, rows, cols);
        let got = dev.read_f32(&g_out).unwrap();
        let diff = max_abs_diff(&got, &cpu_ref(&w3));
        assert!(
            diff < 2e-2,
            "u3_sliced wmma ({batch}x{rows}x{cols}) diff={diff}"
        );

        // U_PROG45
        let q45 = dubu_core::core::quantize_uprog45(&w, rows, cols).unwrap();
        let mut w45 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_uprog45_row(
                &q45,
                r,
                &mut w45[r * cols..(r + 1) * cols],
                false,
            )
            .unwrap();
        }
        let g_b4 = dev.create_u32(&q45.plane_b4);
        let g_b1 = dev.create_u32(&q45.plane_b1);
        let g_sc = dev.create_u32(&q45.scales);
        quant::gemm_uprog45(&dev, &g_b4, &g_b1, &g_sc, &g_x, &g_out, batch, rows, cols);
        let got = dev.read_f32(&g_out).unwrap();
        let diff = max_abs_diff(&got, &cpu_ref(&w45));
        assert!(
            diff < 2e-2,
            "uprog45 wmma ({batch}x{rows}x{cols}) diff={diff}"
        );

        // U_PROG46
        let q46 = dubu_core::core::quantize_uprog46(&w, rows, cols).unwrap();
        let mut w46 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_uprog46_row(&q46, r, &mut w46[r * cols..(r + 1) * cols], 6)
                .unwrap();
        }
        let g_b4 = dev.create_u32(&q46.plane_b4);
        let g_b2 = dev.create_u32(&q46.plane_b2);
        let g_sc = dev.create_u32(&q46.scales);
        quant::gemm_uprog46(&dev, &g_b4, &g_b2, &g_sc, &g_x, &g_out, batch, rows, cols);
        let got = dev.read_f32(&g_out).unwrap();
        let diff = max_abs_diff(&got, &cpu_ref(&w46));
        assert!(
            diff < 2e-2,
            "uprog46 wmma ({batch}x{rows}x{cols}) diff={diff}"
        );

        // U8_H
        let q8 = dubu_core::core::quantize_u8_h(&w, rows, cols).unwrap();
        let mut w8 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_u8_h_row(&q8, r, &mut w8[r * cols..(r + 1) * cols])
                .unwrap();
        }
        let g_qs = dev.create_u32(&q8.qs);
        let g_sc = dev.create_u32(&q8.scales);
        quant::gemm_u8_h(&dev, &g_qs, &g_sc, &g_x, &g_out, batch, rows, cols);
        let got = dev.read_f32(&g_out).unwrap();
        let diff = max_abs_diff(&got, &cpu_ref(&w8));
        assert!(diff < 2e-2, "u8_h wmma ({batch}x{rows}x{cols}) diff={diff}");
    }

    // 2. Grouped tile-16 WMMA MoE parity for U3_SLICED & U2_I8 (gated act=0 & ungated act=4).
    let (batch, n_exp, h, d_ff, k_used) = (32usize, 4usize, 128usize, 128usize, 2usize);
    let x: Vec<f32> = (0..batch * h)
        .map(|i| (((i * 29 + 5) % 41) as f32 - 20.0) * 0.025)
        .collect();
    let mut x_rot = x.clone();
    dubu_core::core::fwht_blocks32(&mut x_rot).unwrap();
    let mut e_idx = Vec::with_capacity(batch * k_used);
    let mut e_w = Vec::with_capacity(batch * k_used);
    for t in 0..batch {
        let e0 = (t % n_exp) as u32;
        let e1 = ((t + 1) % n_exp) as u32;
        e_idx.push(e0);
        e_idx.push(e1);
        e_w.push(0.6);
        e_w.push(0.4);
    }
    let (mut g3_b2, mut g3_b1, mut g3_sc) = (Vec::new(), Vec::new(), Vec::new());
    let (mut u3_b2, mut u3_b1, mut u3_sc) = (Vec::new(), Vec::new(), Vec::new());
    let (mut d3_b2, mut d3_b1, mut d3_sc) = (Vec::new(), Vec::new(), Vec::new());
    let (mut g2_b2, mut g2_sc) = (Vec::new(), Vec::new());
    let (mut u2_b2, mut u2_sc) = (Vec::new(), Vec::new());
    let (mut d2_b2, mut d2_sc) = (Vec::new(), Vec::new());
    let mut gw3 = vec![vec![0.0f32; d_ff * h]; n_exp];
    let mut uw3 = vec![vec![0.0f32; d_ff * h]; n_exp];
    let mut dw3 = vec![vec![0.0f32; h * d_ff]; n_exp];
    let mut gw2 = vec![vec![0.0f32; d_ff * h]; n_exp];
    let mut uw2 = vec![vec![0.0f32; d_ff * h]; n_exp];
    let mut dw2 = vec![vec![0.0f32; h * d_ff]; n_exp];
    for e in 0..n_exp {
        let gw: Vec<f32> = (0..d_ff * h)
            .map(|i| (((i + e * 13) * 19 % 61) as f32 - 30.0) * 0.015)
            .collect();
        let uw: Vec<f32> = (0..d_ff * h)
            .map(|i| (((i + e * 7) * 23 % 53) as f32 - 26.0) * 0.015)
            .collect();
        let dw: Vec<f32> = (0..h * d_ff)
            .map(|i| (((i + e * 11) * 17 % 47) as f32 - 23.0) * 0.015)
            .collect();
        let qg3 = dubu_core::core::quantize_u3_sliced(&gw, d_ff, h).unwrap();
        let qu3 = dubu_core::core::quantize_u3_sliced(&uw, d_ff, h).unwrap();
        let qd3 = dubu_core::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
        g3_b2.extend_from_slice(&qg3.plane_b2);
        g3_b1.extend_from_slice(&qg3.plane_b1);
        g3_sc.extend_from_slice(&qg3.scales);
        u3_b2.extend_from_slice(&qu3.plane_b2);
        u3_b1.extend_from_slice(&qu3.plane_b1);
        u3_sc.extend_from_slice(&qu3.scales);
        d3_b2.extend_from_slice(&qd3.plane_b2);
        d3_b1.extend_from_slice(&qd3.plane_b1);
        d3_sc.extend_from_slice(&qd3.scales);
        let qg2 = dubu_core::core::quantize_u2_i8(&gw, d_ff, h).unwrap();
        let qu2 = dubu_core::core::quantize_u2_i8(&uw, d_ff, h).unwrap();
        let qd2 = dubu_core::core::quantize_u2_i8(&dw, h, d_ff).unwrap();
        g2_b2.extend_from_slice(&qg2.plane_b2);
        g2_sc.extend_from_slice(&qg2.scales);
        u2_b2.extend_from_slice(&qu2.plane_b2);
        u2_sc.extend_from_slice(&qu2.scales);
        d2_b2.extend_from_slice(&qd2.plane_b2);
        d2_sc.extend_from_slice(&qd2.scales);
        for r in 0..d_ff {
            dubu_core::core::dequantize_u3_sliced_row(
                &qg3,
                r,
                &mut gw3[e][r * h..(r + 1) * h],
                false,
            )
            .unwrap();
            dubu_core::core::dequantize_u3_sliced_row(
                &qu3,
                r,
                &mut uw3[e][r * h..(r + 1) * h],
                false,
            )
            .unwrap();
            dubu_core::core::dequantize_u2_i8_row(&qg2, r, &mut gw2[e][r * h..(r + 1) * h])
                .unwrap();
            dubu_core::core::dequantize_u2_i8_row(&qu2, r, &mut uw2[e][r * h..(r + 1) * h])
                .unwrap();
        }
        for r in 0..h {
            dubu_core::core::dequantize_u3_sliced_row(
                &qd3,
                r,
                &mut dw3[e][r * d_ff..(r + 1) * d_ff],
                false,
            )
            .unwrap();
            dubu_core::core::dequantize_u2_i8_row(&qd2, r, &mut dw2[e][r * d_ff..(r + 1) * d_ff])
                .unwrap();
        }
    }
    let cpu_moe = |gw: &[Vec<f32>], uw: &[Vec<f32>], dw: &[Vec<f32>], ungated: bool, limit: f32| {
        let mut out = vec![0.0f32; batch * h];
        for t in 0..batch {
            for s in 0..k_used {
                let e = e_idx[t * k_used + s] as usize;
                let wt = e_w[t * k_used + s];
                let mut act = vec![0.0f32; d_ff];
                for r in 0..d_ff {
                    let uv: f32 = uw[e][r * h..(r + 1) * h]
                        .iter()
                        .zip(&x[t * h..(t + 1) * h])
                        .map(|(a, b)| a * b)
                        .sum();
                    if ungated {
                        act[r] = if uv > 0.0 {
                            let c = limit * (uv / limit).tanh();
                            c * c
                        } else {
                            0.0
                        };
                    } else {
                        let gv: f32 = gw[e][r * h..(r + 1) * h]
                            .iter()
                            .zip(&x[t * h..(t + 1) * h])
                            .map(|(a, b)| a * b)
                            .sum();
                        act[r] = (gv / (1.0 + (-gv).exp())) * uv;
                    }
                }
                for r in 0..h {
                    let dv: f32 = dw[e][r * d_ff..(r + 1) * d_ff]
                        .iter()
                        .zip(&act)
                        .map(|(a, b)| a * b)
                        .sum();
                    out[t * h + r] += wt * dv;
                }
            }
        }
        out
    };

    let g_x = dev.create_f32(&x_rot);
    let g_ti = dev.create_u32(&e_idx);
    let g_tw = dev.create_f32(&e_w);
    let g_act = dev.empty_f32(batch * k_used * d_ff);
    let g_slot = dev.empty_f32(batch * k_used * h);
    let g_out = dev.empty_f32(batch * h);
    let g_tm = dev.empty_u32(600 * 34);
    let g_tc = dev.empty_u32(1);

    let (dg3_b2, dg3_b1, dg3_sc) = (
        dev.create_u32(&g3_b2),
        dev.create_u32(&g3_b1),
        dev.create_u32(&g3_sc),
    );
    let (du3_b2, du3_b1, du3_sc) = (
        dev.create_u32(&u3_b2),
        dev.create_u32(&u3_b1),
        dev.create_u32(&u3_sc),
    );
    let (dd3_b2, dd3_b1, dd3_sc) = (
        dev.create_u32(&d3_b2),
        dev.create_u32(&d3_b1),
        dev.create_u32(&d3_sc),
    );
    assert!(moe::moe_forward_u3_sliced_grouped_wmma(
        &dev,
        &dg3_b2,
        &dg3_b1,
        &dg3_sc,
        &du3_b2,
        &du3_b1,
        &du3_sc,
        &dd3_b2,
        &dd3_b1,
        &dd3_sc,
        &g_x,
        &g_ti,
        &g_tw,
        &g_act,
        None,
        Some(&g_slot),
        Some((&g_tm, &g_tc)),
        &g_out,
        batch,
        h,
        d_ff,
        k_used,
        1.0,
        0.0,
        0,
    ));
    let got = dev.read_f32(&g_out).unwrap();
    let d3g = max_abs_diff(&got, &cpu_moe(&gw3, &uw3, &dw3, false, 0.0));
    assert!(d3g < 2e-2, "u3_sliced grouped wmma gated diff={d3g}");

    assert!(moe::moe_forward_u3_sliced_grouped_wmma(
        &dev,
        &du3_b2,
        &du3_b1,
        &du3_sc,
        &du3_b2,
        &du3_b1,
        &du3_sc,
        &dd3_b2,
        &dd3_b1,
        &dd3_sc,
        &g_x,
        &g_ti,
        &g_tw,
        &g_act,
        None,
        Some(&g_slot),
        Some((&g_tm, &g_tc)),
        &g_out,
        batch,
        h,
        d_ff,
        k_used,
        0.0,
        10.0,
        4,
    ));
    let got = dev.read_f32(&g_out).unwrap();
    let d3u = max_abs_diff(&got, &cpu_moe(&gw3, &uw3, &dw3, true, 10.0));
    assert!(d3u < 2e-2, "u3_sliced grouped wmma ungated diff={d3u}");

    let (dg2_b2, dg2_sc) = (dev.create_u32(&g2_b2), dev.create_u32(&g2_sc));
    let (du2_b2, du2_sc) = (dev.create_u32(&u2_b2), dev.create_u32(&u2_sc));
    let (dd2_b2, dd2_sc) = (dev.create_u32(&d2_b2), dev.create_u32(&d2_sc));
    assert!(moe::moe_forward_u2_i8_grouped_wmma(
        &dev,
        &dg2_b2,
        &dg2_sc,
        &du2_b2,
        &du2_sc,
        &dd2_b2,
        &dd2_sc,
        &g_x,
        &g_ti,
        &g_tw,
        &g_act,
        None,
        Some(&g_slot),
        Some((&g_tm, &g_tc)),
        &g_out,
        batch,
        h,
        d_ff,
        k_used,
        1.0,
        0.0,
        0,
    ));
    let got = dev.read_f32(&g_out).unwrap();
    let d2g = max_abs_diff(&got, &cpu_moe(&gw2, &uw2, &dw2, false, 0.0));
    assert!(d2g < 2e-2, "u2_i8 grouped wmma gated diff={d2g}");

    assert!(moe::moe_forward_u2_i8_grouped_wmma(
        &dev,
        &du2_b2,
        &du2_sc,
        &du2_b2,
        &du2_sc,
        &dd2_b2,
        &dd2_sc,
        &g_x,
        &g_ti,
        &g_tw,
        &g_act,
        None,
        Some(&g_slot),
        Some((&g_tm, &g_tc)),
        &g_out,
        batch,
        h,
        d_ff,
        k_used,
        0.0,
        10.0,
        4,
    ));
    let got = dev.read_f32(&g_out).unwrap();
    let d2u = max_abs_diff(&got, &cpu_moe(&gw2, &uw2, &dw2, true, 10.0));
    assert!(d2u < 2e-2, "u2_i8 grouped wmma ungated diff={d2u}");
}

#[test]
fn moe_down_rq_and_pair_two_blocksum_parity() {
    let dev = test_device();
    if !dev.supports_native_dp4a || !dev.supports_f16 || !dev.has_fixed_plane_dim(32) {
        return;
    }
    let h = 128usize;
    let n_exp = 4usize;
    let k_used = 4usize;
    let batch = 1usize;
    let e_idx = [1u32, 3, 0, 2];
    let e_w = [0.40f32, 0.25, 0.20, 0.15];
    let g_idx = dev.create_u32(&e_idx);
    let g_w = dev.create_f32(&e_w);

    for &d_ff in &[512usize, 1024usize, 1536usize] {
        let x: Vec<f32> = (0..h)
            .map(|i| (((i * 29 + 5) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let g_x = dev.create_f32(&x);
        let g_xqs = dev.empty_u32((h / 4).next_multiple_of(4));
        let g_xsc = dev.empty_f32(h / 32);
        let g_xsm = dev.empty_u32(h / 32);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &g_x, &g_xqs, &g_xsc, &g_xsm, h);
        let mut x_rot = x.clone();
        dubu_core::core::fwht_blocks32(&mut x_rot).unwrap();
        let g_x_rot = dev.create_f32(&x_rot);

        let g_aqs = dev.empty_u32((k_used * d_ff / 4).next_multiple_of(4));
        let g_asc = dev.empty_f32(k_used * d_ff / 32);
        let g_asm = dev.empty_u32(k_used * d_ff / 32);
        let g_out_q8 = dev.empty_f32(h);
        let g_out_f32 = dev.empty_f32(h);
        let g_act_f32 = dev.empty_f32(k_used * d_ff);
        let g_act_rot = dev.empty_f32(k_used * d_ff);

        // Build U3Sliced experts.
        let (mut gu3_b2, mut gu3_b1, mut gu3_sc) = (Vec::new(), Vec::new(), Vec::new());
        let (mut uu3_b2, mut uu3_b1, mut uu3_sc) = (Vec::new(), Vec::new(), Vec::new());
        let (mut du3_b2, mut du3_b1, mut du3_sc) = (Vec::new(), Vec::new(), Vec::new());
        // Build UProg24 experts.
        let (mut g24_hi, mut g24_lo, mut g24_sc) = (Vec::new(), Vec::new(), Vec::new());
        let (mut u24_hi, mut u24_lo, mut u24_sc) = (Vec::new(), Vec::new(), Vec::new());
        let (mut d24_hi, mut d24_lo, mut d24_sc) = (Vec::new(), Vec::new(), Vec::new());

        for e in 0..n_exp {
            let gw: Vec<f32> = (0..d_ff * h)
                .map(|i| (((i + e * 13) * 19 % 61) as f32 - 30.0) * 0.015)
                .collect();
            let uw: Vec<f32> = (0..d_ff * h)
                .map(|i| (((i + e * 7) * 23 % 53) as f32 - 26.0) * 0.015)
                .collect();
            let dw: Vec<f32> = (0..h * d_ff)
                .map(|i| (((i + e * 11) * 17 % 47) as f32 - 23.0) * 0.015)
                .collect();
            let qg3 = dubu_core::core::quantize_u3_sliced(&gw, d_ff, h).unwrap();
            let qu3 = dubu_core::core::quantize_u3_sliced(&uw, d_ff, h).unwrap();
            let qd3 = dubu_core::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
            gu3_b2.extend_from_slice(&qg3.plane_b2);
            gu3_b1.extend_from_slice(&qg3.plane_b1);
            gu3_sc.extend_from_slice(&qg3.scales);
            uu3_b2.extend_from_slice(&qu3.plane_b2);
            uu3_b1.extend_from_slice(&qu3.plane_b1);
            uu3_sc.extend_from_slice(&qu3.scales);
            du3_b2.extend_from_slice(&qd3.plane_b2);
            du3_b1.extend_from_slice(&qd3.plane_b1);
            du3_sc.extend_from_slice(&qd3.scales);

            let qg24 = dubu_core::core::quantize_uprog24(&gw, d_ff, h).unwrap();
            let qu24 = dubu_core::core::quantize_uprog24(&uw, d_ff, h).unwrap();
            let qd24 = dubu_core::core::quantize_uprog24(&dw, h, d_ff).unwrap();
            g24_hi.extend_from_slice(&qg24.plane_hi);
            g24_lo.extend_from_slice(&qg24.plane_lo);
            g24_sc.extend_from_slice(&qg24.scales);
            u24_hi.extend_from_slice(&qu24.plane_hi);
            u24_lo.extend_from_slice(&qu24.plane_lo);
            u24_sc.extend_from_slice(&qu24.scales);
            d24_hi.extend_from_slice(&qd24.plane_hi);
            d24_lo.extend_from_slice(&qd24.plane_lo);
            d24_sc.extend_from_slice(&qd24.scales);
        }

        let (dg3_b2, dg3_b1, dg3_sc) = (
            dev.create_u32(&gu3_b2),
            dev.create_u32(&gu3_b1),
            dev.create_u32(&gu3_sc),
        );
        let (du3_gb2, du3_gb1, du3_gsc) = (
            dev.create_u32(&uu3_b2),
            dev.create_u32(&uu3_b1),
            dev.create_u32(&uu3_sc),
        );
        let (dd3_b2, dd3_b1, dd3_sc) = (
            dev.create_u32(&du3_b2),
            dev.create_u32(&du3_b1),
            dev.create_u32(&du3_sc),
        );
        let (dg24_hi, dg24_lo, dg24_sc) = (
            dev.create_u32(&g24_hi),
            dev.create_u32(&g24_lo),
            dev.create_u32(&g24_sc),
        );
        let (du24_hi, du24_lo, du24_sc) = (
            dev.create_u32(&u24_hi),
            dev.create_u32(&u24_lo),
            dev.create_u32(&u24_sc),
        );
        let (dd24_hi, dd24_lo, dd24_sc) = (
            dev.create_u32(&d24_hi),
            dev.create_u32(&d24_lo),
            dev.create_u32(&d24_sc),
        );

        for &act_type in &[0u32, 4u32] {
            let limit = if act_type == 4 { 7.0 } else { 0.0 };
            let alpha = 0.0f32;
            moe::moe_forward_u3_sliced_q8_1_blocksum(
                &dev, &dg3_b2, &dg3_b1, &dg3_sc, &du3_gb2, &du3_gb1, &du3_gsc, &dd3_b2, &dd3_b1,
                &dd3_sc, &g_xqs, &g_xsc, &g_xsm, &g_idx, &g_w, &g_aqs, &g_asc, &g_asm, None, None,
                &g_out_q8, batch, h, d_ff, k_used, alpha, limit, act_type,
            );
            moe::moe_stage1_u3_sliced_act(
                &dev,
                &dg3_b2,
                &dg3_b1,
                &dg3_sc,
                &du3_gb2,
                &du3_gb1,
                &du3_gsc,
                &g_x_rot,
                &g_idx,
                &g_act_f32,
                Some(&g_act_rot),
                batch,
                h,
                d_ff,
                k_used,
                alpha,
                limit,
                act_type,
            );
            moe::moe_stage2_u3_sliced(
                &dev, &dd3_b2, &dd3_b1, &dd3_sc, &g_act_rot, &g_idx, &g_w, None, &g_out_f32, batch,
                h, d_ff, k_used,
            );
            let diff3 = max_abs_diff(
                &dev.read_f32(&g_out_q8).unwrap(),
                &dev.read_f32(&g_out_f32).unwrap(),
            );
            assert!(
                diff3 < 2e-2,
                "u3_sliced rq blocksum parity d_ff={d_ff} act={act_type}: diff={diff3}"
            );

            moe::moe_forward_uprog24_q8_1_blocksum(
                &dev, &dg24_hi, &dg24_lo, &dg24_sc, &du24_hi, &du24_lo, &du24_sc, &dd24_hi,
                &dd24_lo, &dd24_sc, &g_xqs, &g_xsc, &g_xsm, &g_idx, &g_w, &g_aqs, &g_asc, &g_asm,
                None, None, &g_out_q8, batch, h, d_ff, k_used, alpha, limit, act_type,
            );
            moe::moe_stage1_uprog24_act(
                &dev,
                &dg24_hi,
                &dg24_lo,
                &dg24_sc,
                &du24_hi,
                &du24_lo,
                &du24_sc,
                &g_x_rot,
                &g_idx,
                None,
                &g_act_f32,
                Some(&g_act_rot),
                batch,
                h,
                d_ff,
                k_used,
                alpha,
                limit,
                act_type,
                false,
            );
            moe::moe_stage2_uprog24(
                &dev, &dd24_hi, &dd24_lo, &dd24_sc, &g_act_rot, &g_idx, &g_w, None, &g_out_f32,
                batch, h, d_ff, k_used,
            );
            let diff24 = max_abs_diff(
                &dev.read_f32(&g_out_q8).unwrap(),
                &dev.read_f32(&g_out_f32).unwrap(),
            );
            assert!(
                diff24 < 2e-2,
                "uprog24 blocksum parity d_ff={d_ff} act={act_type}: diff={diff24}"
            );
        }
    }
}

#[test]
fn moe_stage2_splitk_parity() {
    let dev = test_device();
    let (h, d_ff, n_exp, k_used) = (128usize, 64usize, 8usize, 8usize);
    let e_idx = [0u32, 3, 5, 7, 1, 2, 4, 6];
    let e_w = [0.20f32, 0.15, 0.12, 0.13, 0.10, 0.10, 0.09, 0.11];
    let act: Vec<f32> = (0..k_used * d_ff)
        .map(|i| (((i * 31 + 7) % 53) as f32 - 26.0) * 0.02)
        .collect();
    let sh_out: Vec<f32> = (0..h)
        .map(|i| (((i * 17 + 3) % 37) as f32 - 18.0) * 0.03)
        .collect();
    let sh_gate_val = 0.7f32;
    let sh_sig = 1.0f32 / (1.0f32 + (-sh_gate_val).exp());

    let (mut du3_b2, mut du3_b1, mut du3_sc) = (Vec::new(), Vec::new(), Vec::new());
    let (mut du2_b2, mut du2_sc) = (Vec::new(), Vec::new());
    for e in 0..n_exp {
        let dw: Vec<f32> = (0..h * d_ff)
            .map(|i| (((i + e * 11) * 17 % 47) as f32 - 23.0) * 0.02)
            .collect();
        let q3 = dubu_core::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
        du3_b2.extend_from_slice(&q3.plane_b2);
        du3_b1.extend_from_slice(&q3.plane_b1);
        du3_sc.extend_from_slice(&q3.scales);
        let q2 = dubu_core::core::quantize_u2_i8(&dw, h, d_ff).unwrap();
        du2_b2.extend_from_slice(&q2.plane_b2);
        du2_sc.extend_from_slice(&q2.scales);
    }

    let (g_u3_b2, g_u3_b1, g_u3_sc) = (
        dev.create_u32(&du3_b2),
        dev.create_u32(&du3_b1),
        dev.create_u32(&du3_sc),
    );
    let (g_u2_b2, g_u2_sc) = (dev.create_u32(&du2_b2), dev.create_u32(&du2_sc));
    let g_act = dev.create_f32(&act);
    let g_idx = dev.create_u32(&e_idx);
    let g_w = dev.create_f32(&e_w);
    let g_sh = dev.create_f32(&sh_out);
    let g_sg = dev.create_f32(&[sh_gate_val]);
    let g_partial = dev.empty_f32(4 * h);
    let g_ref = dev.empty_f32(h);
    let g_out = dev.empty_f32(h);

    moe::moe_stage2_u3_sliced(
        &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_act, &g_idx, &g_w, None, &g_ref, 1, h, d_ff, k_used,
    );
    let ref_u3 = dev.read_f32(&g_ref).unwrap();
    for &kc in &[2usize, 4usize] {
        moe::moe_stage2_u3_sliced_splitk(
            &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_act, &g_idx, &g_w, None, None, &g_partial,
            &g_out, 1, h, d_ff, k_used, kc,
        );
        let d = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_u3);
        assert!(d < 1e-4, "u3 splitk kc={kc} diff={d}");

        moe::moe_stage2_u3_sliced_splitk(
            &dev,
            &g_u3_b2,
            &g_u3_b1,
            &g_u3_sc,
            &g_act,
            &g_idx,
            &g_w,
            Some(&g_sh),
            Some(&g_sg),
            &g_partial,
            &g_out,
            1,
            h,
            d_ff,
            k_used,
            kc,
        );
        let exp_sh: Vec<f32> = ref_u3
            .iter()
            .zip(&sh_out)
            .map(|(a, s)| a + s * sh_sig)
            .collect();
        let d_sh = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &exp_sh);
        assert!(d_sh < 1e-4, "u3 splitk+shared kc={kc} diff={d_sh}");
    }

    moe::moe_stage2_u2_i8(
        &dev, &g_u2_b2, &g_u2_sc, &g_act, &g_idx, &g_w, None, &g_ref, 1, h, d_ff, k_used,
    );
    let ref_u2 = dev.read_f32(&g_ref).unwrap();
    for &kc in &[2usize, 4usize] {
        moe::moe_stage2_u2_i8_splitk(
            &dev, &g_u2_b2, &g_u2_sc, &g_act, &g_idx, &g_w, None, None, &g_partial, &g_out, 1, h,
            d_ff, k_used, kc,
        );
        let d = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_u2);
        assert!(d < 1e-4, "u2 splitk kc={kc} diff={d}");
    }
}
