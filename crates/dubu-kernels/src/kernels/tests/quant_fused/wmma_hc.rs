use super::super::common::*;
use crate::kernels::*;

#[test]
fn spread_x4_formulas_bit_exact() {
    for hi in [0u32, 0x1234_5600, 0xFFFF_FF00, 0xA5A5_0F00] {
        for b in 0u32..256 {
            let v = hi | b;
            let got1 = ((v & 0x0F).wrapping_mul(0x0020_4081)) & 0x0101_0101;
            let ref1 = (v & 0x01) | ((v & 0x02) << 7) | ((v & 0x04) << 14) | ((v & 0x08) << 21);
            assert_eq!(got1, ref1, "spread_1bit_x4 mismatch for v={v:#x}");

            let v8 = v & 0xFF;
            let t = v8 | (v8 << 12);
            let got2 = (t | (t << 6)) & 0x0303_0303;
            let ref2 = (v & 0x03) | ((v & 0x0C) << 6) | ((v & 0x30) << 12) | ((v & 0xC0) << 18);
            assert_eq!(got2, ref2, "spread_2bit_x4 mismatch for v={v:#x}");
        }
    }
}

#[test]
fn gpu_fused_gate_up_swiglu_wmma_parity() {
    let dev = test_device();
    if !dev.supports_cmma_f16_f32 || dev.profile.plane_dim != 32 || dev.plane_size_min < 32 {
        return;
    }
    for &batch in &[72usize, 192usize] {
        let rows = 128usize;
        let cols = 128usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.037).sin() * 0.5)
            .collect();
        let wg: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.019).cos() * 0.3)
            .collect();
        let wu: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.023).sin() * 0.3)
            .collect();
        let gx = dev.create_f32(&x);
        let gx_rot = dev.empty_f32(batch * cols);
        quant::fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);

        // 1. UProg24
        {
            let pg = dubu_core::core::quantize_uprog24(&wg, rows, cols).unwrap();
            let pu = dubu_core::core::quantize_uprog24(&wu, rows, cols).unwrap();
            let (ghi, glo, gsc) = (
                dev.create_u32(&pg.plane_hi),
                dev.create_u32(&pg.plane_lo),
                dev.create_u32(&pg.scales),
            );
            let (uhi, ulo, usc) = (
                dev.create_u32(&pu.plane_hi),
                dev.create_u32(&pu.plane_lo),
                dev.create_u32(&pu.scales),
            );
            let (og, ou) = (dev.empty_f32(batch * rows), dev.empty_f32(batch * rows));
            let ref_act = dev.empty_f32(batch * rows);
            let ref_rot = dev.empty_f32(batch * rows);
            quant::gemm_uprog24_full(&dev, &ghi, &glo, &gsc, &gx_rot, &og, batch, rows, cols);
            quant::gemm_uprog24_full(&dev, &uhi, &ulo, &usc, &gx_rot, &ou, batch, rows, cols);
            activation::fused_swiglu(&dev, &og, &ou, &ref_act, batch * rows);
            quant::fwht_rows_block32(&dev, &ref_act, &ref_rot, batch * rows);
            let r_plain = dev.read_f32(&ref_act).unwrap();
            let r_fwht = dev.read_f32(&ref_rot).unwrap();

            for fuse_fwht in [false, true] {
                let out = dev.empty_f32(batch * rows);
                assert!(quant::gemm_uprog24_gate_up_swiglu_wmma(
                    &dev, &ghi, &glo, &gsc, &uhi, &ulo, &usc, &gx_rot, &out, batch, rows, cols,
                    fuse_fwht,
                ));
                let got = dev.read_f32(&out).unwrap();
                let expected = if fuse_fwht { &r_fwht } else { &r_plain };
                let diff = max_abs_diff(&got, expected);
                assert!(
                    diff < 2e-3,
                    "uprog24 b={batch} fused gate_up_swiglu fuse_fwht={fuse_fwht} diff={diff}"
                );
            }
        }

        // 2. UProg46 (UMA Row-Quad fmt_id=4)
        {
            let pg = dubu_core::core::quantize_uprog46(&wg, rows, cols).unwrap();
            let pu = dubu_core::core::quantize_uprog46(&wu, rows, cols).unwrap();
            let (gb4, gb2, gsc) = (
                dev.create_u32(&pg.plane_b4),
                dev.create_u32(&pg.plane_b2),
                dev.create_u32(&pg.scales),
            );
            let (ub4, ub2, usc) = (
                dev.create_u32(&pu.plane_b4),
                dev.create_u32(&pu.plane_b2),
                dev.create_u32(&pu.scales),
            );
            let (og, ou) = (dev.empty_f32(batch * rows), dev.empty_f32(batch * rows));
            let ref_act = dev.empty_f32(batch * rows);
            let ref_rot = dev.empty_f32(batch * rows);
            quant::gemm_uprog46(&dev, &gb4, &gb2, &gsc, &gx_rot, &og, batch, rows, cols);
            quant::gemm_uprog46(&dev, &ub4, &ub2, &usc, &gx_rot, &ou, batch, rows, cols);
            activation::fused_swiglu(&dev, &og, &ou, &ref_act, batch * rows);
            quant::fwht_rows_block32(&dev, &ref_act, &ref_rot, batch * rows);
            let r_plain = dev.read_f32(&ref_act).unwrap();
            let r_fwht = dev.read_f32(&ref_rot).unwrap();

            for fuse_fwht in [false, true] {
                let out = dev.empty_f32(batch * rows);
                assert!(quant::gemm_rq_gate_up_swiglu_wmma(
                    &dev, &gb4, &gb2, &gsc, &gsc, &ub4, &ub2, &usc, &usc, &gx_rot, &out, batch,
                    rows, cols, 4, fuse_fwht,
                ));
                let got = dev.read_f32(&out).unwrap();
                let expected = if fuse_fwht { &r_fwht } else { &r_plain };
                let diff = max_abs_diff(&got, expected);
                assert!(
                    diff < 2e-3,
                    "uprog46 b={batch} fused gate_up_swiglu fuse_fwht={fuse_fwht} diff={diff}"
                );
            }
        }

        // 3. Q8_0SoA
        {
            let make_q8 = |seed: usize| {
                let n_blk = rows * (cols / 32);
                let mut raw = vec![0u8; n_blk * 34];
                for b in 0..n_blk {
                    let sc = half::f16::from_f32(0.015 + ((b + seed) % 5) as f32 * 0.004);
                    raw[b * 34..b * 34 + 2].copy_from_slice(&sc.to_le_bytes());
                    for j in 0..32 {
                        raw[b * 34 + 2 + j] =
                            ((((b * 7 + j * 13 + seed) % 31) as i32) - 15) as i8 as u8;
                    }
                }
                let rep = dubu_core::core::repack_q8_0(&raw, rows, cols).unwrap();
                (
                    dev.create_u32(&rep.qs),
                    dev.create_u32(&rep.scales),
                    cols / 4,
                    rep.scales_per_row_u32,
                )
            };
            let (gqs, gsc, qstr, sstr) = make_q8(5);
            let (uqs, usc, _, _) = make_q8(17);
            let (og, ou) = (dev.empty_f32(batch * rows), dev.empty_f32(batch * rows));
            let ref_act = dev.empty_f32(batch * rows);
            let ref_rot = dev.empty_f32(batch * rows);
            gemm::gemm_q8_0_soa_strided(&dev, &gqs, &gsc, &gx, &og, batch, rows, cols, qstr, sstr);
            gemm::gemm_q8_0_soa_strided(&dev, &uqs, &usc, &gx, &ou, batch, rows, cols, qstr, sstr);
            activation::fused_swiglu(&dev, &og, &ou, &ref_act, batch * rows);
            quant::fwht_rows_block32(&dev, &ref_act, &ref_rot, batch * rows);
            let r_plain = dev.read_f32(&ref_act).unwrap();
            let r_fwht = dev.read_f32(&ref_rot).unwrap();

            for fuse_fwht in [false, true] {
                let out = dev.empty_f32(batch * rows);
                assert!(gemm::gemm_q8_0_gate_up_swiglu_wmma(
                    &dev, &gqs, &gsc, &uqs, &usc, &gx, &out, batch, rows, cols, qstr, sstr,
                    fuse_fwht,
                ));
                let got = dev.read_f32(&out).unwrap();
                let expected = if fuse_fwht { &r_fwht } else { &r_plain };
                let diff = max_abs_diff(&got, expected);
                assert!(
                    diff < 5e-3,
                    "q8_0 b={batch} fused gate_up_swiglu fuse_fwht={fuse_fwht} diff={diff}"
                );
            }
        }
    }

    // 4. Standalone 128x128x32 (stride=36) parity for UProg24 & UProg46 (wgs_128 >= 40).
    let (batch, rows, cols) = (512usize, 1280usize, 128usize);
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| ((i as f32) * 0.017).sin() * 0.4)
        .collect();
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.013).cos() * 0.25)
        .collect();
    let gx = dev.create_f32(&x);
    let gx_rot = dev.empty_f32(batch * cols);
    quant::fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);
    let pg24 = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
    let (hi, lo, sc) = (
        dev.create_u32(&pg24.plane_hi),
        dev.create_u32(&pg24.plane_lo),
        dev.create_u32(&pg24.scales),
    );
    let out24 = dev.empty_f32(batch * rows);
    let ref24 = dev.empty_f32(128 * rows);
    quant::gemm_uprog24_full(&dev, &hi, &lo, &sc, &gx_rot, &out24, batch, rows, cols);
    quant::gemm_uprog24_full(&dev, &hi, &lo, &sc, &gx_rot, &ref24, 128, rows, cols);
    let g24 = dev.read_f32(&out24).unwrap();
    let r24 = dev.read_f32(&ref24).unwrap();
    let d24 = max_abs_diff(&g24[..128 * rows], &r24);
    assert!(d24 < 1e-3, "uprog24 128x128x32 parity diff={d24}");

    let pg46 = dubu_core::core::quantize_uprog46(&w, rows, cols).unwrap();
    let (b4, b2, sc46) = (
        dev.create_u32(&pg46.plane_b4),
        dev.create_u32(&pg46.plane_b2),
        dev.create_u32(&pg46.scales),
    );
    let out46 = dev.empty_f32(batch * rows);
    let ref46 = dev.empty_f32(128 * rows);
    quant::gemm_uprog46(&dev, &b4, &b2, &sc46, &gx_rot, &out46, batch, rows, cols);
    quant::gemm_uprog46(&dev, &b4, &b2, &sc46, &gx_rot, &ref46, 128, rows, cols);
    let g46 = dev.read_f32(&out46).unwrap();
    let r46 = dev.read_f32(&ref46).unwrap();
    let d46 = max_abs_diff(&g46[..128 * rows], &r46);
    assert!(d46 < 1e-3, "uprog46 128x128x32 parity diff={d46}");
}

#[test]
fn gpu_qwen4_hc_f32_fwht_and_up_collapse_parity() {
    let dev = test_device();
    if !dev.supports_cmma_f16_f32 || dev.profile.plane_dim != 32 || dev.plane_size_min < 32 {
        return;
    }
    let hc = 4usize;
    let h = 128usize;
    let hc_lr = 128usize;
    let eps = 1e-5f32;

    for &batch in &[72usize, 128usize] {
        let streams_data: Vec<f32> = (0..batch * hc * h)
            .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.03)
            .collect();
        let norm_w: Vec<f32> = (0..hc * h)
            .map(|i| 0.7 + ((i * 13 + 5) % 29) as f32 * 0.02)
            .collect();
        let block_out_data: Vec<f32> = (0..batch * h)
            .map(|i| (((i * 11 + 7) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let inj_logits_data: Vec<f32> = (0..batch * hc)
            .map(|i| (((i * 19 + 1) % 53) as f32 - 26.0) * 0.08)
            .collect();

        let gs = dev.create_f32(&streams_data);
        let gw = dev.create_f32(&norm_w);
        let xn_ref = dev.empty_f32(batch * hc * h);
        let xn_rot_ref = dev.empty_f32(batch * hc * h);
        hyperconn::grouped_rms_norm_q8_1(
            &dev,
            &gs,
            &gw,
            Some(&xn_ref),
            None,
            None,
            batch,
            hc,
            h,
            eps,
        );
        quant::fwht_rows_block32(&dev, &xn_ref, &xn_rot_ref, batch * hc * h);

        let xn_f = dev.empty_f32(batch * hc * h);
        let xn_rot_f = dev.empty_f32(batch * hc * h);
        hyperconn::grouped_rms_norm_f32_fwht(
            &dev,
            &gs,
            &gw,
            Some(&xn_f),
            &xn_rot_f,
            batch,
            hc,
            h,
            eps,
        );
        let d_xn = max_abs_diff(
            &dev.read_f32(&xn_f).unwrap(),
            &dev.read_f32(&xn_ref).unwrap(),
        );
        let d_xnr = max_abs_diff(
            &dev.read_f32(&xn_rot_f).unwrap(),
            &dev.read_f32(&xn_rot_ref).unwrap(),
        );
        assert!(d_xn < 1e-5, "grouped_rms_norm b={batch} xn diff={d_xn}");
        assert!(d_xnr < 1e-4, "grouped_rms_norm b={batch} fwht diff={d_xnr}");

        let gs_r = dev.create_f32(&streams_data);
        let gs_f = dev.create_f32(&streams_data);
        let gb = dev.create_f32(&block_out_data);
        let gi = dev.create_f32(&inj_logits_data);
        let ixn_ref = dev.empty_f32(batch * hc * h);
        let ixn_rot_ref = dev.empty_f32(batch * hc * h);
        hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
            &dev,
            &gs_r,
            &gb,
            &gi,
            &gw,
            Some(&ixn_ref),
            None,
            None,
            batch,
            hc,
            h,
            eps,
        );
        quant::fwht_rows_block32(&dev, &ixn_ref, &ixn_rot_ref, batch * hc * h);

        let ixn_f = dev.empty_f32(batch * hc * h);
        let ixn_rot_f = dev.empty_f32(batch * hc * h);
        hyperconn::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht(
            &dev,
            &gs_f,
            &gb,
            &gi,
            &gw,
            Some(&ixn_f),
            &ixn_rot_f,
            batch,
            hc,
            h,
            eps,
        );
        let d_is = max_abs_diff(&dev.read_f32(&gs_f).unwrap(), &dev.read_f32(&gs_r).unwrap());
        let d_ixn = max_abs_diff(
            &dev.read_f32(&ixn_f).unwrap(),
            &dev.read_f32(&ixn_ref).unwrap(),
        );
        let d_ixnr = max_abs_diff(
            &dev.read_f32(&ixn_rot_f).unwrap(),
            &dev.read_f32(&ixn_rot_ref).unwrap(),
        );
        assert!(d_is < 1e-5, "hc_inject b={batch} stream diff={d_is}");
        assert!(d_ixn < 1e-5, "hc_inject b={batch} xn diff={d_ixn}");
        assert!(d_ixnr < 1e-4, "hc_inject b={batch} fwht diff={d_ixnr}");

        let lo_inj_data: Vec<f32> = (0..batch * (hc_lr + hc))
            .map(|i| (((i * 23 + 9) % 101) as f32 - 50.0) * 0.05)
            .collect();
        let glo = dev.create_f32(&lo_inj_data);
        let lo_ref = dev.empty_f32(batch * hc_lr);
        let lo_rot_ref = dev.empty_f32(batch * hc_lr);
        let inj_ref = dev.empty_f32(batch * hc);
        hyperconn::qwen4_hc_silu_scale_q8_1(
            &dev,
            &glo,
            Some(&lo_ref),
            &inj_ref,
            None,
            None,
            batch,
            hc_lr,
            hc,
            hc,
        );
        quant::fwht_rows_block32(&dev, &lo_ref, &lo_rot_ref, batch * hc_lr);

        let lo_rot_f = dev.empty_f32(batch * hc_lr);
        let inj_f = dev.empty_f32(batch * hc);
        hyperconn::qwen4_hc_silu_scale_fwht_f32(
            &dev, &glo, &lo_rot_f, &inj_f, batch, hc_lr, hc, hc,
        );
        let d_lo = max_abs_diff(
            &dev.read_f32(&lo_rot_f).unwrap(),
            &dev.read_f32(&lo_rot_ref).unwrap(),
        );
        let d_inj = max_abs_diff(
            &dev.read_f32(&inj_f).unwrap(),
            &dev.read_f32(&inj_ref).unwrap(),
        );
        assert!(d_lo < 1e-4, "hc_silu_scale b={batch} lo_rot diff={d_lo}");
        assert!(d_inj < 1e-6, "hc_silu_scale b={batch} inj diff={d_inj}");

        let up_w: Vec<f32> = (0..(hc * h) * hc_lr)
            .map(|i| (((i * 29 + 13) % 127) as f32 - 63.0) * 0.015)
            .collect();
        let pg = dubu_core::core::quantize_uprog24(&up_w, hc * h, hc_lr).unwrap();
        let u_hi = dev.create_u32(&pg.plane_hi);
        let u_lo = dev.create_u32(&pg.plane_lo);
        let u_sc = dev.create_u32(&pg.scales);
        let gate_ref = dev.empty_f32(batch * hc * h);
        let cur_ref = dev.empty_f32(batch * h);
        let cur_rot_ref = dev.empty_f32(batch * h);
        quant::gemm_uprog24_full(
            &dev,
            &u_hi,
            &u_lo,
            &u_sc,
            &lo_rot_f,
            &gate_ref,
            batch,
            hc * h,
            hc_lr,
        );
        hyperconn::qwen4_hc_collapse_gated_q8_1(
            &dev,
            &xn_f,
            &gate_ref,
            Some(&cur_ref),
            None,
            None,
            batch,
            hc,
            h,
            true,
        );
        quant::fwht_rows_block32(&dev, &cur_ref, &cur_rot_ref, batch * h);
        let cur_ref_h = dev.read_f32(&cur_ref).unwrap();
        let cur_rot_ref_h = dev.read_f32(&cur_rot_ref).unwrap();

        let cur_f = dev.empty_f32(batch * h);
        let cur_rot_f = dev.empty_f32(batch * h);
        let ok = quant::gemm_uprog24_wmma_hc_up_collapse_w32(
            &dev,
            &u_hi,
            &u_lo,
            &u_sc,
            &lo_rot_f,
            &xn_f,
            Some(&cur_f),
            Some(&cur_rot_f),
            batch,
            hc,
            h,
            hc_lr,
        );
        assert!(ok, "hc_up_collapse_w32 launch failed");
        let d_cur = max_abs_diff(&dev.read_f32(&cur_f).unwrap(), &cur_ref_h);
        let d_curr = max_abs_diff(&dev.read_f32(&cur_rot_f).unwrap(), &cur_rot_ref_h);
        assert!(d_cur < 2e-3, "hc_up_collapse b={batch} cur diff={d_cur}");
        assert!(
            d_curr < 3e-3,
            "hc_up_collapse b={batch} cur_rot diff={d_curr}"
        );

        let cur_only = dev.empty_f32(batch * h);
        let ok2 = quant::gemm_uprog24_wmma_hc_up_collapse_w32(
            &dev,
            &u_hi,
            &u_lo,
            &u_sc,
            &lo_rot_f,
            &xn_f,
            Some(&cur_only),
            None,
            batch,
            hc,
            h,
            hc_lr,
        );
        assert!(ok2);
        let d_cur2 = max_abs_diff(&dev.read_f32(&cur_only).unwrap(), &cur_ref_h);
        assert!(
            d_cur2 < 2e-3,
            "hc_up_collapse cur_only b={batch} diff={d_cur2}"
        );
    }
}

#[test]
fn gpu_sigmoid_mul_fwht_parity() {
    let dev = test_device();
    for &n in &[32usize, 256usize, 4096usize] {
        let x: Vec<f32> = (0..n)
            .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.05)
            .collect();
        let g: Vec<f32> = (0..n)
            .map(|i| (((i * 13 + 9) % 89) as f32 - 44.0) * 0.06)
            .collect();

        let gx = dev.create_f32(&x);
        let gg = dev.create_f32(&g);
        let g_mid = dev.empty_f32(n);
        let g_ref = dev.empty_f32(n);
        crate::kernels::activation::sigmoid_mul(&dev, &gx, &gg, &g_mid, n);
        quant::fwht_rows_block32(&dev, &g_mid, &g_ref, n);
        let ref_h = dev.read_f32(&g_ref).unwrap();

        let g_oop = dev.empty_f32(n);
        crate::kernels::activation::sigmoid_mul_fwht(&dev, &gx, &gg, &g_oop, n);
        let d_oop = max_abs_diff(&dev.read_f32(&g_oop).unwrap(), &ref_h);
        assert!(d_oop < 1e-5, "sigmoid_mul_fwht oop n={n} diff={d_oop}");

        let gx_ip = dev.create_f32(&x);
        crate::kernels::activation::sigmoid_mul_fwht(&dev, &gx_ip, &gg, &gx_ip, n);
        let d_ip = max_abs_diff(&dev.read_f32(&gx_ip).unwrap(), &ref_h);
        assert!(d_ip < 1e-5, "sigmoid_mul_fwht inplace n={n} diff={d_ip}");
    }
}
